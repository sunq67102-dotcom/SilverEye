#!/usr/bin/env python3
"""SilverEye-Base v3.1 三档全模态统一训练与在线蒸馏引擎（pro / mid / lite）。

三档黄金矩阵（基于 SM8975 真机实测锁定，全员严格禁用 Android 不支持的 ConvInteger）：
  1. v3.1-pro  (云端满血 / 统一总教师)
       - 视觉: vit_base_patch14_reg4_dinov2.lvd142m (86M) + NPRLiteBranch 双流
       - 声学: microsoft/wavlm-base-plus 全 12 层 + SpecAuxBranch (95M, 支持 v3-pro 热启动)
       - 文本: hfl/rbt3 (38.8M, 支持 v3-pro 热启动)
  2. v3.1-mid  (旗舰主力端侧档 · SM8975 专属)
       - 视觉: vit_small_patch14_reg4_dinov2.lvd142m (21.8M) + NPRLiteBranch (mm8 ~22MB / fp16 ~42MB)
       - 声学: WavLM 前 6 层剪枝预训练 + SpecAuxBranch (mm8 ~77MB, SM8975 CPU-4T ~198ms)
       - 文本: 复用 v3.1-lite MiniRBT-h256 (mm8 ~26MB, 8.8ms, Blind AUC 0.992+)
  3. v3.1-lite (极速轻量端侧档 · 千元机/低功耗)
       - 视觉: convnext_atto.d2_in1k (3.55M) + NPRLiteBranch (FP32 13.6MB, 23ms, 在线教师蒸馏)
       - 声学: SilverEyeAudioLiteV3 加强版 (base_ch=40, ~5.2M, FP32 ~20MB, 在线 WavLM 教师蒸馏)
       - 文本: MiniRBT-h256 (10.4M, 仅 MatMul/Gemm INT8 ~26MB, 热启动微补抖音 UI 困难负例)

科研与工程红线：
  - 默认严禁接触 blind_test（仅 val 选模 + calib 独立标定温度与阈值）；
  - 全链路在线短视频对抗增强（抖音大号描边花字 + 480p 起播糊帧 + 8k 电话 + 1.5s 短窗）；
  - 所有导出 ONNX 强制通过 assert_no_conv_integer 门禁，确保 Android 100% 零算子报错。
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
import soundfile as sf
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, WavLMConfig, WavLMModel, get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from silvereye.model import NPRLiteBranch
from silvereye.monitor import TrainingMonitor
from v3_train_cloud_all import (
    AUDIO_EFFECTS,
    AUDIO_EFFECT_TO_ID,
    AUDIO_STRENGTH_TO_ID,
    MEAN_RGB,
    STD_RGB,
    VISION_EFFECTS,
    VISION_EFFECT_TO_ID,
    VISION_STRENGTH_TO_ID,
    SpecAuxBranch,
    augment_waveform_online,
    fit_temperature_and_thresholds,
    fix_audio_length,
    make_amp_dtype,
    resolve_path,
    sigmoid_np,
)
from v3_train_lite_local import SilverEyeAudioLiteV3
from v3_train_text import (
    SilverEyeTextV3,
    TextV3Dataset,
    evaluate_probes,
    evaluate_split as evaluate_text_split,
)


# ==============================================================================
# 0. Android 零 ConvInteger 门禁导出工具
# ==============================================================================
def assert_no_conv_integer(onnx_path: Path) -> None:
    """强制门禁：拦截任何 Android onnxruntime-android 1.22.0 ARM64 不支持的 ConvInteger 节点。"""
    m = onnx.load(str(onnx_path), load_external_data=False)
    bad = [n.name for n in m.graph.node if n.op_type == "ConvInteger"]
    if bad:
        raise RuntimeError(f"ONNX 门禁失败: {onnx_path.name} 含 {len(bad)} 个 ConvInteger 节点")


def export_fp16_safe(fp32_path: Path, fp16_path: Path) -> bool:
    """将 FP32 ONNX 权重与算子安全转为 FP16（保留输入输出 FP32，跳过不支持的节点）。"""
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m = onnx.load(str(fp32_path))
        m16 = convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
        onnx.save(m16, str(fp16_path))
        assert_no_conv_integer(fp16_path)
        return True
    except Exception as e:
        print(f"[WARN] FP16 转换跳过 ({fp32_path.name}): {e}", flush=True)
        return False


def export_mm8_safe(fp32_path: Path, mm8_path: Path) -> bool:
    """仅对 MatMul/Gemm 做动态 INT8 量化（排除 Embedding 与 Conv，零 ConvInteger 且对 BERT/ViT/WavLM 极稳）。"""
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(mm8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        assert_no_conv_integer(mm8_path)
        return True
    except Exception as e:
        print(f"[WARN] MM8 量化跳过 ({fp32_path.name}): {e}", flush=True)
        return False


# ==============================================================================
# 1. 视觉 v3.1 数据集（含抖音大号花字 + 弹幕 + 起播 480p 糊帧在线增强）与模型
# ==============================================================================
_FONT_CACHE: Dict[int, Any] = {}


def _get_overlay_font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    font = None
    for c in candidates:
        if Path(c).exists():
            try:
                font = ImageFont.truetype(c, size=size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


_DOUYIN_STICKER_TEXTS = [
    "太震撼了", "建议收藏", "家人们看过来", "真人实拍？", "三年时间从笑话到神话",
    "千万别划走", "今天才知道", "深度解析", "实测对比", "注意看细节",
    "震撼全场", "一键直出", "独家揭秘", "AI时代来了", "官方最新消息",
]


def overlay_douyin_captions(im: Image.Image) -> Image.Image:
    """模拟短视频常见大号描边花字、顶部蓝色/红色标题条与底部弹幕，逼迫视觉模型穿透文字看底层真伪。"""
    w, h = im.size
    out = im.copy()
    draw = ImageDraw.Draw(out)
    txt = random.choice(_DOUYIN_STICKER_TEXTS)
    fsize = max(16, int(min(w, h) * random.uniform(0.075, 0.135)))
    font = _get_overlay_font(fsize)

    # 样式 A: 底部或中下部大号描边花字（类似图 9 "我画地为牢啊"）
    tx = int(w * random.uniform(0.10, 0.25))
    ty = int(h * random.uniform(0.58, 0.80))
    fill_col = random.choice([(255, 255, 255), (254, 240, 138), (248, 113, 113), (253, 186, 116)])
    stroke_col = random.choice([(10, 10, 14), (127, 29, 29), (30, 58, 138)])
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            if dx != 0 or dy != 0:
                draw.text((tx + dx, ty + dy), txt, fill=stroke_col, font=font)
    draw.text((tx, ty), txt, fill=fill_col, font=font)

    # 样式 B: 40% 概率额外叠加顶部彩色标题横幅（类似图 5 蓝色胶囊标题）
    if random.random() < 0.40:
        bar_h = max(22, int(h * random.uniform(0.08, 0.13)))
        by0 = int(h * random.uniform(0.04, 0.14))
        bx0 = int(w * random.uniform(0.10, 0.20))
        bx1 = w - bx0
        bar_col = random.choice([(37, 99, 235), (220, 38, 38), (217, 119, 6), (17, 24, 39)])
        draw.rounded_rectangle([bx0, by0, bx1, by0 + bar_h], radius=6, fill=bar_col)
        draw.text((bx0 + 10, by0 + 3), random.choice(_DOUYIN_STICKER_TEXTS), fill=(255, 255, 255), font=_get_overlay_font(max(13, int(bar_h * 0.62))))
    return out


class VisionV31Dataset(Dataset):
    """v3.1 视觉数据集：保留全部社交压缩/黑边增强，并新增抖音大号花字与起播模糊对抗增强。"""

    def __init__(self, df: pd.DataFrame, data_root: Path, img_size: int = 224, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def _augment_v31(self, im: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.35:
            w, h = im.size
            sc = random.uniform(0.78, 0.98)
            nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
            x0 = random.randint(0, max(0, w - nw))
            y0 = random.randint(0, max(0, h - nh))
            im = im.crop((x0, y0, x0 + nw, y0 + nh))
        # 30% 叠加抖音风大号描边花字/标题条（专治图 9 花字掉分）
        if random.random() < 0.30:
            im = overlay_douyin_captions(im)
        # 15% 模拟上下黑边/灰边截屏
        if random.random() < 0.15:
            w, h = im.size
            pad = int(h * random.uniform(0.08, 0.22))
            bg = random.choice([(10, 10, 12), (242, 242, 244), (24, 26, 32)])
            canvas = Image.new("RGB", (w, h + 2 * pad), bg)
            canvas.paste(im, (0, pad))
            im = canvas
        # 15% 模拟短视频起播 480p 低码率微糊帧
        if random.random() < 0.15:
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.4)))
        # 25% 社交缩略重采样
        if random.random() < 0.25:
            w, h = im.size
            target_s = random.randint(160, 360)
            sc = min(1.0, target_s / max(1, min(w, h)))
            if sc < 0.98:
                im = im.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)
        # 35% 二次 JPEG 压缩
        if random.random() < 0.35:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=random.randint(32, 85))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        path = resolve_path(self.data_root, str(r["file_path"]))
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        if self.is_train:
            rgb = self._augment_v31(rgb)
        rgb = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
        x = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)

        y_src = int(r["label"])
        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "unknown"))
        if eff != "source" and eff in VISION_EFFECT_TO_ID:
            y_eff = VISION_EFFECT_TO_ID[eff]
        elif eff == "source":
            y_eff = 0
        else:
            y_eff = -1
        y_str = VISION_STRENGTH_TO_ID.get(st, -1)
        return {
            "img": torch.from_numpy(x),
            "y_src": torch.tensor(y_src, dtype=torch.long),
            "y_eff": torch.tensor(y_eff, dtype=torch.long),
            "y_str": torch.tensor(y_str, dtype=torch.long),
        }


class SilverEyeVisionV31(nn.Module):
    """v3.1 通用多档视觉模型：支持 DINOv2-Base / DINOv2-Small / ConvNeXt-Atto + NPRLite 双流融合。"""

    def __init__(self, backbone_name: str, pretrained: bool = True, embed_dim: int = 256, img_size: int = 224):
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        kwargs: Dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
        if "vit" in backbone_name or "dinov2" in backbone_name:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            bb_dim = int(self.backbone(torch.zeros(1, 3, img_size, img_size)).shape[-1])
        self.npr = NPRLiteBranch(out_dim=96)
        self.proj = nn.Sequential(
            nn.Linear(bb_dim + 96, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(0.25)
        self.source_head = nn.Linear(embed_dim, 1)
        self.effect_head = nn.Linear(embed_dim, len(VISION_EFFECTS))
        self.strength_head = nn.Linear(embed_dim, len(VISION_STRENGTH_TO_ID))

    def forward(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_bb = self.backbone(img)
        f_npr = self.npr(img)
        feat = self.proj(torch.cat([f_bb, f_npr], dim=-1))
        h = self.drop(feat)
        return {
            "feat_v": feat,
            "logit_source": self.source_head(h).squeeze(-1),
            "logit_effect": self.effect_head(h),
            "logit_strength": self.strength_head(h),
        }


@torch.no_grad()
def eval_vision_v31(
    model: nn.Module,
    df_eval: pd.DataFrame,
    data_root: Path,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    th_alert: float = 0.5,
    temp: float = 1.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    ds = VisionV31Dataset(df_eval, data_root, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    l_src, p_eff, p_str = [], [], []
    amp_dtype = make_amp_dtype(device)
    for b in loader:
        img = b["img"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(img)
        l_src.append(out["logit_source"].float().cpu().numpy())
        p_eff.append(out["logit_effect"].argmax(dim=-1).cpu().numpy())
        p_str.append(out["logit_strength"].argmax(dim=-1).cpu().numpy())

    logits = np.concatenate(l_src)
    probs = sigmoid_np(logits / temp)
    eff_pred = np.concatenate(p_eff)
    str_pred = np.concatenate(p_str)
    y = df_eval["label"].values
    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    clean_m = df_eval["effect"].values == "source"
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all

    # 独立统计新通用大场景子集（OpenFake-Core + Hemg-General）与 UI/海报子集误报
    gen_m = df_eval["source"].isin(["OpenFake-Core", "Hemg-General"]).values
    auc_general = float(roc_auc_score(y[gen_m], probs[gen_m])) if gen_m.any() and len(set(y[gen_m])) == 2 else 0.0
    ui_m = (df_eval["source"].values == "v31_ui_posters")
    ui_fpr = float((probs[ui_m] >= th_alert).mean()) if ui_m.any() else 0.0

    real_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0
    eff_gt = np.array([VISION_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_d03 = (~clean_m) & (eff_gt >= 0)
    eff_acc = float((eff_pred[m_d03] == eff_gt[m_d03]).mean()) if m_d03.any() else 0.0
    str_gt = np.array([VISION_STRENGTH_TO_ID.get(str(s), -1) for s in df_eval["strength"].values])
    m_str = str_gt >= 0
    str_acc = float((str_pred[m_str] == str_gt[m_str]).mean()) if m_str.any() else 0.0

    return {
        "auc_all": round(auc_all, 4),
        "auc_clean": round(auc_clean, 4),
        "auc_general_v31": round(auc_general, 4),
        "ui_poster_fpr": round(ui_fpr, 4),
        "real_fpr_alert": round(real_fpr, 4),
        "fake_tpr_alert": round(fake_tpr, 4),
        "d03_effect_acc": round(eff_acc, 4),
        "strength_acc": round(str_acc, 4),
    }, logits


def export_vision_v31_onnx(model: nn.Module, out_dir: Path, tier: str) -> Dict[str, Any]:
    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, img):
            o = self.m(img)
            return o["feat_v"], o["logit_source"], o["logit_effect"], o["logit_strength"]

    m_cpu = copy.deepcopy(model).cpu().eval()
    wrap = _Wrap(m_cpu).eval()
    dummy = torch.randn(1, 3, 224, 224)
    fp32_p = out_dir / "vision_branch_v3_fp32.onnx"
    torch.onnx.export(
        wrap,
        (dummy,),
        str(fp32_p),
        input_names=["img"],
        output_names=["feat_v", "logit_source", "logit_effect", "logit_strength"],
        dynamic_axes={
            "img": {0: "B"},
            "feat_v": {0: "B"},
            "logit_source": {0: "B"},
            "logit_effect": {0: "B"},
            "logit_strength": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert_no_conv_integer(fp32_p)

    with torch.no_grad():
        ref = wrap(dummy)[1].numpy()
    sess32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    o32 = sess32.run(None, {"img": dummy.numpy()})[1]
    diff32 = float(np.max(np.abs(ref - o32)))

    info: Dict[str, Any] = {
        "fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2),
        "fp32_max_abs_diff": round(diff32, 6),
    }

    # 仅对含大量 Transformer MatMul 的 mid/pro 额外导出无 ConvInteger 的 mm8 与 fp16；lite (CNN) 导出 fp16 + fp32
    fp16_p = out_dir / "vision_branch_v3_fp16.onnx"
    if export_fp16_safe(fp32_p, fp16_p):
        sess16 = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
        o16 = sess16.run(None, {"img": dummy.numpy()})[1]
        info["fp16_mb"] = round(fp16_p.stat().st_size / (1024 * 1024), 2)
        info["fp16_logit_diff"] = round(float(np.max(np.abs(ref - o16))), 5)

    if tier in ("mid", "pro"):
        mm8_p = out_dir / "vision_branch_v3_mm8.onnx"
        if export_mm8_safe(fp32_p, mm8_p):
            sess8 = ort.InferenceSession(str(mm8_p), providers=["CPUExecutionProvider"])
            o8 = sess8.run(None, {"img": dummy.numpy()})[1]
            info["mm8_mb"] = round(mm8_p.stat().st_size / (1024 * 1024), 2)
            info["mm8_logit_diff"] = round(float(np.max(np.abs(ref - o8))), 5)
    return info


# ==============================================================================
# 2. 声学 v3.1 数据集（新增 1.5s 短窗截断与 BGM 叠加增强）与三档模型
# ==============================================================================
def augment_waveform_v31(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """在 v3 电话 8kHz / AAC 低通基础上，新增 1.2~2.2s 短窗截断循环（对齐真机前几秒）与轻度底噪/混响。"""
    wav = augment_waveform_online(wav, sr=sr)
    # 25% 概率模拟真机刚切进视频时的 1.2s~2.2s 短有效人声窗
    if random.random() < 0.25 and len(wav) >= int(sr * 2.5):
        short_len = random.randint(int(sr * 1.2), int(sr * 2.2))
        st = random.randint(0, len(wav) - short_len)
        seg = wav[st : st + short_len]
        reps = (len(wav) + short_len - 1) // short_len
        wav = np.tile(seg, reps)[: len(wav)]
    # 20% 概率叠加轻微粉红/宽带环境底噪（防手机外放麦克风兜底误报）
    if random.random() < 0.20:
        snr_db = random.uniform(14.0, 28.0)
        sig_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-8))
        noise = np.random.randn(len(wav)).astype(np.float32)
        noise = noise / (float(np.sqrt(np.mean(noise ** 2))) + 1e-8)
        n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        wav = np.clip(wav + noise * n_rms, -1.0, 1.0)
    return wav.astype(np.float32)


class AudioV31Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: Path, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        path = resolve_path(self.data_root, str(r["file_path"]))
        try:
            wav, sr = sf.read(str(path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000 and len(wav) > 0:
                new_len = max(1, int(round(len(wav) * 16000 / sr)))
                wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav).astype(np.float32)
        except Exception:
            wav = np.zeros(48000, dtype=np.float32)
        wav = fix_audio_length(wav, target_len=48000, is_train=self.is_train)
        if self.is_train:
            wav = augment_waveform_v31(wav, sr=16000)

        y_src = int(r["label"])
        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "unknown"))
        if eff != "source" and eff in AUDIO_EFFECT_TO_ID:
            y_eff = AUDIO_EFFECT_TO_ID[eff]
        elif eff == "source":
            y_eff = 0
        else:
            y_eff = -1
        y_str = AUDIO_STRENGTH_TO_ID.get(st, -1)
        return {
            "wav": torch.from_numpy(wav),
            "y_src": torch.tensor(y_src, dtype=torch.long),
            "y_eff": torch.tensor(y_eff, dtype=torch.long),
            "y_str": torch.tensor(y_str, dtype=torch.long),
        }


class SilverEyeAudioWavLMV31(nn.Module):
    """支持全 12 层 (pro) 与任意 N 层剪枝预训练 (mid=6L) 的 WavLM + SpecAux 双流声学模型。"""

    def __init__(
        self,
        backbone_name: str = "microsoft/wavlm-base-plus",
        num_layers: int = 12,
        pretrained: bool = True,
        freeze_bottom_layers: int = 4,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_layers = num_layers
        self.aux = SpecAuxBranch(out_dim=128)

        if pretrained:
            cfg = AutoConfig.from_pretrained(backbone_name, output_hidden_states=True)
            cfg.layerdrop = 0.0
            full_ssl = AutoModel.from_pretrained(backbone_name, config=cfg, use_kernels=False)
            if num_layers < int(cfg.num_hidden_layers):
                full_ssl.encoder.layers = nn.ModuleList(list(full_ssl.encoder.layers)[:num_layers])
                full_ssl.config.num_hidden_layers = num_layers
            self.ssl = full_ssl
            hidden_size = int(cfg.hidden_size)
        else:
            cfg = WavLMConfig(
                num_hidden_layers=num_layers,
                hidden_size=768,
                num_attention_heads=12,
                intermediate_size=3072,
                layerdrop=0.0,
                output_hidden_states=True,
            )
            self.ssl = WavLMModel(cfg)
            hidden_size = 768

        if hasattr(self.ssl, "feature_extractor"):
            for p in self.ssl.feature_extractor.parameters():
                p.requires_grad = False
        if hasattr(self.ssl, "encoder") and hasattr(self.ssl.encoder, "layers"):
            for i, layer in enumerate(self.ssl.encoder.layers):
                if i < freeze_bottom_layers:
                    for p in layer.parameters():
                        p.requires_grad = False

        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))
        in_dim = hidden_size * 2 + 256
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.drop = nn.Dropout(0.25)
        self.source_head = nn.Linear(embed_dim, 1)
        self.effect_head = nn.Linear(embed_dim, len(AUDIO_EFFECTS))
        self.strength_head = nn.Linear(embed_dim, len(AUDIO_STRENGTH_TO_ID))

    def init_from_teacher_wavlm(self, teacher: "SilverEyeAudioWavLMV31") -> None:
        """直接继承教师 WavLM 特征提取前端 + 前 num_layers 层 Transformer + SpecAux 权重，大幅加速剪枝收敛！"""
        t_sd = teacher.state_dict()
        s_sd = self.state_dict()
        copied = 0
        for k, v in s_sd.items():
            if k in t_sd and t_sd[k].shape == v.shape:
                s_sd[k] = t_sd[k].clone()
                copied += 1
        # 对齐 layer_weights 长度
        if "layer_weights" in t_sd and t_sd["layer_weights"].numel() >= s_sd["layer_weights"].numel():
            s_sd["layer_weights"] = t_sd["layer_weights"][: s_sd["layer_weights"].numel()].clone()
        self.load_state_dict(s_sd)
        print(f"  [PruneInit] WavLM-{self.num_layers}L 已继承教师 {copied}/{len(s_sd)} 项同形权重", flush=True)

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_aux = self.aux(wav)
        out = self.ssl(wav, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)
        w = F.softmax(self.layer_weights[: hs.size(0)], dim=0).view(-1, 1, 1, 1)
        seq = (hs * w).sum(dim=0)
        m = seq.mean(dim=1)
        s = torch.sqrt(seq.var(dim=1, unbiased=False) + 1e-6)
        feat = self.proj(torch.cat([m, s, f_aux], dim=-1))
        h = self.drop(feat)
        return {
            "feat_a": feat,
            "logit_source": self.source_head(h).squeeze(-1),
            "logit_effect": self.effect_head(h),
            "logit_strength": self.strength_head(h),
        }


@torch.no_grad()
def eval_audio_v31(
    model: nn.Module,
    df_eval: pd.DataFrame,
    data_root: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
    th_alert: float = 0.5,
    temp: float = 1.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    ds = AudioV31Dataset(df_eval, data_root, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    l_src, p_eff, p_str = [], [], []
    amp_dtype = make_amp_dtype(device)
    for b in loader:
        wav = b["wav"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(wav)
        l_src.append(out["logit_source"].float().cpu().numpy())
        p_eff.append(out["logit_effect"].argmax(dim=-1).cpu().numpy())
        p_str.append(out["logit_strength"].argmax(dim=-1).cpu().numpy())

    logits = np.concatenate(l_src)
    probs = sigmoid_np(logits / temp)
    eff_pred = np.concatenate(p_eff)
    str_pred = np.concatenate(p_str)
    y = df_eval["label"].values
    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    clean_m = df_eval["effect"].values == "source"
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all
    real_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0
    eff_gt = np.array([AUDIO_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_d06 = (~clean_m) & (eff_gt >= 0)
    eff_acc = float((eff_pred[m_d06] == eff_gt[m_d06]).mean()) if m_d06.any() else 0.0
    str_gt = np.array([AUDIO_STRENGTH_TO_ID.get(str(s), -1) for s in df_eval["strength"].values])
    m_str = str_gt >= 0
    str_acc = float((str_pred[m_str] == str_gt[m_str]).mean()) if m_str.any() else 0.0

    return {
        "auc_all": round(auc_all, 4),
        "auc_clean": round(auc_clean, 4),
        "real_fpr_alert": round(real_fpr, 4),
        "fake_tpr_alert": round(fake_tpr, 4),
        "d06_effect_acc": round(eff_acc, 4),
        "strength_acc": round(str_acc, 4),
    }, logits


def export_audio_v31_onnx(model: nn.Module, out_dir: Path, tier: str) -> Dict[str, Any]:
    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav):
            o = self.m(wav)
            return o["feat_a"], o["logit_source"], o["logit_effect"], o["logit_strength"]

    m_cpu = copy.deepcopy(model).cpu().eval()
    wrap = _Wrap(m_cpu).eval()
    dummy = torch.randn(1, 48000)
    fp32_p = out_dir / "audio_branch_v3_fp32.onnx"
    torch.onnx.export(
        wrap,
        (dummy,),
        str(fp32_p),
        input_names=["wav"],
        output_names=["feat_a", "logit_source", "logit_effect", "logit_strength"],
        dynamic_axes={
            "wav": {0: "B"},
            "feat_a": {0: "B"},
            "logit_source": {0: "B"},
            "logit_effect": {0: "B"},
            "logit_strength": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert_no_conv_integer(fp32_p)
    with torch.no_grad():
        ref = wrap(dummy)[1].numpy()
    sess32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    o32 = sess32.run(None, {"wav": dummy.numpy()})[1]
    info: Dict[str, Any] = {
        "fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2),
        "fp32_max_abs_diff": round(float(np.max(np.abs(ref - o32))), 6),
    }

    if tier in ("mid", "pro"):
        # WavLM 6L / 12L 采用无 ConvInteger 的 MatMul/Gemm INT8 (mm8)，SM8975 上既小又快！
        mm8_p = out_dir / "audio_branch_v3_mm8.onnx"
        if export_mm8_safe(fp32_p, mm8_p):
            sess8 = ort.InferenceSession(str(mm8_p), providers=["CPUExecutionProvider"])
            o8 = sess8.run(None, {"wav": dummy.numpy()})[1]
            info["mm8_mb"] = round(mm8_p.stat().st_size / (1024 * 1024), 2)
            info["mm8_logit_diff"] = round(float(np.max(np.abs(ref - o8))), 5)
    else:
        fp16_p = out_dir / "audio_branch_v3_fp16.onnx"
        if export_fp16_safe(fp32_p, fp16_p):
            sess16 = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
            o16 = sess16.run(None, {"wav": dummy.numpy()})[1]
            info["fp16_mb"] = round(fp16_p.stat().st_size / (1024 * 1024), 2)
            info["fp16_logit_diff"] = round(float(np.max(np.abs(ref - o16))), 5)
    return info


# ==============================================================================
# 3. 通用在线蒸馏 + 硬标签训练器（视觉 & 声学共用，先 pro 后 mid/lite）
# ==============================================================================
def compute_kd_multitask_loss(
    out_s: Dict[str, torch.Tensor],
    y_src: torch.Tensor,
    y_eff: torch.Tensor,
    y_str: torch.Tensor,
    feat_key: str,
    out_t: Optional[Dict[str, torch.Tensor]] = None,
    kd_temp: float = 2.0,
) -> torch.Tensor:
    """多任务硬标签损失 + 在线教师强蒸馏（源软标签 BCE + 加工分布 KL + 256维 Cosine 对齐）。"""
    loss = 2.0 * F.binary_cross_entropy_with_logits(out_s["logit_source"], y_src.float())
    m_eff = y_eff >= 0
    if m_eff.any():
        loss = loss + 0.8 * F.cross_entropy(out_s["logit_effect"][m_eff], y_eff[m_eff], label_smoothing=0.05)
    m_str = y_str >= 0
    if m_str.any():
        loss = loss + 0.5 * F.cross_entropy(out_s["logit_strength"][m_str], y_str[m_str])

    if out_t is not None:
        with torch.no_grad():
            t_prob = torch.sigmoid(out_t["logit_source"].float() / kd_temp)
            t_eff_p = F.softmax(out_t["logit_effect"].float() / kd_temp, dim=-1)
            t_feat = F.normalize(out_t[feat_key].float(), dim=-1)
        loss_kd_src = F.binary_cross_entropy_with_logits(out_s["logit_source"].float() / kd_temp, t_prob) * (kd_temp ** 2)
        loss_kd_eff = F.kl_div(
            F.log_softmax(out_s["logit_effect"].float() / kd_temp, dim=-1),
            t_eff_p,
            reduction="batchmean",
        ) * (kd_temp ** 2)
        s_feat = F.normalize(out_s[feat_key].float(), dim=-1)
        loss_cos = (1.0 - (s_feat * t_feat).sum(dim=-1)).mean()
        loss = loss + 1.2 * loss_kd_src + 0.5 * loss_kd_eff + 0.6 * loss_cos
    return loss


def train_vision_tier(
    tier: str,
    df_vis: pd.DataFrame,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    monitor: TrainingMonitor,
    args: argparse.Namespace,
    teacher_model: Optional[nn.Module] = None,
    unit_base: int = 0,
) -> Tuple[Dict[str, Any], nn.Module]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    ckpt_p = out_dir / "best_vision_v3.pt"

    bb_map = {
        "pro": "vit_base_patch14_reg4_dinov2.lvd142m",
        "mid": "vit_small_patch14_reg4_dinov2.lvd142m",
        "lite": "convnext_atto.d2_in1k",
    }
    bb_name = bb_map[tier]
    pretrained = not args.offline_smoke
    model = SilverEyeVisionV31(bb_name, pretrained=pretrained, embed_dim=256, img_size=224).to(device)

    if args.resume and sum_p.exists() and ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        monitor.log(f"[Vision {tier}] 命中已完结断点，直接复用 -> {ckpt_p}")
        return json.loads(sum_p.read_text(encoding="utf-8")), model

    df_tr = df_vis[df_vis["split"] == "train"].reset_index(drop=True)
    df_va = df_vis[df_vis["split"] == "val"].reset_index(drop=True)
    df_ca = df_vis[df_vis["split"] == "calib"].reset_index(drop=True)

    if args.smoke:
        df_tr = df_tr.sample(min(64, len(df_tr)), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(32, len(df_va)), random_state=42).reset_index(drop=True)
        df_ca = df_ca.sample(min(32, len(df_ca)), random_state=42).reset_index(drop=True)

    epochs = 1 if args.smoke else {"pro": args.pro_vis_epochs, "mid": args.mid_vis_epochs, "lite": args.lite_vis_epochs}[tier]
    bs = 16 if args.smoke else {"pro": 48, "mid": 64, "lite": 64}[tier]
    lr = {"pro": 1.2e-4, "mid": 2.0e-4, "lite": 3.5e-4}[tier]
    nw = 0 if args.smoke else args.num_workers

    # pro/mid 对 DINOv2 骨干使用分层学习率（骨干 0.15x，NPR + 头 1.0x）稳保通用预训练表征不漂移
    if tier in ("pro", "mid"):
        param_groups = [
            {"params": model.backbone.parameters(), "lr": lr * 0.15},
            {"params": list(model.npr.parameters()) + list(model.proj.parameters()) + list(model.source_head.parameters()) + list(model.effect_head.parameters()) + list(model.strength_head.parameters()), "lr": lr},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": lr}]

    loader_tr = DataLoader(VisionV31Dataset(df_tr, data_root, 224, is_train=True), batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=(len(df_tr) > bs))
    opt = torch.optim.AdamW(param_groups, weight_decay=2e-2)
    tot_steps = max(1, len(loader_tr) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.08)), num_training_steps=tot_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if teacher_model is not None:
        teacher_model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"=== [Vision v3.1-{tier}] backbone={bb_name} ({n_params:.2f}M) train={len(df_tr)} val={len(df_va)} kd={teacher_model is not None} ===")
    best_score, best_state, history = -1e9, None, []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps, t_ep = 0.0, 0, time.time()
        n_b = len(loader_tr)
        for step, b in enumerate(loader_tr, 1):
            img = b["img"].to(device, non_blocking=True)
            y_src = b["y_src"].to(device, non_blocking=True)
            y_eff = b["y_eff"].to(device, non_blocking=True)
            y_str = b["y_str"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_t = None
                if teacher_model is not None:
                    with torch.no_grad():
                        out_t = teacher_model(img)
                out_s = model(img)
                loss = compute_kd_multitask_loss(out_s, y_src, y_eff, y_str, "feat_v", out_t=out_t)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                old_s = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            tot_loss += float(loss.item())
            steps += 1
            if step == 1 or step % 25 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step(f"vis_{tier}", f"v3.1-{tier} 视觉 ({bb_name})", ep, epochs, step, n_b, loss=tot_loss / steps, lr=opt.param_groups[-1]["lr"], iter_speed=f"{spd:.1f} img/s", unit_base=unit_base)

        val_m, _ = eval_vision_v31(model, df_va, data_root, device, batch_size=bs, num_workers=0)
        score = val_m["auc_all"] + 0.35 * val_m["auc_general_v31"] + 0.25 * val_m["d03_effect_acc"] - 1.2 * val_m["real_fpr_alert"] - 0.8 * val_m["ui_poster_fpr"]
        history.append({"epoch": ep, "loss": round(tot_loss / max(1, steps), 4), "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(f"vis_{tier}", {"epoch": ep, "train_loss": round(tot_loss / max(1, steps), 4), "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        monitor.log(f"[Vis-{tier} Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} gen={val_m['auc_general_v31']:.4f} UI误报={val_m['ui_poster_fpr']:.2%} 真人误报={val_m['real_fpr_alert']:.2%} 加工准={val_m['d03_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"tier": tier, "backbone": bb_name, "epoch": ep, "state_dict": best_state}, ckpt_p)

    model.load_state_dict(best_state)
    model.to(device).eval()
    calib = {"temperature": 1.0, "th_alert": 0.72, "th_watch": 0.48, "calib_nll": 0.0}
    if not args.smoke:
        _, cal_logits = eval_vision_v31(model, df_ca, data_root, device, batch_size=bs, num_workers=0)
        calib = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.025, watch_fpr=0.08)
    val_cal, _ = eval_vision_v31(model, df_va, data_root, device, batch_size=bs, num_workers=0, th_alert=calib["th_alert"], temp=calib["temperature"])
    onnx_info = export_vision_v31_onnx(model, out_dir, tier=tier)
    monitor.log(f"[Vis-{tier} ONNX] {onnx_info}")

    res = {"tier": tier, "backbone": bb_name, "params_m": round(n_params, 2), "calib": calib, "val_calibrated": val_cal, "onnx": onnx_info, "history": history}
    sum_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res, model


def train_audio_tier(
    tier: str,
    df_aud: pd.DataFrame,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    monitor: TrainingMonitor,
    args: argparse.Namespace,
    teacher_model: Optional[nn.Module] = None,
    unit_base: int = 0,
) -> Tuple[Dict[str, Any], nn.Module]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    ckpt_p = out_dir / "best_audio_v3.pt"

    pretrained = not args.offline_smoke
    if tier == "pro":
        bb_name = "microsoft/wavlm-base-plus-12L"
        model: nn.Module = SilverEyeAudioWavLMV31("microsoft/wavlm-base-plus", num_layers=12, pretrained=pretrained, freeze_bottom_layers=6)
        if args.warmstart_audio_pro and Path(args.warmstart_audio_pro).exists():
            ws = torch.load(args.warmstart_audio_pro, map_location="cpu", weights_only=False)
            sd = ws.get("state_dict", ws)
            missing, _ = model.load_state_dict(sd, strict=False)
            monitor.log(f"[Aud-pro] 已热启动加载 v3-pro 声学权重 (missing={len(missing)})")
    elif tier == "mid":
        bb_name = "microsoft/wavlm-base-plus-6L"
        model = SilverEyeAudioWavLMV31("microsoft/wavlm-base-plus", num_layers=6, pretrained=pretrained, freeze_bottom_layers=2)
        if isinstance(teacher_model, SilverEyeAudioWavLMV31):
            model.init_from_teacher_wavlm(teacher_model)
    else:
        bb_name = "audio_lite_dualspec_se"
        model = SilverEyeAudioLiteV3(embed_dim=256)

    model = model.to(device)
    if args.resume and sum_p.exists() and ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        monitor.log(f"[Audio {tier}] 命中已完结断点，直接复用 -> {ckpt_p}")
        return json.loads(sum_p.read_text(encoding="utf-8")), model

    df_tr = df_aud[df_aud["split"] == "train"].reset_index(drop=True)
    df_va = df_aud[df_aud["split"] == "val"].reset_index(drop=True)
    df_ca = df_aud[df_aud["split"] == "calib"].reset_index(drop=True)
    if args.smoke:
        df_tr = df_tr.sample(min(32, len(df_tr)), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(16, len(df_va)), random_state=42).reset_index(drop=True)
        df_ca = df_ca.sample(min(16, len(df_ca)), random_state=42).reset_index(drop=True)

    epochs = 1 if args.smoke else {"pro": args.pro_aud_epochs, "mid": args.mid_aud_epochs, "lite": args.lite_aud_epochs}[tier]
    bs = 8 if args.smoke else {"pro": 32, "mid": 48, "lite": 64}[tier]
    lr = {"pro": 8e-5, "mid": 1.8e-4, "lite": 1.0e-3}[tier]
    nw = 0 if args.smoke else args.num_workers

    loader_tr = DataLoader(AudioV31Dataset(df_tr, data_root, is_train=True), batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=(len(df_tr) > bs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    tot_steps = max(1, len(loader_tr) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.08)), num_training_steps=tot_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if teacher_model is not None:
        teacher_model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"=== [Audio v3.1-{tier}] backbone={bb_name} ({n_params:.2f}M) train={len(df_tr)} val={len(df_va)} kd={teacher_model is not None} ===")
    best_score, best_state, history = -1e9, None, []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps, t_ep = 0.0, 0, time.time()
        n_b = len(loader_tr)
        for step, b in enumerate(loader_tr, 1):
            wav = b["wav"].to(device, non_blocking=True)
            y_src = b["y_src"].to(device, non_blocking=True)
            y_eff = b["y_eff"].to(device, non_blocking=True)
            y_str = b["y_str"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_t = None
                if teacher_model is not None:
                    with torch.no_grad():
                        out_t = teacher_model(wav)
                out_s = model(wav)
                loss = compute_kd_multitask_loss(out_s, y_src, y_eff, y_str, "feat_a", out_t=out_t)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                old_s = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            tot_loss += float(loss.item())
            steps += 1
            if step == 1 or step % 25 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step(f"aud_{tier}", f"v3.1-{tier} 声学 ({bb_name})", ep, epochs, step, n_b, loss=tot_loss / steps, lr=opt.param_groups[0]["lr"], iter_speed=f"{spd:.1f} wav/s", unit_base=unit_base)

        val_m, _ = eval_audio_v31(model, df_va, data_root, device, batch_size=bs, num_workers=0)
        score = val_m["auc_all"] + 0.30 * val_m["d06_effect_acc"] - 1.2 * val_m["real_fpr_alert"]
        history.append({"epoch": ep, "loss": round(tot_loss / max(1, steps), 4), "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(f"aud_{tier}", {"epoch": ep, "train_loss": round(tot_loss / max(1, steps), 4), "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        monitor.log(f"[Aud-{tier} Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} (clean={val_m['auc_clean']:.4f}) 真人误报={val_m['real_fpr_alert']:.2%} AI检出={val_m['fake_tpr_alert']:.2%} 加工准={val_m['d06_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"tier": tier, "backbone": bb_name, "epoch": ep, "state_dict": best_state}, ckpt_p)

    model.load_state_dict(best_state)
    model.to(device).eval()
    calib = {"temperature": 1.0, "th_alert": 0.78, "th_watch": 0.58, "calib_nll": 0.0}
    if not args.smoke:
        _, cal_logits = eval_audio_v31(model, df_ca, data_root, device, batch_size=bs, num_workers=0)
        calib = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.025, watch_fpr=0.08)
    val_cal, _ = eval_audio_v31(model, df_va, data_root, device, batch_size=bs, num_workers=0, th_alert=calib["th_alert"], temp=calib["temperature"])
    onnx_info = export_audio_v31_onnx(model, out_dir, tier=tier)
    monitor.log(f"[Aud-{tier} ONNX] {onnx_info}")

    res = {"tier": tier, "backbone": bb_name, "params_m": round(n_params, 2), "calib": calib, "val_calibrated": val_cal, "onnx": onnx_info, "history": history}
    sum_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res, model


def train_text_tier(
    tier: str,
    df_txt: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    monitor: TrainingMonitor,
    args: argparse.Namespace,
    unit_base: int = 0,
) -> Dict[str, Any]:
    """微补训练 v3.1 文本模型：pro 用 rbt3（FP32 导出），lite/mid 共用 MiniRBT-h256（仅 MatMul/Gemm INT8 导出）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    ckpt_p = out_dir / "best_text_v3.pt"
    if args.resume and sum_p.exists() and ckpt_p.exists():
        monitor.log(f"[Text {tier}] 命中已完结断点，跳过 -> {ckpt_p}")
        return json.loads(sum_p.read_text(encoding="utf-8"))

    # 优先使用本地已保存的 tokenizer 目录，避免离线冒烟或无网报错
    local_tok_lite = SCRIPT_ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/tokenizer"
    local_tok_pro = SCRIPT_ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/text/tokenizer"
    if tier == "pro":
        model_name = "hfl/rbt3"
        ws_ckpt = args.warmstart_text_pro or str(SCRIPT_ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/text/best_text_v3.pt")
        tok_src = str(local_tok_pro) if local_tok_pro.exists() else model_name
    else:
        model_name = "hfl/minirbt-h256"
        ws_ckpt = args.warmstart_text_lite or str(SCRIPT_ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/best_text_v3.pt")
        tok_src = str(local_tok_lite) if local_tok_lite.exists() else model_name

    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    # 若存在热启动权重且离线冒烟，可离线构造同构 BertConfig 再加载 state_dict
    if args.offline_smoke and Path(ws_ckpt).exists():
        from transformers import BertConfig, BertModel

        ck = torch.load(ws_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        hid = int(sd["encoder.embeddings.word_embeddings.weight"].shape[1])
        vsz = int(sd["encoder.embeddings.word_embeddings.weight"].shape[0])
        nl = max([int(k.split(".")[3]) for k in sd if k.startswith("encoder.encoder.layer.")]) + 1
        bcfg = BertConfig(vocab_size=vsz, hidden_size=hid, num_hidden_layers=nl, num_attention_heads=4 if hid <= 256 else 12, intermediate_size=hid * 4, _attn_implementation="eager")
        model = SilverEyeTextV3.__new__(SilverEyeTextV3)
        nn.Module.__init__(model)
        model.backbone_dir = model_name
        model.config = bcfg
        model.encoder = BertModel(bcfg)
        model.proj = nn.Sequential(nn.Linear(hid * 2, 192), nn.LayerNorm(192), nn.GELU())
        model.drop = nn.Dropout(0.2)
        model.risk_head = nn.Linear(192, 1)
        model.fraud_type_head = nn.Linear(192, 7)
        model.scene_head = nn.Linear(192, 5)
        model.ai_text_head = nn.Linear(192, 1)
        missing, _ = model.load_state_dict(sd, strict=False)
        monitor.log(f"[Text {tier}] 离线同构热启动加载 {ws_ckpt} (missing={len(missing)})")
    else:
        model = SilverEyeTextV3(model_name, embed_dim=192)
        if Path(ws_ckpt).exists():
            ck = torch.load(ws_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(ck.get("state_dict", ck), strict=False)
            monitor.log(f"[Text {tier}] 已热启动加载 {ws_ckpt}")

    model.to(device)
    df_tr = df_txt[df_txt["split"] == "train"].reset_index(drop=True)
    df_va = df_txt[df_txt["split"] == "val"].reset_index(drop=True)
    df_ca = df_txt[df_txt["split"] == "calib"].reset_index(drop=True)
    if args.smoke:
        df_tr = df_tr.sample(min(64, len(df_tr)), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(32, len(df_va)), random_state=42).reset_index(drop=True)
        df_ca = df_ca.sample(min(32, len(df_ca)), random_state=42).reset_index(drop=True)

    epochs = 1 if args.smoke else args.text_epochs
    bs = 16 if args.smoke else (64 if tier == "pro" else 96)
    lr = 2.5e-5 if Path(ws_ckpt).exists() else 4e-5

    loader_tr = DataLoader(TextV3Dataset(df_tr, tokenizer, max_len=256, is_train=True), batch_size=bs, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tot_steps = max(1, len(loader_tr) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.1)), num_training_steps=tot_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_f1, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        for step, b in enumerate(loader_tr, 1):
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            y_r = b["risk_label"].to(device)
            y_f = b["fraud_type"].to(device)
            y_s = b["scene_label"].to(device)
            y_a = b["ai_text_label"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(ids, mask)
                loss = 2.0 * F.binary_cross_entropy_with_logits(out["logit_risk"], y_r.float())
                mf = y_f >= 0
                if mf.any():
                    loss = loss + 0.8 * F.cross_entropy(out["logit_fraud_type"][mf], y_f[mf])
                ms = y_s >= 0
                if ms.any():
                    loss = loss + 0.5 * F.cross_entropy(out["logit_scene"][ms], y_s[ms])
                ma = y_a >= 0
                if ma.any():
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(out["logit_ai_text"][ma], y_a[ma].float())
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_s = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            tot_loss += float(loss.item())
            steps += 1
        vm = evaluate_text_split(model, tokenizer, df_va, device, max_len=256, risk_thresh=0.60, tag=f"TXT-{tier}-Ep{ep}")
        monitor.log(f"[Text-{tier} Ep {ep}/{epochs}] loss={tot_loss/max(1,steps):.4f} AUC={vm['risk_auc']:.4f} F1={vm['risk_f1']:.4f}")
        if vm["risk_f1"] >= best_f1:
            best_f1 = vm["risk_f1"]
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"tier": tier, "model_name": model_name, "state_dict": best_state}, ckpt_p)

    model.load_state_dict(best_state)
    model.to(device).eval()
    # 保存 tokenizer
    tok_out = out_dir / "tokenizer"
    tok_out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_out))

    # 导出无 Embedding 损坏的 ONNX（pro 留 FP32，lite/mid 仅量化 MatMul/Gemm）
    class _TWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            o = self.m(input_ids, attention_mask)
            return o["feat_t"], o["logit_ai_text"], o["logit_risk"], o["logit_scene"], o["logit_fraud_type"]

    m_cpu = copy.deepcopy(model).cpu().eval()
    tw = _TWrap(m_cpu).eval()
    d_ids = torch.ones(1, 256, dtype=torch.long)
    d_mask = torch.ones(1, 256, dtype=torch.long)
    fp32_p = out_dir / "text_branch_v3_fp32.onnx"
    torch.onnx.export(
        tw,
        (d_ids, d_mask),
        str(fp32_p),
        input_names=["input_ids", "attention_mask"],
        output_names=["feat_t", "logit_ai_text", "logit_risk", "logit_scene", "logit_fraud_type"],
        dynamic_axes={"input_ids": {0: "B", 1: "L"}, "attention_mask": {0: "B", 1: "L"}, "feat_t": {0: "B"}, "logit_ai_text": {0: "B"}, "logit_risk": {0: "B"}, "logit_scene": {0: "B"}, "logit_fraud_type": {0: "B"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert_no_conv_integer(fp32_p)
    onnx_info: Dict[str, Any] = {"fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2)}
    if tier != "pro":
        mm8_p = out_dir / "text_branch_v3_int8.onnx"
        if export_mm8_safe(fp32_p, mm8_p):
            onnx_info["int8_mb"] = round(mm8_p.stat().st_size / (1024 * 1024), 2)

    val_m = evaluate_text_split(model, tokenizer, df_va, device, max_len=256, risk_thresh=0.65, tag=f"TXT-{tier}-FINAL")
    probes = evaluate_probes(model, tokenizer, SCRIPT_ROOT / "03_splits_v3/text_adversarial_probes.jsonl", device, max_len=256, risk_thresh=0.65)
    res = {"tier": tier, "model_name": model_name, "calib_threshold": 0.65, "val": val_m, "probes_40": probes, "onnx": onnx_info}
    sum_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    monitor.log(f"[Text-{tier} DONE] AUC={val_m['risk_auc']:.4f} F1={val_m['risk_f1']:.4f} ONNX={onnx_info}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="SilverEye v3.1 三档全模态训练与在线蒸馏引擎")
    parser.add_argument("--data-root", type=str, default=str(SCRIPT_ROOT))
    parser.add_argument("--out-root", type=str, default=str(SCRIPT_ROOT / "checkpoints/v31_runs/v31_three_tiers"))
    parser.add_argument("--tiers", type=str, default="pro,mid,lite", help="训练档位顺序（建议先 pro 后 mid,lite）")
    parser.add_argument("--stages", type=str, default="vision,audio,text")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true", help="离线冒烟（不下载在线大权重，纯校验全链路与 ONNX 门禁）")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--pro-vis-epochs", type=int, default=8)
    parser.add_argument("--mid-vis-epochs", type=int, default=10)
    parser.add_argument("--lite-vis-epochs", type=int, default=12)
    parser.add_argument("--pro-aud-epochs", type=int, default=6)
    parser.add_argument("--mid-aud-epochs", type=int, default=10)
    parser.add_argument("--lite-aud-epochs", type=int, default=14)
    parser.add_argument("--text-epochs", type=int, default=3)
    parser.add_argument("--warmstart-audio-pro", type=str, default=str(SCRIPT_ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/audio/best_audio_v3.pt"))
    parser.add_argument("--warmstart-text-pro", type=str, default=str(SCRIPT_ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/text/best_text_v3.pt"))
    parser.add_argument("--warmstart-text-lite", type=str, default=str(SCRIPT_ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/best_text_v3.pt"))
    parser.add_argument("--monitor-port", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    vis_pq = data_root / "03_splits_v3/vision_splits_v31.parquet"
    if not vis_pq.exists():
        vis_pq = data_root / "03_splits_v3/vision_splits_v3.parquet"
    aud_pq = data_root / "03_splits_v3/audio_splits_v3.parquet"
    txt_pq = data_root / "03_splits_v3/text_splits_v31.parquet"
    if not txt_pq.exists():
        txt_pq = data_root / "03_splits_v3/text_splits_v3.parquet"

    monitor = TrainingMonitor(
        report_dir=SCRIPT_ROOT / "reports/v31_live",
        port=args.monitor_port if args.monitor_port > 0 else 6006,
        enable_web=(args.monitor_port > 0),
        total_units=30,
    )
    monitor.start()

    summary: Dict[str, Any] = {"tiers": tiers, "stages": stages, "results": {}}
    t0 = time.time()

    if "vision" in stages:
        df_vis = pd.read_parquet(vis_pq)
        monitor.log(f"[Data] 视觉切分表: {vis_pq.name} (rows={len(df_vis)})")
        vis_teacher: Optional[nn.Module] = None
        for idx, tier in enumerate(tiers):
            res, mod = train_vision_tier(
                tier=tier,
                df_vis=df_vis,
                data_root=data_root,
                out_dir=out_root / f"v31_{tier}" / "vision",
                device=device,
                monitor=monitor,
                args=args,
                teacher_model=(None if tier == "pro" else vis_teacher),
                unit_base=idx * 4,
            )
            summary["results"].setdefault(tier, {})["vision"] = res
            if tier == "pro":
                vis_teacher = mod
            else:
                del mod
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if vis_teacher is not None:
            del vis_teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if "audio" in stages:
        df_aud = pd.read_parquet(aud_pq)
        monitor.log(f"[Data] 声学切分表: {aud_pq.name} (rows={len(df_aud)})")
        aud_teacher: Optional[nn.Module] = None
        for idx, tier in enumerate(tiers):
            res, mod = train_audio_tier(
                tier=tier,
                df_aud=df_aud,
                data_root=data_root,
                out_dir=out_root / f"v31_{tier}" / "audio",
                device=device,
                monitor=monitor,
                args=args,
                teacher_model=(None if tier == "pro" else aud_teacher),
                unit_base=12 + idx * 4,
            )
            summary["results"].setdefault(tier, {})["audio"] = res
            if tier == "pro":
                aud_teacher = mod
            else:
                del mod
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if aud_teacher is not None:
            del aud_teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if "text" in stages:
        df_txt = pd.read_parquet(txt_pq)
        monitor.log(f"[Data] 文本切分表: {txt_pq.name} (rows={len(df_txt)})")
        # pro 独立训 rbt3，lite 与 mid 共享 MiniRBT-h256
        if "pro" in tiers:
            summary["results"].setdefault("pro", {})["text"] = train_text_tier("pro", df_txt, out_root / "v31_pro" / "text", device, monitor, args, unit_base=24)
        if "lite" in tiers or "mid" in tiers:
            res_lite_txt = train_text_tier("lite", df_txt, out_root / "v31_lite" / "text", device, monitor, args, unit_base=27)
            if "lite" in tiers:
                summary["results"].setdefault("lite", {})["text"] = res_lite_txt
            if "mid" in tiers:
                summary["results"].setdefault("mid", {})["text"] = res_lite_txt

    summary["total_sec"] = round(time.time() - t0, 1)
    out_sum = SCRIPT_ROOT / ("reports/v31_smoke_summary.json" if args.smoke else "reports/v31_three_tiers_summary.json")
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    monitor.log(f"[ALL DONE] v3.1 三档全链路完成 ({summary['total_sec']}s) -> {out_sum}")
    monitor.set_status("done", stage_label="v3.1 三档全链路完成", progress=1.0)
    monitor.close()


if __name__ == "__main__":
    main()
