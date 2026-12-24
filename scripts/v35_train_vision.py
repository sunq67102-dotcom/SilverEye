#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静鉴（SilentLens v3.5）视觉专项三档训练与在线蒸馏引擎（pro / mid / lite）。

相对 v3.2 的核心突破（精准根治离线体检暴露的 2 号短板 + 赋能手帐视觉高亮）：
1. 【根治 10 类后期头真机 0/10 失效 Bug】：
   - v3.2 对 35,000+ 张 `effect == "source"` 原图在线施加了 30% 抖音花字、25% 磨皮美颜、22% 影视调色，
     却把它们的标签硬标回 `y_eff = 0 (无明显后期)`，直接把后期头反教废了！
   - v3.5 的 `VisionV35Dataset` 将在线施加的真实后期操作与标签严格物理对齐：
     单加美颜 -> 1/2/3（轻/中/重度美颜）且同步 `y_str`；单加调色 -> 4（filter）；
     单加抖音花字/标题条 -> 9（caption_compression）；单加背景虚化/锐化 -> 8/7；
     叠加 >=2 种后期（最贴近真实抖音/视频号真机截图）-> 10（visual_mix）；
     仅加暗光/重压缩 -> `y_eff = -1`（忽略，绝不反教为 0）；仅未后期原图才标 0。
2. 【新增第 5 输出：patch_risk_map [B, 16, 16] 空间局部伪造热力图】：
   - 100% 向后兼容原 4 输出 (`feat_v`, `logit_source`, `logit_effect`, `logit_strength`)；
   - 对 DINOv2-Base/Small 零主干增量复用 `forward_features` 中的 16x16=256 个空间 patch tokens，
     对 ConvNeXt-Atto 复用空间特征图自适应池化到 16x16，经极轻 MLP 输出局部伪造热力图；
   - 训练采用空间 Top-K MIL 弱监督（真图全图压低，假图 Top-16% 区域对齐 `y_src=1`），
     让「静鉴」普通模式手帐视觉高亮直接框出换脸五官/AI 异常区域。
3. 【选模与导出铁律】：
   - 验证阶段自动构造真机短视频合成后期（美颜+调色+花字）子集，计量 `synth_eco_effect_recall` 纳入选模；
   - 端侧 DINOv2 严格坚持 FP16（禁用 mm8 精度塌缩），所有导出 ONNX 执行递归全子图零 `ConvInteger` 硬门禁。
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")

SCRIPT_ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(SCRIPT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from silvereye.monitor import TrainingMonitor
from v31_train_all_tiers import export_fp16_safe, overlay_douyin_captions
from v3_train_cloud_all import (
    MEAN_RGB,
    STD_RGB,
    NPRLiteBranch,
    VISION_EFFECTS,
    VISION_EFFECT_TO_ID,
    VISION_STRENGTH_TO_ID,
    make_amp_dtype,
    resolve_path,
    sigmoid_np,
)
from v32_train_vision import (
    VIDEO_SOURCES,
    _apply_color_grading,
    _apply_lowlight_and_noise,
    _apply_yuv420_h264_sim,
    fit_temperature_and_thresholds_v32,
)


def assert_no_conv_integer_recursive(onnx_path: Path) -> int:
    """递归遍历 ONNX 主图及所有子图，硬断言零 ConvInteger（防 Android NNAPI/CPU 崩溃）。"""
    model = onnx.load(str(onnx_path), load_external_data=False)

    def _count(graph) -> int:
        cnt = 0
        for node in graph.node:
            if node.op_type == "ConvInteger":
                cnt += 1
            for attr in node.attribute:
                if attr.g and attr.g.node:
                    cnt += _count(attr.g)
                for sg in attr.graphs:
                    cnt += _count(sg)
        return cnt

    found = _count(model.graph)
    assert found == 0, f"[FATAL] 检测到 {found} 个 ConvInteger 算子: {onnx_path}"
    return found


def _apply_beauty_with_level(im: Image.Image) -> Tuple[Image.Image, int, int]:
    """施加可控三档（轻/中/重）真实肤色磨皮美颜，返回 (图像, effect_id, strength_id)。"""
    arr = np.asarray(im, dtype=np.uint8)
    level = random.choices([0, 1, 2], weights=[0.35, 0.40, 0.25])[0]
    d = [5, 9, 13][level]
    sigma_c = [28.0, 52.0, 82.0][level]
    alpha = [0.38, 0.65, 0.88][level]
    smooth = cv2.bilateralFilter(arr, d, sigma_c, 8.0)
    out = cv2.addWeighted(smooth, alpha, arr, 1.0 - alpha, 0.0)
    # 轻微提亮模拟手机自带美颜滤镜
    if level >= 1 and random.random() < 0.6:
        out = np.clip(out.astype(np.float32) * random.uniform(1.03, 1.09) + 3.0, 0, 255).astype(np.uint8)
    eff_id = [
        VISION_EFFECT_TO_ID["skin_smoothing_light"],
        VISION_EFFECT_TO_ID["skin_smoothing_medium"],
        VISION_EFFECT_TO_ID["skin_smoothing_heavy"],
    ][level]
    return Image.fromarray(out, mode="RGB"), eff_id, level


def _apply_motion_blur_only(im: Image.Image) -> Image.Image:
    """纯相机动态运动模糊（不含美颜，保持与美颜标签物理正交）。"""
    arr = np.asarray(im, dtype=np.uint8)
    k = random.choice([3, 5, 7])
    angle = random.uniform(0.0, 180.0)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        arr = cv2.filter2D(arr, -1, kernel / s)
    return Image.fromarray(arr, mode="RGB")


def _apply_sharpen(im: Image.Image) -> Image.Image:
    """模拟短视频清晰度/锐化增强。"""
    arr = np.asarray(im, dtype=np.uint8)
    g = random.uniform(0.6, 1.4)
    blur = cv2.GaussianBlur(arr, (0, 0), 1.6)
    out = cv2.addWeighted(arr, 1.0 + g, blur, -g, 0.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _apply_phone_screenshot_shell(im: Image.Image) -> Image.Image:
    """对称模拟 9:19.5 全面屏手机短视频竖屏截屏（顶部状态栏 + 上下黑边/衬底 + 右侧点赞交互图标 + 底部文案栏）。
    对 REAL 与 FAKE 同等施加，彻底消除模型因“手机竖屏压扁 + UI 按钮”导致的真机截屏误报。
    """
    from PIL import ImageDraw

    w, h = im.size
    # 构造 0.46 宽高比（典型 9:19.5 手机竖屏）画布
    cw = max(240, min(480, w))
    ch = int(round(cw / random.uniform(0.45, 0.56)))
    bg_color = random.choice([(8, 8, 12), (16, 18, 24), (242, 243, 246), (250, 250, 252)])
    canvas = Image.new("RGB", (cw, ch), bg_color)

    # 居中贴入原图（部分全屏裁切铺满，部分上下留黑边/信息流白边）
    if random.random() < 0.55:
        scale = max(cw / max(1, w), ch / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        x0 = max(0, (nw - cw) // 2)
        y0 = max(0, (nh - ch) // 2)
        canvas.paste(resized.crop((x0, y0, x0 + cw, y0 + ch)), (0, 0))
    else:
        scale = cw / max(1, w)
        nh = min(ch - 80, max(64, int(h * scale)))
        resized = im.resize((cw, nh), Image.Resampling.BILINEAR)
        y0 = random.randint(36, max(36, ch - nh - 40))
        canvas.paste(resized, (0, y0))

    draw = ImageDraw.Draw(canvas, "RGBA")
    # 顶部手机状态栏（时间条 + 信号/电池占位）
    is_dark = bg_color[0] < 100
    fg = (240, 242, 246, 210) if is_dark else (30, 34, 42, 200)
    draw.rounded_rectangle([14, 12, 58, 22], radius=3, fill=fg)
    draw.rounded_rectangle([cw - 44, 12, cw - 14, 22], radius=3, fill=fg)
    # 右侧短视频点赞/评论/转发/收藏半透明圆钮列
    if random.random() < 0.78:
        rx = cw - 28
        for k in range(4):
            ry = int(ch * (0.46 + k * 0.095))
            r = 14
            draw.ellipse([rx - r, ry - r, rx + r, ry + r], fill=(20, 22, 28, 130), outline=(255, 255, 255, 190), width=2)
    # 底部作者/字幕/评论输入框
    draw.rounded_rectangle([14, ch - 76, int(cw * 0.68), ch - 60], radius=4, fill=(255, 255, 255, 175) if is_dark else (40, 44, 52, 140))
    draw.rounded_rectangle([14, ch - 52, int(cw * 0.80), ch - 38], radius=4, fill=(255, 255, 255, 145) if is_dark else (60, 64, 72, 110))
    draw.rounded_rectangle([14, ch - 28, cw - 14, ch - 10], radius=8, fill=(28, 30, 36, 150) if is_dark else (225, 228, 234, 190))
    return canvas


def _apply_bg_blur(im: Image.Image) -> Image.Image:
    """模拟手机人像模式背景虚化。"""
    arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx = (xx - w * 0.5) / max(1.0, float(w))
    dy = (yy - h * 0.5) / max(1.0, float(h))
    mask = np.clip((1.15 - ((dx / 0.34) ** 2 + (dy / 0.44) ** 2)) * 3.0, 0.0, 1.0)[:, :, None]
    bg = cv2.GaussianBlur(arr, (0, 0), random.uniform(3.0, 6.5))
    out = (mask * arr + (1.0 - mask) * bg).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


class VisionV35Dataset(Dataset):
    """静鉴 v3.5 视觉数据集：彻底修复在线后期增强与 y_eff 标签反教冲突。"""

    def __init__(self, df: pd.DataFrame, data_root: Path, img_size: int = 224, is_train: bool = True, synth_eco_eval: bool = False):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train
        self.synth_eco_eval = synth_eco_eval

    def __len__(self) -> int:
        return len(self.df)

    def _augment_v35_aligned(self, im: Image.Image, base_eff: str, base_str: str) -> Tuple[Image.Image, int, int]:
        """施加反视频捷径 + 真实短视频后期增强，并严格同步更新 (y_eff, y_str)。"""
        is_d03 = base_eff != "source"
        y_eff = VISION_EFFECT_TO_ID.get(base_eff, 0 if base_eff == "source" else -1)
        y_str = VISION_STRENGTH_TO_ID.get(base_str, -1)

        # 1. 纯几何保标签增强（不改变加工类别）
        if random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.35:
            w, h = im.size
            sc = random.uniform(0.78 if is_d03 else 0.76, 0.98)
            nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
            x0 = random.randint(0, max(0, w - nw))
            y0 = random.randint(0, max(0, h - nh))
            im = im.crop((x0, y0, x0 + nw, y0 + nh))

        # 已有明确 D03 后期标签的样本：25% 施加手机竖屏截屏壳（对齐真机带美颜的抖音截屏），保留珍贵加工真值
        if is_d03:
            if random.random() < 0.25:
                im = _apply_phone_screenshot_shell(im)
            if random.random() < 0.25:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=random.randint(52, 88))
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
            return im, y_eff, y_str

        # 2. 对 `source` 原图：约 32% 保持“真·无后期干净原图”(y_eff=0)，约 68% 施加可追踪后期/退化并精准同步标签！
        applied_effects: List[int] = []
        applied_str = -1
        heavy_degrade_only = False

        if random.random() < 0.68:
            # (a) 真实后期算子池（每个算子都会把真实标签记录到 applied_effects）
            if random.random() < 0.26:
                im, b_eff, b_str = _apply_beauty_with_level(im)
                applied_effects.append(b_eff)
                applied_str = b_str
            if random.random() < 0.24:
                im = _apply_color_grading(im)
                applied_effects.append(VISION_EFFECT_TO_ID["filter"])
            if random.random() < 0.12 and len(applied_effects) < 2:
                im = _apply_sharpen(im)
                applied_effects.append(VISION_EFFECT_TO_ID["sharpen"])
            if random.random() < 0.10 and len(applied_effects) < 2:
                im = _apply_bg_blur(im)
                applied_effects.append(VISION_EFFECT_TO_ID["background_blur"])
            if random.random() < 0.30:
                im = overlay_douyin_captions(im)
                applied_effects.append(VISION_EFFECT_TO_ID["caption_compression"])

            # (b) 拍摄/传输退化（保持与 v3.2 一致的反视频捷径能力）
            if random.random() < 0.26:
                im = _apply_lowlight_and_noise(im)
                heavy_degrade_only = True
            if random.random() < 0.15:
                im = _apply_motion_blur_only(im)
                heavy_degrade_only = True
            if random.random() < 0.28:
                im = _apply_phone_screenshot_shell(im)
                heavy_degrade_only = True
            elif random.random() < 0.15:
                w, h = im.size
                pad = int(h * random.uniform(0.08, 0.20))
                bg = random.choice([(10, 10, 12), (242, 242, 244), (24, 26, 32)])
                canvas = Image.new("RGB", (w, h + 2 * pad), bg)
                canvas.paste(im, (0, pad))
                im = canvas
                if VISION_EFFECT_TO_ID["caption_compression"] not in applied_effects:
                    heavy_degrade_only = True
            if random.random() < 0.22:
                w, h = im.size
                target_s = random.randint(150, 360)
                sc = min(1.0, target_s / max(1, min(w, h)))
                if sc < 0.98:
                    im = im.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)
                    heavy_degrade_only = True
            if random.random() < 0.38:
                im = _apply_yuv420_h264_sim(im)
                heavy_degrade_only = True
            elif random.random() < 0.22:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=random.randint(38, 85))
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
        else:
            # 轻度 JPEG 兼容保持原图身份
            if random.random() < 0.20:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=random.randint(78, 94))
                buf.seek(0)
                im = Image.open(buf).convert("RGB")

        # 3. 严格物理一致的 y_eff 同步赋值（核心修复！）
        unique_effs = list(dict.fromkeys(applied_effects))
        if len(unique_effs) >= 2:
            y_eff = VISION_EFFECT_TO_ID["visual_mix"]
            y_str = applied_str if applied_str >= 0 else 1
        elif len(unique_effs) == 1:
            y_eff = unique_effs[0]
            y_str = applied_str
        elif heavy_degrade_only:
            # 仅做了暗光/重压缩/黑边等非典型美颜退化 -> mask 掉不反教为 source(0)！
            y_eff = -1
            y_str = -1
        else:
            y_eff = 0
            y_str = -1

        return im, y_eff, y_str

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        fp = str(r["file_path"])
        if fp == "__SMOKE_SYNTH__":
            rng = np.random.default_rng(idx + 17)
            rgb = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8), mode="RGB")
        else:
            path = resolve_path(self.data_root, fp)
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")

        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "unknown"))
        if self.is_train:
            rgb, y_eff, y_str = self._augment_v35_aligned(rgb, eff, st)
        elif self.synth_eco_eval:
            # 确定性真机短视频后期模拟评估（美颜 + 调色 + 抖音花字）
            st_rng = random.getstate()
            random.seed(20261224 + idx)
            rgb, _, _ = _apply_beauty_with_level(rgb)
            rgb = _apply_color_grading(rgb)
            rgb = overlay_douyin_captions(rgb)
            random.setstate(st_rng)
            y_eff = VISION_EFFECT_TO_ID["visual_mix"]
            y_str = 1
        else:
            if eff != "source" and eff in VISION_EFFECT_TO_ID:
                y_eff = VISION_EFFECT_TO_ID[eff]
            elif eff == "source":
                y_eff = 0
            else:
                y_eff = -1
            y_str = VISION_STRENGTH_TO_ID.get(st, -1)

        rgb = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
        x = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)

        return {
            "img": torch.from_numpy(x),
            "y_src": torch.tensor(int(r["label"]), dtype=torch.long),
            "y_eff": torch.tensor(y_eff, dtype=torch.long),
            "y_str": torch.tensor(y_str, dtype=torch.long),
        }


class SilverEyeVisionV35(nn.Module):
    """静鉴 v3.5 多档视觉模型：向后兼容 4 输出 + 新增第 5 输出 patch_risk_map [B, 16, 16]。"""

    def __init__(self, backbone_name: str, pretrained: bool = True, embed_dim: int = 256, img_size: int = 224):
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.is_vit = ("vit" in backbone_name) or ("dinov2" in backbone_name)
        kwargs: Dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
        if self.is_vit:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            f_raw = self.backbone.forward_features(dummy)
            f_pool = self.backbone.forward_head(f_raw, pre_logits=True) if hasattr(self.backbone, "forward_head") else self.backbone(dummy)
            bb_dim = int(f_pool.shape[-1])
            patch_dim = int(f_raw.shape[-1] if f_raw.ndim == 3 else f_raw.shape[1])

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

        # 极轻量 16x16 局部伪造热力图头（纯 Linear + GELU，绝对零 ConvInteger）
        self.patch_risk_head = nn.Sequential(
            nn.Linear(patch_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _extract_patch_risk_map(self, f_raw: torch.Tensor) -> torch.Tensor:
        if f_raw.ndim == 3:
            # ViT / DINOv2: [B, prefix + H*W, C]（reg4 DINOv2 有 1 CLS + 4 REG = 5 prefix tokens，其余 256 个即 16x16）
            n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
            patches = f_raw[:, n_prefix:, :]  # [B, N, C]
            bsz, n_tok, _ = patches.shape
            side = int(round(math.sqrt(n_tok)))
            logits = self.patch_risk_head(patches).squeeze(-1).view(bsz, side, side)
            if side != 16:
                logits = F.interpolate(logits.unsqueeze(1), size=(16, 16), mode="bilinear", align_corners=False).squeeze(1)
            return logits
        # CNN (ConvNeXt): [B, C, H, W] -> 插值到 [B, C, 16, 16] 再逐点 Linear
        feat_16 = F.interpolate(f_raw, size=(16, 16), mode="bilinear", align_corners=False)
        tokens = feat_16.permute(0, 2, 3, 1)  # [B, 16, 16, C]
        return self.patch_risk_head(tokens).squeeze(-1)

    def forward(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_raw = self.backbone.forward_features(img)
        if hasattr(self.backbone, "forward_head"):
            f_bb = self.backbone.forward_head(f_raw, pre_logits=True)
        else:
            f_bb = self.backbone(img)
        f_npr = self.npr(img)
        feat = self.proj(torch.cat([f_bb, f_npr], dim=-1))
        h = self.drop(feat)
        patch_map = self._extract_patch_risk_map(f_raw)
        return {
            "feat_v": feat,
            "logit_source": self.source_head(h).squeeze(-1),
            "logit_effect": self.effect_head(h),
            "logit_strength": self.strength_head(h),
            "patch_risk_map": patch_map,
        }


def compute_v35_vision_loss(
    out_s: Dict[str, torch.Tensor],
    y_src: torch.Tensor,
    y_eff: torch.Tensor,
    y_str: torch.Tensor,
    out_t: Optional[Dict[str, torch.Tensor]] = None,
    kd_temp: float = 2.0,
) -> torch.Tensor:
    """多任务硬标签 + 空间 Top-K MIL 局部热力图监督 + 教师在线蒸馏（含热力图蒸馏）。"""
    loss = 2.0 * F.binary_cross_entropy_with_logits(out_s["logit_source"], y_src.float())

    m_eff = y_eff >= 0
    if m_eff.any():
        loss = loss + 1.0 * F.cross_entropy(out_s["logit_effect"][m_eff], y_eff[m_eff], label_smoothing=0.05)

    m_str = y_str >= 0
    if m_str.any():
        loss = loss + 0.5 * F.cross_entropy(out_s["logit_strength"][m_str], y_str[m_str])

    # 空间 16x16 弱监督 Top-K MIL 热力图损失：
    # - 假图 (y_src=1)：鼓励局部最异常的 Top-16% (41/256) patch 响应高，避免全图均匀发红
    # - 真图 (y_src=0)：压低全图均值与 Top-16% 峰值，防止真图局部误亮
    pmap_flat = out_s["patch_risk_map"].flatten(1)  # [B, 256]
    topk_vals, _ = torch.topk(pmap_flat, k=41, dim=1)
    topk_mean = topk_vals.mean(dim=1)
    loss_mil_topk = F.binary_cross_entropy_with_logits(topk_mean, y_src.float())
    neg_m = y_src == 0
    loss_mil_neg_all = F.binary_cross_entropy_with_logits(pmap_flat[neg_m], torch.zeros_like(pmap_flat[neg_m])) if neg_m.any() else 0.0
    loss = loss + 0.45 * loss_mil_topk + 0.20 * loss_mil_neg_all

    if out_t is not None:
        with torch.no_grad():
            t_prob = torch.sigmoid(out_t["logit_source"].float() / kd_temp)
            t_eff_p = F.softmax(out_t["logit_effect"].float() / kd_temp, dim=-1)
            t_feat = F.normalize(out_t["feat_v"].float(), dim=-1)
            t_pmap = torch.sigmoid(out_t["patch_risk_map"].float() / kd_temp)
        loss_kd_src = F.binary_cross_entropy_with_logits(out_s["logit_source"].float() / kd_temp, t_prob) * (kd_temp ** 2)
        loss_kd_eff = F.kl_div(
            F.log_softmax(out_s["logit_effect"].float() / kd_temp, dim=-1),
            t_eff_p,
            reduction="batchmean",
        ) * (kd_temp ** 2)
        s_feat = F.normalize(out_s["feat_v"].float(), dim=-1)
        loss_cos = (1.0 - (s_feat * t_feat).sum(dim=-1)).mean()
        loss_kd_map = F.binary_cross_entropy_with_logits(out_s["patch_risk_map"].float() / kd_temp, t_pmap) * (kd_temp ** 2)
        loss = loss + 1.2 * loss_kd_src + 0.6 * loss_kd_eff + 0.6 * loss_cos + 0.35 * loss_kd_map

    return loss


@torch.no_grad()
def eval_vision_v35(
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
    ds = VisionV35Dataset(df_eval, data_root, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    l_src, p_eff, p_str, eff_non_src_conf = [], [], [], []
    amp_dtype = make_amp_dtype(device)
    for b in loader:
        img = b["img"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(img)
        l_src.append(out["logit_source"].float().cpu().numpy())
        eff_probs = F.softmax(out["logit_effect"].float(), dim=-1).cpu().numpy()
        p_eff.append(np.argmax(eff_probs, axis=-1))
        eff_non_src_conf.append(np.max(eff_probs[:, 1:], axis=-1))
        p_str.append(out["logit_strength"].argmax(dim=-1).cpu().numpy())

    logits = np.concatenate(l_src)
    probs = sigmoid_np(logits / temp)
    eff_pred = np.concatenate(p_eff)
    str_pred = np.concatenate(p_str)
    y = df_eval["label"].values
    sources = df_eval["source"].astype(str).values

    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    clean_m = df_eval["effect"].values == "source"
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all
    gen_m = np.isin(sources, ["OpenFake-Core", "Hemg-General"])
    auc_general = float(roc_auc_score(y[gen_m], probs[gen_m])) if gen_m.any() and len(set(y[gen_m])) == 2 else 0.0
    ui_m = sources == "v31_ui_posters"
    ui_fpr = float((probs[ui_m] >= th_alert).mean()) if ui_m.any() else 0.0
    vid_m = np.isin(sources, list(VIDEO_SOURCES))
    auc_video = float(roc_auc_score(y[vid_m], probs[vid_m])) if vid_m.any() and len(set(y[vid_m])) == 2 else 0.0
    vid_real_m = vid_m & (y == 0)
    vid_fake_m = vid_m & (y == 1)
    real_video_fpr = float((probs[vid_real_m] >= th_alert).mean()) if vid_real_m.any() else 0.0
    fake_video_tpr = float((probs[vid_fake_m] >= th_alert).mean()) if vid_fake_m.any() else 0.0
    real_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0

    eff_gt = np.array([VISION_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_d03 = (~clean_m) & (eff_gt >= 0)
    eff_acc = float((eff_pred[m_d03] == eff_gt[m_d03]).mean()) if m_d03.any() else 0.0
    str_gt = np.array([VISION_STRENGTH_TO_ID.get(str(s), -1) for s in df_eval["strength"].values])
    m_str = str_gt >= 0
    str_acc = float((str_pred[m_str] == str_gt[m_str]).mean()) if m_str.any() else 0.0

    # 专项计量：对验证集真实原图施加“美颜+调色+抖音花字”真机短视频合成后，正常后期定心丸触发率（v3.2 在真机上为 0%！）
    src_real_df = df_eval[(df_eval["label"] == 0) & (df_eval["effect"] == "source")].head(120)
    synth_eco_recall = 0.0
    if len(src_real_df) > 0:
        ds_eco = VisionV35Dataset(src_real_df, data_root, img_size=224, is_train=False, synth_eco_eval=True)
        ld_eco = DataLoader(ds_eco, batch_size=batch_size, shuffle=False, num_workers=0)
        hits, total = 0, 0
        for b in ld_eco:
            img = b["img"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(img)
            ep = F.softmax(out["logit_effect"].float(), dim=-1).cpu().numpy()
            pred_id = np.argmax(ep, axis=-1)
            max_p = np.max(ep, axis=-1)
            hits += int(((pred_id != 0) & (max_p >= 0.55)).sum())
            total += len(pred_id)
        synth_eco_recall = hits / max(1, total)

    return {
        "auc_all": round(auc_all, 4),
        "auc_clean": round(auc_clean, 4),
        "auc_general_v31": round(auc_general, 4),
        "auc_video_v32": round(auc_video, 4),
        "real_video_fpr": round(real_video_fpr, 4),
        "fake_video_tpr": round(fake_video_tpr, 4),
        "ui_poster_fpr": round(ui_fpr, 4),
        "real_fpr_alert": round(real_fpr, 4),
        "fake_tpr_alert": round(fake_tpr, 4),
        "d03_effect_acc": round(eff_acc, 4),
        "strength_acc": round(str_acc, 4),
        "synth_eco_effect_recall": round(synth_eco_recall, 4),
    }, logits


def export_vision_v35_onnx(model: nn.Module, out_dir: Path, tier: str) -> Dict[str, Any]:
    """导出静鉴 v3.5 视觉 5 输出 ONNX（严格 FP16 + 递归零 ConvInteger 硬门禁，DINOv2 绝不使用 mm8）。"""
    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, img):
            o = self.m(img)
            return o["feat_v"], o["logit_source"], o["logit_effect"], o["logit_strength"], o["patch_risk_map"]

    m_cpu = copy.deepcopy(model).cpu().eval()
    wrap = _Wrap(m_cpu).eval()
    dummy = torch.randn(1, 3, 224, 224)
    fp32_p = out_dir / "vision_branch_v35_fp32.onnx"
    torch.onnx.export(
        wrap,
        (dummy,),
        str(fp32_p),
        input_names=["img"],
        output_names=["feat_v", "logit_source", "logit_effect", "logit_strength", "patch_risk_map"],
        dynamic_axes={
            "img": {0: "B"},
            "feat_v": {0: "B"},
            "logit_source": {0: "B"},
            "logit_effect": {0: "B"},
            "logit_strength": {0: "B"},
            "patch_risk_map": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert_no_conv_integer_recursive(fp32_p)

    with torch.no_grad():
        ref_outs = [x.numpy() for x in wrap(dummy)]
    sess32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    o32 = sess32.run(None, {"img": dummy.numpy()})
    diff32_src = float(np.max(np.abs(ref_outs[1] - o32[1])))
    diff32_map = float(np.max(np.abs(ref_outs[4] - o32[4])))

    info: Dict[str, Any] = {
        "fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2),
        "fp32_src_diff": round(diff32_src, 6),
        "fp32_map_diff": round(diff32_map, 6),
        "conv_integer_count": 0,
        "patch_map_shape": list(o32[4].shape),
    }

    fp16_p = out_dir / "vision_branch_v35_fp16.onnx"
    if export_fp16_safe(fp32_p, fp16_p):
        assert_no_conv_integer_recursive(fp16_p)
        sess16 = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
        o16 = sess16.run(None, {"img": dummy.numpy()})
        info["fp16_mb"] = round(fp16_p.stat().st_size / (1024 * 1024), 2)
        info["fp16_src_diff"] = round(float(np.max(np.abs(ref_outs[1] - o16[1]))), 5)
        info["fp16_map_diff"] = round(float(np.max(np.abs(ref_outs[4] - o16[4]))), 5)
    return info


def train_vision_v35_tier(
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
    ckpt_p = out_dir / "best_vision_v35.pt"

    bb_map = {
        "pro": "vit_base_patch14_reg4_dinov2.lvd142m",
        "mid": "vit_small_patch14_reg4_dinov2.lvd142m",
        "lite": "convnext_atto.d2_in1k",
    }
    bb_name = bb_map[tier]
    pretrained = not args.offline_smoke
    model = SilverEyeVisionV35(bb_name, pretrained=pretrained, embed_dim=256, img_size=224).to(device)

    if args.resume and sum_p.exists() and ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        monitor.log(f"[Vision v3.5-{tier}] 命中已完结断点，直接复用 -> {ckpt_p}")
        return json.loads(sum_p.read_text(encoding="utf-8")), model

    df_tr = df_vis[df_vis["split"] == "train"].reset_index(drop=True)
    df_va = df_vis[df_vis["split"] == "val"].reset_index(drop=True)
    df_ca = df_vis[df_vis["split"] == "calib"].reset_index(drop=True)

    epochs = 1 if args.smoke else {"pro": args.pro_epochs, "mid": args.mid_epochs, "lite": args.lite_epochs}[tier]
    if args.smoke:
        bs, grad_accum = 8, 1
    elif args.local_8gb:
        bs = {"pro": 12, "mid": 24, "lite": 48}[tier]
        grad_accum = {"pro": 4, "mid": 2, "lite": 1}[tier]
    else:
        bs = {"pro": 48, "mid": 64, "lite": 64}[tier]
        grad_accum = max(1, int(args.grad_accum))
    lr = {"pro": 1.2e-4, "mid": 2.0e-4, "lite": 3.5e-4}[tier]
    nw = 0 if args.smoke else (min(2, args.num_workers) if args.local_8gb else args.num_workers)

    if tier in ("pro", "mid"):
        param_groups = [
            {"params": model.backbone.parameters(), "lr": lr * 0.15},
            {
                "params": list(model.npr.parameters())
                + list(model.proj.parameters())
                + list(model.source_head.parameters())
                + list(model.effect_head.parameters())
                + list(model.strength_head.parameters())
                + list(model.patch_risk_head.parameters()),
                "lr": lr,
            },
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": lr}]

    loader_tr = DataLoader(
        VisionV35Dataset(df_tr, data_root, 224, is_train=True),
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(df_tr) > bs),
    )
    opt = torch.optim.AdamW(param_groups, weight_decay=2e-2)
    tot_steps = max(1, math.ceil(len(loader_tr) / grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.08)), num_training_steps=tot_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if teacher_model is not None:
        teacher_model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"=== [Vision v3.5-{tier}] backbone={bb_name} ({n_params:.2f}M) train={len(df_tr)} val={len(df_va)} bs={bs}x{grad_accum} kd={teacher_model is not None} ===")
    best_score, best_state, history = -1e9, None, []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps, t_ep = 0.0, 0, time.time()
        n_b = len(loader_tr)
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(loader_tr, 1):
            img = b["img"].to(device, non_blocking=True)
            y_src = b["y_src"].to(device, non_blocking=True)
            y_eff = b["y_eff"].to(device, non_blocking=True)
            y_str = b["y_str"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_t = None
                if teacher_model is not None:
                    with torch.no_grad():
                        out_t = teacher_model(img)
                out_s = model(img)
                raw_loss = compute_v35_vision_loss(out_s, y_src, y_eff, y_str, out_t=out_t)
                loss = raw_loss / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % grad_accum == 0 or step == n_b:
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    old_s = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= old_s:
                        sched.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                opt.zero_grad(set_to_none=True)

            tot_loss += float(raw_loss.item())
            steps += 1
            if step == 1 or step % 25 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step(
                    f"vis35_{tier}",
                    f"SilentLens v3.5-{tier} 视觉 ({bb_name})",
                    ep,
                    epochs,
                    step,
                    n_b,
                    loss=tot_loss / steps,
                    lr=opt.param_groups[-1]["lr"],
                    iter_speed=f"{spd:.1f} img/s",
                    unit_base=unit_base,
                )

        val_m, _ = eval_vision_v35(model, df_va, data_root, device, batch_size=bs, num_workers=0)
        score = (
            val_m["auc_all"]
            + 0.35 * val_m["auc_general_v31"]
            + 0.30 * val_m["auc_video_v32"]
            + 0.25 * val_m["d03_effect_acc"]
            + 0.30 * val_m["synth_eco_effect_recall"]
            - 1.0 * val_m["real_fpr_alert"]
            - 1.8 * val_m["real_video_fpr"]
            - 0.6 * val_m["ui_poster_fpr"]
        )
        history.append({"epoch": ep, "loss": round(tot_loss / max(1, steps), 4), "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(
            f"vis35_{tier}",
            {
                "epoch": ep,
                "train_loss": round(tot_loss / max(1, steps), 4),
                "val_auc": val_m["auc_all"],
                "real_video_fpr": val_m["real_video_fpr"],
                "synth_eco_effect_recall": val_m["synth_eco_effect_recall"],
            },
            unit_after=unit_base + ep,
        )
        monitor.log(
            f"[Vis v3.5-{tier} Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} vidAUC={val_m['auc_video_v32']:.4f} "
            f"视频真误报={val_m['real_video_fpr']:.2%} 加工准={val_m['d03_effect_acc']:.1%} "
            f"真机后期召回={val_m['synth_eco_effect_recall']:.1%}"
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"tier": tier, "version": "v3.5", "backbone": bb_name, "epoch": ep, "state_dict": best_state}, ckpt_p)

    model.load_state_dict(best_state)
    model.to(device).eval()
    calib = {"temperature": 1.0, "th_alert": 0.72, "th_watch": 0.48, "calib_nll": 0.0}
    if not args.smoke and len(df_ca) > 0:
        _, cal_logits = eval_vision_v35(model, df_ca, data_root, device, batch_size=bs, num_workers=0)
        calib = fit_temperature_and_thresholds_v32(
            cal_logits,
            df_ca["label"].values,
            df_ca["source"].values,
            target_fpr=0.025,
            watch_fpr=0.08,
            video_target_fpr=0.04,
        )
    val_cal, _ = eval_vision_v35(model, df_va, data_root, device, batch_size=bs, num_workers=0, th_alert=calib["th_alert"], temp=calib["temperature"])
    onnx_info = export_vision_v35_onnx(model, out_dir, tier=tier)
    monitor.log(f"[Vis v3.5-{tier} ONNX] {onnx_info} | calib={calib}")

    res = {
        "version": "SilentLens-Vision v3.5",
        "tier": tier,
        "backbone": bb_name,
        "params_m": round(n_params, 2),
        "calib": calib,
        "val_calibrated": val_cal,
        "onnx": onnx_info,
        "history": history,
    }
    sum_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res, model


def _make_offline_smoke_df() -> pd.DataFrame:
    rows = []
    for sp, n in [("train", 16), ("val", 8), ("calib", 8)]:
        for i in range(n):
            lbl = i % 2
            eff = "source" if i % 3 != 0 else random.choice(["skin_smoothing_medium", "filter", "caption_compression", "visual_mix"])
            rows.append({
                "sample_id": f"smoke_{sp}_{i}",
                "source": "WildDeepfake" if i % 2 == 0 else "OpenFake-Core",
                "file_path": "__SMOKE_SYNTH__",
                "label": lbl,
                "effect": eff,
                "strength": "medium" if eff != "source" else "none",
                "split": sp,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="SilentLens v3.5 视觉三档训练与 16x16 局部伪造热力图引擎")
    parser.add_argument("--data-root", type=str, default=str(SCRIPT_ROOT))
    parser.add_argument("--splits-parquet", type=str, default="")
    parser.add_argument("--out-root", type=str, default=str(SCRIPT_ROOT / "checkpoints/v35_vision"))
    parser.add_argument("--tiers", type=str, default="pro,mid,lite")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pro-epochs", type=int, default=8)
    parser.add_argument("--mid-epochs", type=int, default=10)
    parser.add_argument("--lite-epochs", type=int, default=12)
    parser.add_argument("--monitor-port", type=int, default=0)
    parser.add_argument("--local-8gb", action="store_true", help="本机 8GB 显卡防 OOM 模式（自动梯度累积与低 worker）")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu")
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    if args.offline_smoke:
        df_vis = _make_offline_smoke_df()
        vis_pq_name = "offline_synthetic_smoke"
    else:
        candidates = [
            Path(args.splits_parquet) if args.splits_parquet else None,
            data_root / "03_splits_v3/vision_splits_v35.parquet",
            data_root / "03_splits_v3/vision_splits_v32.parquet",
        ]
        vis_pq = next((p for p in candidates if p is not None and p.exists()), None)
        if vis_pq is None:
            raise FileNotFoundError("未找到 vision_splits_v35.parquet 或 vision_splits_v32.parquet，请先运行 v35_prepare_vision_data.py")
        df_vis = pd.read_parquet(vis_pq)
        vis_pq_name = vis_pq.name

    total_units = sum(1 if args.smoke else {"pro": args.pro_epochs, "mid": args.mid_epochs, "lite": args.lite_epochs}[t] for t in tiers)
    monitor = TrainingMonitor(
        report_dir=SCRIPT_ROOT / "reports/v35_live",
        port=args.monitor_port if args.monitor_port > 0 else 6006,
        enable_web=(args.monitor_port > 0),
        total_units=max(1, total_units),
    )
    monitor.start()
    monitor.log(f"[Data] 加载 {vis_pq_name} (rows={len(df_vis)}) | device={device} | tiers={tiers}")

    summary: Dict[str, Any] = {"version": "SilentLens-Vision v3.5", "tiers": tiers, "results": {}}
    t0 = time.time()
    vis_teacher: Optional[nn.Module] = None
    unit_base = 0

    for tier in tiers:
        res, mod = train_vision_v35_tier(
            tier=tier,
            df_vis=df_vis,
            data_root=data_root,
            out_dir=out_root / f"v35_{tier}" / "vision",
            device=device,
            monitor=monitor,
            args=args,
            teacher_model=(None if tier == "pro" else vis_teacher),
            unit_base=unit_base,
        )
        summary["results"].setdefault(tier, {})["vision"] = res
        unit_base += 1 if args.smoke else {"pro": args.pro_epochs, "mid": args.mid_epochs, "lite": args.lite_epochs}[tier]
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

    summary["total_sec"] = round(time.time() - t0, 1)
    out_sum = SCRIPT_ROOT / ("reports/v35_vision_smoke_summary.json" if args.smoke else "reports/v35_vision_summary.json")
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    monitor.log(f"[ALL DONE] SilentLens v3.5 视觉训练完成 ({summary['total_sec']}s) -> {out_sum}")
    monitor.set_status("done", stage_label="SilentLens v3.5 视觉训练完成", progress=1.0)
    monitor.close()


if __name__ == "__main__":
    main()
