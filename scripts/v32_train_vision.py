#!/usr/bin/env python3
"""SilverEye-Base v3.2 视觉专项三档训练与在线蒸馏引擎（pro / mid / lite）。

核心升级（相对 v3.1，彻底打破 DINOv2“静态图=真，视频解码帧=假”捷径）：
1. 默认加载 03_splits_v3/vision_splits_v32.parquet（已补齐 Celeb-DF 同源 REAL + WildDeepfake REAL/FAKE 对称视频帧）；
2. VisionV32Dataset 新增“反视频捷径”对称在线增强（对 REAL 与 FAKE 同等施加）：
   - 暗光/低照度 + 高 ISO 传感器噪点（30%）
   - 影视调色 / 色温偏移（22%）
   - 定向运动模糊 / 轻度美颜磨皮（25%）
   - YUV 4:2:0 色度下采样 + 低码率 JPEG Q22~58 块效应模拟（40%）
   - 保留原有 30% 抖音大号描边花字、15% 黑边截屏、25% 社交缩略重采样；
3. eval_vision_v32 新增视频域独立指标 real_video_fpr / fake_video_tpr / auc_video_v32，
   选模打分公式重罚 real_video_fpr (-1.8)；
4. fit_temperature_and_thresholds_v32 在 Platt 温度标定后同时约束全量 REAL FPR 与视频 REAL FPR，
   并设安全下限 th_alert >= 0.50，防止阈值倒挂或过敏感；
5. 严格复用 v3.1 的 SilverEyeVisionV31 架构、在线蒸馏损失与零 ConvInteger ONNX 门禁导出，
   确保与 Android 端侧推理协议 100% 兼容。
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from silvereye.monitor import TrainingMonitor
from v31_train_all_tiers import (
    SilverEyeVisionV31,
    compute_kd_multitask_loss,
    export_vision_v31_onnx,
    overlay_douyin_captions,
)
from v3_train_cloud_all import (
    MEAN_RGB,
    STD_RGB,
    VISION_EFFECT_TO_ID,
    VISION_STRENGTH_TO_ID,
    make_amp_dtype,
    resolve_path,
    sigmoid_np,
)

VIDEO_SOURCES = frozenset({"with_id_celeb-df", "FaceForensics-DFD", "WildDeepfake"})


def _apply_lowlight_and_noise(im: Image.Image) -> Image.Image:
    """模拟暗光自拍/室内低照度 + 高 ISO 亮度/色度传感器噪点。"""
    arr = np.asarray(im, dtype=np.float32) / 255.0
    gamma = random.uniform(1.25, 2.35)
    gain = random.uniform(0.42, 0.85)
    arr = np.power(np.clip(arr, 1e-4, 1.0), gamma) * gain
    # 混合亮度噪点与轻微色度噪点
    sigma_luma = random.uniform(0.012, 0.048)
    sigma_chroma = random.uniform(0.006, 0.025)
    h, w, _ = arr.shape
    luma_n = np.random.normal(0.0, sigma_luma, (h, w, 1)).astype(np.float32)
    chroma_n = np.random.normal(0.0, sigma_chroma, (h, w, 3)).astype(np.float32)
    arr = np.clip((arr + luma_n + chroma_n) * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _apply_color_grading(im: Image.Image) -> Image.Image:
    """模拟影视调色 / 暖冷色温偏移 / 饱和度与对比度变化。"""
    arr = np.asarray(im, dtype=np.float32)
    r_scale = random.uniform(0.86, 1.14)
    g_scale = random.uniform(0.94, 1.06)
    b_scale = random.uniform(0.86, 1.14)
    arr[..., 0] *= r_scale
    arr[..., 1] *= g_scale
    arr[..., 2] *= b_scale
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    if random.random() < 0.7:
        out = ImageEnhance.Color(out).enhance(random.uniform(0.70, 1.30))
    if random.random() < 0.7:
        out = ImageEnhance.Contrast(out).enhance(random.uniform(0.82, 1.24))
    return out


def _apply_motion_or_beauty(im: Image.Image) -> Image.Image:
    """模拟口播动态轻微运动模糊，或轻度美颜双边磨皮柔光。"""
    arr = np.asarray(im, dtype=np.uint8)
    if random.random() < 0.6:
        # 定向线性核运动模糊
        k = random.choice([3, 5, 7])
        angle = random.uniform(0.0, 180.0)
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
            arr = cv2.filter2D(arr, -1, kernel)
    else:
        # 轻度美颜磨皮（双边滤波 + 轻微与原图混合）
        d = random.choice([5, 7])
        sc = random.uniform(25.0, 55.0)
        ss = random.uniform(25.0, 55.0)
        smooth = cv2.bilateralFilter(arr, d, sc, ss)
        alpha = random.uniform(0.35, 0.75)
        arr = cv2.addWeighted(smooth, alpha, arr, 1.0 - alpha, 0.0)
    return Image.fromarray(arr, mode="RGB")


def _apply_yuv420_h264_sim(im: Image.Image) -> Image.Image:
    """模拟 H.264/HEVC 视频解码器的 YUV 4:2:0 色度下采样 + 低码率块效应。"""
    ycbcr = im.convert("YCbCr")
    y, cb, cr = ycbcr.split()
    w, h = im.size
    cw, ch = max(16, w // 2), max(16, h // 2)
    cb = cb.resize((cw, ch), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    cr = cr.resize((cw, ch), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    rgb = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")
    buf = io.BytesIO()
    # subsampling=2 对应 JPEG 4:2:0，叠加 Q22~58 模拟短视频压缩块效应
    rgb.save(buf, format="JPEG", quality=random.randint(22, 58), subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class VisionV32Dataset(Dataset):
    """v3.2 视觉数据集：全量反视频捷径对称在线增强。"""

    def __init__(self, df: pd.DataFrame, data_root: Path, img_size: int = 224, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def _augment_v32(self, im: Image.Image, is_d03: bool = False) -> Image.Image:
        if random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.35:
            w, h = im.size
            sc = random.uniform(0.78 if is_d03 else 0.76, 0.98)
            nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
            x0 = random.randint(0, max(0, w - nw))
            y0 = random.randint(0, max(0, h - nh))
            im = im.crop((x0, y0, x0 + nw, y0 + nh))

        # D03 加工标签样本仅做保标签轻量增强，防止覆盖美颜/锐化/滤镜真值标签
        if is_d03:
            if random.random() < 0.20:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=random.randint(55, 90))
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
            return im

        # 画质退化池（最多叠加 2 项，防止单张图同时叠暗光+强糊+调色变成废图拖累 Blind AUC）
        degrade_ops = []
        if random.random() < 0.30:
            degrade_ops.append("lowlight")
        if random.random() < 0.22:
            degrade_ops.append("color")
        if random.random() < 0.25:
            degrade_ops.append("motion_beauty")
        elif random.random() < 0.12:
            degrade_ops.append("gblur")
        if len(degrade_ops) > 2:
            degrade_ops = random.sample(degrade_ops, 2)
        for op in degrade_ops:
            if op == "lowlight":
                im = _apply_lowlight_and_noise(im)
            elif op == "color":
                im = _apply_color_grading(im)
            elif op == "motion_beauty":
                im = _apply_motion_or_beauty(im)
            elif op == "gblur":
                im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.3)))

        # 30% 叠加抖音风大号描边花字/标题条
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

        # 25% 社交缩略重采样
        if random.random() < 0.25:
            w, h = im.size
            target_s = random.randint(150, 360)
            sc = min(1.0, target_s / max(1, min(w, h)))
            if sc < 0.98:
                im = im.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)

        # 40% YUV 4:2:0 色度下采样 + H.264 低码率压缩模拟；否则 25% 普通二次 JPEG
        if random.random() < 0.40:
            im = _apply_yuv420_h264_sim(im)
        elif random.random() < 0.25:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=random.randint(35, 85))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        path = resolve_path(self.data_root, str(r["file_path"]))
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        eff = str(r.get("effect", "source"))
        if self.is_train:
            rgb = self._augment_v32(rgb, is_d03=(eff != "source"))
        rgb = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
        x = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)

        y_src = int(r["label"])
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


@torch.no_grad()
def eval_vision_v32(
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
    ds = VisionV32Dataset(df_eval, data_root, img_size=224, is_train=False)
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
    sources = df_eval["source"].astype(str).values

    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    clean_m = df_eval["effect"].values == "source"
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all

    gen_m = np.isin(sources, ["OpenFake-Core", "Hemg-General"])
    auc_general = float(roc_auc_score(y[gen_m], probs[gen_m])) if gen_m.any() and len(set(y[gen_m])) == 2 else 0.0
    ui_m = sources == "v31_ui_posters"
    ui_fpr = float((probs[ui_m] >= th_alert).mean()) if ui_m.any() else 0.0

    # v3.2 新增：视频域独立指标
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
    }, logits


def fit_temperature_and_thresholds_v32(
    logits: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    target_fpr: float = 0.025,
    watch_fpr: float = 0.08,
    video_target_fpr: float = 0.04,
) -> Dict[str, float]:
    """在独立 calib 集上拟合 Platt 温度 T>=1.0，并同时约束全量 REAL 与视频 REAL 误报率。"""
    l_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.float32)
    best_t, best_nll = 1.0, 1e9
    for cand_t in np.linspace(1.0, 3.0, 41):
        nll = float(F.binary_cross_entropy_with_logits(l_t / float(cand_t), y_t).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(cand_t)

    probs = sigmoid_np(logits / best_t)
    neg_all = probs[labels == 0]
    vid_real_m = np.isin(sources.astype(str), list(VIDEO_SOURCES)) & (labels == 0)
    neg_vid = probs[vid_real_m]

    th_all = float(np.quantile(neg_all, 1.0 - target_fpr)) if len(neg_all) > 0 else 0.72
    th_vid = float(np.quantile(neg_vid, 1.0 - video_target_fpr)) if len(neg_vid) >= 20 else th_all
    th_alert = float(np.clip(max(th_all, th_vid, 0.50), 0.50, 0.95))

    w_all = float(np.quantile(neg_all, 1.0 - watch_fpr)) if len(neg_all) > 0 else 0.45
    w_vid = float(np.quantile(neg_vid, 1.0 - min(0.20, video_target_fpr * 3.0))) if len(neg_vid) >= 20 else w_all
    th_watch = float(np.clip(min(max(w_all, w_vid), th_alert - 0.10), 0.25, 0.85))

    return {
        "temperature": round(best_t, 4),
        "th_alert": round(th_alert, 4),
        "th_watch": round(th_watch, 4),
        "th_all_raw": round(th_all, 4),
        "th_vid_raw": round(th_vid, 4),
        "calib_nll": round(best_nll, 4),
    }


def train_vision_v32_tier(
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
        monitor.log(f"[Vision v3.2-{tier}] 命中已完结断点，直接复用 -> {ckpt_p}")
        return json.loads(sum_p.read_text(encoding="utf-8")), model

    df_tr = df_vis[df_vis["split"] == "train"].reset_index(drop=True)
    df_va = df_vis[df_vis["split"] == "val"].reset_index(drop=True)
    df_ca = df_vis[df_vis["split"] == "calib"].reset_index(drop=True)

    if args.smoke:
        # 冒烟时优先保底包含少量视频帧以校验视频域指标计算
        vid_tr = df_tr[df_tr["source"].isin(VIDEO_SOURCES)]
        oth_tr = df_tr[~df_tr["source"].isin(VIDEO_SOURCES)]
        df_tr = pd.concat([vid_tr.sample(min(24, len(vid_tr)), random_state=42), oth_tr.sample(min(40, len(oth_tr)), random_state=42)], ignore_index=True)
        vid_va = df_va[df_va["source"].isin(VIDEO_SOURCES)]
        oth_va = df_va[~df_va["source"].isin(VIDEO_SOURCES)]
        df_va = pd.concat([vid_va.sample(min(16, len(vid_va)), random_state=42), oth_va.sample(min(16, len(oth_va)), random_state=42)], ignore_index=True)
        df_ca = df_ca.sample(min(32, len(df_ca)), random_state=42).reset_index(drop=True)

    epochs = 1 if args.smoke else {"pro": args.pro_epochs, "mid": args.mid_epochs, "lite": args.lite_epochs}[tier]
    bs = 16 if args.smoke else {"pro": 48, "mid": 64, "lite": 64}[tier]
    lr = {"pro": 1.2e-4, "mid": 2.0e-4, "lite": 3.5e-4}[tier]
    nw = 0 if args.smoke else args.num_workers

    if tier in ("pro", "mid"):
        param_groups = [
            {"params": model.backbone.parameters(), "lr": lr * 0.15},
            {
                "params": list(model.npr.parameters())
                + list(model.proj.parameters())
                + list(model.source_head.parameters())
                + list(model.effect_head.parameters())
                + list(model.strength_head.parameters()),
                "lr": lr,
            },
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": lr}]

    loader_tr = DataLoader(
        VisionV32Dataset(df_tr, data_root, 224, is_train=True),
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(df_tr) > bs),
    )
    opt = torch.optim.AdamW(param_groups, weight_decay=2e-2)
    tot_steps = max(1, len(loader_tr) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.08)), num_training_steps=tot_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if teacher_model is not None:
        teacher_model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_vid_r = int(((df_tr["source"].isin(VIDEO_SOURCES)) & (df_tr["label"] == 0)).sum())
    n_vid_f = int(((df_tr["source"].isin(VIDEO_SOURCES)) & (df_tr["label"] == 1)).sum())
    monitor.log(
        f"=== [Vision v3.2-{tier}] backbone={bb_name} ({n_params:.2f}M) "
        f"train={len(df_tr)} (vid REAL={n_vid_r}, FAKE={n_vid_f}) val={len(df_va)} kd={teacher_model is not None} ==="
    )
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
                monitor.update_step(
                    f"vis_{tier}",
                    f"v3.2-{tier} 视觉 ({bb_name})",
                    ep,
                    epochs,
                    step,
                    n_b,
                    loss=tot_loss / steps,
                    lr=opt.param_groups[-1]["lr"],
                    iter_speed=f"{spd:.1f} img/s",
                    unit_base=unit_base,
                )

        val_m, _ = eval_vision_v32(model, df_va, data_root, device, batch_size=bs, num_workers=0)
        score = (
            val_m["auc_all"]
            + 0.35 * val_m["auc_general_v31"]
            + 0.30 * val_m["auc_video_v32"]
            + 0.20 * val_m["d03_effect_acc"]
            - 1.0 * val_m["real_fpr_alert"]
            - 1.8 * val_m["real_video_fpr"]
            - 0.6 * val_m["ui_poster_fpr"]
        )
        history.append({"epoch": ep, "loss": round(tot_loss / max(1, steps), 4), "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(
            f"vis_{tier}",
            {
                "epoch": ep,
                "train_loss": round(tot_loss / max(1, steps), 4),
                "val_auc": val_m["auc_all"],
                "real_video_fpr": val_m["real_video_fpr"],
            },
            unit_after=unit_base + ep,
        )
        monitor.log(
            f"[Vis v3.2-{tier} Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} gen={val_m['auc_general_v31']:.4f} "
            f"vidAUC={val_m['auc_video_v32']:.4f} 视频真误报={val_m['real_video_fpr']:.2%} "
            f"UI误报={val_m['ui_poster_fpr']:.2%} 全真误报={val_m['real_fpr_alert']:.2%} 加工准={val_m['d03_effect_acc']:.1%}"
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"tier": tier, "version": "v3.2", "backbone": bb_name, "epoch": ep, "state_dict": best_state}, ckpt_p)

    model.load_state_dict(best_state)
    model.to(device).eval()
    calib = {"temperature": 1.0, "th_alert": 0.72, "th_watch": 0.48, "calib_nll": 0.0}
    if not args.smoke:
        _, cal_logits = eval_vision_v32(model, df_ca, data_root, device, batch_size=bs, num_workers=0)
        calib = fit_temperature_and_thresholds_v32(
            cal_logits,
            df_ca["label"].values,
            df_ca["source"].values,
            target_fpr=0.025,
            watch_fpr=0.08,
            video_target_fpr=0.04,
        )
    val_cal, _ = eval_vision_v32(model, df_va, data_root, device, batch_size=bs, num_workers=0, th_alert=calib["th_alert"], temp=calib["temperature"])
    onnx_info = export_vision_v31_onnx(model, out_dir, tier=tier)
    monitor.log(f"[Vis v3.2-{tier} ONNX] {onnx_info} | calib={calib}")

    res = {
        "version": "v3.2",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="SilverEye v3.2 视觉专项三档训练引擎")
    parser.add_argument("--data-root", type=str, default=str(SCRIPT_ROOT))
    parser.add_argument("--out-root", type=str, default=str(SCRIPT_ROOT / "checkpoints/v32_runs/v32_vision"))
    parser.add_argument("--tiers", type=str, default="pro,mid,lite")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pro-epochs", type=int, default=8)
    parser.add_argument("--mid-epochs", type=int, default=10)
    parser.add_argument("--lite-epochs", type=int, default=12)
    parser.add_argument("--monitor-port", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    vis_pq = data_root / "03_splits_v3/vision_splits_v32.parquet"
    if not vis_pq.exists():
        raise FileNotFoundError(f"缺少 v3.2 视觉切分表: {vis_pq}")

    total_units = sum(1 if args.smoke else {"pro": args.pro_epochs, "mid": args.mid_epochs, "lite": args.lite_epochs}[t] for t in tiers)
    monitor = TrainingMonitor(
        report_dir=SCRIPT_ROOT / "reports/v32_live",
        port=args.monitor_port if args.monitor_port > 0 else 6006,
        enable_web=(args.monitor_port > 0),
        total_units=max(1, total_units),
    )
    monitor.start()

    df_vis = pd.read_parquet(vis_pq)
    monitor.log(f"[Data] 加载 {vis_pq.name} (rows={len(df_vis)}) | device={device}")

    summary: Dict[str, Any] = {"version": "v3.2", "tiers": tiers, "results": {}}
    t0 = time.time()
    vis_teacher: Optional[nn.Module] = None
    unit_base = 0

    for tier in tiers:
        res, mod = train_vision_v32_tier(
            tier=tier,
            df_vis=df_vis,
            data_root=data_root,
            out_dir=out_root / f"v32_{tier}" / "vision",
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
    out_sum = SCRIPT_ROOT / ("reports/v32_smoke_summary.json" if args.smoke else "reports/v32_vision_summary.json")
    out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    monitor.log(f"[ALL DONE] v3.2 视觉三档完成 ({summary['total_sec']}s) -> {out_sum}")
    monitor.set_status("done", stage_label="v3.2 视觉三档完成", progress=1.0)
    monitor.close()


if __name__ == "__main__":
    main()
