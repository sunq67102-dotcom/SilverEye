"""
SilverEye-Base v3.0 云端三模态方案 B 统一训练引擎（视觉 + 声学 + 文本 + 6006 实时监控面板）。

面向云端单卡（RTX 4090 24G / RTX 5090 32G / A100 / H800）一键满载训练，亦支持本机 RTX 3050 --smoke 冒烟验证：
  1. 视觉分支（Vision v3）：预训练 ConvNeXt-Small (或任意 timm 强骨干) + 多尺度高频残差 (NPRLite) + 5 维质量门控
       -> 独立 3 头：来源真伪（真图美颜/磨皮/贴纸保留真人标签）+ 11 类加工类型 + 3 档加工强度 (Masked)
       -> 训练期在线社交退化增强（JPEG Q30-85 / 360p 缩放 / 随机黑边截屏），专治 2.1 痛点；
  2. 声学分支（Audio v3）：预训练语音骨干 (microsoft/wavlm-base-plus 冻结底层+微调高层+层加权) + 轻量频谱辅助流
       -> 独立 3 头：来源真伪（真人变调/降噪/BGM 保留真人标签）+ 11 类声音加工 + 2 档强度 (Masked)
       -> 训练期在线电话 8kHz 窄带 + 32k AAC 低通压损增强，内置防 BGM 误跳过封顶 VAD；
  3. 文本分支（Text v3）：预训练中文底座 (云端默认 hfl/rbt3 38M / 本机支持 minirbt-h256) + 21,128 零碰撞词表
       -> 独立 4 头：核心涉老反诈 + 7 类风险套路 + 5 类场景 + AI 文案兼容 (Masked)
       -> 训练期 ASR/抖音 UI 混杂/谐音/头尾拼接增强 + 推理期长文案自动滑窗防藏尾钩；
  4. 严格科研纪律：
       -> 文案与音画彻底物理隔离（独立导出 ONNX，融合层绝不输入 f_t）；
       -> 默认严禁接触 blind_test，仅用 val 选模 + calib 独立标定温度与阈值；传 --unlock-blind 方解锁最终盲测；
       -> 全程接入 6006 实时 Web 监控面板（src/silvereye/monitor.py）+ 模态级断点续训 (--resume)。
"""
import argparse
import copy
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

# 解析工作目录（兼容本地 Windows D:\SilverEye-Workspace 与云端 Linux WORK_DIR）
SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from silvereye.model import NPRLiteBranch
from silvereye.monitor import TrainingMonitor
from v3_train_text import (
    FRAUD_TYPE_LABELS,
    SCENE_LABELS,
    SilverEyeTextV3,
    TextV3Dataset,
    evaluate_probes,
    evaluate_split as evaluate_text_split,
    export_onnx_and_verify as export_text_onnx,
    predict_texts_sliding,
)

# ======================== 统一标签字典 ========================
VISION_EFFECTS = [
    "source",
    "skin_smoothing_light",
    "skin_smoothing_medium",
    "skin_smoothing_heavy",
    "filter",
    "sticker",
    "face_warp",
    "sharpen",
    "background_blur",
    "caption_compression",
    "visual_mix",
]
VISION_EFFECT_TO_ID = {k: i for i, k in enumerate(VISION_EFFECTS)}
VISION_STRENGTH_TO_ID = {"light": 0, "medium": 1, "heavy": 2}

AUDIO_EFFECTS = [
    "source",
    "pitch_up",
    "pitch_down",
    "denoise_light",
    "denoise_heavy",
    "music",
    "reverb",
    "tempo",
    "timbre_eq",
    "speech_enhance",
    "audio_mix",
]
AUDIO_EFFECT_TO_ID = {k: i for i, k in enumerate(AUDIO_EFFECTS)}
AUDIO_STRENGTH_TO_ID = {"light": 0, "heavy": 1}

MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_path(data_root: Path, p: str) -> Path:
    pp = Path(str(p).replace("\\", "/"))
    return pp if pp.is_absolute() else (data_root / pp)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fit_temperature_and_thresholds(logits: np.ndarray, labels: np.ndarray, target_fpr: float = 0.03, watch_fpr: float = 0.10) -> Dict[str, float]:
    """在独立 calib 集上拟合 Platt 温度标定 T>=1.0 与严格 FPR 约束报警/观察阈值。"""
    l_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.float32)
    best_t, best_nll = 1.0, 1e9
    for cand_t in np.linspace(1.0, 3.0, 41):
        nll = float(F.binary_cross_entropy_with_logits(l_t / float(cand_t), y_t).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(cand_t)
    probs = sigmoid_np(logits / best_t)
    neg = probs[labels == 0]
    th_alert = float(np.quantile(neg, max(0.5, 1.0 - target_fpr))) if len(neg) > 0 else 0.75
    th_watch = float(np.quantile(neg, max(0.5, 1.0 - watch_fpr))) if len(neg) > 0 else 0.45
    th_alert = float(np.clip(th_alert, 0.35, 0.96))
    th_watch = float(np.clip(min(th_watch, th_alert - 0.05), 0.20, 0.90))
    return {
        "temperature": round(best_t, 4),
        "th_alert": round(th_alert, 4),
        "th_watch": round(th_watch, 4),
        "calib_nll": round(best_nll, 4),
    }


def make_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ==============================================================================
# 1. 视觉模态方案 B（ConvNeXt-Small + NPR 高频双流 + 真伪/加工/强度多任务）
# ==============================================================================
class VisionV3Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: Path, img_size: int = 224, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def _augment_realworld(self, im: Image.Image) -> Image.Image:
        # 1. 随机水平翻转
        if random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # 2. 随机小幅裁剪（模拟不同构图与局部放大）
        if random.random() < 0.35:
            w, h = im.size
            sc = random.uniform(0.80, 0.98)
            nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
            x0 = random.randint(0, max(0, w - nw))
            y0 = random.randint(0, max(0, h - nh))
            im = im.crop((x0, y0, x0 + nw, y0 + nh))
        # 3. 15% 模拟手机上下黑边截屏（专治 2.1 黑边误报翻倍！）
        if random.random() < 0.15:
            w, h = im.size
            pad = int(h * random.uniform(0.08, 0.22))
            bg = random.choice([(10, 10, 12), (242, 242, 244), (24, 26, 32)])
            canvas = Image.new("RGB", (w, h + 2 * pad), bg)
            canvas.paste(im, (0, pad))
            im = canvas
        # 4. 25% 模拟 360p 社交缩略重采样
        if random.random() < 0.25:
            w, h = im.size
            target_s = random.randint(160, 360)
            sc = min(1.0, target_s / max(1, min(w, h)))
            if sc < 0.98:
                im = im.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)
        # 5. 35% 模拟微信/抖音二次 JPEG 强压缩 (Q=32..85)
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
            rgb = self._augment_realworld(rgb)
        rgb = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
        x = np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)

        y_src = int(r["label"])
        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "unknown"))
        # 仅在确切加工样本（D03）或确定原始源子集监督加工头；避免把未知历史样本强行当无加工
        if eff != "source" and eff in VISION_EFFECT_TO_ID:
            y_eff = VISION_EFFECT_TO_ID[eff]
        elif eff == "source":
            # source 类按 0 监督（搭配 label_smoothing 防过拟合未知历史）
            y_eff = 0
        else:
            y_eff = -1
        y_str = VISION_STRENGTH_TO_ID.get(st, -1)

        return {
            "img": torch.from_numpy(x),
            "label": torch.tensor(y_src, dtype=torch.long),
            "effect": torch.tensor(y_eff, dtype=torch.long),
            "strength": torch.tensor(y_str, dtype=torch.long),
        }


class SilverEyeVisionV3(nn.Module):
    """视觉方案 B 多任务模型：预训练视觉骨干 + 多尺度高频残差 (NPRLite) + 真伪/加工类型/强度三独立头。"""

    def __init__(self, backbone_name: str = "convnext_small.fb_in22k_ft_in1k", pretrained: bool = True, embed_dim: int = 256, img_size: int = 224):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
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
def eval_vision_v3(model: SilverEyeVisionV3, df_eval: pd.DataFrame, data_root: Path, device: torch.device, batch_size: int = 64, num_workers: int = 4, th_alert: float = 0.5, th_watch: float = 0.35, temp: float = 1.0) -> Tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    ds = VisionV3Dataset(df_eval, data_root, img_size=224, is_train=False)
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

    clean_m = (df_eval["effect"].values == "source")
    edit_m = ~clean_m
    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all

    # 核心真实场景指标：真人总体误报、重磨皮/贴纸误报、独立换脸 DFD / SFHQ 检出、加工分类准
    real_all_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_all_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0

    # D03 加工分类准确率
    eff_gt = np.array([VISION_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_d03 = edit_m & (eff_gt >= 0)
    eff_acc_d03 = float((eff_pred[m_d03] == eff_gt[m_d03]).mean()) if m_d03.any() else 0.0
    str_gt = np.array([VISION_STRENGTH_TO_ID.get(str(s), -1) for s in df_eval["strength"].values])
    m_str = str_gt >= 0
    str_acc = float((str_pred[m_str] == str_gt[m_str]).mean()) if m_str.any() else 0.0

    by_source = {}
    for src, g in df_eval[clean_m].groupby("source"):
        pos = g.index.values
        pr, yl = probs[pos], g["label"].values
        d = {"n": int(len(g))}
        if (yl == 0).any():
            d["real_fpr_alert"] = round(float((pr[yl == 0] >= th_alert).mean()), 4)
        if (yl == 1).any():
            d["fake_tpr_alert"] = round(float((pr[yl == 1] >= th_alert).mean()), 4)
        by_source[str(src)] = d

    by_effect = {}
    for eff, g in df_eval[edit_m].groupby("effect"):
        pos = g.index.values
        pr, yl = probs[pos], g["label"].values
        d = {"n": int(len(g))}
        if (yl == 0).any():
            d["real_fpr_alert"] = round(float((pr[yl == 0] >= th_alert).mean()), 4)
            d["real_fpr_watch"] = round(float((pr[yl == 0] >= th_watch).mean()), 4)
        if (yl == 1).any():
            d["fake_tpr_alert"] = round(float((pr[yl == 1] >= th_alert).mean()), 4)
        by_effect[str(eff)] = d

    return {
        "auc_all": round(auc_all, 4),
        "auc_clean": round(auc_clean, 4),
        "real_fpr_alert": round(real_all_fpr, 4),
        "fake_tpr_alert": round(fake_all_tpr, 4),
        "d03_effect_acc": round(eff_acc_d03, 4),
        "strength_acc": round(str_acc, 4),
        "by_source": by_source,
        "by_effect": by_effect,
    }, logits


def export_vision_onnx(model: SilverEyeVisionV3, out_dir: Path) -> Dict[str, Any]:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, img):
            o = self.m(img)
            return o["feat_v"], o["logit_source"], o["logit_effect"], o["logit_strength"]

    w = Wrap(model.cpu()).eval()
    x1 = torch.randn(1, 3, 224, 224)
    x2 = torch.randn(1, 3, 224, 224) * 0.5 + 0.2
    fp32 = out_dir / "vision_branch_v3_fp32.onnx"
    int8 = out_dir / "vision_branch_v3_int8.onnx"
    torch.onnx.export(
        w, (x1,), str(fp32),
        input_names=["img"],
        output_names=["feat_v", "logit_source", "logit_effect", "logit_strength"],
        dynamic_axes={"img": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for x in (x1, x2):
        with torch.no_grad():
            pts = [t.numpy() for t in w(x)]
        orts = sess.run(None, {"img": x.numpy()})
        max_diff = max(max_diff, max(float(np.max(np.abs(a - b))) for a, b in zip(pts, orts)))
    assert max_diff < 1e-2, f"Vision ONNX diff too large: {max_diff}"
    sess8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    for _ in range(2):
        sess8.run(None, {"img": x1.numpy()})
    t0 = time.perf_counter()
    for _ in range(10):
        sess8.run(None, {"img": x1.numpy()})
    ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    return {
        "fp32_mb": round(fp32.stat().st_size / 1e6, 2),
        "int8_mb": round(int8.stat().st_size / 1e6, 2),
        "fp32_max_abs_diff": round(max_diff, 6),
        "cpu_int8_latency_ms": round(ms, 2),
    }


def train_vision_stage(args, data_root: Path, device: torch.device, monitor: TrainingMonitor, unit_base: float) -> Dict[str, Any]:
    out_dir = data_root / "checkpoints/v3_cloud_candidates" / args.run_name / "vision"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_file = out_dir / "summary.json"
    if args.resume and sum_file.exists() and not args.smoke:
        monitor.log("[Vision] 检测到已完成 summary.json，跳过视觉训练直接复用。")
        return json.loads(sum_file.read_text(encoding="utf-8"))

    df = pd.read_parquet(data_root / "03_splits_v3/vision_splits_v3.parquet")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_ca = df[df["split"] == "calib"].reset_index(drop=True)
    df_bl = df[df["split"] == "blind_test"].reset_index(drop=True)

    epochs = 1 if args.smoke else args.vision_epochs
    bs = 16 if args.smoke else args.vision_batch_size
    nw = 0 if args.smoke else args.num_workers
    if args.smoke:
        df_tr = df_tr.sample(min(len(df_tr), bs * 12), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(len(df_va), 128), random_state=42).reset_index(drop=True)

    bb_name = "convnext_atto" if args.smoke else args.vision_backbone
    monitor.log(f"=== [Stage 1/3 视觉方案B] backbone={bb_name} pretrained={not args.smoke} train={len(df_tr)} val={len(df_va)} ===")
    model = SilverEyeVisionV3(bb_name, pretrained=(not args.smoke)).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"  视觉模型参数量: {n_params:.2f}M")

    tr_loader = DataLoader(VisionV3Dataset(df_tr, data_root, is_train=True), batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.vision_lr, weight_decay=0.02)
    total_steps = max(1, len(tr_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1e9
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        t_ep = time.time()
        n_b = len(tr_loader)
        for step, b in enumerate(tr_loader, 1):
            img = b["img"].to(device, non_blocking=True)
            y_src = b["label"].to(device, non_blocking=True)
            y_eff = b["effect"].to(device, non_blocking=True)
            y_str = b["strength"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(img)
                loss = 2.0 * F.binary_cross_entropy_with_logits(out["logit_source"], y_src.float())
                m_eff = y_eff >= 0
                if m_eff.any():
                    loss = loss + 0.8 * F.cross_entropy(out["logit_effect"][m_eff], y_eff[m_eff], label_smoothing=0.05)
                m_str = y_str >= 0
                if m_str.any():
                    loss = loss + 0.5 * F.cross_entropy(out["logit_strength"][m_str], y_str[m_str])

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                old_s = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

            tot_loss += float(loss.item())
            steps += 1
            if step == 1 or step % 20 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step("vision", f"方案B · 视觉多任务 ({bb_name})", ep, epochs, step, n_b, loss=tot_loss / steps, lr=optimizer.param_groups[0]["lr"], iter_speed=f"{spd:.1f} img/s", unit_base=unit_base)

        val_m, _ = eval_vision_v3(model, df_va, data_root, device, batch_size=bs * 2, num_workers=nw)
        avg_loss = round(tot_loss / max(1, steps), 4)
        score = val_m["auc_all"] + 0.35 * val_m["d03_effect_acc"] - 1.2 * val_m["real_fpr_alert"]
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch("vision", {"epoch": ep, "train_loss": avg_loss, "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        dfd_tpr = val_m["by_source"].get("FaceForensics-DFD", {}).get("fake_tpr_alert", "-")
        sfhq_tpr = val_m["by_source"].get("SFHQ", {}).get("fake_tpr_alert", "-")
        sm_fpr = val_m["by_effect"].get("skin_smoothing_heavy", {}).get("real_fpr_alert", "-")
        monitor.log(f"[Vision Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} (clean={val_m['auc_clean']:.4f}) | 真人误报={val_m['real_fpr_alert']:.2%} | DFD={dfd_tpr} SFHQ={sfhq_tpr} 重磨皮误报={sm_fpr} | 加工准={val_m['d03_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": bb_name, "epoch": ep, "state_dict": best_state}, out_dir / "best_vision_v3.pt")

    model.load_state_dict(best_state)
    model.to(device)
    calib_info = {"temperature": 1.0, "th_alert": 0.5, "th_watch": 0.35}
    if not args.smoke:
        _, cal_logits = eval_vision_v3(model, df_ca, data_root, device, batch_size=bs * 2, num_workers=nw)
        calib_info = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.03, watch_fpr=0.10)
        monitor.log(f"[Vision Calib] T={calib_info['temperature']} th_alert={calib_info['th_alert']} th_watch={calib_info['th_watch']}")

    val_cal, _ = eval_vision_v3(model, df_va, data_root, device, batch_size=bs * 2, num_workers=nw, th_alert=calib_info["th_alert"], th_watch=calib_info["th_watch"], temp=calib_info["temperature"])
    blind_res = None
    if args.unlock_blind and not args.smoke:
        blind_res, _ = eval_vision_v3(model, df_bl, data_root, device, batch_size=bs * 2, num_workers=nw, th_alert=calib_info["th_alert"], th_watch=calib_info["th_watch"], temp=calib_info["temperature"])
    onnx_info = export_vision_onnx(model, out_dir)
    monitor.log(f"[Vision ONNX] FP32={onnx_info['fp32_mb']}MB (diff={onnx_info['fp32_max_abs_diff']}) | INT8={onnx_info['int8_mb']}MB | CPU={onnx_info['cpu_int8_latency_ms']}ms")

    res = {
        "backbone": bb_name,
        "params_m": round(n_params, 2),
        "calib": calib_info,
        "val_calibrated": val_cal,
        "blind_test": blind_res,
        "onnx": onnx_info,
        "history": history,
    }
    sum_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# 2. 声学模态方案 B（预训练 WavLM-Base-Plus + 频谱辅助双流 + 真伪/加工/强度多任务）
# ==============================================================================
def fix_audio_length(wav: np.ndarray, target_len: int = 48000, is_train: bool = True) -> np.ndarray:
    """将任意 >=0.8s 音频对齐至 3.0s (48000 samples @ 16kHz)，同时使用抗 BGM 封顶归一化。"""
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.nan_to_num(wav.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(wav)
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n > target_len:
        st = random.randint(0, n - target_len) if is_train else (n - target_len) // 2
        wav = wav[st : st + target_len]
    elif n < target_len:
        # 循环拼接至 target_len，避免大段零填充产生能量截断伪影
        reps = (target_len + n - 1) // n
        wav = np.tile(wav, reps)[:target_len]
    # 抗 BGM RMS 响度归一化
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-8))
    if rms > 1e-4:
        wav = np.clip(wav * (0.08 / rms), -1.0, 1.0)
    return wav.astype(np.float32)


def augment_waveform_online(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """在线模拟真实社交转发压损（8kHz 电话窄带 / 32k AAC 低通截频 / 轻度噪声与增益抖动）。"""
    x = wav.copy()
    # 1. 20% 模拟电话 8kHz 窄带（下采样再插值回 16kHz，纯 numpy 毫秒级无 ffmpeg 阻塞）
    if random.random() < 0.20:
        half = x[::2]
        x = np.interp(np.arange(len(x)), np.arange(len(half)) * 2.0, half).astype(np.float32)
    # 2. 20% 模拟有损高频截断（3点滑动低通近似 32k AAC 频带压损）
    elif random.random() < 0.20:
        k = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        x = np.convolve(x, k, mode="same").astype(np.float32)
    # 3. 25% 轻度环境底噪 (SNR 20..35dB)
    if random.random() < 0.25:
        noise = np.random.randn(len(x)).astype(np.float32) * random.uniform(0.001, 0.006)
        x = np.clip(x + noise, -1.0, 1.0)
    # 4. 30% 随机音量抖动
    if random.random() < 0.30:
        x = np.clip(x * random.uniform(0.65, 1.35), -1.0, 1.0)
    return x


class AudioV3Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: Path, target_samples: int = 48000, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.target_samples = target_samples
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        path = resolve_path(self.data_root, str(r["file_path"]))
        wav, sr = sf.read(str(path), dtype="float32")
        if sr != 16000 and len(wav) > 0:
            new_len = max(1, int(round(len(wav) * 16000.0 / sr)))
            wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav if wav.ndim == 1 else wav.mean(axis=1)).astype(np.float32)
        wav = fix_audio_length(wav, self.target_samples, is_train=self.is_train)
        if self.is_train:
            wav = augment_waveform_online(wav, 16000)

        y_src = int(r["label"])
        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "unknown"))
        y_eff = AUDIO_EFFECT_TO_ID.get(eff, -1)
        y_str = AUDIO_STRENGTH_TO_ID.get(st, -1)
        return {
            "wav": torch.from_numpy(wav),
            "label": torch.tensor(y_src, dtype=torch.long),
            "effect": torch.tensor(y_eff, dtype=torch.long),
            "strength": torch.tensor(y_str, dtype=torch.long),
        }


class SpecAuxBranch(nn.Module):
    """纯 PyTorch 1D-STFT / 多尺度频谱辅助分支（捕捉高频声码器伪影与共振峰变调，ONNX 100% 标准卷积）。"""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, out_dim, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        h = self.net(wav.unsqueeze(1))
        mean_p = h.mean(dim=-1)
        std_p = torch.sqrt(h.var(dim=-1, unbiased=False) + 1e-6)
        return torch.cat([mean_p, std_p], dim=-1)


class SilverEyeAudioV3(nn.Module):
    """
    声学方案 B 双流多任务模型：
      - 主干：预训练 microsoft/wavlm-base-plus（冻结底层 6 层防过拟合设备噪声，微调高层 6 层 + 可学习层加权融合）
      - 辅助流：多尺度波形频谱卷积（捕捉高频声码器与变调细节）
      - 备用轻量模式 (spec_lite)：本机无 WavLM 权重冒烟时验证全链路与 ONNX 导出。
    """

    def __init__(self, backbone_name: str = "microsoft/wavlm-base-plus", embed_dim: int = 256, freeze_bottom_layers: int = 6):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_ssl = (backbone_name != "spec_lite")
        self.aux = SpecAuxBranch(out_dim=128)
        in_dim = 256  # aux mean+std

        if self.use_ssl:
            cfg = AutoConfig.from_pretrained(backbone_name, output_hidden_states=True)
            self.ssl = AutoModel.from_pretrained(backbone_name, config=cfg)
            if hasattr(self.ssl, "feature_extractor"):
                for p in self.ssl.feature_extractor.parameters():
                    p.requires_grad = False
            if hasattr(self.ssl, "encoder") and hasattr(self.ssl.encoder, "layers"):
                for i, layer in enumerate(self.ssl.encoder.layers):
                    if i < freeze_bottom_layers:
                        for p in layer.parameters():
                            p.requires_grad = False
            n_layers = int(cfg.num_hidden_layers) + 1
            self.layer_weights = nn.Parameter(torch.zeros(n_layers))
            in_dim += int(cfg.hidden_size) * 2
        else:
            self.ssl = None
            self.layer_weights = None

        self.proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(0.25)
        self.source_head = nn.Linear(embed_dim, 1)
        self.effect_head = nn.Linear(embed_dim, len(AUDIO_EFFECTS))
        self.strength_head = nn.Linear(embed_dim, len(AUDIO_STRENGTH_TO_ID))

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_aux = self.aux(wav)
        if self.use_ssl and self.ssl is not None:
            out = self.ssl(wav, output_hidden_states=True)
            hs = torch.stack(out.hidden_states, dim=0)  # [L, B, T, H]
            w = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            seq = (hs * w).sum(dim=0)  # [B, T, H]
            m = seq.mean(dim=1)
            s = torch.sqrt(seq.var(dim=1, unbiased=False) + 1e-6)
            f_in = torch.cat([m, s, f_aux], dim=-1)
        else:
            f_in = f_aux
        feat = self.proj(f_in)
        h = self.drop(feat)
        return {
            "feat_a": feat,
            "logit_source": self.source_head(h).squeeze(-1),
            "logit_effect": self.effect_head(h),
            "logit_strength": self.strength_head(h),
        }


@torch.no_grad()
def eval_audio_v3(model: SilverEyeAudioV3, df_eval: pd.DataFrame, data_root: Path, device: torch.device, batch_size: int = 32, num_workers: int = 4, th_alert: float = 0.5, th_watch: float = 0.35, temp: float = 1.0) -> Tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    ds = AudioV3Dataset(df_eval, data_root, is_train=False)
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

    clean_m = (df_eval["effect"].values == "source")
    edit_m = ~clean_m
    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    auc_clean = float(roc_auc_score(y[clean_m], probs[clean_m])) if clean_m.any() and len(set(y[clean_m])) == 2 else auc_all
    real_all_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_all_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0

    eff_gt = np.array([AUDIO_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_d06 = edit_m & (eff_gt >= 0)
    eff_acc_d06 = float((eff_pred[m_d06] == eff_gt[m_d06]).mean()) if m_d06.any() else 0.0
    str_gt = np.array([AUDIO_STRENGTH_TO_ID.get(str(s), -1) for s in df_eval["strength"].values])
    m_str = str_gt >= 0
    str_acc = float((str_pred[m_str] == str_gt[m_str]).mean()) if m_str.any() else 0.0

    by_source = {}
    for src, g in df_eval[clean_m].groupby("source"):
        pos = g.index.values
        pr, yl = probs[pos], g["label"].values
        d = {"n": int(len(g))}
        if (yl == 0).any():
            d["real_fpr_alert"] = round(float((pr[yl == 0] >= th_alert).mean()), 4)
        if (yl == 1).any():
            d["fake_tpr_alert"] = round(float((pr[yl == 1] >= th_alert).mean()), 4)
        by_source[str(src)] = d

    by_effect = {}
    for eff, g in df_eval[edit_m].groupby("effect"):
        pos = g.index.values
        pr, yl = probs[pos], g["label"].values
        d = {"n": int(len(g))}
        if (yl == 0).any():
            d["real_fpr_alert"] = round(float((pr[yl == 0] >= th_alert).mean()), 4)
            d["real_fpr_watch"] = round(float((pr[yl == 0] >= th_watch).mean()), 4)
        if (yl == 1).any():
            d["fake_tpr_alert"] = round(float((pr[yl == 1] >= th_alert).mean()), 4)
        by_effect[str(eff)] = d

    return {
        "auc_all": round(auc_all, 4),
        "auc_clean": round(auc_clean, 4),
        "real_fpr_alert": round(real_all_fpr, 4),
        "fake_tpr_alert": round(fake_all_tpr, 4),
        "d06_effect_acc": round(eff_acc_d06, 4),
        "strength_acc": round(str_acc, 4),
        "by_source": by_source,
        "by_effect": by_effect,
    }, logits


def export_audio_onnx(model: SilverEyeAudioV3, out_dir: Path) -> Dict[str, Any]:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav):
            o = self.m(wav)
            return o["feat_a"], o["logit_source"], o["logit_effect"], o["logit_strength"]

    w = Wrap(model.cpu()).eval()
    x1 = torch.randn(1, 48000) * 0.08
    fp32 = out_dir / "audio_branch_v3_fp32.onnx"
    int8 = out_dir / "audio_branch_v3_int8.onnx"
    try:
        torch.onnx.export(
            w, (x1,), str(fp32),
            input_names=["wav"],
            output_names=["feat_a", "logit_source", "logit_effect", "logit_strength"],
            dynamic_axes={"wav": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pts = [t.numpy() for t in w(x1)]
        orts = sess.run(None, {"wav": x1.numpy()})
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pts, orts))
        sess8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
        for _ in range(2):
            sess8.run(None, {"wav": x1.numpy()})
        t0 = time.perf_counter()
        for _ in range(5):
            sess8.run(None, {"wav": x1.numpy()})
        ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        return {
            "fp32_mb": round(fp32.stat().st_size / 1e6, 2),
            "int8_mb": round(int8.stat().st_size / 1e6, 2),
            "fp32_max_abs_diff": round(max_diff, 6),
            "cpu_int8_latency_ms": round(ms, 2),
        }
    except Exception as e:
        return {"export_warning": f"WavLM ONNX 导出需独立学生蒸馏或 dynamo 导出: {e}"}


def train_audio_stage(args, data_root: Path, device: torch.device, monitor: TrainingMonitor, unit_base: float) -> Dict[str, Any]:
    out_dir = data_root / "checkpoints/v3_cloud_candidates" / args.run_name / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_file = out_dir / "summary.json"
    if args.resume and sum_file.exists() and not args.smoke:
        monitor.log("[Audio] 检测到已完成 summary.json，跳过声学训练直接复用。")
        return json.loads(sum_file.read_text(encoding="utf-8"))

    df = pd.read_parquet(data_root / "03_splits_v3/audio_splits_v3.parquet")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_ca = df[df["split"] == "calib"].reset_index(drop=True)
    df_bl = df[df["split"] == "blind_test"].reset_index(drop=True)

    epochs = 1 if args.smoke else args.audio_epochs
    bs = 16 if args.smoke else args.audio_batch_size
    nw = 0 if args.smoke else args.num_workers
    if args.smoke:
        df_tr = df_tr.sample(min(len(df_tr), bs * 12), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(len(df_va), 128), random_state=42).reset_index(drop=True)

    bb_name = "spec_lite" if args.smoke else args.audio_backbone
    monitor.log(f"=== [Stage 2/3 声学方案B] backbone={bb_name} train={len(df_tr)} val={len(df_va)} ===")
    model = SilverEyeAudioV3(bb_name).to(device)
    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    monitor.log(f"  声学模型参数量: 总 {n_tot:.2f}M / 可训练 {n_tr:.2f}M")

    tr_loader = DataLoader(AudioV3Dataset(df_tr, data_root, is_train=True), batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.audio_lr, weight_decay=0.01)
    total_steps = max(1, len(tr_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1e9
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        t_ep = time.time()
        n_b = len(tr_loader)
        for step, b in enumerate(tr_loader, 1):
            wav = b["wav"].to(device, non_blocking=True)
            y_src = b["label"].to(device, non_blocking=True)
            y_eff = b["effect"].to(device, non_blocking=True)
            y_str = b["strength"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(wav)
                loss = 2.0 * F.binary_cross_entropy_with_logits(out["logit_source"], y_src.float())
                m_eff = y_eff >= 0
                if m_eff.any():
                    loss = loss + 0.9 * F.cross_entropy(out["logit_effect"][m_eff], y_eff[m_eff], label_smoothing=0.05)
                m_str = y_str >= 0
                if m_str.any():
                    loss = loss + 0.5 * F.cross_entropy(out["logit_strength"][m_str], y_str[m_str])

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                old_s = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

            tot_loss += float(loss.item())
            steps += 1
            if step == 1 or step % 20 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step("audio", f"方案B · 声学多任务 ({bb_name.split('/')[-1]})", ep, epochs, step, n_b, loss=tot_loss / steps, lr=optimizer.param_groups[0]["lr"], iter_speed=f"{spd:.1f} wav/s", unit_base=unit_base)

        val_m, _ = eval_audio_v3(model, df_va, data_root, device, batch_size=bs * 2, num_workers=nw)
        avg_loss = round(tot_loss / max(1, steps), 4)
        score = val_m["auc_all"] + 0.35 * val_m["d06_effect_acc"] - 1.2 * val_m["real_fpr_alert"]
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch("audio", {"epoch": ep, "train_loss": avg_loss, "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        ais_fpr = val_m["by_source"].get("AISHELL-1", {}).get("real_fpr_alert", "-")
        vits_tpr = val_m["by_source"].get("VITS-fanchen-C", {}).get("fake_tpr_alert", "-")
        bgm_fpr = val_m["by_effect"].get("music", {}).get("real_fpr_alert", "-")
        monitor.log(f"[Audio Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} (clean={val_m['auc_clean']:.4f}) | 真人误报={val_m['real_fpr_alert']:.2%} | AISHELL误报={ais_fpr} VITS检出={vits_tpr} BGM误报={bgm_fpr} | 加工准={val_m['d06_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": bb_name, "epoch": ep, "state_dict": best_state}, out_dir / "best_audio_v3.pt")

    model.load_state_dict(best_state)
    model.to(device)
    calib_info = {"temperature": 1.0, "th_alert": 0.5, "th_watch": 0.35}
    if not args.smoke:
        _, cal_logits = eval_audio_v3(model, df_ca, data_root, device, batch_size=bs * 2, num_workers=nw)
        calib_info = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.03, watch_fpr=0.10)
        monitor.log(f"[Audio Calib] T={calib_info['temperature']} th_alert={calib_info['th_alert']} th_watch={calib_info['th_watch']}")

    val_cal, _ = eval_audio_v3(model, df_va, data_root, device, batch_size=bs * 2, num_workers=nw, th_alert=calib_info["th_alert"], th_watch=calib_info["th_watch"], temp=calib_info["temperature"])
    blind_res = None
    if args.unlock_blind and not args.smoke:
        blind_res, _ = eval_audio_v3(model, df_bl, data_root, device, batch_size=bs * 2, num_workers=nw, th_alert=calib_info["th_alert"], th_watch=calib_info["th_watch"], temp=calib_info["temperature"])
    onnx_info = export_audio_onnx(model, out_dir)
    monitor.log(f"[Audio ONNX] {onnx_info}")

    res = {
        "backbone": bb_name,
        "params_m": round(n_tot, 2),
        "calib": calib_info,
        "val_calibrated": val_cal,
        "blind_test": blind_res,
        "onnx": onnx_info,
        "history": history,
    }
    sum_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# 3. 文本模态方案 B 满血版（云端默认 hfl/rbt3 38M + 滑窗防藏尾钩 + 4 任务头）
# ==============================================================================
def train_text_stage(args, data_root: Path, device: torch.device, monitor: TrainingMonitor, unit_base: float) -> Dict[str, Any]:
    out_dir = data_root / "checkpoints/v3_cloud_candidates" / args.run_name / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_file = out_dir / "summary.json"
    if args.resume and sum_file.exists() and not args.smoke:
        monitor.log("[Text] 检测到已完成 summary.json，跳过文本训练直接复用。")
        return json.loads(sum_file.read_text(encoding="utf-8"))

    df = pd.read_parquet(data_root / "03_splits_v3/text_splits_v3.parquet")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_ca = df[df["split"] == "calib"].reset_index(drop=True)
    df_bl = df[df["split"] == "blind_test"].reset_index(drop=True)

    epochs = 1 if args.smoke else args.text_epochs
    bs = 32 if args.smoke else args.text_batch_size
    if args.smoke:
        df_tr = df_tr.sample(min(len(df_tr), bs * 15), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(len(df_va), 200), random_state=42).reset_index(drop=True)

    local_mini = data_root / ".cache/text_models/minirbt-h256"
    bb_src = str(local_mini) if (args.smoke and local_mini.exists()) else args.text_backbone
    monitor.log(f"=== [Stage 3/3 文本方案B] backbone={bb_src} train={len(df_tr)} val={len(df_va)} ===")

    tok = AutoTokenizer.from_pretrained(bb_src)
    model = SilverEyeTextV3(bb_src).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"  文本模型参数量: {n_params:.2f}M | vocab={tok.vocab_size}")

    tr_loader = DataLoader(TextV3Dataset(df_tr, tok, max_len=256, is_train=True), batch_size=bs, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.text_lr, weight_decay=0.01)
    total_steps = max(1, len(tr_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)
    amp_dtype = make_amp_dtype(device)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pos_w = torch.tensor([1.35], dtype=torch.float32, device=device)

    best_score = -1e9
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, steps = 0.0, 0
        t_ep = time.time()
        n_b = len(tr_loader)
        for step, b in enumerate(tr_loader, 1):
            ids = b["input_ids"].to(device, non_blocking=True)
            mask = b["attention_mask"].to(device, non_blocking=True)
            y_rk = b["risk_label"].to(device, non_blocking=True)
            y_ft = b["fraud_type"].to(device, non_blocking=True)
            y_sc = b["scene_label"].to(device, non_blocking=True)
            y_ai = b["ai_text_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(ids, mask)
                loss = 1.8 * F.binary_cross_entropy_with_logits(out["logit_risk"], y_rk.float(), pos_weight=pos_w)
                m_ft = y_ft >= 0
                if m_ft.any():
                    loss = loss + 1.0 * F.cross_entropy(out["logit_fraud_type"][m_ft], y_ft[m_ft], label_smoothing=0.05)
                m_sc = y_sc >= 0
                if m_sc.any():
                    loss = loss + 0.9 * F.cross_entropy(out["logit_scene"][m_sc], y_sc[m_sc], label_smoothing=0.05)
                m_ai = y_ai >= 0
                if m_ai.any():
                    loss = loss + 0.4 * F.binary_cross_entropy_with_logits(out["logit_ai_text"][m_ai], y_ai[m_ai].float())

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_s = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            tot_loss += float(loss.item())
            steps += 1
            if step == 1 or step % 20 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step("text", f"方案B · 文本满血多任务 ({Path(bb_src).name})", ep, epochs, step, n_b, loss=tot_loss / steps, lr=optimizer.param_groups[0]["lr"], iter_speed=f"{spd:.1f} txt/s", unit_base=unit_base)

        val_m = evaluate_text_split(model, tok, df_va, device, max_len=256, tag=f"VAL Ep {ep}")
        ep_probes = evaluate_probes(model, tok, data_root / "03_splits_v3/text_adversarial_probes.jsonl", device, max_len=256, risk_thresh=0.5)
        avg_loss = round(tot_loss / max(1, steps), 4)
        score = val_m["risk_f1"] + 0.4 * val_m["fraud_type_acc"] + 0.4 * val_m["scene_acc"] - 1.5 * val_m["risk_fpr"]
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(
            "text",
            {
                "epoch": ep,
                "train_loss": avg_loss,
                "risk_auc": val_m["risk_auc"],
                "composite": round(float(val_m["risk_f1"] * 0.5 + val_m["fraud_type_acc"] * 0.25 + val_m["scene_acc"] * 0.25), 4),
            },
            unit_after=unit_base + ep,
        )
        monitor.log(f"[Text Ep {ep}/{epochs}] AUC={val_m['risk_auc']:.4f} F1={val_m['risk_f1']:.4f} FPR={val_m['risk_fpr']:.2%} | 套路={val_m['fraud_type_acc']:.1%} 场景={val_m['scene_acc']:.1%} | 40探针={ep_probes.get('tp',0)}/22 误报={ep_probes.get('fp',0)}/18")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": bb_src, "epoch": ep, "state_dict": best_state}, out_dir / "best_text_v3.pt")

    model.load_state_dict(best_state)
    model.to(device)
    tok.save_pretrained(str(out_dir / "tokenizer"))
    best_th = 0.5
    if not args.smoke:
        cal_out = predict_texts_sliding(model, tok, df_ca["text"].astype(str).tolist(), device, max_len=256)
        yc, pc = df_ca["risk_label"].values, cal_out["prob_risk"]
        best_f1 = -1.0
        for th in np.linspace(0.25, 0.85, 61):
            pr = (pc >= th).astype(int)
            fpr_c = ((pr == 1) & (yc == 0)).sum() / max(1, (yc == 0).sum())
            f1_c = f1_score(yc, pr, zero_division=0)
            if fpr_c <= 0.025 and f1_c > best_f1:
                best_f1, best_th = f1_c, float(th)
        monitor.log(f"[Text Calib] th={best_th:.2f} (FPR<=2.5%)")

    val_cal = evaluate_text_split(model, tok, df_va, device, max_len=256, risk_thresh=best_th, tag="VAL_CALIB")
    probes_res = evaluate_probes(model, tok, data_root / "03_splits_v3/text_adversarial_probes.jsonl", device, max_len=256, risk_thresh=best_th)
    blind_res = evaluate_text_split(model, tok, df_bl, device, max_len=256, risk_thresh=best_th, tag="BLIND_TEST") if (args.unlock_blind and not args.smoke) else None
    onnx_info = export_text_onnx(model, tok, out_dir, max_len=256)

    res = {
        "backbone": bb_src,
        "params_m": round(n_params, 2),
        "calib_threshold": round(best_th, 3),
        "val_calibrated": val_cal,
        "probes_40": probes_res,
        "blind_test": blind_res,
        "onnx": onnx_info,
        "history": history,
    }
    sum_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main():
    parser = argparse.ArgumentParser(description="SilverEye-Base v3 云端三模态方案 B 统一训练引擎")
    parser.add_argument("--data-root", default=str(SCRIPT_ROOT))
    parser.add_argument("--run-name", default="v3_planB_cloud")
    parser.add_argument("--stages", default="vision,audio,text", help="逗号分隔：vision,audio,text")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="本机 1 分钟全链路三模态冒烟验证")
    parser.add_argument("--unlock-blind", action="store_true", help="仅全部冻结后解锁 blind_test 验收")
    parser.add_argument("--monitor-port", type=int, default=6006)
    parser.add_argument("--public-tunnel", action="store_true")
    parser.add_argument("--num-workers", type=int, default=6)
    # 视觉超参
    parser.add_argument("--vision-backbone", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--vision-epochs", type=int, default=10)
    parser.add_argument("--vision-batch-size", type=int, default=64)
    parser.add_argument("--vision-lr", type=float, default=1.5e-4)
    # 声学超参
    parser.add_argument("--audio-backbone", default="microsoft/wavlm-base-plus")
    parser.add_argument("--audio-epochs", type=int, default=10)
    parser.add_argument("--audio-batch-size", type=int, default=32)
    parser.add_argument("--audio-lr", type=float, default=5e-5)
    # 文本超参
    parser.add_argument("--text-backbone", default="hfl/rbt3")
    parser.add_argument("--text-epochs", type=int, default=6)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--text-lr", type=float, default=3e-5)
    args = parser.parse_args()

    random.seed(20261216)
    np.random.seed(20261216)
    torch.manual_seed(20261216)

    data_root = Path(args.data_root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    total_units = (
        (1 if args.smoke else args.vision_epochs) * ("vision" in stages)
        + (1 if args.smoke else args.audio_epochs) * ("audio" in stages)
        + (1 if args.smoke else args.text_epochs) * ("text" in stages)
    )

    mon_dir = data_root / "reports" / f"v3_cloud_live_{args.run_name}"
    monitor = TrainingMonitor(
        report_dir=mon_dir,
        port=args.monitor_port if args.monitor_port > 0 else 6006,
        enable_web=(args.monitor_port > 0),
        enable_tunnel=args.public_tunnel,
        total_units=max(1, total_units),
    )
    monitor.start()
    monitor.set_config({
        "运行名": args.run_name,
        "训练阶段": " -> ".join(stages),
        "设备 / 精度": f"{torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} ({make_amp_dtype(device)})",
        "视觉底座": f"{'convnext_atto(smoke)' if args.smoke else args.vision_backbone} ({args.vision_epochs}ep)",
        "声学底座": f"{'spec_lite(smoke)' if args.smoke else args.audio_backbone} ({args.audio_epochs}ep)",
        "文本底座": f"{'minirbt-h256(smoke)' if args.smoke else args.text_backbone} ({args.text_epochs}ep)",
        "隔离原则": "三模态独立训练与导出，绝不混入文案特征污染音画",
    })

    t0 = time.time()
    all_res: Dict[str, Any] = {"run_name": args.run_name, "smoke": args.smoke, "stages": {}}
    bench: Dict[str, Any] = {}
    unit_cursor = 0.0

    try:
        if "vision" in stages:
            vr = train_vision_stage(args, data_root, device, monitor, unit_cursor)
            all_res["stages"]["vision"] = vr
            unit_cursor += (1 if args.smoke else args.vision_epochs)
            vc = vr["val_calibrated"]
            bench["视觉 Val AUC / 真人误报"] = f"{vc['auc_all']} / {vc['real_fpr_alert']:.2%}"
            bench["视觉 加工识别准 / ONNX"] = f"{vc['d03_effect_acc']:.1%} / INT8 {vr['onnx'].get('int8_mb','-')}MB"
            monitor.set_benchmarks(dict(bench))

        if "audio" in stages:
            ar = train_audio_stage(args, data_root, device, monitor, unit_cursor)
            all_res["stages"]["audio"] = ar
            unit_cursor += (1 if args.smoke else args.audio_epochs)
            ac = ar["val_calibrated"]
            bench["声学 Val AUC / 真人误报"] = f"{ac['auc_all']} / {ac['real_fpr_alert']:.2%}"
            bench["声学 加工识别准"] = f"{ac['d06_effect_acc']:.1%}"
            monitor.set_benchmarks(dict(bench))

        if "text" in stages:
            tr = train_text_stage(args, data_root, device, monitor, unit_cursor)
            all_res["stages"]["text"] = tr
            unit_cursor += (1 if args.smoke else args.text_epochs)
            tc = tr["val_calibrated"]
            pr = tr["probes_40"]
            bench["文本 Val AUC / F1"] = f"{tc['risk_auc']} / {tc['risk_f1']}"
            bench["文本 40涉老探针 (命中/误报)"] = f"{pr.get('tp',0)}/22 命中 | {pr.get('fp',0)}/18 误报"
            bench["文本 ONNX INT8"] = f"{tr['onnx'].get('int8_mb','-')}MB ({tr['onnx'].get('cpu_int8_latency_ms','-')}ms)"
            monitor.set_benchmarks(dict(bench))

        all_res["elapsed_sec"] = round(time.time() - t0, 1)
        out_summary = data_root / "reports" / f"v3_cloud_summary_{args.run_name}.json"
        out_summary.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
        monitor.set_status("done", stage_label="三模态方案 B 云端训练已全部完成", progress=1.0)
        monitor.log(f"[ALL DONE] 总耗时 {all_res['elapsed_sec']}s -> {out_summary}")
    except Exception as e:
        monitor.set_status("error", stage_label=f"异常中断: {e}")
        monitor.log(f"[ERROR] {e}")
        raise
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
