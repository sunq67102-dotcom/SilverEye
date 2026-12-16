"""
SilverEye-Base v3-lite 本地端侧全量知识蒸馏训练引擎（RTX 3050 8GB 满血适配）。

核心架构：
  - 利用云端刚训完的 v3-pro 双神级教师模型（ConvNeXt-Small+NPR / WavLM-Base-Plus+频谱）：
    1) 先在本地 GPU 对全量训练集离线提取 1 次教师软标签与 256 维嵌入特征（缓存为 .npz，支持断点复用）；
    2) 释放教师显存，将 8GB GPU 100% 留给端侧超轻量学生做“真标签 + 软概率 KD + 256维表示 Cosine 对齐 + 10类加工多任务”联合微调：
       * 视觉学生 v3-lite：ConvNeXt-Atto (3.37M, 本地已缓存) + NPRLiteBranch（总 ~3.7M，INT8 ~4.5 MB，CPU ~15ms）
       * 声学学生 v3-lite：SilverEyeAudioLiteV3（可学习多分辨率时频 ResNet-SE + 原始波形高频双流，总 ~2.0M，FP32 ~8 MB / INT8 ~2.5 MB，CPU ~18ms）
    3) 独立 calib 集温度缩放与阈值标定 + 零误差 ONNX 导出（绝不触碰 blind_test）。
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"D:\SilverEye-Workspace")
os.environ["SILVEREYE_ROOT"] = str(ROOT)
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["TORCH_HOME"] = str(ROOT / ".cache/torch")
os.environ["TEMP"] = str(ROOT / ".cache/tmp")
os.environ["TMP"] = str(ROOT / ".cache/tmp")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import WavLMConfig, WavLMModel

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
    AudioV3Dataset,
    SilverEyeAudioV3,
    SilverEyeVisionV3,
    SpecAuxBranch,
    VisionV3Dataset,
    eval_audio_v3,
    eval_vision_v3,
    export_vision_onnx,
    fit_temperature_and_thresholds,
    fix_audio_length,
    make_amp_dtype,
    resolve_path,
)

PRO_DIR = ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g"
OUT_ROOT = ROOT / "checkpoints/v3_lite_candidates/v3_lite_full"


# ==============================================================================
# 1. 端侧轻量声学学生网络 SilverEyeAudioLiteV3（~2.0M，100% 纯实数卷积，ONNX 零兼容坑）
# ==============================================================================
class SEBlock2d(nn.Module):
    def __init__(self, ch: int, r: int = 4):
        super().__init__()
        mid = max(8, ch // r)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class ResSEBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock2d(out_ch)
        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.shortcut(x))


class SilverEyeAudioLiteV3(nn.Module):
    """
    v3-lite 端侧声学双流轻量学生模型（约 2.0M 参数）：
      - 流 A：双尺度可学习实数滤波组（长窗 25ms 抓谐波共振峰 + 短窗 8ms 抓声码器脉冲伪影）
              -> log1p 幅度时频图 [B, 2, 64, 300] -> 4 Stage 2D ResNet-SE -> 注意力统计池化
      - 流 B：SpecAuxBranch 原始波形高频支路（与 v3-pro 一脉相承）
      - 投影至 256 维 feat_a（与 WavLM 教师 256 维嵌入直接做 Cosine 蒸馏对齐）+ 三独立多任务头
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.backbone_name = "audio_lite_dualspec_se"
        # 可学习双尺度实数滤波器组（等效时频前端，100% 标准 Conv1d 保证 ONNX 零误差）
        self.fb_long = nn.Conv1d(1, 64, kernel_size=400, stride=160, padding=200, bias=False)
        self.fb_short = nn.Conv1d(1, 64, kernel_size=128, stride=160, padding=64, bias=False)
        self.fb_norm = nn.InstanceNorm2d(2, affine=True)

        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResSEBlock2d(32, 48, (2, 2)), ResSEBlock2d(48, 48))
        self.stage2 = nn.Sequential(ResSEBlock2d(48, 96, (2, 2)), ResSEBlock2d(96, 96))
        self.stage3 = nn.Sequential(ResSEBlock2d(96, 160, (2, 2)), ResSEBlock2d(160, 160))
        self.stage4 = nn.Sequential(ResSEBlock2d(160, 224, (2, 2)), ResSEBlock2d(224, 224))
        # 注意力统计池化
        self.att = nn.Sequential(
            nn.Conv1d(224, 64, 1),
            nn.Tanh(),
            nn.Conv1d(64, 224, 1),
        )

        # 流 B：多尺度原始波形高频残差支路
        self.aux = SpecAuxBranch(out_dim=128)

        in_dim = 224 * 2 + 256
        self.proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(0.22)
        self.source_head = nn.Linear(embed_dim, 1)
        self.effect_head = nn.Linear(embed_dim, len(AUDIO_EFFECTS))
        self.strength_head = nn.Linear(embed_dim, len(AUDIO_STRENGTH_TO_ID))

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = wav.unsqueeze(1)
        # 对齐时间帧长
        f_long = torch.log1p(torch.abs(self.fb_long(x1)) * 12.0)
        f_short = torch.log1p(torch.abs(self.fb_short(x1)) * 12.0)
        t_min = min(f_long.size(-1), f_short.size(-1))
        spec2 = torch.stack([f_long[:, :, :t_min], f_short[:, :, :t_min]], dim=1)  # [B, 2, 64, T]
        spec2 = self.fb_norm(spec2)

        h = self.stem(spec2)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)  # [B, 224, F', T']
        seq = h.mean(dim=2)  # [B, 224, T']
        w = F.softmax(self.att(seq), dim=-1)
        m = (seq * w).sum(dim=-1)
        v = ((seq - m.unsqueeze(-1)) ** 2 * w).sum(dim=-1).clamp_min(1e-6)
        s = torch.sqrt(v)

        f_aux = self.aux(wav)  # [B, 256]
        feat = self.proj(torch.cat([m, s, f_aux], dim=-1))
        z = self.drop(feat)
        return {
            "feat_a": feat,
            "logit_source": self.source_head(z).squeeze(-1),
            "logit_effect": self.effect_head(z),
            "logit_strength": self.strength_head(z),
        }


def load_pro_audio_teacher(pt_path: Path, device: torch.device) -> SilverEyeAudioV3:
    """纯离线构造 v3-pro WavLM-Base-Plus 教师模型并加载已训好权重。"""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    mdl = SilverEyeAudioV3(backbone_name="spec_lite")
    wcfg = WavLMConfig(
        vocab_size=32, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
        intermediate_size=3072, num_buckets=320, max_bucket_distance=800,
        feat_extract_norm="group", feat_extract_activation="gelu",
        conv_dim=(512, 512, 512, 512, 512, 512, 512),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        conv_bias=False, num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16,
        do_stable_layer_norm=False, apply_spec_augment=False, layerdrop=0.0,
        output_hidden_states=True,
    )
    mdl.use_ssl = True
    mdl.ssl = WavLMModel(wcfg)
    mdl.layer_weights = nn.Parameter(torch.zeros(13))
    mdl.proj = nn.Sequential(nn.Linear(256 + 768 * 2, 256), nn.LayerNorm(256), nn.GELU())
    mdl.load_state_dict(ckpt["state_dict"], strict=True)
    return mdl.to(device).eval()


# ==============================================================================
# 2. 离线教师软标签与特征缓存提取
# ==============================================================================
class KDDatasetWrapper(Dataset):
    """在标准训练数据集之上，附加离线缓存的教师软标签与 256 维嵌入。"""

    def __init__(self, base_ds: Dataset, kd_npz: Dict[str, np.ndarray]):
        self.base_ds = base_ds
        self.t_feat = kd_npz["feat"]
        self.t_src = kd_npz["logit_source"]
        self.t_eff = kd_npz["logit_effect"]
        self.t_str = kd_npz["logit_strength"]

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.base_ds[idx]
        item["t_feat"] = torch.from_numpy(self.t_feat[idx].astype(np.float32))
        item["t_src"] = torch.tensor(float(self.t_src[idx]), dtype=torch.float32)
        item["t_eff"] = torch.from_numpy(self.t_eff[idx].astype(np.float32))
        item["t_str"] = torch.from_numpy(self.t_str[idx].astype(np.float32))
        return item


def extract_vision_teacher_kd(df_tr: pd.DataFrame, cache_path: Path, device: torch.device, monitor: TrainingMonitor, num_workers: int = 4) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        data = dict(np.load(cache_path))
        if len(data["logit_source"]) == len(df_tr):
            monitor.log(f"[Vision KD] 复用已缓存教师软标签: {cache_path} (n={len(df_tr)})")
            return data

    monitor.log(f"[Vision KD] 离线提取 v3-pro 视觉教师特征与软标签 (n={len(df_tr)})...")
    pt_p = PRO_DIR / "vision/best_vision_v3.pt"
    ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
    teacher = SilverEyeVisionV3(backbone_name=str(ckpt["backbone"]), pretrained=False).to(device)
    teacher.load_state_dict(ckpt["state_dict"], strict=True)
    teacher.eval()

    ds = VisionV3Dataset(df_tr, ROOT, img_size=224, is_train=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    feats, l_src, l_eff, l_str = [], [], [], []
    amp_dtype = make_amp_dtype(device)
    t0 = time.time()
    with torch.no_grad():
        for i, b in enumerate(loader, 1):
            img = b["img"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                o = teacher(img)
            feats.append(o["feat_v"].float().cpu().numpy().astype(np.float16))
            l_src.append(o["logit_source"].float().cpu().numpy().astype(np.float32))
            l_eff.append(o["logit_effect"].float().cpu().numpy().astype(np.float16))
            l_str.append(o["logit_strength"].float().cpu().numpy().astype(np.float16))
            if i % 60 == 0 or i == len(loader):
                monitor.log(f"  [Vision KD] {i}/{len(loader)} ({time.time()-t0:.1f}s)")

    out = {
        "feat": np.concatenate(feats, axis=0),
        "logit_source": np.concatenate(l_src, axis=0),
        "logit_effect": np.concatenate(l_eff, axis=0),
        "logit_strength": np.concatenate(l_str, axis=0),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    monitor.log(f"[Vision KD] 教师缓存落盘完毕 ({cache_path.stat().st_size/1e6:.1f} MB, 耗时 {time.time()-t0:.1f}s)")
    return out


def extract_audio_teacher_kd(df_tr: pd.DataFrame, cache_path: Path, device: torch.device, monitor: TrainingMonitor, num_workers: int = 4) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        data = dict(np.load(cache_path))
        if len(data["logit_source"]) == len(df_tr):
            monitor.log(f"[Audio KD] 复用已缓存教师软标签: {cache_path} (n={len(df_tr)})")
            return data

    monitor.log(f"[Audio KD] 离线提取 v3-pro WavLM 教师特征与软标签 (n={len(df_tr)})...")
    teacher = load_pro_audio_teacher(PRO_DIR / "audio/best_audio_v3.pt", device)
    ds = AudioV3Dataset(df_tr, ROOT, target_samples=48000, is_train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    feats, l_src, l_eff, l_str = [], [], [], []
    amp_dtype = make_amp_dtype(device)
    t0 = time.time()
    with torch.no_grad():
        for i, b in enumerate(loader, 1):
            wav = b["wav"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                o = teacher(wav)
            feats.append(o["feat_a"].float().cpu().numpy().astype(np.float16))
            l_src.append(o["logit_source"].float().cpu().numpy().astype(np.float32))
            l_eff.append(o["logit_effect"].float().cpu().numpy().astype(np.float16))
            l_str.append(o["logit_strength"].float().cpu().numpy().astype(np.float16))
            if i % 80 == 0 or i == len(loader):
                monitor.log(f"  [Audio KD] {i}/{len(loader)} ({time.time()-t0:.1f}s)")

    out = {
        "feat": np.concatenate(feats, axis=0),
        "logit_source": np.concatenate(l_src, axis=0),
        "logit_effect": np.concatenate(l_eff, axis=0),
        "logit_strength": np.concatenate(l_str, axis=0),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    monitor.log(f"[Audio KD] 教师缓存落盘完毕 ({cache_path.stat().st_size/1e6:.1f} MB, 耗时 {time.time()-t0:.1f}s)")
    return out


# ==============================================================================
# 3. 蒸馏损失工具
# ==============================================================================
def kd_bce_loss(s_logit: torch.Tensor, t_logit: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    t_prob = torch.sigmoid(t_logit / temp)
    return F.binary_cross_entropy_with_logits(s_logit / temp, t_prob) * (temp * temp)


def kd_kl_loss(s_logit: torch.Tensor, t_logit: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    log_p = F.log_softmax(s_logit / temp, dim=-1)
    q = F.softmax(t_logit / temp, dim=-1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temp * temp)


def kd_cosine_loss(s_feat: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(s_feat, t_feat, dim=-1)).mean()


def export_audio_lite_onnx(model: SilverEyeAudioLiteV3, out_dir: Path) -> Dict[str, Any]:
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
    x2 = torch.randn(1, 48000) * 0.05
    fp32 = out_dir / "audio_branch_v3_fp32.onnx"
    int8 = out_dir / "audio_branch_v3_int8.onnx"
    torch.onnx.export(
        w, (x1,), str(fp32),
        input_names=["wav"],
        output_names=["feat_a", "logit_source", "logit_effect", "logit_strength"],
        dynamic_axes={"wav": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), op_types_to_quantize=["MatMul", "Gemm", "Conv"], weight_type=QuantType.QUInt8)

    sess_fp = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for x in (x1, x2):
        with torch.no_grad():
            pts = [t.numpy() for t in w(x)]
        orts = sess_fp.run(None, {"wav": x.numpy()})
        max_diff = max(max_diff, max(float(np.max(np.abs(a - b))) for a, b in zip(pts, orts)))
    assert max_diff < 1e-3, f"AudioLite ONNX FP32 diff too large: {max_diff}"

    # 比较 FP32 与 INT8 延迟和一致性
    sess_i8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    o_fp = sess_fp.run(None, {"wav": x1.numpy()})
    o_i8 = sess_i8.run(None, {"wav": x1.numpy()})
    int8_logit_diff = float(np.max(np.abs(o_fp[1] - o_i8[1])))

    for _ in range(3):
        sess_fp.run(None, {"wav": x1.numpy()})
    t0 = time.perf_counter()
    for _ in range(10):
        sess_fp.run(None, {"wav": x1.numpy()})
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    for _ in range(3):
        sess_i8.run(None, {"wav": x1.numpy()})
    t0 = time.perf_counter()
    for _ in range(10):
        sess_i8.run(None, {"wav": x1.numpy()})
    int8_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    return {
        "fp32_mb": round(fp32.stat().st_size / 1e6, 2),
        "int8_mb": round(int8.stat().st_size / 1e6, 2),
        "fp32_max_abs_diff": round(max_diff, 6),
        "int8_logit_diff": round(int8_logit_diff, 4),
        "cpu_fp32_latency_ms": round(fp32_ms, 2),
        "cpu_int8_latency_ms": round(int8_ms, 2),
    }


# ==============================================================================
# 4. 视觉 v3-lite 蒸馏训练阶段
# ==============================================================================
def train_vision_lite(args, device: torch.device, monitor: TrainingMonitor, unit_base: float) -> Dict[str, Any]:
    out_dir = OUT_ROOT / "vision"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_file = out_dir / "summary.json"
    if args.resume and sum_file.exists() and not args.smoke:
        monitor.log("[Vision-Lite] 检测到已完成 summary.json，跳过视觉训练直接复用。")
        return json.loads(sum_file.read_text(encoding="utf-8"))

    df = pd.read_parquet(ROOT / "03_splits_v3/vision_splits_v3.parquet")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_ca = df[df["split"] == "calib"].reset_index(drop=True)

    epochs = 1 if args.smoke else args.vision_epochs
    bs = 32 if args.smoke else args.vision_batch_size
    if args.smoke:
        df_tr = df_tr.sample(min(len(df_tr), bs * 10), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(len(df_va), 200), random_state=42).reset_index(drop=True)
        df_ca = df_ca.sample(min(len(df_ca), 200), random_state=42).reset_index(drop=True)

    cache_p = OUT_ROOT / "teacher_cache" / ("vision_kd_smoke.npz" if args.smoke else "vision_kd_train.npz")
    kd_data = extract_vision_teacher_kd(df_tr, cache_p, device, monitor, num_workers=args.num_workers)

    monitor.log(f"=== [Stage 1/2 v3-lite 视觉蒸馏] backbone=convnext_atto.d2_in1k+NPR train={len(df_tr)} val={len(df_va)} ===")
    model = SilverEyeVisionV3(backbone_name="convnext_atto.d2_in1k", pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"  v3-lite 视觉参数量: {n_params:.2f}M")

    tr_ds = KDDatasetWrapper(VisionV3Dataset(df_tr, ROOT, img_size=224, is_train=True), kd_data)
    tr_loader = DataLoader(
        tr_ds, batch_size=bs, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.num_workers > 0),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.vision_lr, weight_decay=0.02)
    total_steps = max(1, len(tr_loader) * epochs)
    warmup = max(1, int(total_steps * 0.08))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st / warmup) if st < warmup else 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )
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
            t_feat = b["t_feat"].to(device, non_blocking=True)
            t_src = b["t_src"].to(device, non_blocking=True)
            t_eff = b["t_eff"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                o = model(img)
                # 硬标签 + 软教师蒸馏 + 特征对齐
                loss_hard = 1.4 * F.binary_cross_entropy_with_logits(o["logit_source"], y_src.float())
                loss_kd_src = 1.0 * kd_bce_loss(o["logit_source"], t_src, temp=2.0)
                loss_kd_feat = 0.5 * kd_cosine_loss(o["feat_v"], t_feat)
                loss = loss_hard + loss_kd_src + loss_kd_feat

                m_e = y_eff >= 0
                if m_e.any():
                    loss = loss + 0.55 * F.cross_entropy(o["logit_effect"][m_e], y_eff[m_e], label_smoothing=0.05)
                    loss = loss + 0.35 * kd_kl_loss(o["logit_effect"][m_e], t_eff[m_e], temp=2.0)
                m_s = y_str >= 0
                if m_s.any():
                    loss = loss + 0.35 * F.cross_entropy(o["logit_strength"][m_s], y_str[m_s], label_smoothing=0.05)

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
                monitor.update_step(
                    "vision", "v3-lite · 视觉教师蒸馏 (convnext_atto+NPR)", ep, epochs, step, n_b,
                    loss=tot_loss / steps, lr=optimizer.param_groups[0]["lr"], iter_speed=f"{spd:.1f} img/s", unit_base=unit_base,
                )

        val_m, _ = eval_vision_v3(model, df_va, ROOT, device, batch_size=bs * 2, num_workers=0)
        avg_loss = round(tot_loss / max(1, steps), 4)
        score = val_m["auc_all"] + 0.35 * val_m["d03_effect_acc"] - 1.5 * val_m["real_fpr_alert"]
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch("vision", {"epoch": ep, "train_loss": avg_loss, "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        monitor.log(f"[Vision-Lite Ep {ep}/{epochs}] loss={avg_loss:.4f} | AUC={val_m['auc_all']:.4f} (clean={val_m['auc_clean']:.4f}) | 真人误报={val_m['real_fpr_alert']:.2%} AI检出={val_m['fake_tpr_alert']:.2%} | D03加工准={val_m['d03_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": "convnext_atto.d2_in1k", "epoch": ep, "state_dict": best_state}, out_dir / "best_vision_v3.pt")

    model.load_state_dict(best_state)
    model.to(device)
    _, cal_logits = eval_vision_v3(model, df_ca, ROOT, device, batch_size=bs * 2, num_workers=0)
    cal = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.015, watch_fpr=0.04)
    val_cal, _ = eval_vision_v3(model, df_va, ROOT, device, batch_size=bs * 2, num_workers=0, temp=cal["temperature"], th_alert=cal["th_alert"], th_watch=cal["th_watch"])
    monitor.log(f"[Vision-Lite Calib] T={cal['temperature']} alert={cal['th_alert']} watch={cal['th_watch']} -> VAL AUC={val_cal['auc_all']} FPR={val_cal['real_fpr_alert']:.2%} TPR={val_cal['fake_tpr_alert']:.2%}")
    onnx_info = export_vision_onnx(model, out_dir)
    monitor.log(f"[Vision-Lite ONNX] {onnx_info}")

    res = {
        "backbone": "convnext_atto.d2_in1k",
        "params_m": round(n_params, 2),
        "calib": cal,
        "val_calibrated": val_cal,
        "onnx": onnx_info,
        "history": history,
    }
    sum_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# 5. 声学 v3-lite 蒸馏训练阶段
# ==============================================================================
def train_audio_lite(args, device: torch.device, monitor: TrainingMonitor, unit_base: float) -> Dict[str, Any]:
    out_dir = OUT_ROOT / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_file = out_dir / "summary.json"
    if args.resume and sum_file.exists() and not args.smoke:
        monitor.log("[Audio-Lite] 检测到已完成 summary.json，跳过声学训练直接复用。")
        return json.loads(sum_file.read_text(encoding="utf-8"))

    df = pd.read_parquet(ROOT / "03_splits_v3/audio_splits_v3.parquet")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_ca = df[df["split"] == "calib"].reset_index(drop=True)

    epochs = 1 if args.smoke else args.audio_epochs
    bs = 32 if args.smoke else args.audio_batch_size
    if args.smoke:
        df_tr = df_tr.sample(min(len(df_tr), bs * 10), random_state=42).reset_index(drop=True)
        df_va = df_va.sample(min(len(df_va), 200), random_state=42).reset_index(drop=True)
        df_ca = df_ca.sample(min(len(df_ca), 200), random_state=42).reset_index(drop=True)

    cache_p = OUT_ROOT / "teacher_cache" / ("audio_kd_smoke.npz" if args.smoke else "audio_kd_train.npz")
    kd_data = extract_audio_teacher_kd(df_tr, cache_p, device, monitor, num_workers=args.num_workers)

    monitor.log(f"=== [Stage 2/2 v3-lite 声学蒸馏] backbone=SilverEyeAudioLiteV3 (WavLM蒸馏) train={len(df_tr)} val={len(df_va)} ===")
    model = SilverEyeAudioLiteV3(embed_dim=256).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"  v3-lite 声学参数量: {n_params:.2f}M")

    tr_ds = KDDatasetWrapper(AudioV3Dataset(df_tr, ROOT, target_samples=48000, is_train=True), kd_data)
    tr_loader = DataLoader(
        tr_ds, batch_size=bs, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.num_workers > 0),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.audio_lr, weight_decay=0.015)
    total_steps = max(1, len(tr_loader) * epochs)
    warmup = max(1, int(total_steps * 0.08))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st / warmup) if st < warmup else 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )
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
            t_feat = b["t_feat"].to(device, non_blocking=True)
            t_src = b["t_src"].to(device, non_blocking=True)
            t_eff = b["t_eff"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                o = model(wav)
                # 声学重点强化 WavLM 教师软标签与 256 维嵌入对齐，大幅继承跨源泛化
                loss_hard = 1.2 * F.binary_cross_entropy_with_logits(o["logit_source"], y_src.float())
                loss_kd_src = 1.2 * kd_bce_loss(o["logit_source"], t_src, temp=2.2)
                loss_kd_feat = 0.8 * kd_cosine_loss(o["feat_a"], t_feat)
                loss = loss_hard + loss_kd_src + loss_kd_feat

                m_e = y_eff >= 0
                if m_e.any():
                    loss = loss + 0.55 * F.cross_entropy(o["logit_effect"][m_e], y_eff[m_e], label_smoothing=0.05)
                    loss = loss + 0.35 * kd_kl_loss(o["logit_effect"][m_e], t_eff[m_e], temp=2.0)
                m_s = y_str >= 0
                if m_s.any():
                    loss = loss + 0.35 * F.cross_entropy(o["logit_strength"][m_s], y_str[m_s], label_smoothing=0.05)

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
            if step == 1 or step % 25 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                monitor.update_step(
                    "audio", "v3-lite · 声学 WavLM 知识蒸馏 (AudioLite-2M)", ep, epochs, step, n_b,
                    loss=tot_loss / steps, lr=optimizer.param_groups[0]["lr"], iter_speed=f"{spd:.1f} wav/s", unit_base=unit_base,
                )

        val_m, _ = eval_audio_v3(model, df_va, ROOT, device, batch_size=bs * 2, num_workers=0)
        avg_loss = round(tot_loss / max(1, steps), 4)
        score = val_m["auc_all"] + 0.30 * val_m["d06_effect_acc"] - 1.5 * val_m["real_fpr_alert"]
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch("audio", {"epoch": ep, "train_loss": avg_loss, "val_auc": val_m["auc_all"]}, unit_after=unit_base + ep)
        monitor.log(f"[Audio-Lite Ep {ep}/{epochs}] loss={avg_loss:.4f} | AUC={val_m['auc_all']:.4f} (clean={val_m['auc_clean']:.4f}) | 真人误报={val_m['real_fpr_alert']:.2%} AI检出={val_m['fake_tpr_alert']:.2%} | D06加工准={val_m['d06_effect_acc']:.1%}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": "audio_lite_dualspec_se", "epoch": ep, "state_dict": best_state}, out_dir / "best_audio_v3.pt")

    model.load_state_dict(best_state)
    model.to(device)
    _, cal_logits = eval_audio_v3(model, df_ca, ROOT, device, batch_size=bs * 2, num_workers=0)
    cal = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.02, watch_fpr=0.05)
    val_cal, _ = eval_audio_v3(model, df_va, ROOT, device, batch_size=bs * 2, num_workers=0, temp=cal["temperature"], th_alert=cal["th_alert"], th_watch=cal["th_watch"])
    monitor.log(f"[Audio-Lite Calib] T={cal['temperature']} alert={cal['th_alert']} watch={cal['th_watch']} -> VAL AUC={val_cal['auc_all']} FPR={val_cal['real_fpr_alert']:.2%} TPR={val_cal['fake_tpr_alert']:.2%}")
    onnx_info = export_audio_lite_onnx(model, out_dir)
    monitor.log(f"[Audio-Lite ONNX] {onnx_info}")

    res = {
        "backbone": "audio_lite_dualspec_se",
        "params_m": round(n_params, 2),
        "calib": cal,
        "val_calibrated": val_cal,
        "onnx": onnx_info,
        "history": history,
    }
    sum_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main():
    parser = argparse.ArgumentParser(description="SilverEye v3-lite 本地离线教师知识蒸馏训练")
    parser.add_argument("--stages", default="vision,audio", help="vision,audio")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--vision-epochs", type=int, default=12)
    parser.add_argument("--vision-batch-size", type=int, default=64)
    parser.add_argument("--vision-lr", type=float, default=3e-4)
    parser.add_argument("--audio-epochs", type=int, default=16)
    parser.add_argument("--audio-batch-size", type=int, default=64)
    parser.add_argument("--audio-lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    random.seed(20261216)
    np.random.seed(20261216)
    torch.manual_seed(20261216)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stages = [s.strip().lower() for s in args.stages.split(",") if s.strip()]
    total_units = (1 if args.smoke else args.vision_epochs) * ("vision" in stages) + (1 if args.smoke else args.audio_epochs) * ("audio" in stages)

    mon_dir = ROOT / "reports/v3_lite_live"
    monitor = TrainingMonitor(
        report_dir=mon_dir,
        port=6006,
        enable_web=False,  # 6006 由三合一看板统一托管，直接读 live_status.json
        enable_tunnel=False,
        total_units=max(1, total_units),
    )
    monitor.start()
    monitor.set_config({
        "运行名": "v3-lite (本地 RTX 3050 教师蒸馏完整版)",
        "训练阶段": " -> ".join(stages) + " (文本 MiniRBT 已就绪)",
        "设备 / 精度": f"{torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} ({make_amp_dtype(device)})",
        "视觉学生 <- 教师": "convnext_atto+NPR (3.7M) <- ConvNeXt-Small (49.8M)",
        "声学学生 <- 教师": "AudioLite-DualSpec-SE (2.0M) <- WavLM-Base-Plus (95M)",
        "隔离原则": "三模态架构级无 f_t 绝对物理隔离",
    })

    t0 = time.time()
    all_res: Dict[str, Any] = {"run_name": "v3_lite_full", "smoke": args.smoke, "stages": {}}
    bench: Dict[str, Any] = {}
    unit_cursor = 0.0

    try:
        if "vision" in stages:
            vr = train_vision_lite(args, device, monitor, unit_cursor)
            all_res["stages"]["vision"] = vr
            unit_cursor += (1 if args.smoke else args.vision_epochs)
            vc = vr["val_calibrated"]
            bench["v3-lite 视觉 Val AUC / 误报"] = f"{vc['auc_all']} / {vc['real_fpr_alert']:.2%}"
            bench["v3-lite 视觉 INT8 体积 / 延迟"] = f"{vr['onnx'].get('int8_mb','-')}MB / {vr['onnx'].get('cpu_int8_latency_ms','-')}ms"
            monitor.set_benchmarks(dict(bench))

        if "audio" in stages:
            ar = train_audio_lite(args, device, monitor, unit_cursor)
            all_res["stages"]["audio"] = ar
            unit_cursor += (1 if args.smoke else args.audio_epochs)
            ac = ar["val_calibrated"]
            bench["v3-lite 声学 Val AUC / 误报"] = f"{ac['auc_all']} / {ac['real_fpr_alert']:.2%}"
            bench["v3-lite 声学体积 / 延迟"] = f"FP32 {ar['onnx'].get('fp32_mb','-')}MB ({ar['onnx'].get('cpu_fp32_latency_ms','-')}ms) | INT8 {ar['onnx'].get('int8_mb','-')}MB"
            monitor.set_benchmarks(dict(bench))

        all_res["elapsed_sec"] = round(time.time() - t0, 1)
        out_sum = ROOT / "reports/v3_lite_train_summary.json"
        out_sum.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
        monitor.set_status("done", stage_label="v3-lite 视觉+声学本地蒸馏训练已全部完成", progress=1.0)
        monitor.log(f"[ALL DONE] v3-lite 本地蒸馏总耗时 {all_res['elapsed_sec']}s -> {out_sum}")
    except Exception as e:
        monitor.set_status("error", stage_label=f"异常中断: {e}")
        monitor.log(f"[ERROR] {e}")
        raise
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
