"""
银龄慧眼（SilverEye-Base）单次 GPU 窗口三阶段自动接力完整训练引擎（断点续训 + 实时公网监控面板版）。
核心能力：
  - --resume         : 开启 Epoch 级 + Phase 级原子断点续训（checkpoints/resume_state.pt，断电/抢占重启零浪费）
  - --monitor-port   : 内置实时 Web 监控面板（默认 6006，直连 AutoDL/云端自定义服务公网入口，3 秒刷新曲线与 GPU 状态）
  - --public-tunnel  : 可选一键开启免注册 Cloudflare HTTPS 公网链接（无端口映射机器也能手机直看）
  - --smoke-test     : 在本机 RTX 3050 上极速跑通全三阶段 + 校准 + 缓存 + ONNX 导出校验
"""
import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import WORKSPACE_ROOT, setup_d_drive_env

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from silvereye.augmentations import GpuAudioFeatureExtractor
from silvereye.dataset import AVPairedDataset, AudioDataset, TextDataset, VisionDataset
from silvereye.model import SilverEyeBase
from silvereye.monitor import TrainingMonitor


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def atomic_save_checkpoint(payload: Dict[str, Any], target_path: Path) -> None:
    """原子保存断点文件：先写临时文件再 os.replace，彻底避免中途断电损坏历史断点。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def remap_single_path(p: str, data_root: Path) -> str:
    """将 Windows 或其他机器路径自动映射为当前 data_root 下的真实路径。"""
    if not isinstance(p, str) or not p:
        return p
    if Path(p).exists():
        return p
    norm = p.replace("\\", "/")
    for marker in ("02_cleaned/", "01_raw/", "03_splits/"):
        if marker in norm:
            rel = norm.split(marker, 1)[1]
            cand = data_root / marker.rstrip("/") / rel
            if cand.exists():
                return str(cand)
    return p


def remap_paths_if_needed(df: pd.DataFrame, data_root: Path, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(lambda p: remap_single_path(p, data_root))
    return df


def load_bgm_paths(data_root: Path) -> List[str]:
    """跨 Windows/Linux 云端安全加载免版权背景噪声与配乐片段。"""
    bgm_dir = data_root / "02_cleaned" / "bgm_noise"
    bgm_meta = bgm_dir / "bgm_meta.parquet"
    paths: List[str] = []
    if bgm_meta.exists():
        df = pd.read_parquet(bgm_meta)
        for p in df["file_path"].tolist():
            fixed = remap_single_path(str(p), data_root)
            if Path(fixed).exists():
                paths.append(fixed)
    if not paths and bgm_dir.exists():
        for ext in ("*.flac", "*.wav", "*.ogg", "*.mp3"):
            paths.extend(str(p) for p in bgm_dir.rglob(ext))
    return sorted(set(paths))


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def compute_pos_weight(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """按负正样本比计算 BCE pos_weight（限幅 [0.5, 2.0]），抑制因假样本偏多引发的真人误报倾向。"""
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    w = float(np.clip(n_neg / max(1.0, n_pos), 0.5, 2.0))
    return torch.tensor([w], dtype=torch.float32, device=device)


def smooth_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 0.05,
    pos_weight: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """带标签平滑（Label Smoothing）的 BCE Loss，根治硬标签过度自信与 U 型概率贴墙。"""
    y_s = targets * (1.0 - eps) + 0.5 * eps
    return F.binary_cross_entropy_with_logits(logits, y_s, pos_weight=pos_weight, reduction=reduction)


def mixup_batch(
    x: torch.Tensor,
    q: torch.Tensor,
    y: torch.Tensor,
    p: float = 0.30,
    alpha: float = 0.30,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """轻度批内 Mixup（同时混合输入张量、质量向量与标签），压平极端 logit 尖峰并提升跨域泛化。"""
    if len(y) < 2 or random.random() >= p:
        return x, q, y
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(len(y), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    q_mix = lam * q + (1.0 - lam) * q[perm]
    y_mix = lam * y + (1.0 - lam) * y[perm]
    return x_mix, q_mix, y_mix


def make_warmup_cosine_scheduler(opt: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int = 1) -> torch.optim.lr_scheduler.LambdaLR:
    """线性 Warmup + Cosine 退火调度器（保持末尾学习率不低于 5%）。"""
    total = max(1, total_epochs)
    warm = min(warmup_epochs, max(0, total - 1))

    def lr_lambda(ep_idx: int) -> float:
        if warm > 0 and ep_idx < warm:
            return float(ep_idx + 1) / float(warm + 1)
        prog = float(ep_idx - warm) / float(max(1, total - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, max(0.0, prog)))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


def get_amp_config(device: torch.device, use_amp: bool) -> Tuple[bool, torch.dtype, bool]:
    """安全混合精度配置：BF16 禁用 GradScaler，仅 FP16 开启 GradScaler。"""
    if not (use_amp and device.type == "cuda"):
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def backward_and_step(
    loss: torch.Tensor,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    params: Iterable[torch.nn.Parameter],
    use_scaler: bool,
    max_norm: float = 1.0,
) -> None:
    if use_scaler:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        opt.step()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """在独立校准集上使用 L-BFGS 拟合温度缩放系数 T（范围 [0.2, 5.0]）。"""
    if len(logits) < 10 or len(np.unique(labels)) < 2:
        return 1.0
    t_logits = torch.tensor(logits, dtype=torch.float32)
    t_labels = torch.tensor(labels, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.binary_cross_entropy_with_logits(t_logits / temp, t_labels)
        loss.backward()
        return loss

    opt.step(closure)
    val = float(torch.exp(log_t).clamp(0.2, 5.0).item())
    return val if np.isfinite(val) else 1.0


def quantile_threshold(scores: np.ndarray, tail_alpha: float, conservative_z: float = 0.0) -> float:
    """
    按严格右尾比例 tail_alpha 取高分位数阈值；
    当 conservative_z > 0 时引入有限样本安全边际（Clopper-Pearson 上界近似），收紧盲测 FPR 漂移。
    """
    n = len(scores)
    if n == 0:
        return 0.5
    alpha_eff = float(tail_alpha)
    if conservative_z > 0.0:
        se = float(np.sqrt(max(1e-9, alpha_eff * (1.0 - alpha_eff) / max(1, n))))
        alpha_eff = max(0.004, alpha_eff - conservative_z * se)
    q = float(np.clip(1.0 - alpha_eff, 0.0, 1.0))
    return float(np.quantile(scores, q, method="higher")) + 1e-7


def calibrate_or_thresholds_on_rr(
    scores_list: List[np.ndarray],
    real_pools: List[np.ndarray],
    rr_mask: np.ndarray,
    target_rr_fpr: float = 0.05,
    conservative_z: float = 1.0,
) -> Tuple[List[float], float]:
    """在独立校准集上对多路 OR 触发器搜索统一尾概率，并施加有限样本安全边际抑制盲测误报漂移。"""
    if not rr_mask.any():
        return [0.5 for _ in scores_list], 0.0

    n_rr = int(rr_mask.sum())
    se_rr = float(np.sqrt(max(1e-9, target_rr_fpr * (1.0 - target_rr_fpr) / max(1, n_rr))))
    eff_target = max(0.01, target_rr_fpr - conservative_z * se_rr) if conservative_z > 0.0 else target_rr_fpr

    best_ths = [quantile_threshold(rp, eff_target / max(1, len(scores_list)), conservative_z=0.5 * conservative_z) for rp in real_pools]
    best_fpr = 1.0
    grid = np.linspace(eff_target, 0.001, 200)
    for p_sub in grid:
        ths = [quantile_threshold(rp, float(p_sub), conservative_z=0.0) for rp in real_pools]
        trig = np.zeros(n_rr, dtype=bool)
        for sc, th in zip(scores_list, ths):
            trig |= (sc[rr_mask] >= th)
        fpr = float(trig.mean())
        if fpr <= eff_target + 1e-9:
            return ths, fpr
        if fpr < best_fpr:
            best_fpr = fpr
            best_ths = ths
    return best_ths, best_fpr


class ResumeManager:
    """管理 Epoch 级 + Phase 级原子断点状态，确保中断重跑零算力浪费。"""

    def __init__(self, resume_path: Path, enabled: bool):
        self.path = resume_path
        self.enabled = enabled
        self.data: Dict[str, Any] = {
            "completed_stages": [],
            "stage_metrics": {},
            "active_stage": None,
            "active_epoch": 0,
            "best_metric": None,
            "best_sub_state": None,
            "opt_state": None,
            "sched_state": None,
            "scaler_state": None,
            "history": {"vision": [], "audio": [], "text": [], "fusion": []},
            "elapsed_sec": 0.0,
        }

    def try_load(self, model: SilverEyeBase, monitor: TrainingMonitor, stage_epochs: Dict[str, int]) -> bool:
        if not self.enabled or not self.path.exists():
            return False
        try:
            ckpt = torch.load(self.path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            for k in self.data:
                if k in ckpt:
                    self.data[k] = ckpt[k]
            done_units = sum(stage_epochs.get(s, 0) for s in self.data["completed_stages"])
            if self.data["active_stage"] and self.data["active_stage"] not in self.data["completed_stages"]:
                done_units += int(self.data["active_epoch"])
            note = f"已从断点恢复 (已完成: {self.data['completed_stages']}, 当前: {self.data['active_stage']} Ep {self.data['active_epoch']})"
            monitor.restore_history(self.data["history"], float(self.data.get("elapsed_sec", 0.0)), float(done_units), note)
            monitor.log(f"[RESUME] Loaded checkpoint from {self.path} | {note}")
            return True
        except Exception as e:
            monitor.log(f"[RESUME] WARN: Failed to load {self.path} ({e}); starting fresh.")
            return False

    def is_stage_done(self, stage: str) -> bool:
        return stage in self.data["completed_stages"]

    def get_active_resume(self, stage: str) -> Optional[Dict[str, Any]]:
        if self.data["active_stage"] == stage and int(self.data["active_epoch"]) > 0:
            return {
                "start_epoch": int(self.data["active_epoch"]) + 1,
                "best_metric": self.data["best_metric"],
                "best_sub_state": self.data["best_sub_state"],
                "opt_state": self.data["opt_state"],
                "sched_state": self.data["sched_state"],
                "scaler_state": self.data["scaler_state"],
            }
        return None

    def save_epoch(
        self,
        model: SilverEyeBase,
        monitor: TrainingMonitor,
        stage: str,
        epoch: int,
        best_metric: float,
        best_sub_state: Optional[Dict[str, torch.Tensor]],
        opt: torch.optim.Optimizer,
        sched: Optional[Any],
        scaler: torch.amp.GradScaler,
    ) -> None:
        snap = monitor.snapshot()
        self.data.update({
            "active_stage": stage,
            "active_epoch": int(epoch),
            "best_metric": float(best_metric),
            "best_sub_state": best_sub_state,
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict() if sched is not None else None,
            "scaler_state": scaler.state_dict(),
            "history": snap["history"],
            "elapsed_sec": float(snap["elapsed_sec"]),
        })
        payload = {"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **self.data}
        atomic_save_checkpoint(payload, self.path)

    def mark_stage_done(self, model: SilverEyeBase, monitor: TrainingMonitor, stage: str, metrics: Dict[str, Any]) -> None:
        snap = monitor.snapshot()
        if stage not in self.data["completed_stages"]:
            self.data["completed_stages"].append(stage)
        self.data["stage_metrics"][stage] = metrics
        self.data.update({
            "active_stage": None,
            "active_epoch": 0,
            "best_metric": None,
            "best_sub_state": None,
            "opt_state": None,
            "sched_state": None,
            "scaler_state": None,
            "history": snap["history"],
            "elapsed_sec": float(snap["elapsed_sec"]),
        })
        payload = {"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **self.data}
        atomic_save_checkpoint(payload, self.path)


def train_vision_phase1(
    model: SilverEyeBase,
    v_df: pd.DataFrame,
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    use_amp: bool,
    smoke_limit: int,
    monitor: TrainingMonitor,
    resumer: ResumeManager,
    unit_base: float,
) -> Dict[str, float]:
    if resumer.is_stage_done("vision"):
        m = resumer.data["stage_metrics"].get("vision", {})
        monitor.log(f"  [Vision] Skipped (already completed in resume checkpoint: {m})")
        return m

    tr_df = v_df[v_df["split"] == "train"]
    va_df = v_df[v_df["split"] == "val"]
    if smoke_limit > 0:
        tr_df = tr_df.sample(n=min(len(tr_df), smoke_limit), random_state=42)
        va_df = va_df.sample(n=min(len(va_df), max(32, smoke_limit // 2)), random_state=42)

    tr_ds = VisionDataset(tr_df, is_train=True)
    va_ds = VisionDataset(va_df, is_train=False)
    pin = device.type == "cuda"
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin, drop_last=(len(tr_ds) >= batch_size), persistent_workers=(num_workers > 0),
    )
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0))

    pos_weight = compute_pos_weight(tr_df["label"].values, device)
    opt = torch.optim.AdamW(model.vision.parameters(), lr=lr, weight_decay=5e-4)
    sched = make_warmup_cosine_scheduler(opt, total_epochs=epochs, warmup_epochs=1)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep, best_auc, best_state = 1, -1.0, None
    act = resumer.get_active_resume("vision")
    if act is not None:
        start_ep = act["start_epoch"]
        best_auc = float(act["best_metric"]) if act["best_metric"] is not None else -1.0
        best_state = act["best_sub_state"]
        if act["opt_state"] is not None:
            opt.load_state_dict(act["opt_state"])
        if act["sched_state"] is not None:
            sched.load_state_dict(act["sched_state"])
        if act["scaler_state"] is not None and use_scaler:
            scaler.load_state_dict(act["scaler_state"])
        monitor.log(f"  [Vision] Resuming from Epoch {start_ep}/{epochs} (prev best_auc={best_auc:.4f})")

    n_steps = len(tr_loader)
    for ep in range(start_ep, epochs + 1):
        model.vision.train()
        total_loss, n_seen = 0.0, 0
        ep_t0 = time.time()
        for step_idx, batch in enumerate(tqdm(tr_loader, desc=f"[Phase1-Vision] Ep {ep}/{epochs}", leave=False), 1):
            img = batch["img"].to(device, non_blocking=pin)
            qv = batch["q_v"].to(device, non_blocking=pin)
            y = batch["label"].to(device, non_blocking=pin)
            img, qv, y_mix = mixup_batch(img, qv, y, p=0.30, alpha=0.30)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model.forward_vision(img, qv)
                loss = smooth_bce_loss(out["logit"], y_mix, eps=0.05, pos_weight=pos_weight)
            backward_and_step(loss, opt, scaler, model.vision.parameters(), use_scaler)
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)
            if step_idx == 1 or step_idx % 10 == 0 or step_idx == n_steps:
                spd = f"{step_idx / max(1e-3, time.time() - ep_t0):.1f} it/s"
                monitor.update_step("vision", "Phase 1 · 视觉模态训练", ep, epochs, step_idx, n_steps, float(loss.item()), opt.param_groups[0]["lr"], spd, unit_base)
        sched.step()

        model.vision.eval()
        ys, ps = [], []
        with torch.no_grad():
            for batch in va_loader:
                out = model.forward_vision(batch["img"].to(device), batch["q_v"].to(device))
                ys.append(batch["label"].numpy())
                ps.append(torch.sigmoid(out["logit"]).cpu().numpy())
        y_all, p_all = np.concatenate(ys), np.concatenate(ps)
        auc = safe_auc(y_all, p_all)
        acc = float(accuracy_score(y_all, (p_all >= 0.5).astype(int)))
        tr_loss = total_loss / max(1, n_seen)
        monitor.log(f"  [Vision Ep {ep:02d}/{epochs}] loss={tr_loss:.4f} | val_auc={auc:.4f} | val_acc={acc:.4f}")
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.vision.state_dict().items()}
        monitor.record_epoch("vision", {"epoch": ep, "train_loss": round(tr_loss, 4), "val_auc": round(auc, 4), "val_acc": round(acc, 4)}, unit_base + ep)
        resumer.save_epoch(model, monitor, "vision", ep, best_auc, best_state, opt, sched, scaler)

    if best_state is not None:
        model.vision.load_state_dict(best_state)
    res = {"vision_val_auc": round(best_auc, 4), "vision_pos_weight": round(float(pos_weight.item()), 3)}
    resumer.mark_stage_done(model, monitor, "vision", res)
    return res


def train_audio_phase1(
    model: SilverEyeBase,
    a_df: pd.DataFrame,
    bgm_paths: List[str],
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    use_amp: bool,
    smoke_limit: int,
    monitor: TrainingMonitor,
    resumer: ResumeManager,
    unit_base: float,
) -> Dict[str, float]:
    if resumer.is_stage_done("audio"):
        m = resumer.data["stage_metrics"].get("audio", {})
        monitor.log(f"  [Audio] Skipped (already completed in resume checkpoint: {m})")
        return m

    tr_df = a_df[a_df["split"] == "train"]
    va_df = a_df[a_df["split"] == "val"]
    if smoke_limit > 0:
        tr_df = tr_df.sample(n=min(len(tr_df), smoke_limit), random_state=42)
        va_df = va_df.sample(n=min(len(va_df), max(32, smoke_limit // 2)), random_state=42)

    tr_ds = AudioDataset(tr_df, bgm_paths=bgm_paths, is_train=True)
    va_ds = AudioDataset(va_df, bgm_paths=[], is_train=False)
    pin = device.type == "cuda"
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin, drop_last=(len(tr_ds) >= batch_size), persistent_workers=(num_workers > 0),
    )
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0))

    pos_weight = compute_pos_weight(tr_df["label"].values, device)
    audio_fe = GpuAudioFeatureExtractor().to(device).eval()
    opt = torch.optim.AdamW(model.audio.parameters(), lr=lr, weight_decay=3e-4)
    sched = make_warmup_cosine_scheduler(opt, total_epochs=epochs, warmup_epochs=1)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep, best_auc, best_state = 1, -1.0, None
    act = resumer.get_active_resume("audio")
    if act is not None:
        start_ep = act["start_epoch"]
        best_auc = float(act["best_metric"]) if act["best_metric"] is not None else -1.0
        best_state = act["best_sub_state"]
        if act["opt_state"] is not None:
            opt.load_state_dict(act["opt_state"])
        if act["sched_state"] is not None:
            sched.load_state_dict(act["sched_state"])
        if act["scaler_state"] is not None and use_scaler:
            scaler.load_state_dict(act["scaler_state"])
        monitor.log(f"  [Audio] Resuming from Epoch {start_ep}/{epochs} (prev best_auc={best_auc:.4f})")

    n_steps = len(tr_loader)
    for ep in range(start_ep, epochs + 1):
        model.audio.train()
        total_loss, n_seen = 0.0, 0
        ep_t0 = time.time()
        for step_idx, batch in enumerate(tqdm(tr_loader, desc=f"[Phase1-Audio] Ep {ep}/{epochs}", leave=False), 1):
            sp = audio_fe(batch["spec"].to(device, non_blocking=pin), augment=True)
            qa = batch["q_a"].to(device, non_blocking=pin)
            y = batch["label"].to(device, non_blocking=pin)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model.forward_audio(sp, qa)
                loss = smooth_bce_loss(out["logit"], y, eps=0.03, pos_weight=pos_weight)
            backward_and_step(loss, opt, scaler, model.audio.parameters(), use_scaler)
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)
            if step_idx == 1 or step_idx % 10 == 0 or step_idx == n_steps:
                spd = f"{step_idx / max(1e-3, time.time() - ep_t0):.1f} it/s"
                monitor.update_step("audio", "Phase 1 · 声学多声码器训练", ep, epochs, step_idx, n_steps, float(loss.item()), opt.param_groups[0]["lr"], spd, unit_base)
        sched.step()

        model.audio.eval()
        ys, ps = [], []
        with torch.no_grad():
            for batch in va_loader:
                out = model.forward_audio(audio_fe(batch["spec"].to(device)), batch["q_a"].to(device))
                ys.append(batch["label"].numpy())
                ps.append(torch.sigmoid(out["logit"]).cpu().numpy())
        y_all, p_all = np.concatenate(ys), np.concatenate(ps)
        auc = safe_auc(y_all, p_all)
        acc = float(accuracy_score(y_all, (p_all >= 0.5).astype(int)))
        tr_loss = total_loss / max(1, n_seen)
        monitor.log(f"  [Audio  Ep {ep:02d}/{epochs}] loss={tr_loss:.4f} | val_auc={auc:.4f} | val_acc={acc:.4f}")
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.audio.state_dict().items()}
        monitor.record_epoch("audio", {"epoch": ep, "train_loss": round(tr_loss, 4), "val_auc": round(auc, 4), "val_acc": round(acc, 4)}, unit_base + ep)
        resumer.save_epoch(model, monitor, "audio", ep, best_auc, best_state, opt, sched, scaler)

    if best_state is not None:
        model.audio.load_state_dict(best_state)
    res = {"audio_val_auc": round(best_auc, 4), "audio_pos_weight": round(float(pos_weight.item()), 3)}
    resumer.mark_stage_done(model, monitor, "audio", res)
    return res


@torch.no_grad()
def evaluate_text_split(model: SilverEyeBase, df: pd.DataFrame, device: torch.device, batch_size: int, num_workers: int) -> Dict[str, float]:
    model.text.eval()
    loader = DataLoader(TextDataset(df), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    sc_y, sc_p, ai_y, ai_p, rk_y, rk_p = [], [], [], [], [], []
    for batch in loader:
        out = model.forward_text(batch["input_ids"].to(device), batch["source_type"].to(device))
        ys = batch["scene_label"].numpy()
        ms = ys >= 0
        if ms.any():
            sc_y.append(ys[ms])
            sc_p.append(out["logit_scene"].argmax(-1).cpu().numpy()[ms])
        ya = batch["ai_text_label"].numpy()
        ma = ya >= 0
        if ma.any():
            ai_y.append(ya[ma])
            ai_p.append(torch.sigmoid(out["logit_ai_text"]).cpu().numpy()[ma])
        yr = batch["risk_label"].numpy()
        mr = yr >= 0
        if mr.any():
            rk_y.append(yr[mr])
            rk_p.append(torch.sigmoid(out["logit_risk"]).cpu().numpy()[mr])

    sc_acc = float(accuracy_score(np.concatenate(sc_y), np.concatenate(sc_p))) if sc_y else 0.0
    ai_auc = safe_auc(np.concatenate(ai_y), np.concatenate(ai_p)) if ai_y else 0.5
    rk_auc = safe_auc(np.concatenate(rk_y), np.concatenate(rk_p)) if rk_y else 0.5
    return {
        "scene_acc": round(sc_acc, 4),
        "ai_text_auc": round(ai_auc, 4),
        "risk_auc": round(rk_auc, 4),
        "composite": round((sc_acc + ai_auc + rk_auc) / 3.0, 4),
    }


def train_text_phase1(
    model: SilverEyeBase,
    t_df: pd.DataFrame,
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    use_amp: bool,
    smoke_limit: int,
    monitor: TrainingMonitor,
    resumer: ResumeManager,
    unit_base: float,
) -> Dict[str, float]:
    if resumer.is_stage_done("text"):
        m = resumer.data["stage_metrics"].get("text", {})
        monitor.log(f"  [Text] Skipped (already completed in resume checkpoint: {m})")
        return m

    tr_df = t_df[t_df["split"] == "train"]
    va_df = t_df[t_df["split"] == "val"]
    if smoke_limit > 0:
        tr_df = tr_df.sample(n=min(len(tr_df), smoke_limit * 2), random_state=42)
        va_df = va_df.sample(n=min(len(va_df), max(64, smoke_limit)), random_state=42)

    tr_ds = TextDataset(tr_df, is_train=True, p_asr_noise=0.45)
    pin = device.type == "cuda"
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin, drop_last=(len(tr_ds) >= batch_size), persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.text.parameters(), lr=lr, weight_decay=3e-4)
    sched = make_warmup_cosine_scheduler(opt, total_epochs=epochs, warmup_epochs=1)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep, best_score, best_state = 1, -1.0, None
    best_metrics: Dict[str, float] = {}
    act = resumer.get_active_resume("text")
    if act is not None:
        start_ep = act["start_epoch"]
        best_score = float(act["best_metric"]) if act["best_metric"] is not None else -1.0
        best_state = act["best_sub_state"]
        if act["opt_state"] is not None:
            opt.load_state_dict(act["opt_state"])
        if act["sched_state"] is not None:
            sched.load_state_dict(act["sched_state"])
        if act["scaler_state"] is not None and use_scaler:
            scaler.load_state_dict(act["scaler_state"])
        monitor.log(f"  [Text] Resuming from Epoch {start_ep}/{epochs} (prev best_composite={best_score:.4f})")

    n_steps = len(tr_loader)
    for ep in range(start_ep, epochs + 1):
        model.text.train()
        total_loss, steps = 0.0, 0
        ep_t0 = time.time()
        for step_idx, batch in enumerate(tqdm(tr_loader, desc=f"[Phase1-Text] Ep {ep}/{epochs}", leave=False), 1):
            ids = batch["input_ids"].to(device, non_blocking=pin)
            st = batch["source_type"].to(device, non_blocking=pin)
            y_scene = batch["scene_label"].to(device, non_blocking=pin)
            y_ai = batch["ai_text_label"].to(device, non_blocking=pin)
            y_risk = batch["risk_label"].to(device, non_blocking=pin)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model.forward_text(ids, st)
                loss = torch.tensor(0.0, device=device)
                n_tasks = 0
                m_sc = y_scene >= 0
                if m_sc.any():
                    loss = loss + F.cross_entropy(out["logit_scene"][m_sc], y_scene[m_sc], label_smoothing=0.05)
                    n_tasks += 1
                m_ai = y_ai >= 0
                if m_ai.any():
                    loss = loss + smooth_bce_loss(out["logit_ai_text"][m_ai], y_ai[m_ai].float(), eps=0.04)
                    n_tasks += 1
                m_rk = y_risk >= 0
                if m_rk.any():
                    loss = loss + smooth_bce_loss(out["logit_risk"][m_rk], y_risk[m_rk].float(), eps=0.04)
                    n_tasks += 1
                if n_tasks == 0:
                    continue
                loss = loss / n_tasks

            backward_and_step(loss, opt, scaler, model.text.parameters(), use_scaler)
            total_loss += float(loss.item())
            steps += 1
            if step_idx == 1 or step_idx % 10 == 0 or step_idx == n_steps:
                spd = f"{step_idx / max(1e-3, time.time() - ep_t0):.1f} it/s"
                monitor.update_step("text", "Phase 1 · 文本与场景训练", ep, epochs, step_idx, n_steps, float(loss.item()), opt.param_groups[0]["lr"], spd, unit_base)
        sched.step()

        ev = evaluate_text_split(model, va_df, device, batch_size, num_workers)
        tr_loss = total_loss / max(1, steps)
        monitor.log(
            f"  [Text   Ep {ep:02d}/{epochs}] loss={tr_loss:.4f} | "
            f"scene_acc={ev['scene_acc']:.4f} | ai_auc={ev['ai_text_auc']:.4f} | risk_auc={ev['risk_auc']:.4f}"
        )
        if ev["composite"] >= best_score:
            best_score = ev["composite"]
            best_metrics = ev
            best_state = {k: v.detach().cpu().clone() for k, v in model.text.state_dict().items()}
        monitor.record_epoch("text", {"epoch": ep, "train_loss": round(tr_loss, 4), **ev}, unit_base + ep)
        resumer.save_epoch(model, monitor, "text", ep, best_score, best_state, opt, sched, scaler)

    if best_state is not None:
        model.text.load_state_dict(best_state)
    if not best_metrics:
        best_metrics = evaluate_text_split(model, va_df, device, batch_size, num_workers)
    res = {f"text_val_{k}": v for k, v in best_metrics.items()}
    resumer.mark_stage_done(model, monitor, "text", res)
    return res


@torch.no_grad()
def score_hard_av_samples(
    model: SilverEyeBase,
    tr_df: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    """真实困难样本挖掘：基于 Phase 1 编码器前向打分，对高误报 RR 真人与易漏检 RF 配音动态提权。"""
    model.eval()
    audio_fe = GpuAudioFeatureExtractor().to(device).eval()
    scan_ds = AVPairedDataset(tr_df, bgm_paths=[], is_train=False)
    scan_loader = DataLoader(scan_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    pvs, pas = [], []
    for batch in tqdm(scan_loader, desc="[Phase2-MineHard]", leave=False):
        v_out = model.forward_vision(batch["img"].to(device), batch["q_v"].to(device))
        a_out = model.forward_audio(audio_fe(batch["spec"].to(device)), batch["q_a"].to(device))
        pvs.append(torch.sigmoid(v_out["logit"]).cpu().numpy())
        pas.append(torch.sigmoid(a_out["logit"]).cpu().numpy())
    pv = np.concatenate(pvs)
    pa = np.concatenate(pas)

    quad = tr_df["quadrant"].values
    weights = np.ones(len(tr_df), dtype=np.float32)
    m_rr = quad == "RR"
    m_rf = quad == "RF"
    m_fr = quad == "FR"
    weights[m_rr] = 1.2 + 1.6 * np.maximum(pv[m_rr], pa[m_rr])
    weights[m_rf] = 1.3 + 1.5 * np.maximum(1.0 - pa[m_rf], pv[m_rf])
    weights[m_fr] = 1.1 + 1.1 * np.maximum(1.0 - pv[m_fr], pa[m_fr])
    return weights


def mine_hard_negatives_and_refine_fusion(
    model: SilverEyeBase,
    av_df: pd.DataFrame,
    bgm_paths: List[str],
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    use_amp: bool,
    smoke_limit: int,
    monitor: TrainingMonitor,
    resumer: ResumeManager,
    unit_base: float,
) -> Dict[str, float]:
    """Phase 2：冻结单路编码器，执行困难样本挖掘并训练质量门控融合模块（支持 Epoch 级断点续训）。"""
    if resumer.is_stage_done("fusion"):
        m = resumer.data["stage_metrics"].get("fusion", {})
        monitor.log(f"  [Fusion] Skipped (already completed in resume checkpoint: {m})")
        return m

    tr_df = av_df[av_df["split"] == "train"].reset_index(drop=True)
    va_df = av_df[av_df["split"] == "val"].reset_index(drop=True)
    if smoke_limit > 0:
        tr_df = tr_df.sample(n=min(len(tr_df), smoke_limit), random_state=42).reset_index(drop=True)
        va_df = va_df.sample(n=min(len(va_df), max(32, smoke_limit // 2)), random_state=42).reset_index(drop=True)

    for m in (model.vision, model.audio, model.text):
        for p in m.parameters():
            p.requires_grad = False
    for p in model.fusion.parameters():
        p.requires_grad = True

    monitor.update_step("fusion", "Phase 2 · 困难样本挖掘扫描中", 0, epochs, 0, 1, None, lr, "scanning", unit_base)
    weights = score_hard_av_samples(model, tr_df, device, batch_size * 2, num_workers)
    monitor.log(f"  [HardMining] RR mean_w={weights[tr_df['quadrant']=='RR'].mean():.2f} | RF mean_w={weights[tr_df['quadrant']=='RF'].mean():.2f}")

    tr_ds = AVPairedDataset(tr_df, bgm_paths=bgm_paths, is_train=True)
    va_ds = AVPairedDataset(va_df, bgm_paths=[], is_train=False)
    pin = device.type == "cuda"
    sampler = WeightedRandomSampler(weights=weights.tolist(), num_samples=len(tr_df), replacement=True)
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
        pin_memory=pin, drop_last=(len(tr_ds) >= batch_size), persistent_workers=(num_workers > 0),
    )
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0))

    opt = torch.optim.AdamW(model.fusion.parameters(), lr=lr, weight_decay=1e-3)
    audio_fe = GpuAudioFeatureExtractor().to(device).eval()
    sched = make_warmup_cosine_scheduler(opt, total_epochs=epochs, warmup_epochs=1)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep, best_loss, best_state = 1, 1e9, None
    act = resumer.get_active_resume("fusion")
    if act is not None:
        start_ep = act["start_epoch"]
        best_loss = float(act["best_metric"]) if act["best_metric"] is not None else 1e9
        best_state = act["best_sub_state"]
        if act["opt_state"] is not None:
            opt.load_state_dict(act["opt_state"])
        if act["sched_state"] is not None:
            sched.load_state_dict(act["sched_state"])
        if act["scaler_state"] is not None and use_scaler:
            scaler.load_state_dict(act["scaler_state"])
        monitor.log(f"  [Fusion] Resuming from Epoch {start_ep}/{epochs} (prev best_val_loss={best_loss:.4f})")

    n_steps = len(tr_loader)
    for ep in range(start_ep, epochs + 1):
        model.eval()
        model.fusion.train()
        ep_loss, n_seen = 0.0, 0
        ep_t0 = time.time()
        for step_idx, batch in enumerate(tqdm(tr_loader, desc=f"[Phase2-Fusion] Ep {ep}/{epochs}", leave=False), 1):
            img = batch["img"].to(device, non_blocking=pin)
            qv = batch["q_v"].to(device, non_blocking=pin)
            sp = audio_fe(batch["spec"].to(device, non_blocking=pin), augment=True)
            qa = batch["q_a"].to(device, non_blocking=pin)
            ids = batch["input_ids"].to(device, non_blocking=pin)
            st = batch["source_type"].to(device, non_blocking=pin)
            yv = batch["vision_label"].to(device, non_blocking=pin)
            ya = batch["audio_label"].to(device, non_blocking=pin)
            hv = batch["has_v"].to(device, non_blocking=pin)
            ha = batch["has_a"].to(device, non_blocking=pin)
            y_any = torch.clamp(yv * hv + ya * ha, 0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model.forward_multimodal(img, qv, sp, qa, ids, st, hv, ha)
                loss_v = (smooth_bce_loss(out["logit_v"], yv, eps=0.04, reduction="none") * hv).sum() / hv.sum().clamp(min=1.0)
                loss_a = (smooth_bce_loss(out["logit_a"], ya, eps=0.04, reduction="none") * ha).sum() / ha.sum().clamp(min=1.0)
                loss_j = smooth_bce_loss(out["logit_joint"], y_any, eps=0.04)
                # 零均值漂移正则：无强跨模态/质量证据时严控修正量贴近 0，根治融合层过拟合负优化
                loss_reg = 0.15 * (out["delta_v"].pow(2).mean() + out["delta_a"].pow(2).mean())
                loss = loss_v + loss_a + 0.5 * loss_j + loss_reg

            backward_and_step(loss, opt, scaler, model.fusion.parameters(), use_scaler)
            ep_loss += float(loss.item()) * len(yv)
            n_seen += len(yv)
            if step_idx == 1 or step_idx % 10 == 0 or step_idx == n_steps:
                spd = f"{step_idx / max(1e-3, time.time() - ep_t0):.1f} it/s"
                monitor.update_step("fusion", "Phase 2 · 质量门控融合训练", ep, epochs, step_idx, n_steps, float(loss.item()), opt.param_groups[0]["lr"], spd, unit_base)
        sched.step()

        model.eval()
        v_loss, v_seen = 0.0, 0
        val_yv, val_pv, val_ya, val_pa = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                hv = batch["has_v"].to(device)
                ha = batch["has_a"].to(device)
                yv = batch["vision_label"].to(device)
                ya = batch["audio_label"].to(device)
                y_any = torch.clamp(yv * hv + ya * ha, 0.0, 1.0)
                out = model.forward_multimodal(
                    batch["img"].to(device), batch["q_v"].to(device),
                    audio_fe(batch["spec"].to(device), augment=False), batch["q_a"].to(device),
                    batch["input_ids"].to(device), batch["source_type"].to(device),
                    hv, ha,
                )
                lv_val = (F.binary_cross_entropy_with_logits(out["logit_v"], yv, reduction="none") * hv).sum() / hv.sum().clamp(min=1.0)
                la_val = (F.binary_cross_entropy_with_logits(out["logit_a"], ya, reduction="none") * ha).sum() / ha.sum().clamp(min=1.0)
                lj_val = F.binary_cross_entropy_with_logits(out["logit_joint"], y_any)
                v_loss += float((lv_val + la_val + 0.5 * lj_val).item()) * len(yv)
                v_seen += len(yv)
                val_yv.append(yv.cpu().numpy())
                val_pv.append(torch.sigmoid(out["logit_v"]).cpu().numpy())
                val_ya.append(ya.cpu().numpy())
                val_pa.append(torch.sigmoid(out["logit_a"]).cpu().numpy())
        v_loss /= max(1, v_seen)
        tr_loss = ep_loss / max(1, n_seen)
        val_v_auc = safe_auc(np.concatenate(val_yv), np.concatenate(val_pv))
        val_a_auc = safe_auc(np.concatenate(val_ya), np.concatenate(val_pa))
        monitor.log(f"  [Fusion Ep {ep:02d}/{epochs}] tr_loss={tr_loss:.4f} | val_loss={v_loss:.4f} | val_v_auc={val_v_auc:.4f} | val_a_auc={val_a_auc:.4f}")
        if v_loss <= best_loss:
            best_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.fusion.state_dict().items()}
        monitor.record_epoch("fusion", {"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(v_loss, 4), "val_v_auc": round(val_v_auc, 4), "val_a_auc": round(val_a_auc, 4)}, unit_base + ep)
        resumer.save_epoch(model, monitor, "fusion", ep, best_loss, best_state, opt, sched, scaler)

    if best_state is not None:
        model.fusion.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad = True
    res = {"fusion_val_loss": round(best_loss, 4)}
    resumer.mark_stage_done(model, monitor, "fusion", res)
    return res


@torch.no_grad()
def collect_av_predictions(model: SilverEyeBase, df: pd.DataFrame, device: torch.device, batch_size: int, num_workers: int) -> Dict[str, np.ndarray]:
    model.eval()
    audio_fe = GpuAudioFeatureExtractor().to(device).eval()
    loader = DataLoader(
        AVPairedDataset(df, bgm_paths=[], is_train=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    buf = {k: [] for k in ("lv_single", "la_single", "lv", "la", "lj", "av", "aa", "yv", "ya", "fv", "fa", "quad")}
    for batch in loader:
        out = model.forward_multimodal(
            batch["img"].to(device), batch["q_v"].to(device),
            audio_fe(batch["spec"].to(device)), batch["q_a"].to(device),
            batch["input_ids"].to(device), batch["source_type"].to(device),
            batch["has_v"].to(device), batch["has_a"].to(device),
        )
        buf["lv_single"].append(out["logit_v_single"].cpu().numpy())
        buf["la_single"].append(out["logit_a_single"].cpu().numpy())
        buf["lv"].append(out["logit_v"].cpu().numpy())
        buf["la"].append(out["logit_a"].cpu().numpy())
        buf["lj"].append(out["logit_joint"].cpu().numpy())
        buf["av"].append(out["avail_v"].cpu().numpy())
        buf["aa"].append(out["avail_a"].cpu().numpy())
        buf["yv"].append(batch["vision_label"].numpy())
        buf["ya"].append(batch["audio_label"].numpy())
        buf["fv"].append(out["feat_v"].cpu().numpy())
        buf["fa"].append(out["feat_a"].cpu().numpy())
        buf["quad"].extend(batch["quadrant"])

    return {k: (np.array(v) if k == "quad" else np.concatenate(v, axis=0)) for k, v in buf.items()}


def fit_calibration_bundle(calib_preds: Dict[str, np.ndarray], target_rr_fpr: float = 0.05, watch_rr_fpr: float = 0.14) -> Dict[str, float]:
    """
    独立 calib 集温度校准与稳健双线阈值锁定（SilverEye-Base v2）：
      - 高置信红线（Strict）：目标 RR_FPR=5% 并施加有限样本安全边际（z=1.0）抑制盲测漂移；
      - 温和观察线（Watch）：目标 RR_FPR=14%，供未知域温和预警与分层召回评估。
    """
    y_any = np.clip(calib_preds["yv"] + calib_preds["ya"], 0, 1)
    t_vs = fit_temperature(calib_preds["lv_single"], calib_preds["yv"])
    t_as = fit_temperature(calib_preds["la_single"], calib_preds["ya"])
    t_vg = fit_temperature(calib_preds["lv"], calib_preds["yv"])
    t_ag = fit_temperature(calib_preds["la"], calib_preds["ya"])
    t_j = fit_temperature(calib_preds["lj"], y_any)

    pv_s = sigmoid_np(calib_preds["lv_single"] / t_vs)
    pa_s = sigmoid_np(calib_preds["la_single"] / t_as)
    pv_g = sigmoid_np(calib_preds["lv"] / t_vg)
    pa_g = sigmoid_np(calib_preds["la"] / t_ag)
    pj = sigmoid_np(calib_preds["lj"] / t_j)

    m_rr = calib_preds["quad"] == "RR"
    m_vr = calib_preds["yv"] == 0
    m_ar = calib_preds["ya"] == 0

    avg_cal = 0.5 * (pv_s + pa_s)
    th_m1 = quantile_threshold(avg_cal[m_rr], target_rr_fpr, conservative_z=0.65)

    (th_m2_v, th_m2_a), m2_cal_fpr = calibrate_or_thresholds_on_rr(
        [pv_s, pa_s], [pv_s[m_vr], pa_s[m_ar]], m_rr, target_rr_fpr=target_rr_fpr, conservative_z=0.65
    )
    (th_m3_v, th_m3_a), m3_cal_fpr = calibrate_or_thresholds_on_rr(
        [pv_g, pa_g], [pv_g[m_vr], pa_g[m_ar]], m_rr, target_rr_fpr=target_rr_fpr, conservative_z=0.65
    )
    (th_m3j_v, th_m3j_a, th_m3j_j), m3j_cal_fpr = calibrate_or_thresholds_on_rr(
        [pv_g, pa_g, pj], [pv_g[m_vr], pa_g[m_ar], pj[m_rr]], m_rr, target_rr_fpr=target_rr_fpr, conservative_z=0.65
    )

    # 温和观察线（Watch Thresholds，无额外过度收紧，使未知域排序能力可平滑转化为中度提示）
    (th_m2_v_w, th_m2_a_w), _ = calibrate_or_thresholds_on_rr(
        [pv_s, pa_s], [pv_s[m_vr], pa_s[m_ar]], m_rr, target_rr_fpr=watch_rr_fpr, conservative_z=0.0
    )
    (th_m3_v_w, th_m3_a_w), m3_watch_fpr = calibrate_or_thresholds_on_rr(
        [pv_g, pa_g], [pv_g[m_vr], pa_g[m_ar]], m_rr, target_rr_fpr=watch_rr_fpr, conservative_z=0.0
    )

    return {
        "target_rr_fpr": target_rr_fpr,
        "watch_rr_fpr": watch_rr_fpr,
        "T_vs": round(t_vs, 4),
        "T_as": round(t_as, 4),
        "T_vg": round(t_vg, 4),
        "T_ag": round(t_ag, 4),
        "T_j": round(t_j, 4),
        "th_m1_avg": round(th_m1, 6),
        "th_m2_v": round(th_m2_v, 6),
        "th_m2_a": round(th_m2_a, 6),
        "th_m3_v": round(th_m3_v, 6),
        "th_m3_a": round(th_m3_a, 6),
        "th_m2_v_watch": round(min(th_m2_v_w, th_m2_v), 6),
        "th_m2_a_watch": round(min(th_m2_a_w, th_m2_a), 6),
        "th_m3_v_watch": round(min(th_m3_v_w, th_m3_v), 6),
        "th_m3_a_watch": round(min(th_m3_a_w, th_m3_a), 6),
        "th_m3j_v": round(th_m3j_v, 6),
        "th_m3j_a": round(th_m3j_a, 6),
        "th_m3j_j": round(th_m3j_j, 6),
        "calib_rr_fpr_m2": round(m2_cal_fpr, 4),
        "calib_rr_fpr_m3": round(m3_cal_fpr, 4),
        "calib_rr_fpr_m3_watch": round(m3_watch_fpr, 4),
        "calib_rr_fpr_m3j": round(m3j_cal_fpr, 4),
    }


def evaluate_m1_m2_m3(preds: Dict[str, np.ndarray], cal: Dict[str, float]) -> Dict[str, float]:
    """在盲测集上同起跑线对比 M1（简单平均）、M2（分路独立）、M3（质量门控分路）与 M3+Joint。"""
    pv_s = sigmoid_np(preds["lv_single"] / cal["T_vs"])
    pa_s = sigmoid_np(preds["la_single"] / cal["T_as"])
    pv_g = sigmoid_np(preds["lv"] / cal["T_vg"])
    pa_g = sigmoid_np(preds["la"] / cal["T_ag"])
    pj = sigmoid_np(preds["lj"] / cal["T_j"])

    quad = preds["quad"]
    m_rr = quad == "RR"
    m_rf = quad == "RF"
    m_fr = quad == "FR"
    m_ff = quad == "FF"

    avg_score = 0.5 * (pv_s + pa_s)
    m1_rr_fpr = float((avg_score[m_rr] >= cal["th_m1_avg"]).mean()) if m_rr.any() else 0.0
    m1_rf_rec = float((avg_score[m_rf] >= cal["th_m1_avg"]).mean()) if m_rf.any() else 0.0
    m1_fr_rec = float((avg_score[m_fr] >= cal["th_m1_avg"]).mean()) if m_fr.any() else 0.0

    m2_v_hit = pv_s >= cal["th_m2_v"]
    m2_a_hit = pa_s >= cal["th_m2_a"]
    m2_trig = m2_v_hit | m2_a_hit

    m3_v_hit = pv_g >= cal["th_m3_v"]
    m3_a_hit = pa_g >= cal["th_m3_a"]
    m3_trig = m3_v_hit | m3_a_hit

    m3j_trig = (pv_g >= cal["th_m3j_v"]) | (pa_g >= cal["th_m3j_a"]) | (pj >= cal["th_m3j_j"])

    return {
        "M1_avg_RR_FPR": round(m1_rr_fpr, 4),
        "M1_avg_RF_recall": round(m1_rf_rec, 4),
        "M1_avg_FR_recall": round(m1_fr_rec, 4),
        "M2_split_RR_FPR": round(float(m2_trig[m_rr].mean()) if m_rr.any() else 0.0, 4),
        "M2_split_RF_recall": round(float(m2_trig[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M2_split_RF_audio_hit": round(float(m2_a_hit[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M2_split_RF_wrong_vision": round(float(m2_v_hit[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M2_split_FR_vision_hit": round(float(m2_v_hit[m_fr].mean()) if m_fr.any() else 0.0, 4),
        "M3_gated_RR_FPR": round(float(m3_trig[m_rr].mean()) if m_rr.any() else 0.0, 4),
        "M3_gated_RF_recall": round(float(m3_trig[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M3_gated_RF_audio_hit": round(float(m3_a_hit[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M3_gated_RF_wrong_vision": round(float(m3_v_hit[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "M3_gated_FR_vision_hit": round(float(m3_v_hit[m_fr].mean()) if m_fr.any() else 0.0, 4),
        "M3_gated_FF_both_hit": round(float((m3_v_hit & m3_a_hit)[m_ff].mean()) if m_ff.any() else 0.0, 4),
        "M3_plus_joint_RR_FPR": round(float(m3j_trig[m_rr].mean()) if m_rr.any() else 0.0, 4),
        "M3_plus_joint_RF_recall": round(float(m3j_trig[m_rf].mean()) if m_rf.any() else 0.0, 4),
        "vision_single_AUC": round(safe_auc(preds["yv"], pv_s), 4),
        "audio_single_AUC": round(safe_auc(preds["ya"], pa_s), 4),
        "vision_gated_AUC": round(safe_auc(preds["yv"], pv_g), 4),
        "audio_gated_AUC": round(safe_auc(preds["ya"], pa_g), 4),
    }


@torch.no_grad()
def evaluate_unseen_single_modalities(
    model: SilverEyeBase,
    v_df: pd.DataFrame,
    a_df: pd.DataFrame,
    cal: Dict[str, float],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Dict[str, float]:
    """自动评估跨未知生成器（unseen_gen_test）与跨未知声码器（unseen_vocoder_test）的单路泛化能力。"""
    model.eval()
    res: Dict[str, float] = {}
    pin = device.type == "cuda"

    v_real = v_df[(v_df["split"] == "blind_test") & (v_df["label"] == 0)]
    v_unseen_fake = v_df[v_df["split"] == "unseen_gen_test"]
    if len(v_real) > 0 and len(v_unseen_fake) > 0:
        v_eval = pd.concat([v_real, v_unseen_fake], ignore_index=True)
        loader = DataLoader(VisionDataset(v_eval, is_train=False), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
        ys, ls = [], []
        for batch in loader:
            out = model.forward_vision(batch["img"].to(device), batch["q_v"].to(device))
            ys.append(batch["label"].numpy())
            ls.append(out["logit"].cpu().numpy())
        y_all, p_all = np.concatenate(ys), sigmoid_np(np.concatenate(ls) / cal["T_vs"])
        res["unseen_gen_vision_AUC"] = round(safe_auc(y_all, p_all), 4)
        res["unseen_gen_vision_recall_at_th"] = round(float((p_all[y_all == 1] >= cal["th_m2_v"]).mean()), 4)
        if "th_m2_v_watch" in cal:
            res["unseen_gen_vision_recall_at_watch"] = round(float((p_all[y_all == 1] >= cal["th_m2_v_watch"]).mean()), 4)

    a_real = a_df[(a_df["split"] == "blind_test") & (a_df["label"] == 0)]
    a_unseen_fake = a_df[a_df["split"] == "unseen_vocoder_test"]
    if len(a_real) > 0 and len(a_unseen_fake) > 0:
        a_eval = pd.concat([a_real, a_unseen_fake], ignore_index=True)
        audio_fe = GpuAudioFeatureExtractor().to(device).eval()
        loader = DataLoader(AudioDataset(a_eval, bgm_paths=[], is_train=False), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
        ys, ls = [], []
        for batch in loader:
            out = model.forward_audio(audio_fe(batch["spec"].to(device)), batch["q_a"].to(device))
            ys.append(batch["label"].numpy())
            ls.append(out["logit"].cpu().numpy())
        y_all, p_all = np.concatenate(ys), sigmoid_np(np.concatenate(ls) / cal["T_as"])
        res["unseen_vocoder_audio_AUC"] = round(safe_auc(y_all, p_all), 4)
        res["unseen_vocoder_audio_recall_at_th"] = round(float((p_all[y_all == 1] >= cal["th_m2_a"]).mean()), 4)
        if "th_m2_a_watch" in cal:
            res["unseen_vocoder_audio_recall_at_watch"] = round(float((p_all[y_all == 1] >= cal["th_m2_a_watch"]).mean()), 4)

    return res


def export_and_verify_onnx(model: SilverEyeBase, export_dir: Path, monitor: TrainingMonitor) -> Dict[str, Dict[str, float]]:
    """导出 4 个独立端侧 ONNX 子图，并用 ONNXRuntime 逐一做数值误差验证。"""
    export_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    results = {}

    class VisionWrap(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, img, qv):
            o = self.m(img, qv)
            return o["feat"], o["logit"], o["avail_weight"]

    class AudioWrap(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, sp, qa):
            o = self.m(sp, qa)
            return o["feat"], o["logit"], o["avail_weight"]

    class TextWrap(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, ids, st):
            o = self.m(ids, st)
            return o["feat"], o["logit_ai_text"], o["logit_risk"], o["logit_scene"]

    class FusionWrap(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, fv, fa, ft, lv, la, av, aa, hv, ha):
            o = self.m(fv, fa, ft, lv, la, av, aa, hv, ha)
            return o["refined_logit_v"], o["refined_logit_a"], o["joint_logit"]

    specs = [
        ("vision_branch.onnx", VisionWrap(model_cpu.vision), (torch.randn(1, 3, 224, 224), torch.rand(1, 5)), ["img", "q_v"], ["feat_v", "logit_v", "avail_v"]),
        ("audio_branch.onnx", AudioWrap(model_cpu.audio), (torch.randn(1, 3, 80, 300), torch.rand(1, 5)), ["spec", "q_a"], ["feat_a", "logit_a", "avail_a"]),
        ("text_branch.onnx", TextWrap(model_cpu.text), (torch.randint(1, 100, (1, 192), dtype=torch.long), torch.tensor([1], dtype=torch.long)), ["input_ids", "source_type"], ["feat_t", "logit_ai_text", "logit_risk", "logit_scene"]),
        (
            "fusion_gate.onnx", FusionWrap(model_cpu.fusion),
            (torch.randn(1, 192), torch.randn(1, 192), torch.randn(1, 192), torch.randn(1), torch.randn(1), torch.rand(1), torch.rand(1), torch.ones(1), torch.ones(1)),
            ["f_v", "f_a", "f_t", "logit_v", "logit_a", "avail_v", "avail_a", "has_v", "has_a"],
            ["refined_logit_v", "refined_logit_a", "joint_logit"],
        ),
    ]

    for fname, mod, dummy_in, in_names, out_names in specs:
        out_path = export_dir / fname
        with torch.no_grad():
            pt_outs = mod(*dummy_in)
            torch.onnx.export(mod, dummy_in, str(out_path), input_names=in_names, output_names=out_names, opset_version=17, dynamo=False)
            sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            ort_in = {n: t.numpy() for n, t in zip(in_names, dummy_in)}
            ort_outs = sess.run(out_names, ort_in)
            max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_outs, ort_outs))
            size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
            results[fname] = {"size_mb": size_mb, "max_abs_diff": round(max_diff, 6)}
            monitor.log(f"  [ONNX OK] {fname:20s} | {size_mb:6.2f} MB | max_diff={max_diff:.2e}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SilverEye-Base 三阶段自动接力训练引擎（含断点续训与实时公网面板）")
    parser.add_argument("--data-root", type=str, default=str(WORKSPACE_ROOT))
    parser.add_argument("--smoke-test", action="store_true", help="本机 RTX 3050 极速全流程冒烟验证")
    parser.add_argument("--resume", action="store_true", help="自动从 checkpoints/resume_state.pt 断点续训（Epoch 级恢复）")
    parser.add_argument("--fresh", action="store_true", help="强制忽略并删除已有断点，从头重新训练")
    parser.add_argument("--vision-epochs", type=int, default=14)
    parser.add_argument("--audio-epochs", type=int, default=16)
    parser.add_argument("--text-epochs", type=int, default=8)
    parser.add_argument("--fusion-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--vision-backbone", type=str, default="convnext_atto", help="视觉主干网络（默认 convnext_atto，满足 INT8 <= 15MB 红线）")
    parser.add_argument("--vision-pretrained", action="store_true", help="视觉骨干加载 ImageNet 预训练权重（推荐开启）")
    parser.add_argument("--target-fpr", type=float, default=0.05, help="校准集全真人目标误报率（默认 5%）")
    parser.add_argument("--monitor-port", type=int, default=6006, help="实时 Web 面板监听端口（0 表示关闭；云端推荐 6006）")
    parser.add_argument("--public-tunnel", action="store_true", help="自动拉起免配置 Cloudflare HTTPS 公网监控链接")
    parser.add_argument("--keep-alive-sec", type=int, default=0, help="训练完成后监控面板额外保持存活秒数（默认 0）")
    parser.add_argument("--stop-after-stage", type=str, default="", choices=["", "vision", "audio", "text", "fusion"], help="测试用：完成指定阶段后主动停止以验证断点续训")
    parser.add_argument("--init-from", type=str, default="", help="可选：从已有权重热加载保留分支（配合 --keep-branches 使用）")
    parser.add_argument("--keep-branches", type=str, default="", help="逗号分隔保留并跳过训练的阶段，如 vision,text（用于 v2.1 增量精调）")
    parser.add_argument("--model-version", type=str, default="SilverEye-Base v2.1", help="写入报告的模型版本标签")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_test:
        args.vision_epochs = min(args.vision_epochs, 2) if args.stop_after_stage else 1
        args.audio_epochs = min(args.audio_epochs, 2) if args.stop_after_stage else 1
        args.text_epochs = 1
        args.fusion_epochs = 1
        args.batch_size = 16
        args.num_workers = 0
        smoke_limit = 96
    else:
        smoke_limit = 0

    seed_everything(args.seed)
    data_root = Path(args.data_root).resolve()
    setup_d_drive_env(data_root)

    splits_dir = data_root / "03_splits"
    ckpt_dir = data_root / "checkpoints"
    report_dir = data_root / "reports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    resume_file = ckpt_dir / ("smoke_resume_state.pt" if args.smoke_test else "resume_state.pt")
    if args.fresh and resume_file.exists():
        resume_file.unlink(missing_ok=True)

    stage_epochs = {
        "vision": args.vision_epochs,
        "audio": args.audio_epochs,
        "text": args.text_epochs,
        "fusion": args.fusion_epochs,
    }
    total_units = sum(stage_epochs.values()) + 1  # +1 代表 Phase 3 校准、盲测与 ONNX 导出
    monitor = TrainingMonitor(
        report_dir=report_dir,
        port=args.monitor_port,
        enable_web=(args.monitor_port > 0),
        enable_tunnel=args.public_tunnel,
        total_units=total_units,
    )
    monitor.start()

    def _sig_handler(signum, frame):
        monitor.log(f"[SIGNAL {signum}] 收到中断信号，最近一个完成的 Epoch 断点已原子保存至 {resume_file}，可随时用 --resume 无缝续训！")
        monitor.set_status("error", "已被用户/系统中断（断点安全）")
        monitor.close()
        sys.exit(130)

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_en, amp_dt, use_sc = get_amp_config(device, True)
        monitor.log(f"[SilverEye-Base] root={data_root} | Device={device} | AMP={amp_en}({amp_dt}, scaler={use_sc}) | resume={args.resume} | smoke={args.smoke_test}")

        v_df = remap_paths_if_needed(pd.read_parquet(splits_dir / "vision_splits.parquet"), data_root, ["file_path"])
        a_df = remap_paths_if_needed(pd.read_parquet(splits_dir / "audio_splits.parquet"), data_root, ["file_path"])
        t_df = pd.read_parquet(splits_dir / "text_splits.parquet")
        av_df = remap_paths_if_needed(pd.read_parquet(splits_dir / "av_paired_splits.parquet"), data_root, ["vision_path", "audio_path"])
        bgm_paths = load_bgm_paths(data_root)

        assert Path(v_df["file_path"].iloc[0]).exists(), f"Vision path missing: {v_df['file_path'].iloc[0]}"
        assert Path(a_df["file_path"].iloc[0]).exists(), f"Audio path missing: {a_df['file_path'].iloc[0]}"
        monitor.log(f"[Data] vision={len(v_df)}, audio={len(a_df)}, text={len(t_df)}, av_paired={len(av_df)}, bgm_clips={len(bgm_paths)}")

        model = SilverEyeBase(vision_backbone=args.vision_backbone, vision_pretrained=args.vision_pretrained).to(device)
        param_info = model.parameter_summary()
        monitor.log(f"[Model] SilverEye-Base v2 ({args.vision_backbone}) | Params: {param_info}")
        assert param_info["est_int8_mb"] <= 15.0, f"INT8 预算超限: {param_info['est_int8_mb']} MB > 15.0 MB"

        monitor.set_config({
            "Model Version": f"SilverEye-Base v2 ({args.vision_backbone})",
            "Mode": "Smoke Test" if args.smoke_test else "Full Cloud/Local Train",
            "Device / AMP": f"{device} / {amp_dt} (scaler={use_sc})",
            "Vision Pretrained": args.vision_pretrained,
            "Batch Size / Workers": f"{args.batch_size} / {args.num_workers}",
            "Epochs (V/A/T/F)": f"{args.vision_epochs} / {args.audio_epochs} / {args.text_epochs} / {args.fusion_epochs}",
            "Learning Rates (V/A/T/F)": "2.5e-4 / 5e-4 / 6e-4 / 3e-4",
            "Regularization": "LabelSmooth 0.05 + Mixup + AAC-Sim + SpecAugment + ASR-Noise",
            "Target RR FPR": f"{args.target_fpr * 100:.1f}% (Conservative z=1.0 + Watch 14%)",
            "Data Scale (V/A/T/AV)": f"{len(v_df):,} / {len(a_df):,} / {len(t_df):,} / {len(av_df):,}",
            "BGM Clips": len(bgm_paths),
            "Model Params": f"{param_info['total_M']} M (INT8 ~{param_info['est_int8_mb']} MB <= 15MB)",
            "Resume Enabled": args.resume,
            "Seed": args.seed,
        })

        resumer = ResumeManager(resume_file, enabled=args.resume and (not args.fresh))
        resumer.try_load(model, monitor, stage_epochs)
        if args.init_from and Path(args.init_from).exists():
            init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
            src_sd = init_ckpt["model"] if "model" in init_ckpt else init_ckpt
            keep_set = {s.strip() for s in args.keep_branches.split(",") if s.strip()}
            loaded_keys = []
            cur_sd = model.state_dict()
            for k, v in src_sd.items():
                prefix = k.split(".", 1)[0]
                if (not keep_set or prefix in keep_set) and k in cur_sd and cur_sd[k].shape == v.shape:
                    cur_sd[k] = v
                    loaded_keys.append(k)
            model.load_state_dict(cur_sd)
            for st_name in keep_set:
                if st_name not in resumer.data["completed_stages"]:
                    resumer.data["completed_stages"].append(st_name)
                    resumer.data["stage_metrics"][st_name] = {"reused_from": str(Path(args.init_from).name)}
            monitor.log(f"[INIT-FROM] Loaded {len(loaded_keys)} tensors from {args.init_from} | kept & skipped stages: {sorted(keep_set)}")
        model.to(device)

        # Phase 1: 三路单模态底座强化
        monitor.log("\n=== Phase 1: Single-Modality Base Training ===")
        u_v = 0.0
        m_v = train_vision_phase1(model, v_df, device, args.vision_epochs, args.batch_size, args.num_workers, 2.5e-4, True, smoke_limit, monitor, resumer, u_v)
        if args.stop_after_stage == "vision":
            monitor.log("[STOP-AFTER-STAGE] vision completed; resume checkpoint verified.")
            monitor.set_status("done", "阶段测试暂停（Vision 断点已存）")
            return

        u_a = float(args.vision_epochs)
        m_a = train_audio_phase1(model, a_df, bgm_paths, device, args.audio_epochs, args.batch_size, args.num_workers, 5e-4, True, smoke_limit, monitor, resumer, u_a)
        if args.stop_after_stage == "audio":
            monitor.log("[STOP-AFTER-STAGE] audio completed; resume checkpoint verified.")
            monitor.set_status("done", "阶段测试暂停（Audio 断点已存）")
            return

        u_t = u_a + float(args.audio_epochs)
        m_t = train_text_phase1(model, t_df, device, args.text_epochs, args.batch_size * 2, args.num_workers, 6e-4, True, smoke_limit, monitor, resumer, u_t)
        p1_ckpt = ckpt_dir / ("silvereye_smoke_phase1.pt" if args.smoke_test else "silvereye_base_phase1.pt")
        atomic_save_checkpoint({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "params": param_info, "metrics": {**m_v, **m_a, **m_t}}, p1_ckpt)
        if args.stop_after_stage == "text":
            monitor.log("[STOP-AFTER-STAGE] text completed; Phase 1 checkpoint saved.")
            monitor.set_status("done", "阶段测试暂停（Phase 1 已存）")
            return

        # Phase 2: 真实困难样本挖掘 + 质量门控融合
        monitor.log("\n=== Phase 2: Hard-Sample Mining & Quality-Gated AV Fusion Training ===")
        u_f = u_t + float(args.text_epochs)
        m_f = mine_hard_negatives_and_refine_fusion(
            model, av_df, bgm_paths, device, args.fusion_epochs, max(8, args.batch_size // 2), args.num_workers, 3e-4, True, smoke_limit, monitor, resumer, u_f
        )
        final_ckpt = ckpt_dir / ("silvereye_smoke_final.pt" if args.smoke_test else "silvereye_base_final.pt")
        atomic_save_checkpoint({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "params": param_info}, final_ckpt)
        if args.stop_after_stage == "fusion":
            monitor.log("[STOP-AFTER-STAGE] fusion completed; Phase 2 checkpoint saved.")
            monitor.set_status("done", "阶段测试暂停（Phase 2 已存）")
            return

        # Phase 3: 校准 + 5 套盲测 + 特征缓存 + ONNX 校验
        monitor.log("\n=== Phase 3: Calibration, M1/M2/M3 & Unseen Benchmark, Feature Cache & ONNX Verification ===")
        monitor.update_step("eval", "Phase 3 · 校准、盲测与 ONNX 导出", 1, 1, 1, 3, None, None, "evaluating", u_f + float(args.fusion_epochs))

        calib_df = av_df[av_df["split"] == "calib"]
        test_df = av_df[av_df["split"] == "blind_test"]
        unseen_av_df = av_df[av_df["split"] == "unseen_blind_test"]
        t_test_df = t_df[t_df["split"] == "blind_test"]
        if smoke_limit > 0:
            calib_df = calib_df.sample(n=min(len(calib_df), smoke_limit), random_state=42)
            test_df = test_df.sample(n=min(len(test_df), smoke_limit), random_state=42)
            if len(unseen_av_df) > 0:
                unseen_av_df = unseen_av_df.sample(n=min(len(unseen_av_df), smoke_limit), random_state=42)
            t_test_df = t_test_df.sample(n=min(len(t_test_df), smoke_limit * 2), random_state=42)

        calib_preds = collect_av_predictions(model, calib_df, device, args.batch_size, args.num_workers)
        cal = fit_calibration_bundle(calib_preds, target_rr_fpr=args.target_fpr)

        test_preds = collect_av_predictions(model, test_df, device, args.batch_size, args.num_workers)
        bench = evaluate_m1_m2_m3(test_preds, cal)

        unseen_bench: Dict[str, float] = {}
        unseen_preds: Dict[str, np.ndarray] = {}
        if len(unseen_av_df) > 0:
            unseen_preds = collect_av_predictions(model, unseen_av_df, device, args.batch_size, args.num_workers)
            unseen_bench = evaluate_m1_m2_m3(unseen_preds, cal)

        unseen_single = evaluate_unseen_single_modalities(model, v_df, a_df, cal, device, args.batch_size, args.num_workers)
        text_test_metrics = evaluate_text_split(model, t_test_df, device, args.batch_size * 2, args.num_workers)

        monitor.log(f"  [Calibration] {json.dumps(cal, indent=2)}")
        monitor.log(f"  [BlindTest Benchmark] {json.dumps(bench, indent=2)}")
        if unseen_bench:
            monitor.log(f"  [Unseen AV Benchmark] {json.dumps(unseen_bench, indent=2)}")
        if unseen_single:
            monitor.log(f"  [Unseen Single-Modality] {json.dumps(unseen_single, indent=2)}")
        monitor.log(f"  [Text BlindTest] {json.dumps(text_test_metrics, indent=2)}")

        cache_name = "smoke_cached_features.npz" if args.smoke_test else "silvereye_base_cached_features.npz"
        cache_payload = {
            "calib_lv_single": calib_preds["lv_single"], "calib_la_single": calib_preds["la_single"],
            "calib_lv": calib_preds["lv"], "calib_la": calib_preds["la"], "calib_lj": calib_preds["lj"],
            "calib_yv": calib_preds["yv"], "calib_ya": calib_preds["ya"], "calib_quad": calib_preds["quad"],
            "test_lv_single": test_preds["lv_single"], "test_la_single": test_preds["la_single"],
            "test_lv": test_preds["lv"], "test_la": test_preds["la"], "test_lj": test_preds["lj"],
            "test_yv": test_preds["yv"], "test_ya": test_preds["ya"], "test_quad": test_preds["quad"],
            "test_fv": test_preds["fv"], "test_fa": test_preds["fa"],
        }
        if unseen_preds:
            cache_payload.update({
                "unseen_lv_single": unseen_preds["lv_single"], "unseen_la_single": unseen_preds["la_single"],
                "unseen_lv": unseen_preds["lv"], "unseen_la": unseen_preds["la"], "unseen_lj": unseen_preds["lj"],
                "unseen_yv": unseen_preds["yv"], "unseen_ya": unseen_preds["ya"], "unseen_quad": unseen_preds["quad"],
            })
        np.savez_compressed(report_dir / cache_name, **cache_payload)

        onnx_dir = ckpt_dir / ("onnx_smoke" if args.smoke_test else "onnx_export")
        onnx_res = export_and_verify_onnx(model, onnx_dir, monitor)

        # 汇总推送至实时面板
        panel_bench = {
            "BlindTest · M1 SimpleAvg (RR_FPR / RF_Rec)": f"{bench['M1_avg_RR_FPR']} / {bench['M1_avg_RF_recall']}",
            "BlindTest · M2 Split (RR_FPR / RF_Rec / WrongVis)": f"{bench['M2_split_RR_FPR']} / {bench['M2_split_RF_recall']} / {bench['M2_split_RF_wrong_vision']}",
            "BlindTest · M3 Gated (RR_FPR / RF_Rec / WrongVis)": f"{bench['M3_gated_RR_FPR']} / {bench['M3_gated_RF_recall']} / {bench['M3_gated_RF_wrong_vision']}",
            "BlindTest · Vision / Audio Gated AUC": f"{bench['vision_gated_AUC']} / {bench['audio_gated_AUC']}",
            "Unseen Gen Vision AUC": unseen_single.get("unseen_gen_vision_AUC", "--"),
            "Unseen Vocoder Audio AUC": unseen_single.get("unseen_vocoder_audio_AUC", "--"),
            "Text BlindTest (Scene / AI / Risk)": f"{text_test_metrics['scene_acc']} / {text_test_metrics['ai_text_auc']} / {text_test_metrics['risk_auc']}",
            "ONNX 4 Subgraphs Max Diff": max(v["max_abs_diff"] for v in onnx_res.values()),
        }
        monitor.set_benchmarks(panel_bench)

        elapsed_total = round(monitor.snapshot()["elapsed_sec"], 1)
        summary = {
            "model_version": args.model_version,
            "vision_backbone": args.vision_backbone,
            "mode": "smoke_test" if args.smoke_test else "full_train",
            "elapsed_sec": elapsed_total,
            "params": param_info,
            "phase1": {**m_v, **m_a, **m_t},
            "phase2": m_f,
            "calibration": cal,
            "blind_test_benchmark": bench,
            "unseen_av_benchmark": unseen_bench,
            "unseen_single_modality": unseen_single,
            "text_blind_test": text_test_metrics,
            "onnx_verification": onnx_res,
        }
        rep_name = "smoke_train_summary.json" if args.smoke_test else "full_train_summary.json"
        (report_dir / rep_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        monitor.set_status("done", "全部三阶段训练与 ONNX 校验完成", progress=1.0)
        monitor.log(f"\n[ALL DONE] Total Elapsed {elapsed_total}s | Summary saved to {report_dir / rep_name}")

        if args.keep_alive_sec > 0:
            monitor.log(f"[Monitor] Dashboard will stay alive for {args.keep_alive_sec}s so you can inspect final charts...")
            time.sleep(args.keep_alive_sec)
    except Exception as e:
        monitor.log(f"[ERROR] {type(e).__name__}: {e}")
        monitor.set_status("error", f"训练异常: {type(e).__name__}")
        raise
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
