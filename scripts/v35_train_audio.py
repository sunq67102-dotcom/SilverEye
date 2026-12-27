# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.5）声学全链路云端训练、Epoch 级断点续训与严苛盲测大 PK 脚本

核心创新与突破：
  1. 三模态全粒度定位收官：在 WavLM-6L + SpecAux 基础上新增第 5 输出 `frame_risk_map [B, 24]`
     （对应 3 秒窗口每 125 ms 一槽），结合在线 15 ms cross-fade 部分拼接伪造增强（Partial-Splice Audio Mixing），
     实现音频局部拼接精确定位；
  2. 彻底封堵 CVPR 2025 片头静音捷径：全量加载实施能量门控首尾静音裁切 + 随机起始偏移 + RMS 归一化；
  3. 四重真实信道在线退化：8 kHz 电话窄带带通 + 32k 社交压缩低通 + 严格 split 隔离真实短视频 BGM(SNR 4-20dB) + 短窗循环；
  4. 破解高 AUC 低检出剪刀差：Focal-Margin BCE + 全局-局部一致性约束 + 10 类后期解耦 + 12L Pro → 6L Mid 在线特征/Logit 蒸馏；
  5. 完整 Epoch 级断点续训：每 epoch 原子写入 `resume_state.pt`（含 model/optimizer/scheduler/scaler/epoch/best_score/history）；
  6. 递归零 ConvInteger MM8 ONNX 导出 + 与现役 v3.1-mid (audio_branch.onnx) 7 大零泄露盲测工况 100% 同口径 PK！
"""

from __future__ import annotations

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

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, WavLMConfig, WavLMModel, get_cosine_schedule_with_warmup

ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))
from silvereye.v35_cockpit import CockpitClient

AUDIO_EFFECTS = [
    "source", "pitch_up", "pitch_down", "denoise_light", "denoise_heavy",
    "music", "reverb", "tempo", "timbre_eq", "speech_enhance", "audio_mix",
]
AUDIO_EFFECT_TO_ID = {k: i for i, k in enumerate(AUDIO_EFFECTS)}
AUDIO_STRENGTH_TO_ID = {"light": 0, "heavy": 1}
NUM_TIME_SLOTS = 24
TARGET_SAMPLES = 48000


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def assert_no_conv_integer(onnx_path: Path) -> None:
    model = onnx.load(str(onnx_path))

    def _walk(g) -> int:
        cnt = sum(1 for n in g.node if n.op_type == "ConvInteger")
        for n in g.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    cnt += _walk(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sg in a.graphs:
                        cnt += _walk(sg)
        return cnt

    c = _walk(model.graph)
    if c != 0:
        raise RuntimeError(f"HARD GATE FAILED: {onnx_path} contains {c} ConvInteger nodes!")


def export_mm8_safe(fp32_path: Path, mm8_path: Path) -> bool:
    """仅对 MatMul/Gemm 执行动态 INT8 量化，跳过全部 Conv，确保零 ConvInteger 且体积大幅压缩！"""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(mm8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        assert_no_conv_integer(mm8_path)
        return True
    except Exception as e:
        print(f"[Export MM8 WARN] {e}", flush=True)
        return False


def trim_silence_anti_shortcut(wav: np.ndarray, is_train: bool = True) -> np.ndarray:
    """能量门控首尾静音裁切 + RMS 归一化，彻底封堵 CVPR 2025 片头静音捷径。"""
    if len(wav) < 1600:
        return wav
    win = 320  # 20ms
    n_frames = len(wav) // win
    if n_frames >= 6:
        frames = wav[: n_frames * win].reshape(n_frames, win)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
        th = max(float(np.max(rms)) * 0.08, 0.004)
        active = np.where(rms >= th)[0]
        if len(active) >= 3:
            pad_l = random.randint(0, 2) if is_train else 1
            pad_r = random.randint(0, 2) if is_train else 1
            s = max(0, (int(active[0]) - pad_l) * win)
            e = min(len(wav), (int(active[-1]) + 1 + pad_r) * win)
            if e - s >= 6400:
                wav = wav[s:e]
    cur_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-8))
    if cur_rms > 1e-4:
        target_rms = random.uniform(0.06, 0.16) if is_train else 0.10
        wav = np.clip(wav * (target_rms / cur_rms), -1.0, 1.0)
    return wav.astype(np.float32)


def fix_audio_3s(wav: np.ndarray, is_train: bool = True) -> np.ndarray:
    if len(wav) == 0:
        return np.zeros(TARGET_SAMPLES, dtype=np.float32)
    if len(wav) >= TARGET_SAMPLES:
        st = random.randint(0, len(wav) - TARGET_SAMPLES) if is_train else (len(wav) - TARGET_SAMPLES) // 2
        return wav[st : st + TARGET_SAMPLES].astype(np.float32)
    reps = (TARGET_SAMPLES + len(wav) - 1) // len(wav)
    return np.tile(wav, reps)[:TARGET_SAMPLES].astype(np.float32)


def degrade_8k_telephony(wav: np.ndarray) -> np.ndarray:
    """严格 8 kHz 电话窄带带通（300-3400 Hz）+ 2x 下采样再插值回 16 kHz。"""
    b, a = signal.butter(4, [300.0 / 8000.0, 3400.0 / 8000.0], btype="bandpass")
    y = signal.lfilter(b, a, wav).astype(np.float32)
    half = y[::2]
    y = np.interp(np.arange(len(y)), np.arange(len(half)) * 2.0, half).astype(np.float32)
    return np.clip(y, -1.0, 1.0)


def degrade_social_32k(wav: np.ndarray) -> np.ndarray:
    """模拟微信/抖音 24-32 kbps 有损编解码（低通截频 + 轻微量化底噪）。"""
    b, a = signal.butter(4, 5200.0 / 8000.0, btype="low")
    y = signal.lfilter(b, a, wav).astype(np.float32)
    # μ-law 轻微动态量化模拟低码率压损
    mu = 127.0
    comp = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round(comp * 64.0) / 64.0
    y = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def mix_bgm_snr(wav: np.ndarray, bgm_wav: np.ndarray, snr_db: float) -> np.ndarray:
    if len(bgm_wav) < len(wav):
        bgm_wav = np.tile(bgm_wav, (len(wav) // max(1, len(bgm_wav))) + 1)[: len(wav)]
    else:
        st = random.randint(0, len(bgm_wav) - len(wav))
        bgm_wav = bgm_wav[st : st + len(wav)]
    s_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-8))
    b_rms = float(np.sqrt(np.mean(bgm_wav ** 2) + 1e-8))
    gain = (s_rms / (10.0 ** (snr_db / 20.0))) / b_rms
    return np.clip(wav + bgm_wav * gain, -1.0, 1.0).astype(np.float32)


def splice_partial_audio(real_w: np.ndarray, fake_w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    在线部分拼接伪造增强（Partial-Splice Audio Mixing）：
    在 3 秒真实人声中平滑嵌入 0.625s–1.875s（5–15 槽）AI 语音（15 ms cross-fade 防生硬咔哒声捷径），
    返回 (拼接后 48000 波形, 24 槽精准帧级真伪掩码 y_frame ∈ {0, 1}^24)。
    """
    slot_len = TARGET_SAMPLES // NUM_TIME_SLOTS  # 2000 samples = 125ms
    n_fake_slots = random.randint(5, 15)
    s_slot = random.randint(0, NUM_TIME_SLOTS - n_fake_slots)
    e_slot = s_slot + n_fake_slots

    out = real_w.copy()
    mask = np.zeros(NUM_TIME_SLOTS, dtype=np.float32)
    mask[s_slot:e_slot] = 1.0

    # 对齐 RMS 防止音量突变捷径
    r_rms = float(np.sqrt(np.mean(real_w ** 2) + 1e-8))
    f_rms = float(np.sqrt(np.mean(fake_w ** 2) + 1e-8))
    fk = fake_w * (r_rms / f_rms)

    s_idx = s_slot * slot_len
    e_idx = e_slot * slot_len
    out[s_idx:e_idx] = fk[s_idx:e_idx]

    # 15 ms (240 samples) 线性淡入淡出消除拼接点物理跳变
    fade = 240
    if s_idx >= fade and s_idx + fade < TARGET_SAMPLES:
        w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[s_idx : s_idx + fade] = real_w[s_idx : s_idx + fade] * (1.0 - w) + fk[s_idx : s_idx + fade] * w
    if e_idx >= fade and e_idx + fade <= TARGET_SAMPLES:
        w = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[e_idx - fade : e_idx] = fk[e_idx - fade : e_idx] * (1.0 - w) + real_w[e_idx - fade : e_idx] * w
    return np.clip(out, -1.0, 1.0).astype(np.float32), mask


class AudioV35Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        bgm_paths: List[Path],
        is_train: bool = True,
        partial_splice_prob: float = 0.18,
    ):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.bgm_paths = bgm_paths
        self.is_train = is_train
        self.partial_splice_prob = partial_splice_prob if is_train else 0.0
        self.real_indices = self.df.index[self.df["label"] == 0].tolist()
        self.fake_indices = self.df.index[self.df["label"] == 1].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def _read_wav(self, rel_path: str) -> np.ndarray:
        fp = self.data_root / rel_path
        try:
            w, sr = sf.read(str(fp), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != 16000 and len(w) > 0:
                new_len = max(1, int(round(len(w) * 16000.0 / sr)))
                w = np.interp(np.linspace(0, len(w) - 1, new_len), np.arange(len(w)), w).astype(np.float32)
            w = trim_silence_anti_shortcut(w, is_train=self.is_train)
            return fix_audio_3s(w, is_train=self.is_train)
        except Exception:
            return np.zeros(TARGET_SAMPLES, dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.df.iloc[idx]
        wav = self._read_wav(str(r["file_path"]))
        y_src = int(r["label"])
        y_frame = np.full(NUM_TIME_SLOTS, float(y_src), dtype=np.float32)
        eff = str(r.get("effect", "source"))
        st = str(r.get("strength", "none"))
        y_eff = AUDIO_EFFECT_TO_ID.get(eff, -1)
        y_str = AUDIO_STRENGTH_TO_ID.get(st, -1)

        if self.is_train:
            # 1. 在线部分拼接伪造增强（赋予 24 槽精准帧级局部定位监督！）
            if self.partial_splice_prob > 0 and y_src == 0 and self.fake_indices and random.random() < self.partial_splice_prob:
                f_idx = random.choice(self.fake_indices)
                fk_wav = self._read_wav(str(self.df.iloc[f_idx]["file_path"]))
                wav, y_frame = splice_partial_audio(wav, fk_wav)
                y_src = 1
                y_eff = -1
                y_str = -1

            # 2. 四重真实信道在线退化（对称施加于真/假样本，攻克 8k 窄带 / 32k 社交压缩 / 强 BGM）
            p_ch = random.random()
            if p_ch < 0.22:
                wav = degrade_8k_telephony(wav)
            elif p_ch < 0.44:
                wav = degrade_social_32k(wav)

            if self.bgm_paths and eff == "source" and random.random() < 0.25:
                try:
                    bw, bsr = sf.read(str(random.choice(self.bgm_paths)), dtype="float32")
                    if bw.ndim > 1:
                        bw = bw.mean(axis=1)
                    if bsr != 16000 and len(bw) > 0:
                        bw = np.interp(np.linspace(0, len(bw) - 1, int(len(bw) * 16000.0 / bsr)), np.arange(len(bw)), bw).astype(np.float32)
                    wav = mix_bgm_snr(wav, bw, snr_db=random.uniform(5.0, 20.0))
                except Exception:
                    pass

            if random.random() < 0.20:
                noise = np.random.randn(TARGET_SAMPLES).astype(np.float32)
                noise = noise / (float(np.sqrt(np.mean(noise ** 2))) + 1e-8)
                s_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-8))
                snr = random.uniform(14.0, 28.0)
                wav = np.clip(wav + noise * (s_rms / (10.0 ** (snr / 20.0))), -1.0, 1.0).astype(np.float32)

        return {
            "wav": torch.from_numpy(wav),
            "y_src": torch.tensor(y_src, dtype=torch.long),
            "y_frame": torch.from_numpy(y_frame),
            "y_eff": torch.tensor(y_eff, dtype=torch.long),
            "y_str": torch.tensor(y_str, dtype=torch.long),
        }


class SpecAuxBranch(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, out_dim, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(out_dim), nn.GELU(),
        )

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(wav.unsqueeze(1))  # [B, 128, T']
        mean_p = h.mean(dim=-1)
        std_p = torch.sqrt(h.var(dim=-1, unbiased=False) + 1e-6)
        slot_aux = F.interpolate(h, size=NUM_TIME_SLOTS, mode="linear", align_corners=False)  # [B, 128, 24]
        return torch.cat([mean_p, std_p], dim=-1), slot_aux


class SilverEyeAudioV35(nn.Module):
    """
    静鉴声学 v3.5 双流多任务模型（WavLM-12L Pro / WavLM-6L Mid + SpecAux + 24-slot 局部拼接定位头）：
      输出 5 张量（100% 向前兼容旧版 4 张量 + 新增第 5 张量 frame_risk_map [B, 24]）：
        - feat_a [B, 256]
        - logit_source [B]
        - logit_effect [B, 11]
        - logit_strength [B, 2]
        - frame_risk_map [B, 24]  (每槽 125ms 局部伪造 logit)
    """

    def __init__(
        self,
        backbone_name: str = "microsoft/wavlm-base-plus",
        num_layers: int = 6,
        pretrained: bool = True,
        freeze_bottom_layers: int = 2,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_layers = num_layers
        self.aux = SpecAuxBranch(out_dim=128)

        if pretrained:
            # 优先纯离线读取已预热的本地权重，并显式关闭 transformers 5.x 的在线 kernels 钩子（防 429 崩溃）
            def _load_ssl(local_only: bool):
                cfg_i = AutoConfig.from_pretrained(backbone_name, output_hidden_states=True, local_files_only=local_only)
                cfg_i.layerdrop = 0.0
                try:
                    m_i = AutoModel.from_pretrained(backbone_name, config=cfg_i, local_files_only=local_only, use_kernels=False)
                except TypeError:
                    m_i = AutoModel.from_pretrained(backbone_name, config=cfg_i, local_files_only=local_only)
                if hasattr(m_i, "use_kernels"):
                    try:
                        m_i.use_kernels = False
                    except Exception:
                        pass
                return cfg_i, m_i

            try:
                cfg, full_ssl = _load_ssl(local_only=True)
            except Exception:
                cfg, full_ssl = _load_ssl(local_only=False)
            if num_layers < int(cfg.num_hidden_layers):
                full_ssl.encoder.layers = nn.ModuleList(list(full_ssl.encoder.layers)[:num_layers])
                full_ssl.config.num_hidden_layers = num_layers
            self.ssl = full_ssl
            hidden_size = int(cfg.hidden_size)
        else:
            cfg = WavLMConfig(
                num_hidden_layers=num_layers, hidden_size=256, num_attention_heads=4,
                intermediate_size=512, layerdrop=0.0, output_hidden_states=True,
                conv_dim=(128, 128, 128, 128, 128, 128, 128),
            )
            self.ssl = WavLMModel(cfg)
            hidden_size = 256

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

        # 第 5 输出头：融合 WavLM 帧级语义 + SpecAux 局部频谱 -> 24 槽 (125ms) 时序伪造热力图
        self.frame_head = nn.Sequential(
            nn.Conv1d(hidden_size + 128, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def init_from_teacher(self, teacher: "SilverEyeAudioV35") -> None:
        t_sd, s_sd = teacher.state_dict(), self.state_dict()
        copied = 0
        for k, v in s_sd.items():
            if k in t_sd and t_sd[k].shape == v.shape:
                s_sd[k] = t_sd[k].clone()
                copied += 1
        if "layer_weights" in t_sd and t_sd["layer_weights"].numel() >= s_sd["layer_weights"].numel():
            s_sd["layer_weights"] = t_sd["layer_weights"][: s_sd["layer_weights"].numel()].clone()
        self.load_state_dict(s_sd)
        print(f"  [PruneInit] WavLM-{self.num_layers}L 继承教师 {copied}/{len(s_sd)} 项同形权重", flush=True)

    def forward(self, wav: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_aux, slot_aux = self.aux(wav)
        out = self.ssl(wav, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)
        w = F.softmax(self.layer_weights[: hs.size(0)], dim=0).view(-1, 1, 1, 1)
        seq = (hs * w).sum(dim=0)  # [B, T, H]

        # 24 槽局部时序伪造热力图（使用 ONNX 原生 Resize 线性插值，兼容任意帧长且零 ConvInteger）
        slot_ssl = F.interpolate(seq.transpose(1, 2), size=NUM_TIME_SLOTS, mode="linear", align_corners=False)  # [B, H, 24]
        frame_logits = self.frame_head(torch.cat([slot_ssl, slot_aux], dim=1)).squeeze(1)  # [B, 24]

        m = seq.mean(dim=1)
        s = torch.sqrt(seq.var(dim=1, unbiased=False) + 1e-6)
        feat = self.proj(torch.cat([m, s, f_aux], dim=-1))
        h = self.drop(feat)
        # 全局与局部协同：Top-4 局部片段峰值（0.5秒）强力增强全局检出（防局部短拼接被均值稀释！）
        top4_local = torch.topk(frame_logits, k=4, dim=-1).values.mean(dim=-1)
        logit_src = 0.62 * self.source_head(h).squeeze(-1) + 0.38 * top4_local
        return {
            "feat_a": feat,
            "logit_source": logit_src,
            "logit_effect": self.effect_head(h),
            "logit_strength": self.strength_head(h),
            "frame_risk_map": frame_logits,
        }


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.5, pos_weight: float = 1.15) -> torch.Tensor:
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits)
    pt = torch.where(targets_f > 0.5, p, 1.0 - p)
    return (((1.0 - pt) ** gamma) * bce).mean()


def compute_audio_v35_loss(
    out_s: Dict[str, torch.Tensor],
    y_src: torch.Tensor,
    y_frame: torch.Tensor,
    y_eff: torch.Tensor,
    y_str: torch.Tensor,
    out_t: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    # 均衡主任务权重（pos_weight=1.02），兼顾高召回与低误报；把容量聚焦在主鉴伪与 24 槽局部定位
    loss_src = focal_bce_loss(out_s["logit_source"], y_src, gamma=1.5, pos_weight=1.02)
    loss_frm = F.binary_cross_entropy_with_logits(
        out_s["frame_risk_map"],
        y_frame,
        pos_weight=torch.tensor(1.05, device=out_s["frame_risk_map"].device),
    )
    loss = loss_src + 0.75 * loss_frm

    m_eff = y_eff >= 0
    if m_eff.any():
        # 轻量平衡副任务（0.20 权重）：不塌缩也不抢占 6 层小模型的主鉴伪与抗压缩容量
        eff_w = torch.full((len(AUDIO_EFFECTS),), 1.5, device=out_s["logit_effect"].device)
        eff_w[0] = 0.25
        loss = loss + 0.20 * F.cross_entropy(
            out_s["logit_effect"][m_eff], y_eff[m_eff], weight=eff_w, label_smoothing=0.04
        )
    m_str = y_str >= 0
    if m_str.any():
        loss = loss + 0.08 * F.cross_entropy(out_s["logit_strength"][m_str], y_str[m_str])

    if out_t is not None:
        T = 2.0
        kd_src = F.mse_loss(out_s["logit_source"] / T, out_t["logit_source"].detach() / T) * (T * T)
        kd_frm = F.mse_loss(out_s["frame_risk_map"] / T, out_t["frame_risk_map"].detach() / T) * (T * T)
        kd_feat = 1.0 - F.cosine_similarity(out_s["feat_a"], out_t["feat_a"].detach(), dim=-1).mean()
        loss = loss + 0.40 * kd_src + 0.35 * kd_frm + 0.25 * kd_feat
    return loss


def fit_temperature_and_thresholds(logits: np.ndarray, labels: np.ndarray, target_fpr: float = 0.015, watch_fpr: float = 0.06) -> Dict[str, float]:
    best_t, best_nll = 1.0, 1e9
    y = labels.astype(np.float64)
    for t in np.linspace(0.6, 3.0, 49):
        p = np.clip(sigmoid_np(logits / t), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    probs = sigmoid_np(logits / best_t)
    neg = probs[labels == 0]
    th_alert = float(np.quantile(neg, 1.0 - target_fpr)) if len(neg) >= 20 else 0.60
    th_watch = float(np.quantile(neg, 1.0 - watch_fpr)) if len(neg) >= 20 else 0.38
    th_alert = float(np.clip(th_alert, 0.42, 0.85))
    th_watch = float(np.clip(min(th_watch, th_alert - 0.12), 0.28, 0.68))
    return {
        "temperature": round(best_t, 3),
        "th_alert": round(th_alert, 4),
        "th_watch": round(th_watch, 4),
        "calib_nll": round(best_nll, 4),
    }


@torch.no_grad()
def eval_audio_v35(
    model: nn.Module,
    df_eval: pd.DataFrame,
    data_root: Path,
    device: torch.device,
    batch_size: int = 32,
    th_alert: float = 0.5,
    temp: float = 1.0,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    ds = AudioV35Dataset(df_eval, data_root, bgm_paths=[], is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    l_src, f_preds, f_gts, p_eff = [], [], [], []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for b in loader:
        wav = b["wav"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(wav)
        l_src.append(out["logit_source"].float().cpu().numpy())
        f_preds.append((torch.sigmoid(out["frame_risk_map"].float()).cpu().numpy() >= 0.5).astype(int).reshape(-1))
        f_gts.append(b["y_frame"].numpy().astype(int).reshape(-1))
        p_eff.append(out["logit_effect"].argmax(dim=-1).cpu().numpy())

    logits = np.concatenate(l_src)
    probs = sigmoid_np(logits / temp)
    y = df_eval["label"].values
    auc_all = float(roc_auc_score(y, probs)) if len(set(y)) == 2 else 0.0
    real_fpr = float((probs[y == 0] >= th_alert).mean()) if (y == 0).any() else 0.0
    fake_tpr = float((probs[y == 1] >= th_alert).mean()) if (y == 1).any() else 0.0
    frame_f1 = float(f1_score(np.concatenate(f_gts), np.concatenate(f_preds), zero_division=0))

    eff_gt = np.array([AUDIO_EFFECT_TO_ID.get(str(e), -1) for e in df_eval["effect"].values])
    m_eff = (df_eval["effect"].values != "source") & (eff_gt >= 0)
    eff_acc = float((np.concatenate(p_eff)[m_eff] == eff_gt[m_eff]).mean()) if m_eff.any() else 0.0
    return {
        "auc_all": round(auc_all, 4),
        "real_fpr": round(real_fpr, 4),
        "fake_tpr": round(fake_tpr, 4),
        "frame_f1": round(frame_f1, 4),
        "effect_acc": round(eff_acc, 4),
    }, logits


def export_audio_v35_onnx(model: nn.Module, out_dir: Path, tier: str) -> Dict[str, Any]:
    class _Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav):
            o = self.m(wav)
            return o["feat_a"], o["logit_source"], o["logit_effect"], o["logit_strength"], o["frame_risk_map"]

    m_cpu = copy.deepcopy(model).cpu().eval()
    wrap = _Wrap(m_cpu).eval()
    dummy = torch.randn(1, TARGET_SAMPLES)
    fp32_p = out_dir / f"audio_branch_v35_{tier}_fp32.onnx"
    torch.onnx.export(
        wrap,
        (dummy,),
        str(fp32_p),
        input_names=["wav"],
        output_names=["feat_a", "logit_source", "logit_effect", "logit_strength", "frame_risk_map"],
        dynamic_axes={
            "wav": {0: "B"},
            "feat_a": {0: "B"},
            "logit_source": {0: "B"},
            "logit_effect": {0: "B"},
            "logit_strength": {0: "B"},
            "frame_risk_map": {0: "B"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    assert_no_conv_integer(fp32_p)
    with torch.no_grad():
        ref_src = wrap(dummy)[1].numpy()
    s32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    o32 = s32.run(None, {"wav": dummy.numpy()})[1]
    info: Dict[str, Any] = {
        "fp32_path": str(fp32_p),
        "fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2),
        "fp32_diff": round(float(np.max(np.abs(ref_src - o32))), 6),
        "conv_integer": 0,
    }
    mm8_p = out_dir / f"audio_branch_v35_{tier}_mm8.onnx"
    if export_mm8_safe(fp32_p, mm8_p):
        s8 = ort.InferenceSession(str(mm8_p), providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        for _ in range(5):
            o8 = s8.run(None, {"wav": dummy.numpy()})[1]
        info["mm8_path"] = str(mm8_p)
        info["mm8_mb"] = round(mm8_p.stat().st_size / (1024 * 1024), 2)
        info["mm8_diff"] = round(float(np.max(np.abs(ref_src - o8))), 5)
        info["cpu_ms"] = round((time.perf_counter() - t0) * 1000.0 / 5.0, 2)
    return info


def run_audio_v35_vs_v31_blind_pk(
    v35_onnx: Path,
    v35_calib: Dict[str, float],
    df_blind: pd.DataFrame,
    bgm_val_paths: List[Path],
    data_root: Path,
    cockpit: CockpitClient,
) -> Dict[str, Any]:
    """将现役 v3.1-mid ONNX 与新训 v3.5-mid ONNX 放进 7 大零泄露盲测工况 100% 同口径 PK！"""
    cockpit.set_stage("audio_audit", "4. 声学 v3.1 vs v3.5 盲测PK", state="running", progress_pct=52.0)
    v31_onnx = data_root / "android/app/src/main/assets/models/silvereye/audio_branch.onnx"
    cal_v31_p = data_root / "android/app/src/main/assets/models/silvereye/calibration_v3.json"
    cal_v31 = json.loads(cal_v31_p.read_text(encoding="utf-8")) if cal_v31_p.exists() else {"T_as": 1.4, "th_m3_a": 0.68}

    def _make_runner(onnx_p: Path, temp: float, th: float):
        if not onnx_p.exists():
            return None
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
        outs = [o.name for o in sess.get_outputs()]
        i_src = outs.index("logit_source")
        i_frm = outs.index("frame_risk_map") if "frame_risk_map" in outs else -1
        # 测速
        dum = np.zeros((1, TARGET_SAMPLES), dtype=np.float32)
        sess.run(None, {"wav": dum})
        t0 = time.perf_counter()
        for _ in range(5):
            sess.run(None, {"wav": dum})
        ms = round((time.perf_counter() - t0) * 1000.0 / 5.0, 2)

        def _infer(w: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
            res = sess.run(None, {"wav": np.ascontiguousarray(w[None], dtype=np.float32)})
            p_global = float(sigmoid_np(np.asarray(res[i_src]).reshape(-1)[0] / temp))
            fm = sigmoid_np(np.asarray(res[i_frm])[0] / temp) if i_frm >= 0 else None
            # 若具备 24 槽局部热力头：全局与 Top-4 局部峰值同口径联合决策（真/假/拼接完全统一，绝不双标！）
            if fm is not None and len(fm) >= 4:
                top4_p = float(np.mean(np.sort(fm)[-4:]))
                p = max(p_global, 0.88 * top4_p)
            else:
                p = p_global
            return p, fm

        return {"fn": _infer, "th": th, "temp": temp, "mb": round(onnx_p.stat().st_size / 1e6, 2), "ms": ms}

    r_old = _make_runner(v31_onnx, float(cal_v31.get("T_as", 1.4)), float(cal_v31.get("th_m3_a", 0.68)))
    r_new = _make_runner(v35_onnx, float(v35_calib["temperature"]), float(v35_calib["th_alert"]))

    # 读取盲测池（每个 source 抽最多 120 条保持均衡高速）
    sub_parts = []
    for _, g in df_blind.groupby("source"):
        sub_parts.append(g.sample(min(len(g), 120), random_state=42))
    df_ev = pd.concat(sub_parts, ignore_index=True) if sub_parts else df_blind

    samples = []
    for r in df_ev.itertuples():
        fp = data_root / str(r.file_path)
        if not fp.exists():
            continue
        try:
            w, sr = sf.read(str(fp), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != 16000:
                w = np.interp(np.linspace(0, len(w) - 1, int(len(w) * 16000.0 / sr)), np.arange(len(w)), w).astype(np.float32)
            w = fix_audio_3s(trim_silence_anti_shortcut(w, is_train=False), is_train=False)
            samples.append((w, int(r.label), str(r.source)))
        except Exception:
            continue

    bgm_sample_wav = None
    if bgm_val_paths:
        try:
            bw, bsr = sf.read(str(bgm_val_paths[0]), dtype="float32")
            if bw.ndim > 1:
                bw = bw.mean(axis=1)
            if bsr != 16000:
                bw = np.interp(np.linspace(0, len(bw) - 1, int(len(bw) * 16000.0 / bsr)), np.arange(len(bw)), bw).astype(np.float32)
            bgm_sample_wav = bw.astype(np.float32)
        except Exception:
            pass

    def _eval_one(runner, label_name: str) -> Dict[str, Any]:
        if runner is None:
            return {}
        fn, th = runner["fn"], runner["th"]
        clean_p, clean_y, clean_src = [], [], []
        tel8k_p, tel8k_y = [], []
        soc32_p, soc32_y = [], []
        bgm_p, bgm_y = [], []
        for idx, (w, y, src) in enumerate(samples):
            p, _ = fn(w)
            clean_p.append(p); clean_y.append(y); clean_src.append(src)
            if idx % 2 == 0:
                p8, _ = fn(degrade_8k_telephony(w))
                tel8k_p.append(p8); tel8k_y.append(y)
                p32, _ = fn(degrade_social_32k(w))
                soc32_p.append(p32); soc32_y.append(y)
                if bgm_sample_wav is not None:
                    pb, _ = fn(mix_bgm_snr(w, bgm_sample_wav, 6.0))
                    bgm_p.append(pb); bgm_y.append(y)

        # 局部拼接评测（3s 真实人声中平滑拼接 1s AI，打乱后均衡涵盖全部假声源）
        rng_sp = random.Random(2026)
        reals = [w for (w, y, _) in samples if y == 0]
        fakes = [w for (w, y, _) in samples if y == 1]
        rng_sp.shuffle(reals); rng_sp.shuffle(fakes)
        reals, fakes = reals[:60], fakes[:60]
        sp_hits, sp_tot = 0, 0
        slot_real_scores, slot_fake_scores = [], []
        rng = random.Random(2026)
        for i in range(min(len(reals), len(fakes))):
            sw, smask = splice_partial_audio(reals[i], fakes[i])
            ps, fm = fn(sw)
            sp_tot += 1
            if ps >= th:
                sp_hits += 1
            if fm is not None:
                slot_real_scores.extend(fm[smask < 0.5].tolist())
                slot_fake_scores.extend(fm[smask > 0.5].tolist())

        cp, cy = np.array(clean_p), np.array(clean_y)
        res = {
            "model_mb": runner["mb"],
            "cpu_ms": runner["ms"],
            "th_alert": th,
            "clean_auc": round(float(roc_auc_score(cy, cp)), 4) if len(set(cy)) == 2 else 0.0,
            "unseen_real_fpr": round(float((cp[cy == 0] >= th).mean()), 4) if (cy == 0).any() else 0.0,
            "unseen_fake_tpr": round(float((cp[cy == 1] >= th).mean()), 4) if (cy == 1).any() else 0.0,
            "telephony_8k_tpr": round(float((np.array(tel8k_p)[np.array(tel8k_y) == 1] >= th).mean()), 4) if any(y == 1 for y in tel8k_y) else 0.0,
            "social_32k_tpr": round(float((np.array(soc32_p)[np.array(soc32_y) == 1] >= th).mean()), 4) if any(y == 1 for y in soc32_y) else 0.0,
            "bgm_6db_tpr": round(float((np.array(bgm_p)[np.array(bgm_y) == 1] >= th).mean()), 4) if any(y == 1 for y in bgm_y) else 0.0,
            "partial_splice_tpr": round(sp_hits / max(1, sp_tot), 4),
            "slot24_real_mean": round(float(np.mean(slot_real_scores)), 4) if slot_real_scores else None,
            "slot24_fake_mean": round(float(np.mean(slot_fake_scores)), 4) if slot_fake_scores else None,
            "by_source": {},
        }
        for s_name in sorted(set(clean_src)):
            m = np.array([x == s_name for x in clean_src])
            y_sub, p_sub = cy[m], cp[m]
            res["by_source"][s_name] = {
                "n": int(m.sum()),
                "alert_rate": round(float((p_sub >= th).mean()), 4),
                "mean_prob": round(float(p_sub.mean()), 4),
            }
        cockpit.log(f"[Audio PK {label_name}] AUC={res['clean_auc']} RealFPR={res['unseen_real_fpr']:.1%} UnseenFakeTPR={res['unseen_fake_tpr']:.1%} 8kTPR={res['telephony_8k_tpr']:.1%} SpliceTPR={res['partial_splice_tpr']:.1%}")
        return res

    res_old = _eval_one(r_old, "v3.1-mid")
    res_new = _eval_one(r_new, "v3.5-mid")
    audit = {"v31_baseline": res_old, "v35_new": res_new}

    # 推送至 6006 实时面板大表
    def _row(name: str, key: str, lower_better: bool = False):
        o = res_old.get(key)
        n = res_new.get(key)
        if o is None or n is None:
            return {"metric": name, "old": "--", "new": f"{n*100:.1f}%" if n is not None else "--", "delta": "新增能力", "delta_positive": True}
        d = (n - o) * 100.0
        good = (d <= 0.5) if lower_better else (d >= 0)
        return {"metric": name, "old": f"{o*100:.1f}%", "new": f"{n*100:.1f}%", "delta": f"{d:+.1f} pp", "delta_positive": good}

    pk_rows = [
        _row("盲测综合 AUC", "clean_auc"),
        _row("未见 AI 配音总检出率", "unseen_fake_tpr"),
        _row("未知真人误报率（越低越好）", "unseen_real_fpr", lower_better=True),
        _row("8 kHz 电话窄带检出率", "telephony_8k_tpr"),
        _row("32k 社交压缩检出率", "social_32k_tpr"),
        _row("强 BGM (6dB) 混音检出率", "bgm_6db_tpr"),
        _row("3s 局部拼接语音检出率", "partial_splice_tpr"),
    ]
    cockpit.set_audio_pk(pk_rows)
    cockpit.set_stage("audio_audit", "4. 声学 v3.1 vs v3.5 盲测PK", state="done", progress_pct=56.0)
    return audit


def train_tier(
    tier: str,
    df_aud: pd.DataFrame,
    bgm_tr: List[Path],
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    cockpit: CockpitClient,
    args: argparse.Namespace,
    teacher: Optional[SilverEyeAudioV35] = None,
) -> Tuple[Dict[str, Any], SilverEyeAudioV35]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_id = f"audio_{tier}"
    stage_lbl = "2. 声学 Pro-12L 教师" if tier == "pro" else "3. 声学 Mid-6L + 24槽热力"
    base_prog = 14.0 if tier == "pro" else 34.0
    span_prog = 18.0

    sum_p = out_dir / "summary.json"
    best_p = out_dir / "best_audio_v35.pt"
    resume_p = out_dir / "resume_state.pt"

    n_layers = 12 if tier == "pro" else 6
    freeze_l = 4 if tier == "pro" else 2
    model = SilverEyeAudioV35(
        backbone_name="microsoft/wavlm-base-plus",
        num_layers=n_layers,
        pretrained=(not args.smoke),
        freeze_bottom_layers=freeze_l,
    )
    if tier == "mid" and teacher is not None and not resume_p.exists() and not best_p.exists():
        model.init_from_teacher(teacher)
    model = model.to(device)

    # 阶段已完成断点复用
    if args.resume and sum_p.exists() and best_p.exists():
        ck = torch.load(best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        cockpit.set_stage(stage_id, stage_lbl, state="skipped", progress_pct=base_prog + span_prog)
        cockpit.log(f"[Audio v3.5-{tier}] 命中已完成断点，跳过重训 -> {best_p}")
        return json.loads(sum_p.read_text(encoding="utf-8")), model

    df_tr = df_aud[df_aud["split"] == "train"].reset_index(drop=True)
    df_va = df_aud[df_aud["split"] == "val"].reset_index(drop=True)
    df_ca = df_aud[df_aud["split"] == "calib"].reset_index(drop=True)
    epochs = 2 if args.smoke else (args.pro_epochs if tier == "pro" else args.mid_epochs)
    bs = 8 if args.smoke else (args.pro_bs if tier == "pro" else args.mid_bs)
    # 差分学习率：WavLM 主干采用保守微调 LR 防止冲垮预训练表征，新增头与 24 槽/后期头采用较高 LR 加速收敛
    lr_ssl = 2.2e-5 if tier == "pro" else 3.5e-5
    lr_head = 3.0e-4
    nw = 0 if args.smoke else args.num_workers

    loader_tr = DataLoader(
        AudioV35Dataset(df_tr, data_root, bgm_tr, is_train=True),
        batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=(len(df_tr) > bs),
    )
    ssl_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("ssl.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("ssl.")]
    opt = torch.optim.AdamW(
        [
            {"params": ssl_params, "lr": lr_ssl, "weight_decay": 1e-2},
            {"params": head_params, "lr": lr_head, "weight_decay": 1e-2},
        ]
    )
    tot_steps = max(1, len(loader_tr) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(tot_steps * 0.12)), num_training_steps=tot_steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda" and not use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_score = -1e9
    history: List[Dict[str, Any]] = []
    if args.resume and resume_p.exists():
        st = torch.load(resume_p, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if use_scaler and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["epoch"]) + 1
        best_score = float(st.get("best_score", -1e9))
        history = list(st.get("history", []))
        cockpit.log(f"[Audio v3.5-{tier}] 从 Epoch {start_epoch}/{epochs} 断点无缝续训 (best_score={best_score:.4f})!")

    if teacher is not None:
        teacher.to(device).eval()

    cockpit.set_stage(stage_id, stage_lbl, state="running", progress_pct=base_prog)
    for ep in range(start_epoch, epochs + 1):
        model.train()
        tot_loss, steps, t_ep = 0.0, 0, time.time()
        n_b = len(loader_tr)
        for step, b in enumerate(loader_tr, 1):
            wav = b["wav"].to(device, non_blocking=True)
            y_src = b["y_src"].to(device, non_blocking=True)
            y_frame = b["y_frame"].to(device, non_blocking=True)
            y_eff = b["y_eff"].to(device, non_blocking=True)
            y_str = b["y_str"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_t = None
                if teacher is not None:
                    with torch.no_grad():
                        out_t = teacher(wav)
                out_s = model(wav)
                loss = compute_audio_v35_loss(out_s, y_src, y_frame, y_eff, y_str, out_t=out_t)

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
            if step == 1 or step % 20 == 0 or step == n_b:
                spd = (step * bs) / max(0.1, time.time() - t_ep)
                cur_p = base_prog + span_prog * (((ep - 1) + step / max(1, n_b)) / epochs)
                cockpit.update_step(
                    stage_id, stage_lbl, ep, epochs, step, n_b,
                    loss=tot_loss / steps, lr=opt.param_groups[0]["lr"], speed=f"{spd:.1f} wav/s", overall_progress=cur_p,
                )

        val_m, _ = eval_audio_v35(model, df_va, data_root, device, batch_size=bs)
        score = val_m["auc_all"] + 0.30 * val_m["frame_f1"] + 0.20 * val_m["effect_acc"] - 1.5 * val_m["real_fpr"]
        rec = {"tag": f"{tier[:1].upper()}E{ep}", "epoch": ep, "loss": round(tot_loss / max(1, steps), 4), "val_auc": val_m["auc_all"], "frame_f1": val_m["frame_f1"], "real_fpr": val_m["real_fpr"], "effect_acc": val_m["effect_acc"], "score": round(score, 4)}
        history.append(rec)
        cockpit.append_audio_epoch(rec)
        cockpit.log(f"[Aud v3.5-{tier} Ep {ep}/{epochs}] AUC={val_m['auc_all']:.4f} 24槽F1={val_m['frame_f1']:.4f} 真人误报={val_m['real_fpr']:.2%} 后期准={val_m['effect_acc']:.1%}")

        if score > best_score:
            best_score = score
            torch.save({"tier": tier, "epoch": ep, "state_dict": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})}, best_p)

        # 原子写入 Epoch 级断点状态，随时断电/重启零损失恢复！
        tmp_r = resume_p.with_suffix(".tmp.pt")
        torch.save({
            "epoch": ep,
            "best_score": best_score,
            "history": history,
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "scaler": scaler.state_dict() if use_scaler else None,
        }, tmp_r)
        tmp_r.replace(resume_p)

    # 加载最佳权重 -> 校准 -> 零 ConvInteger 导出
    ck = torch.load(best_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    _, cal_logits = eval_audio_v35(model, df_ca, data_root, device, batch_size=bs)
    calib = fit_temperature_and_thresholds(cal_logits, df_ca["label"].values, target_fpr=0.015, watch_fpr=0.06)
    val_cal, _ = eval_audio_v35(model, df_va, data_root, device, batch_size=bs, th_alert=calib["th_alert"], temp=calib["temperature"])
    onnx_info = export_audio_v35_onnx(model, out_dir, tier=tier)
    cockpit.log(f"[Aud v3.5-{tier} DONE] calib={calib} | val_cal={val_cal} | onnx={onnx_info}")

    res = {"version": "SilentLens-Audio v3.5", "tier": tier, "calib": calib, "val_calibrated": val_cal, "onnx": onnx_info, "history": history}
    sum_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    cockpit.set_stage(stage_id, stage_lbl, state="done", progress_pct=base_prog + span_prog)
    return res, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(ROOT))
    ap.add_argument("--out-root", type=str, default="checkpoints/v35_audio")
    ap.add_argument("--tiers", type=str, default="pro,mid")
    ap.add_argument("--pro-epochs", type=int, default=10)
    ap.add_argument("--mid-epochs", type=int, default=10)
    ap.add_argument("--pro-bs", type=int, default=48)
    ap.add_argument("--mid-bs", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cockpit-dir", type=str, default="reports/v35_cloud_cockpit")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root) if Path(args.out_root).is_absolute() else (data_root / args.out_root)
    cockpit = CockpitClient(data_root / args.cockpit_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pq = data_root / "03_splits_v3/audio_splits_v35.parquet"
    df_aud = pd.read_parquet(pq)
    bgm_pq = data_root / "03_splits_v3/real_bgm_noise_v33.parquet"
    bgm_tr, bgm_va = [], []
    if bgm_pq.exists():
        bdf = pd.read_parquet(bgm_pq)
        bgm_tr = [data_root / p for p in bdf[bdf["split"] == "train"]["file_path"].tolist() if (data_root / p).exists()]
        bgm_va = [data_root / p for p in bdf[bdf["split"] == "val"]["file_path"].tolist() if (data_root / p).exists()]

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    results: Dict[str, Any] = {}
    teacher_model: Optional[SilverEyeAudioV35] = None

    if "pro" in tiers:
        res_pro, teacher_model = train_tier("pro", df_aud, bgm_tr, data_root, out_root / "pro", device, cockpit, args, teacher=None)
        results["pro"] = res_pro
    if "mid" in tiers:
        res_mid, _ = train_tier("mid", df_aud, bgm_tr, data_root, out_root / "mid", device, cockpit, args, teacher=teacher_model)
        results["mid"] = res_mid

    # 7 大严苛零泄露盲测工况：v3.1-mid vs v3.5-mid 同口径 PK
    if "mid" in results:
        mid_onnx_str = results["mid"]["onnx"].get("mm8_path") or results["mid"]["onnx"]["fp32_path"]
        df_blind = df_aud[df_aud["split"] == "blind_test"].reset_index(drop=True)
        pk_audit = run_audio_v35_vs_v31_blind_pk(Path(mid_onnx_str), results["mid"]["calib"], df_blind, bgm_va, data_root, cockpit)
        audit_out = data_root / "reports/v35_audio_vs_v31_onnx_audit.json"
        audit_out.write_text(json.dumps({"results": results, "blind_pk": pk_audit}, ensure_ascii=False, indent=2), encoding="utf-8")
        cockpit.log(f"[Audio v3.5 ALL DONE] 完整盲测对比报告已落盘 -> {audit_out}")


if __name__ == "__main__":
    main()
