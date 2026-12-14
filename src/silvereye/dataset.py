"""
银龄慧眼多模态数据集加载器与端侧轻量中文字符分词器。
支持：
  - VisionDataset（带短视频退化增强 + 预计算 5 维质量向量 q_v）
  - AudioDataset（带 MUSAN 免版权 BGM 混音增强 + 预计算 5 维质量向量 q_a）
  - TextDataset（支持多任务掩码标签：场景/AI文本/诈骗风险）
  - AVPairedDataset（四组合 RR/RF/FR/FF + 缺失模态掩码 + 可选文本）
"""
import hashlib
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augmentations import ShortVideoAudioFrontend, ShortVideoVisionAugment


class FastChineseCharTokenizer:
    """
    零外部词表文件依赖、确定性可复现的端侧中文字符哈希分词器（vocab_size=8192）。
    在 Android 端只需 5 行 Kotlin/C++ 代码即可与 PyTorch 端 100% 逐字节对齐！
    """

    def __init__(self, vocab_size: int = 8192, max_len: int = 192):
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text: str) -> torch.Tensor:
        ids = np.zeros(self.max_len, dtype=np.int64)
        if not text:
            return torch.from_numpy(ids)
        # 1 为保留 UNK/CLS，2..vocab_size-1 为字符确定性哈希桶
        ids[0] = 1
        for i, ch in enumerate(text[: self.max_len - 1]):
            h = int(hashlib.md5(ch.encode("utf-8")).hexdigest()[:8], 16)
            ids[i + 1] = 2 + (h % (self.vocab_size - 2))
        return torch.from_numpy(ids)


def normalize_vision_quality(row: pd.Series, prefix: str = "") -> torch.Tensor:
    """将 5 维视觉质量指标归一化到稳定数值范围（Phase 1/2/3 与推理端 100% 对齐）。"""
    q = np.array(
        [
            np.log1p(max(0.0, float(row.get(f"{prefix}laplacian_var", 100.0)))) / 8.0,
            min(3.0, max(0.0, float(row.get(f"{prefix}blockiness", 1.0)))) / 3.0,
            float(row.get(f"{prefix}brightness", 0.5)),
            float(row.get(f"{prefix}contrast", 0.2)),
            float(row.get(f"{prefix}entropy", 4.0)) / 6.0,
        ],
        dtype=np.float32,
    )
    return torch.from_numpy(np.clip(q, 0.0, 2.0))


def normalize_audio_quality(row: pd.Series, prefix: str = "") -> torch.Tensor:
    """将 5 维声学质量指标归一化到稳定数值范围（Phase 1/2/3 与推理端 100% 对齐）。"""
    q = np.array(
        [
            min(6.0, max(0.0, float(row.get(f"{prefix}speech_dur_sec", 2.5)))) / 6.0,
            float(row.get(f"{prefix}speech_ratio", 0.7)),
            (float(row.get(f"{prefix}snr_db", 15.0)) + 5.0) / 55.0,
            min(8000.0, max(0.0, float(row.get(f"{prefix}spec_bandwidth_hz", 2000.0)))) / 8000.0,
            min(0.5, max(0.0, float(row.get(f"{prefix}zcr", 0.08)))) / 0.5,
        ],
        dtype=np.float32,
    )
    return torch.from_numpy(np.clip(q, 0.0, 2.0))


class VisionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = True, img_size: int = 224, p_degrade: float = 0.65):
        self.df = df.reset_index(drop=True)
        self.aug = ShortVideoVisionAugment(img_size=img_size, is_train=is_train, p_degrade=p_degrade)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        x = self.aug(row["file_path"])
        q = normalize_vision_quality(row)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return {"img": x, "q_v": q, "label": y, "sample_id": str(row["sample_id"])}


class AudioDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        bgm_paths: Optional[List[str]] = None,
        is_train: bool = True,
        p_bgm: float = 0.50,
        return_waveform: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.fe = ShortVideoAudioFrontend(bgm_paths=bgm_paths, is_train=is_train, p_bgm=p_bgm, return_waveform=return_waveform)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        x = self.fe(row["file_path"])
        q = normalize_audio_quality(row)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return {"spec": x, "q_a": q, "label": y, "sample_id": str(row["sample_id"])}


_PUNCT_RE = re.compile(r"[，。！？、；：“”‘’（）《》【】,.!?;:\"'()\[\]\-—…]+")
_ASR_FILLERS = ("嗯", "那个", "就是", "啊", "其实", "然后")


def simulate_asr_oral_noise(text: str) -> str:
    """
    轻量中文短视频 ASR 口播转写噪声模拟（升级 5）：
      - 随机移除标点符号（无标点口播流）；
      - 随机插入口语停顿填充词；
      - 随机 5%~8% 轻度漏字或邻字错序，提升对真实短视频字幕/ASR 的泛化能力。
    """
    if not text or len(text) < 8:
        return text
    s = text
    # 1. 45% 概率去掉标点（模拟无标点流式 ASR）
    if random.random() < 0.45:
        s = _PUNCT_RE.sub("", s)
    # 2. 25% 概率插入 1~2 个口语填充词
    if random.random() < 0.25 and len(s) >= 12:
        chars = list(s)
        for _ in range(random.randint(1, 2)):
            pos = random.randint(2, max(2, len(chars) - 2))
            chars.insert(pos, random.choice(_ASR_FILLERS))
        s = "".join(chars)
    # 3. 25% 概率随机丢弃 5%~8% 字符（模拟语音吞音/识别漏字）
    if random.random() < 0.25 and len(s) >= 16:
        drop_p = random.uniform(0.04, 0.08)
        kept = [c for c in s if random.random() > drop_p]
        if len(kept) >= 8:
            s = "".join(kept)
    # 4. 15% 概率轻度相邻字交换（模拟局部识别颠倒）
    if random.random() < 0.15 and len(s) >= 12:
        chars = list(s)
        idx = random.randint(1, len(chars) - 2)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        s = "".join(chars)
    return s


class TextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab_size: int = 8192, max_len: int = 192, is_train: bool = False, p_asr_noise: float = 0.45):
        self.df = df.reset_index(drop=True)
        self.tok = FastChineseCharTokenizer(vocab_size=vocab_size, max_len=max_len)
        self.is_train = is_train
        self.p_asr_noise = p_asr_noise

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        txt = str(row["text"])
        if self.is_train and random.random() < self.p_asr_noise:
            txt = simulate_asr_oral_noise(txt)
        ids = self.tok.encode(txt)
        ch = str(row.get("channel", "asr_or_ocr"))
        src = 0 if ch == "ocr" else (1 if ch == "asr" else 2)
        return {
            "input_ids": ids,
            "source_type": torch.tensor(src, dtype=torch.long),
            "scene_label": torch.tensor(int(row["scene_label"]), dtype=torch.long),
            "ai_text_label": torch.tensor(int(row["ai_text_label"]), dtype=torch.long),
            "risk_label": torch.tensor(int(row["risk_label"]), dtype=torch.long),
            "sample_id": str(row["sample_id"]),
        }


class AVPairedDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        bgm_paths: Optional[List[str]] = None,
        is_train: bool = True,
        img_size: int = 224,
        vocab_size: int = 8192,
        max_len: int = 192,
        return_waveform: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.v_aug = ShortVideoVisionAugment(img_size=img_size, is_train=is_train, p_degrade=0.55 if is_train else 0.0)
        self.a_fe = ShortVideoAudioFrontend(bgm_paths=bgm_paths, is_train=is_train, p_bgm=0.45 if is_train else 0.0, return_waveform=return_waveform)
        self.return_waveform = return_waveform
        self.tok = FastChineseCharTokenizer(vocab_size=vocab_size, max_len=max_len)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        has_v = float(row.get("has_vision", 1))
        has_a = float(row.get("has_audio", 1))

        if has_v > 0.5:
            img = self.v_aug(row["vision_path"])
            q_v = normalize_vision_quality(row, prefix="vision_")
        else:
            img = torch.zeros(3, self.v_aug.img_size, self.v_aug.img_size, dtype=torch.float32)
            q_v = torch.zeros(5, dtype=torch.float32)

        if has_a > 0.5:
            spec = self.a_fe(row["audio_path"])
            q_a = normalize_audio_quality(row, prefix="audio_")
        else:
            spec = torch.zeros(self.a_fe.target_samples, dtype=torch.float32) if self.return_waveform else torch.zeros(3, 80, 300, dtype=torch.float32)
            q_a = torch.zeros(5, dtype=torch.float32)

        ids = self.tok.encode(str(row.get("text", "")))
        return {
            "img": img,
            "q_v": q_v,
            "spec": spec,
            "q_a": q_a,
            "input_ids": ids,
            "source_type": torch.tensor(2, dtype=torch.long),
            "vision_label": torch.tensor(float(row["vision_label"]), dtype=torch.float32),
            "audio_label": torch.tensor(float(row["audio_label"]), dtype=torch.float32),
            "has_v": torch.tensor(has_v, dtype=torch.float32),
            "has_a": torch.tensor(has_a, dtype=torch.float32),
            "quadrant": str(row["quadrant"]),
            "pair_id": str(row["pair_id"]),
        }
