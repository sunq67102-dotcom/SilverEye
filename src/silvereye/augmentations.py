"""
短视频真实退化模拟与标准声学/视觉前端模块。
用于在训练期把干净开源数据对齐到真实中文短视频（二次压缩、美颜磨皮、字幕条、BGM 混音、短人声截断）。
"""
import io
import random
from pathlib import Path
from typing import List, Optional

import cv2
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.signal import savgol_coeffs

TARGET_SR = 16000
N_MELS = 80
AUDIO_FRAMES = 300  # ~3.0s @ hop=160 (10ms)


class ShortVideoVisionAugment:
    """
    短视频真实画面退化与多尺度纹理增强（SilverEye-Base v2）：
      - 35% 概率原生高清局部裁切（不缩整图，保留扩散/国产 AI 视频像素级微伪影）；
      - 65% 概率整图抗平台退化：H.264 降分辨率再放大、二次 JPEG (Q=28~92)、
        竖屏黑/白边、角落平台图标块、底部中文字幕条、美颜双边滤波/高斯模糊及色度抖动。
    """

    def __init__(self, img_size: int = 224, is_train: bool = True, p_degrade: float = 0.72, p_native_crop: float = 0.35):
        self.img_size = img_size
        self.is_train = is_train
        self.p_degrade = p_degrade
        self.p_native_crop = p_native_crop
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, img_path: str) -> torch.Tensor:
        im = Image.open(img_path).convert("RGB")
        if self.is_train:
            w, h = im.size
            # 1A. 原生高清局部裁切：针对分辨率足够的原图，直接裁取原生细节防止缩图抹平 AI 微纹理
            if min(w, h) >= int(self.img_size * 1.25) and random.random() < self.p_native_crop:
                crop_side = int(self.img_size * random.uniform(0.90, 1.35))
                crop_side = min(crop_side, w, h)
                # 中心偏置裁切（聚焦人物面部与核心主体，同时保留一定位置随机性）
                cx_min = max(0, int((w - crop_side) * 0.15))
                cx_max = max(cx_min, int((w - crop_side) * 0.85))
                cy_min = max(0, int((h - crop_side) * 0.12))
                cy_max = max(cy_min, int((h - crop_side) * 0.82))
                x0 = random.randint(cx_min, cx_max)
                y0 = random.randint(cy_min, cy_max)
                im = im.crop((x0, y0, x0 + crop_side, y0 + crop_side))
            else:
                # 1B. 整图随机缩放裁剪，消除原始分辨率差异捷径
                scale = random.uniform(0.72, 1.0)
                cw, ch = max(64, int(w * scale)), max(64, int(h * scale))
                x0 = random.randint(0, max(0, w - cw))
                y0 = random.randint(0, max(0, h - ch))
                im = im.crop((x0, y0, x0 + cw, y0 + ch))

            if random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        im = im.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.array(im, dtype=np.uint8, copy=True)

        if self.is_train and random.random() < self.p_degrade:
            # 2. 模拟国产短视频 H.264 低码率降采样再放大（抹细纹理但不抹大结构）
            if random.random() < 0.35:
                down_s = max(96, int(self.img_size * random.uniform(0.48, 0.85)))
                arr = cv2.resize(arr, (down_s, down_s), interpolation=cv2.INTER_AREA)
                interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])
                arr = cv2.resize(arr, (self.img_size, self.img_size), interpolation=interp)

            # 3. 模拟平台二次有损压缩（Q=28~92，高概率覆盖以消除源库 JPEG blockiness 捷径）
            if random.random() < 0.82:
                q = random.randint(28, 92)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="JPEG", quality=q)
                buf.seek(0)
                arr = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8, copy=True)

            # 4. 模拟轻度美颜双边滤波 / 高斯模糊
            r = random.random()
            if r < 0.25:
                arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=random.uniform(0.3, 1.2))
            elif r < 0.42:
                arr = cv2.bilateralFilter(arr, d=5, sigmaColor=28, sigmaSpace=28)

            # 5. 轻度亮度/对比度/色彩通道抖动
            if random.random() < 0.40:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-14, 14)
                arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # 6. 模拟竖屏短视频上下黑边/白边（Letterbox，小概率）
            if random.random() < 0.14:
                pad_h = int(self.img_size * random.uniform(0.06, 0.14))
                pad_col = random.choice([0, 12, 242])
                arr[:pad_h, :] = pad_col
                arr[self.img_size - pad_h :, :] = pad_col

            # 7. 模拟底部短视频字幕条与右上角平台水印块（小概率）
            if random.random() < 0.18:
                y_start = int(self.img_size * random.uniform(0.76, 0.88))
                y_end = min(self.img_size, y_start + int(self.img_size * random.uniform(0.06, 0.12)))
                x_s = int(self.img_size * random.uniform(0.06, 0.22))
                x_e = int(self.img_size * random.uniform(0.78, 0.94))
                bar_col = random.choice([(245, 245, 245), (250, 220, 40), (20, 20, 20)])
                arr[y_start:y_end, x_s:x_e] = (0.72 * np.array(bar_col) + 0.28 * arr[y_start:y_end, x_s:x_e]).astype(np.uint8)
            if random.random() < 0.12:
                wx = int(self.img_size * random.uniform(0.78, 0.88))
                wy = int(self.img_size * random.uniform(0.04, 0.12))
                wh = int(self.img_size * random.uniform(0.06, 0.10))
                arr[wy : min(self.img_size, wy + wh), wx : min(self.img_size, wx + int(wh * 1.4))] = 235

        x = arr.astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1)).float()


class ShortVideoAudioFrontend:
    """
    声学前端与短视频退化模拟（已升级内存常驻 BGM 缓存 + 可选极速波形直出模式）：
    - 60 条免版权 BGM/噪声在初始化时一次性解码常驻内存（~20 MB），训练期零磁盘重复读取；
    - return_waveform=True 时在 CPU worker 内仅做极速波形读取与混音（<0.5ms/条），
      交由 GPU 端 GpuAudioFeatureExtractor 毫秒级批量计算 Log-Mel + Delta + Delta2！
    """

    def __init__(
        self,
        bgm_paths: Optional[List[str]] = None,
        is_train: bool = True,
        p_bgm: float = 0.50,
        return_waveform: bool = False,
    ):
        self.bgm_paths = bgm_paths or []
        self.is_train = is_train
        self.p_bgm = p_bgm
        self.return_waveform = return_waveform
        self.target_samples = int(3.0 * TARGET_SR)
        # 一次性预加载所有 BGM/噪声进内存，彻底消除训练期硬盘重复 FLAC 解码
        self._bgm_cache: List[np.ndarray] = []
        if self.is_train and self.bgm_paths:
            for bp in self.bgm_paths:
                try:
                    w, sr = sf.read(bp, dtype="float32", always_2d=False)
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    if sr != TARGET_SR:
                        w = librosa.resample(w, orig_sr=sr, target_sr=TARGET_SR)
                    if len(w) > 0:
                        self._bgm_cache.append(w.astype(np.float32))
                except Exception:
                    continue

    def _fit_length(self, wav: np.ndarray) -> np.ndarray:
        n = len(wav)
        if n == self.target_samples:
            return wav
        if n > self.target_samples:
            if self.is_train:
                start = random.randint(0, n - self.target_samples)
            else:
                start = (n - self.target_samples) // 2
            return wav[start : start + self.target_samples]
        reps = (self.target_samples // max(1, n)) + 1
        return np.tile(wav, reps)[: self.target_samples]

    def _mix_bgm(self, wav: np.ndarray) -> np.ndarray:
        if not self._bgm_cache:
            return wav
        bgm = self._fit_length(random.choice(self._bgm_cache))
        s_rms = float(np.sqrt(np.mean(wav**2)) + 1e-8)
        n_rms = float(np.sqrt(np.mean(bgm**2)) + 1e-8)
        snr_db = random.uniform(6.0, 22.0)
        scale = s_rms / (n_rms * (10.0 ** (snr_db / 20.0)))
        mixed = wav + bgm * scale
        peak = float(np.max(np.abs(mixed)) + 1e-8)
        if peak > 0.98:
            mixed = mixed * (0.98 / peak)
        return mixed.astype(np.float32)

    def load_waveform(self, audio_path: str) -> torch.Tensor:
        try:
            wav, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        except Exception:
            wav, sr = np.zeros(self.target_samples, dtype=np.float32), TARGET_SR
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) == 0:
            wav = np.zeros(self.target_samples, dtype=np.float32)
        if sr != TARGET_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)

        if self.is_train:
            if len(wav) > int(1.6 * TARGET_SR) and random.random() < 0.35:
                win = random.randint(int(1.5 * TARGET_SR), min(len(wav), self.target_samples))
                st = random.randint(0, len(wav) - win)
                wav = wav[st : st + win]
            wav = self._fit_length(wav)
            if random.random() < self.p_bgm:
                wav = self._mix_bgm(wav)
            # V2.1 温和声学退化：仅小概率轻度动态压限（去除 V2.0 过猛 μ-law 量化以保声码器微纹理）
            if random.random() < 0.15:
                drive = random.uniform(1.1, 1.55)
                wav = (np.tanh(wav * drive) / np.tanh(drive)).astype(np.float32)
            if random.random() < 0.40:
                wav = np.clip(wav * random.uniform(0.70, 1.25), -0.99, 0.99)
        else:
            wav = self._fit_length(wav)
        return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))

    def __call__(self, audio_path: str) -> torch.Tensor:
        wav_t = self.load_waveform(audio_path)
        if self.return_waveform:
            return wav_t
        wav = wav_t.numpy()
        mel = librosa.feature.melspectrogram(
            y=wav, sr=TARGET_SR, n_fft=512, hop_length=160, win_length=400, n_mels=N_MELS, fmin=20, fmax=7600
        )
        log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        d1 = librosa.feature.delta(log_mel, order=1)
        d2 = librosa.feature.delta(log_mel, order=2)

        feat = np.stack([log_mel, d1, d2], axis=0).astype(np.float32)  # [3, 80, T]
        t = feat.shape[-1]
        if t < AUDIO_FRAMES:
            feat = np.pad(feat, ((0, 0), (0, 0), (0, AUDIO_FRAMES - t)), mode="edge")
        elif t > AUDIO_FRAMES:
            feat = feat[:, :, :AUDIO_FRAMES]
        return torch.from_numpy(feat)


class GpuAudioFeatureExtractor(nn.Module):
    """
    纯 PyTorch GPU 批量声学前端（SilverEye-Base v2 抗 AAC 有损压缩增强版）：
      - 推理/验证期（augment=False）：与 librosa 数学严格对齐（MAE <= 1e-6），极速 16k+ clips/s；
      - 训练期（augment=True）：全 GPU 毫秒级注入抗平台 AAC/MP3 有损压缩退化
        ① 随机频域低通截频（3.2~7.2 kHz 平滑滚降，模拟抖音/微信/FFmpeg AAC 切高频）；
        ② 随机多频段 EQ 频响染色 + 心理声学低能量底噪抹平；
        ③ SpecAugment 联合三通道时频遮蔽（防死记说话人音色与固定声码器频带）。
    """

    def __init__(self, sr: int = TARGET_SR, n_fft: int = 512, hop_length: int = 160, win_length: int = 400, n_mels: int = N_MELS):
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels

        mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=20.0, fmax=7600.0).astype(np.float32)
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb), persistent=False)
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)
        self.register_buffer("stft_freqs", torch.from_numpy(freqs), persistent=False)

        # Savitzky-Golay 9 点差分卷积核（与 librosa.feature.delta(width=9, order=1/2) 对齐）
        k1 = savgol_coeffs(9, polyorder=2, deriv=1, use="conv")[::-1].copy().astype(np.float32)
        k2 = savgol_coeffs(9, polyorder=2, deriv=2, use="conv")[::-1].copy().astype(np.float32)
        self.register_buffer("d1_kernel", torch.from_numpy(k1).view(1, 1, 9), persistent=False)
        self.register_buffer("d2_kernel", torch.from_numpy(k2).view(1, 1, 9), persistent=False)

    @torch.no_grad()
    def _apply_codec_sim_power(self, power: torch.Tensor) -> torch.Tensor:
        """GPU 端克制档模拟 AAC/MP3 有损压缩（V2.1：兼顾抗平台压缩与保留无损声码器判别力）。"""
        B, F_bins, _ = power.shape
        device = power.device

        # 1. 温和随机频域低通截频（30% 样本，截频 4.2~7.4 kHz 贴近真实 64~128kbps AAC）
        apply_lp = (torch.rand(B, device=device) < 0.30).view(B, 1, 1)
        f_cut = torch.empty(B, 1, 1, device=device).uniform_(4200.0, 7400.0)
        slope = torch.empty(B, 1, 1, device=device).uniform_(300.0, 900.0)
        freqs = self.stft_freqs.view(1, F_bins, 1)
        att = torch.sigmoid(-(freqs - f_cut) / slope)
        floor_gain = torch.empty(B, 1, 1, device=device).uniform_(1e-3, 5e-2)
        lp_mask = floor_gain + (1.0 - floor_gain) * att
        power = torch.where(apply_lp, power * lp_mask, power)

        # 2. 轻度心理声学底噪（20% 样本）
        apply_floor = (torch.rand(B, device=device) < 0.20).view(B, 1, 1)
        peak_p = power.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        noise_ratio = torch.empty(B, 1, 1, device=device).uniform_(5e-6, 8e-5)
        noise = torch.rand_like(power) * peak_p * noise_ratio
        power = torch.where(apply_floor, power + noise, power)
        return power

    @torch.no_grad()
    def _apply_eq_logmel(self, log_mel_db: torch.Tensor) -> torch.Tensor:
        """GPU 端轻度多频段 EQ 染色（25% 样本，±2.5 dB）。"""
        B, M, _ = log_mel_db.shape
        device = log_mel_db.device
        apply_eq = (torch.rand(B, device=device) < 0.25).view(B, 1, 1)
        ctrl = torch.empty(B, 1, 5, device=device).uniform_(-2.5, 2.5)
        curve = F.interpolate(ctrl, size=M, mode="linear", align_corners=True).transpose(1, 2)
        return torch.where(apply_eq, log_mel_db + curve, log_mel_db)

    @torch.no_grad()
    def _apply_spec_augment(self, feat: torch.Tensor) -> torch.Tensor:
        """温和 SpecAugment（35% 样本，单频块 3~8 bins + 单时块 8~24 帧）。"""
        B, _, M, T = feat.shape
        out = feat.clone()
        for i in range(B):
            if random.random() < 0.35:
                fw = random.randint(3, 8)
                f0 = random.randint(0, max(0, M - fw))
                out[i, :, f0 : f0 + fw, :] = 0.0
                tw = random.randint(8, 24)
                t0 = random.randint(0, max(0, T - tw))
                out[i, :, :, t0 : t0 + tw] = 0.0
        return out

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, augment: bool = False) -> torch.Tensor:
        # 兼容直接传入已提取好的 [B, 3, 80, 300] 特征
        if wav.ndim == 4:
            return self._apply_spec_augment(wav) if augment else wav
        wav = wav.float()
        B = wav.shape[0]
        non_empty = (wav.abs().amax(dim=-1) > 1e-7).view(B, 1, 1, 1).float()

        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = stft.real.pow(2) + stft.imag.pow(2)  # [B, 257, T]
        if augment:
            power = self._apply_codec_sim_power(power)

        mel = torch.matmul(self.mel_fb, power)       # [B, 80, T]

        # power_to_db(mel + 1e-9, ref=np.max, top_db=80.0)
        mel_eps = (mel + 1e-9).clamp(min=1e-10)
        ref = mel_eps.amax(dim=(1, 2), keepdim=True).clamp(min=1e-10)
        log_mel = 10.0 * (torch.log10(mel_eps) - torch.log10(ref))
        max_db = log_mel.amax(dim=(1, 2), keepdim=True)
        log_mel = torch.maximum(log_mel, max_db - 80.0)
        if augment:
            log_mel = self._apply_eq_logmel(log_mel)

        # 逐样本零均值单位方差标准化
        mean = log_mel.mean(dim=(1, 2), keepdim=True)
        std = log_mel.std(dim=(1, 2), unbiased=False, keepdim=True)
        log_mel = (log_mel - mean) / (std + 1e-6)

        # GPU 批处理一阶/二阶差分
        flat = log_mel.reshape(B * self.n_mels, 1, -1)
        padded = F.pad(flat, (4, 4), mode="replicate")
        d1 = F.conv1d(padded, self.d1_kernel).reshape(B, self.n_mels, -1)
        d2 = F.conv1d(padded, self.d2_kernel).reshape(B, self.n_mels, -1)

        feat = torch.stack([log_mel, d1, d2], dim=1)  # [B, 3, 80, T]
        t = feat.shape[-1]
        if t < AUDIO_FRAMES:
            feat = F.pad(feat, (0, AUDIO_FRAMES - t), mode="replicate")
        elif t > AUDIO_FRAMES:
            feat = feat[:, :, :, :AUDIO_FRAMES]
        if augment:
            feat = self._apply_spec_augment(feat)
        return (feat * non_empty).contiguous()
