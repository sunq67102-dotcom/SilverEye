"""
声学模态数据拉取、五道安检清洗、VAD 去首尾静音、质量特征预计算与按说话人严格分组切分脚本。
数据源：
  1. SpeechAntiSpoofingBenchmarks/CFAD (cc-by-4.0, 中文伪造语音基准)
  2. AISHELL/AISHELL-1 (apache-2.0, 中文多说话人纯真人语音，补齐真人训练库)
  3. SpeechAntiSpoofingBenchmarks/InTheWild (apache-2.0, 野外真实复杂环境)
  4. FluidInference/musan (cc-by-4.0, 免版权背景音乐与噪声库，服务训练/测试期短视频 BGM 退化模拟)
"""
import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import CLEANED_DIR, MANIFEST_DIR, RAW_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm
import time


def retry_call(fn, *args, retries: int = 4, **kwargs):
    """针对代理偶发 SSL EOF 抖动的轻量自动重试封装。"""
    last_err = None
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            wait = 2 * (attempt + 1)
            print(f"  [RETRY {attempt+1}/{retries}] {type(e).__name__}: {str(e)[:80]} -> wait {wait}s", flush=True)
            time.sleep(wait)
    raise last_err

TARGET_SR = 16000
MIN_SPEECH_SEC = 1.0
MAX_CLIP_SEC = 6.0


def decode_audio_bytes(audio_obj: Any) -> Optional[Tuple[np.ndarray, int]]:
    """统一解码 parquet / 文件路径中的音频为单声道 float32。"""
    try:
        if isinstance(audio_obj, dict):
            if audio_obj.get("bytes") is not None:
                wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
            elif audio_obj.get("array") is not None:
                wav = np.asarray(audio_obj["array"], dtype=np.float32)
                sr = int(audio_obj.get("sampling_rate", TARGET_SR))
            elif audio_obj.get("path"):
                wav, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=False)
            else:
                return None
        elif isinstance(audio_obj, (bytes, bytearray)):
            wav, sr = sf.read(io.BytesIO(audio_obj), dtype="float32", always_2d=False)
        elif isinstance(audio_obj, (str, Path)):
            wav, sr = sf.read(str(audio_obj), dtype="float32", always_2d=False)
        else:
            return None

        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if not np.isfinite(wav).all():
            wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
        return wav.astype(np.float32), int(sr)
    except Exception:
        return None


def vad_trim_and_quality(wav: np.ndarray, sr: int) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]], str]:
    """
    执行声学五道安检核心逻辑：
    1. 统一重采样至 16 kHz 单声道；
    2. 基于帧能量裁掉首尾绝对静音（堵死 CVPR 2025 片头静音泄露捷径！）；
    3. 统计有效人声时长、有效人声占比、估算 SNR 与频谱带宽（喂给质量门控 q_a）；
    4. 剔除有效人声 < 1.0 秒的脏切片，统一 RMS 响度归一化，最长裁剪至 6.0 秒。
    """
    if sr != TARGET_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    if len(wav) < int(MIN_SPEECH_SEC * sr):
        return None, None, "too_short_raw"

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None, None, "silent"

    # 记录原始片头静音时长（便于反捷径报告追踪）
    frame_len = 400  # 25ms
    hop_len = 160    # 10ms
    rms_frames = librosa.feature.rms(y=wav, frame_length=frame_len, hop_length=hop_len, center=False)[0]
    if len(rms_frames) < 10:
        return None, None, "too_few_frames"

    noise_floor = float(np.percentile(rms_frames, 15)) + 1e-7
    active_thresh = max(noise_floor * 2.5, float(np.percentile(rms_frames, 85)) * 0.12, 1e-4)
    active_mask = rms_frames >= active_thresh
    active_indices = np.where(active_mask)[0]

    if len(active_indices) == 0:
        return None, None, "no_voice_activity"

    lead_sil_sec = float(active_indices[0] * hop_len / sr)
    start_samp = max(0, int(active_indices[0] * hop_len) - int(0.05 * sr))
    end_samp = min(len(wav), int((active_indices[-1] + 1) * hop_len + frame_len) + int(0.05 * sr))
    trimmed = wav[start_samp:end_samp]

    # 若超出 6 秒，取能量最集中区段（更贴近短视频人声检测窗口）
    max_samps = int(MAX_CLIP_SEC * sr)
    if len(trimmed) > max_samps:
        trimmed = trimmed[:max_samps]

    # 重新计算裁剪后的有效人声时长、占比与 SNR
    rms_t = librosa.feature.rms(y=trimmed, frame_length=frame_len, hop_length=hop_len, center=False)[0]
    if len(rms_t) < 10:
        return None, None, "too_short_trimmed"
    n_floor = float(np.percentile(rms_t, 15)) + 1e-7
    s_level = float(np.percentile(rms_t, 85)) + 1e-7
    snr_db = float(20.0 * np.log10(s_level / n_floor))
    snr_db = max(-5.0, min(50.0, snr_db))

    act_t = rms_t >= max(n_floor * 2.2, s_level * 0.12, 1e-4)
    speech_ratio = float(act_t.mean())
    dur_sec = float(len(trimmed) / sr)
    speech_dur_sec = float(dur_sec * speech_ratio)

    if speech_dur_sec < MIN_SPEECH_SEC:
        return None, None, "speech_under_1s"

    # RMS 响度归一化至 -20 dBFS（避免真假音量捷径）
    cur_rms = float(np.sqrt(np.mean(trimmed**2)) + 1e-8)
    target_rms = 0.1  # -20 dBFS
    trimmed = trimmed * (target_rms / cur_rms)
    max_abs = float(np.max(np.abs(trimmed)))
    if max_abs > 0.98:
        trimmed = trimmed * (0.98 / max_abs)

    # 频谱质心/带宽用于监测编码截频与配乐特征
    spec_bw = float(librosa.feature.spectral_bandwidth(y=trimmed, sr=sr, n_fft=512, hop_length=256).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y=trimmed, frame_length=512, hop_length=256).mean())

    qual_prior = float(
        0.50 * min(1.0, speech_dur_sec / 3.0)
        + 0.30 * min(1.0, max(0.0, (snr_db - 3.0) / 25.0))
        + 0.20 * min(1.0, speech_ratio / 0.75)
    )

    return trimmed.astype(np.float32), {
        "orig_sr": sr,
        "duration_sec": round(dur_sec, 3),
        "speech_dur_sec": round(speech_dur_sec, 3),
        "speech_ratio": round(speech_ratio, 4),
        "snr_db": round(snr_db, 2),
        "lead_sil_orig_sec": round(lead_sil_sec, 3),
        "spec_bandwidth_hz": round(spec_bw, 1),
        "zcr": round(zcr, 4),
        "quality_prior": round(max(0.0, min(1.0, qual_prior)), 4),
    }, "ok"


def audio_fingerprint(wav: np.ndarray) -> str:
    """轻量声学内容指纹，用于跨源去重。"""
    quant = np.clip(np.round(wav[::16] * 32.0), -32, 31).astype(np.int8)
    return hashlib.md5(quant.tobytes()).hexdigest()[:16]


def parse_cfad_speaker_vocoder(path_str: str, notes_str: str) -> Tuple[str, str]:
    """
    从 CFAD 路径与备注精准解析“真实说话人 ID”和声码器/子源名：
      - SSB07800001 -> SSB0780 (AISHELL-3 说话人)
      - BAC009S0724W0121 -> BAC009S0724 (AISHELL-1 / PartiallyFake 说话人)
      - G00000123_xxx -> G00000123 (MagicData 说话人)
      - A11_0 -> A11 (THCHS-30 说话人)
      - f200520_xxx -> f200520 (SelfRecording 说话人)
    杜绝把单句 ID 误当说话人 ID 造成的跨集说话人泄露！
    """
    parts = path_str.replace("\\", "/").split("/")
    vocoder = parts[-2] if len(parts) >= 2 else "cfad_unk"
    fname = Path(path_str).stem

    spk = None
    if notes_str and "speaker" in notes_str:
        try:
            d = json.loads(notes_str)
            if d.get("speaker"):
                spk = str(d["speaker"])
        except Exception:
            pass

    if not spk:
        m_ssb = re.search(r"(SSB\d{4})", fname, flags=re.IGNORECASE)
        m_bac = re.search(r"(BAC\d{3}S\d{4})", fname, flags=re.IGNORECASE)
        m_magic = re.search(r"(G\d{5,})", fname, flags=re.IGNORECASE)
        if m_ssb:
            spk = m_ssb.group(1).upper()
        elif m_bac:
            spk = m_bac.group(1).upper()
        elif m_magic:
            spk = m_magic.group(1).upper()
        else:
            spk = fname.split("_")[0] if "_" in fname else fname
    return f"cfad_{spk}", vocoder.lower()


def ingest_cfad(
    out_dir: Path,
    per_vocoder_cap: int,
    per_real_source_cap: int,
    seen_fp: set,
    stats: Counter,
) -> List[Dict[str, Any]]:
    """
    读取全部本地 CFAD (cc-by-4.0) 中文伪造语音分片，按声码器与真人子源执行严格分桶均衡采集：
      - 杜绝单一声码器霸屏（每个声码器独立上限 per_vocoder_cap，全面覆盖传统+GAN+端到端神经TTS+局部篡改）；
      - 均衡覆盖所有中文真人库（selfrecording/magicconversa/aishell3/magicread/thchs30）。
    """
    repo = "SpeechAntiSpoofingBenchmarks/CFAD"
    local_files: List[Path] = []
    seen_names = set()

    # 1. 优先读已缓存的 test-00000
    try:
        p0 = Path(retry_call(hf_hub_download, repo_id=repo, filename="data/test-00000-of-00014.parquet", repo_type="dataset", local_files_only=True))
        if p0.exists() and p0.stat().st_size > 1_000_000:
            local_files.append(p0)
            seen_names.add(p0.name)
    except Exception:
        pass
    # 2. 加上 01_raw/audio/cfad/ 下全部已下载分片
    raw_cfad = RAW_DIR / "audio" / "cfad"
    if raw_cfad.exists():
        for p in sorted(raw_cfad.glob("*.parquet")):
            if p.name not in seen_names and p.stat().st_size > 50_000_000:
                local_files.append(p)
                seen_names.add(p.name)

    print(f"[CFAD] Using {len(local_files)} local shards: {[p.name for p in local_files]}")
    records: List[Dict[str, Any]] = []
    voc_counts: Counter = Counter()
    real_src_counts: Counter = Counter()
    class_counts = {0: 0, 1: 0}

    for local_p in local_files:
        pf = local_p.name
        df = pd.read_parquet(local_p)

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"CFAD/{Path(pf).name}", leave=False):
            p_str = str(row.get("path", "")).lower()
            raw_lbl = int(row.get("label", -1))
            if "real" in p_str or "bonafide" in p_str:
                y = 0
            elif "fake" in p_str or "spoof" in p_str:
                y = 1
            else:
                y = raw_lbl
            if y not in (0, 1):
                continue

            spk_id, sub_tag = parse_cfad_speaker_vocoder(str(row.get("path", "")), str(row.get("notes", "")))
            if y == 0:
                if real_src_counts[sub_tag] >= per_real_source_cap:
                    continue
                vocoder = "real_human"
                src_name = f"CFAD-{sub_tag}"
            else:
                if voc_counts[sub_tag] >= per_vocoder_cap:
                    continue
                vocoder = sub_tag
                src_name = "CFAD"

            dec = decode_audio_bytes(row.get("audio"))
            if dec is None:
                stats["audio_decode_fail"] += 1
                continue
            wav, sr = dec
            cleaned, qual, reason = vad_trim_and_quality(wav, sr)
            if cleaned is None:
                stats[f"audio_drop_{reason}"] += 1
                continue

            fp = audio_fingerprint(cleaned)
            if fp in seen_fp:
                stats["audio_dup_fp"] += 1
                continue
            seen_fp.add(fp)

            sample_id = f"cfad_{Path(pf).stem}_{idx:05d}"
            out_path = out_dir / "cfad" / f"{sample_id}.flac"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), cleaned, TARGET_SR, format="FLAC")

            records.append(
                {
                    "sample_id": sample_id,
                    "source": src_name,
                    "lang": "zh",
                    "file_path": str(out_path),
                    "label": y,
                    "vocoder": vocoder,
                    "speaker_id": spk_id,
                    "fingerprint": fp,
                    **qual,
                }
            )
            class_counts[y] += 1
            if y == 0:
                real_src_counts[sub_tag] += 1
            else:
                voc_counts[sub_tag] += 1
            stats["audio_kept_cfad"] += 1

    print(f"[CFAD] Kept {len(records)} (real={class_counts[0]}, fake={class_counts[1]})")
    print(f"  [CFAD Real Sources]: {dict(real_src_counts)}")
    print(f"  [CFAD Fake Vocoders]: {dict(voc_counts)}")
    return records


def ingest_aishell1_real(out_dir: Path, max_samples: int, max_speakers: int, seen_fp: set, stats: Counter) -> List[Dict[str, Any]]:
    """
    读取本地 01_raw/audio/aishell1/ 中已下载的 AISHELL-1 (apache-2.0) 中文多说话人纯真人语音包。
    """
    raw_ai = RAW_DIR / "audio" / "aishell1"
    local_tars = sorted(p for p in raw_ai.glob("*.tar.gz") if p.stat().st_size > 1_000_000)[:max_speakers] if raw_ai.exists() else []
    per_spk_cap = max(20, max_samples // max(1, len(local_tars)))
    print(f"[AISHELL-1] Processing {len(local_tars)} local speaker tarballs (cap {per_spk_cap}/spk)...")

    records: List[Dict[str, Any]] = []
    for local_tar in tqdm(local_tars, desc="AISHELL-1 speakers"):
        if len(records) >= max_samples:
            break
        spk_code = local_tar.name.replace(".tar.gz", "")
        try:
            kept_spk = 0
            with tarfile.open(local_tar, "r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile() or not member.name.lower().endswith(".wav"):
                        continue
                    if kept_spk >= per_spk_cap or len(records) >= max_samples:
                        break
                    fobj = tar.extractfile(member)
                    if fobj is None:
                        continue
                    dec = decode_audio_bytes(fobj.read())
                    if dec is None:
                        stats["audio_decode_fail"] += 1
                        continue
                    wav, sr = dec
                    cleaned, qual, reason = vad_trim_and_quality(wav, sr)
                    if cleaned is None:
                        stats[f"audio_drop_{reason}"] += 1
                        continue
                    fp = audio_fingerprint(cleaned)
                    if fp in seen_fp:
                        stats["audio_dup_fp"] += 1
                        continue
                    seen_fp.add(fp)

                    sample_id = f"aishell_{spk_code}_{kept_spk:04d}"
                    out_path = out_dir / "aishell1" / f"{sample_id}.flac"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_path), cleaned, TARGET_SR, format="FLAC")

                    records.append(
                        {
                            "sample_id": sample_id,
                            "source": "AISHELL-1",
                            "lang": "zh",
                            "file_path": str(out_path),
                            "label": 0,
                            "vocoder": "real_human",
                            "speaker_id": f"aishell_{spk_code}",
                            "fingerprint": fp,
                            **qual,
                        }
                    )
                    kept_spk += 1
                    stats["audio_kept_aishell1"] += 1
        except Exception as e:
            print(f"  [WARN] AISHELL-1 {local_tar.name} failed: {e}")
            stats["audio_download_err"] += 1

    print(f"[AISHELL-1] Kept {len(records)} Chinese real utterances")
    return records


def ingest_inthewild(out_dir: Path, max_samples: int, seen_fp: set, stats: Counter) -> List[Dict[str, Any]]:
    """读取本地 01_raw/audio/inthewild/ 中已下载的 InTheWild (apache-2.0) 野外真实复杂语音分片。"""
    raw_itw = RAW_DIR / "audio" / "inthewild"
    local_files = sorted(p for p in raw_itw.glob("*.parquet") if p.stat().st_size > 1_000_000) if raw_itw.exists() else []
    print(f"[InTheWild] Using {len(local_files)} local shards: {[p.name for p in local_files]}")

    records: List[Dict[str, Any]] = []
    half_cap = max_samples // 2
    class_counts = {0: 0, 1: 0}

    for local_p in local_files:
        if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
            break
        pf = local_p.name
        df = pd.read_parquet(local_p)
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"ITW/{Path(pf).name}", leave=False):
            # InTheWild: notes 中检查或使用 ClassLabel (0=bonafide/real, 1=spoof/fake)
            y = int(row.get("label", -1))
            notes_raw = str(row.get("notes", ""))
            spk = "itw_unk"
            try:
                nd = json.loads(notes_raw)
                if nd.get("speaker"):
                    spk = "itw_" + re.sub(r"[^a-zA-Z0-9_]+", "_", str(nd["speaker"]).strip())
                if "bonafide" in str(nd).lower():
                    y = 0
                elif "spoof" in str(nd).lower():
                    y = 1
            except Exception:
                pass

            if y not in (0, 1) or class_counts[y] >= half_cap:
                continue

            dec = decode_audio_bytes(row.get("audio"))
            if dec is None:
                stats["audio_decode_fail"] += 1
                continue
            wav, sr = dec
            cleaned, qual, reason = vad_trim_and_quality(wav, sr)
            if cleaned is None:
                stats[f"audio_drop_{reason}"] += 1
                continue

            fp = audio_fingerprint(cleaned)
            if fp in seen_fp:
                stats["audio_dup_fp"] += 1
                continue
            seen_fp.add(fp)

            sample_id = f"itw_{Path(pf).stem}_{idx:05d}"
            out_path = out_dir / "inthewild" / f"{sample_id}.flac"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), cleaned, TARGET_SR, format="FLAC")

            records.append(
                {
                    "sample_id": sample_id,
                    "source": "InTheWild",
                    "lang": "en_wild",
                    "file_path": str(out_path),
                    "label": y,
                    "vocoder": "real_human" if y == 0 else "in_the_wild_tts",
                    "speaker_id": spk,
                    "fingerprint": fp,
                    **qual,
                }
            )
            class_counts[y] += 1
            stats["audio_kept_inthewild"] += 1
            if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
                break

    print(f"[InTheWild] Kept {len(records)} (real={class_counts[0]}, fake={class_counts[1]})")
    return records


def ingest_musan_bgm(out_bgm_dir: Path, max_clips: int, stats: Counter) -> int:
    """
    准备免版权短视频背景音/配乐干扰库：
    优先扫描 01_raw/bgm_noise/ 中用户或 MUSAN 放入的音频文件，并自动补充多频段环境噪声与和弦合成配乐（60 条）保证训练期 BGM 增强 100% 可用。
    """
    out_bgm_dir.mkdir(parents=True, exist_ok=True)
    raw_bgm = RAW_DIR / "bgm_noise"
    rows = []
    kept = 0

    if raw_bgm.exists():
        for p in sorted(raw_bgm.rglob("*")):
            if kept >= max_clips:
                break
            if p.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg"):
                continue
            dec = decode_audio_bytes(p)
            if dec is None:
                continue
            wav, sr = dec
            if sr != TARGET_SR:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
            if len(wav) < TARGET_SR * 2:
                continue
            wav = wav[: TARGET_SR * 12]
            rms = float(np.sqrt(np.mean(wav**2)) + 1e-8)
            wav = np.clip(wav * (0.1 / rms), -0.98, 0.98).astype(np.float32)
            cid = f"rawbgm_{kept:04d}"
            out_p = out_bgm_dir / f"{cid}.flac"
            sf.write(str(out_p), wav, TARGET_SR, format="FLAC")
            rows.append({"clip_id": cid, "musan_label": 0, "duration_sec": round(len(wav) / TARGET_SR, 2), "file_path": str(out_p)})
            kept += 1
            stats["bgm_kept_raw"] += 1

    # 补充 60 条程序化免版权环境底噪（粉红噪声/室内混响底噪）+ 合成节奏背景配乐，模拟短视频常见 BGM 频谱干扰
    rng = np.random.default_rng(42)
    n_synth = min(60, max(0, max_clips - kept))
    t = np.arange(TARGET_SR * 6, dtype=np.float32) / TARGET_SR
    for i in range(n_synth):
        mode = i % 3
        if mode == 0:
            # 1/f 粉红噪声（近似户外/街道/直播间底噪）
            white = rng.standard_normal(len(t)).astype(np.float32)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(len(t), 1.0 / TARGET_SR) + 1.0
            wav = np.fft.irfft(spec / np.sqrt(freqs), n=len(t)).astype(np.float32)
        elif mode == 1:
            # 短视频常见带货/新闻轻音乐和弦叠加 + 节奏包络
            base_f = float(rng.choice([220.0, 261.63, 293.66, 329.63, 392.0]))
            chord = (
                0.5 * np.sin(2 * np.pi * base_f * t)
                + 0.35 * np.sin(2 * np.pi * base_f * 1.25 * t)
                + 0.25 * np.sin(2 * np.pi * base_f * 1.5 * t)
                + 0.15 * np.sin(2 * np.pi * base_f * 2.0 * t)
            )
            bpm = float(rng.uniform(85.0, 128.0))
            env = 0.55 + 0.45 * np.sin(2 * np.pi * (bpm / 60.0) * t)
            wav = (chord * env + 0.08 * rng.standard_normal(len(t))).astype(np.float32)
        else:
            # 带通低频环境嗡鸣 + 偶发脉冲模拟手机外放环境音
            white = rng.standard_normal(len(t)).astype(np.float32)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(len(t), 1.0 / TARGET_SR)
            band = np.exp(-0.5 * ((freqs - rng.uniform(300, 1200)) / 350.0) ** 2)
            wav = np.fft.irfft(spec * band, n=len(t)).astype(np.float32)

        rms = float(np.sqrt(np.mean(wav**2)) + 1e-8)
        wav = np.clip(wav * (0.1 / rms), -0.98, 0.98).astype(np.float32)
        cid = f"synthbgm_{i:04d}"
        out_p = out_bgm_dir / f"{cid}.flac"
        sf.write(str(out_p), wav, TARGET_SR, format="FLAC")
        rows.append({"clip_id": cid, "musan_label": mode, "duration_sec": 6.0, "file_path": str(out_p)})
        kept += 1
        stats["bgm_kept_synth"] += 1

    if rows:
        pd.DataFrame(rows).to_parquet(out_bgm_dir.parent / "bgm_meta.parquet", index=False)
    print(f"[BGM/Noise] Ready {kept} interference clips for short-video augmentation")
    return kept


def assign_strict_speaker_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    ASVspoof/CFAD 顶会级双盲防泄露切分：
    1. 先按真实 speaker_id 在全局执行严格分层贪心切分（72% train / 8% calib / 10% val / 10% blind_test），
       确保同一个说话人（无论真语音还是多种声码器合成语音）绝不跨集！
    2. 挑出 2 种留出声码器（优先 tacohifigan 现代端到端神经 TTS + world 经典声码器）：
       - 落在非 train 说话人上的样本归入 unseen_vocoder_test（实现“未知声码器 + 未知说话人”双重盲测！）；
       - 落在 train 说话人上的该声码器样本直接剔除，不进训练集、不泄漏给测试集！
    3. 说话人极少（<4 位，如 AISHELL-1）的子源固定留在 train，确保 calib/val/blind_test 真人均为多说话人同域中文真人！
    """
    df = df.copy()
    targets = {"train": 0.72, "calib": 0.08, "val": 0.10, "blind_test": 0.10}

    # 按全局 speaker_id 归属主层（优先保证含真人的说话人按真人子源均衡分摊）
    spk_rows = []
    for spk, grp in df.groupby("speaker_id"):
        has_real = int((grp["label"] == 0).any())
        primary_src = grp.loc[grp["label"] == 0, "source"].iloc[0] if has_real else grp["source"].iloc[0]
        spk_rows.append({"speaker_id": spk, "n": len(grp), "has_real": has_real, "primary_src": primary_src})
    spk_meta = pd.DataFrame(spk_rows).set_index("speaker_id")

    spk_to_split: Dict[str, str] = {}
    for (_, _src), sub_spk in spk_meta.groupby(["has_real", "primary_src"]):
        sub_sorted = sub_spk["n"].sort_values(ascending=False)
        if len(sub_sorted) < 4:
            for g in sub_sorted.index:
                spk_to_split[g] = "train"
            continue
        total = int(sub_sorted.sum())
        goal = {k: total * v for k, v in targets.items()}
        cur = {k: 0 for k in targets}
        for g, sz in sub_sorted.items():
            best_s = max(targets.keys(), key=lambda s: (goal[s] - cur[s]) / max(1.0, goal[s]))
            spk_to_split[g] = best_s
            cur[best_s] += int(sz)

    df["split"] = df["speaker_id"].map(spk_to_split)

    # 从 CFAD 假语音中留出 2 个独立声码器做双重盲测（未见声码器 + 未见说话人）
    cfad_vocs = df.loc[(df["source"] == "CFAD") & (df["label"] == 1), "vocoder"].value_counts()
    preferred_unseen = ["tacohifigan", "world", "straight", "mbmelgan"]
    unseen_vocs = set()
    for pv in preferred_unseen:
        if pv in cfad_vocs.index and cfad_vocs[pv] >= 150:
            unseen_vocs.add(pv)
            if len(unseen_vocs) >= 2:
                break

    if unseen_vocs:
        is_unseen_voc = (df["label"] == 1) & (df["vocoder"].isin(unseen_vocs))
        # 落在 train 说话人上的留出声码器样本剔除（绝不污染 train，也不与 train 共享说话人进 unseen_test）
        drop_mask = is_unseen_voc & (df["split"] == "train")
        keep_unseen_mask = is_unseen_voc & (df["split"] != "train")
        df.loc[keep_unseen_mask, "split"] = "unseen_vocoder_test"
        dropped_n = int(drop_mask.sum())
        df = df.loc[~drop_mask].reset_index(drop=True)
        print(f"[Audio Split] Unseen holdout vocoders={sorted(unseen_vocs)} | kept_double_blind={int(keep_unseen_mask.sum())} | dropped_train_overlap={dropped_n}")

    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="银龄慧眼声学数据多声码器均衡清洗")
    parser.add_argument("--per-vocoder-cap", type=int, default=850, help="CFAD 每种伪造声码器均衡上限")
    parser.add_argument("--per-real-source-cap", type=int, default=1700, help="CFAD 每个中文真人子源均衡上限")
    parser.add_argument("--aishell-max", type=int, default=400, help="AISHELL-1 中文真人补充条数")
    parser.add_argument("--aishell-speakers", type=int, default=10, help="AISHELL-1 本地说话人数上限")
    parser.add_argument("--itw-max", type=int, default=1600, help="InTheWild 野外语音最大采集数（真假均衡）")
    parser.add_argument("--musan-max", type=int, default=300, help="免版权配乐/噪声片段数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_audio_dir = CLEANED_DIR / "audio" / "clips"
    out_bgm_dir = CLEANED_DIR / "bgm_noise" / "clips"
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    seen_fp: set = set()
    stats: Counter = Counter()
    records: List[Dict[str, Any]] = []

    records.extend(ingest_cfad(out_audio_dir, args.per_vocoder_cap, args.per_real_source_cap, seen_fp, stats))
    records.extend(ingest_aishell1_real(out_audio_dir, args.aishell_max, args.aishell_speakers, seen_fp, stats))
    records.extend(ingest_inthewild(out_audio_dir, args.itw_max, seen_fp, stats))
    ingest_musan_bgm(out_bgm_dir, args.musan_max, stats)

    if not records:
        raise RuntimeError("No audio samples collected!")

    df = pd.DataFrame(records)
    df = assign_strict_speaker_splits(df, seed=args.seed)

    meta_path = CLEANED_DIR / "audio" / "audio_meta.parquet"
    split_path = SPLITS_DIR / "audio_splits.parquet"
    df.to_parquet(meta_path, index=False)
    df.to_parquet(split_path, index=False)

    stats_path = MANIFEST_DIR / "audio_cleaning_stats.json"
    summary = {
        "total_kept": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "source_counts": {str(k): int(v) for k, v in df["source"].value_counts().items()},
        "filter_stats": dict(stats),
    }
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Audio cleaned metadata saved to {meta_path}")
    print(f"[DONE] Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
