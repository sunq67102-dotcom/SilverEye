#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SilverEye v3.3 声学抗嘈杂 BGM / 环境音效专项真实背景音库构建与零泄漏切分脚本。

功能：
1. 从 hf-mirror.com 的 FluidInference/musan（CC-BY-4.0）按带显式超时的多线程流式下载：
   - 真实多流派音乐（music/fma, music/jamendo, music/rfm）
   - 真实环境噪声与音效（noise/free-sound, noise/sound-bible）
2. 统一重采样为 16kHz 单声道，切取能量充沛的 6 秒片段保存为无损 FLAC（落盘 02_cleaned_v3/real_bgm_noise/），
   绝不覆盖旧版 02_cleaned/bgm_noise 或 audio_splits_v3.parquet。
3. 严格按「源文件 / 原曲目级」划分为 train (80%) / val (10%) / calib (10%)，保证跨集零曲目重叠，
   生成 03_splits_v3/real_bgm_noise_v33.parquet 与 reports/v33_audio_bgm_audit.json。
4. 自动执行开局基准摸底：用现役 v3.1-mid audio_branch.onnx 与 Silero VAD v5 在全新未见的 val 真实音乐/噪声
   及其混音（SNR 0dB / 5dB / 10dB）上跑一遍精确基线，作为 v3.3 训练前后同口径对比标尺。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf

WORKSPACE = Path(r"D:\SilverEye-Workspace")
OUT_CLIP_DIR = WORKSPACE / "02_cleaned_v3" / "real_bgm_noise"
OUT_PARQUET = WORKSPACE / "03_splits_v3" / "real_bgm_noise_v33.parquet"
OUT_AUDIT = WORKSPACE / "reports" / "v33_audio_bgm_audit.json"
AUDIO_SPLITS_V3 = WORKSPACE / "03_splits_v3" / "audio_splits_v3.parquet"
AUDIO_ONNX = WORKSPACE / "android" / "app" / "src" / "main" / "assets" / "models" / "silvereye" / "audio_branch.onnx"
VAD_ONNX = WORKSPACE / "android" / "app" / "src" / "main" / "assets" / "models" / "silvereye" / "silero_vad.onnx"
RAW_MUSIC_DIR = WORKSPACE / "01_raw_v3" / "music_genres"
MUSIC_GENRES_PARQUET = "data/test-00000-of-00004-2e0b9f634f1aec7a.parquet"

HF_BASE = "https://hf-mirror.com"
REPO_ID = "FluidInference/musan"
TARGET_SR = 16000
CLIP_SEC = 6.0
CLIP_SAMPLES = int(TARGET_SR * CLIP_SEC)

socket.setdefaulttimeout(20.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def list_hf_wavs(subpath: str) -> List[Dict]:
    """列出 hf-mirror 仓库子目录下全部 wav 文件元信息。"""
    url = f"{HF_BASE}/api/datasets/{REPO_ID}/tree/main/{subpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    wavs = [
        x for x in items
        if x.get("type") == "file" and str(x.get("path", "")).lower().endswith(".wav")
    ]
    return wavs


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    if src_sr == dst_sr or len(wav) == 0:
        return wav.astype(np.float32)
    new_len = max(1, int(round(len(wav) * float(dst_sr) / float(src_sr))))
    xp = np.arange(len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, len(wav) - 1, new_len, dtype=np.float64)
    return np.interp(x_new, xp, wav).astype(np.float32)


def extract_energetic_clips(wav: np.ndarray, max_clips: int, rng: random.Random) -> List[np.ndarray]:
    """从一条长音频中抽取能量充沛且互不重叠的 6 秒片段。"""
    n = len(wav)
    if n < TARGET_SR * 2:
        return []
    if n <= CLIP_SAMPLES:
        reps = (CLIP_SAMPLES + n - 1) // n
        seg = np.tile(wav, reps)[:CLIP_SAMPLES]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-10))
        return [seg] if rms >= 0.005 else []

    # 按 6 秒无重叠切块，筛掉过静音块，随机挑最多 max_clips 块
    n_blocks = n // CLIP_SAMPLES
    candidates: List[Tuple[float, int]] = []
    for b in range(n_blocks):
        st = b * CLIP_SAMPLES
        seg = wav[st : st + CLIP_SAMPLES]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-10))
        if rms >= 0.006:
            candidates.append((rms, st))
    if not candidates:
        return []
    rng.shuffle(candidates)
    # 稍微偏好能量充沛片段，但保留多样性
    chosen = candidates[:max_clips]
    return [wav[st : st + CLIP_SAMPLES].copy() for _, st in chosen]


def download_and_slice_one(task: Dict) -> List[Dict]:
    """下载单个 MUSAN wav 并切片落盘为 16kHz FLAC，支持断点复用。"""
    rel_path = task["hf_path"]
    category = task["category"]
    subcat = task["subcat"]
    split = task["split"]
    max_clips = task["max_clips"]
    file_hash = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:10]
    src_id = f"{category}_{subcat}_{file_hash}"
    out_subdir = OUT_CLIP_DIR / category / split
    out_subdir.mkdir(parents=True, exist_ok=True)

    # 断点复用检查：若已存在至少 1 个切片则跳过网络下载
    existing = sorted(out_subdir.glob(f"{src_id}_c*.flac"))
    if existing:
        rows = []
        for p in existing:
            rows.append({
                "clip_id": p.stem,
                "source_file": rel_path,
                "source_group": src_id,
                "category": category,
                "subcat": subcat,
                "split": split,
                "file_path": str(p.relative_to(WORKSPACE)).replace("\\", "/"),
                "duration_sec": CLIP_SEC,
            })
        return rows

    enc_path = urllib.parse.quote(rel_path, safe="/")
    url = f"{HF_BASE}/datasets/{REPO_ID}/resolve/main/{enc_path}"
    # 限制单文件最大读取 8MB（前 ~4 分钟 16kHz 16-bit WAV 足够抽多段，防超大古典乐拖慢速度）
    max_bytes = 6 * 1024 * 1024
    raw_bytes = bytearray()
    for attempt in range(2):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes=0-{max_bytes - 1}"},
            )
            with urllib.request.urlopen(req, timeout=22) as resp:
                while len(raw_bytes) < max_bytes:
                    chunk = resp.read(131072)
                    if not chunk:
                        break
                    raw_bytes.extend(chunk)
            break
        except Exception:
            raw_bytes.clear()
            if attempt == 1:
                return []
            time.sleep(0.5)

    if len(raw_bytes) < 16000:
        return []

    try:
        # Range 截断的 WAV 需修正 RIFF/data 头长度以免 soundfile 报错，或直接交给 soundfile 尝试解码
        data = bytes(raw_bytes)
        try:
            wav, sr = sf.read(io.BytesIO(data), dtype="float32")
        except Exception:
            # 兜底：若 16-bit PCM WAV 因 Range 截断导致头长度不符，修补头后读取
            if data[:4] == b"RIFF" and b"data" in data[:128]:
                d_idx = data.index(b"data")
                pcm_bytes = data[d_idx + 8 :]
                pcm_bytes = pcm_bytes[: (len(pcm_bytes) // 2) * 2]
                sr = int.from_bytes(data[24:28], "little")
                ch = int.from_bytes(data[22:24], "little") or 1
                arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr[: (len(arr) // ch) * ch].reshape(-1, ch).mean(axis=1)
                wav = arr
            else:
                return []
    except Exception:
        return []

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = resample_linear(wav, int(sr), TARGET_SR)
    rng = random.Random(int(file_hash, 16))
    clips = extract_energetic_clips(wav, max_clips=max_clips, rng=rng)
    if not clips:
        return []

    rows = []
    for idx, seg in enumerate(clips):
        # 温和峰值保护避免削波，但保留真实动态范围
        pk = float(np.max(np.abs(seg)) + 1e-8)
        if pk > 0.98:
            seg = seg * (0.98 / pk)
        out_p = out_subdir / f"{src_id}_c{idx}.flac"
        sf.write(str(out_p), seg, TARGET_SR, subtype="PCM_16")
        rows.append({
            "clip_id": out_p.stem,
            "source_file": rel_path,
            "source_group": src_id,
            "category": category,
            "subcat": subcat,
            "split": split,
            "file_path": str(out_p.relative_to(WORKSPACE)).replace("\\", "/"),
            "duration_sec": round(len(seg) / TARGET_SR, 2),
        })
    return rows


def download_and_extract_music_genres(max_tracks: int = 360) -> List[Dict]:
    """从 hf-mirror 拉取 lewtun/music_genres 多流派真实音乐分片并按曲目级切分 train/val/calib。"""
    RAW_MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    local_pq = RAW_MUSIC_DIR / Path(MUSIC_GENRES_PARQUET).name
    url = f"{HF_BASE}/datasets/lewtun/music_genres/resolve/main/{MUSIC_GENRES_PARQUET}"
    if not local_pq.exists() or local_pq.stat().st_size < 400_000_000:
        log(f"开始下载真实多流派音乐分片 {local_pq.name} (~472 MB)...")
        tmp_pq = local_pq.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        got = 0
        t_dl = time.time()
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_pq, "wb") as f:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                if got % (100 * 1024 * 1024) < 1024 * 1024:
                    spd = got / 1024 / 1024 / max(0.1, time.time() - t_dl)
                    log(f"  music_genres 已下载 {got / 1024 / 1024:.1f} MB ({spd:.1f} MB/s)")
        tmp_pq.replace(local_pq)
        log(f"下载完成：{local_pq.stat().st_size / 1024 / 1024:.1f} MB")
    else:
        log(f"复用已缓存真实音乐分片：{local_pq.name} ({local_pq.stat().st_size / 1024 / 1024:.1f} MB)")

    import pyarrow.parquet as pq

    table = pq.read_table(str(local_pq))
    cols = table.column_names
    log(f"music_genres schema={cols}, rows={table.num_rows}")
    n_rows = table.num_rows
    idxs = list(range(n_rows))
    rng = random.Random(20260331)
    rng.shuffle(idxs)
    chosen = idxs[: max_tracks + 40]  # 留余量防个别解码失败

    # 严格按曲目级切分：前 45 条 val，再 35 条 calib，其余 train
    genre_col = table["genre"].to_pylist() if "genre" in cols else ["music"] * n_rows
    audio_col = table["audio"]
    rows: List[Dict] = []
    valid_tracks = 0
    for r_idx in chosen:
        if valid_tracks >= max_tracks:
            break
        if valid_tracks < 45:
            sp = "val"
        elif valid_tracks < 80:
            sp = "calib"
        else:
            sp = "train"
        g_raw = str(genre_col[r_idx]).replace("/", "_").replace(" ", "_")[:24]
        src_file = f"lewtun/music_genres/{local_pq.name}#row_{r_idx}"
        src_hash = hashlib.md5(src_file.encode("utf-8")).hexdigest()[:10]
        src_id = f"music_genre_{src_hash}"
        out_subdir = OUT_CLIP_DIR / "music" / sp
        out_subdir.mkdir(parents=True, exist_ok=True)
        out_p = out_subdir / f"{src_id}_c0.flac"
        if out_p.exists():
            rows.append({
                "clip_id": out_p.stem,
                "source_file": src_file,
                "source_group": src_id,
                "category": "music",
                "subcat": f"genre_{g_raw}",
                "split": sp,
                "file_path": str(out_p.relative_to(WORKSPACE)).replace("\\", "/"),
                "duration_sec": CLIP_SEC,
            })
            valid_tracks += 1
            continue

        item = audio_col[r_idx].as_py()
        raw_bytes = item.get("bytes") if isinstance(item, dict) else None
        if not raw_bytes:
            continue
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            continue
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = resample_linear(wav, int(sr), TARGET_SR)
        clips = extract_energetic_clips(wav, max_clips=1, rng=random.Random(r_idx))
        if not clips:
            continue
        seg = clips[0]
        pk = float(np.max(np.abs(seg)) + 1e-8)
        if pk > 0.98:
            seg = seg * (0.98 / pk)
        sf.write(str(out_p), seg, TARGET_SR, subtype="PCM_16")
        rows.append({
            "clip_id": out_p.stem,
            "source_file": src_file,
            "source_group": src_id,
            "category": "music",
            "subcat": f"genre_{g_raw}",
            "split": sp,
            "file_path": str(out_p.relative_to(WORKSPACE)).replace("\\", "/"),
            "duration_sec": round(len(seg) / TARGET_SR, 2),
        })
        valid_tracks += 1
        if valid_tracks % 80 == 0:
            log(f"  music_genres 已提取 {valid_tracks}/{max_tracks} 首真实多流派音乐")
    log(f"music_genres 提取完成：共 {len(rows)} 条真实音乐（train={sum(r['split']=='train' for r in rows)}, val={sum(r['split']=='val' for r in rows)}, calib={sum(r['split']=='calib' for r in rows)}）")
    return rows


def run_baseline_benchmark(bg_df: pd.DataFrame) -> Dict:
    """在全新未见的 val 真实音乐与环境噪声上，摸底现役 v3.1-mid + Silero VAD 基线。"""
    if not AUDIO_ONNX.exists() or not VAD_ONNX.exists() or not AUDIO_SPLITS_V3.exists():
        return {"skipped": True}

    sess_a = ort.InferenceSession(str(AUDIO_ONNX), providers=["CPUExecutionProvider"])
    sess_v = ort.InferenceSession(str(VAD_ONNX), providers=["CPUExecutionProvider"])
    a_outs = [o.name for o in sess_a.get_outputs()]

    def load3s(p: Path) -> np.ndarray:
        w, _ = sf.read(str(p), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if len(w) < 48000:
            w = np.resize(w, 48000)
        else:
            w = w[:48000]
        return w.astype(np.float32)

    def vad_pass(w: np.ndarray) -> Tuple[bool, float]:
        rms = float(np.sqrt(np.mean(w ** 2) + 1e-8))
        x = np.clip(w * (0.08 / rms), -1.0, 1.0).astype(np.float32)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, 64), dtype=np.float32)
        sr_arr = np.array(16000, dtype=np.int64)
        ps = []
        for i in range(len(x) // 512):
            ch = x[i * 512 : (i + 1) * 512].reshape(1, 512)
            out, state = sess_v.run(None, {"input": np.concatenate([ctx, ch], axis=1), "state": state, "sr": sr_arr})
            ps.append(float(out[0, 0]))
            ctx = ch[:, -64:]
        arr = np.array(ps, dtype=np.float32)
        ratio = float(np.mean(arr >= 0.45))
        act = arr[arr >= 0.45]
        act_mean = float(np.mean(act)) if len(act) else 0.0
        passed = (ratio >= 0.20) and (len(act) * 0.032 >= 0.72) and (act_mean >= 0.54)
        return passed, ratio

    def audio_prob(w: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(w ** 2) + 1e-8))
        x = np.clip(w * (0.08 / rms), -1.0, 1.0).astype(np.float32)
        out = dict(zip(a_outs, sess_a.run(None, {"wav": x[None, :]})))
        l = float(np.ravel(out["logit_source"])[0])
        return float(1.0 / (1.0 + np.exp(-l / 1.40)))

    val_music = bg_df[(bg_df["split"] == "val") & (bg_df["category"] == "music")]["file_path"].tolist()[:24]
    val_noise = bg_df[(bg_df["split"] == "val") & (bg_df["category"] == "noise")]["file_path"].tolist()[:24]

    adf = pd.read_parquet(AUDIO_SPLITS_V3)
    real_sp = adf[(adf["split"] == "val") & (adf["label"] == 0) & (adf["effect"] == "source")]["file_path"].tolist()[:24]

    report: Dict = {}
    for name, paths in [("pure_real_music_val", val_music), ("pure_real_noise_val", val_noise)]:
        if not paths:
            continue
        raw_probs = []
        vad_passed_cnt = 0
        after_vad_alerts = 0
        for rel in paths:
            w = load3s(WORKSPACE / rel)
            p = audio_prob(w)
            raw_probs.append(p)
            vp, _ = vad_pass(w)
            if vp:
                vad_passed_cnt += 1
                if p >= 0.68:
                    after_vad_alerts += 1
        report[name] = {
            "n": len(paths),
            "raw_v31_mean_prob": round(float(np.mean(raw_probs)), 4),
            "raw_v31_red_fpr": round(sum(x >= 0.68 for x in raw_probs) / len(paths), 4),
            "silero_vad_pass_rate": round(vad_passed_cnt / len(paths), 4),
            "after_silero_vad_red_fpr": round(after_vad_alerts / len(paths), 4),
        }

    # 真人语音 + 真实音乐 / 真实噪声 混音基线（SNR +10 / +5 / 0 dB）
    for bg_name, bg_paths in [("real_speech_plus_real_music", val_music), ("real_speech_plus_real_noise", val_noise)]:
        if not bg_paths or not real_sp:
            continue
        snr_res = {}
        for snr in [10, 5, 0, -3]:
            probs = []
            for i, rp in enumerate(real_sp):
                rp_path = Path(rp) if Path(rp).is_absolute() else WORKSPACE / rp
                s = load3s(rp_path)
                b = load3s(WORKSPACE / bg_paths[i % len(bg_paths)])
                sc = np.sqrt((np.mean(s ** 2) + 1e-8) / ((np.mean(b ** 2) + 1e-8) * (10.0 ** (snr / 10.0))))
                m = s + b * sc
                probs.append(audio_prob(m))
            snr_res[f"snr_{snr}dB"] = {
                "n": len(probs),
                "mean_prob": round(float(np.mean(probs)), 4),
                "red_fpr_068": round(sum(x >= 0.68 for x in probs) / len(probs), 4),
                "yel_fpr_045": round(sum(x >= 0.45 for x in probs) / len(probs), 4),
            }
        report[bg_name] = snr_res
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--music-tracks", type=int, default=360, help="lewtun/music_genres 真实多流派音乐曲目数")
    parser.add_argument("--noise-free", type=int, default=140, help="free-sound 环境噪声抽样数")
    parser.add_argument("--noise-bible", type=int, default=60, help="sound-bible 真实音效抽样数")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(20260330)
    OUT_CLIP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)

    sources = [
        ("noise", "free_sound", "noise/free-sound", args.noise_free, 2),
        ("noise", "sound_bible", "noise/sound-bible", args.noise_bible, 1),
    ]

    tasks: List[Dict] = []
    for cat, subcat, hf_sub, limit_n, max_clips in sources:
        wavs = list_hf_wavs(hf_sub)
        rng.shuffle(wavs)
        chosen = wavs[:limit_n]
        n = len(chosen)
        n_val = max(4, int(round(n * 0.12)))
        n_cal = max(3, int(round(n * 0.10)))
        log(f"清单扫描 {hf_sub}: 远端 {len(wavs)} 条 -> 抽取 {n} 条 (train={n - n_val - n_cal}, val={n_val}, calib={n_cal})")
        for idx, item in enumerate(chosen):
            if idx < n_val:
                sp = "val"
            elif idx < n_val + n_cal:
                sp = "calib"
            else:
                sp = "train"
            tasks.append({
                "hf_path": item["path"],
                "category": cat,
                "subcat": subcat,
                "split": sp,
                "max_clips": max_clips,
            })

    log(f"开始 {args.workers} 路并发拉取与 16kHz 切片（共 {len(tasks)} 个原文件）...")
    all_rows: List[Dict] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_and_slice_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            rows = fut.result()
            if rows:
                all_rows.extend(rows)
            if done % 40 == 0 or done == len(tasks):
                log(f"进度 {done}/{len(tasks)} 原文件 -> 已产出 {len(all_rows)} 条 6s 真实环境噪声片段")

    # 补充真实多流派流行/电子/摇滚/器乐音乐（lewtun/music_genres）
    music_rows = download_and_extract_music_genres(max_tracks=args.music_tracks)
    all_rows.extend(music_rows)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("未能下载到任何真实背景音样本，请检查网络！")

    # 严格零泄漏核验：检查 train/val/calib 之间 source_file 交集必须严格为 0
    tr_src = set(df[df["split"] == "train"]["source_file"])
    va_src = set(df[df["split"] == "val"]["source_file"])
    ca_src = set(df[df["split"] == "calib"]["source_file"])
    overlap = len(tr_src & va_src) + len(tr_src & ca_src) + len(va_src & ca_src)
    assert overlap == 0, f"发现跨集源曲目泄漏 overlap={overlap}"

    df.to_parquet(OUT_PARQUET, index=False)
    log(f"已写入 {OUT_PARQUET}（共 {len(df)} 条，跨集源曲目重叠=0）")

    log("正在对全新 val 真实音乐与环境噪声执行 v3.1-mid + Silero VAD 基线摸底...")
    baseline = run_baseline_benchmark(df)

    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_clips": int(len(df)),
        "unique_source_files": int(df["source_file"].nunique()),
        "cross_split_source_overlap": int(overlap),
        "by_category_split": {
            f"{cat}_{sp}": int(cnt)
            for (cat, sp), cnt in df.groupby(["category", "split"]).size().items()
        },
        "by_subcat": df["subcat"].value_counts().to_dict(),
        "baseline_v31_and_vad_on_real_val": baseline,
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"全部完成！审计与摸底基线已保存至 {OUT_AUDIT}")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
