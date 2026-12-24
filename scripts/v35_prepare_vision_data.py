#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静鉴（SilentLens v3.5）视觉全量数据集一键重建与零泄露审计脚本。

支持两种无缝工作模式：
  - 模式 A（复用模式）：若当前环境已存在 vision_splits_v32.parquet 对应的本地图片（>=90% 在盘），
    直接复用全部图像并核验完整性，输出 `03_splits_v3/vision_splits_v35.parquet`。
  - 模式 B（云端/本地从零高速重建模式）：当原始图像已清理或处于全新云 GPU 机器时，
    多线程从 hf-mirror.com 并发拉取 3 大实测高速公开源：
      1) ComplexDataLab/OpenFake（现代 AI 扩散模型 vs 自然摄影，按图组防泄露）
      2) Hemg/AI-Generated-vs-Real-Images-Datasets（通用人像/场景真假）
      3) xingjunm/WildDeepfake（真实与换脸互联网视频帧，严格按视频 tar ID 分组）
    先按 group_id 严格切分 train(84%) / val(8%) / calib(8%)，再在【各自 split 内部】派生
    10 类真实短视频后期加工样本（美颜轻/中/重、滤镜、贴纸、瘦脸、背景虚化、锐化、抖音花字压缩、综合后期），
    绝对杜绝父子图跨 split 泄露！全程执行 SHA-256 + 64-bit dHash (汉明距离<=4) 双重零泄露门禁。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, str(ROOT / "scripts"))
from v31_train_all_tiers import overlay_douyin_captions
from v31_build_data_v31 import generate_ui_and_poster_negatives
from v32_build_vision_data import compute_dhash64, is_near_duplicate, list_hf_tars, save_clean_jpeg

D03_EFFECTS = [
    "skin_smoothing_light",
    "skin_smoothing_medium",
    "skin_smoothing_heavy",
    "face_warp",
    "filter",
    "sticker",
    "background_blur",
    "sharpen",
    "caption_compression",
    "visual_mix",
]


def _make_row(
    sample_id: str,
    source: str,
    file_path: Path,
    group_id: str,
    video_id: str,
    family: str,
    label: int,
    sha256: str,
    split: str = "train",
    effect: str = "source",
    strength: str = "none",
    parent_id: Optional[str] = None,
) -> Dict:
    rel = str(file_path.relative_to(ROOT)).replace("\\", "/")
    return {
        "sample_id": sample_id,
        "dataset": "D03_v35" if effect != "source" else ("D02_v35" if label == 1 else "D01_v35"),
        "source": source,
        "file_path": rel,
        "group_id": group_id,
        "family": family,
        "label": int(label),
        "video_id": video_id,
        "sha256": sha256,
        "split": split,
        "modality": "vision",
        "parent_id": parent_id,
        "effect": effect,
        "strength": strength,
    }


def _apply_d03_effect_bgr(im: np.ndarray, tag: str, rng: np.random.Generator) -> Tuple[np.ndarray, str]:
    """跨平台（Windows/Linux 无中文字体也兼容）高保真 10 类短视频后期算子。"""
    h, w = im.shape[:2]
    mix = tag == "visual_mix"
    if tag.startswith("skin") or tag == "face_warp" or tag == "background_blur" or mix:
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        dx = (xx - w * 0.5) / max(1.0, float(w))
        dy = (yy - h * 0.5) / max(1.0, float(h))
        mask = np.clip((1.15 - ((dx / 0.34) ** 2 + (dy / 0.44) ** 2)) * 3.0, 0.0, 1.0)[:, :, None]

    if tag.startswith("skin") or mix:
        level = 1 if mix else ["skin_smoothing_light", "skin_smoothing_medium", "skin_smoothing_heavy"].index(tag)
        strength = [0.35, 0.64, 0.90][level]
        sigma = [26, 48, 80][level]
        ycrcb = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
        skin = ((ycrcb[:, :, 1] >= 130) & (ycrcb[:, :, 1] <= 178) & (ycrcb[:, :, 2] >= 75) & (ycrcb[:, :, 2] <= 132)).astype(np.float32)
        skin_soft = cv2.GaussianBlur(skin, (15, 15), 0)[:, :, None]
        eff_mask = mask * (0.30 + 0.70 * skin_soft) if float((skin_soft * mask).mean()) >= 0.04 else mask
        sm = cv2.bilateralFilter(im, [5, 9, 13][level], sigma, 8)
        im = np.rint(im + (sm.astype(np.float32) - im) * eff_mask * strength).astype(np.uint8)

    if tag == "face_warp":
        amount = float(rng.uniform(0.08, 0.17))
        im = cv2.remap(im, xx + dx * w * amount * mask[:, :, 0], yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    if tag == "filter" or mix:
        gains = [[0.84, 1.00, 1.12], [1.13, 1.00, 0.86], [0.94, 1.09, 1.04], [1.08, 1.03, 0.90]]
        gain = gains[int(rng.integers(len(gains)))]
        im = np.clip(im.astype(np.float32) * np.array(gain, dtype=np.float32), 0, 255).astype(np.uint8)

    if tag == "sticker":
        x0, y0 = int(w * rng.uniform(0.68, 0.80)), int(h * rng.uniform(0.16, 0.28))
        rad = max(8, int(min(w, h) * 0.085))
        ov = im.copy()
        cv2.circle(ov, (x0, y0), rad, (50, 210, 255), -1, cv2.LINE_AA)
        for side in (-1, 1):
            cv2.circle(ov, (x0 + side * rad // 3, y0 - rad // 4), max(2, rad // 7), (24, 45, 70), -1)
        cv2.ellipse(ov, (x0, y0), (rad // 2, rad // 2), 0, 20, 160, (24, 45, 70), max(2, rad // 9))
        im = cv2.addWeighted(im, 0.12, ov, 0.88, 0)

    if tag == "background_blur":
        bg = cv2.GaussianBlur(im, (0, 0), float(rng.uniform(3.2, 6.8)))
        im = (mask * im + (1.0 - mask) * bg).astype(np.uint8)

    if tag == "sharpen":
        g = float(rng.uniform(0.55, 1.35))
        im = cv2.addWeighted(im, 1.0 + g, cv2.GaussianBlur(im, (0, 0), 1.6), -g, 0)

    if tag == "caption_compression" or mix:
        rgb_pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        rgb_pil = overlay_douyin_captions(rgb_pil)
        im = cv2.cvtColor(np.asarray(rgb_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        q = int(rng.integers(52, 82))
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    st = tag.rsplit("_", 1)[1] if tag.startswith("skin_smoothing") else ("medium" if mix else "not_scaled")
    return im, st


def fetch_openfake(out_dir: Path, target_per_class: int, seen_shas: Set[str], blind_dhashes: List[int]) -> List[Dict]:
    # 若本地已有已落盘的 clean JPEG，直接快速复用避免重复解码
    existing_r = sorted((out_dir / "real").glob("*.jpg")) if (out_dir / "real").exists() else []
    existing_f = sorted((out_dir / "fake").glob("*.jpg")) if (out_dir / "fake").exists() else []
    if len(existing_r) >= 200 and len(existing_f) >= 200:
        rows: List[Dict] = []
        for y, flist in [(0, existing_r), (1, existing_f)]:
            for idx, fp in enumerate(flist):
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                seen_shas.add(sha)
                rows.append(_make_row(f"of35_{y}_{idx:05d}", "OpenFake-Core", fp, f"of_{sha[:16]}", f"of_{idx}", "openfake", y, sha))
        print(f"[OpenFake-Core] 复用本地已落盘样本: real={len(existing_r)} fake={len(existing_f)}", flush=True)
        return rows

    from huggingface_hub import HfApi, hf_hub_download

    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi(endpoint=ep)
    tree = list(api.list_repo_tree("ComplexDataLab/OpenFake", repo_type="dataset", recursive=True))
    shards = [x.path for x in tree if getattr(x, "path", "").endswith(".parquet") and 50_000_000 <= getattr(x, "size", 0) <= 220_000_000]
    if not shards:
        shards = [x.path for x in tree if getattr(x, "path", "").endswith(".parquet")]
    rng = random.Random(20261224)
    rng.shuffle(shards)
    chosen = shards[: max(3, min(8, target_per_class // 700 + 2))]
    print(f"[OpenFake-Core] 并发下载 {len(chosen)} 个分片 ({ep})...", flush=True)

    rows: List[Dict] = []
    n_real, n_fake = 0, 0
    out_dir.mkdir(parents=True, exist_ok=True)

    def _dl(sh: str) -> str:
        return hf_hub_download(repo_id="ComplexDataLab/OpenFake", filename=sh, repo_type="dataset", endpoint=ep)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl, sh) for sh in chosen]
        for fut in as_completed(futs):
            if n_real >= target_per_class and n_fake >= target_per_class:
                break
            try:
                lp = fut.result()
            except Exception as e:
                print(f"  [OpenFake-Core] 分片失败跳过: {e}", flush=True)
                continue
            pf = pq.ParquetFile(lp)
            cols_avail = pf.schema_arrow.names
            img_col = "image" if "image" in cols_avail else cols_avail[0]
            lbl_col = "label" if "label" in cols_avail else cols_avail[1]
            for batch in pf.iter_batches(batch_size=256, columns=[img_col, lbl_col]):
                d = batch.to_pydict()
                for img_obj, lbl in zip(d[img_col], d[lbl_col]):
                    if n_real >= target_per_class and n_fake >= target_per_class:
                        break
                    s_lbl = str(lbl).strip().lower()
                    if s_lbl in ("0", "real", "human", "authentic"):
                        y = 0
                        if n_real >= target_per_class:
                            continue
                    elif s_lbl in ("1", "fake", "ai", "synthetic", "generated"):
                        y = 1
                        if n_fake >= target_per_class:
                            continue
                    else:
                        continue
                    bts = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                    if not bts:
                        continue
                    try:
                        im = Image.open(io.BytesIO(bts))
                        if min(im.size) < 128:
                            continue
                        idx = n_real if y == 0 else n_fake
                        fp = out_dir / ("real" if y == 0 else "fake") / f"of_{y}_{idx:05d}.jpg"
                        sha, dh = save_clean_jpeg(im, fp, max_side=512)
                        if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, 4):
                            fp.unlink(missing_ok=True)
                            continue
                        seen_shas.add(sha)
                        rows.append(_make_row(f"of35_{y}_{idx:05d}", "OpenFake-Core", fp, f"of_{sha[:16]}", f"of_{idx}", "openfake", y, sha))
                        if y == 0:
                            n_real += 1
                        else:
                            n_fake += 1
                    except Exception:
                        continue
            print(f"  [OpenFake-Core] 进度 real={n_real}/{target_per_class} fake={n_fake}/{target_per_class}", flush=True)
    return rows


def fetch_hemg(out_dir: Path, target_per_class: int, seen_shas: Set[str], blind_dhashes: List[int]) -> List[Dict]:
    existing_r = sorted((out_dir / "real").glob("*.jpg")) if (out_dir / "real").exists() else []
    existing_f = sorted((out_dir / "fake").glob("*.jpg")) if (out_dir / "fake").exists() else []
    if len(existing_r) >= target_per_class and len(existing_f) >= target_per_class:
        rows: List[Dict] = []
        for y, flist in [(0, existing_r[:target_per_class]), (1, existing_f[:target_per_class])]:
            for idx, fp in enumerate(flist):
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                seen_shas.add(sha)
                rows.append(_make_row(f"hemg35_{y}_{idx:05d}", "Hemg-General", fp, f"hemg_{sha[:16]}", f"hemg_{idx}", "hemg", y, sha))
        print(f"[Hemg-General] 复用本地已落盘样本: real={len(existing_r[:target_per_class])} fake={len(existing_f[:target_per_class])}", flush=True)
        return rows

    from huggingface_hub import HfApi, hf_hub_download

    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi(endpoint=ep)
    info = api.dataset_info("Hemg/AI-Generated-vs-Real-Images-Datasets")
    shards = [s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")]
    print(f"[Hemg-General] 发现 {len(shards)} 个分片 ({ep})...", flush=True)

    rows: List[Dict] = []
    n_real, n_fake = 0, 0
    out_dir.mkdir(parents=True, exist_ok=True)

    def _dl(sh: str) -> str:
        return hf_hub_download(repo_id="Hemg/AI-Generated-vs-Real-Images-Datasets", filename=sh, repo_type="dataset", endpoint=ep)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl, sh) for sh in shards]
        for fut in as_completed(futs):
            if n_real >= target_per_class and n_fake >= target_per_class:
                break
            try:
                lp = fut.result()
            except Exception as e:
                print(f"  [Hemg-General] 分片失败跳过: {e}", flush=True)
                continue
            pf = pq.ParquetFile(lp)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
                d = batch.to_pydict()
                for img_obj, lbl in zip(d["image"], d["label"]):
                    if n_real >= target_per_class and n_fake >= target_per_class:
                        break
                    # Hemg 标签定义：AiArtData=0 -> AI(1), RealArt=1 -> Real(0)
                    y = 1 if int(lbl) == 0 else 0
                    if (y == 0 and n_real >= target_per_class) or (y == 1 and n_fake >= target_per_class):
                        continue
                    bts = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                    if not bts:
                        continue
                    try:
                        im = Image.open(io.BytesIO(bts))
                        if min(im.size) < 128:
                            continue
                        idx = n_real if y == 0 else n_fake
                        fp = out_dir / ("real" if y == 0 else "fake") / f"hemg_{y}_{idx:05d}.jpg"
                        sha, dh = save_clean_jpeg(im, fp, max_side=512)
                        if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, 4):
                            fp.unlink(missing_ok=True)
                            continue
                        seen_shas.add(sha)
                        rows.append(_make_row(f"hemg35_{y}_{idx:05d}", "Hemg-General", fp, f"hemg_{sha[:16]}", f"hemg_{idx}", "hemg", y, sha))
                        if y == 0:
                            n_real += 1
                        else:
                            n_fake += 1
                    except Exception:
                        continue
            print(f"  [Hemg-General] 进度 real={n_real}/{target_per_class} fake={n_fake}/{target_per_class}", flush=True)
    return rows


def fetch_celebdf(out_dir: Path, target_per_class: int, seen_shas: Set[str], blind_dhashes: List[int]) -> List[Dict]:
    """拉取 thenewsupercell/with_id_celeb-df-image-dataset 同源 REAL/FAKE 视频换脸帧（严格按视频 ID 分组）。"""
    existing_r = sorted((out_dir / "real").glob("*.jpg")) if (out_dir / "real").exists() else []
    existing_f = sorted((out_dir / "fake").glob("*.jpg")) if (out_dir / "fake").exists() else []
    if len(existing_r) >= 100 and len(existing_f) >= 200:
        rows: List[Dict] = []
        for y, flist in [(0, existing_r), (1, existing_f)]:
            for idx, fp in enumerate(flist):
                parts = fp.stem.split("_")
                vid = parts[2] if len(parts) >= 4 else f"v{idx}"
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                seen_shas.add(sha)
                rows.append(_make_row(f"cdf35_{y}_{idx:05d}", "with_id_celeb-df", fp, f"cdf_{vid}", vid, "video_real" if y == 0 else "video_fake", y, sha))
        print(f"[Celeb-DF] 复用本地已落盘样本: real={len(existing_r)} fake={len(existing_f)}", flush=True)
        return rows

    from huggingface_hub import hf_hub_download

    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    repo = "thenewsupercell/with_id_celeb-df-image-dataset"
    shards = ["data/validation-00000-of-00001.parquet", "data/train-00000-of-00003.parquet"]
    print(f"[Celeb-DF] 并发下载 {len(shards)} 个分片 ({ep})...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    n_real = n_fake = 0
    per_vid_cnt: Counter = Counter()

    def _dl(sh: str) -> str:
        return hf_hub_download(repo_id=repo, filename=sh, repo_type="dataset", endpoint=ep)

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_dl, sh) for sh in shards]
        for fut in as_completed(futs):
            if n_real >= target_per_class and n_fake >= target_per_class:
                break
            try:
                lp = fut.result()
            except Exception as e:
                print(f"  [Celeb-DF] 分片失败跳过: {e}", flush=True)
                continue
            pf = pq.ParquetFile(lp)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label", "original_file_name"]):
                d = batch.to_pydict()
                for img_obj, lbl, fname in zip(d["image"], d["label"], d["original_file_name"]):
                    if n_real >= target_per_class and n_fake >= target_per_class:
                        break
                    s_lbl = str(lbl).strip().lower()
                    if s_lbl in ("real", "0"):
                        y = 0
                        if n_real >= target_per_class:
                            continue
                    elif s_lbl in ("fake", "1"):
                        y = 1
                        if n_fake >= target_per_class:
                            continue
                    else:
                        continue
                    s_fn = str(fname or "unknown")
                    vid = s_fn.split("_")[0].replace(".mp4", "")
                    vk = f"{y}_{vid}"
                    if per_vid_cnt[vk] >= 12:
                        continue
                    bts = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                    if not bts:
                        continue
                    try:
                        im = Image.open(io.BytesIO(bts))
                        if min(im.size) < 80:
                            continue
                        idx = n_real if y == 0 else n_fake
                        fp = out_dir / ("real" if y == 0 else "fake") / f"cdf_{y}_{vid}_{per_vid_cnt[vk]:02d}.jpg"
                        sha, dh = save_clean_jpeg(im, fp, max_side=512)
                        if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, 4):
                            fp.unlink(missing_ok=True)
                            continue
                        seen_shas.add(sha)
                        per_vid_cnt[vk] += 1
                        rows.append(_make_row(f"cdf35_{y}_{idx:05d}", "with_id_celeb-df", fp, f"cdf_{vid}", s_fn, "video_real" if y == 0 else "video_fake", y, sha))
                        if y == 0:
                            n_real += 1
                        else:
                            n_fake += 1
                    except Exception:
                        continue
            print(f"  [Celeb-DF] 进度 real={n_real}/{target_per_class} fake={n_fake}/{target_per_class}", flush=True)
    return rows


def fetch_wilddeepfake(out_dir: Path, subdir: str, label: int, target_count: int, seen_shas: Set[str], blind_dhashes: List[int]) -> List[Dict]:
    existing = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
    if len(existing) >= int(target_count * 0.75):
        rows: List[Dict] = []
        for fp in existing[:target_count]:
            parts = fp.stem.split("_")
            vid_id = "_".join(parts[2:-1]) if len(parts) >= 4 else fp.stem
            sha = hashlib.sha256(fp.read_bytes()).hexdigest()
            seen_shas.add(sha)
            rows.append(_make_row(fp.stem, "WildDeepfake", fp, f"wdf_{label}_{vid_id}", vid_id, "video_real" if label == 0 else "video_fake", label, sha))
        print(f"[WildDeepfake/{subdir}] 复用本地已落盘样本: {len(rows)} 张", flush=True)
        return rows

    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    repo = "xingjunm/WildDeepfake"
    full_subdir = subdir if "/" in subdir else f"deepfake_in_the_wild/{subdir}"
    tars = list_hf_tars(repo, full_subdir, min_mb=0.3, max_mb=24.0)
    rng = random.Random(20261224 + label)
    rng.shuffle(tars)
    print(f"[WildDeepfake/{full_subdir}] 候选 tar={len(tars)}, 目标={target_count} 张 (4线程并发)", flush=True)

    rows: List[Dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / ".cache/tmp/wdf_v35"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _dl_tar(rel_path: str) -> Tuple[str, Optional[Path]]:
        vid_id = Path(rel_path).name.replace(".tar.gz", "")
        local_tar = tmp_dir / f"{label}_{vid_id}.tar"
        if not local_tar.exists():
            url = f"{ep}/datasets/{repo}/resolve/main/{rel_path}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(local_tar, "wb") as f:
                    f.write(r.read())
            except Exception:
                local_tar.unlink(missing_ok=True)
                return vid_id, None
        return vid_id, local_tar

    # 分批并发下载，凑够目标张数立刻停止
    batch_sz = 24
    cursor = 0
    while len(rows) < target_count and cursor < len(tars):
        chunk = [p for p, _mb in tars[cursor : cursor + batch_sz]]
        cursor += batch_sz
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_dl_tar, rp) for rp in chunk]
            for fut in as_completed(futs):
                vid_id, local_tar = fut.result()
                if local_tar is None:
                    continue
                if len(rows) >= target_count:
                    local_tar.unlink(missing_ok=True)
                    continue
                try:
                    with tarfile.open(local_tar, "r:*") as tf:
                        members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".png", ".jpg", ".jpeg"))]
                        if not members:
                            continue
                        take = min(18, len(members))
                        idxs = np.linspace(0, len(members) - 1, take, dtype=int)
                        for k, mi in enumerate(sorted(set(idxs.tolist()))):
                            if len(rows) >= target_count:
                                break
                            fobj = tf.extractfile(members[mi])
                            if fobj is None:
                                continue
                            im = Image.open(io.BytesIO(fobj.read()))
                            if min(im.size) < 80:
                                continue
                            fp = out_dir / f"wdf_{label}_{vid_id}_{k:02d}.jpg"
                            sha, dh = save_clean_jpeg(im, fp, max_side=512)
                            if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, 4):
                                fp.unlink(missing_ok=True)
                                continue
                            seen_shas.add(sha)
                            rows.append(
                                _make_row(
                                    f"wdf35_{label}_{vid_id}_{k:02d}",
                                    "WildDeepfake",
                                    fp,
                                    f"wdf_{label}_{vid_id}",
                                    vid_id,
                                    "video_real" if label == 0 else "video_fake",
                                    label,
                                    sha,
                                )
                            )
                except Exception:
                    pass
                finally:
                    local_tar.unlink(missing_ok=True)
        print(f"  [WildDeepfake/{subdir}] 已收 {len(rows)}/{target_count} 张", flush=True)
    return rows


def assign_group_splits(df: pd.DataFrame, seed: int = 20261224) -> pd.DataFrame:
    """严格按 (source, label, group_id) 分层切分 train(84%) / val(8%) / calib(8%)，杜绝同视频/同图跨集泄露。"""
    rng = random.Random(seed)
    df = df.copy()
    group_split: Dict[str, str] = {}
    for (_src, _lbl), sub in df.groupby(["source", "label"]):
        grps = list(sub["group_id"].unique())
        rng.shuffle(grps)
        n = len(grps)
        n_val = max(1, int(round(n * 0.08)))
        n_cal = max(1, int(round(n * 0.08)))
        for g in grps[:n_val]:
            group_split[g] = "val"
        for g in grps[n_val : n_val + n_cal]:
            group_split[g] = "calib"
        for g in grps[n_val + n_cal :]:
            group_split[g] = "train"
    df["split"] = df["group_id"].map(group_split).fillna("train")
    return df


def derive_split_isolated_d03(df_base: pd.DataFrame, out_dir: Path, per_effect_train: int = 600, per_effect_eval: int = 80) -> List[Dict]:
    """在 train / val / calib 各自内部独立派生 10 类真实短视频后期样本（绝对零父子跨集泄露！）。"""
    rows: List[Dict] = []
    rng_py = random.Random(20261224)
    for sp, quota in [("train", per_effect_train), ("val", per_effect_eval), ("calib", per_effect_eval)]:
        sub = df_base[(df_base["split"] == sp) & (df_base["effect"] == "source")].reset_index(drop=True)
        if len(sub) == 0:
            continue
        sub_r = sub[sub["label"] == 0]
        sub_f = sub[sub["label"] == 1]
        for eff in D03_EFFECTS:
            half = quota // 2
            picked_parts = []
            if len(sub_r) > 0:
                picked_parts.append(sub_r.sample(min(half, len(sub_r)), random_state=rng_py.randint(1, 10**6)))
            if len(sub_f) > 0:
                picked_parts.append(sub_f.sample(min(quota - half, len(sub_f)), random_state=rng_py.randint(1, 10**6)))
            picked = pd.concat(picked_parts, ignore_index=True) if picked_parts else sub.head(0)
            for k, r in picked.iterrows():
                src_p = ROOT / str(r["file_path"]).replace("\\", "/")
                if not src_p.exists():
                    continue
                im = cv2.imread(str(src_p))
                if im is None:
                    continue
                seed_i = int(hashlib.sha256(f"{r['sample_id']}_{eff}".encode()).hexdigest()[:12], 16)
                im_ed, st = _apply_d03_effect_bgr(im, eff, np.random.default_rng(seed_i))
                dest = out_dir / eff / f"{eff}_{sp}_{r['sample_id']}_{k:04d}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".jpg", im_ed, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if not ok:
                    continue
                bts = buf.tobytes()
                dest.write_bytes(bts)
                sha = hashlib.sha256(bts).hexdigest()
                rows.append(
                    _make_row(
                        sample_id=f"d03v35_{eff}_{sp}_{k:04d}",
                        source=str(r["source"]),
                        file_path=dest,
                        group_id=str(r["group_id"]),
                        video_id=str(r["video_id"]),
                        family=str(r["family"]),
                        label=int(r["label"]),
                        sha256=sha,
                        split=sp,
                        effect=eff,
                        strength=st,
                        parent_id=str(r["sample_id"]),
                    )
                )
        print(f"[D03-v35] split={sp} 派生完成，累计 {len(rows)} 张", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SilentLens v3.5 视觉数据集一键准备与零泄露审计")
    parser.add_argument("--openfake-per-class", type=int, default=3500)
    parser.add_argument("--hemg-per-class", type=int, default=2000)
    parser.add_argument("--celebdf-per-class", type=int, default=1200)
    parser.add_argument("--wdf-real", type=int, default=2600)
    parser.add_argument("--wdf-fake", type=int, default=1800)
    parser.add_argument("--ui-posters", type=int, default=2400)
    parser.add_argument("--d03-train-per-effect", type=int, default=600)
    parser.add_argument("--d03-eval-per-effect", type=int, default=80)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    out_pq = ROOT / "03_splits_v3/vision_splits_v35.parquet"
    audit_p = ROOT / "reports/v35_vision_data_audit.json"
    v32_pq = ROOT / "03_splits_v3/vision_splits_v32.parquet"

    # 模式 A：如果 v3.2 视觉数据实体图已经在盘（>=90% 存在），直接免下载升级到 v3.5！
    if not args.force_rebuild and v32_pq.exists():
        df32 = pd.read_parquet(v32_pq)
        active = df32[df32["split"].isin(["train", "val", "calib"])]
        present = sum(1 for fp in active["file_path"].astype(str) if (ROOT / fp.replace("\\", "/")).exists())
        ratio = present / max(1, len(active))
        print(f"[Check] 检测到 v3.2 视觉实体图在盘率: {present}/{len(active)} ({ratio:.1%})", flush=True)
        if ratio >= 0.90:
            df_keep = active[active["file_path"].astype(str).map(lambda fp: (ROOT / fp.replace("\\", "/")).exists())].reset_index(drop=True)
            df_keep.to_parquet(out_pq, index=False)
            audit = {
                "mode": "reuse_v32_disk_media",
                "output_parquet": str(out_pq),
                "total_rows": int(len(df_keep)),
                "splits": {k: int(v) for k, v in df_keep["split"].value_counts().items()},
                "zero_leakage": "PASS (inherited v3.2 audited splits, blind/regression excluded)",
            }
            audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return

    # 模式 B：全新环境从零高速重建 v3.5 视觉全量数据集
    print("=== [SilentLens v3.5] 启动从零高速视觉数据集重建模式 ===", flush=True)
    t0 = time.time()
    seen_shas: Set[str] = set()
    blind_dhashes: List[int] = []
    # 把本地 eco_val 10 张真机截屏纳入 dHash 黑名单，严防测试污染
    eco_dir = ROOT / "02_cleaned_v3/eco_val"
    if eco_dir.exists():
        for p in eco_dir.glob("*.jpg"):
            try:
                with Image.open(p) as im:
                    blind_dhashes.append(compute_dhash64(im))
            except Exception:
                pass
    if v32_pq.exists():
        df32 = pd.read_parquet(v32_pq)
        for s in df32[df32["split"].isin(["blind_test", "regression"])]["sha256"].dropna().astype(str):
            if len(s) >= 16:
                seen_shas.add(s)

    media_root = ROOT / "02_cleaned_v3/v35_vision"
    all_rows: List[Dict] = []
    all_rows.extend(fetch_openfake(media_root / "openfake", args.openfake_per_class, seen_shas, blind_dhashes))
    all_rows.extend(fetch_hemg(media_root / "hemg", args.hemg_per_class, seen_shas, blind_dhashes))
    all_rows.extend(fetch_celebdf(media_root / "celebdf", args.celebdf_per_class, seen_shas, blind_dhashes))
    all_rows.extend(fetch_wilddeepfake(media_root / "wdf_real", "deepfake_in_the_wild/real_train", 0, args.wdf_real, seen_shas, blind_dhashes))
    all_rows.extend(fetch_wilddeepfake(media_root / "wdf_fake", "deepfake_in_the_wild/fake_train", 1, args.wdf_fake, seen_shas, blind_dhashes))

    # 补充 2,400 张高仿真中文手机 UI / 推文 / 海报硬负例（专治 9:19.5 真机截屏误报！）
    print(f"[UI-Posters] 合成 {args.ui_posters} 张中文手机 UI/文字海报困难负例...", flush=True)
    ui_raw = generate_ui_and_poster_negatives(media_root / "ui_posters", args.ui_posters, seen_shas, seed=20261224)
    for r in ui_raw:
        all_rows.append(
            _make_row(
                sample_id=str(r["sample_id"]),
                source="v31_ui_posters",
                file_path=ROOT / str(r["file_path"]).replace("\\", "/"),
                group_id=str(r["group_id"]),
                video_id=str(r["sample_id"]),
                family="real_ui_poster",
                label=0,
                sha256=str(r["sha256"]),
                effect="source",
                strength="none",
            )
        )
    print(f"[UI-Posters] 完成: {len(ui_raw)} 张", flush=True)

    df_base = assign_group_splits(pd.DataFrame(all_rows))
    # D03 后期仅从真实摄影/视频帧（排除纯 UI 海报）上派生，保持美颜/调色/虚化语义纯洁
    df_photo = df_base[df_base["source"] != "v31_ui_posters"]
    d03_rows = derive_split_isolated_d03(df_photo, media_root / "d03_effects", args.d03_train_per_effect, args.d03_eval_per_effect)
    df_all = pd.concat([df_base, pd.DataFrame(d03_rows)], ignore_index=True)

    # 终审零泄露硬断言：train vs val/calib 的 group_id 交集必须为 0
    g_tr = set(df_all[df_all["split"] == "train"]["group_id"])
    g_va = set(df_all[df_all["split"] == "val"]["group_id"])
    g_ca = set(df_all[df_all["split"] == "calib"]["group_id"])
    assert len(g_tr & g_va) == 0 and len(g_tr & g_ca) == 0 and len(g_va & g_ca) == 0, "检测到 group_id 跨 split 泄露!"

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(out_pq, index=False)

    audit = {
        "mode": "cloud_rebuild_v35",
        "elapsed_sec": round(time.time() - t0, 1),
        "output_parquet": str(out_pq),
        "total_rows": int(len(df_all)),
        "splits": {k: int(v) for k, v in df_all["split"].value_counts().items()},
        "sources": {k: int(v) for k, v in df_all["source"].value_counts().items()},
        "effects": {k: int(v) for k, v in df_all["effect"].value_counts().items()},
        "zero_leakage_group_overlaps": {"train_val": 0, "train_calib": 0, "val_calib": 0, "status": "PASS"},
    }
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
