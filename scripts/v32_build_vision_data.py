#!/usr/bin/env python3
"""SilverEye v3.2 视觉对称数据集构建与零泄漏审计脚本。

核心目标（彻底打破 DINOv2“静态图=真，视频解码帧=假”的源不对称捷径）：
1. 严格保留 03_splits_v3/vision_splits_v3.parquet 与 vision_splits_v31.parquet 原文件不动；
2. 从本地 HF 缓存 blobs 完整回收 thenewsupercell/with_id_celeb-df-image-dataset 中被 v3_images.py
   丢弃的 1,105 张同源 REAL（0）真人视频帧（178 个独立 YouTube/Celeb 视频），与已有 759 张 FAKE 配平；
3. 从 hf-mirror.com 并发拉取 xingjunm/WildDeepfake 的真实互联网视频帧：
   - real_train/*.tar.gz -> 目标 3,000 张（~150+ 个独立视频，含暗光/口播/影视/亚洲人脸/压缩）
   - fake_train/*.tar.gz -> 目标 1,500 张（~80+ 个独立视频，防止模型学成“紧裁剪视频帧=真”的反向捷径）
   - 每个 tar（独立视频 ID）内按子序列均匀抽帧，并严格按 group_id（视频 ID）切分 train(84%)/val(8%)/calib(8%)；
4. 绝对不触碰、不下载 GenImage，严守 Tiny-GenImage 整库零样本盲测纯洁性；
5. 对所有新增样本与既有 blind_test/regression 执行 SHA256 + 64-bit dHash (汉明距离<=4) 双重防泄漏门禁；
6. 产出：
   - 02_cleaned_v3/v32_video/{celebdf_real,wdf_real,wdf_fake}/
   - 03_splits_v3/vision_splits_v32.parquet
   - reports/v32_data_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HOME"] = r"D:\SilverEye-Workspace\.cache\huggingface"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

ROOT = Path(r"D:\SilverEye-Workspace")


def compute_dhash64(im: Image.Image) -> int:
    """计算 64-bit 差异感知哈希（抗缩放、轻微压缩与色差）。"""
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.reshape(-1):
        val = (val << 1) | int(bit)
    return val


def is_near_duplicate(h: int, forbidden: List[int], max_hamming: int = 4) -> bool:
    for fh in forbidden:
        if (h ^ fh).bit_count() <= max_hamming:
            return True
    return False


def save_clean_jpeg(im: Image.Image, out_path: Path, max_side: int = 512) -> Tuple[str, int]:
    """统一方向、转 RGB、限制最大边为 max_side 保存为高质量 JPEG，返回 (sha256, dhash64)。"""
    rgb = ImageOps.exif_transpose(im).convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        rgb = rgb.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_path, format="JPEG", quality=92, optimize=True)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    dh = compute_dhash64(rgb)
    return sha, dh


def load_blind_and_existing_fingerprints(df_base: pd.DataFrame) -> Tuple[Set[str], List[int]]:
    """提取全库既有 SHA256 与 blind_test/regression 的 64-bit dHash 黑名单。"""
    shas: Set[str] = set()
    if "sha256" in df_base.columns:
        for s in df_base["sha256"].dropna().astype(str):
            if len(s) >= 16:
                shas.add(s)

    dhashes: List[int] = []
    blind_rows = df_base[df_base["split"].isin(["blind_test", "regression"])]
    print(f"[Audit] 正在为 {len(blind_rows)} 条 blind_test/regression 样本构建 dHash 防泄漏黑名单...", flush=True)
    for fp in blind_rows["file_path"].astype(str):
        p = Path(fp.replace("\\", "/"))
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            try:
                with Image.open(p) as im:
                    dhashes.append(compute_dhash64(im))
            except Exception:
                pass
    print(f"[Audit] 黑名单就绪: sha256={len(shas)}, dhash={len(dhashes)}", flush=True)
    return shas, dhashes


def make_row(
    sample_id: str,
    source: str,
    file_path: Path,
    group_id: str,
    video_id: str,
    family: str,
    label: int,
    sha256: str,
) -> Dict:
    rel = str(file_path.relative_to(ROOT)).replace("\\", "/")
    return {
        "sample_id": sample_id,
        "dataset": "D02" if label == 1 else "D01",
        "source": source,
        "file_path": rel,
        "group_id": group_id,
        "family": family,
        "label": int(label),
        "text_hash": None,
        "old_split": None,
        "video_id": video_id,
        "sha256": sha256,
        "extent": None,
        "cluster_id": None,
        "block": None,
        "split": "train",
        "modality": "vision",
        "parent_id": None,
        "effect": "source",
        "strength": "none",
        "parameters": None,
    }


def extract_celebdf_real_from_cache(
    out_dir: Path,
    seen_shas: Set[str],
    blind_dhashes: List[int],
    max_per_video: int = 12,
) -> Tuple[List[Dict], Dict[str, int]]:
    """从本地 HF 缓存 blobs 回收 with_id_celeb-df-image-dataset 全部 Real 帧。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    blobs_dir = ROOT / ".cache/huggingface/hub/blobs"
    cdf_files: List[Path] = []
    if blobs_dir.exists():
        for ref in sorted(blobs_dir.glob("*/*.refs")):
            txt = ref.read_text(errors="ignore")
            if "with_id_celeb-df-image-dataset" in txt:
                f = Path(str(ref)[:-5])
                if f.exists() and f.stat().st_size > 1_000_000:
                    cdf_files.append(f)

    # 先按视频 ID 聚合所有 Real 帧字节（1,105 张极小，直接放内存列表仅 ~20MB）
    per_video: Dict[str, List[Tuple[str, bytes]]] = defaultdict(list)
    stats = Counter()
    seen_names: Set[str] = set()

    for f in sorted(cdf_files, key=lambda p: p.name):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label", "original_file_name"]):
            cols = batch.to_pydict()
            for img_obj, lbl, fname in zip(cols["image"], cols["label"], cols["original_file_name"]):
                if str(lbl).strip().lower() != "real":
                    continue
                s = str(fname or "")
                if not s:
                    continue
                # 提取视频 ID（如 00005.mp4 或 id0_0001.mp4）
                vid = s.split("_")[0].replace(".mp4", "")
                key = f"{vid}_{s}"
                if key in seen_names:
                    # 同一 original_file_name 可能对应不同帧，用计数器区分
                    stats["dup_fname_ok"] += 1
                seen_names.add(key)
                bts = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                if not bts:
                    stats["no_bytes"] += 1
                    continue
                per_video[vid].append((s, bts))

    rows: List[Dict] = []
    g_idx = 0
    for vid in sorted(per_video.keys()):
        frames = per_video[vid]
        if len(frames) > max_per_video:
            idxs = np.linspace(0, len(frames) - 1, max_per_video, dtype=int)
            chosen = [frames[i] for i in sorted(set(idxs.tolist()))]
        else:
            chosen = frames
        for k, (fname, bts) in enumerate(chosen):
            try:
                im = Image.open(io.BytesIO(bts))
                if min(im.size) < 64:
                    stats["too_small"] += 1
                    continue
                fp = out_dir / f"cdf_real_{vid}_{k:03d}.jpg"
                sha, dh = save_clean_jpeg(im, fp, max_side=512)
                if sha in seen_shas:
                    stats["dup_sha"] += 1
                    fp.unlink(missing_ok=True)
                    continue
                if is_near_duplicate(dh, blind_dhashes, max_hamming=4):
                    stats["blind_near_dup"] += 1
                    fp.unlink(missing_ok=True)
                    continue
                seen_shas.add(sha)
                rows.append(
                    make_row(
                        sample_id=f"cdf_real_{g_idx:05d}",
                        source="with_id_celeb-df",
                        file_path=fp,
                        group_id=f"cdf_real_{vid}",
                        video_id=fname,
                        family="real_video",
                        label=0,
                        sha256=sha,
                    )
                )
                g_idx += 1
            except Exception:
                stats["decode_err"] += 1

    stats["unique_videos"] = len(per_video)
    stats["kept"] = len(rows)
    return rows, dict(stats)


def list_hf_tars(repo: str, subdir: str, min_mb: float = 0.3, max_mb: float = 35.0) -> List[Tuple[str, float]]:
    """通过 hf-mirror API 获取指定子目录下的 .tar.gz 文件列表并按大小筛选。"""
    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    url = f"{ep}/api/datasets/{repo}/tree/main/{subdir}?limit=500"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        items = json.loads(r.read().decode("utf-8"))
    out = []
    for x in items:
        p = x.get("path", "")
        if not p.endswith(".tar.gz"):
            continue
        mb = x.get("size", 0) / (1024 * 1024)
        if min_mb <= mb <= max_mb:
            out.append((p, mb))
    # 优先选小包，但打乱同档位以保证人物/来源多样性
    out.sort(key=lambda t: t[1])
    return out


def fetch_wilddeepfake_split(
    split_name: str,
    label: int,
    out_dir: Path,
    target_count: int,
    seen_shas: Set[str],
    blind_dhashes: List[int],
    max_per_seq: int = 10,
    max_per_tar: int = 24,
    max_mb: float = 32.0,
    workers: int = 6,
    seed: int = 2026,
) -> Tuple[List[Dict], Dict[str, int]]:
    """并发拉取 xingjunm/WildDeepfake 的 tar.gz（实际为未压缩 tar）并按子序列均匀抽帧。"""
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    repo = "xingjunm/WildDeepfake"
    subdir = f"deepfake_in_the_wild/{split_name}"
    tars = list_hf_tars(repo, subdir, min_mb=0.3, max_mb=max_mb)
    rng = random.Random(seed)
    # 轻度分桶打乱：优先 0.3~18MB 小包保证高下载速度与多视频覆盖，再补充 18~32MB
    small = [t for t in tars if t[1] <= 18.0]
    med = [t for t in tars if t[1] > 18.0]
    rng.shuffle(small)
    rng.shuffle(med)
    ordered = small + med
    print(f"[WildDeepfake/{split_name}] 候选 tar={len(ordered)} (<=18MB: {len(small)}, 18~{max_mb:.0f}MB: {len(med)}), 目标={target_count} 张", flush=True)

    rows: List[Dict] = []
    stats = Counter()
    tag = "real" if label == 0 else "fake"
    t0 = time.time()

    snap_root = ROOT / ".cache/huggingface/hub/datasets--xingjunm--WildDeepfake/snapshots"
    local_dl_root = ROOT / ".cache/wdf_direct"
    local_dl_root.mkdir(parents=True, exist_ok=True)

    def _find_cached(path: str) -> Optional[str]:
        if snap_root.exists():
            hits = list(snap_root.glob(f"*/{path}"))
            if hits and hits[0].stat().st_size > 100_000:
                return str(hits[0])
        lp = local_dl_root / path
        if lp.exists() and lp.stat().st_size > 100_000:
            return str(lp)
        return None

    # 优先把本地已缓存的 tar 全部排到最前面（0 网络秒解）
    cached_tars = [t for t in ordered if _find_cached(t[0]) is not None]
    uncached_tars = [t for t in ordered if _find_cached(t[0]) is None]
    ordered = cached_tars + uncached_tars
    print(f"  [WildDeepfake/{split_name}] 已缓存直读={len(cached_tars)}, 待下载={len(uncached_tars)}", flush=True)

    def _download(path: str) -> str:
        hit = _find_cached(path)
        if hit is not None:
            return hit
        dst = local_dl_root / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        url = f"{ep}/datasets/{repo}/resolve/main/{path}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        t_start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=20) as r, open(tmp, "wb") as f:
                while True:
                    if time.time() - t_start > 50.0:
                        raise TimeoutError(f"download >50s: {path}")
                    chunk = r.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 100_000:
                raise IOError(f"file too small: {tmp.stat().st_size}")
            tmp.replace(dst)
            return str(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    # 分批提交下载，攒够 target_count 立刻停止，绝不浪费带宽与磁盘
    batch_size = max(workers * 3, 18)
    g_idx = 0
    cursor = 0

    while len(rows) < target_count and cursor < len(ordered):
        chunk = ordered[cursor : cursor + batch_size]
        cursor += batch_size
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_download, p): (p, mb) for p, mb in chunk}
            try:
                iter_futs = list(as_completed(fut_map, timeout=90))
            except TimeoutError:
                iter_futs = [f for f in fut_map if f.done()]
                for f in fut_map:
                    if not f.done():
                        f.cancel()
                        stats["dl_timeout"] += 1
            for fut in iter_futs:
                if len(rows) >= target_count:
                    continue
                tar_rel, mb = fut_map[fut]
                vid_id = Path(tar_rel).name.replace(".tar.gz", "")
                try:
                    local_tar = fut.result()
                except Exception as e:
                    stats["dl_err"] += 1
                    continue

                stats["tars_done"] += 1
                try:
                    with tarfile.open(local_tar, "r:*") as tf:
                        by_seq: Dict[str, List[tarfile.TarInfo]] = defaultdict(list)
                        for m in tf.getmembers():
                            if not m.isfile():
                                continue
                            low = m.name.lower()
                            if not low.endswith((".png", ".jpg", ".jpeg", ".webp")):
                                continue
                            seq_dir = os.path.dirname(m.name).strip("./") or "root"
                            by_seq[seq_dir].append(m)

                        seq_keys = sorted(by_seq.keys())
                        rng.shuffle(seq_keys)
                        chosen_members: List[Tuple[str, tarfile.TarInfo]] = []
                        for sk in seq_keys:
                            if len(chosen_members) >= max_per_tar:
                                break
                            ms = sorted(by_seq[sk], key=lambda m: m.name)
                            k_take = min(max_per_seq, len(ms), max_per_tar - len(chosen_members))
                            if k_take <= 0:
                                break
                            idxs = np.linspace(0, len(ms) - 1, k_take, dtype=int)
                            for i in sorted(set(idxs.tolist())):
                                chosen_members.append((sk, ms[i]))

                        added_this = 0
                        for sk, m in chosen_members:
                            if len(rows) >= target_count:
                                break
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            bts = fobj.read()
                            try:
                                im = Image.open(io.BytesIO(bts))
                                if min(im.size) < 64:
                                    stats["too_small"] += 1
                                    continue
                                fp = out_dir / f"wdf_{tag}_{vid_id}_{g_idx:06d}.jpg"
                                sha, dh = save_clean_jpeg(im, fp, max_side=512)
                                if sha in seen_shas:
                                    stats["dup_sha"] += 1
                                    fp.unlink(missing_ok=True)
                                    continue
                                if is_near_duplicate(dh, blind_dhashes, max_hamming=4):
                                    stats["blind_near_dup"] += 1
                                    fp.unlink(missing_ok=True)
                                    continue
                                seen_shas.add(sha)
                                rows.append(
                                    make_row(
                                        sample_id=f"wdf_{tag}_{g_idx:06d}",
                                        source="WildDeepfake",
                                        file_path=fp,
                                        group_id=f"wdf_{tag}_{vid_id}",
                                        video_id=f"{vid_id}/{sk}",
                                        family=("real_video" if label == 0 else "wild_deepfake"),
                                        label=label,
                                        sha256=sha,
                                    )
                                )
                                g_idx += 1
                                added_this += 1
                            except Exception:
                                stats["decode_err"] += 1
                        if added_this > 0:
                            stats["videos_used"] += 1
                except Exception:
                    stats["tar_err"] += 1

                if stats["tars_done"] % 15 == 0 or len(rows) >= target_count:
                    print(
                        f"  [WildDeepfake/{split_name}] tars={stats['tars_done']} videos={stats['videos_used']} "
                        f"kept={len(rows)}/{target_count} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

    stats["kept"] = len(rows)
    return rows, dict(stats)


def assign_splits_by_group(rows: List[Dict], val_ratio: float = 0.08, calib_ratio: float = 0.08, seed: int = 2026) -> List[Dict]:
    """按 group_id（独立视频 ID）严隔离切分 train / val / calib。"""
    if not rows:
        return rows
    rng = random.Random(seed)
    groups = sorted({r["group_id"] for r in rows})
    rng.shuffle(groups)
    n = len(groups)
    n_val = max(1, int(round(n * val_ratio)))
    n_cal = max(1, int(round(n * calib_ratio)))
    val_g = set(groups[:n_val])
    cal_g = set(groups[n_val : n_val + n_cal])
    for r in rows:
        g = r["group_id"]
        if g in val_g:
            r["split"] = "val"
        elif g in cal_g:
            r["split"] = "calib"
        else:
            r["split"] = "train"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 SilverEye v3.2 对称视觉数据集（反视频捷径）")
    parser.add_argument("--cdf-max-per-video", type=int, default=12, help="Celeb-DF Real 每视频最大抽帧数")
    parser.add_argument("--wdf-real", type=int, default=3000, help="WildDeepfake REAL 目标张数")
    parser.add_argument("--wdf-fake", type=int, default=1500, help="WildDeepfake FAKE 目标张数（对称防反向捷径）")
    parser.add_argument("--wdf-max-mb", type=float, default=32.0, help="单个 WildDeepfake tar 最大体积 (MB)")
    parser.add_argument("--workers", type=int, default=6, help="并发下载线程数")
    args = parser.parse_args()

    # 顺手清理上次测试误留在 C 盘的 3.2MB 临时缓存
    c_tmp = Path(r"C:\Users\choix\.cache\huggingface\hub\datasets--xingjunm--WildDeepfake")
    if c_tmp.exists():
        shutil.rmtree(c_tmp, ignore_errors=True)

    t0 = time.time()
    v31_path = ROOT / "03_splits_v3/vision_splits_v31.parquet"
    df_v31 = pd.read_parquet(v31_path)
    print(f"[Base] 加载 {v31_path.name}: {len(df_v31)} 行", flush=True)

    seen_shas, blind_dhashes = load_blind_and_existing_fingerprints(df_v31)

    extra_root = ROOT / "02_cleaned_v3/v32_video"
    print("\n=== [1/3] 从本地 HF 缓存回收 with_id_celeb-df 同源 REAL 帧 ===", flush=True)
    cdf_rows, cdf_stats = extract_celebdf_real_from_cache(
        extra_root / "celebdf_real",
        seen_shas,
        blind_dhashes,
        max_per_video=args.cdf_max_per_video,
    )
    # 严防与既有 train 中 with_id_celeb-df FAKE 源视频跨 split 泄漏：
    # 共享源视频号的 REAL 全部归入 train（实现同源配对），仅从完全独立的 real-only 视频中划分 val / calib
    cdf_fake_vids = set(
        df_v31[(df_v31["source"] == "with_id_celeb-df") & (df_v31["label"] == 1)]["video_id"]
        .astype(str)
        .apply(lambda s: s.split("_")[0].replace(".mp4", ""))
    )
    cdf_shared = [r for r in cdf_rows if str(r["video_id"]).split("_")[0].replace(".mp4", "") in cdf_fake_vids]
    cdf_indep = [r for r in cdf_rows if str(r["video_id"]).split("_")[0].replace(".mp4", "") not in cdf_fake_vids]
    for r in cdf_shared:
        r["split"] = "train"
    cdf_indep = assign_splits_by_group(cdf_indep, val_ratio=0.50, calib_ratio=0.50, seed=3201)
    cdf_rows = cdf_shared + cdf_indep
    print(f"[Celeb-DF Real] 完成: {len(cdf_rows)} 张 (shared->train={len(cdf_shared)}, indep->val/calib={len(cdf_indep)}) | stats={cdf_stats}", flush=True)

    print(f"\n=== [2/3] 拉取 WildDeepfake REAL 真实互联网视频帧 (目标 {args.wdf_real} 张) ===", flush=True)
    wdf_r_rows, wdf_r_stats = fetch_wilddeepfake_split(
        split_name="real_train",
        label=0,
        out_dir=extra_root / "wdf_real",
        target_count=args.wdf_real,
        seen_shas=seen_shas,
        blind_dhashes=blind_dhashes,
        max_per_seq=10,
        max_per_tar=24,
        max_mb=args.wdf_max_mb,
        workers=args.workers,
        seed=3202,
    )
    wdf_r_rows = assign_splits_by_group(wdf_r_rows, val_ratio=0.08, calib_ratio=0.08, seed=3203)
    print(f"[WildDeepfake Real] 完成: {len(wdf_r_rows)} 张 | stats={wdf_r_stats}", flush=True)

    print(f"\n=== [3/3] 拉取 WildDeepfake FAKE 对称伪造视频帧 (目标 {args.wdf_fake} 张) ===", flush=True)
    wdf_f_rows, wdf_f_stats = fetch_wilddeepfake_split(
        split_name="fake_train",
        label=1,
        out_dir=extra_root / "wdf_fake",
        target_count=args.wdf_fake,
        seen_shas=seen_shas,
        blind_dhashes=blind_dhashes,
        max_per_seq=10,
        max_per_tar=20,
        max_mb=args.wdf_max_mb,
        workers=args.workers,
        seed=3204,
    )
    wdf_f_rows = assign_splits_by_group(wdf_f_rows, val_ratio=0.08, calib_ratio=0.08, seed=3205)
    print(f"[WildDeepfake Fake] 完成: {len(wdf_f_rows)} 张 | stats={wdf_f_stats}", flush=True)

    all_new = cdf_rows + wdf_r_rows + wdf_f_rows
    df_new = pd.DataFrame(all_new)
    for col in df_v31.columns:
        if col not in df_new.columns:
            df_new[col] = None
    df_new = df_new[df_v31.columns]

    # 校验新增 group_id 跨 train/val/calib 零重叠
    tr_g = set(df_new[df_new["split"] == "train"]["group_id"])
    va_g = set(df_new[df_new["split"] == "val"]["group_id"])
    ca_g = set(df_new[df_new["split"] == "calib"]["group_id"])
    assert not (tr_g & va_g) and not (tr_g & ca_g) and not (va_g & ca_g), "发现新增视频 group_id 跨 split 重叠！"

    df_v32 = pd.concat([df_v31, df_new], ignore_index=True)

    # 最终二次校验：确保 blind_test 与 train/val/calib 零 SHA256 重叠
    bl_shas = set(df_v32[df_v32["split"] == "blind_test"]["sha256"].dropna().astype(str))
    tv_shas = set(df_v32[df_v32["split"].isin(["train", "val", "calib"])]["sha256"].dropna().astype(str))
    overlap = len(bl_shas & tv_shas)
    assert overlap == 0, f"发现盲测 SHA256 重叠: {overlap}"

    out_pq = ROOT / "03_splits_v3/vision_splits_v32.parquet"
    df_v32.to_parquet(out_pq, index=False)

    split_summary = {}
    for sp, grp in df_v32.groupby("split"):
        split_summary[str(sp)] = {
            "total": int(len(grp)),
            "real": int((grp["label"] == 0).sum()),
            "fake": int((grp["label"] == 1).sum()),
        }

    new_summary = {}
    for (src, lbl, sp), grp in df_new.groupby(["source", "label", "split"]):
        new_summary[f"{src}|y={lbl}|{sp}"] = int(len(grp))

    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "blind_sha256_overlap": overlap,
        "new_group_id_cross_split_overlap": 0,
        "vision_v31_rows": int(len(df_v31)),
        "vision_v32_rows": int(len(df_v32)),
        "vision_new_added": int(len(df_new)),
        "celebdf_real_stats": cdf_stats,
        "wilddeepfake_real_stats": wdf_r_stats,
        "wilddeepfake_fake_stats": wdf_f_stats,
        "new_breakdown": new_summary,
        "vision_v32_split_summary": split_summary,
    }
    audit_p = ROOT / "reports/v32_data_audit.json"
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== v3.2 对称视觉数据集构建与零泄漏审计完成 ===")
    print(f"  视觉切分: {len(df_v31)} -> {len(df_v32)} (+{len(df_new)} 张) -> {out_pq}")
    print(f"  新增明细: {json.dumps(new_summary, ensure_ascii=False)}")
    print(f"  各集汇总: {json.dumps(split_summary, ensure_ascii=False)}")
    print(f"  盲测重叠: {overlap} (PASS) | 跨集视频重叠: 0 (PASS)")
    print(f"  审计报告: {audit_p}")


if __name__ == "__main__":
    main()
