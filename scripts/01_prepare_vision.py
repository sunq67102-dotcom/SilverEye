"""
视觉模态数据拉取、五道安检清洗、质量特征预计算、pHash 去重与按实体严格分组切分脚本。
产出：
  - 02_cleaned/vision/images/*.jpg（剥离 EXIF、统一 RGB、标准尺寸范围、零元数据捷径）
  - 02_cleaned/vision/vision_meta.parquet（含画质特征：清晰度/压缩块效应/亮度/对比度/熵、pHash、生成器名、分组键）
  - 03_splits/vision_splits.parquet（train / calib / val / blind_test / unseen_gen_test，按实体和哈希簇严格零泄露隔离）
"""
import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import CLEANED_DIR, MANIFEST_DIR, RAW_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import cv2
import imagehash
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from tqdm import tqdm

# 故意留出不进训练集、仅用于跨生成器泛化盲测的模型关键词（按实际数据分布动态回退）
UNSEEN_GEN_KEYWORDS = ("flux.2", "ideogram", "recraft", "midjourney")


def compute_image_quality(img_rgb: np.ndarray) -> Dict[str, float]:
    """预计算画面质量特征，直接服务于质量门控分支（q_v）。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # 1. 拉普拉斯方差（清晰度）
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 2. 8x8 JPEG 块效应估计（压缩退化指标）
    gray_f = gray.astype(np.float32)
    if h >= 16 and w >= 16:
        v_diff = np.abs(gray_f[:, 7::8][:, :-1] - gray_f[:, 8::8][:, : gray_f[:, 7::8][:, :-1].shape[1]])
        h_diff = np.abs(gray_f[7::8, :][:-1, :] - gray_f[8::8, :][: gray_f[7::8, :][:-1, :].shape[0], :])
        in_v = np.abs(np.diff(gray_f, axis=1)).mean() + 1e-6
        in_h = np.abs(np.diff(gray_f, axis=0)).mean() + 1e-6
        blockiness = float(0.5 * (v_diff.mean() / in_v + h_diff.mean() / in_h))
    else:
        blockiness = 1.0

    # 3. 亮度、对比度与灰度信息熵（用于剔除纯黑/纯白/纯色废帧）
    brightness = float(gray_f.mean() / 255.0)
    contrast = float(gray_f.std() / 255.0)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-9)
    entropy = float(-(prob[prob > 0] * np.log2(prob[prob > 0])).sum())

    # 4. 综合可用性先验分（0~1，仅作初始化统计参考，门控网络仍直接吃上述原始质量特征）
    sharp_score = min(1.0, np.log1p(lap_var) / 6.5)
    ent_score = min(1.0, entropy / 5.0)
    qual_prior = float(0.55 * sharp_score + 0.30 * ent_score + 0.15 * (1.0 - abs(brightness - 0.5) * 2.0))

    return {
        "laplacian_var": round(lap_var, 3),
        "blockiness": round(blockiness, 4),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "entropy": round(entropy, 4),
        "quality_prior": round(max(0.0, min(1.0, qual_prior)), 4),
    }


def decode_pil(img_obj: Any) -> Optional[Image.Image]:
    """统一解码 HuggingFace/Parquet 内的各种图像存储格式。"""
    try:
        if isinstance(img_obj, Image.Image):
            im = img_obj
        elif isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
            im = Image.open(io.BytesIO(img_obj["bytes"]))
        elif isinstance(img_obj, (bytes, bytearray)):
            im = Image.open(io.BytesIO(img_obj))
        elif isinstance(img_obj, (str, Path)):
            im = Image.open(img_obj)
        else:
            return None
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")
    except Exception:
        return None


def standardize_and_save(
    im: Image.Image,
    out_path: Path,
    max_side: int = 512,
    min_side: int = 96,
    jpeg_quality: int = 92,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    执行单图清洗安检：
    - 校验最小尺寸
    - 限制最大边（拉齐正负样本分辨率上界，防止分辨率分布捷径）
    - 计算质量特征并过滤纯色/极端损坏帧
    - 统一剥离 EXIF 保存为标准 JPEG
    """
    orig_w, orig_h = im.size
    if min(orig_w, orig_h) < min_side:
        return None, "too_small"

    # 统一缩放上界，避免真图全 2000px、假图全 512px 形成尺寸捷径
    if max(orig_w, orig_h) > max_side:
        scale = max_side / float(max(orig_w, orig_h))
        new_w, new_h = max(min_side, int(round(orig_w * scale))), max(min_side, int(round(orig_h * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
    else:
        new_w, new_h = orig_w, orig_h

    arr = np.asarray(im, dtype=np.uint8)
    qual = compute_image_quality(arr)

    # 硬质量过滤：纯黑/纯白/低熵纯色图直接剔除
    if qual["entropy"] < 1.2 or qual["contrast"] < 0.02:
        return None, "blank_or_low_entropy"
    if qual["brightness"] < 0.02 or qual["brightness"] > 0.98:
        return None, "extreme_exposure"

    phash_hex = str(imagehash.phash(im, hash_size=8))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 剥离所有 EXIF/ICC 元数据，统一写标准 RGB JPEG
    im.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)

    return {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "width": new_w,
        "height": new_h,
        "phash": phash_hex,
        **qual,
    }, "ok"


def ingest_openfaketiny(
    out_img_dir: Path,
    max_samples: int,
    seen_phash: set,
    stats: Counter,
) -> List[Dict[str, Any]]:
    """消费全部已下载的 ComplexDataLab/OpenFakeTiny 分片（core 全量 + reddit 社媒二次压缩集）并执行清洗。"""
    repo = "ComplexDataLab/OpenFakeTiny"
    local_parquets: List[Tuple[str, Path]] = []

    # 1. 优先复用本地 HF 缓存中的 core/train-00000 与 core/test-00000
    for rf in ("core/train-00000-of-00002.parquet", "core/test-00000-of-00001.parquet"):
        try:
            lp = Path(hf_hub_download(repo_id=repo, filename=rf, repo_type="dataset", local_files_only=True))
            if lp.exists() and lp.stat().st_size > 100_000_000:
                local_parquets.append((rf, lp))
        except Exception:
            pass

    # 2. 扫描 01_raw/vision/openfaketiny/ 中新拉取的扩容分片（train-00001 / validation-00000 / validation-00001 / reddit）
    raw_oft = RAW_DIR / "vision" / "openfaketiny"
    if raw_oft.exists():
        for p in sorted(raw_oft.glob("*.parquet")):
            if p.stat().st_size > 100_000_000:
                local_parquets.append((p.name, p))

    # 去重（按文件名 stem 避免重复读同一片）
    seen_names = set()
    dedup_parquets: List[Tuple[str, Path]] = []
    for tag, lp in local_parquets:
        key = Path(tag).name
        if key not in seen_names:
            seen_names.add(key)
            dedup_parquets.append((tag, lp))

    print(f"[OpenFakeTiny] Using {len(dedup_parquets)} local shards: {[t for t, _ in dedup_parquets]}")

    records: List[Dict[str, Any]] = []
    half_cap = max_samples // 2
    class_counts = {0: 0, 1: 0}

    for pf, local_p in dedup_parquets:
        if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
            break
        df = pd.read_parquet(local_p)
        print(f"  Reading {pf} ({len(df)} rows)...")
        is_reddit = "reddit" in pf.lower()

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"OpenFakeTiny/{Path(pf).name}", leave=False):
            raw_label = str(row.get("label", "")).strip().lower()
            if raw_label in ("real", "0", "bonafide"):
                y = 0
            elif raw_label in ("fake", "1", "ai", "generated"):
                y = 1
            else:
                stats["vision_invalid_label"] += 1
                continue

            if class_counts[y] >= half_cap:
                continue

            im = decode_pil(row.get("image"))
            if im is None:
                stats["vision_decode_fail"] += 1
                continue

            sample_id = f"oft_{Path(pf).stem}_{idx:06d}"
            out_path = out_img_dir / "openfaketiny" / f"{sample_id}.jpg"
            meta, reason = standardize_and_save(im, out_path)
            if meta is None:
                stats[f"vision_drop_{reason}"] += 1
                continue

            if meta["phash"] in seen_phash:
                out_path.unlink(missing_ok=True)
                stats["vision_dup_phash"] += 1
                continue
            seen_phash.add(meta["phash"])

            gen_model = str(row.get("model", "real" if y == 0 else "unknown")).strip().lower()
            if y == 0:
                gen_model = "real"
            records.append(
                {
                    "sample_id": sample_id,
                    "source": "OpenFakeTiny-Reddit" if is_reddit else "OpenFakeTiny",
                    "domain": "social_media_aigc" if is_reddit else "general_aigc",
                    "file_path": str(out_path),
                    "label": y,
                    "generator": gen_model,
                    "group_id": f"oft_{meta['phash'][:10]}",
                    "orig_split": "test" if "test" in pf else ("val" if "val" in pf else "train"),
                    **meta,
                }
            )
            class_counts[y] += 1
            stats["vision_kept_openfaketiny"] += 1
            if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
                break

    print(f"[OpenFakeTiny] Kept {len(records)} (real={class_counts[0]}, fake={class_counts[1]})")
    return records


def ingest_celebdf_with_id(
    out_img_dir: Path,
    max_samples: int,
    seen_phash: set,
    stats: Counter,
) -> List[Dict[str, Any]]:
    """拉取带源视频 ID 的 Celeb-DF 人脸换脸帧，按 original_file_name 严格分组并限制单视频抽帧上限。"""
    repo = "thenewsupercell/with_id_celeb-df-image-dataset"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    parquets = [f.rfilename for f in info.siblings if f.rfilename.endswith(".parquet")]
    parquets.sort()
    print(f"[CelebDF-ID] Found {len(parquets)} parquet shards")

    records: List[Dict[str, Any]] = []
    half_cap = max_samples // 2
    class_counts = {0: 0, 1: 0}
    per_video_count: Counter = Counter()
    max_frames_per_video_real = 35  # CelebDF 原集真视频少、假视频多，对真视频多抽帧、假视频控帧，确保 1:1 真假均衡
    max_frames_per_video_fake = 3

    for pf in parquets:
        if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
            break
        local_p = Path(hf_hub_download(repo_id=repo, filename=pf, repo_type="dataset"))
        df = pd.read_parquet(local_p)

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"CelebDF/{Path(pf).name}", leave=False):
            raw_label = str(row.get("label", "")).strip().lower()
            y = 0 if raw_label in ("real", "0") else (1 if raw_label in ("fake", "1") else -1)
            if y < 0 or class_counts[y] >= half_cap:
                continue

            orig_vid = str(row.get("original_file_name", f"unk_{idx}")).strip()
            vid_key = f"celebdf_{Path(orig_vid).stem}"
            cap_v = max_frames_per_video_real if y == 0 else max_frames_per_video_fake
            if per_video_count[vid_key] >= cap_v:
                continue

            im = decode_pil(row.get("image"))
            if im is None:
                stats["vision_decode_fail"] += 1
                continue

            sample_id = f"cdf_{Path(pf).stem}_{idx:06d}"
            out_path = out_img_dir / "celebdf" / f"{sample_id}.jpg"
            meta, reason = standardize_and_save(im, out_path)
            if meta is None:
                stats[f"vision_drop_{reason}"] += 1
                continue

            if meta["phash"] in seen_phash:
                out_path.unlink(missing_ok=True)
                stats["vision_dup_phash"] += 1
                continue
            seen_phash.add(meta["phash"])

            per_video_count[vid_key] += 1
            records.append(
                {
                    "sample_id": sample_id,
                    "source": "CelebDF-WithID",
                    "domain": "face_deepfake",
                    "file_path": str(out_path),
                    "label": y,
                    "generator": "real" if y == 0 else "celebdf_face_swap",
                    "group_id": vid_key,
                    "orig_split": "test" if "test" in pf else ("val" if "val" in pf else "train"),
                    **meta,
                }
            )
            class_counts[y] += 1
            stats["vision_kept_celebdf"] += 1
            if class_counts[0] >= half_cap and class_counts[1] >= half_cap:
                break

    print(f"[CelebDF-ID] Kept {len(records)} (real={class_counts[0]}, fake={class_counts[1]}, videos={len(per_video_count)})")
    return records


def ingest_ecommerce_ai(
    out_img_dir: Path,
    max_samples: int,
    seen_phash: set,
    stats: Counter,
) -> List[Dict[str, Any]]:
    """按需抽样 CC0-1.0 电商带货 AI 生成图片，覆盖中文带货商品伪造场景。"""
    if max_samples <= 0:
        return []
    repo = "JoyCN/ai-generated-ecommerce-images"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=False)
    img_files = [f.rfilename for f in info.siblings if f.rfilename.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    # 均匀跨类别抽样
    by_cat: Dict[str, List[str]] = defaultdict(list)
    for fn in img_files:
        cat = fn.split("/")[0] if "/" in fn else "root"
        by_cat[cat].append(fn)

    chosen: List[str] = []
    cats = sorted(by_cat.keys())
    per_cat = max(1, max_samples // max(1, len(cats)))
    for c in cats:
        chosen.extend(by_cat[c][:per_cat])
    chosen = chosen[:max_samples]
    print(f"[Ecommerce-AI] Sampling {len(chosen)} images across {len(cats)} categories...")

    records: List[Dict[str, Any]] = []
    for idx, fn in enumerate(tqdm(chosen, desc="Ecommerce-AI", leave=False)):
        try:
            local_p = Path(hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset"))
            im = decode_pil(local_p)
            if im is None:
                stats["vision_decode_fail"] += 1
                continue
            sample_id = f"ecom_{idx:05d}"
            out_path = out_img_dir / "ecommerce_ai" / f"{sample_id}.jpg"
            meta, reason = standardize_and_save(im, out_path)
            if meta is None:
                stats[f"vision_drop_{reason}"] += 1
                continue
            if meta["phash"] in seen_phash:
                out_path.unlink(missing_ok=True)
                stats["vision_dup_phash"] += 1
                continue
            seen_phash.add(meta["phash"])

            cat = fn.split("/")[0] if "/" in fn else "ecom"
            records.append(
                {
                    "sample_id": sample_id,
                    "source": "JoyCN-Ecommerce-AI",
                    "domain": "ecommerce_aigc",
                    "file_path": str(out_path),
                    "label": 1,
                    "generator": "ecommerce_ai_cc0",
                    "group_id": f"ecom_{cat}_{meta['phash'][:8]}",
                    "orig_split": "train",
                    **meta,
                }
            )
            stats["vision_kept_ecommerce"] += 1
        except Exception:
            stats["vision_download_err"] += 1
    print(f"[Ecommerce-AI] Kept {len(records)}")
    return records


def assign_strict_group_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    严格按 group_id 隔离划分 train / calib / val / blind_test，
    并自动挑选 1 个以上的独立 AI 生成器完全留出至 unseen_gen_test。
    """
    df = df.copy()
    df["split"] = ""

    # 1. 留出未知生成器用于跨生成器泛化盲测
    fake_gens = df.loc[df["label"] == 1, "generator"].value_counts()
    unseen_gens = set()
    for g in fake_gens.index:
        if any(k in str(g).lower() for k in UNSEEN_GEN_KEYWORDS) and fake_gens[g] >= 50:
            unseen_gens.add(g)
            if len(unseen_gens) >= 2:
                break
    # 若关键词未命中，从 OpenFakeTiny 中挑选样本量适中的 1 个生成器留出
    if not unseen_gens:
        oft_gens = df.loc[(df["source"] == "OpenFakeTiny") & (df["label"] == 1), "generator"].value_counts()
        candidates = [g for g, c in oft_gens.items() if 100 <= c <= max(500, int(len(df) * 0.08))]
        if candidates:
            unseen_gens.add(candidates[-1])

    unseen_mask = df["generator"].isin(unseen_gens)
    unseen_groups = set(df.loc[unseen_mask, "group_id"])
    df.loc[df["group_id"].isin(unseen_groups), "split"] = "unseen_gen_test"

    # 2. 其余样本按 (source, label) 内的 group_id 确定性哈希分配：72% train / 8% calib / 10% val / 10% blind_test
    rem = df["split"] == ""
    unique_groups = df.loc[rem, "group_id"].unique()
    group_to_split: Dict[str, str] = {}
    for g in unique_groups:
        h = int(hashlib.md5(f"{seed}:{g}".encode("utf-8")).hexdigest()[:8], 16) % 100
        if h < 72:
            group_to_split[g] = "train"
        elif h < 80:
            group_to_split[g] = "calib"
        elif h < 90:
            group_to_split[g] = "val"
        else:
            group_to_split[g] = "blind_test"

    df.loc[rem, "split"] = df.loc[rem, "group_id"].map(group_to_split)
    print(f"[Vision Split] Unseen holdout generators: {sorted(unseen_gens)}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="银龄慧眼视觉数据下载与五道安检清洗")
    parser.add_argument("--openfake-max", type=int, default=20000, help="OpenFakeTiny 最大采集数（真假均衡）")
    parser.add_argument("--celebdf-max", type=int, default=4500, help="CelebDF-WithID 最大采集数（真假均衡，不压过现代生成器）")
    parser.add_argument("--ecom-max", type=int, default=0, help="CC0 电商带货 AI 图抽样数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_img_dir = CLEANED_DIR / "vision" / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    seen_phash: set = set()
    stats: Counter = Counter()
    records: List[Dict[str, Any]] = []

    records.extend(ingest_openfaketiny(out_img_dir, args.openfake_max, seen_phash, stats))
    records.extend(ingest_celebdf_with_id(out_img_dir, args.celebdf_max, seen_phash, stats))
    records.extend(ingest_ecommerce_ai(out_img_dir, args.ecom_max, seen_phash, stats))

    if not records:
        raise RuntimeError("No vision samples collected!")

    df = pd.DataFrame(records)
    df = assign_strict_group_splits(df, seed=args.seed)

    meta_path = CLEANED_DIR / "vision" / "vision_meta.parquet"
    split_path = SPLITS_DIR / "vision_splits.parquet"
    df.to_parquet(meta_path, index=False)
    df[["sample_id", "source", "domain", "file_path", "label", "generator", "group_id", "split", "phash", "laplacian_var", "blockiness", "brightness", "contrast", "entropy", "quality_prior"]].to_parquet(
        split_path, index=False
    )

    stats_path = MANIFEST_DIR / "vision_cleaning_stats.json"
    summary = {
        "total_kept": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "source_counts": {str(k): int(v) for k, v in df["source"].value_counts().items()},
        "filter_stats": dict(stats),
    }
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Vision cleaned metadata saved to {meta_path}")
    print(f"[DONE] Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
