"""
中文文本三任务数据拉取、清洗、去重与按实体严格切分脚本：
  1. 独立场景分类（scene_label: 0=新闻, 1=带货/商品, 2=医疗, 3=金融, 4=娱乐）
  2. AI 文本识别（ai_text_label: 0=人类, 1=AI生成，严格过滤 <15 字的过短句，遵守证据不足边界）
  3. 诈骗与误导风险线索（risk_label: 0=正常, 1=可疑诈骗/误导/垃圾营销话术）
所有任务统一产出至 02_cleaned/text/text_meta.parquet 与 03_splits/text_splits.parquet，
带 task_type 与缺失标签掩码（-1 表示该样本无该任务标注，训练时自动掩码跳过）。
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(r"D:\SilverEye-Workspace\src")))
from silvereye.env_config import CLEANED_DIR, MANIFEST_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm

SCENE_MAP = {
    "news": 0,      # 新闻
    "commerce": 1,  # 带货/商品消费
    "medical": 2,   # 医疗健康
    "finance": 3,   # 金融财经
    "entertain": 4, # 娱乐生活
}

# 去除平台固定水印/模板，防止模型靠模板偷懒
WATERMARK_RE = re.compile(
    r"(https?://\S+|www\.\S+|@\S+|#\S+#|抖音号[:：]\s*\S+|快手号[:：]\s*\S+|微信号?[:：]\s*\S+|点击左下角|关注点赞不迷路|<[^>]+>)",
    re.IGNORECASE,
)
WS_RE = re.compile(r"\s+")
ZH_RE = re.compile(r"[\u4e00-\u9fff]")


def clean_zh_text(text: str, max_chars: int = 360) -> str:
    """清洗网页标签、平台固定模板与异常空白，并截断至短视频口播/字幕长度范围。"""
    if not isinstance(text, str):
        return ""
    t = WATERMARK_RE.sub(" ", text)
    t = t.replace("\u3000", " ").replace("\r", " ").replace("\n", " ")
    t = WS_RE.sub(" ", t).strip()
    if len(t) > max_chars:
        # 尽量在句末标点截断
        cut = t[:max_chars]
        for p in ("。", "！", "？", "；", "，"):
            idx = cut.rfind(p)
            if idx >= max_chars // 2:
                cut = cut[: idx + 1]
                break
        t = cut
    return t


def zh_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(ZH_RE.findall(text)) / max(1, len(text))


def norm_text_hash(text: str) -> str:
    norm = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9]", "", text.lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:16]


def make_record(
    sample_id: str,
    source: str,
    text: str,
    group_id: str,
    scene_label: int = -1,
    ai_text_label: int = -1,
    risk_label: int = -1,
    channel: str = "asr_or_ocr",
) -> Dict[str, Any]:
    return {
        "sample_id": sample_id,
        "source": source,
        "text": text,
        "char_len": len(text),
        "zh_ratio": round(zh_ratio(text), 4),
        "text_hash": norm_text_hash(text),
        "group_id": group_id,
        "channel": channel,
        "scene_label": scene_label,
        "ai_text_label": ai_text_label,
        "risk_label": risk_label,
    }


def ingest_hc3_chinese(max_per_class: int, seen_hash: set, stats: Counter) -> List[Dict[str, Any]]:
    """拉取 Hello-SimpleAI/HC3-Chinese (cc-by-sa-4.0)，构建 AI 文本检测与部分医疗/金融场景监督。"""
    local_p = Path(hf_hub_download(repo_id="Hello-SimpleAI/HC3-Chinese", filename="all.jsonl", repo_type="dataset"))
    records: List[Dict[str, Any]] = []
    counts = {0: 0, 1: 0}

    with local_p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if counts[0] >= max_per_class and counts[1] >= max_per_class:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            src_sub = str(obj.get("source", "")).lower()
            scene_lbl = -1
            if "medicine" in src_sub or "med" in src_sub:
                scene_lbl = SCENE_MAP["medical"]
            elif "finance" in src_sub:
                scene_lbl = SCENE_MAP["finance"]

            grp = f"hc3_q_{idx:06d}"  # 同一问题的真/AI回答归同一 group，防止跨集问答泄露
            for y, key in ((0, "human_answers"), (1, "chatgpt_answers")):
                if counts[y] >= max_per_class:
                    continue
                ans_list = obj.get(key) or []
                if not ans_list:
                    continue
                t = clean_zh_text(str(ans_list[0]))
                # 严格遵守边界：AI 文本检测要求至少 20 字且中文占比 >= 0.45
                if len(t) < 20 or zh_ratio(t) < 0.45:
                    stats["text_drop_short_or_nonzh"] += 1
                    continue
                th = norm_text_hash(t)
                if th in seen_hash:
                    stats["text_dup"] += 1
                    continue
                seen_hash.add(th)
                records.append(
                    make_record(
                        sample_id=f"hc3_{y}_{idx:06d}",
                        source="HC3-Chinese",
                        text=t,
                        group_id=grp,
                        scene_label=scene_lbl,
                        ai_text_label=y,
                        risk_label=-1,
                    )
                )
                counts[y] += 1
                stats["text_kept_hc3"] += 1

    print(f"[HC3-Chinese] Kept {len(records)} (human={counts[0]}, ai={counts[1]})")
    return records


def ingest_thucnews(max_per_scene: int, seen_hash: set, stats: Counter) -> List[Dict[str, Any]]:
    """按分类精准拉取 Tongjilibo/THUCNews (apache-2.0)，覆盖新闻、金融、娱乐场景。"""
    file_to_scene = [
        ("时政.jsonl", SCENE_MAP["news"], "news"),
        ("社会.jsonl", SCENE_MAP["news"], "news"),
        ("财经.jsonl", SCENE_MAP["finance"], "finance"),
        ("娱乐.jsonl", SCENE_MAP["entertain"], "entertain"),
        ("时尚.jsonl", SCENE_MAP["commerce"], "commerce"),
        ("家居.jsonl", SCENE_MAP["commerce"], "commerce"),
    ]
    scene_counts: Counter = Counter()
    records: List[Dict[str, Any]] = []

    for fname, slbl, sname in file_to_scene:
        if scene_counts[slbl] >= max_per_scene:
            continue
        need = max_per_scene - scene_counts[slbl]
        # 若两文件合并到同一类（如时政+社会），各取一半保证题材均衡
        cap_this_file = min(need, max_per_scene // 2 + 200) if fname in ("时政.jsonl", "时尚.jsonl") else need
        local_p = Path(hf_hub_download(repo_id="Tongjilibo/THUCNews", filename=fname, repo_type="dataset"))
        kept_here = 0
        with local_p.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if kept_here >= cap_this_file or scene_counts[slbl] >= max_per_scene:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw = f"{obj.get('title', '')}。{obj.get('content', obj.get('text', ''))}"
                t = clean_zh_text(raw, max_chars=280)
                if len(t) < 20 or zh_ratio(t) < 0.50:
                    stats["text_drop_short_or_nonzh"] += 1
                    continue
                th = norm_text_hash(t)
                if th in seen_hash:
                    stats["text_dup"] += 1
                    continue
                seen_hash.add(th)
                records.append(
                    make_record(
                        sample_id=f"thuc_{sname}_{idx:06d}",
                        source="THUCNews",
                        text=t,
                        group_id=f"thuc_{th[:10]}",
                        scene_label=slbl,
                        ai_text_label=-1,
                        risk_label=-1,  # 长新闻不混入短句风险二分类，防字长分布捷径
                    )
                )
                kept_here += 1
                scene_counts[slbl] += 1
                stats["text_kept_thucnews"] += 1

    print(f"[THUCNews] Kept {len(records)} | scene counts={dict(scene_counts)}")
    return records


def ingest_medical_cn(max_samples: int, seen_hash: set, stats: Counter) -> List[Dict[str, Any]]:
    """拉取中文医疗语料 BillGPT/Chinese-medical-dialogue-data (mit) 的 JSON 问答。"""
    records: List[Dict[str, Any]] = []
    try:
        local_zip = Path(hf_hub_download(repo_id="BillGPT/Chinese-medical-dialogue-data", filename="外科.zip", repo_type="dataset"))
        with zipfile.ZipFile(local_zip, "r") as zf:
            json_names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            for idx, jname in enumerate(json_names):
                if len(records) >= max_samples:
                    break
                try:
                    obj = json.loads(zf.read(jname).decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                raw = str(obj.get("input", "")).strip()
                t = clean_zh_text(raw, max_chars=280)
                if len(t) < 20 or zh_ratio(t) < 0.50:
                    stats["text_drop_short_or_nonzh"] += 1
                    continue
                th = norm_text_hash(t)
                if th in seen_hash:
                    stats["text_dup"] += 1
                    continue
                seen_hash.add(th)
                records.append(
                    make_record(
                        sample_id=f"med_{idx:06d}",
                        source="Chinese-Medical-Dialogue",
                        text=t,
                        group_id=f"med_{obj.get('uuid', th[:10])}",
                        scene_label=SCENE_MAP["medical"],
                        ai_text_label=-1,
                        risk_label=-1,
                    )
                )
                stats["text_kept_medical"] += 1
    except Exception as e:
        print(f"[WARN] Medical dataset failed: {e}")

    print(f"[Medical-CN] Kept {len(records)}")
    return records


def ingest_commerce_and_risk(max_spam: int, max_comm: int, seen_hash: set, stats: Counter) -> List[Dict[str, Any]]:
    """拉取电商消费语料（ChnSentiCorp）、中文垃圾/诈骗营销语料（Chinese-Spam-Dataset）与老年反诈语料。"""
    records: List[Dict[str, Any]] = []

    # 1. ChnSentiCorp -> 带货/商品消费场景补充
    try:
        ds = load_dataset("lansinuote/ChnSentiCorp", split="train")
        kept = 0
        for idx, row in enumerate(ds):
            if kept >= max_comm:
                break
            t = clean_zh_text(str(row.get("text", "")), max_chars=260)
            if len(t) < 16 or zh_ratio(t) < 0.50:
                continue
            th = norm_text_hash(t)
            if th in seen_hash:
                continue
            seen_hash.add(th)
            records.append(
                make_record(
                    sample_id=f"chn_{idx:06d}",
                    source="ChnSentiCorp",
                    text=t,
                    group_id=f"chn_{th[:10]}",
                    scene_label=SCENE_MAP["commerce"],
                    ai_text_label=-1,
                    risk_label=-1,
                )
            )
            kept += 1
            stats["text_kept_chnsenticorp"] += 1
        print(f"[ChnSentiCorp] Kept {kept}")
    except Exception as e:
        print(f"[WARN] ChnSentiCorp failed: {e}")

    # 2. Olivi-9/Chinese-Spam-Dataset -> 直播引流/垃圾营销与可疑诈骗话术（直接读原始 train.csv 避开 datasets 解析异常）
    try:
        csv_p = Path(hf_hub_download(repo_id="Olivi-9/Chinese-Spam-Dataset", filename="train.csv", repo_type="dataset"))
        spam_df = pd.read_csv(csv_p, encoding="utf-8", on_bad_lines="skip")
        counts = {0: 0, 1: 0}
        half = max_spam // 2
        for idx, row in spam_df.iterrows():
            if counts[0] >= half and counts[1] >= half:
                break
            raw_lbl = str(row.get("label", "")).strip().lower()
            y = 1 if raw_lbl in ("1", "spam", "true", "fraud") else (0 if raw_lbl in ("0", "ham", "false", "normal") else -1)
            if y not in (0, 1) or counts[y] >= half:
                continue
            t = clean_zh_text(str(row.get("text", "")), max_chars=260)
            if len(t) < 6 or zh_ratio(t) < 0.25:
                stats["text_drop_short_or_nonzh"] += 1
                continue
            th = norm_text_hash(t)
            if th in seen_hash:
                stats["text_dup"] += 1
                continue
            seen_hash.add(th)
            records.append(
                make_record(
                    sample_id=f"spam_{idx:06d}",
                    source="Chinese-Spam-Dataset",
                    text=t,
                    group_id=f"spam_{th[:10]}",
                    scene_label=-1,
                    ai_text_label=-1,
                    risk_label=y,
                )
            )
            counts[y] += 1
            stats["text_kept_spam"] += 1
        print(f"[Chinese-Spam-Dataset] Kept {sum(counts.values())} (normal={counts[0]}, risk={counts[1]})")
    except Exception as e:
        print(f"[WARN] Chinese-Spam-Dataset failed: {e}")

    # 3. vanila434/chinese-american-elder-fraud-qa (cc-by-4.0) -> 老年人反诈话术（优先简体/普通话）
    try:
        kept_ef = 0
        for sp in ("train", "holdout"):
            ds = load_dataset("vanila434/chinese-american-elder-fraud-qa", split=sp)
            for idx, row in enumerate(ds):
                script = str(row.get("script", "")).lower()
                if script and script != "simplified":
                    continue
                t = clean_zh_text(str(row.get("text", "")), max_chars=300)
                if len(t) < 15 or zh_ratio(t) < 0.35:
                    continue
                th = norm_text_hash(t)
                if th in seen_hash:
                    continue
                seen_hash.add(th)
                lbl = str(row.get("label", "")).lower()
                r_y = 1 if lbl in ("scam", "fraud", "phishing", "1") else 0
                records.append(
                    make_record(
                        sample_id=f"elder_{sp}_{idx:05d}",
                        source="Elder-Fraud-QA",
                        text=t,
                        group_id=f"elder_{row.get('id', th[:10])}",
                        scene_label=-1,
                        ai_text_label=-1,
                        risk_label=r_y,
                    )
                )
                kept_ef += 1
                stats["text_kept_elder_fraud"] += 1
        print(f"[Elder-Fraud-QA] Kept {kept_ef}")
    except Exception as e:
        print(f"[WARN] Elder-Fraud-QA failed: {e}")

    return records


def assign_group_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    group_to_split = {}
    for g in df["group_id"].unique():
        h = int(hashlib.md5(f"{seed}:{g}".encode("utf-8")).hexdigest()[:8], 16) % 100
        if h < 72:
            group_to_split[g] = "train"
        elif h < 80:
            group_to_split[g] = "calib"
        elif h < 90:
            group_to_split[g] = "val"
        else:
            group_to_split[g] = "blind_test"
    df["split"] = df["group_id"].map(group_to_split)
    print("[Text Splits]")
    print(df.groupby(["split", "source"]).size().unstack(fill_value=0))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="银龄慧眼中文文本与场景分类数据准备")
    parser.add_argument("--hc3-per-class", type=int, default=4000)
    parser.add_argument("--thuc-per-scene", type=int, default=3000)
    parser.add_argument("--medical-max", type=int, default=3000)
    parser.add_argument("--comm-max", type=int, default=2000)
    parser.add_argument("--spam-max", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seen_hash: set = set()
    stats: Counter = Counter()
    records: List[Dict[str, Any]] = []

    records.extend(ingest_hc3_chinese(args.hc3_per_class, seen_hash, stats))
    records.extend(ingest_thucnews(args.thuc_per_scene, seen_hash, stats))
    records.extend(ingest_medical_cn(args.medical_max, seen_hash, stats))
    records.extend(ingest_commerce_and_risk(args.spam_max, args.comm_max, seen_hash, stats))

    if not records:
        raise RuntimeError("No text records collected!")

    df = pd.DataFrame(records)
    df = assign_group_splits(df, seed=args.seed)

    out_dir = CLEANED_DIR / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "text_meta.parquet"
    split_path = SPLITS_DIR / "text_splits.parquet"
    df.to_parquet(meta_path, index=False)
    df.to_parquet(split_path, index=False)

    summary = {
        "total_kept": int(len(df)),
        "scene_valid": int((df["scene_label"] >= 0).sum()),
        "ai_text_valid": int((df["ai_text_label"] >= 0).sum()),
        "risk_valid": int((df["risk_label"] >= 0).sum()),
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "source_counts": {str(k): int(v) for k, v in df["source"].value_counts().items()},
        "filter_stats": dict(stats),
    }
    stats_path = MANIFEST_DIR / "text_cleaning_stats.json"
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Text cleaned metadata saved to {meta_path}")
    print(f"[DONE] Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
