"""
离线精修脚本（零重洗已落盘的 4,012 条音频）：
  1. 精准恢复 CFAD test-00012 的百位独立中文真人说话人 ID（G00000000~G00000460）；
  2. 从 CFAD test-00012 中补充提取 400 条 test_unseen 未知声码器伪造语音作为独立跨声码器盲测集；
  3. 按 (label, speaker_id) 执行严格零泄露的分层贪心均衡切分（72% train / 8% calib / 10% val / 10% blind_test）；
  4. 修正 text_splits.parquet 中长文本混入 risk_label 导致的字长捷径（只让同分布语料参与 risk 监督）。
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import CLEANED_DIR, MANIFEST_DIR, RAW_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import pandas as pd
import soundfile as sf

# 复用 02_prepare_audio 的清洗与指纹函数
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
import importlib.util

spec = importlib.util.spec_from_file_location("prep_audio", str(_SCRIPT_DIR / "02_prepare_audio.py"))
prep_audio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep_audio)


def stratified_group_split(df: pd.DataFrame, group_col: str, label_col: str = "label") -> pd.Series:
    """
    按 (label, source, group) 分层贪心平衡切分：
    - 确保同一说话人绝不跨集；
    - 说话人数极少（<4 位，如 AISHELL-1 仅 2 位）的子源固定留在 train，
      确保 calib / val / blind_test 的真人均来自多说话人同域对话集（如 CFAD），避免校准集单人偏移！
    """
    targets = {"train": 0.72, "calib": 0.08, "val": 0.10, "blind_test": 0.10}
    split_series = pd.Series("", index=df.index, dtype="object")

    group_keys = [label_col, "source"] if "source" in df.columns else [label_col]
    for _, sub in df.groupby(group_keys):
        grp_sizes = sub.groupby(group_col).size().sort_values(ascending=False)
        if len(grp_sizes) < 4:
            split_series.loc[sub.index] = "train"
            continue
        total = int(len(sub))
        goal = {k: total * v for k, v in targets.items()}
        cur = {k: 0 for k in targets}
        g2s: Dict[str, str] = {}

        for g, sz in grp_sizes.items():
            best_s = max(targets.keys(), key=lambda s: (goal[s] - cur[s]) / max(1.0, goal[s]))
            g2s[g] = best_s
            cur[best_s] += int(sz)

        split_series.loc[sub.index] = sub[group_col].map(g2s)
    return split_series


def main() -> None:
    # 1. 修复 audio_meta.parquet 中的真实说话人 ID（幂等执行：先分离已存在的 unseen 集）
    a_meta_p = CLEANED_DIR / "audio" / "audio_meta.parquet"
    adf_all = pd.read_parquet(a_meta_p)
    existing_unseen = adf_all[adf_all["source"] == "CFAD-Unseen"].copy()
    adf = adf_all[adf_all["source"] != "CFAD-Unseen"].reset_index(drop=True)

    pq12 = RAW_DIR / "audio" / "cfad" / "test-00012-of-00014.parquet"
    raw12 = pd.read_parquet(pq12, columns=["path", "label", "notes"])
    idx_to_spk = {}
    for idx, r in raw12.iterrows():
        spk, _ = prep_audio.parse_cfad_speaker_vocoder(str(r["path"]), str(r["notes"]))
        idx_to_spk[f"cfad_test-00012-of-00014_{idx:05d}"] = spk

    fixed_cnt = 0
    for i, row in adf.iterrows():
        sid = str(row["sample_id"])
        if sid in idx_to_spk:
            adf.at[i, "speaker_id"] = idx_to_spk[sid]
            fixed_cnt += 1
    print(f"[Audio] Restored real speaker_id for {fixed_cnt} CFAD real samples -> unique real speakers = {adf[adf['label']==0]['speaker_id'].nunique()}")

    # 2. 幂等保留或提取 unseen_vocoder_test（避免重复抽取）
    if len(existing_unseen) > 0:
        unseen_df = existing_unseen.copy()
        unseen_df["split"] = "unseen_vocoder_test"
        print(f"[Audio] Preserved {len(unseen_df)} existing unseen-vocoder clips.")
    else:
        full12 = pd.read_parquet(pq12)
        seen_fp = set(adf["fingerprint"].astype(str))
        unseen_rows: List[Dict] = []
        out_dir = CLEANED_DIR / "audio" / "clips" / "cfad_unseen"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, row in full12[full12["label"] == 1].iterrows():
            if len(unseen_rows) >= 350:
                break
            dec = prep_audio.decode_audio_bytes(row["audio"])
            if dec is None:
                continue
            wav, sr = dec
            cleaned, qual, reason = prep_audio.vad_trim_and_quality(wav, sr)
            if cleaned is None:
                continue
            fp = prep_audio.audio_fingerprint(cleaned)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            spk_id, voc = prep_audio.parse_cfad_speaker_vocoder(str(row["path"]), str(row["notes"]))
            sid = f"cfad_unseen_{idx:05d}"
            out_p = out_dir / f"{sid}.flac"
            sf.write(str(out_p), cleaned, prep_audio.TARGET_SR, format="FLAC")
            unseen_rows.append(
                {
                    "sample_id": sid,
                    "source": "CFAD-Unseen",
                    "lang": "zh",
                    "file_path": str(out_p),
                    "label": 1,
                    "vocoder": f"unseen_{voc}",
                    "speaker_id": f"unseen_{spk_id}",
                    "fingerprint": fp,
                    "split": "unseen_vocoder_test",
                    **qual,
                }
            )
        unseen_df = pd.DataFrame(unseen_rows)
        print(f"[Audio] Extracted {len(unseen_df)} unseen-vocoder Chinese fake clips ({Counter(r['vocoder'] for r in unseen_rows)})")

    # 对原基础集做严格按 (label, source, speaker_id) 分层均衡切分
    adf["split"] = stratified_group_split(adf, group_col="speaker_id", label_col="label")
    if len(unseen_df) > 0:
        adf = pd.concat([adf, unseen_df], ignore_index=True)

    adf.to_parquet(a_meta_p, index=False)
    adf.to_parquet(SPLITS_DIR / "audio_splits.parquet", index=False)
    print("[Audio Refined Splits]")
    print(adf.groupby(["split", "label"]).size().unstack(fill_value=0))

    # 3. 消除文本 risk_label 字长捷径（长文章只负责场景分类，不混入短句诈骗风险二分类）
    t_meta_p = CLEANED_DIR / "text" / "text_meta.parquet"
    t_split_p = SPLITS_DIR / "text_splits.parquet"
    tdf = pd.read_parquet(t_split_p)
    mask_long_src = tdf["source"].isin(["THUCNews", "Chinese-Medical-Dialogue", "ChnSentiCorp"])
    tdf.loc[mask_long_src, "risk_label"] = -1
    tdf.to_parquet(t_meta_p, index=False)
    tdf.to_parquet(t_split_p, index=False)
    rk_sub = tdf[tdf["risk_label"] >= 0]
    print(f"[Text] Debiased risk_label -> {len(rk_sub)} aligned samples | mean char_len by label: {rk_sub.groupby('risk_label')['char_len'].mean().round(1).to_dict()}")


if __name__ == "__main__":
    main()
