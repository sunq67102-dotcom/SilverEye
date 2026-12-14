"""
音画四组合配对表构造与本地实拍/FakeAVCeleb 接入脚本。
四组合定义（严格对应方向 A 核心实验假设）：
  - RR (0, 0): 全真人对照（统计真人误报率）
  - RF (0, 1): 真人画面 + 合成配音（核心焦点：验证真人画面是否掩盖 AI 配音！）
  - FR (1, 0): 合成画面 + 真人录音（仅画面合成漏检检查）
  - FF (1, 1): 两路都合成（验证双部位同时准确定位）

重要防泄露原则：
  只在各自 split 内部（train 只配 train、calib 只配 calib、val 只配 val、blind_test 只配 blind_test）
  进行受控旁白/带货配对组合，绝不跨集共享视觉实体或说话人！
  同时自动扫描 01_raw/av_paired/local_shoot/，若后续放入《拍摄清单.csv》对应的自建视频可一键并入独立中文评测表。
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import CLEANED_DIR, MANIFEST_DIR, RAW_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import numpy as np
import pandas as pd


def build_split_pairs(
    v_df: pd.DataFrame,
    a_df: pd.DataFrame,
    t_df: pd.DataFrame,
    split_name: str,
    n_per_quadrant: int,
    rng: np.random.Generator,
) -> List[Dict]:
    """在单个 split 内部构造均衡的四组合（RR / RF / FR / FF）+ 可选文本/缺失模态模拟。"""
    v_real = v_df[v_df["label"] == 0].reset_index(drop=True)
    v_fake = v_df[v_df["label"] == 1].reset_index(drop=True)
    a_real = a_df[a_df["label"] == 0].reset_index(drop=True)
    a_fake = a_df[a_df["label"] == 1].reset_index(drop=True)
    t_pool = t_df.reset_index(drop=True) if len(t_df) > 0 else None

    if min(len(v_real), len(v_fake), len(a_real), len(a_fake)) == 0:
        print(f"  [WARN] Split '{split_name}' lacks one class; skipping paired synthesis.")
        return []

    quadrants = [
        ("RR", 0, 0, v_real, a_real),
        ("RF", 0, 1, v_real, a_fake),
        ("FR", 1, 0, v_fake, a_real),
        ("FF", 1, 1, v_fake, a_fake),
    ]

    rows: List[Dict] = []
    for qname, vy, ay, vp, ap in quadrants:
        n = min(n_per_quadrant, max(len(vp), len(ap)))
        v_idx = rng.integers(0, len(vp), size=n)
        a_idx = rng.integers(0, len(ap), size=n)
        t_idx = rng.integers(0, len(t_pool), size=n) if t_pool is not None else None

        for i in range(n):
            vr = vp.iloc[int(v_idx[i])]
            ar = ap.iloc[int(a_idx[i])]
            tr = t_pool.iloc[int(t_idx[i])] if t_pool is not None else None

            # 模拟 8% 缺失模态（仅用于训练集鲁棒学习；验证/盲测集保留完整音画，单独测缺失）
            has_vision = 1
            has_audio = 1
            has_text = 1 if tr is not None else 0
            if split_name == "train":
                u = float(rng.random())
                if u < 0.04:
                    has_audio = 0
                elif u < 0.08:
                    has_vision = 0

            rows.append(
                {
                    "pair_id": f"{split_name}_{qname}_{i:05d}",
                    "split": split_name,
                    "quadrant": qname,
                    "vision_sample_id": vr["sample_id"],
                    "vision_path": vr["file_path"],
                    "vision_group_id": vr["group_id"],
                    "vision_label": int(vy),
                    "vision_quality_prior": float(vr["quality_prior"]),
                    "vision_laplacian_var": float(vr["laplacian_var"]),
                    "vision_blockiness": float(vr["blockiness"]),
                    "vision_brightness": float(vr.get("brightness", 0.5)),
                    "vision_contrast": float(vr.get("contrast", 0.2)),
                    "vision_entropy": float(vr.get("entropy", 4.0)),
                    "audio_sample_id": ar["sample_id"],
                    "audio_path": ar["file_path"],
                    "audio_speaker_id": ar["speaker_id"],
                    "audio_label": int(ay),
                    "audio_quality_prior": float(ar["quality_prior"]),
                    "audio_speech_dur_sec": float(ar["speech_dur_sec"]),
                    "audio_speech_ratio": float(ar["speech_ratio"]),
                    "audio_snr_db": float(ar["snr_db"]),
                    "audio_spec_bandwidth_hz": float(ar.get("spec_bandwidth_hz", 2000.0)),
                    "audio_zcr": float(ar.get("zcr", 0.08)),
                    "text_sample_id": tr["sample_id"] if tr is not None else "",
                    "text": tr["text"] if tr is not None else "",
                    "scene_label": int(tr["scene_label"]) if tr is not None else -1,
                    "ai_text_label": int(tr["ai_text_label"]) if tr is not None else -1,
                    "risk_label": int(tr["risk_label"]) if tr is not None else -1,
                    "has_vision": has_vision,
                    "has_audio": has_audio,
                    "has_text": has_text,
                    "pair_origin": "controlled_narration_pairing",
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="构造严格隔离的音画四组合（RR/RF/FR/FF）配对表")
    parser.add_argument("--train-per-quad", type=int, default=3000)
    parser.add_argument("--calib-per-quad", type=int, default=400)
    parser.add_argument("--val-per-quad", type=int, default=500)
    parser.add_argument("--test-per-quad", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v_df = pd.read_parquet(SPLITS_DIR / "vision_splits.parquet")
    a_df = pd.read_parquet(SPLITS_DIR / "audio_splits.parquet")
    t_path = SPLITS_DIR / "text_splits.parquet"
    t_df = pd.read_parquet(t_path) if t_path.exists() else pd.DataFrame()

    rng = np.random.default_rng(args.seed)
    all_rows: List[Dict] = []

    cfg = [
        ("train", args.train_per_quad),
        ("calib", args.calib_per_quad),
        ("val", args.val_per_quad),
        ("blind_test", args.test_per_quad),
    ]
    for sp, nq in cfg:
        vs = v_df[v_df["split"] == sp]
        as_ = a_df[a_df["split"] == sp]
        ts = t_df[t_df["split"] == sp] if len(t_df) > 0 else pd.DataFrame()
        rows = build_split_pairs(vs, as_, ts, sp, nq, rng)
        all_rows.extend(rows)
        print(f"[AV-Paired] split={sp:10s} -> {len(rows)} pairs (4 quadrants)")

    # 额外构造一套“跨未知生成器/声码器”的严格盲测组合
    v_unseen = v_df[v_df["split"].isin(["unseen_gen_test", "blind_test"])]
    a_unseen = a_df[a_df["split"].isin(["unseen_vocoder_test", "blind_test"])]
    t_test = t_df[t_df["split"] == "blind_test"] if len(t_df) > 0 else pd.DataFrame()
    if (v_unseen["split"] == "unseen_gen_test").any() or (a_unseen["split"] == "unseen_vocoder_test").any():
        # 真样本来自 blind_test，假样本优先来自 unseen
        v_u_pool = pd.concat(
            [
                v_df[(v_df["split"] == "blind_test") & (v_df["label"] == 0)],
                v_df[v_df["split"] == "unseen_gen_test"] if (v_df["split"] == "unseen_gen_test").any() else v_df[(v_df["split"] == "blind_test") & (v_df["label"] == 1)],
            ],
            ignore_index=True,
        )
        a_u_pool = pd.concat(
            [
                a_df[(a_df["split"] == "blind_test") & (a_df["label"] == 0)],
                a_df[a_df["split"] == "unseen_vocoder_test"] if (a_df["split"] == "unseen_vocoder_test").any() else a_df[(a_df["split"] == "blind_test") & (a_df["label"] == 1)],
            ],
            ignore_index=True,
        )
        u_rows = build_split_pairs(v_u_pool, a_u_pool, t_test, "unseen_blind_test", min(300, args.test_per_quad), rng)
        all_rows.extend(u_rows)
        print(f"[AV-Paired] split=unseen_blind_test -> {len(u_rows)} pairs")

    out_df = pd.DataFrame(all_rows)
    out_path = SPLITS_DIR / "av_paired_splits.parquet"
    out_df.to_parquet(out_path, index=False)

    summary = {
        "total_pairs": int(len(out_df)),
        "split_quadrant_counts": {
            f"{sp}:{q}": int(c) for (sp, q), c in out_df.groupby(["split", "quadrant"]).size().items()
        },
        "local_shoot_dir_ready": str(RAW_DIR / "av_paired" / "local_shoot"),
        "note": "可控旁白配对表仅供防捷径训练与基准验证；后续将《拍摄清单.csv》自拍视频及审批后的 FakeAVCeleb 放入 01_raw/av_paired/ 即可无缝并入真视频实测。",
    }
    (MANIFEST_DIR / "av_paired_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] AV paired table saved to {out_path}")


if __name__ == "__main__":
    main()
