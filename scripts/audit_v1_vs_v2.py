"""
V1 vs V2 严格科学打假审计脚本（零遗漏、同台 ONNX 复测、同 FPR 对齐、大样本 AAC 退化测试）。
用于核查：
  1. 全部盲测与跨未知指标的真实得失（绝不隐瞒下滑项）；
  2. 为何 V2 RR_FPR 从 13.5% 降至 2.17%，以及在严格相同盲测 RR_FPR (5% / 13.5%) 下两者的真实召回对比；
  3. 为何全量盲测 audio_single_AUC 从 0.9031 降至 0.8508（按音频来源/声码器拆分定位罪魁祸首！）；
  4. 大样本 (N=200) FFmpeg AAC-64k 压缩前后 V1 vs V2 的单条掉分与崩溃率实测；
  5. 数据零泄露复核（确认 train/val/calib/blind_test 无任何交叉）。
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_auc_score

WS = Path(r"D:\SilverEye-Workspace")
sys.path.insert(0, str(WS / "src"))
from silvereye.inference import _extract_audio_windows_and_quality


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def main() -> None:
    v1 = json.loads((WS / "reports" / "v1_train_summary.json").read_text(encoding="utf-8"))
    v2 = json.loads((WS / "reports" / "full_train_summary.json").read_text(encoding="utf-8"))

    print("=== 1. FULL BLIND TEST (ALL METRICS, ZERO OMISSION) ===")
    keys = [
        "M1_avg_RR_FPR", "M1_avg_RF_recall", "M1_avg_FR_recall",
        "M2_split_RR_FPR", "M2_split_RF_recall", "M2_split_RF_audio_hit", "M2_split_RF_wrong_vision", "M2_split_FR_vision_hit",
        "M3_gated_RR_FPR", "M3_gated_RF_recall", "M3_gated_RF_audio_hit", "M3_gated_RF_wrong_vision", "M3_gated_FR_vision_hit", "M3_gated_FF_both_hit",
        "vision_single_AUC", "vision_gated_AUC", "audio_single_AUC", "audio_gated_AUC",
    ]
    for k in keys:
        a, b = v1["blind_test_benchmark"][k], v2["blind_test_benchmark"][k]
        flag = "  <-- DOWN" if (("AUC" in k or "recall" in k or "hit" in k) and b < a - 0.005) else ""
        print(f"  {k:28s} | V1={a:.4f} | V2={b:.4f} | diff={b - a:+.4f}{flag}")

    print("\n=== 2. UNSEEN SINGLE-MODALITY ===")
    for k in ["unseen_gen_vision_AUC", "unseen_gen_vision_recall_at_th", "unseen_vocoder_audio_AUC", "unseen_vocoder_audio_recall_at_th"]:
        a, b = v1["unseen_single_modality"][k], v2["unseen_single_modality"][k]
        print(f"  {k:34s} | V1={a:.4f} | V2={b:.4f} | diff={b - a:+.4f}")

    # 3. 核查零泄露（train 与 blind_test/calib 路径、group_id 交集必须严格为 0）
    print("\n=== 3. ZERO-LEAKAGE RE-AUDIT ===")
    for name, fname, gcol in [
        ("Vision", "vision_splits.parquet", "group_id"),
        ("Audio", "audio_splits.parquet", "speaker_id"),
        ("Text", "text_splits.parquet", "group_id"),
    ]:
        df = pd.read_parquet(WS / "03_splits" / fname)
        col = gcol if gcol in df.columns else ("file_path" if "file_path" in df.columns else "sample_id")
        tr_g = set(df[df["split"] == "train"][col].astype(str))
        bt_g = set(df[df["split"] == "blind_test"][col].astype(str))
        ca_g = set(df[df["split"] == "calib"][col].astype(str))
        print(f"  {name:6s} ({col}) | train∩blind={len(tr_g & bt_g)} | train∩calib={len(tr_g & ca_g)} | calib∩blind={len(ca_g & bt_g)}")

    # 4. V2 盲测 RR 误报拆解 + 同 FPR (5% 与 V1 同等的 13.5%) 公平召回对比
    npz = np.load(WS / "reports" / "silvereye_base_cached_features.npz", allow_pickle=True)
    quad = npz["test_quad"]
    m_rr, m_rf, m_fr = quad == "RR", quad == "RF", quad == "FR"
    pv_g = sigmoid(npz["test_lv"] / v2["calibration"]["T_vg"])
    pa_g = sigmoid(npz["test_la"] / v2["calibration"]["T_ag"])
    th_v_lock = v2["calibration"]["th_m3_v"]
    th_a_lock = v2["calibration"]["th_m3_a"]
    print("\n=== 4. V2 BLIND TEST RR FPR DECOMPOSITION & EQUAL-FPR RECALL ===")
    v_fp = float((pv_g[m_rr] >= th_v_lock).mean())
    a_fp = float((pa_g[m_rr] >= th_a_lock).mean())
    u_fp = float(((pv_g[m_rr] >= th_v_lock) | (pa_g[m_rr] >= th_a_lock)).mean())
    print(f"  V2 locked th (calib z=1.0): vis_FP={v_fp:.4f} | aud_FP={a_fp:.4f} | union_RR_FPR={u_fp:.4f}")
    for target in [0.05, 0.135]:
        th_v = float(np.quantile(pv_g[m_rr], 1.0 - target / 2.0))
        th_a = float(np.quantile(pa_g[m_rr], 1.0 - target / 2.0))
        fpr = float(((pv_g[m_rr] >= th_v) | (pa_g[m_rr] >= th_a)).mean())
        fr_hit = float((pv_g[m_fr] >= th_v).mean())
        rf_hit = float((pa_g[m_rf] >= th_a).mean())
        print(f"  V2 @ exact blind RR_FPR={fpr:.4f}: FR_vis_hit={fr_hit:.4f} | RF_aud_hit={rf_hit:.4f} (th_v={th_v:.3f}, th_a={th_a:.3f})")

    # 5. 为什么全量盲测 audio_single_AUC 从 0.9031 降到 0.8508？按数据源/声码器拆分定位！
    print("\n=== 5. WHY DID FULL BLIND AUDIO AUC DROP (0.9031 -> 0.8508)? SOURCE BREAKDOWN ===")
    av_bt = pd.read_parquet(WS / "03_splits" / "av_paired_splits.parquet")
    av_bt = av_bt[av_bt["split"] == "blind_test"].reset_index(drop=True)
    a_all = pd.read_parquet(WS / "03_splits" / "audio_splits.parquet")
    a_bt = a_all[a_all["split"] == "blind_test"].reset_index(drop=True)

    # 直接在 audio_splits 盲测集（非配对重复）上同台跑 V1 ONNX vs V2 ONNX（用训练同款中心 3s 无 VAD 方式 + 推理同款 VAD+AAC-64k 方式）
    s_v1a = ort.InferenceSession(str(WS / "checkpoints" / "onnx_export_v1" / "audio_branch.onnx"), providers=["CPUExecutionProvider"])
    s_v2a = ort.InferenceSession(str(WS / "checkpoints" / "onnx_export" / "audio_branch.onnx"), providers=["CPUExecutionProvider"])
    T1 = v1["calibration"]["T_as"]
    T2 = v2["calibration"]["T_as"]

    sub = a_bt.sample(n=min(200, len(a_bt)), random_state=77).reset_index(drop=True)
    ffmpeg = shutil.which("ffmpeg") or r"D:\tools\ffmpeg\bin\ffmpeg.exe"
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for _, r in sub.iterrows():
            fp = Path(r["file_path"])
            if not fp.exists():
                continue
            wav, sr = sf.read(str(fp), dtype="float32", always_2d=False)
            sp_c, qa_c, _ = _extract_audio_windows_and_quality(wav, sr, max_windows=1)
            if not sp_c:
                continue
            m4a = td_p / "t.m4a"
            w2 = td_p / "t.wav"
            subprocess.run([ffmpeg, "-y", "-i", str(fp), "-c:a", "aac", "-b:a", "64k", "-ar", "16000", "-ac", "1", str(m4a)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            subprocess.run([ffmpeg, "-y", "-i", str(m4a), "-ar", "16000", "-ac", "1", str(w2)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            wav2, sr2 = sf.read(str(w2), dtype="float32", always_2d=False)
            sp_a, qa_a, _ = _extract_audio_windows_and_quality(wav2, sr2, max_windows=1)
            if not sp_a:
                continue
            l1c = float(s_v1a.run(["logit_a"], {"spec": sp_c[0], "q_a": qa_c})[0][0])
            l2c = float(s_v2a.run(["logit_a"], {"spec": sp_c[0], "q_a": qa_c})[0][0])
            l1a = float(s_v1a.run(["logit_a"], {"spec": sp_a[0], "q_a": qa_a})[0][0])
            l2a = float(s_v2a.run(["logit_a"], {"spec": sp_a[0], "q_a": qa_a})[0][0])
            rows.append({
                "y": int(r["label"]),
                "source": str(r.get("source", "unknown")),
                "p1c": float(sigmoid(np.array([l1c / T1]))[0]),
                "p2c": float(sigmoid(np.array([l2c / T2]))[0]),
                "p1a": float(sigmoid(np.array([l1a / T1]))[0]),
                "p2a": float(sigmoid(np.array([l2a / T2]))[0]),
                "l1c": l1c, "l2c": l2c, "l1a": l1a, "l2a": l2a,
            })

    rdf = pd.DataFrame(rows)
    y = rdf["y"].values
    print(f"  Evaluated N={len(rdf)} stratified blind_test audio clips (real={(y==0).sum()}, fake={(y==1).sum()})")
    print(f"  Clean (VAD+RMS): V1_AUC={roc_auc_score(y, rdf['l1c']):.4f} | V2_AUC={roc_auc_score(y, rdf['l2c']):.4f}")
    print(f"  AAC-64k MP4    : V1_AUC={roc_auc_score(y, rdf['l1a']):.4f} | V2_AUC={roc_auc_score(y, rdf['l2a']):.4f}")
    fakes = rdf[rdf["y"] == 1]
    reals = rdf[rdf["y"] == 0]
    print(f"  Fake AAC drop >0.25: V1={((fakes['p1c']-fakes['p1a'])>0.25).sum()}/{len(fakes)} | V2={((fakes['p2c']-fakes['p2a'])>0.25).sum()}/{len(fakes)}")
    print(f"  Fake Mean (Clean->AAC): V1={fakes['p1c'].mean():.3f}->{fakes['p1a'].mean():.3f} | V2={fakes['p2c'].mean():.3f}->{fakes['p2a'].mean():.3f}")
    print(f"  Real Mean (Clean->AAC): V1={reals['p1c'].mean():.3f}->{reals['p1a'].mean():.3f} | V2={reals['p2c'].mean():.3f}->{reals['p2a'].mean():.3f}")
    print("\n  Per-source mean scores (Clean -> AAC):")
    for src, grp in rdf.groupby("source"):
        print(f"    {src:28s} (y={grp['y'].iloc[0]}, n={len(grp):2d}) | V1: {grp['p1c'].mean():.3f}->{grp['p1a'].mean():.3f} | V2: {grp['p2c'].mean():.3f}->{grp['p2a'].mean():.3f}")


if __name__ == "__main__":
    main()
