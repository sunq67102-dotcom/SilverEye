"""
全模态数据反捷径与零泄露自动体检器（shortcut_audit.py）。
上云端强卡前强制运行！自动核查：
  1. 跨集合防泄露：train / calib / val / blind_test 之间 pHash、group_id、speaker_id、fingerprint、text_hash 交集必须严格为 0；
  2. 反捷径分布检测：对比正负样本在分辨率、模糊度、采样率、音频时长、片头静音、SNR、文本字长上的偏移；
  3. 输出可视化可读报告至 reports/data_audit_report.md 与 reports/data_audit_report.json。
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import CLEANED_DIR, REPORT_DIR, SPLITS_DIR, setup_d_drive_env

setup_d_drive_env()

import numpy as np
import pandas as pd


def check_leakage(df: pd.DataFrame, key_col: str, splits=("train", "calib", "val", "blind_test", "unseen_gen_test", "unseen_vocoder_test")) -> Dict[str, Any]:
    """检查指定实体/哈希键在不同数据划分间是否存在交集泄露（仅允许 unseen 与非 train 测试集按协议隔离，严格禁止与 train 重叠）。"""
    present = [s for s in splits if s in set(df["split"])]
    sets = {s: set(df.loc[df["split"] == s, key_col].dropna().astype(str)) for s in present}
    overlaps = {}
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            s1, s2 = present[i], present[j]
            # unseen_gen_test / unseen_vocoder_test 允许与 blind_test/val/calib 共享同批未进 train 的验证说话人，但绝对禁止与 train 有交集！
            if ("unseen" in s1 or "unseen" in s2) and ("train" not in (s1, s2)):
                continue
            inter = sets[s1] & sets[s2]
            if inter:
                overlaps[f"{s1}∩{s2}"] = len(inter)
    return {"key": key_col, "zero_leakage": len(overlaps) == 0, "overlaps": overlaps}


def numeric_shift(df: pd.DataFrame, col: str, label_col: str = "label") -> Dict[str, Any]:
    """计算正负样本在某物理属性上的均值与标准化偏移（Cohen's d），识别潜在捷径。"""
    sub = df[[col, label_col]].dropna()
    g0 = sub.loc[sub[label_col] == 0, col].astype(float)
    g1 = sub.loc[sub[label_col] == 1, col].astype(float)
    if len(g0) < 5 or len(g1) < 5:
        return {"col": col, "status": "insufficient"}
    m0, m1 = float(g0.mean()), float(g1.mean())
    s0, s1 = float(g0.std() + 1e-8), float(g1.std() + 1e-8)
    pooled = float(np.sqrt(0.5 * (s0**2 + s1**2)))
    cohen_d = abs(m1 - m0) / (pooled + 1e-8)
    risk = "HIGH" if cohen_d >= 0.8 else ("MEDIUM" if cohen_d >= 0.4 else "LOW")
    return {
        "col": col,
        "real_mean": round(m0, 3),
        "fake_mean": round(m1, 3),
        "cohen_d": round(cohen_d, 3),
        "shortcut_risk": risk,
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modalities": {},
        "all_zero_leakage": True,
    }
    md: List[str] = [
        "# SilverEye-Base 本地数据清洗与反捷径体检报告",
        f"\n生成时间：`{report['generated_at']}`\n",
    ]

    # 1. Vision Audit
    v_meta_p = CLEANED_DIR / "vision" / "vision_meta.parquet"
    v_split_p = SPLITS_DIR / "vision_splits.parquet"
    if v_split_p.exists():
        vdf = pd.read_parquet(v_meta_p) if v_meta_p.exists() else pd.read_parquet(v_split_p)
        v_sp = pd.read_parquet(v_split_p)[["sample_id", "split"]].drop_duplicates("sample_id")
        vdf = vdf.drop(columns=["split"], errors="ignore").merge(v_sp, on="sample_id", how="inner")
        leaks = [check_leakage(vdf, "phash"), check_leakage(vdf, "group_id")]
        shifts = [
            numeric_shift(vdf, c)
            for c in ("width", "height", "laplacian_var", "blockiness", "brightness")
            if c in vdf.columns
        ]
        for lk in leaks:
            if not lk["zero_leakage"]:
                report["all_zero_leakage"] = False
        report["modalities"]["vision"] = {
            "total": int(len(vdf)),
            "splits": {str(k): int(v) for k, v in vdf["split"].value_counts().items()},
            "leakage": leaks,
            "shifts": shifts,
        }
        md.append("## 1. 视觉模态体检（Vision）")
        md.append(f"- 精洗样本总量：**{len(vdf):,}** 张 | 划分：`{dict(vdf['split'].value_counts())}`")
        md.append(f"- 跨集零泄露检查：`{leaks}`")
        md.append("\n| 属性 | 真样本均值 | 假样本均值 | Cohen's d | 捷径风险 |")
        md.append("| :--- | ---: | ---: | ---: | :---: |")
        for s in shifts:
            if "real_mean" in s:
                md.append(f"| `{s['col']}` | {s['real_mean']} | {s['fake_mean']} | {s['cohen_d']} | **{s['shortcut_risk']}** |")
        md.append("")

    # 2. Audio Audit
    a_split_p = SPLITS_DIR / "audio_splits.parquet"
    if a_split_p.exists():
        adf = pd.read_parquet(a_split_p)
        leaks = [check_leakage(adf, "speaker_id"), check_leakage(adf, "fingerprint")]
        shifts = [
            numeric_shift(adf, "duration_sec"),
            numeric_shift(adf, "speech_dur_sec"),
            numeric_shift(adf, "speech_ratio"),
            numeric_shift(adf, "snr_db"),
            numeric_shift(adf, "spec_bandwidth_hz"),
        ]
        for lk in leaks:
            if not lk["zero_leakage"]:
                report["all_zero_leakage"] = False
        report["modalities"]["audio"] = {
            "total": int(len(adf)),
            "splits": {str(k): int(v) for k, v in adf["split"].value_counts().items()},
            "leakage": leaks,
            "shifts": shifts,
        }
        md.append("## 2. 声学模态体检（Audio）")
        md.append(f"- 精洗样本总量：**{len(adf):,}** 条（全统一 16kHz 单声道 + 响度归一 + 去首尾绝对静音）| 划分：`{dict(adf['split'].value_counts())}`")
        md.append(f"- 跨集零泄露检查：`{leaks}`")
        md.append("\n| 属性 | 真人均值 | 合成均值 | Cohen's d | 捷径风险 |")
        md.append("| :--- | ---: | ---: | ---: | :---: |")
        for s in shifts:
            if "real_mean" in s:
                md.append(f"| `{s['col']}` | {s['real_mean']} | {s['fake_mean']} | {s['cohen_d']} | **{s['shortcut_risk']}** |")
        md.append("")

    # 3. Text Audit
    t_split_p = SPLITS_DIR / "text_splits.parquet"
    if t_split_p.exists():
        tdf = pd.read_parquet(t_split_p)
        leaks = [check_leakage(tdf, "text_hash"), check_leakage(tdf, "group_id")]
        shifts = []
        sub_ai = tdf[tdf["ai_text_label"] >= 0]
        if len(sub_ai) > 20:
            shifts.append(numeric_shift(sub_ai, "char_len", label_col="ai_text_label"))
        sub_rk = tdf[tdf["risk_label"] >= 0]
        if len(sub_rk) > 20:
            shifts.append(numeric_shift(sub_rk, "char_len", label_col="risk_label"))
        for lk in leaks:
            if not lk["zero_leakage"]:
                report["all_zero_leakage"] = False
        report["modalities"]["text"] = {
            "total": int(len(tdf)),
            "splits": {str(k): int(v) for k, v in tdf["split"].value_counts().items()},
            "leakage": leaks,
            "shifts": shifts,
        }
        md.append("## 3. 文本与场景模态体检（Text & Scene）")
        md.append(f"- 精洗样本总量：**{len(tdf):,}** 条 | 划分：`{dict(tdf['split'].value_counts())}`")
        md.append(f"- 跨集零泄露检查：`{leaks}`")
        if shifts:
            md.append("\n| 属性 | 负类均值 | 正类均值 | Cohen's d | 捷径风险 |")
            md.append("| :--- | ---: | ---: | ---: | :---: |")
            for s in shifts:
                if "real_mean" in s:
                    md.append(f"| `{s['col']}` | {s['real_mean']} | {s['fake_mean']} | {s['cohen_d']} | **{s['shortcut_risk']}** |")
        md.append("")

    # 4. AV Paired Audit
    av_p = SPLITS_DIR / "av_paired_splits.parquet"
    if av_p.exists():
        avdf = pd.read_parquet(av_p)
        lk_v = check_leakage(avdf, "vision_group_id")
        lk_a = check_leakage(avdf, "audio_speaker_id")
        if not lk_v["zero_leakage"] or not lk_a["zero_leakage"]:
            report["all_zero_leakage"] = False
        report["modalities"]["av_paired"] = {
            "total": int(len(avdf)),
            "leakage": [lk_v, lk_a],
        }
        md.append("## 4. 音画四组合配对表体检（AV Paired）")
        md.append(f"- 配对总量：**{len(avdf):,}** 条")
        md.append(f"- 视觉实体 & 说话人跨集零泄露检查：`{[lk_v, lk_a]}`\n")

    md.append("---")
    status_str = "PASS（全部零泄露）" if report["all_zero_leakage"] else "FAIL（存在跨集泄露，必须修复后再训练！）"
    md.append(f"### 总体放行结论：**{status_str}**\n")
    md.append("> 说明：若某物理属性（如 `width` / `snr_db` / `char_len`）显示 `MEDIUM/HIGH` 偏移，训练期 DataLoader 必须强制启用统一随机裁剪缩放、BGM 混音重编码或长度截断对齐，避免模型利用物理分布捷径作弊。")

    md_path = REPORT_DIR / "data_audit_report.md"
    json_path = REPORT_DIR / "data_audit_report.json"
    md_path.write_text("\n".join(md), encoding="utf-8")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AUDIT] Report written to {md_path}")
    print(f"[AUDIT] Overall Zero Leakage: {report['all_zero_leakage']}")
    if not report["all_zero_leakage"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
