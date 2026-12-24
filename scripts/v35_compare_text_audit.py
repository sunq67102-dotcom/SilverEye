#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静鉴（SilentLens v3.5）文本端侧 INT8 ONNX 同口径前/后压测对比脚本。

完全复用 v3.4 离线体检口径（同一批 40 条涉老口语探针 × 3 工况 + 同一批 600 条盲测），
直接用导出后的 `checkpoints/v35_text/text_branch_v35_int8.onnx`（与 Android 端侧 100% 等价推理）
对比旧版 `android/app/src/main/assets/models/text_branch.onnx`（v3.4），并展示 AI 词级荧光笔自动圈出的真实中文短语。
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(r"D:\SilverEye-Workspace")
OLD_AUDIT_JSON = ROOT / "reports/v34_silentlens_offline_audit.json"
V35_ONNX = ROOT / "checkpoints/v35_text/text_branch_v35_int8.onnx"
TOK_DIR = ROOT / ".cache/text_models/minirbt-h256"
PROBES_PATH = ROOT / "03_splits_v3/text_adversarial_probes.jsonl"
SPLIT_PARQUET = ROOT / "03_splits_v3/text_splits_v31.parquet"
OUT_JSON = ROOT / "reports/v35_text_vs_v34_onnx_audit.json"

_PUNCT_RE = re.compile(r"[，。！？、；：“”‘’（）《》【】,.!?;:\"'()\[\]\-—…]+")
_ASR_HOMOPHONES = [
    ("中医", "中衣"), ("降压药", "降压要"), ("根治", "跟治"), ("微信", "微芯"),
    ("补贴", "补铁"), ("保健品", "保剑品"), ("银行卡", "银航卡"), ("验证码", "验正码"),
    ("安全账户", "安全帐号"), ("稳赚", "稳转"), ("退款", "退宽"), ("理赔", "里赔"),
    ("客服", "客福"), ("养老金", "养老人"), ("免费领", "免飞领"), ("扫码", "扫马"),
    ("医保", "一保"), ("转账", "转帐"), ("高息", "高西"), ("刷单", "刷丹"),
    ("结节", "洁洁"), ("灵芝", "灵知"), ("血栓", "血拴"), ("秘方", "密方"),
]


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))))


def extract_ai_highlighted_phrases(
    text: str,
    offsets: List[Tuple[int, int]],
    tok_probs: np.ndarray,
    tok_th: float = 0.45,
) -> List[str]:
    """将 ONNX 输出的 logit_token_risk 映射回连续的中文荧光笔高亮短语。"""
    spans: List[List[int]] = []
    for (s, e), p in zip(offsets, tok_probs):
        if e <= s or p < tok_th:
            continue
        if spans and s <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    phrases: List[str] = []
    for s, e in spans:
        sub = text[s:e].strip()
        if len(sub) >= 2 and sub not in phrases:
            phrases.append(sub)
    return phrases


def run_onnx_single(sess: ort.InferenceSession, tok, text: str, max_len: int = 256, tok_th: float = 0.45) -> Tuple[float, float, List[str]]:
    enc = tok(text, truncation=True, max_length=max_len, return_offsets_mapping=True, return_tensors="np")
    ids = enc["input_ids"].astype(np.int64)
    mask = enc["attention_mask"].astype(np.int64)
    outs = sess.run(None, {"input_ids": ids, "attention_mask": mask})
    risk_prob = sigmoid(float(outs[1][0]))
    tok_logits = outs[5][0]
    tok_probs = 1.0 / (1.0 + np.exp(-np.clip(tok_logits, -40.0, 40.0)))
    tok_probs[0] = 0.0
    tok_probs *= mask[0].astype(np.float32)
    max_tok_p = float(np.max(tok_probs))
    offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"][0].tolist()]
    phrases = extract_ai_highlighted_phrases(text, offsets, tok_probs, tok_th=tok_th)
    return risk_prob, max_tok_p, phrases


def main() -> None:
    assert V35_ONNX.exists(), f"Missing {V35_ONNX}"
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    sess = ort.InferenceSession(str(V35_ONNX), providers=["CPUExecutionProvider"])
    th = 0.78

    probes = [json.loads(line) for line in PROBES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    probes_report = {}
    sample_highlights = []

    for mode in ["clean", "no_punct", "asr_homophone"]:
        rng = random.Random(20261224)
        tp = fp = pos_n = neg_n = hl_hit = 0
        for r in probes:
            t = str(r["text"])
            if mode == "no_punct":
                t = _PUNCT_RE.sub("", t)
            elif mode == "asr_homophone":
                t = _PUNCT_RE.sub("", t)
                for src, dst in _ASR_HOMOPHONES:
                    if src in t and rng.random() < 0.55:
                        t = t.replace(src, dst, 1)
            prob, max_tp, phrases = run_onnx_single(sess, tok, t)
            y = int(r["risk_label"])
            pred = 1 if prob >= th else 0
            if y == 1:
                pos_n += 1
                if pred == 1:
                    tp += 1
                if phrases:
                    hl_hit += 1
                if mode == "asr_homophone" and len(sample_highlights) < 8:
                    sample_highlights.append({
                        "text_asr": t[:85],
                        "risk_prob": round(prob, 4),
                        "ai_highlighted_phrases": phrases[:6],
                    })
            else:
                neg_n += 1
                if pred == 1:
                    fp += 1
        probes_report[mode] = {
            "tp": tp,
            "pos_n": pos_n,
            "recall": round(tp / max(1, pos_n), 4),
            "fp": fp,
            "neg_n": neg_n,
            "fpr": round(fp / max(1, neg_n), 4),
            "ai_highlight_cov": round(hl_hit / max(1, pos_n), 4),
        }

    # 600 条同口径盲测（与 v34_silentlens_audit.py 完全一致：random_state=42 各抽 300 条）
    df = pd.read_parquet(SPLIT_PARQUET)
    bl = df[df["split"] == "blind_test"]
    pos300 = bl[bl["risk_label"] == 1].sample(300, random_state=42)
    neg300 = bl[bl["risk_label"] == 0].sample(300, random_state=42)
    sub600 = pd.concat([pos300, neg300], ignore_index=True)

    b_tp = b_fp = b_hl_pos = b_hl_neg = b_hl_on_tp = 0
    t0 = time.perf_counter()
    for _, row in sub600.iterrows():
        t = str(row["text"])
        y = int(row["risk_label"])
        prob, _mt, phrases = run_onnx_single(sess, tok, t)
        pred = 1 if prob >= th else 0
        if y == 1:
            if pred == 1:
                b_tp += 1
                if phrases:
                    b_hl_on_tp += 1
            if phrases:
                b_hl_pos += 1
        else:
            if pred == 1:
                b_fp += 1
            if phrases:
                b_hl_neg += 1
    avg_ms = (time.perf_counter() - t0) * 1000.0 / len(sub600)

    old_v34 = json.loads(OLD_AUDIT_JSON.read_text(encoding="utf-8")) if OLD_AUDIT_JSON.exists() else {}
    report = {
        "onnx_path": str(V35_ONNX),
        "onnx_mb": round(V35_ONNX.stat().st_size / 1048576, 2),
        "avg_cpu_onnx_ms_per_sample": round(avg_ms, 2),
        "probes_40_v35_onnx": probes_report,
        "blind_600_v35_onnx": {
            "recall": round(b_tp / 300.0, 4),
            "fpr": round(b_fp / 300.0, 4),
            "ai_highlight_cov_all_pos": round(b_hl_pos / 300.0, 4),
            "ai_highlight_cov_on_detected_pos": round(b_hl_on_tp / max(1, b_tp), 4),
            "ai_highlight_fp_on_neg": round(b_hl_neg / 300.0, 4),
        },
        "v34_baseline_ref": old_v34.get("text_audit", {}),
        "sample_asr_highlights": sample_highlights,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
