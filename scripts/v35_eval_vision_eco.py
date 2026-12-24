#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静鉴（SilentLens v3.5）视觉端侧 FP16 ONNX 真机截图与验证集同口径测试脚本。

对比旧版 `android/app/src/main/assets/models/vision_branch.onnx`（v3.2-mid）与新版
`checkpoints/v35_vision/v35_mid/vision/vision_branch_v35_fp16.onnx`（v3.5-mid）：
  1. 递归零 `ConvInteger` 硬门禁；
  2. 本地 10 张真机截图 (`02_cleaned_v3/eco_val/*.jpg`) 的“正常后期定心丸”触发率与 Top-3 后期分布；
  3. 16x16 局部伪造热力图 (`patch_risk_map`) 空间定位聚焦度（假图 Top-16% vs 真图均值分离度）；
  4. CPU 单帧端侧推理耗时与与验证集同口径 AUC / 视频帧误报率。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SilverEye-Workspace")
sys.path.insert(0, str(ROOT / "scripts"))
from v3_train_cloud_all import MEAN_RGB, STD_RGB, VISION_EFFECTS

V35_ONNX = ROOT / "checkpoints/v35_vision/v35_mid/vision/vision_branch_v35_fp16.onnx"
V35_SUMMARY = ROOT / "checkpoints/v35_vision/v35_mid/vision/summary.json"
OLD_ONNX = ROOT / "android/app/src/main/assets/models/silvereye/vision_branch.onnx"
ECO_DIR = ROOT / "02_cleaned_v3/eco_val"
SPLITS_PQ = ROOT / "03_splits_v3/vision_splits_v35.parquet"
OUT_JSON = ROOT / "reports/v35_vision_vs_v34_onnx_audit.json"

EFFECT_ZH = [
    "无明显后期",
    "轻度美颜",
    "中度美颜",
    "重度美颜",
    "调色滤镜",
    "2D贴纸",
    "瘦脸形变",
    "清晰度锐化",
    "背景虚化",
    "花字压缩",
    "综合后期",
]


def count_conv_int(onnx_path: Path) -> int:
    m = onnx.load(str(onnx_path), load_external_data=False)

    def _c(g) -> int:
        n = sum(1 for x in g.node if x.op_type == "ConvInteger")
        for x in g.node:
            for a in x.attribute:
                if a.g and a.g.node:
                    n += _c(a.g)
                for sg in a.graphs:
                    n += _c(sg)
        return n

    return _c(m.graph)


def preprocess(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))))


def eval_eco_folder(sess: ort.InferenceSession, temp: float = 1.0, th_watch: float = 0.45) -> Dict[str, Any]:
    imgs = sorted(ECO_DIR.glob("*.jpg"))
    details = []
    reassurance_hits = 0
    for p in imgs:
        x = preprocess(p)
        outs = sess.run(None, {"img": x})
        ai_prob = sigmoid(float(outs[1][0]) / temp)
        eff_probs = softmax(outs[2][0].astype(np.float32))
        top_idx = int(np.argmax(eff_probs))
        top_conf = float(eff_probs[top_idx])
        top3 = sorted(
            [(EFFECT_ZH[i], round(float(eff_probs[i]), 4)) for i in range(len(EFFECT_ZH))],
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        reassurance = (top_idx != 0) and (top_conf >= 0.55) and (ai_prob < th_watch)
        if reassurance:
            reassurance_hits += 1
        item: Dict[str, Any] = {
            "file": p.name,
            "ai_prob": round(ai_prob, 4),
            "top_effect": EFFECT_ZH[top_idx],
            "top_effect_conf": round(top_conf, 4),
            "reassurance_triggered": reassurance,
            "top3_effects": top3,
        }
        if len(outs) >= 5:
            pmap = 1.0 / (1.0 + np.exp(-np.clip(outs[4][0].astype(np.float32), -40.0, 40.0)))
            item["patch_map_max"] = round(float(np.max(pmap)), 4)
            item["patch_map_mean"] = round(float(np.mean(pmap)), 4)
        details.append(item)
    return {
        "total": len(imgs),
        "non_source_effect_count": sum(1 for d in details if d["top_effect"] != "无明显后期"),
        "reassurance_triggered_count": reassurance_hits,
        "details": details,
    }


def main() -> None:
    assert V35_ONNX.exists(), f"Missing {V35_ONNX}"
    sum_data = json.loads(V35_SUMMARY.read_text(encoding="utf-8")) if V35_SUMMARY.exists() else {}
    calib = sum_data.get("calib", {"temperature": 1.0, "th_alert": 0.72, "th_watch": 0.45})

    v35_conv_int = count_conv_int(V35_ONNX)
    assert v35_conv_int == 0, f"ConvInteger found: {v35_conv_int}"

    sess35 = ort.InferenceSession(str(V35_ONNX), providers=["CPUExecutionProvider"])
    # 测单帧延迟
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(3):
        sess35.run(None, {"img": dummy})
    t0 = time.perf_counter()
    for _ in range(15):
        sess35.run(None, {"img": dummy})
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    eco_v35 = eval_eco_folder(sess35, temp=float(calib.get("temperature", 1.0)), th_watch=float(calib.get("th_watch", 0.45)))
    eco_old = None
    if OLD_ONNX.exists():
        sess_old = ort.InferenceSession(str(OLD_ONNX), providers=["CPUExecutionProvider"])
        eco_old = eval_eco_folder(sess_old, temp=1.65, th_watch=0.45)

    # 抽样验证集 200 张测 ONNX FP16 实盘 AUC 与热力图真/假聚焦分离度
    val_onnx = {}
    if SPLITS_PQ.exists():
        df = pd.read_parquet(SPLITS_PQ)
        val_df = df[df["split"] == "val"]
        sub = val_df.sample(min(240, len(val_df)), random_state=42)
        ys, ps, map_top_real, map_top_fake = [], [], [], []
        for _, r in sub.iterrows():
            p = ROOT / str(r["file_path"]).replace("\\", "/")
            if not p.exists():
                continue
            outs = sess35.run(None, {"img": preprocess(p)})
            prob = sigmoid(float(outs[1][0]) / float(calib.get("temperature", 1.0)))
            ys.append(int(r["label"]))
            ps.append(prob)
            if len(outs) >= 5:
                pmap = 1.0 / (1.0 + np.exp(-np.clip(outs[4][0].astype(np.float32), -40.0, 40.0)))
                top_val = float(np.mean(np.sort(pmap.reshape(-1))[-41:]))
                if int(r["label"]) == 1:
                    map_top_fake.append(top_val)
                else:
                    map_top_real.append(top_val)
        if len(set(ys)) == 2:
            val_onnx = {
                "samples": len(ys),
                "onnx_fp16_auc": round(float(roc_auc_score(ys, ps)), 4),
                "heatmap_top16_real_mean": round(float(np.mean(map_top_real)) if map_top_real else 0.0, 4),
                "heatmap_top16_fake_mean": round(float(np.mean(map_top_fake)) if map_top_fake else 0.0, 4),
            }

    report = {
        "v35_onnx_path": str(V35_ONNX),
        "v35_onnx_mb": round(V35_ONNX.stat().st_size / 1048576, 2),
        "conv_integer_count": v35_conv_int,
        "cpu_fp16_latency_ms": round(lat_ms, 2),
        "calib": calib,
        "val_sample_onnx_fp16": val_onnx,
        "eco_val_10_v35": eco_v35,
        "eco_val_10_v34_old": eco_old,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
