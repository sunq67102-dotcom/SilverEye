#!/usr/bin/env python3
"""通用本地图片目录 ONNX 横向复测脚本（用于对比 v3.1 vs v3.2 在真实手机截图上的假阳性率）。

注意：本脚本不硬编码任何私人图片路径，所有待测目录均通过命令行 --img-dir 传入。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def load_img_tensor(p: Path, img_size: int = 224) -> np.ndarray:
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def load_center_roi_tensor(p: Path, img_size: int = 224) -> np.ndarray:
    """模拟端侧竖屏短视频中央主画面 ROI（去掉顶部 15% 状态栏与底部 28% UI/字幕区）。"""
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = rgb.size
        if h > w * 1.3:
            rgb = rgb.crop((0, int(h * 0.15), w, int(h * 0.72)))
        rgb = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
    x = (np.asarray(rgb, dtype=np.float32) / 255.0 - MEAN_RGB) / STD_RGB
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def load_calib(onnx_path: Path) -> Tuple[float, float]:
    sp = onnx_path.parent / "summary.json"
    if sp.exists():
        try:
            d = json.loads(sp.read_text(encoding="utf-8"))
            c = d.get("calib", {})
            return float(c.get("temperature", 1.0)), float(c.get("th_alert", 0.5))
        except Exception:
            pass
    return 1.0, 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description="对比多档视觉 ONNX 在本地实拍图目录上的误报表现")
    parser.add_argument("--img-dir", type=str, required=True, help="待测图片目录")
    parser.add_argument("--pattern", type=str, default="*.jpg", help="文件名通配符")
    parser.add_argument("--model", action="append", required=True, help="格式: label=path/to/model.onnx")
    parser.add_argument("--mode", choices=["full", "roi", "both"], default="both")
    args = parser.parse_args()

    imgs = sorted(Path(args.img_dir).glob(args.pattern))
    if not imgs:
        raise SystemExit(f"未找到匹配图片: {args.img_dir}/{args.pattern}")
    print(f"Loaded {len(imgs)} images from {args.img_dir} (pattern={args.pattern})\n")

    models: List[Tuple[str, ort.InferenceSession, float, float]] = []
    for spec in args.model:
        name, path_s = spec.split("=", 1)
        p = Path(path_s)
        if not p.exists():
            print(f"[SKIP] {name}: not found -> {p}")
            continue
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        temp, th = load_calib(p)
        models.append((name, sess, temp, th))
        print(f"[MODEL] {name:12s} | T={temp:.3f} th_alert={th:.3f} | {p.name}")
    print()

    modes = ["full", "roi"] if args.mode == "both" else [args.mode]
    for mode in modes:
        print(f"=== Mode: {mode.upper()} ===")
        header = f"{'idx':>3s}  " + "  ".join(f"{m[0]:>12s}" for m in models)
        print(header)
        print("-" * len(header))
        scores: Dict[str, List[float]] = {m[0]: [] for m in models}
        for i, ip in enumerate(imgs, 1):
            x = load_img_tensor(ip) if mode == "full" else load_center_roi_tensor(ip)
            vals = []
            for name, sess, temp, th in models:
                logit = float(sess.run(None, {"img": x})[1][0])
                prob = sigmoid(logit / temp)
                scores[name].append(prob)
                flag = "!" if prob >= th else " "
                vals.append(f"{prob:10.3f}{flag} ")
            print(f"{i:3d}  " + "  ".join(vals))
        print("-" * len(header))
        summary_line = f"{'FPR':>3s}  "
        for name, _, _, th in models:
            arr = np.array(scores[name])
            fpr = float((arr >= th).mean())
            fp_cnt = int((arr >= th).sum())
            summary_line += f"{fp_cnt:2d}/{len(arr)} ({fpr:4.0%})  "
        print(summary_line)
        mean_line = f"{'AVG':>3s}  " + "  ".join(f"{np.mean(scores[m[0]]):11.3f} " for m in models)
        print(mean_line + "\n")


if __name__ == "__main__":
    main()
