#!/usr/bin/env python3
"""将 SilverEye v3-lite 全套三模态 ONNX 资产、WordPiece 词表与标定参数同步至 Android 工程。

执行内容：
1. 备份当前 android/app/src/main/assets/models/silvereye/ 至 checkpoints/android_assets_v2_backup/（仅首次）。
2. 复制 v3-lite 视觉 / 声学 / 文本 ONNX 至 Android assets/models/silvereye/。
3. 从 minirbt_v3_full/tokenizer/tokenizer.json 导出按 ID 0..21127 顺序排列的纯文本 vocab.txt。
4. 汇总三模态独立 calib 标定参数写入 calibration_v3.json（与 Kotlin CalibrationConfig 字段严格一致）。
5. 移除旧版 fusion_gate.onnx，确保端侧架构级双轨绝对物理隔离。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def export_vocab_txt(tokenizer_dir: Path, out_vocab_path: Path) -> int:
    """从 tokenizer.json（或已有 vocab.txt）导出严格按 token_id 顺序排列的 vocab.txt。"""
    src_vocab = tokenizer_dir / "vocab.txt"
    if src_vocab.exists():
        shutil.copy2(src_vocab, out_vocab_path)
        lines = out_vocab_path.read_text(encoding="utf-8").splitlines()
        return len(lines)

    tok_json = tokenizer_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"未找到 vocab.txt 或 tokenizer.json: {tokenizer_dir}")

    data = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab_dict = data.get("model", {}).get("vocab", {})
    if not vocab_dict:
        raise ValueError(f"tokenizer.json 中未包含 model.vocab: {tok_json}")

    max_id = max(int(v) for v in vocab_dict.values())
    ordered = [""] * (max_id + 1)
    for tok, idx in vocab_dict.items():
        ordered[int(idx)] = tok

    out_vocab_path.write_text("\n".join(ordered) + "\n", encoding="utf-8")
    return len(ordered)


def main() -> None:
    parser = argparse.ArgumentParser(description="同步 v3-lite 全套资产到 Android assets")
    parser.add_argument("--root", type=str, default=r"D:\SilverEye-Workspace")
    parser.add_argument("--vision-dir", type=str, default="checkpoints/v3_lite_candidates/v3_lite_full/vision")
    parser.add_argument("--audio-dir", type=str, default="checkpoints/v3_lite_candidates/v3_lite_full/audio")
    parser.add_argument("--text-dir", type=str, default="checkpoints/v3_text_candidates/minirbt_v3_full")
    parser.add_argument("--vision-mode", choices=["int8", "fp32", "fp16", "mm8"], default="fp32")
    parser.add_argument("--audio-mode", choices=["int8", "fp32", "fp16", "mm8"], default="fp32")
    parser.add_argument("--text-mode", choices=["int8", "fp32"], default="int8")
    parser.add_argument("--model-version", type=str, default="SilverEye-Base v3-lite")
    args = parser.parse_args()

    root = Path(args.root)
    v_dir = root / args.vision_dir
    a_dir = root / args.audio_dir
    t_dir = root / args.text_dir
    asset_dir = root / "android/app/src/main/assets/models/silvereye"
    backup_dir = root / "checkpoints/android_assets_v2_backup"

    v_onnx = v_dir / f"vision_branch_v3_{args.vision_mode}.onnx"
    a_onnx = a_dir / f"audio_branch_v3_{args.audio_mode}.onnx"
    t_onnx = t_dir / f"text_branch_v3_{args.text_mode}.onnx"
    v_sum_p = v_dir / "summary.json"
    a_sum_p = a_dir / "summary.json"
    t_sum_p = t_dir / "summary.json"

    for p in (v_onnx, a_onnx, t_onnx, v_sum_p, a_sum_p, t_sum_p):
        if not p.exists():
            raise FileNotFoundError(f"缺少必要资产文件: {p}")

    # 1. 首次自动备份旧版 v2 资产
    if not backup_dir.exists() and asset_dir.exists():
        shutil.copytree(asset_dir, backup_dir)
        print(f"[Backup] 已备份旧版 Android 资产至: {backup_dir}")

    asset_dir.mkdir(parents=True, exist_ok=True)

    # 2. 复制三模态 ONNX
    shutil.copy2(v_onnx, asset_dir / "vision_branch.onnx")
    shutil.copy2(a_onnx, asset_dir / "audio_branch.onnx")
    shutil.copy2(t_onnx, asset_dir / "text_branch.onnx")

    # 3. 导出标准 WordPiece vocab.txt（若源目录无 tokenizer 且端侧已有 vocab.txt 则直接复用）
    if (t_dir / "tokenizer").exists():
        n_vocab = export_vocab_txt(t_dir / "tokenizer", asset_dir / "vocab.txt")
    elif (asset_dir / "vocab.txt").exists():
        n_vocab = len((asset_dir / "vocab.txt").read_text(encoding="utf-8").splitlines())
    else:
        raise FileNotFoundError(f"未找到 tokenizer 且端侧无现有 vocab.txt: {t_dir}")

    # 4. 移除旧 fusion_gate.onnx（v3 双轨物理硬隔离）
    old_fusion = asset_dir / "fusion_gate.onnx"
    if old_fusion.exists():
        old_fusion.unlink()
        print("[Clean] 已移除旧版 fusion_gate.onnx（双轨绝对物理隔离）")

    # 5. 汇总三模态独立标定参数写入 calibration_v3.json
    v_sum = json.loads(v_sum_p.read_text(encoding="utf-8"))
    a_sum = json.loads(a_sum_p.read_text(encoding="utf-8"))
    t_sum = json.loads(t_sum_p.read_text(encoding="utf-8"))

    v_cal = v_sum.get("calib", {})
    a_cal = a_sum.get("calib", {})
    t_th = float(t_sum.get("calib_threshold", t_sum.get("calib", {}).get("th_risk", 0.60)))

    v_temp = float(v_cal.get("temperature", 1.0))
    v_alert = max(0.72, float(v_cal.get("th_alert", 0.72)))
    v_watch = max(0.48, float(v_cal.get("th_watch", 0.48)))

    a_temp = float(a_cal.get("temperature", 1.0))
    a_alert = max(0.68, float(a_cal.get("th_alert", 0.72)))
    a_watch = round(min(a_alert - 0.15, max(0.45, float(a_cal.get("th_watch", 0.48)))), 4)
    t_th = max(0.78, t_th)

    calib_v3 = {
        "modelVersion": args.model_version,
        "T_vs": round(v_temp, 4),
        "T_as": round(a_temp, 4),
        "T_vg": round(v_temp, 4),
        "T_ag": round(a_temp, 4),
        "T_j": 1.0,
        "th_m1_avg": round(0.5 * (v_alert + a_alert), 4),
        "th_m2_v": round(v_alert, 4),
        "th_m2_a": round(a_alert, 4),
        "th_m3_v": round(v_alert, 4),
        "th_m3_a": round(a_alert, 4),
        "th_m3_v_watch": round(v_watch, 4),
        "th_m3_a_watch": round(a_watch, 4),
        "th_text_risk": round(t_th, 4),
    }
    calib_path = asset_dir / "calibration_v3.json"
    calib_path.write_text(json.dumps(calib_v3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 6. 打印体积与校验摘要
    total_mb = 0.0
    print(f"\n=== Android v3-lite 资产同步完成 ({asset_dir}) ===")
    for name in ("vision_branch.onnx", "audio_branch.onnx", "text_branch.onnx", "vocab.txt", "calibration_v3.json"):
        p = asset_dir / name
        mb = p.stat().st_size / (1024 * 1024)
        total_mb += mb
        print(f"  {name:24s} : {mb:6.2f} MB")
    print(f"  WordPiece 词表条目       : {n_vocab}")
    print(f"  三模态核心资产总计       : {total_mb:6.2f} MB")
    print("  calibration_v3.json      :", json.dumps(calib_v3, ensure_ascii=False))


if __name__ == "__main__":
    main()
