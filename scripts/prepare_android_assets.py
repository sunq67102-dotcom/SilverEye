"""
Android 全离线模型资产一键准备脚本（SilverEye-Base v2.1 INT8 + PP-OCRv4 Mobile + Paraformer-zh-small INT8）。
执行后自动：
  1. 将 checkpoints/onnx_export/ 下 4 个 FP32 子图动态量化为 INT8（~10.5 MB）并同步写入 calibration_v2.json；
  2. 从开源镜像拉取 PP-OCRv4 Mobile ONNX（det + rec + 6623 词典）与 Paraformer-zh-small INT8 ONNX；
  3. 写入 android/app/src/main/assets/models/ 供 Gradle 零压缩打包进离线 APK。
"""
import json
import shutil
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
import silvereye.env_config  # noqa: F401  确保缓存隔离到工作区 .cache 且启用镜像

import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    fp32_dir = WS / "checkpoints" / "onnx_export"
    int8_dir = WS / "checkpoints" / "onnx_export_int8"
    int8_dir.mkdir(parents=True, exist_ok=True)

    assets_root = WS / "android" / "app" / "src" / "main" / "assets" / "models"
    se_dir = assets_root / "silvereye"
    ocr_dir = assets_root / "ocr"
    asr_dir = assets_root / "asr"
    for d in (se_dir, ocr_dir, asr_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. SilverEye-Base 4 子图动态 INT8 量化与部署
    total_int8 = 0.0
    for fn in ("vision_branch.onnx", "audio_branch.onnx", "text_branch.onnx", "fusion_gate.onnx"):
        src = fp32_dir / fn
        dst = int8_dir / fn
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
        sz = dst.stat().st_size / (1024 * 1024)
        total_int8 += sz
        shutil.copy2(dst, se_dir / fn)
        print(f"[SilverEye INT8] {fn:20s} -> {sz:.2f} MB")
    print(f"[SilverEye INT8 TOTAL] {total_int8:.2f} MB")

    sum_path = WS / "reports" / "full_train_summary.json"
    if sum_path.exists():
        js = json.loads(sum_path.read_text(encoding="utf-8"))
        cal_out = {"modelVersion": js.get("model_version", "SilverEye-Base v2.1"), **js["calibration"]}
        (se_dir / "calibration_v2.json").write_text(json.dumps(cal_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Calibration] Synced {cal_out['modelVersion']} -> {se_dir / 'calibration_v2.json'}")

    # 2. 开源中文 OCR（PP-OCRv4 Mobile ONNX）与 ASR（Paraformer-zh-small INT8 ONNX）
    downloads = [
        ("SWHL/RapidOCR", "PP-OCRv4/ch_PP-OCRv4_det_infer.onnx", ocr_dir / "ch_PP-OCRv4_det_infer.onnx"),
        ("SWHL/RapidOCR", "PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx", ocr_dir / "ch_PP-OCRv4_rec_infer.onnx"),
        ("csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09", "model.int8.onnx", asr_dir / "paraformer_zh_small_int8.onnx"),
        ("csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09", "tokens.txt", asr_dir / "tokens.txt"),
    ]
    for repo, remote_fn, local_dst in downloads:
        if not local_dst.exists():
            p = hf_hub_download(repo, remote_fn)
            shutil.copy2(p, local_dst)
        print(f"[Asset OK] {local_dst.relative_to(assets_root)} ({local_dst.stat().st_size / 1024 / 1024:.2f} MB)")

    keys_dst = ocr_dir / "ppocr_keys_v1.txt"
    if not keys_dst.exists():
        sess = ort.InferenceSession(str(ocr_dir / "ch_PP-OCRv4_rec_infer.onnx"), providers=["CPUExecutionProvider"])
        chars = sess.get_modelmeta().custom_metadata_map.get("character", "")
        assert chars, "Failed to extract character dictionary from PP-OCRv4 rec ONNX"
        keys_dst.write_text(chars, encoding="utf-8")
        print(f"[OCR Keys] Extracted {len(chars.splitlines())} chars -> {keys_dst}")


if __name__ == "__main__":
    main()
