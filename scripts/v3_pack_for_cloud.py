"""
SilverEye-Base v3.0 云端强卡（RTX 4090 / 5090 / A100 / H800）精准打包与一键启动脚本生成器。

特性：
  1. 严格按 03_splits_v3/{vision,audio,text}_splits_v3.parquet 的精确文件清单打包（100% 零遗漏、零废文件，总大小仅 ~3.35 GB）；
  2. 自动剔除 10 张本地私人手机截图（02_cleaned_v3/eco_val），遵守隐私不外传规范；
  3. 同步打入全部 v3 代码（src/、scripts/v3_*、03_splits_v3/、reports/v3_*_audit.json）；
  4. 生成云端一键启动脚本 04_packed/run_v3_cloud.sh（内置 AutoDL/阿里云 6006 实时面板、hf-mirror 加速拉取强底座、安全补齐依赖不覆盖 CUDA PyTorch、断点续训与结束后自动保活 6006 面板）。
"""
import hashlib
import json
import tarfile
import time
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\SilverEye-Workspace")
PACK_DIR = ROOT / "04_packed"
PACK_DIR.mkdir(parents=True, exist_ok=True)

RUN_V3_SH = r"""#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SilverEye-Base v3.0 云端单卡 RTX 4090 / 5090 / A100 方案 B 一键全模态训练脚本
# 视觉 (ConvNeXt-Small + NPR) -> 声学 (WavLM-Base-Plus + 频谱) -> 文本 (RBT3 38M)
# 全程开启 6006 实时 Web 监控面板 + 模态级断点续训 + 自动导出 FP32/INT8 ONNX
# ==============================================================================

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
export SILVEREYE_ROOT="$WORK_DIR"
export HF_HOME="$WORK_DIR/.cache/huggingface"
export TORCH_HOME="$WORK_DIR/.cache/torch"
export TEMP="$WORK_DIR/.cache/tmp"
export TMP="$WORK_DIR/.cache/tmp"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TEMP" "$WORK_DIR/reports" "$WORK_DIR/checkpoints"

echo "=== [1/4] GPU 与环境自检 ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

if [ -f "$WORK_DIR/silvereye_v3_cloud_bundle.tar" ] && [ ! -d "$WORK_DIR/03_splits_v3" ]; then
    echo "=== [2/4] 解包 v3 高速数据与代码包 (~3.35 GB, 约 15 秒)... ==="
    tar -xf "$WORK_DIR/silvereye_v3_cloud_bundle.tar" -C "$WORK_DIR"
fi

echo "=== [3/4] 安全补齐缺失依赖（绝不覆盖预装 CUDA PyTorch）==="
python - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("timm", "timm"),
    ("transformers", "transformers"),
    ("cv2", "opencv-python-headless"),
    ("soundfile", "soundfile"),
    ("librosa", "librosa"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("pyarrow", "pyarrow"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("tqdm", "tqdm"),
]
missing = [pip_name for mod, pip_name in pkgs if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing missing packages:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *missing])
else:
    print("All required Python packages already installed.")
PY

echo "=== [4/4] 启动 SilverEye v3 方案 B 三模态满血训练（6006 实时面板已开启）==="
echo "  -> AutoDL / 恒源云等平台：直接点击控制台【自定义服务 (6006 端口)】即可实时看三科曲线与 GPU！"
echo "  -> 若平台无 6006 映射：运行 ENABLE_TUNNEL=1 bash run_v3_cloud.sh 自动生成免费 HTTPS 公网面板链接！"
echo "  -> 中途断网/抢占重启：重新执行 bash run_v3_cloud.sh 自动跳过已完成模态继续接力！"
echo "  -> 只训单科示例：bash run_v3_cloud.sh --stages vision 或 --stages audio 或 --stages text"

EXTRA_FLAGS=()
if [ "${ENABLE_TUNNEL:-0}" = "1" ]; then
    EXTRA_FLAGS+=(--public-tunnel)
fi

RUN_NAME="${RUN_NAME:-v3_planB_4090}"
python -u "$WORK_DIR/scripts/v3_train_cloud_all.py" \
    --data-root "$WORK_DIR" \
    --run-name "$RUN_NAME" \
    --stages "${STAGES:-vision,audio,text}" \
    --resume \
    --monitor-port "${MONITOR_PORT:-6006}" \
    --num-workers "${NUM_WORKERS:-8}" \
    --vision-backbone "${VISION_BACKBONE:-convnext_small.fb_in22k_ft_in1k}" \
    --vision-epochs "${VISION_EPOCHS:-10}" \
    --vision-batch-size "${VISION_BS:-64}" \
    --audio-backbone "${AUDIO_BACKBONE:-microsoft/wavlm-base-plus}" \
    --audio-epochs "${AUDIO_EPOCHS:-10}" \
    --audio-batch-size "${AUDIO_BS:-32}" \
    --text-backbone "${TEXT_BACKBONE:-hfl/rbt3}" \
    --text-epochs "${TEXT_EPOCHS:-6}" \
    --text-batch-size "${TEXT_BS:-64}" \
    "${EXTRA_FLAGS[@]}" "$@" 2>&1 | tee -a "$WORK_DIR/reports/v3_cloud_${RUN_NAME}.log"

echo ""
echo "=== 自动打包训练产物方便下载回本地 ==="
tar -czf "$WORK_DIR/silvereye_v3_trained_${RUN_NAME}.tar.gz" \
    -C "$WORK_DIR" \
    "checkpoints/v3_cloud_candidates/$RUN_NAME" \
    "reports/v3_cloud_summary_${RUN_NAME}.json" \
    "reports/v3_cloud_live_${RUN_NAME}" \
    "reports/v3_cloud_${RUN_NAME}.log" 2>/dev/null || true
ls -lh "$WORK_DIR/silvereye_v3_trained_${RUN_NAME}.tar.gz" 2>/dev/null || true
echo "========================================================================"
echo "[全部训练完成] 直接下载此单文件回本地即可："
echo "  $WORK_DIR/silvereye_v3_trained_${RUN_NAME}.tar.gz"
echo "========================================================================"
"""


def main():
    t0 = time.time()
    bundle_path = PACK_DIR / "silvereye_v3_cloud_bundle.tar"
    seen_arc: set[str] = set()
    skipped_private = 0
    total_files = 0
    total_bytes = 0

    def add_file(tar: tarfile.TarFile, full: Path):
        nonlocal total_files, total_bytes
        if not full.exists() or not full.is_file():
            raise FileNotFoundError(f"Missing required file for bundle: {full}")
        arc = full.relative_to(ROOT).as_posix()
        if arc in seen_arc:
            return
        seen_arc.add(arc)
        tar.add(full, arcname=arc)
        total_files += 1
        total_bytes += full.stat().st_size

    print(f"[PACK] 正在创建 v3 精准云端单文件包: {bundle_path}", flush=True)
    with tarfile.open(bundle_path, "w") as tar:
        # 1. 核心代码与监控面板
        for p in (ROOT / "src").rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                add_file(tar, p)
        # 2. v3 全部训练/评测/工具脚本
        for fn in [
            "v3_train_cloud_all.py",
            "v3_train_text.py",
            "v3_realworld_eval.py",
            "run_v3_iteration.py",
        ]:
            fp = ROOT / "scripts" / fn
            if fp.exists():
                add_file(tar, fp)
        # 3. 三模态 v3 正式切分表与 40 条对抗探针（不包含私人截图数据文件）
        for p in (ROOT / "03_splits_v3").iterdir():
            if p.is_file():
                add_file(tar, p)
        # 4. 审计报告（便于云端溯源）
        for fn in ["v3_dedup_audit.json", "v3_text_dedup_audit.json"]:
            fp = ROOT / "reports" / fn
            if fp.exists():
                add_file(tar, fp)

        # 5. 精确按视觉 & 声学 parquet 引用打包媒体文件（严格剔除 eco_val 10 张私人手机截图）
        for pq_name in ("vision_splits_v3.parquet", "audio_splits_v3.parquet"):
            df = pd.read_parquet(ROOT / "03_splits_v3" / pq_name)
            uniq_paths = df["file_path"].unique().tolist()
            added_here = 0
            for raw_p in uniq_paths:
                norm_p = str(raw_p).replace("\\", "/")
                if "eco_val/" in norm_p or norm_p.startswith("02_cleaned_v3/eco_val"):
                    skipped_private += 1
                    continue
                fp = Path(norm_p) if Path(norm_p).is_absolute() else (ROOT / norm_p)
                add_file(tar, fp)
                added_here += 1
                if added_here % 10000 == 0:
                    print(f"  [{pq_name}] packed {added_here}/{len(uniq_paths)}...", flush=True)
            print(f"  [{pq_name}] 完成打包 {added_here} 个媒体文件", flush=True)

    sh_path = PACK_DIR / "run_v3_cloud.sh"
    sh_path.write_text(RUN_V3_SH, encoding="utf-8", newline="\n")

    bundle_gb = bundle_path.stat().st_size / (1024 ** 3)
    manifest = {
        "bundle_path": str(bundle_path),
        "launcher_path": str(sh_path),
        "total_files": total_files,
        "skipped_private_screenshots": skipped_private,
        "bundle_size_gb": round(bundle_gb, 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (PACK_DIR / "v3_bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[PACK DONE] 总文件数={total_files:,} | 跳过私人截图={skipped_private} | 包体={bundle_gb:.2f} GB | 耗时={manifest['elapsed_sec']}s", flush=True)
    print(f"  云端包  : {bundle_path}", flush=True)
    print(f"  启动脚本: {sh_path}", flush=True)


if __name__ == "__main__":
    main()
