#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SilverEye-Base v3.1 云端单卡 (vGPU-48G / RTX 4090 / 5090 / A100) 三档一键全训脚本
#   v3.1-pro  : DINOv2-Base+NPR / WavLM-12L / RBT3 (满血教师)
#   v3.1-mid  : DINOv2-Small+NPR / WavLM-6L / MiniRBT (SM8975 旗舰主力端侧)
#   v3.1-lite : ConvNeXt-Atto+NPR / AudioLite-ch40 / MiniRBT (极速轻量端侧)
# 全程开启 6006 实时监控 + 零 ConvInteger ONNX 门禁导出 + 断点续训
# ==============================================================================

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
export PATH="/root/miniconda3/bin:/opt/conda/bin:$PATH"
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

if [ -f "$WORK_DIR/silvereye_v31_cloud_bundle.tar" ] && [ ! -f "$WORK_DIR/03_splits_v3/vision_splits_v31.parquet" ]; then
    echo "=== [2/4] 解包 v3.1 三档数据与代码包... ==="
    tar -xf "$WORK_DIR/silvereye_v31_cloud_bundle.tar" -C "$WORK_DIR"
fi

echo "=== [3/4] 安全补齐缺失依赖（绝不覆盖预装 CUDA PyTorch）==="
python - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("timm", "timm"),
    ("transformers", "transformers"),
    ("cv2", "opencv-python-headless"),
    ("soundfile", "soundfile"),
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

echo "=== [4/4] 启动 SilverEye v3.1 三档全模态训练 (pro -> mid -> lite) ==="
RUN_NAME="${RUN_NAME:-v31_three_tiers}"
python -u "$WORK_DIR/scripts/v31_train_all_tiers.py" \
    --data-root "$WORK_DIR" \
    --out-root "$WORK_DIR/checkpoints/v31_runs/$RUN_NAME" \
    --tiers "${TIERS:-pro,mid,lite}" \
    --stages "${STAGES:-vision,audio,text}" \
    --resume \
    --monitor-port "${MONITOR_PORT:-6006}" \
    --num-workers "${NUM_WORKERS:-8}" \
    --pro-vis-epochs "${PRO_VIS_EPOCHS:-8}" \
    --mid-vis-epochs "${MID_VIS_EPOCHS:-10}" \
    --lite-vis-epochs "${LITE_VIS_EPOCHS:-12}" \
    --pro-aud-epochs "${PRO_AUD_EPOCHS:-6}" \
    --mid-aud-epochs "${MID_AUD_EPOCHS:-10}" \
    --lite-aud-epochs "${LITE_AUD_EPOCHS:-14}" \
    --text-epochs "${TEXT_EPOCHS:-3}" \
    "$@" 2>&1 | tee -a "$WORK_DIR/reports/v31_cloud_${RUN_NAME}.log"

echo ""
echo "=== 自动打包三档全部 9 个模型产物方便单文件回拉 ==="
tar -czf "$WORK_DIR/silvereye_v31_trained_${RUN_NAME}.tar.gz" \
    -C "$WORK_DIR" \
    "checkpoints/v31_runs/$RUN_NAME" \
    "reports/v31_three_tiers_summary.json" \
    "reports/v31_live" \
    "reports/v31_cloud_${RUN_NAME}.log" 2>/dev/null || true
ls -lh "$WORK_DIR/silvereye_v31_trained_${RUN_NAME}.tar.gz" 2>/dev/null || true
echo "========================================================================"
echo "[全部三档训练完成] 下载此单文件回本地即可："
echo "  $WORK_DIR/silvereye_v31_trained_${RUN_NAME}.tar.gz"
echo "========================================================================"
