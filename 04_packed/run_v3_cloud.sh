#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SilverEye-Base v3.0 云端单卡 RTX 4090 / 5090 / A100 方案 B 一键全模态训练脚本
# 视觉 (ConvNeXt-Small + NPR) -> 声学 (WavLM-Base-Plus + 频谱) -> 文本 (RBT3 38M)
# 全程开启 6006 实时 Web 监控面板 + 模态级断点续训 + 自动导出 FP32/INT8 ONNX
# ==============================================================================

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
export PATH="/root/miniconda3/bin:/opt/conda/bin:$PATH"
if [ -f /etc/network_turbo ]; then
    echo "=== 开启 AutoDL 学术加速 ==="
    source /etc/network_turbo || true
fi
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
