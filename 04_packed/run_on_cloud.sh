#!/usr/bin/env bash
set -euo pipefail

# 银龄慧眼（SilverEye-Base）云端强卡一键满载训练脚本
# 适用：AutoDL / RTX 4090 / RTX 5090 / RTX PRO 6000 / H800

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
export SILVEREYE_ROOT="$WORK_DIR"
export HF_HOME="$WORK_DIR/.cache/huggingface"
export TORCH_HOME="$WORK_DIR/.cache/torch"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$WORK_DIR/reports" "$WORK_DIR/checkpoints"

echo "=== GPU 环境自检 ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

if [ -f "$WORK_DIR/silvereye_cloud_bundle.tar" ] && [ ! -d "$WORK_DIR/03_splits" ]; then
    echo "[1/3] 解包高速数据与代码包..."
    tar -xf "$WORK_DIR/silvereye_cloud_bundle.tar" -C "$WORK_DIR"
fi

echo "[2/3] 安全补齐缺失依赖（绝不覆盖预装 CUDA PyTorch）..."
python - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("timm", "timm"),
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

echo "[3/3] 启动三阶段自动接力完整训练（默认开启 Epoch 级断点续训 + 6006 实时 Web 监控面板）..."
echo "  -> 云端平台（如 AutoDL）：直接点控制台【自定义服务 (6006端口)】即可公网实时看训练曲线与参数！"
echo "  -> 无 6006 端口映射的机器：改用 ENABLE_TUNNEL=1 bash run_on_cloud.sh 自动生成免费 HTTPS 公网链接！"
echo "  -> 中途断网/抢占重启：直接重新执行 bash run_on_cloud.sh 即可从最近 Epoch 自动续训（加 --fresh 从头重训）！"

EXTRA_FLAGS=()
if [ "${ENABLE_TUNNEL:-0}" = "1" ]; then
    EXTRA_FLAGS+=(--public-tunnel)
fi

python "$WORK_DIR/scripts/train_silvereye_base.py" \
    --data-root "$WORK_DIR" \
    --resume \
    --monitor-port "${MONITOR_PORT:-6006}" \
    --vision-pretrained \
    --vision-epochs 12 \
    --audio-epochs 15 \
    --text-epochs 8 \
    --fusion-epochs 6 \
    --batch-size 128 \
    --num-workers 8 \
    "${EXTRA_FLAGS[@]}" "$@" 2>&1 | tee -a "$WORK_DIR/reports/cloud_train.log"

echo ""
echo "[完成] 关键产物位于：$WORK_DIR/checkpoints/ 与 $WORK_DIR/reports/"
ls -lh "$WORK_DIR/checkpoints/" "$WORK_DIR/checkpoints/onnx_export/" "$WORK_DIR/reports/" 2>/dev/null || true
