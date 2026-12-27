#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 静鉴（SilentLens v3.5）AutoDL 4090 一键双任务云端训练与实时驾驶舱启动脚本
#   任务 A（方向 2）：声学 v3.5 (WavLM-12L Pro -> 6L Mid + 24槽时序定位 + 7大盲测PK)
#   任务 B（方向 3）：视频时序运动伪影头 Temporal-Diff v3.5 (AEGIS Sora/Kling OOD消融)
#   全程支持：分片级断点续传 + Epoch 级断点续训 + 6006 实时监控驾驶舱（手机/电脑直看）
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
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$HF_HOME/hub" "$TORCH_HOME" "$TEMP" "$WORK_DIR/reports/v35_cloud_cockpit" "$WORK_DIR/checkpoints"

# 若存在历史失效代理环境变量则清空，直连 hf-mirror.com 与清华 PyPI 镜像
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

echo "=== [1/7] GPU 与环境自检 ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

# 解包上传包（如尚未解包）
if [ -f "$WORK_DIR/silentlens_v35_autodl_upload.tar.gz" ] && [ ! -f "$WORK_DIR/scripts/v35_train_audio.py" ]; then
    echo "=== [2/7] 解包静鉴 v3.5 云端种子包 ==="
    tar -xzf "$WORK_DIR/silentlens_v35_autodl_upload.tar.gz" -C "$WORK_DIR"
fi

echo "=== [3/7] 安全补齐缺失依赖（不覆盖预装 CUDA PyTorch）==="
python - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("transformers", "transformers"),
    ("huggingface_hub", "huggingface_hub"),
    ("soundfile", "soundfile"),
    ("scipy", "scipy"),
    ("cv2", "opencv-python-headless"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("pyarrow", "pyarrow"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("edge_tts", "edge-tts"),
]
missing = []
for mod, pip_name in pkgs:
    if importlib.util.find_spec(mod) is None:
        missing.append(pip_name)
if missing:
    print("Installing missing packages:", missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--trusted-host", "pypi.tuna.tsinghua.edu.cn", *missing])
else:
    print("All required packages already installed.", flush=True)
PY

echo "=== [4/7] 启动 SilentLens v3.5 专属 6006 实时监控驾驶舱（常驻后台，断点不丢曲线）==="
PORT="${MONITOR_PORT:-6006}"
pkill -f "v35_cockpit.py" 2>/dev/null || true
nohup python -u "$WORK_DIR/src/silvereye/v35_cockpit.py" \
    --state-dir "$WORK_DIR/reports/v35_cloud_cockpit" \
    --port "$PORT" > "$WORK_DIR/reports/v35_cockpit_server.log" 2>&1 &
sleep 1
echo ">>> 实时驾驶舱已启动！在 AutoDL 控制台点击【自定义服务 (端口 $PORT)】即可随时查看曲线、GPU与盲测PK大表 <<<"

echo "=== [5/7] 预热 microsoft/wavlm-base-plus 主干（ModelScope 优先 -> HF 镜像兜底）==="
python - <<'PY'
import os
from huggingface_hub import snapshot_download
repo = "microsoft/wavlm-base-plus"
print(f"[Warmup] 校验/缓存 {repo} ...", flush=True)
snapshot_download(repo_id=repo, allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin", "model.safetensors"])
print(f"[Warmup] {repo} 已就绪！", flush=True)
PY

# 错误兜底：任何阶段中断自动标记面板状态为 error（提醒可随时一键续训）
trap 'python -c "import sys; sys.path.insert(0,\"$WORK_DIR/src\"); from pathlib import Path; from silvereye.v35_cockpit import CockpitClient; CockpitClient(Path(\"$WORK_DIR/reports/v35_cloud_cockpit\")).finish(\"error\", \"训练中断：重跑本脚本自动从最新 Epoch 断点无缝续训\")" 2>/dev/null || true' ERR

echo "=== [6/7] 阶段 1–4：声学 v3.5 零泄露数据准备 -> Pro-12L -> Mid-6L + 24槽热力 -> 7大盲测 PK ==="
python -u "$WORK_DIR/scripts/v35_prepare_audio_data.py" \
    --data-root "$WORK_DIR" \
    --cfad-per-shard "${CFAD_PER_SHARD:-2200}" \
    --itw-per-shard "${ITW_PER_SHARD:-1800}" \
    --aishell-speakers "${AISHELL_SPEAKERS:-14}" \
    --effects-per-class "${EFFECTS_PER_CLASS:-550}" \
    --edge-tts-n "${EDGE_TTS_N:-120}" 2>&1 | tee -a "$WORK_DIR/reports/v35_autodl_run.log"

python -u "$WORK_DIR/scripts/v35_train_audio.py" \
    --data-root "$WORK_DIR" \
    --out-root "$WORK_DIR/checkpoints/v35_audio" \
    --tiers "${AUDIO_TIERS:-pro,mid}" \
    --pro-epochs "${AUDIO_PRO_EPOCHS:-10}" \
    --mid-epochs "${AUDIO_MID_EPOCHS:-10}" \
    --pro-bs "${AUDIO_PRO_BS:-48}" \
    --mid-bs "${AUDIO_MID_BS:-64}" \
    --num-workers "${NUM_WORKERS:-6}" \
    --resume 2>&1 | tee -a "$WORK_DIR/reports/v35_autodl_run.log"

echo "=== [7/7] 阶段 5–7：AEGIS 视频特征断点抽取 -> 时序运动头 Temporal-Diff v3.5 -> Sora/Kling OOD 消融 ==="
python -u "$WORK_DIR/scripts/v35_train_video_temporal.py" \
    --data-root "$WORK_DIR" \
    --out-dir "$WORK_DIR/checkpoints/v35_video_temporal" \
    --epochs "${VIDEO_TEMP_EPOCHS:-25}" \
    --batch-size "${VIDEO_TEMP_BS:-64}" \
    --max-train-videos "${MAX_TRAIN_VIDEOS:-4800}" \
    --resume 2>&1 | tee -a "$WORK_DIR/reports/v35_autodl_run.log"

python -c "import sys; sys.path.insert(0,'$WORK_DIR/src'); from pathlib import Path; from silvereye.v35_cockpit import CockpitClient; CockpitClient(Path('$WORK_DIR/reports/v35_cloud_cockpit')).finish('done', '声学 v3.5 + 视频时序头全部完成并已打包！')"

echo ""
echo "=== 自动打包回拉单文件（仅含最终 ONNX 权重 + 全部零泄露审计与盲测报告，极小秒下！）==="
tar -czf "$WORK_DIR/silentlens_v35_autodl_artifacts.tar.gz" \
    -C "$WORK_DIR" \
    "checkpoints/v35_audio/mid/audio_branch_v35_mid_mm8.onnx" \
    "checkpoints/v35_audio/mid/summary.json" \
    "checkpoints/v35_audio/pro/summary.json" \
    "checkpoints/v35_video_temporal/video_temporal_v35.onnx" \
    "checkpoints/v35_video_temporal/summary.json" \
    "reports/v35_audio_data_audit.json" \
    "reports/v35_audio_vs_v31_onnx_audit.json" \
    "reports/v35_video_temporal_audit.json" \
    "reports/v35_cloud_cockpit/live_status.json" \
    "reports/v35_autodl_run.log" 2>/dev/null || true

ls -lh "$WORK_DIR/silentlens_v35_autodl_artifacts.tar.gz"
echo "========================================================================"
echo "[SilentLens v3.5 AutoDL 全部训练与盲测 PK 已完成！]"
echo "只需下载此单文件回本地 D:\\SilverEye-Workspace 解压即可直接接入 Android & 刷新研究报告："
echo "  $WORK_DIR/silentlens_v35_autodl_artifacts.tar.gz"
echo "========================================================================"
