#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SilverEye-Base v3.2 云端单卡 视觉专项三档一键训练脚本（pro -> mid -> lite）
#   v3.2-pro  : DINOv2-Base+NPR (86M, 教师)
#   v3.2-mid  : DINOv2-Small+NPR (21.8M, SM8975 端侧主力, 在线蒸馏)
#   v3.2-lite : ConvNeXt-Atto+NPR (3.55M, 极速轻量端侧, 在线蒸馏)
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
mkdir -p "$HF_HOME/hub" "$TORCH_HOME" "$TEMP" "$WORK_DIR/reports" "$WORK_DIR/checkpoints"

echo "=== [1/5] GPU 与环境自检 ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

if [ -f "$WORK_DIR/silvereye_v32_vision_bundle.tar" ] && [ ! -f "$WORK_DIR/03_splits_v3/vision_splits_v32.parquet" ]; then
    echo "=== [2/5] 解包 v3.2 视觉数据与代码包... ==="
    tar -xf "$WORK_DIR/silvereye_v32_vision_bundle.tar" -C "$WORK_DIR"
fi

echo "=== [3/5] 安全补齐缺失依赖（绝不覆盖预装 CUDA PyTorch）==="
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

echo "=== [4/5] 预热 timm 视觉骨干权重 (ModelScope 优先 -> hf-mirror 兜底) ==="
python - <<'PY'
import os, shutil, urllib.request
from pathlib import Path

hub = Path(os.environ["HF_HOME"]) / "hub"
hf_ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

repos = [
    "timm/vit_base_patch14_reg4_dinov2.lvd142m",
    "timm/vit_small_patch14_reg4_dinov2.lvd142m",
    "timm/convnext_atto.d2_in1k",
]
files = ["config.json", "model.safetensors"]

# 若本地包里携带了 01_raw_v3/dinov2_small.safetensors，先直接复用省下载
local_s = Path(os.environ["SILVEREYE_ROOT"]) / "01_raw_v3/dinov2_small.safetensors"

all_ok = True
for repo in repos:
    rdir = hub / ("models--" + repo.replace("/", "--"))
    refs = rdir / "refs"
    refs.mkdir(parents=True, exist_ok=True)

    # 先检查 snapshots 下是否已有预打包/已缓存的有效目录，并同步 refs/main 指向该真实目录
    existing = [
        p for p in (rdir / "snapshots").glob("*/model.safetensors")
        if p.stat().st_size > 1_000_000 and (p.parent / "config.json").exists()
    ]
    if existing:
        (refs / "main").write_text(existing[0].parent.name, encoding="utf-8")
        print(f"[Warmup] 已缓存跳过: {repo} -> {existing[0].parent.name}")
        continue

    snap = rdir / "snapshots" / "main"
    snap.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text("main", encoding="utf-8")

    for fn in files:
        dst = snap / fn
        if dst.exists() and dst.stat().st_size > (100 if fn.endswith(".json") else 1_000_000):
            continue
        if repo == "timm/vit_small_patch14_reg4_dinov2.lvd142m" and fn == "model.safetensors" and local_s.exists():
            shutil.copy2(local_s, dst)
            print(f"[Warmup] 本地复用: {repo}/{fn}")
            continue
        urls = [
            f"https://www.modelscope.cn/models/{repo}/resolve/master/{fn}",
            f"{hf_ep}/{repo}/resolve/main/{fn}",
        ]
        ok = False
        for u in urls:
            try:
                print(f"[Warmup] 下载 {u} ...", flush=True)
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
                    shutil.copyfileobj(r, f, length=1024 * 1024)
                if dst.stat().st_size > (100 if fn.endswith(".json") else 1_000_000):
                    print(f"[Warmup] OK {repo}/{fn} ({dst.stat().st_size/1024/1024:.1f} MB)", flush=True)
                    ok = True
                    break
            except Exception as e:
                print(f"[Warmup] 失败 ({e})，尝试下一个源...", flush=True)
                dst.unlink(missing_ok=True)
        if not ok:
            all_ok = False
            print(f"[Warmup] 警告: {repo}/{fn} 预热失败，将回退至 timm 在线拉取", flush=True)

if all_ok:
    Path(os.environ["TEMP"], "v32_warmup_ok").write_text("1")
    print("[Warmup] 全部 3 个视觉骨干预热成功，将启用 HF_HUB_OFFLINE=1")
PY

if [ -f "$TEMP/v32_warmup_ok" ]; then
    export HF_HUB_OFFLINE=1
fi

echo "=== [5/5] 启动 SilverEye v3.2 视觉三档训练 (pro -> mid -> lite) ==="
RUN_NAME="${RUN_NAME:-v32_vision}"
python -u "$WORK_DIR/scripts/v32_train_vision.py" \
    --data-root "$WORK_DIR" \
    --out-root "$WORK_DIR/checkpoints/v32_runs/$RUN_NAME" \
    --tiers "${TIERS:-pro,mid,lite}" \
    --resume \
    --monitor-port "${MONITOR_PORT:-6006}" \
    --num-workers "${NUM_WORKERS:-8}" \
    --pro-epochs "${PRO_EPOCHS:-8}" \
    --mid-epochs "${MID_EPOCHS:-10}" \
    --lite-epochs "${LITE_EPOCHS:-12}" \
    "$@" 2>&1 | tee -a "$WORK_DIR/reports/v32_cloud_${RUN_NAME}.log"

echo ""
echo "=== 自动打包 v3.2 视觉三档产物方便单文件回拉 ==="
tar -czf "$WORK_DIR/silvereye_v32_vision_trained.tar.gz" \
    -C "$WORK_DIR" \
    "checkpoints/v32_runs/$RUN_NAME" \
    "reports/v32_vision_summary.json" \
    "reports/v32_live" \
    "reports/v32_cloud_${RUN_NAME}.log" 2>/dev/null || true
ls -lh "$WORK_DIR/silvereye_v32_vision_trained.tar.gz" 2>/dev/null || true
echo "========================================================================"
echo "[v3.2 视觉三档训练完成] 下载此单文件回本地即可："
echo "  $WORK_DIR/silvereye_v32_vision_trained.tar.gz"
echo "========================================================================"
