#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""静鉴（SilentLens v3.5）视觉训练云端一键启动脚本与极速种子包生成器。

产物：
  1. 04_packed/run_v35_vision_cloud.sh（纯 LF 行尾）：
     - 自动检测是否上传了历史 `silvereye_v32_vision_bundle.tar`：有则秒解包复用；
       无则直接调用 `scripts/v35_prepare_vision_data.py` 在云端高带宽环境下几分钟拉齐 ~2.3 万张全模态视觉集；
     - 自动预热 3 个视觉主干（DINOv2-Base / DINOv2-Small / ConvNeXt-Atto，ModelScope 优先 -> hf-mirror 兜底）；
     - 自动启动 `scripts/v35_train_vision.py`（修复后期头反教 Bug + 新增 16x16 局部伪造热力图 + 零 ConvInteger FP16 ONNX）；
     - 训练完成后自动打包单文件 `silentlens_v35_vision_trained.tar.gz` 方便一键回拉。
  2. 04_packed/silentlens_v35_code_bundle.tar（极轻量代码+切分表种子包，仅几 MB，2 秒传云端）。
"""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

ROOT = Path(r"D:\SilverEye-Workspace")
PACK_DIR = ROOT / "04_packed"
PACK_DIR.mkdir(parents=True, exist_ok=True)

RUN_V35_SH = r"""#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 静鉴（SilentLens v3.5）云端单卡 视觉三档一键训练脚本（pro -> mid -> lite）
#   v3.5-pro  : DINOv2-Base + NPR + 16x16 伪造热力图 (教师)
#   v3.5-mid  : DINOv2-Small + NPR + 16x16 伪造热力图 (端侧主力 FP16, 在线蒸馏)
#   v3.5-lite : ConvNeXt-Atto + NPR + 16x16 伪造热力图 (极速端侧 FP16, 在线蒸馏)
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

echo "=== [1/6] GPU 与 PyTorch 环境自检 ==="
nvidia-smi || true
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

if [ -f "$WORK_DIR/silentlens_v35_code_bundle.tar" ] && [ ! -f "$WORK_DIR/scripts/v35_train_vision.py" ]; then
    echo "=== [2/6] 解包静鉴 v3.5 代码与切分表种子包 ==="
    tar -xf "$WORK_DIR/silentlens_v35_code_bundle.tar" -C "$WORK_DIR"
fi

if [ -f "$WORK_DIR/silvereye_v32_vision_bundle.tar" ] && [ ! -d "$WORK_DIR/02_cleaned_v3/v32_video" ]; then
    echo "=== [2B/6] 检测到历史 v3.2 视觉媒体包，极速解包复用 ==="
    tar -xf "$WORK_DIR/silvereye_v32_vision_bundle.tar" -C "$WORK_DIR"
fi

echo "=== [3/6] 安全补齐缺失依赖（绝不覆盖预装 CUDA PyTorch）==="
python - <<'PY'
import importlib, subprocess, sys
pkgs = [
    ("timm", "timm"),
    ("transformers", "transformers"),
    ("huggingface_hub", "huggingface_hub"),
    ("cv2", "opencv-python-headless"),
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

echo "=== [4/6] 自动校验/构建 v3.5 零泄露视觉数据集 ==="
python -u "$WORK_DIR/scripts/v35_prepare_vision_data.py"

echo "=== [5/6] 预热 3 个视觉主干权重 (ModelScope 优先 -> hf-mirror 兜底) ==="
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
all_ok = True
for repo in repos:
    rdir = hub / ("models--" + repo.replace("/", "--"))
    refs = rdir / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    existing = [p for p in (rdir / "snapshots").glob("*/model.safetensors") if p.is_file() and p.stat().st_size > 1_000_000 and (p.parent / "config.json").is_file()]
    if existing:
        (refs / "main").write_text(existing[0].parent.name, encoding="utf-8")
        print(f"[Warmup] 已缓存跳过: {repo}")
        continue
    snap = rdir / "snapshots" / "main"
    snap.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text("main", encoding="utf-8")
    for fn in files:
        dst = snap / fn
        if dst.exists() and dst.stat().st_size > (100 if fn.endswith(".json") else 1_000_000):
            continue
        ok = False
        for u in [f"https://www.modelscope.cn/models/{repo}/resolve/master/{fn}", f"{hf_ep}/{repo}/resolve/main/{fn}"]:
            try:
                print(f"[Warmup] 下载 {u} ...", flush=True)
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
                    shutil.copyfileobj(r, f, length=1024 * 1024)
                if dst.stat().st_size > (100 if fn.endswith(".json") else 1_000_000):
                    ok = True
                    break
            except Exception as e:
                print(f"[Warmup] 失败 ({e})，切换备用源...", flush=True)
                dst.unlink(missing_ok=True)
        if not ok:
            all_ok = False
if all_ok:
    Path(os.environ["TEMP"], "v35_warmup_ok").write_text("1")
    print("[Warmup] 全部 3 个视觉骨干预热成功，启用 HF_HUB_OFFLINE=1")
PY

if [ -f "$TEMP/v35_warmup_ok" ]; then
    export HF_HUB_OFFLINE=1
fi

echo "=== [6/6] 启动 SilentLens v3.5 视觉三档训练 (pro -> mid -> lite) ==="
RUN_NAME="${RUN_NAME:-v35_vision}"
python -u "$WORK_DIR/scripts/v35_train_vision.py" \
    --data-root "$WORK_DIR" \
    --out-root "$WORK_DIR/checkpoints/v35_runs/$RUN_NAME" \
    --tiers "${TIERS:-pro,mid,lite}" \
    --resume \
    --monitor-port "${MONITOR_PORT:-6006}" \
    --num-workers "${NUM_WORKERS:-8}" \
    --pro-epochs "${PRO_EPOCHS:-8}" \
    --mid-epochs "${MID_EPOCHS:-10}" \
    --lite-epochs "${LITE_EPOCHS:-12}" \
    "$@" 2>&1 | tee -a "$WORK_DIR/reports/v35_cloud_${RUN_NAME}.log"

echo ""
echo "=== 打包 SilentLens v3.5 视觉全部权重 + FP16 ONNX 单文件回拉包 ==="
tar -czf "$WORK_DIR/silentlens_v35_vision_trained.tar.gz" \
    -C "$WORK_DIR" \
    "checkpoints/v35_runs/$RUN_NAME" \
    "reports/v35_vision_summary.json" \
    "reports/v35_vision_data_audit.json" \
    "reports/v35_live" \
    "reports/v35_cloud_${RUN_NAME}.log" 2>/dev/null || true
ls -lh "$WORK_DIR/silentlens_v35_vision_trained.tar.gz" 2>/dev/null || true
echo "========================================================================"
echo "[SilentLens v3.5 视觉训练完成] 下载此单文件回本地即可："
echo "  $WORK_DIR/silentlens_v35_vision_trained.tar.gz"
echo "========================================================================"
"""


def main() -> None:
    t0 = time.time()
    sh_path = PACK_DIR / "run_v35_vision_cloud.sh"
    sh_path.write_bytes(RUN_V35_SH.replace("\r\n", "\n").encode("utf-8"))

    files_to_pack: list[Path] = []
    seen: set[str] = set()

    def add_file(p: Path) -> None:
        if not p.exists() or not p.is_file():
            return
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if "eco_val" in rel or ".user_uploaded" in rel:
            return
        if rel not in seen:
            seen.add(rel)
            files_to_pack.append(p)

    # 1. src/ + 全部 scripts/v3*.py
    for f in (ROOT / "src").rglob("*"):
        if "__pycache__" in f.parts or f.suffix in (".pyc", ".pyo"):
            continue
        add_file(f)
    for f in sorted((ROOT / "scripts").glob("v3*.py")):
        add_file(f)

    # 2. 既有视觉切分表（用于黑名单 SHA256 防盲测泄露校验或复用模式）
    for pq in ("03_splits_v3/vision_splits_v32.parquet", "reports/v32_data_audit.json"):
        add_file(ROOT / pq)

    tar_path = PACK_DIR / "silentlens_v35_code_bundle.tar"
    with tarfile.open(tar_path, "w") as tf:
        for p in files_to_pack:
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            tf.add(p, arcname=rel)

    manifest = {
        "version": "SilentLens v3.5 Vision Cloud Kit",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_script": str(sh_path),
        "code_bundle_path": str(tar_path),
        "code_bundle_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "file_count": len(files_to_pack),
        "elapsed_sec": round(time.time() - t0, 2),
        "privacy_excluded": ["02_cleaned_v3/eco_val", "blind_test_images", "regression_images"],
    }
    man_path = PACK_DIR / "v35_vision_bundle_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
