#!/usr/bin/env python3
"""SilverEye-Base v3.2 仅视觉三档（pro / mid / lite）云端打包与一键启动脚本生成器。

特性：
1. 仅按 vision_splits_v32.parquet 的 train / val / calib 精确清单打包（不打声学与文本，大幅缩小体积）；
2. 严格排除本地私人手机截图 (02_cleaned_v3/eco_val) 与盲测集 (blind_test / regression)；
3. 统一打入全部 scripts/v3*.py 与 src/，杜绝增量漏脚本；
4. 顺带打入本地已缓存的 timm 轻量权重（convnext_atto / dinov2_small 若存在）；
5. 自动生成纯 LF 行尾的云端一键启动脚本 04_packed/run_v32_cloud.sh：
   - 优先从 ModelScope 离线预热 DINOv2-Base / DINOv2-Small / ConvNeXt-Atto 写入 HF cache，失败自动回退 hf-mirror；
   - 全部预热成功后自动开启 HF_HUB_OFFLINE=1，杜绝训练中途 429/Xet 卡死；
   - 内置 6006 实时监控面板、零 ConvInteger ONNX 门禁导出、断点续训与单文件回拉打包。
"""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\SilverEye-Workspace")
PACK_DIR = ROOT / "04_packed"
PACK_DIR.mkdir(parents=True, exist_ok=True)

RUN_V32_SH = r"""#!/usr/bin/env bash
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

    # 先检查 snapshots 下是否已有预打包/已缓存的有效目录（用 is_file() 防悬空软链），并同步 refs/main 指向该真实目录
    existing = [
        p for p in (rdir / "snapshots").glob("*/model.safetensors")
        if p.is_file() and p.stat().st_size > 1_000_000 and (p.parent / "config.json").is_file()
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
"""


def main() -> None:
    t0 = time.time()
    vis_pq = ROOT / "03_splits_v3/vision_splits_v32.parquet"
    if not vis_pq.exists():
        raise FileNotFoundError(f"缺少必要切分表: {vis_pq}")

    sh_path = PACK_DIR / "run_v32_cloud.sh"
    sh_path.write_bytes(RUN_V32_SH.replace("\r\n", "\n").encode("utf-8"))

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

    # 2. v3.2 视觉切分表与审计报告
    add_file(vis_pq)
    for rep in ("reports/v32_data_audit.json", "reports/v31_data_audit.json"):
        add_file(ROOT / rep)

    # 3. 本地已缓存的轻量视觉骨干权重（顺带省云端下载）
    add_file(ROOT / "01_raw_v3/dinov2_small.safetensors")
    conv_cache = ROOT / ".cache/huggingface/hub/models--timm--convnext_atto.d2_in1k"
    if conv_cache.exists():
        for f in conv_cache.rglob("*"):
            if f.is_file():
                add_file(f)

    # 4. 仅打包 train / val / calib 视觉媒体（绝不打包 blind_test / regression / eco_val！）
    df_vis = pd.read_parquet(vis_pq)
    vis_sub = df_vis[df_vis["split"].isin(["train", "val", "calib"])]
    print(f"[Pack] 视觉媒体清单: {len(vis_sub)} 张（已排除 blind_test、regression、eco_val 与全部声学/文本）", flush=True)

    missing_cnt = 0
    for fp in vis_sub["file_path"].astype(str):
        p = Path(fp.replace("\\", "/"))
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            add_file(p)
        else:
            missing_cnt += 1

    tar_path = PACK_DIR / "silvereye_v32_vision_bundle.tar"
    print(f"[Pack] 开始写入未压缩高速 tar 包 ({len(files_to_pack)} files, missing={missing_cnt}) -> {tar_path}", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        for i, p in enumerate(files_to_pack, 1):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            tf.add(p, arcname=rel)
            if i % 10000 == 0 or i == len(files_to_pack):
                print(f"  packed {i}/{len(files_to_pack)} ({time.time()-t0:.1f}s)", flush=True)

    gb = tar_path.stat().st_size / (1024 ** 3)
    manifest = {
        "version": "v3.2-vision",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bundle_path": str(tar_path),
        "bundle_gb": round(gb, 3),
        "run_script": str(sh_path),
        "file_count": len(files_to_pack),
        "missing_files": missing_cnt,
        "vision_train_val_calib": int(len(vis_sub)),
        "privacy_excluded": ["02_cleaned_v3/eco_val", "blind_test", "regression", "audio", "text"],
    }
    man_p = PACK_DIR / "v32_bundle_manifest.json"
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] v3.2 仅视觉云端包就绪: {tar_path} ({gb:.2f} GB, 耗时 {time.time()-t0:.1f}s)")
    print(f"       一键启动脚本       : {sh_path}")
    print(f"       清单报告           : {man_p}")


if __name__ == "__main__":
    main()
