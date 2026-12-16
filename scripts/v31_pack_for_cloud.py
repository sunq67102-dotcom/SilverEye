#!/usr/bin/env python3
"""SilverEye-Base v3.1 三档（pro / mid / lite）云端完整打包与一键启动脚本生成器。

特性：
1. 按 vision_splits_v31.parquet / audio_splits_v3.parquet / text_splits_v31.parquet 精确清单打包，
   绝不打包未引用废文件，且严格排除本地私人手机截图 (02_cleaned_v3/eco_val)；
2. 顺带打入已有 v3-pro 声学/文本 与 v3-lite 文本断点权重（用于云端热启动省一半算力时间）；
3. 自动生成纯 LF 行尾的云端一键启动脚本 04_packed/run_v31_cloud.sh（内置 6006 实时面板、
   hf-mirror 加速、断点续训、以及训完自动打包三档全部 9 个模型产物便于单文件回拉）。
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

RUN_V31_SH = r"""#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SilverEye-Base v3.1 云端单卡 (vGPU-48G / RTX 4090 / 5090 / A100) 三档一键全训脚本
#   v3.1-pro  : DINOv2-Base+NPR / WavLM-12L / RBT3 (满血教师)
#   v3.1-mid  : DINOv2-Small+NPR / WavLM-6L / MiniRBT (SM8975 旗舰主力端侧)
#   v3.1-lite : ConvNeXt-Atto+NPR / AudioLite-ch40 / MiniRBT (极速轻量端侧)
# 全程开启 6006 实时监控 + 零 ConvInteger ONNX 门禁导出 + 断点续训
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
"""


def main() -> None:
    t0 = time.time()
    vis_pq = ROOT / "03_splits_v3/vision_splits_v31.parquet"
    aud_pq = ROOT / "03_splits_v3/audio_splits_v3.parquet"
    txt_pq = ROOT / "03_splits_v3/text_splits_v31.parquet"
    for p in (vis_pq, aud_pq, txt_pq):
        if not p.exists():
            raise FileNotFoundError(f"缺少必要切分表: {p}")

    # 1. 写入纯 LF 行尾云端启动脚本
    sh_path = PACK_DIR / "run_v31_cloud.sh"
    sh_path.write_bytes(RUN_V31_SH.replace("\r\n", "\n").encode("utf-8"))

    # 2. 收集精确文件清单（严禁打包 eco_val 私人手机截图与 blind_test 非必要回归）
    files_to_pack: list[Path] = []
    seen: set[str] = set()

    def add_file(p: Path) -> None:
        if not p.exists() or not p.is_file():
            return
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if "eco_val" in rel:
            return  # 严守隐私红线：绝不上传本地私人手机截图
        if rel not in seen:
            seen.add(rel)
            files_to_pack.append(p)

    # 代码、配置与切分表
    for rel_dir in ("src", "03_splits_v3"):
        for f in (ROOT / rel_dir).rglob("*"):
            if "__pycache__" in f.parts or f.suffix in (".pyc", ".pyo"):
                continue
            add_file(f)

    for script_name in (
        "scripts/v31_train_all_tiers.py",
        "scripts/v3_train_cloud_all.py",
        "scripts/v3_train_lite_local.py",
        "scripts/v3_train_text.py",
        "scripts/v3_realworld_eval.py",
        "scripts/v3_leaderboard.py",
        "scripts/v3_sync_android_assets.py",
    ):
        add_file(ROOT / script_name)

    for rep_name in ("reports/v31_data_audit.json", "reports/v3_dedup_audit.json", "reports/v3_text_dedup_audit.json"):
        add_file(ROOT / rep_name)

    # 热启动权重（v3-pro 声学/文本 + v3-lite 文本 + tokenizer，省云端一半时间）
    warmstarts = [
        ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/audio/best_audio_v3.pt",
        ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/text/best_text_v3.pt",
        ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/best_text_v3.pt",
    ]
    for ws in warmstarts:
        add_file(ws)
    for tok_dir in (
        ROOT / "checkpoints/v3_cloud_candidates/v3_planB_vgpu48g/text/tokenizer",
        ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/tokenizer",
    ):
        if tok_dir.exists():
            for f in tok_dir.rglob("*"):
                add_file(f)

    # 视觉与声学媒体文件（仅打包 train / val / calib，不上传 blind_test 与私人 eco_val！）
    df_vis = pd.read_parquet(vis_pq)
    df_aud = pd.read_parquet(aud_pq)
    vis_sub = df_vis[df_vis["split"].isin(["train", "val", "calib"])]
    aud_sub = df_aud[df_aud["split"].isin(["train", "val", "calib"])]
    print(f"[Pack] 视觉媒体清单: {len(vis_sub)} 张 | 声学媒体清单: {len(aud_sub)} 条（已排除 blind_test 与私人截图）", flush=True)

    missing_cnt = 0
    for fp in list(vis_sub["file_path"].astype(str)) + list(aud_sub["file_path"].astype(str)):
        p = Path(fp.replace("\\", "/"))
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            add_file(p)
        else:
            missing_cnt += 1

    tar_path = PACK_DIR / "silvereye_v31_cloud_bundle.tar"
    print(f"[Pack] 开始写入未压缩高速 tar 包 ({len(files_to_pack)} files, missing={missing_cnt}) -> {tar_path}", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        for i, p in enumerate(files_to_pack, 1):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            tf.add(p, arcname=rel)
            if i % 10000 == 0 or i == len(files_to_pack):
                print(f"  packed {i}/{len(files_to_pack)} ({time.time()-t0:.1f}s)", flush=True)

    gb = tar_path.stat().st_size / (1024 ** 3)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bundle_path": str(tar_path),
        "bundle_gb": round(gb, 3),
        "run_script": str(sh_path),
        "file_count": len(files_to_pack),
        "missing_files": missing_cnt,
        "vision_train_val_calib": int(len(vis_sub)),
        "audio_train_val_calib": int(len(aud_sub)),
        "privacy_excluded": ["02_cleaned_v3/eco_val", "blind_test"],
    }
    man_p = PACK_DIR / "v31_bundle_manifest.json"
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] v3.1 云端包就绪: {tar_path} ({gb:.2f} GB, 耗时 {time.time()-t0:.1f}s)")
    print(f"       一键启动脚本   : {sh_path}")
    print(f"       清单报告       : {man_p}")


if __name__ == "__main__":
    main()
