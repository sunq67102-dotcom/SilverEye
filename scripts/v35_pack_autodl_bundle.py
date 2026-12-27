# -*- coding: utf-8 -*-
"""
打包静鉴（SilentLens v3.5）AutoDL 4090 一键云端上传种子包：
  输出：D:/SilverEye-Workspace/04_packed/silentlens_v35_autodl_upload.tar.gz
  内含：
    - 全部 v3.5 声学 + 视频时序训练/准备脚本与 6006 实时驾驶舱源码
    - 现役端侧模型基准（vision_branch.onnx 抽帧用 + audio_branch.onnx 做 v3.1 vs v3.5 同口径 PK 用 + calibration_v3.json）
    - 本地 610 条严格 split 隔离真实短视频 BGM/噪声库（02_cleaned_v3/real_bgm_noise + 03_splits_v3/real_bgm_noise_v33.parquet）
    - AutoDL 一键启动脚本 run_v35_autodl_all.sh（强制 LF 换行，Linux 零报错！）
"""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

ROOT = Path("D:/SilverEye-Workspace")
OUT_TAR = ROOT / "04_packed/silentlens_v35_autodl_upload.tar.gz"

INCLUDE_FILES = [
    "src/silvereye/__init__.py",
    "src/silvereye/env_config.py",
    "src/silvereye/v35_cockpit.py",
    "scripts/v35_prepare_audio_data.py",
    "scripts/v35_train_audio.py",
    "scripts/v35_train_video_temporal.py",
    "android/app/src/main/assets/models/silvereye/vision_branch.onnx",
    "android/app/src/main/assets/models/silvereye/audio_branch.onnx",
    "android/app/src/main/assets/models/silvereye/calibration_v3.json",
    "03_splits_v3/real_bgm_noise_v33.parquet",
]


def main() -> None:
    OUT_TAR.parent.mkdir(parents=True, exist_ok=True)
    # 强制修正 run_v35_autodl_all.sh 为 Unix LF 换行，防止 Windows CRLF 在 Linux 报 $'\r': command not found
    sh_p = ROOT / "04_packed/run_v35_autodl_all.sh"
    sh_text = sh_p.read_text(encoding="utf-8").replace("\r\n", "\n")
    sh_p.write_bytes(sh_text.encode("utf-8"))

    added = 0
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        # 顶层直接放 run_v35_autodl_all.sh，用户解压后直接 bash run_v35_autodl_all.sh 即可！
        ti = tf.gettarinfo(str(sh_p), arcname="run_v35_autodl_all.sh")
        ti.mode = 0o755
        with open(sh_p, "rb") as f:
            tf.addfile(ti, f)
        added += 1

        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.exists():
                tf.add(str(p), arcname=rel)
                added += 1
            else:
                print(f"[WARN] Missing optional file: {rel}")

        bgm_dir = ROOT / "02_cleaned_v3/real_bgm_noise"
        if bgm_dir.exists():
            for fp in sorted(bgm_dir.rglob("*")):
                if fp.is_file():
                    tf.add(str(fp), arcname=str(fp.relative_to(ROOT)).replace("\\", "/"))
                    added += 1

    mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(f"PACK_OK: {OUT_TAR} | {added} files | {mb:.2f} MB")


if __name__ == "__main__":
    main()
