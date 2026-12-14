"""
银龄慧眼（SilverEye-Base）环境路径与缓存隔离配置。
自动兼容本机 Windows（D:\\SilverEye-Workspace）与云端 Linux（任意解包目录）：
  - 优先读取环境变量 SILVEREYE_ROOT；否则按当前文件位置自动推导工作区根目录；
  - 仅在 Windows 下重定向 TEMP/TMP，避免在 Linux 云端污染系统临时目录或创建畸形路径。
"""
import os
from pathlib import Path
from typing import Optional


def _detect_workspace_root() -> Path:
    env_root = os.environ.get("SILVEREYE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    # src/silvereye/env_config.py -> 上溯两级即工作区根目录
    inferred = Path(__file__).resolve().parents[2]
    return inferred


WORKSPACE_ROOT = _detect_workspace_root()
CACHE_ROOT = WORKSPACE_ROOT / ".cache"
MANIFEST_DIR = WORKSPACE_ROOT / "00_manifests"
RAW_DIR = WORKSPACE_ROOT / "01_raw"
CLEANED_DIR = WORKSPACE_ROOT / "02_cleaned"
SPLITS_DIR = WORKSPACE_ROOT / "03_splits"
PACKED_DIR = WORKSPACE_ROOT / "04_packed"
CHECKPOINT_DIR = WORKSPACE_ROOT / "checkpoints"
REPORT_DIR = WORKSPACE_ROOT / "reports"


def setup_d_drive_env(root: Optional[Path] = None) -> Path:
    """
    在导入任何 ML/数据库之前设置缓存环境变量，严格锁死到工作区 .cache 目录。
    返回生效的工作区根目录，确保 Windows 本地不占 C 盘、Linux 云端不建怪目录。
    """
    ws_root = Path(root).resolve() if root is not None else WORKSPACE_ROOT
    cache_root = ws_root / ".cache"
    env_map = {
        "HF_HOME": str(cache_root / "huggingface"),
        "HF_DATASETS_CACHE": str(cache_root / "huggingface" / "datasets"),
        "HUGGINGFACE_HUB_CACHE": str(cache_root / "huggingface" / "hub"),
        "HF_ENDPOINT": "https://hf-mirror.com",
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
        "TORCH_HOME": str(cache_root / "torch"),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "XDG_CACHE_HOME": str(cache_root),
    }
    if os.name == "nt":
        env_map["TEMP"] = str(cache_root / "tmp")
        env_map["TMP"] = str(cache_root / "tmp")

    for k, v in env_map.items():
        os.environ.setdefault(k, v)
        if k != "HF_ENDPOINT":
            Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
    return ws_root


setup_d_drive_env()
