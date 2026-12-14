"""
数据源元数据与字段结构探测器（零大文件下载，仅探测 schema、许可与分片）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"D:\SilverEye-Workspace\src")))
from silvereye.env_config import setup_d_drive_env

setup_d_drive_env()

from huggingface_hub import HfApi
from datasets import load_dataset


def main() -> None:
    api = HfApi()

    for q in ["chinese spam", "chinese rumor", "FakeSV", "chinese ecommerce", "MUSAN"]:
        print(f"=== Search: {q} ===")
        for d in list(api.list_datasets(search=q, sort="downloads", limit=5)):
            dl = getattr(d, "downloads", 0)
            gated = getattr(d, "gated", False)
            print(f"  {d.id} | dl={dl} | gated={gated}")

    print("\n=== Schema peek (streaming 1 row) ===")
    for repo in [
        "ComplexDataLab/OpenFakeTiny",
        "thenewsupercell/with_id_celeb-df-image-dataset",
        "thenewsupercell/fixed-fakeavceleb",
    ]:
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            row = next(iter(ds))
            summary = {}
            for k, v in row.items():
                if hasattr(v, "size") and hasattr(v, "mode"):
                    summary[k] = f"PIL.Image({v.size}, {v.mode})"
                else:
                    summary[k] = f"{type(v).__name__}: {str(v)[:60]}"
            print(f"  {repo}: {summary}")
        except Exception as e:
            print(f"  {repo} ERR: {e}")

    print("\n=== File list sample ===")
    for repo in [
        "SpeechAntiSpoofingBenchmarks/CFAD",
        "SpeechAntiSpoofingBenchmarks/InTheWild",
        "Tongjilibo/THUCNews",
    ]:
        info = api.dataset_info(repo, files_metadata=True)
        files = [(f.rfilename, round((f.size or 0) / 1e6, 1)) for f in info.siblings[:18]]
        print(f"  {repo} -> {files}")


if __name__ == "__main__":
    main()
