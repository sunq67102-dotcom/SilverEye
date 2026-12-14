"""
精准高密度多线程拉取脚本：按真假均衡、多声码器与多生成器策略挑选黄金分片，
保留已缓存分片零重复下载，全部落盘 D:\SilverEye-Workspace\.cache。
"""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(r"D:\SilverEye-Workspace\src")))
from silvereye.env_config import setup_d_drive_env

setup_d_drive_env()

from huggingface_hub import HfApi, hf_hub_download


def collect_golden_shards() -> List[Tuple[str, str]]:
    api = HfApi()
    tasks: List[Tuple[str, str]] = []

    # 1. OpenFakeTiny: train-00000 (已缓存) + test-00000 (~1.0GB) -> 覆盖最新 Flux/SD3.5/MJ6 真假图
    tasks.append(("ComplexDataLab/OpenFakeTiny", "core/train-00000-of-00002.parquet"))
    tasks.append(("ComplexDataLab/OpenFakeTiny", "core/test-00000-of-00001.parquet"))

    # 2. CelebDF-WithID: 全量 5 个分片仅 1.14GB，包含数万张带源视频 ID 的真假换脸帧！
    info = api.dataset_info("thenewsupercell/with_id_celeb-df-image-dataset", files_metadata=True)
    for f in sorted(info.siblings, key=lambda x: x.rfilename):
        if f.rfilename.endswith(".parquet"):
            tasks.append(("thenewsupercell/with_id_celeb-df-image-dataset", f.rfilename))

    # 3. CFAD: 精准挑首/中/末 4 片（0=fake_seen, 5=多声码器, 9=unseen_fake, 13=中文真人自录！）
    info = api.dataset_info("SpeechAntiSpoofingBenchmarks/CFAD", files_metadata=True)
    cfad_pq = [f.rfilename for f in sorted(info.siblings, key=lambda x: x.rfilename) if f.rfilename.startswith("data/test-") and f.rfilename.endswith(".parquet")]
    for idx in (0, 5, 9, 13):
        if idx < len(cfad_pq):
            tasks.append(("SpeechAntiSpoofingBenchmarks/CFAD", cfad_pq[idx]))

    # 4. AISHELL-1: 12 个独立中文说话人包 (~360MB)，彻底补足中文真人多说话人训练集！
    info = api.dataset_info("AISHELL/AISHELL-1", files_metadata=True)
    aishell_tars = [f.rfilename for f in sorted(info.siblings, key=lambda x: x.rfilename) if f.rfilename.endswith(".tar.gz") and "/wav/" in f.rfilename]
    for fn in aishell_tars[:12]:
        tasks.append(("AISHELL/AISHELL-1", fn))

    # 5. InTheWild: 前 2 个分片 (~560MB)，天然混合真假野外语音
    info = api.dataset_info("SpeechAntiSpoofingBenchmarks/InTheWild", files_metadata=True)
    itw_pq = [f.rfilename for f in sorted(info.siblings, key=lambda x: x.rfilename) if f.rfilename.startswith("data/test-") and f.rfilename.endswith(".parquet")]
    for fn in itw_pq[:2]:
        tasks.append(("SpeechAntiSpoofingBenchmarks/InTheWild", fn))

    # 6. MUSAN: 第 1 个分片 (~200MB)，免版权 BGM/环境噪声库
    info = api.dataset_info("FluidInference/musan", files_metadata=True)
    musan_pq = [f.rfilename for f in sorted(info.siblings, key=lambda x: x.rfilename) if f.rfilename.endswith(".parquet")]
    for fn in musan_pq[:1]:
        tasks.append(("FluidInference/musan", fn))

    return tasks


def dl_one(item: Tuple[str, str]) -> str:
    repo, fn = item
    hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset")
    return f"{repo} :: {fn}"


def main() -> None:
    tasks = collect_golden_shards()
    print(f"[PREFETCH-GOLDEN] Total golden shards: {len(tasks)}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(dl_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                done += 1
                print(f"  [{done}/{len(tasks)}] OK: {res}", flush=True)
            except Exception as e:
                print(f"  [ERR] {t}: {e}", flush=True)
    print(f"[PREFETCH-GOLDEN DONE] {done}/{len(tasks)} shards ready!", flush=True)


if __name__ == "__main__":
    main()
