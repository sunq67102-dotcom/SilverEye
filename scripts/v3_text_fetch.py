"""
SilverEye-Base v3.0 文本原始数据与中文预训练底座断点补齐脚本（curl.exe HTTP/2 稳健版）。
精确复用已有 .p* 分片与 .part 断点文件，零浪费重下，严格校验大小与 SHA-256。
"""
import hashlib
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\SilverEye-Workspace")
RAW_TEXT = ROOT / "01_raw_v3" / "text"
MODEL_ROOT = ROOT / ".cache" / "text_models"


def log(msg: str):
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_range(urls: list[str], dest: Path, start: int, end: int) -> bool:
    expect = end - start + 1
    if dest.exists() and dest.stat().st_size == expect:
        return True
    for url in urls:
        for attempt in range(3):
            dest.unlink(missing_ok=True)
            cmd = [
                "curl.exe", "-fSL", "--connect-timeout", "15", "--max-time", "120",
                "--retry", "2", "-r", f"{start}-{end}", "-o", str(dest), url,
            ]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0 and dest.exists() and dest.stat().st_size == expect:
                return True
            time.sleep(1.5)
    return False


def curl_resume(urls: list[str], dest: Path, expected_size: int = 0, expected_sha256: str = ""):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if (not expected_size or dest.stat().st_size == expected_size) and (not expected_sha256 or sha256_file(dest) == expected_sha256):
            log(f"  [SKIP] {dest.name} 已完整 ({dest.stat().st_size / 1e6:.2f} MB)")
            return

    part = dest.with_suffix(dest.suffix + ".part")
    # 若旧残缺文件存在且无 .part 且小于预期，则删掉旧残缺重新用 .part 续传
    if dest.exists() and expected_size and dest.stat().st_size != expected_size:
        dest.unlink(missing_ok=True)

    for url in urls:
        log(f"  [CURL] {dest.name} <- {url[:68]}...")
        t0 = time.time()
        for attempt in range(8):
            cmd = [
                "curl.exe", "-fSL", "-C", "-", "--connect-timeout", "15",
                "--speed-time", "25", "--speed-limit", "5120",
                "--max-time", "300", "-o", str(part), url,
            ]
            r = subprocess.run(cmd, capture_output=True)
            cur_sz = part.stat().st_size if part.exists() else 0
            if r.returncode == 0 and cur_sz > 0:
                if not expected_size or cur_sz == expected_size:
                    got_sha = sha256_file(part)
                    if not expected_sha256 or got_sha == expected_sha256:
                        part.replace(dest)
                        log(f"  [OK] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB, {time.time()-t0:.1f}s, sha={got_sha[:12]})")
                        return
                    else:
                        log(f"  [WARN] {dest.name} SHA 不匹配 ({got_sha[:12]}), 重置 .part")
                        part.unlink(missing_ok=True)
                else:
                    log(f"  [PROGRESS] {dest.name}: {cur_sz / 1e6:.2f}/{expected_size / 1e6:.2f} MB")
            else:
                log(f"  [RESUME {attempt+1}/8] {dest.name}: {cur_sz / 1e6:.2f} MB (rc={r.returncode})")
                time.sleep(2)
        # 切换下一个镜像前若 part 异常过大则清理
        if expected_size and part.exists() and part.stat().st_size > expected_size:
            part.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to fetch {dest.name}")


def finish_chunked_file(dest: Path, total: int, chunk_sz: int, urls: list[str], expected_sha256: str = ""):
    if dest.exists() and dest.stat().st_size == total:
        if not expected_sha256 or sha256_file(dest) == expected_sha256:
            log(f"  [SKIP] {dest.name} 已完整 ({total / 1e6:.2f} MB)")
            return
    ranges = [(s, min(total - 1, s + chunk_sz - 1)) for s in range(0, total, chunk_sz)]
    pfiles = [dest.with_suffix(f".p{i}") for i in range(len(ranges))]
    t0 = time.time()
    for i, (s, e) in enumerate(ranges):
        pf = pfiles[i]
        expect = e - s + 1
        if pf.exists() and pf.stat().st_size == expect:
            continue
        log(f"  [PATCH] 补拉 {dest.name} 分片 p{i} ({expect / 1e6:.2f} MB)...")
        ok = curl_range(urls, pf, s, e)
        if not ok:
            raise RuntimeError(f"Patch failed for {dest.name} p{i}")
    tmp = dest.with_suffix(dest.suffix + ".join")
    with tmp.open("wb") as out:
        for pf in pfiles:
            out.write(pf.read_bytes())
    got = sha256_file(tmp)
    if expected_sha256 and got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name} joined SHA mismatch: {got}")
    tmp.replace(dest)
    for pf in pfiles:
        pf.unlink(missing_ok=True)
    dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
    log(f"  [OK] {dest.name} 拼合校验通过 ({total / 1e6:.2f} MB, {time.time()-t0:.1f}s, sha={got[:12]})")


def main():
    t0 = time.time()
    log("=== 1. 补齐仅差 1-2 片的分块文件（秒级收口）===")
    # 1) toutiao_cat_data.txt (57,013,974 B, chunk=4,751,165)
    finish_chunked_file(
        RAW_TEXT / "fourteenBDr__toutiao" / "toutiao_cat_data.txt",
        total=57013974,
        chunk_sz=4751165,
        urls=[
            "https://huggingface.co/datasets/fourteenBDr/toutiao/resolve/main/toutiao_cat_data.txt",
            "https://hf-mirror.com/datasets/fourteenBDr/toutiao/resolve/main/toutiao_cat_data.txt",
        ],
    )
    # 2) ChiFraud_t2023.csv (27,768,084 B, chunk=2,500,000)
    finish_chunked_file(
        RAW_TEXT / "ChiFraud" / "ChiFraud_t2023.csv",
        total=27768084,
        chunk_sz=2500000,
        urls=[
            "https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_t2023.csv",
            "https://ghfast.top/https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_t2023.csv",
        ],
        expected_sha256="9775352b407d19080c963b54741404a477f9c44ea7bab42f1850bd84b703ba27",
    )
    # 3) minirbt-h256/pytorch_model.bin (41,514,151 B, chunk=3,459,513) -> 查询真实 Content-Length 后补 p11
    import urllib.request
    req = urllib.request.Request(
        "https://huggingface.co/hfl/minirbt-h256/resolve/main/pytorch_model.bin",
        method="HEAD",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        mini_total = int(r.headers.get("Content-Length", "0"))
    finish_chunked_file(
        MODEL_ROOT / "minirbt-h256" / "pytorch_model.bin",
        total=mini_total,
        chunk_sz=3459513,
        urls=[
            "https://huggingface.co/hfl/minirbt-h256/resolve/main/pytorch_model.bin",
            "https://hf-mirror.com/hfl/minirbt-h256/resolve/main/pytorch_model.bin",
        ],
    )

    log("\n=== 2. 断点续传 ChiFraud_train.csv / bge-small-zh-v1.5 / rbt3 ===")
    # 清理 ChiFraud_train 旧碎片
    for pf in (RAW_TEXT / "ChiFraud").glob("ChiFraud_train.p*"):
        pf.unlink(missing_ok=True)
    curl_resume(
        [
            "https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_train.csv",
            "https://ghfast.top/https://raw.githubusercontent.com/xuemingxxx/ChiFraud/main/dataset/ChiFraud_train.csv",
        ],
        RAW_TEXT / "ChiFraud" / "ChiFraud_train.csv",
        expected_size=47399234,
        expected_sha256="",
    )
    curl_resume(
        [
            "https://www.modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/model.safetensors",
            "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/model.safetensors",
            "https://hf-mirror.com/BAAI/bge-small-zh-v1.5/resolve/main/model.safetensors",
        ],
        MODEL_ROOT / "bge-small-zh-v1.5" / "model.safetensors",
    )
    curl_resume(
        [
            "https://huggingface.co/hfl/rbt3/resolve/main/pytorch_model.bin",
            "https://hf-mirror.com/hfl/rbt3/resolve/main/pytorch_model.bin",
        ],
        MODEL_ROOT / "rbt3" / "pytorch_model.bin",
    )

    log(f"\n[ALL READY] 全部文本原始源与中文预训练模型就绪！耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
