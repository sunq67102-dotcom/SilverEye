#!/usr/bin/env python3
"""SilverEye v3.1 数据精准补盲与零泄漏审计构建脚本。

核心原则：
1. 严格保留 03_splits_v3/vision_splits_v3.parquet 与 text_splits_v3.parquet 原文件不动；
2. 绝对不触碰、不下载 GenImage，严守 Tiny-GenImage 整库零样本盲测纯洁性；
3. 对所有新增样本与既有 blind_test/regression 执行 SHA256 + 64-bit dHash (汉明距离<=4) 双重防泄漏门禁；
4. 产出：
   - 02_cleaned_v3/v31_extra/{openfake_core,hemg_art,ui_posters}/
   - 03_splits_v3/vision_splits_v31.parquet
   - 03_splits_v3/text_splits_v31.parquet
   - reports/v31_data_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", r"D:\SilverEye-Workspace\.cache\huggingface")

ROOT = Path(r"D:\SilverEye-Workspace")


def compute_dhash64(im: Image.Image) -> int:
    """计算 64-bit 差异感知哈希（抗缩放、轻微压缩与色差）。"""
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.reshape(-1):
        val = (val << 1) | int(bit)
    return val


def is_near_duplicate(h: int, forbidden: List[int], max_hamming: int = 4) -> bool:
    for fh in forbidden:
        if (h ^ fh).bit_count() <= max_hamming:
            return True
    return False


def save_clean_jpeg(im: Image.Image, out_path: Path, max_side: int = 512) -> Tuple[str, int]:
    """统一方向、转 RGB、限制最大边为 512px 保存为高质量 JPEG，返回 (sha256, dhash64)。"""
    rgb = ImageOps.exif_transpose(im).convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        rgb = rgb.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_path, format="JPEG", quality=92, optimize=True)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    dh = compute_dhash64(rgb)
    return sha, dh


def load_blind_and_existing_fingerprints(df_v3: pd.DataFrame) -> Tuple[Set[str], List[int]]:
    """提取 blind_test 与 regression 的 SHA256 与感知哈希黑名单（零泄漏门禁）。"""
    shas: Set[str] = set()
    dhashes: List[int] = []
    if "sha256" in df_v3.columns:
        for s in df_v3["sha256"].dropna().astype(str):
            if len(s) >= 16:
                shas.add(s)

    blind_rows = df_v3[df_v3["split"].isin(["blind_test", "regression"])]
    print(f"[Audit] 正在为 {len(blind_rows)} 条 blind_test/regression 样本构建感知哈希防泄漏黑名单...", flush=True)
    for fp in blind_rows["file_path"].astype(str):
        p = Path(fp.replace("\\", "/"))
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            try:
                with Image.open(p) as im:
                    dhashes.append(compute_dhash64(im))
            except Exception:
                pass
    print(f"[Audit] 黑名单就绪: sha256={len(shas)}, dhash={len(dhashes)}", flush=True)
    return shas, dhashes


def pick_cn_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_ui_and_poster_negatives(
    out_dir: Path,
    count: int,
    seen_shas: Set[str],
    seed: int = 202603,
) -> List[Dict]:
    """程序化高保真合成中文短视频生态困难负例（白底推文/文字笔记/渐变大字海报/App列表UI）。"""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    topics = [
        "GPT-7 或许可以实现 AGI",
        "刚接触 AI 的大学生不要去折腾工具了",
        "一位资深工程师告诉我当下的技术风口",
        "2026 年手机端侧大模型实测横评总结",
        "为什么大家都在讨论开源模型的本地部署",
        "微信与短视频防骗指南：这三点一定要牢记",
        "秋季养生科普：早睡早起比吃补品更管用",
        "医保报销最新政策解读，家里老人建议收藏",
        "节点延迟测试 · 自动选择 · 节点列表",
        "今日天气预报 · 空气质量优 · 适合户外散步",
        "实测多款国产大模型前端代码审美对比",
        "手机存储空间不足？教你三步清理缓存文件",
        "高铁购票候补技巧分享，节假日回家不发愁",
        "退休金年度调整说明与官方查询入口汇总",
    ]
    bodies = [
        "目前不同模型的能力正在快速趋同，工具只是手段，真正核心的还是解决实际问题的思路与工程落地质量。",
        "家里长辈平时刷短视频看到夸张标题时，先别急着转发或下单，核对官方媒体和正规医院发布的信息更踏实。",
        "今天整理了大家在评论区问得最多的五个常见问题，按顺序一条一条说清楚，有需要的朋友可以先点赞收藏。",
        "测试环境为旗舰移动芯片离线运行，全程断网不上传隐私数据，平均单帧响应控制在几十毫秒以内。",
        "很多人把正常的美颜磨皮和 AI 换脸混为一谈，其实两者在底层像素分布和音频特征上有本质区别。",
    ]

    for i in range(count):
        style = i % 4  # 0: 白底推文/文章卡, 1: 彩色笔记文字图, 2: 渐变大字封面海报, 3: 深/浅色 App UI 列表
        w, h = rng.choice([(480, 480), (480, 640), (512, 384)])
        img = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        if style == 0:
            # 白底推文 / 聊天卡片
            bg = rng.choice([(255, 255, 255), (248, 249, 250), (252, 251, 248)])
            draw.rectangle([0, 0, w, h], fill=bg)
            # 模拟头像圆点 + 用户名
            av_c = (rng.randint(40, 180), rng.randint(60, 190), rng.randint(80, 210))
            draw.ellipse([24, 24, 68, 68], fill=av_c)
            f_name = pick_cn_font(rng.randint(18, 22))
            f_body = pick_cn_font(rng.randint(18, 24))
            draw.text((82, 26), f"用户{rng.randint(100,999)} · {rng.randint(1,23)}小时前", fill=(30, 34, 40), font=f_name)
            txt = rng.choice(topics) + "\n\n" + rng.choice(bodies)
            y = 88
            for line in [txt[k : k + 18] for k in range(0, len(txt), 18)]:
                draw.text((28, y), line, fill=(28, 30, 35), font=f_body)
                y += 34
                if y > h - 60:
                    break
            # 底部互动栏
            draw.line([(24, h - 46), (w - 24, h - 46)], fill=(225, 228, 232), width=1)
            draw.text((30, h - 36), f"评论 {rng.randint(12,999)}   转发 {rng.randint(5,300)}   点赞 {rng.randint(50,9999)}", fill=(130, 136, 145), font=pick_cn_font(15))
            eff_tag = "caption_compression"

        elif style == 1:
            # 小红书/抖音黄底/粉底/淡绿底备忘录文字图
            bg = rng.choice([(252, 250, 178), (254, 243, 199), (236, 253, 245), (243, 232, 255), (255, 241, 242)])
            draw.rectangle([0, 0, w, h], fill=bg)
            hl = rng.choice([(186, 230, 253), (254, 215, 170), (187, 247, 208)])
            f_big = pick_cn_font(rng.randint(28, 36))
            title = rng.choice(topics)
            y = 64
            for idx_l, seg in enumerate([title[k : k + 11] for k in range(0, len(title), 11)]):
                if idx_l == 0:
                    draw.rectangle([34, y + 6, min(w - 30, 34 + len(seg) * 34), y + 40], fill=hl)
                draw.text((36, y), seg, fill=(24, 24, 27), font=f_big)
                y += 56
            body = rng.choice(bodies)
            f_sm = pick_cn_font(22)
            for seg in [body[k : k + 16] for k in range(0, len(body), 16)][:4]:
                draw.text((36, y + 18), seg, fill=(45, 45, 50), font=f_sm)
                y += 36
            eff_tag = "caption_compression"

        elif style == 2:
            # 蓝绿/紫黑/暖橙渐变大字封面海报 + 图形角标（专治图 8 误报！）
            c1 = np.array([rng.randint(10, 80), rng.randint(25, 130), rng.randint(45, 160)], dtype=np.float32)
            c2 = np.array([rng.randint(20, 150), rng.randint(90, 210), rng.randint(100, 230)], dtype=np.float32)
            yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
            xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
            mix = np.clip(0.6 * yy + 0.4 * xx, 0, 1)[..., None]
            grad = (c1 * (1 - mix) + c2 * mix).astype(np.uint8)
            img = Image.fromarray(grad, mode="RGB")
            draw = ImageDraw.Draw(img)
            # 右上角圆形图标/表情占位
            if rng.random() < 0.7:
                cx, cy, r = w - 90, 85, rng.randint(36, 52)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 204, 21), outline=(217, 119, 6), width=3)
                draw.ellipse([cx - 16, cy - 12, cx - 6, cy - 2], fill=(30, 30, 30))
                draw.ellipse([cx + 6, cy - 12, cx + 16, cy - 2], fill=(30, 30, 30))
                draw.line([(cx - 14, cy + 16), (cx + 14, cy + 12)], fill=(30, 30, 30), width=4)
            f_huge = pick_cn_font(rng.randint(40, 56))
            title = rng.choice(topics)
            lines = [title[k : k + 7] for k in range(0, len(title), 7)][:3]
            y = h // 2 - len(lines) * 38
            for ln in lines:
                txt_col = rng.choice([(254, 240, 138), (255, 255, 255), (224, 242, 254)])
                draw.text((42, y + 3), ln, fill=(10, 20, 30), font=f_huge)
                draw.text((40, y), ln, fill=txt_col, font=f_huge)
                y += 72
            eff_tag = "sticker"

        else:
            # 深色/浅色 App 网格卡片列表 UI（专治图 12 / 图 13 误报！）
            dark = rng.random() < 0.55
            bg = (18, 20, 24) if dark else (244, 241, 234)
            card = (34, 38, 46) if dark else (255, 255, 255)
            fg = (232, 236, 242) if dark else (30, 35, 42)
            sub = (148, 163, 184) if dark else (107, 114, 128)
            draw.rectangle([0, 0, w, h], fill=bg)
            cols = rng.choice([2, 3, 4])
            n_rows = rng.choice([4, 5, 6])
            pad = 12
            cw = (w - pad * (cols + 1)) // cols
            ch = (h - pad * (n_rows + 1)) // n_rows
            f_card = pick_cn_font(14)
            f_sub = pick_cn_font(11)
            for rr in range(n_rows):
                for cc in range(cols):
                    x0 = pad + cc * (cw + pad)
                    y0 = pad + rr * (ch + pad)
                    draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, fill=card, outline=(70, 76, 88) if dark else (220, 216, 208), width=1)
                    draw.text((x0 + 8, y0 + 8), f"节点-{rr+1}{cc+1}", fill=fg, font=f_card)
                    draw.text((x0 + 8, y0 + max(26, ch - 22)), f"{rng.randint(15,280)} ms", fill=(239, 68, 68) if rng.random() < 0.3 else sub, font=f_sub)
            eff_tag = "source"

        fp = out_dir / f"ui_poster_{i:05d}.jpg"
        sha, _ = save_clean_jpeg(img, fp, max_side=512)
        if sha in seen_shas:
            fp.unlink(missing_ok=True)
            continue
        seen_shas.add(sha)
        rows.append(
            {
                "sample_id": f"v31_ui_{i:05d}",
                "dataset": "v31_ui_posters",
                "source": "v31_ui_posters",
                "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                "group_id": f"ui_style_{style}_{i // 20}",
                "family": "real_ui_poster",
                "label": 0,
                "sha256": sha,
                "effect": eff_tag,
                "strength": "light" if eff_tag != "source" else "unknown",
                "modality": "vision",
            }
        )
    return rows


def _decode_pq_image(val) -> Optional[Image.Image]:
    """从 pyarrow parquet 图像列（dict{'bytes': ...} 或 raw bytes）极速解码 PIL Image。"""
    import io

    if isinstance(val, dict):
        b = val.get("bytes")
        if b:
            return Image.open(io.BytesIO(b))
        p = val.get("path")
        if p and Path(p).exists():
            return Image.open(p)
    elif isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val))
    elif isinstance(val, Image.Image):
        return val
    return None


def fetch_openfake_core(
    out_dir: Path,
    target_per_class: int,
    seen_shas: Set[str],
    blind_dhashes: List[int],
) -> Tuple[List[Dict], Dict[str, int]]:
    """高速 4 线程直下 OpenFake core 轻分片 (82~140 MB)，5 分钟拉满现代 Flux/Imagen4/MJ 与自然摄影。"""
    from concurrent.futures import ThreadPoolExecutor
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    api = HfApi(endpoint=ep)
    tree = list(api.list_repo_tree("ComplexDataLab/OpenFake", repo_type="dataset", recursive=True))
    small_shards = sorted(
        [
            f.path
            for f in tree
            if getattr(f, "path", "").startswith("core/train-")
            and f.path.endswith(".parquet")
            and getattr(f, "size", 0) <= 250 * 1024 * 1024
        ]
    )
    rng = random.Random(2026)
    rng.shuffle(small_shards)
    batch_shards = small_shards[:16]
    print(f"[OpenFake-Core] 选中 {len(batch_shards)} 个轻分片 (82~140MB)，4 线程并发下载 ({ep})...", flush=True)

    def _dl(sh: str) -> str:
        return hf_hub_download(repo_id="ComplexDataLab/OpenFake", filename=sh, repo_type="dataset", endpoint=ep)

    rows: List[Dict] = []
    stats = Counter()
    n_real = 0
    n_fake = 0
    g_idx = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl, sh) for sh in batch_shards]
        for s_idx, fut in enumerate(futs):
            if n_real >= target_per_class and n_fake >= target_per_class:
                break
            try:
                local_pq = fut.result()
            except Exception as e:
                print(f"[OpenFake-Core] 分片 {s_idx+1} 下载失败跳过: {e}", flush=True)
                continue
            print(f"[OpenFake-Core] 解析分片 {s_idx+1}/{len(futs)}: {Path(local_pq).name} ({time.time()-t0:.1f}s)", flush=True)
            pf = pq.ParquetFile(local_pq)
            for rg in range(pf.num_row_groups):
                if n_real >= target_per_class and n_fake >= target_per_class:
                    break
                tbl = pf.read_row_group(rg, columns=["image", "label", "model"])
                cols = tbl.to_pydict()
                n_rg = len(cols["label"])
                order = list(range(n_rg))
                rng.shuffle(order)
                for k in order:
                    if n_real >= target_per_class and n_fake >= target_per_class:
                        break
                    lbl_str = str(cols["label"][k] or "").lower().strip()
                    if lbl_str == "real":
                        lbl = 0
                        if n_real >= target_per_class:
                            continue
                    elif lbl_str == "fake":
                        lbl = 1
                        if n_fake >= target_per_class:
                            continue
                    else:
                        continue

                    model_tag = str(cols["model"][k] or "unknown").strip().replace("/", "_").replace(" ", "_")[:36]
                    if lbl == 1 and stats[f"model_{model_tag}"] >= int(target_per_class * 0.25):
                        continue

                    im = _decode_pq_image(cols["image"][k])
                    if im is None:
                        stats["decode_err"] += 1
                        continue

                    fp = out_dir / ("fake" if lbl == 1 else "real") / f"of_{g_idx:06d}_{model_tag}.jpg"
                    g_idx += 1
                    try:
                        sha, dh = save_clean_jpeg(im, fp, max_side=512)
                    except Exception:
                        stats["decode_err"] += 1
                        continue

                    if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, max_hamming=4):
                        fp.unlink(missing_ok=True)
                        stats["dedup_blocked"] += 1
                        continue

                    seen_shas.add(sha)
                    if lbl == 0:
                        n_real += 1
                    else:
                        n_fake += 1
                        stats[f"model_{model_tag}"] += 1

                    rows.append(
                        {
                            "sample_id": f"v31_of_{g_idx:06d}",
                            "dataset": "OpenFake-Core-v31",
                            "source": "OpenFake-Core",
                            "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                            "group_id": f"of_{model_tag}_{g_idx // 50}",
                            "family": model_tag if lbl == 1 else f"real_{model_tag}",
                            "label": lbl,
                            "sha256": sha,
                            "effect": "source",
                            "strength": "unknown",
                            "modality": "vision",
                        }
                    )
                    total = n_real + n_fake
                    if total % 1000 == 0:
                        print(f"[OpenFake-Core] real={n_real}/{target_per_class}, fake={n_fake}/{target_per_class}, blocked={stats['dedup_blocked']} ({time.time()-t0:.1f}s)", flush=True)

    return rows, dict(stats)


def fetch_hemg_general_art(
    out_dir: Path,
    target_per_class: int,
    seen_shas: Set[str],
    blind_dhashes: List[int],
) -> Tuple[List[Dict], Dict[str, int]]:
    """高速 4 线程直下 Hemg/AI-Generated-vs-Real-Images-Datasets（AiArtData=0->AI, RealArt=1->Real）。"""
    from concurrent.futures import ThreadPoolExecutor
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    api = HfApi(endpoint=ep)
    info = api.dataset_info("Hemg/AI-Generated-vs-Real-Images-Datasets")
    shards = sorted([f.rfilename for f in (info.siblings or []) if f.rfilename.endswith(".parquet")])
    rng = random.Random(2027)

    def _dl(sh: str) -> str:
        return hf_hub_download(repo_id="Hemg/AI-Generated-vs-Real-Images-Datasets", filename=sh, repo_type="dataset", endpoint=ep)

    rows: List[Dict] = []
    stats = Counter()
    n_real = 0
    n_fake = 0
    g_idx = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl, sh) for sh in shards]
        for s_idx, fut in enumerate(futs):
            if n_real >= target_per_class and n_fake >= target_per_class:
                break
            try:
                local_pq = fut.result()
            except Exception as e:
                print(f"[Hemg-General] 分片 {s_idx+1} 失败跳过: {e}", flush=True)
                continue
            print(f"[Hemg-General] 解析分片 {s_idx+1}/{len(futs)}: {Path(local_pq).name} ({time.time()-t0:.1f}s)", flush=True)
            pf = pq.ParquetFile(local_pq)
            for rg in range(pf.num_row_groups):
                if n_real >= target_per_class and n_fake >= target_per_class:
                    break
                tbl = pf.read_row_group(rg, columns=["image", "label"])
                cols = tbl.to_pydict()
                order = list(range(len(cols["label"])))
                rng.shuffle(order)
                for k in order:
                    if n_real >= target_per_class and n_fake >= target_per_class:
                        break
                    raw_lbl = int(cols["label"][k])
                    if raw_lbl == 0:
                        lbl = 1
                        if n_fake >= target_per_class:
                            continue
                    elif raw_lbl == 1:
                        lbl = 0
                        if n_real >= target_per_class:
                            continue
                    else:
                        continue

                    im = _decode_pq_image(cols["image"][k])
                    if im is None:
                        stats["decode_err"] += 1
                        continue

                    fp = out_dir / ("fake" if lbl == 1 else "real") / f"hemg_{g_idx:06d}.jpg"
                    g_idx += 1
                    try:
                        sha, dh = save_clean_jpeg(im, fp, max_side=512)
                    except Exception:
                        stats["decode_err"] += 1
                        continue

                    if sha in seen_shas or is_near_duplicate(dh, blind_dhashes, max_hamming=4):
                        fp.unlink(missing_ok=True)
                        stats["dedup_blocked"] += 1
                        continue

                    seen_shas.add(sha)
                    if lbl == 0:
                        n_real += 1
                    else:
                        n_fake += 1

                    rows.append(
                        {
                            "sample_id": f"v31_hemg_{g_idx:06d}",
                            "dataset": "Hemg-AIvsReal-v31",
                            "source": "Hemg-General",
                            "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                            "group_id": f"hemg_{lbl}_{g_idx // 50}",
                            "family": "ai_art_general" if lbl == 1 else "real_art_general",
                            "label": lbl,
                            "sha256": sha,
                            "effect": "source",
                            "strength": "unknown",
                            "modality": "vision",
                        }
                    )
                    total = n_real + n_fake
                    if total % 1000 == 0:
                        print(f"[Hemg-General] real={n_real}/{target_per_class}, fake={n_fake}/{target_per_class}, blocked={stats['dedup_blocked']} ({time.time()-t0:.1f}s)", flush=True)

    return rows, dict(stats)


def build_text_v31_hard_negatives(df_text_v3: pd.DataFrame) -> pd.DataFrame:
    """补充抖音/快手正常科技评测、生活娱乐、带 UI 碎片困难负例（零串扰、治正常视频误报垃圾引流）。"""
    rng = random.Random(20260315)
    templates = [
        "扒完刷屏的 AI 宣传片：一键直出其实是仿造，厉害的还是人，这两天 GPT-6.3 和 Gemini 新版本一出来大家都去实测了",
        "刚接触 AI 的大学生不要去折腾工具配置，目前不同大模型能力正在走向平权，重点还是做好前端审美与工程架构",
        "三年前 AI 画图连手指都画不明白，如今 8K 写实已经很难辨别真伪，视频生成也实现了长镜头连贯输出",
        "实测最新旗舰手机端侧离线推理速度，跑视觉模型只要几十毫秒，全程断网运行保护老人隐私安全",
        "今天给大家聊聊国产开源大模型怎么部署到自己电脑上，步骤很简单，显卡 8G 就能流畅体验本地问答",
        "经典老歌翻唱现场，一首上海滩献给直播间的各位老朋友，喜欢听歌的可以点个赞支持一下",
        "周末逛菜市场买点新鲜排骨和玉米，回家给爸妈炖一锅清淡汤，做法简单又营养，大家也可以试试",
        "窗外是人工智能时代，窗内是高三学子十年寒窗苦读，科技发展再快基础学科的逻辑思维依然最重要",
        "这期视频客观评测一下几款常用剪辑软件的字幕识别准确率，没有任何广告推广，纯个人使用体验分享",
        "立秋之后早晚温差大，家里有高血压老人的记得按时在正规医院复查，遵医嘱服药，别信网上偏方",
        "整理了最新退休养老金认证和医保电子凭证的官方操作流程，在国家医保服务平台就能免费办好",
        "今天带大家参观一下西安交大兴庆校区的梧桐道，秋天的风景真的太出片了，拍照完全不用加滤镜",
        "很多朋友问新发布的视频剪辑 APP 好不好用，免费版基础功能完全够日常记录生活，没必要乱开会员",
        "科普一下什么是语音克隆技术，平时接到陌生电话说急用钱的一定要挂断后用原号码回拨本人核实",
        "教大家一个整理手机相册和清理微信缓存的小技巧，打开系统设置里的存储空间就能释放十几个 G",
        "分享一套适合中老年人饭后散步的热身拉伸动作，幅度轻柔不伤膝盖，每天坚持二十分钟精神头更好",
    ]
    ui_prefixes = ["", "个人观点仅供参考 ", "全屏观看 ", "图文分享 ", "章节 下一章 ", "相关搜索 科技前沿 "]
    ui_suffixes = ["", " 展开", " 个人观点仅供参考", " 拍同款", " 分享你的想法", " 1天前"]

    existing_hashes = set(df_text_v3["text_hash"].dropna().astype(str))
    extra_rows = []
    for i in range(800):
        base = rng.choice(templates)
        if rng.random() < 0.45:
            base = base + " " + rng.choice(templates)[: rng.randint(18, 42)]
        txt = (rng.choice(ui_prefixes) + base + rng.choice(ui_suffixes)).strip()
        th = hashlib.md5(txt.encode("utf-8")).hexdigest()
        if th in existing_hashes:
            continue
        existing_hashes.add(th)
        zh = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
        scene = 0 if ("科普" in txt or "医保" in txt or "反诈" in txt) else (2 if ("医院" in txt or "拉伸" in txt) else 4)
        extra_rows.append(
            {
                "sample_id": f"v31_txt_hn_{i:04d}",
                "source": "v31_douyin_hard_neg",
                "sub_source": "tech_life_ui_neg",
                "text": txt,
                "char_len": len(txt),
                "zh_ratio": round(zh / max(1, len(txt)), 4),
                "text_hash": th,
                "group_id": f"v31_hn_{i // 10}",
                "risk_label": 0,
                "fraud_type": 0,
                "scene_label": scene,
                "ai_text_label": -1,
                "cluster_id": f"v31_hn_c_{i // 20}",
                "block_id": f"v31_hn_b_{i // 40}",
                "split": "train" if i < 680 else ("val" if i < 740 else "calib"),
                "in_old_train": False,
            }
        )

    df_extra = pd.DataFrame(extra_rows)
    return pd.concat([df_text_v3, df_extra], ignore_index=True)


def assign_splits(rows: List[Dict], seed: int = 2026) -> List[Dict]:
    """按 group_id 严隔离切分新增样本为 train (88%) / val (6%) / calib (6%)。"""
    rng = random.Random(seed)
    groups = sorted({r["group_id"] for r in rows})
    rng.shuffle(groups)
    n = len(groups)
    n_val = max(1, int(n * 0.06))
    n_cal = max(1, int(n * 0.06))
    val_g = set(groups[:n_val])
    cal_g = set(groups[n_val : n_val + n_cal])
    for r in rows:
        g = r["group_id"]
        if g in val_g:
            r["split"] = "val"
        elif g in cal_g:
            r["split"] = "calib"
        else:
            r["split"] = "train"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 SilverEye v3.1 补盲数据集与零泄漏审计报告")
    parser.add_argument("--openfake-per-class", type=int, default=9000, help="OpenFake-Core 每类拉取张数")
    parser.add_argument("--hemg-per-class", type=int, default=2500, help="Hemg 通用艺术/实拍每类拉取张数")
    parser.add_argument("--ui-posters", type=int, default=2400, help="合成中文短视频 UI/文字海报困难负例张数")
    args = parser.parse_args()

    t0 = time.time()
    v3_vis_path = ROOT / "03_splits_v3/vision_splits_v3.parquet"
    v3_txt_path = ROOT / "03_splits_v3/text_splits_v3.parquet"
    df_v3 = pd.read_parquet(v3_vis_path)
    df_t3 = pd.read_parquet(v3_txt_path)

    seen_shas, blind_dhashes = load_blind_and_existing_fingerprints(df_v3)

    extra_root = ROOT / "02_cleaned_v3/v31_extra"
    print(f"\n=== [1/4] 合成 {args.ui_posters} 张中文短视频 UI/渐变大字海报困难负例 ===", flush=True)
    ui_rows = generate_ui_and_poster_negatives(extra_root / "ui_posters", args.ui_posters, seen_shas)
    ui_rows = assign_splits(ui_rows, seed=101)
    print(f"[UI-Posters] 完成: {len(ui_rows)} 张", flush=True)

    print(f"\n=== [2/4] 流式拉取 OpenFake-Core (目标每类 {args.openfake_per_class} 张，严格防盲测泄漏) ===", flush=True)
    of_rows, of_stats = fetch_openfake_core(extra_root / "openfake_core", args.openfake_per_class, seen_shas, blind_dhashes)
    of_rows = assign_splits(of_rows, seed=202)
    print(f"[OpenFake-Core] 完成: {len(of_rows)} 张 | stats={json.dumps(of_stats, ensure_ascii=False)[:260]}", flush=True)

    print(f"\n=== [3/4] 流式拉取 Hemg 通用 AI/实拍 (目标每类 {args.hemg_per_class} 张，严格防盲测泄漏) ===", flush=True)
    hemg_rows, hemg_stats = fetch_hemg_general_art(extra_root / "hemg_general", args.hemg_per_class, seen_shas, blind_dhashes)
    hemg_rows = assign_splits(hemg_rows, seed=303)
    print(f"[Hemg-General] 完成: {len(hemg_rows)} 张 | stats={hemg_stats}", flush=True)

    all_new_vis = ui_rows + of_rows + hemg_rows
    df_new = pd.DataFrame(all_new_vis)
    for col in df_v3.columns:
        if col not in df_new.columns:
            df_new[col] = None
    df_new = df_new[df_v3.columns]
    df_v31 = pd.concat([df_v3, df_new], ignore_index=True)

    # 最终二次校验：确保 blind_test 与 train/val/calib 零 SHA256 重叠
    bl_shas = set(df_v31[df_v31["split"] == "blind_test"]["sha256"].dropna().astype(str))
    tr_shas = set(df_v31[df_v31["split"].isin(["train", "val", "calib"])]["sha256"].dropna().astype(str))
    overlap = len(bl_shas & tr_shas)
    assert overlap == 0, f"发现盲测 SHA256 重叠: {overlap}"

    out_vis_p = ROOT / "03_splits_v3/vision_splits_v31.parquet"
    df_v31.to_parquet(out_vis_p, index=False)

    print("\n=== [4/4] 补充抖音/科技/生活文本困难负例并写入 text_splits_v31.parquet ===", flush=True)
    df_t31 = build_text_v31_hard_negatives(df_t3)
    out_txt_p = ROOT / "03_splits_v3/text_splits_v31.parquet"
    df_t31.to_parquet(out_txt_p, index=False)

    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "blind_sha256_overlap": overlap,
        "vision_v3_rows": int(len(df_v3)),
        "vision_v31_rows": int(len(df_v31)),
        "vision_new_added": int(len(df_new)),
        "vision_new_breakdown": {
            "ui_posters": int(len(ui_rows)),
            "openfake_core": int(len(of_rows)),
            "hemg_general": int(len(hemg_rows)),
        },
        "vision_v31_split_counts": {k: int(v) for k, v in df_v31["split"].value_counts().items()},
        "vision_v31_train_label_counts": {str(k): int(v) for k, v in df_v31[df_v31["split"] == "train"]["label"].value_counts().items()},
        "openfake_stats": of_stats,
        "hemg_stats": hemg_stats,
        "text_v3_rows": int(len(df_t3)),
        "text_v31_rows": int(len(df_t31)),
        "text_new_hard_neg": int(len(df_t31) - len(df_t3)),
    }
    audit_p = ROOT / "reports/v31_data_audit.json"
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== v3.1 数据补盲与防泄漏审计全部完成 ===")
    print(f"  视觉切分: {len(df_v3)} -> {len(df_v31)} (+{len(df_new)} 张) -> {out_vis_p}")
    print(f"  文本切分: {len(df_t3)} -> {len(df_t31)} (+{len(df_t31)-len(df_t3)} 条) -> {out_txt_p}")
    print(f"  盲测重叠: {overlap} (PASS)")
    print(f"  审计报告: {audit_p}")


if __name__ == "__main__":
    main()
