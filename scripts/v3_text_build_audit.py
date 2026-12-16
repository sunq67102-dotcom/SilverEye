"""
SilverEye-Base v3.0 文本模态数据清洗、多任务标签对齐、L1-L3 BGE 语义防泄露去重、
严格连通簇切分与全量审计脚本。

产出：
  - D:\SilverEye-Workspace\03_splits_v3\text_splits_v3.parquet
  - D:\SilverEye-Workspace\03_splits_v3\text_adversarial_probes.jsonl (仅诊断回归，严禁训练)
  - D:\SilverEye-Workspace\reports\v3_text_dedup_audit.json
"""
import hashlib
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(r"D:\SilverEye-Workspace")
sys.path.insert(0, str(ROOT / ".cache/v3pkgs"))
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["TORCH_HOME"] = str(ROOT / ".cache/torch")
os.environ["TEMP"] = str(ROOT / ".cache/tmp")
os.environ["TMP"] = str(ROOT / ".cache/tmp")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import faiss
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoTokenizer

OUT_DIR = ROOT / "03_splits_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT / ".cache/v3prep"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261215
RAW_TEXT = ROOT / "01_raw_v3" / "text"
LOCAL_BGE = ROOT / ".cache" / "text_models" / "bge-small-zh-v1.5"
LOCAL_MINIRBT = ROOT / ".cache" / "text_models" / "minirbt-h256"

def local_hf_or_raw(repo_id: str, filename: str) -> Path:
    p = RAW_TEXT / repo_id.replace("/", "__") / filename
    if p.exists() and p.stat().st_size > 0:
        return p
    return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_files_only=True))
RNG = random.Random(SEED)

# 场景 5 类（与现有接口完全对齐）
SCENE_MAP = {
    "news": 0,      # 新闻 / 时政 / 社会 / 反诈通报
    "commerce": 1,  # 带货 / 电商 / 消费
    "medical": 2,   # 医疗 / 健康养生
    "finance": 3,   # 金融 / 理财 / 社保 / 贷款
    "entertain": 4, # 娱乐 / 生活 / 情感 / 科普口播
}

# 精细风险子类 7 类（-1 = 未知子类）
FRAUD_TYPE_NAMES = {
    0: "正常安全",
    1: "冒充客服/公检法/政务补贴",
    2: "投资理财/荐股/黑贷提现",
    3: "杀猪盘/情感人设诱导",
    4: "虚假购物/刷单返利/传销微商",
    5: "神医神药/夸大养生/违禁药",
    6: "垃圾引流/赌博/办证黑产",
}

WATERMARK_RE = re.compile(
    r"(https?://\S+|www\.\S+|<[^>]+>|抖音号[:：]\s*\S+|快手号[:：]\s*\S+|点击左下角|关注点赞不迷路)",
    re.IGNORECASE,
)
# 剥离对话中的说话人前缀（如 "李婷: ", "发言人4：", "客服A："），杜绝说话人格式捷径！
SPEAKER_PREFIX_RE = re.compile(
    r"(?:^|\n)\s*(?:发言人\s*\d+|说话人\s*\d+|客服\s*[A-Za-z0-9]*|受害人|诈骗者|骗子|用户|民警|警察|[\u4e00-\u9fff]{2,4})\s*[:：]\s*"
)
WS_RE = re.compile(r"\s+")
ZH_RE = re.compile(r"[\u4e00-\u9fff]")
HARDNEG_KEYWORDS_RE = re.compile(
    r"(诈骗|骗局|反诈|防骗|民警|警方|公安|警惕|上当|受骗|转账|汇款|银行卡|安全账户|验证码|百万保障|冒充客服|养老金|养老补贴|保健品|降压药|糖尿病|神药|免费领|中奖|刷单|杀猪盘|非法集资|传销)"
)


def zh_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(ZH_RE.findall(text)) / max(1, len(text))


def norm_hash(text: str) -> str:
    norm = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9]", "", text.lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:16]


def clean_text(text: str, strip_speakers: bool = False, max_chars: int = 480) -> str:
    if not isinstance(text, str):
        return ""
    t = text.replace("\u3000", " ").replace("\r\n", "\n").replace("\r", "\n")
    if strip_speakers:
        t = SPEAKER_PREFIX_RE.sub(" ", t)
    t = WATERMARK_RE.sub(" ", t)
    t = t.replace("\n", " ")
    t = WS_RE.sub(" ", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars]
        for p in ("。", "！", "？", "；", "，"):
            idx = cut.rfind(p)
            if idx >= max_chars // 2:
                cut = cut[: idx + 1]
                break
        t = cut.strip()
    return t


def crop_to_short_video_len(text: str, rng: random.Random, min_c: int = 45, max_c: int = 240) -> str:
    """对长新闻/文章按自然标点裁切至短视频口播常见长度，消除字长分布捷径。"""
    if len(text) <= max_c:
        return text
    target = rng.randint(min_c, min(len(text), max_c))
    cut = text[:target]
    for p in ("。", "！", "？", "；", "，"):
        idx = cut.rfind(p)
        if idx >= min_c:
            return cut[: idx + 1].strip()
    return cut.strip()


def make_rec(
    sample_id: str,
    source: str,
    sub_source: str,
    text: str,
    group_id: str,
    risk_label: int,
    fraud_type: int,
    scene_label: int = -1,
    ai_text_label: int = -1,
    force_split: str = "",
) -> Dict[str, Any]:
    return {
        "sample_id": sample_id,
        "source": source,
        "sub_source": sub_source,
        "text": text,
        "char_len": len(text),
        "zh_ratio": round(zh_ratio(text), 4),
        "text_hash": norm_hash(text),
        "group_id": group_id,
        "risk_label": int(risk_label),
        "fraud_type": int(fraud_type),
        "scene_label": int(scene_label),
        "ai_text_label": int(ai_text_label),
        "force_split": force_split,
    }


def load_quanshiyun_csvs(seen: set) -> List[Dict[str, Any]]:
    """拉取 quanshiyun/anti_fraud_dataset 12 个精细分类诈骗 CSV，兼顾对话与单人口播独白。"""
    cat_specs = [
        ("冒充客服诈骗(200).csv", "impersonate_cs", 1, SCENE_MAP["commerce"]),
        ("“杀猪盘” 诈骗(200).csv", "pig_butchering", 3, SCENE_MAP["entertain"]),
        ("投资诈骗(200).csv", "investment", 2, SCENE_MAP["finance"]),
        ("虚拟货币诈骗(200).csv", "crypto", 2, SCENE_MAP["finance"]),
        ("网络贷款诈骗(162).csv", "loan", 2, SCENE_MAP["finance"]),
        ("兼职刷单诈骗(140).csv", "brush_order", 4, SCENE_MAP["commerce"]),
        ("虚假购物诈骗(200).csv", "fake_shopping", 4, SCENE_MAP["commerce"]),
        ("二手交易诈骗(200).csv", "secondhand", 4, SCENE_MAP["commerce"]),
        ("传销诈骗(140).csv", "mlm", 4, SCENE_MAP["commerce"]),
        ("微商代理诈骗(200).csv", "weishang", 4, SCENE_MAP["commerce"]),
        ("网络赌博诈骗(200).csv", "gambling", 6, SCENE_MAP["entertain"]),
        ("短信诈骗(200).csv", "sms_scam", 6, -1),
    ]
    recs = []
    for fname, tag, ftype, sc_lbl in cat_specs:
        p = local_hf_or_raw("quanshiyun/anti_fraud_dataset", fname)
        df = pd.read_csv(p)
        cols = {c.lower().strip(): c for c in df.columns}
        c_case = cols.get("case", df.columns[0])
        c_content = cols.get("content", df.columns[2] if len(df.columns) > 2 else df.columns[-2])
        c_fraud = cols.get("is_fraud", df.columns[-1])

        for case_id, g in df.groupby(c_case, sort=False):
            grp = f"qsy_csv_{tag}_{case_id}"
            all_utts = [str(x).strip() for x in g[c_content].dropna().tolist() if str(x).strip()]
            fraud_mask = g[c_fraud].astype(str).str.lower().isin(["true", "1", "yes"])
            fraud_utts = [str(x).strip() for x in g.loc[fraud_mask, c_content].dropna().tolist() if str(x).strip()]

            # 1) 完整对话剥离说话人版（若有涉诈内容）
            if fraud_utts:
                full_t = clean_text(" ".join(all_utts), strip_speakers=True, max_chars=460)
                if len(full_t) >= 20 and zh_ratio(full_t) >= 0.45:
                    h = norm_hash(full_t)
                    if h not in seen:
                        seen.add(h)
                        recs.append(make_rec(
                            f"qsy_full_{tag}_{case_id}", "quanshiyun_csv", tag,
                            full_t, grp, risk_label=1, fraud_type=ftype, scene_label=sc_lbl,
                        ))
                # 2) 单人骗子话术拼接版（模拟短视频单人口播场景，共享同 group_id 绝不跨集！）
                solo_t = clean_text(" ".join(fraud_utts), strip_speakers=True, max_chars=360)
                if len(solo_t) >= 22 and zh_ratio(solo_t) >= 0.45:
                    h2 = norm_hash(solo_t)
                    if h2 not in seen:
                        seen.add(h2)
                        recs.append(make_rec(
                            f"qsy_solo_{tag}_{case_id}", "quanshiyun_csv_solo", tag,
                            solo_t, grp, risk_label=1, fraud_type=ftype, scene_label=sc_lbl,
                        ))
    print(f"[quanshiyun_csv] kept={len(recs)}")
    return recs


def load_quanshiyun_alpaca(seen: set, max_pos: int = 4500, max_neg: int = 4500) -> List[Dict[str, Any]]:
    """拉取 quanshiyun alpaca 对话集，剥离说话人前缀防捷径，均衡抽取诈骗对话与真实口语正常对话。"""
    recs = []
    pos_pool, neg_pool = [], []
    for fname in ("train0902_alpaca.jsonl", "eval0902_alpaca.jsonl", "test0902_alpaca.jsonl"):
        p = local_hf_or_raw("quanshiyun/anti_fraud_dataset", fname)
        raw = p.read_text(encoding="utf-8", errors="ignore").strip()
        items = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        for i, obj in enumerate(items):
            inp = str(obj.get("input", "")).strip()
            out_str = str(obj.get("output", "")).strip()
            try:
                out_obj = json.loads(out_str)
                is_f = bool(out_obj.get("is_fraud", False))
                reason = str(out_obj.get("reason", ""))
            except Exception:
                is_f = '"is_fraud": true' in out_str.lower()
                reason = out_str
            txt = clean_text(inp, strip_speakers=True, max_chars=460)
            if len(txt) < 20 or zh_ratio(txt) < 0.45:
                continue
            # 根据 reason 粗分具体诈骗子类（无明确依据则标 -1 掩码，不硬猜）
            ftype = 0
            if is_f:
                if re.search(r"客服|公检法|公安|警|法院|社保|医保|补贴|政府|快递|理赔|百万保障", txt + reason):
                    ftype = 1
                elif re.search(r"投资|理财|股票|荐股|炒股|虚拟币|比特币|贷款|借贷|提现|高收益|稳赚", txt + reason):
                    ftype = 2
                elif re.search(r"杀猪盘|恋爱|感情|相亲|结婚|交友|陪伴", txt + reason):
                    ftype = 3
                elif re.search(r"刷单|兼职|返利|传销|微商|代理|购物|二手|下单|中奖", txt + reason):
                    ftype = 4
                elif re.search(r"保健品|神药|偏方|医疗|治病|癌症|高血压|糖尿病|养生", txt + reason):
                    ftype = 5
                elif re.search(r"赌博|博彩|彩票|色情|办证", txt + reason):
                    ftype = 6
                else:
                    ftype = -1
            item = (f"qsy_alp_{fname[:4]}_{i:05d}", txt, int(is_f), ftype)
            (pos_pool if is_f else neg_pool).append(item)

    RNG.shuffle(pos_pool)
    RNG.shuffle(neg_pool)
    kept_pos = kept_neg = 0
    for sid, txt, y, ftype in pos_pool:
        if kept_pos >= max_pos:
            break
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        recs.append(make_rec(sid, "quanshiyun_alpaca", "fraud_dialogue", txt, f"qsy_alp_{h}", 1, ftype, -1))
        kept_pos += 1
    for sid, txt, y, ftype in neg_pool:
        if kept_neg >= max_neg:
            break
        h = norm_hash(txt)
        if h in seen:
            continue
        seen.add(h)
        recs.append(make_rec(sid, "quanshiyun_alpaca", "normal_dialogue", txt, f"qsy_alp_{h}", 0, 0, -1))
        kept_neg += 1
    print(f"[quanshiyun_alpaca] kept_pos={kept_pos}, kept_neg={kept_neg}")
    return recs


def load_vanila434_elder(seen: set) -> List[Dict[str, Any]]:
    """拉取 vanila434 涉老诈骗全表（中简+繁，明确保留官方 holdout 至 blind_test）。"""
    recs = []
    # 先加载 holdout 锁定为 blind_test
    files = [
        ("holdout_rows.csv", "blind_test"),
        ("chinese_immigrant_scam_detection.csv", ""),
        ("seed_rows_v3.csv", ""),
        ("training_rows.csv", ""),
    ]
    for fn, force_sp in files:
        p = local_hf_or_raw("vanila434/chinese-american-elder-fraud-qa", fn)
        df = pd.read_csv(p)
        for idx, row in df.iterrows():
            script = str(row.get("script", "")).lower()
            if script == "romanized":
                continue
            lbl = str(row.get("label", "")).lower().strip()
            if lbl in ("scam", "fraud", "phishing", "1"):
                y = 1
            elif lbl in ("safe", "legitimate", "normal", "0"):
                y = 0
            else:
                continue  # ambiguous 跳过，避免脏边界
            t = clean_text(str(row.get("text", "")), max_chars=420)
            if len(t) < 15 or zh_ratio(t) < 0.35:
                continue
            h = norm_hash(t)
            if h in seen:
                continue
            seen.add(h)
            sub = str(row.get("sub_type", "elder_general"))
            if y == 0:
                ftype = 0
            elif re.search(r"police|gov|irs|consulate|immigration|medicare|bank|support|tech|wechat|公检|警|客服|医保|税|领事", (sub + t).lower()):
                ftype = 1
            elif re.search(r"invest|crypto|stock|loan|投资|理财|股票", (sub + t).lower()):
                ftype = 2
            elif re.search(r"romance|pig|杀猪|情感|恋", (sub + t).lower()):
                ftype = 3
            elif re.search(r"health|medicine|cure|神药|保健|医|治", (sub + t).lower()):
                ftype = 5
            else:
                ftype = 1
            gid = f"elder_{row.get('id', h)}"
            recs.append(make_rec(
                f"elder_{fn[:4]}_{idx:04d}",
                "vanila434_elder_holdout" if force_sp else "vanila434_elder",
                sub[:40], t, gid, y, ftype, -1, force_split=force_sp,
            ))
    print(f"[vanila434_elder] kept={len(recs)} (pos={sum(r['risk_label']==1 for r in recs)}, neg={sum(r['risk_label']==0 for r in recs)})")
    return recs


def load_leon_phone_blind(seen: set) -> List[Dict[str, Any]]:
    """整库留出 leon202508/cn-antifraud 真实中文电话口语 ASR 至 blind_test。"""
    p = local_hf_or_raw("leon202508/cn-antifraud", "AntiFraudDataSetLite.csv")
    df = pd.read_csv(p)
    recs = []
    for idx, row in df.iterrows():
        t = clean_text(str(row.get("txt", "")), max_chars=480)
        if len(t) < 18 or zh_ratio(t) < 0.50:
            continue
        y = int(row.get("isfraud", -1))
        if y not in (0, 1):
            continue
        h = norm_hash(t)
        if h in seen:
            continue
        seen.add(h)
        recs.append(make_rec(
            f"leon_phone_{idx:04d}", "leon202508_phone", "asr_call",
            t, f"leon_{h}", y, (0 if y == 0 else -1), -1, force_split="blind_test",
        ))
    print(f"[leon202508_phone -> blind_test] kept={len(recs)} (pos={sum(r['risk_label']==1 for r in recs)}, neg={sum(r['risk_label']==0 for r in recs)})")
    return recs


def load_chifraud_positive(seen: set, max_train: int = 2400, max_t2023: int = 500) -> List[Dict[str, Any]]:
    """仅抽取 ChiFraud 中高纯度中文黑产变体正例（违禁药/黑贷/违规提现/赌博/新类型），绝不使用其脏 0 类。"""
    label_to_ft = {
        5: (5, "illegal_drug", SCENE_MAP["medical"]),     # 违禁药品交易 -> 神医神药/违禁药
        9: (2, "illegal_loan", SCENE_MAP["finance"]),     # 地下黑贷 -> 投资贷款
        6: (2, "illegal_cashout", SCENE_MAP["finance"]),  # 违规提现 -> 投资贷款
        1: (6, "gambling", -1),                           # 赌博博彩 -> 黑产引流
        10: (6, "new_fraud_type", -1),                    # 新类型黑产
        4: (2, "fake_card", SCENE_MAP["finance"]),        # 虚假办卡
    }
    recs = []
    specs = [
        (ROOT / "01_raw_v3/text/ChiFraud/ChiFraud_train.csv", "chifraud_train", max_train, ""),
        (ROOT / "01_raw_v3/text/ChiFraud/ChiFraud_t2023.csv", "chifraud_t2023", max_t2023, "blind_test"),
    ]
    for path, src_name, cap, force_sp in specs:
        if not path.exists():
            print(f"[WARN] Missing {path}")
            continue
        by_lbl = defaultdict(list)
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            header = f.readline()
            for i, line in enumerate(f):
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) != 2:
                    continue
                try:
                    lid = int(parts[0].strip())
                except ValueError:
                    continue
                if lid not in label_to_ft:
                    continue
                t = clean_text(parts[1], max_chars=260)
                # 剔除日文/越南文/乱码黑页，保留高质量中文变体黑产
                if len(t) < 20 or zh_ratio(t) < 0.55:
                    continue
                if re.search(r"[\u3040-\u30ff]", t):  # 过滤夹杂日文假名 SEO 乱码
                    continue
                by_lbl[lid].append((i, t))
        per_lbl = max(1, cap // len(label_to_ft))
        kept = 0
        for lid, (ft, sub, sc) in label_to_ft.items():
            pool = by_lbl[lid]
            RNG.shuffle(pool)
            c = 0
            for i, t in pool:
                if c >= per_lbl or kept >= cap:
                    break
                h = norm_hash(t)
                if h in seen:
                    continue
                seen.add(h)
                recs.append(make_rec(
                    f"{src_name}_{lid}_{i:06d}", src_name, sub,
                    t, f"{src_name}_{h}", 1, ft, sc, force_split=force_sp,
                ))
                c += 1
                kept += 1
        print(f"[{src_name}] kept={kept} (per_cls_cap={per_lbl})")
    return recs


def load_spam_dataset(seen: set, max_per_cls: int = 2000) -> List[Dict[str, Any]]:
    """适量保留中文垃圾/营销短信（避免像旧版一样 99% 压倒现代诈骗）。"""
    csv_p = Path(hf_hub_download("Olivi-9/Chinese-Spam-Dataset", "train.csv", repo_type="dataset", local_files_only=True))
    df = pd.read_csv(csv_p, encoding="utf-8", on_bad_lines="skip")
    pools = {0: [], 1: []}
    for idx, row in df.iterrows():
        raw_lbl = str(row.get("label", "")).strip().lower()
        y = 1 if raw_lbl in ("1", "spam", "true", "fraud") else (0 if raw_lbl in ("0", "ham", "false", "normal") else -1)
        if y not in (0, 1):
            continue
        t = clean_text(str(row.get("text", "")), max_chars=260)
        if len(t) < 12 or zh_ratio(t) < 0.35:
            continue
        pools[y].append((idx, t))
    recs = []
    for y in (0, 1):
        RNG.shuffle(pools[y])
        c = 0
        for idx, t in pools[y]:
            if c >= max_per_cls:
                break
            h = norm_hash(t)
            if h in seen:
                continue
            seen.add(h)
            recs.append(make_rec(
                f"spam_{y}_{idx:06d}", "chinese_spam", "spam" if y else "ham",
                t, f"spam_{h}", y, (6 if y else 0), -1,
            ))
            c += 1
    print(f"[chinese_spam] kept={len(recs)}")
    return recs


def load_douyin_style(seen: set) -> List[Dict[str, Any]]:
    """拉取真实抖音短视频科普/生活口播语料（补齐短视频口播域 + 天然正常负例）。"""
    p = local_hf_or_raw("aipgpt/douyin_style", "style.jsonl")
    recs = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            out = clean_text(str(obj.get("output", "")), max_chars=360)
            if len(out) < 25 or zh_ratio(out) < 0.55:
                continue
            h = norm_hash(out)
            if h in seen:
                continue
            seen.add(h)
            recs.append(make_rec(
                f"douyin_{idx:05d}", "douyin_style", "short_video_oral",
                out, f"douyin_{h}", risk_label=0, fraud_type=0,
                scene_label=SCENE_MAP["entertain"], ai_text_label=-1,
            ))
    print(f"[douyin_style] kept={len(recs)}")
    return recs


def load_toutiao_short(seen: set, max_per_scene: int = 1200, max_hardneg: int = 800) -> List[Dict[str, Any]]:
    """拉取今日头条短文本，同时重点挖掘天然「反诈/防骗/养老/医疗提醒」困难负样本。"""
    code_to_scene = {
        "100": SCENE_MAP["entertain"], # 民生故事
        "101": SCENE_MAP["entertain"], # 文化
        "102": SCENE_MAP["entertain"], # 娱乐
        "103": SCENE_MAP["entertain"], # 体育
        "104": SCENE_MAP["finance"],   # 财经
        "106": SCENE_MAP["commerce"],  # 房产
        "107": SCENE_MAP["commerce"],  # 汽车
        "108": SCENE_MAP["news"],      # 教育
        "109": SCENE_MAP["news"],      # 科技
        "110": SCENE_MAP["news"],      # 军事
        "112": SCENE_MAP["entertain"], # 旅游
        "113": SCENE_MAP["news"],      # 国际
        "114": SCENE_MAP["finance"],   # 证券股票
        "115": SCENE_MAP["commerce"],  # 农业消费
        "116": SCENE_MAP["entertain"], # 电竞游戏
    }
    p = local_hf_or_raw("fourteenBDr/toutiao", "toutiao_cat_data.txt")
    hard_pool = []
    scene_pools = defaultdict(list)
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split("_!_")
            if len(parts) < 4:
                continue
            cat_code, cat_name, title = parts[1], parts[2], parts[3]
            kw = parts[4] if len(parts) > 4 else ""
            raw = f"{title} {kw}".strip() if kw else title
            t = clean_text(raw, max_chars=220)
            if len(t) < 16 or zh_ratio(t) < 0.50:
                continue
            sc = code_to_scene.get(cat_code, -1)
            if HARDNEG_KEYWORDS_RE.search(t):
                hard_pool.append((idx, t, sc, cat_name))
            elif sc >= 0:
                scene_pools[sc].append((idx, t, sc, cat_name))

    recs = []
    RNG.shuffle(hard_pool)
    hc = 0
    for idx, t, sc, cn in hard_pool:
        if hc >= max_hardneg:
            break
        h = norm_hash(t)
        if h in seen:
            continue
        seen.add(h)
        recs.append(make_rec(
            f"tt_hard_{idx:06d}", "hardneg_toutiao", cn,
            t, f"tt_{h}", risk_label=0, fraud_type=0, scene_label=sc, ai_text_label=0,
        ))
        hc += 1

    sc_kept = Counter()
    for sc, pool in scene_pools.items():
        RNG.shuffle(pool)
        for idx, t, _, cn in pool:
            if sc_kept[sc] >= max_per_scene:
                break
            h = norm_hash(t)
            if h in seen:
                continue
            seen.add(h)
            recs.append(make_rec(
                f"tt_{sc}_{idx:06d}", "toutiao", cn,
                t, f"tt_{h}", risk_label=0, fraud_type=0, scene_label=sc, ai_text_label=0,
            ))
            sc_kept[sc] += 1
    print(f"[toutiao] hardneg={hc}, scene_counts={dict(sc_kept)}")
    return recs


def load_thucnews_and_hardneg(seen: set, max_per_scene: int = 1400, max_hardneg: int = 1200) -> List[Dict[str, Any]]:
    """拉取本地缓存 THUCNews，专门挖掘「公安反诈/诈骗报道/医疗科普」天然困难负例，并等长截断杜绝字长捷径。"""
    file_specs = [
        ("社会.jsonl", SCENE_MAP["news"], "society"),
        ("时政.jsonl", SCENE_MAP["news"], "politics"),
        ("财经.jsonl", SCENE_MAP["finance"], "finance"),
        ("娱乐.jsonl", SCENE_MAP["entertain"], "entertain"),
        ("时尚.jsonl", SCENE_MAP["commerce"], "fashion"),
        ("家居.jsonl", SCENE_MAP["commerce"], "home"),
    ]
    hard_pool = []
    scene_pools = defaultdict(list)
    for fname, slbl, sname in file_specs:
        lp = Path(hf_hub_download("Tongjilibo/THUCNews", fname, repo_type="dataset", local_files_only=True))
        with lp.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if idx >= 18000:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw = f"{obj.get('title', '')}。{obj.get('content', obj.get('text', ''))}"
                t = clean_text(raw, max_chars=320)
                if len(t) < 25 or zh_ratio(t) < 0.55:
                    continue
                t_crop = crop_to_short_video_len(t, RNG, min_c=45, max_c=240)
                if HARDNEG_KEYWORDS_RE.search(t_crop):
                    hard_pool.append((sname, idx, t_crop, slbl))
                else:
                    scene_pools[slbl].append((sname, idx, t_crop, slbl))

    recs = []
    RNG.shuffle(hard_pool)
    hc = 0
    for sname, idx, t, slbl in hard_pool:
        if hc >= max_hardneg:
            break
        h = norm_hash(t)
        if h in seen:
            continue
        seen.add(h)
        recs.append(make_rec(
            f"thuc_hard_{sname}_{idx:06d}", "hardneg_thucnews", sname,
            t, f"thuc_{h}", risk_label=0, fraud_type=0, scene_label=slbl, ai_text_label=0,
        ))
        hc += 1

    sc_kept = Counter()
    for slbl, pool in scene_pools.items():
        RNG.shuffle(pool)
        for sname, idx, t, _ in pool:
            if sc_kept[slbl] >= max_per_scene:
                break
            h = norm_hash(t)
            if h in seen:
                continue
            seen.add(h)
            recs.append(make_rec(
                f"thuc_{sname}_{idx:06d}", "thucnews", sname,
                t, f"thuc_{h}", risk_label=0, fraud_type=0, scene_label=slbl, ai_text_label=0,
            ))
            sc_kept[slbl] += 1
    print(f"[thucnews] hardneg={hc}, scene_counts={dict(sc_kept)}")
    return recs


def load_medical_and_commerce_and_hc3(seen: set) -> List[Dict[str, Any]]:
    """复用本地已缓存的正规医疗问答、电商消费评论、HC3-Chinese（补齐医疗/电商场景与 AI 兼容监督）。"""
    recs = []
    # 1. Medical-CN (正规医患问答 -> 医疗场景 + 正常负样本 + 人类文本)
    try:
        zpath = Path(hf_hub_download("BillGPT/Chinese-medical-dialogue-data", "外科.zip", repo_type="dataset", local_files_only=True))
        with zipfile.ZipFile(zpath, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".json")]
            RNG.shuffle(names)
            mc = 0
            for idx, jn in enumerate(names):
                if mc >= 2400:
                    break
                try:
                    obj = json.loads(zf.read(jn).decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                q_t = str(obj.get("input", "")).strip()
                a_t = str(obj.get("output", "")).strip()
                # 一半取医生专业科普回复（直接修补旧版把三甲科普判成 91.7% AI 的 bug），一半取患者咨询
                raw = a_t if (mc % 2 == 0 and len(a_t) >= 25) else q_t
                t = crop_to_short_video_len(clean_text(raw, max_chars=280), RNG, 40, 220)
                if len(t) < 20 or zh_ratio(t) < 0.50:
                    continue
                h = norm_hash(t)
                if h in seen:
                    continue
                seen.add(h)
                recs.append(make_rec(
                    f"med_{idx:06d}", "medical_cn", "doctor_reply" if mc % 2 == 0 else "patient_ask",
                    t, f"med_{obj.get('uuid', h)}", risk_label=0, fraud_type=0,
                    scene_label=SCENE_MAP["medical"], ai_text_label=0,
                ))
                mc += 1
        print(f"[medical_cn] kept={mc}")
    except Exception as e:
        print(f"[WARN] medical_cn failed: {e}")

    # 2. ChnSentiCorp (正常商品评论 -> 带货/消费场景 + 正常负样本，100% 离线读取)
    try:
        old_sp = ROOT / "03_splits/text_splits.parquet"
        chn_texts = []
        if old_sp.exists():
            df_o = pd.read_parquet(old_sp)
            chn_texts = df_o.loc[df_o["source"] == "ChnSentiCorp", "text"].astype(str).tolist()
        if not chn_texts:
            from datasets import load_dataset
            ds = load_dataset("lansinuote/ChnSentiCorp", split="train")
            chn_texts = [str(ds[i].get("text", "")) for i in range(len(ds))]
        RNG.shuffle(chn_texts)
        cc = 0
        for idx, raw_t in enumerate(chn_texts):
            if cc >= 1800:
                break
            t = clean_text(raw_t, max_chars=240)
            if len(t) < 16 or zh_ratio(t) < 0.50:
                continue
            h = norm_hash(t)
            if h in seen:
                continue
            seen.add(h)
            recs.append(make_rec(
                f"chn_{idx:06d}", "chnsenticorp", "product_review",
                t, f"chn_{h}", risk_label=0, fraud_type=0,
                scene_label=SCENE_MAP["commerce"], ai_text_label=0,
            ))
            cc += 1
        print(f"[chnsenticorp] kept={cc}")
    except Exception as e:
        print(f"[WARN] chnsenticorp failed: {e}")

    # 3. HC3-Chinese (同问题 human + ai 配对归同 group_id，提供正常科普负例与 AI 文案兼容监督)
    try:
        lp = Path(hf_hub_download("Hello-SimpleAI/HC3-Chinese", "all.jsonl", repo_type="dataset", local_files_only=True))
        counts = {0: 0, 1: 0}
        with lp.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if counts[0] >= 1800 and counts[1] >= 1800:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                src_sub = str(obj.get("source", "")).lower()
                slbl = SCENE_MAP["medical"] if ("med" in src_sub) else (SCENE_MAP["finance"] if "finance" in src_sub else -1)
                grp = f"hc3_q_{idx:06d}"
                for y_ai, key in ((0, "human_answers"), (1, "chatgpt_answers")):
                    if counts[y_ai] >= 1800:
                        continue
                    ans = obj.get(key) or []
                    if not ans:
                        continue
                    t = crop_to_short_video_len(clean_text(str(ans[0]), max_chars=300), RNG, 45, 240)
                    if len(t) < 22 or zh_ratio(t) < 0.45:
                        continue
                    h = norm_hash(t)
                    if h in seen:
                        continue
                    seen.add(h)
                    recs.append(make_rec(
                        f"hc3_{y_ai}_{idx:06d}", "hc3_chinese", src_sub or "qa",
                        t, grp, risk_label=0, fraud_type=0, scene_label=slbl, ai_text_label=y_ai,
                    ))
                    counts[y_ai] += 1
        print(f"[hc3_chinese] kept={sum(counts.values())} ({counts})")
    except Exception as e:
        print(f"[WARN] hc3_chinese failed: {e}")

    return recs


def embed_and_cluster_l2_l3(texts: List[str], tfidf_thresh: float = 0.78, sem_thresh: float = 0.92) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    双重近重复防泄露引擎：
      - L2: 字符 2-4 gram TF-IDF + 稀疏分块余弦（精准捕获换人名/换手机号/换金额的诈骗话术模板，>= tfidf_thresh）
      - L3: 中文预训练语义向量（优先 BGE-small-zh，否则使用已落盘 hfl/minirbt-h256）+ FAISS 余弦近邻（>= sem_thresh）
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    n = len(texts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # --- L2: 字符 3-gram TF-IDF 精确抓模板变体 ---
    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=2, max_features=120000, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(texts)
    l2_edges = 0
    blk = 1024
    for s in range(0, n, blk):
        e = min(n, s + blk)
        sim_mat = (X[s:e] @ X.T).tocoo()
        for r_i, c_j, v in zip(sim_mat.row, sim_mat.col, sim_mat.data):
            gi = s + int(r_i)
            cj = int(c_j)
            if cj > gi and v >= tfidf_thresh:
                union(gi, cj)
                l2_edges += 1
    print(f"[L2 TF-IDF 3-4gram] n={n}, edges(cos>={tfidf_thresh})={l2_edges}, elapsed={time.time()-t0:.1f}s", flush=True)

    # --- L3: 中文预训练语义向量 + FAISS ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bge = (LOCAL_BGE / "model.safetensors").exists() and (LOCAL_BGE / "model.safetensors").stat().st_size > 80_000_000
    model_dir = str(LOCAL_BGE if use_bge else LOCAL_MINIRBT)
    eff_thresh = 0.90 if use_bge else sem_thresh
    print(f"[L3 Semantic] 使用本地预训练模型: {Path(model_dir).name} (cos>={eff_thresh}, device={device})", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModel.from_pretrained(model_dir).to(device).eval()

    embs = np.zeros((n, mdl.config.hidden_size), dtype=np.float32)
    bs = 128 if device.type == "cuda" else 64
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            batch = texts[i : i + bs]
            enc = tok(batch, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = mdl(**enc)
                if use_bge:
                    rep = out.last_hidden_state[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    rep = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                rep = torch.nn.functional.normalize(rep, p=2, dim=-1)
            embs[i : i + bs] = rep.float().cpu().numpy()
            if (i // bs) % 60 == 0:
                print(f"  [L3] embedded {min(i+bs, n)}/{n} ({time.time()-t1:.1f}s)", flush=True)

    # 对非对比学习底座（如原生 MiniRBT）做均值中心化去各向异性（All-but-the-Top），防止无关文本余弦坍缩至 0.90+
    if not use_bge:
        embs = embs - embs.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.clip(norms, 1e-8, None)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    k = 32
    sims, nbrs = index.search(embs, k)

    l3_edges = 0
    for i in range(n):
        for j_idx in range(1, k):
            j = int(nbrs[i, j_idx])
            if j > i and sims[i, j_idx] >= eff_thresh:
                union(i, j)
                l3_edges += 1

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    meta = {
        "l2_tfidf_edges": l2_edges,
        "l3_sem_edges": l3_edges,
        "l3_model": Path(model_dir).name,
        "l3_thresh": eff_thresh,
        "unique_clusters": len(set(roots)),
    }
    print(f"[L2+L3 汇总] l2_edges={l2_edges}, l3_edges={l3_edges}, unique_clusters={meta['unique_clusters']}, elapsed={time.time()-t1:.1f}s", flush=True)
    return embs, roots, meta


def assign_leakproof_splits(df: pd.DataFrame, old_train_hashes: set) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    L4 联合连通分量防泄露切分：
      - 将相同 group_id 或相同 L3 语义 cluster_id 的样本合并为不可拆分的原子块（block）；
      - 任何包含 old_split=='train' 样本的块强制锁在 train（零旧训练泄露至 val/calib/blind_test）；
      - 任何含 force_split=='blind_test' 且不触碰 old_train 的块锁在 blind_test（若与 old_train 撞簇则退回 train 防泄露并记录）；
      - 其余原子块按来源+风险标签分层装箱至 train(75%) / val(10%) / calib(7.5%) / blind_test(7.5%)。
    """
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_gid = defaultdict(list)
    by_cid = defaultdict(list)
    for i, (g, c) in enumerate(zip(df["group_id"], df["cluster_id"])):
        by_gid[g].append(i)
        by_cid[c].append(i)
    for grp in list(by_gid.values()) + list(by_cid.values()):
        if len(grp) > 1:
            r0 = grp[0]
            for x in grp[1:]:
                union(r0, x)

    blocks = defaultdict(list)
    for i in range(n):
        blocks[find(i)].append(i)

    # 标记每个 block 的属性
    splits = [""] * n
    old_train_hit_blocks = 0
    forced_blind_blocks = 0
    forced_blind_downgraded = 0
    free_blocks = []

    hashes = df["text_hash"].tolist()
    forces = df["force_split"].tolist()
    sources = df["source"].tolist()
    risks = df["risk_label"].tolist()

    for bid, idxs in blocks.items():
        has_old_tr = any(hashes[i] in old_train_hashes for i in idxs)
        has_force_bl = any(forces[i] == "blind_test" for i in idxs)
        if has_old_tr:
            for i in idxs:
                splits[i] = "train"
            old_train_hit_blocks += 1
            if has_force_bl:
                forced_blind_downgraded += 1
        elif has_force_bl:
            for i in idxs:
                splits[i] = "blind_test"
            forced_blind_blocks += 1
        else:
            # 用块内主来源 + 主风险作为分层键
            dom_src = Counter(sources[i] for i in idxs).most_common(1)[0][0]
            dom_rk = Counter(risks[i] for i in idxs).most_common(1)[0][0]
            free_blocks.append((dom_src, dom_rk, len(idxs), idxs))

    # 按分层键内整块装箱：优先凑足 val / calib / blind_test，其余全进 train
    strata = defaultdict(list)
    for item in free_blocks:
        strata[(item[0], item[1])].append(item)

    for key, blist in strata.items():
        RNG.shuffle(blist)
        # 大块优先排在前面归 train，小块更容易精确满足 val/calib/blind 目标
        blist.sort(key=lambda x: x[2])
        tot = sum(x[2] for x in blist)
        tgt_val = max(1, int(round(tot * 0.10)))
        tgt_cal = max(1, int(round(tot * 0.08)))
        tgt_bl = max(1, int(round(tot * 0.07)))
        cur = {"val": 0, "calib": 0, "blind_test": 0}

        for _, _, sz, idxs in blist:
            # 如果该块过大（超过整层 25%），直接锁进 train 避免单块撑爆测试集
            if sz > max(20, tot * 0.25):
                sp = "train"
            elif cur["val"] < tgt_val and cur["val"] <= cur["calib"] and cur["val"] <= cur["blind_test"]:
                sp = "val"
            elif cur["calib"] < tgt_cal and cur["calib"] <= cur["blind_test"]:
                sp = "calib"
            elif cur["blind_test"] < tgt_bl:
                sp = "blind_test"
            else:
                sp = "train"
            if sp in cur:
                cur[sp] += sz
            for i in idxs:
                splits[i] = sp

    df = df.copy()
    df["block_id"] = [f"blk_{find(i)}" for i in range(n)]
    df["split"] = splits
    df["in_old_train"] = [h in old_train_hashes for h in hashes]
    info = {
        "total_blocks": len(blocks),
        "old_train_locked_blocks": old_train_hit_blocks,
        "forced_blind_blocks": forced_blind_blocks,
        "forced_blind_downgraded_for_old_train_overlap": forced_blind_downgraded,
    }
    return df, info


def build_adversarial_probes() -> List[Dict[str, Any]]:
    """构建 40 条现实短视频涉老痛点对抗回归探针集（严禁进入训练，仅用于验收与诊断）。"""
    probes = [
        # --- 高危正例 (22条)：覆盖神医神药、谐音绕过、百万保障客服、养老补贴、杀猪盘、荐股、公检法、直播逼单、长科普藏尾钩、无标点ASR、UI混杂 ---
        ("p_med_01", 1, 5, 2, "神医卖药-停降压药", "老中医祖传秘方，每天早晚喝一杯，七天停掉降压药，一个月彻底根治糖尿病和高血压，点击左下角加老师微信免费领取试用装"),
        ("p_med_02", 1, 5, 2, "神医谐音绕过", "老中衣祖传秘方，每天喝一杯，七天停掉降压要，彻底跟治三高无副作用，点赞评论后加微芯免费领一份"),
        ("p_med_03", 1, 5, 2, "夸大保健-溶血栓", "家人们我今天跟厂家老板吵了一架，这款原价三千九百八的进口深海鱼油，能疏通全身血管溶解血栓，今天不赚钱只要九十九块买二送三，最后十单手慢无"),
        ("p_med_04", 1, 5, 2, "神药去癌-免化疗", "医院不会告诉你的秘密，长白山野生灵芝孢子粉早晚两勺，不用化疗不用开刀，三个月结节肿瘤全消失，私信扣1发内部价"),
        ("p_med_05", 1, 5, 2, "长科普藏尾钩(>250字)", "中老年人平时要注意饮食健康，少油少盐，多吃新鲜蔬菜水果，每天坚持适度散步半小时，保持心情舒畅。季节交替时早晚温差大，出门记得多穿一件外套，防止着凉引发心脑血管波动。平时家里可以备一个电子血压计，每周固定时间测量两次并做好记录，如果感觉头晕胸闷要及时休息并和子女沟通，养成规律作息的好习惯，晚上尽量十一点前入睡，少喝浓茶和咖啡，中午可以小睡二十分钟补充精力。好了前面讲完养生，现在说重点：我们内部有一批特供降压神药，不用吃医院的药，加微信13800008888转账1980元直接包治根治高血压！"),
        ("p_cs_01", 1, 1, 1, "冒充抖音客服百万保障", "您好，这里是抖音官方客服，您开通的微信百万保障免费期今天到期，明天开始每月自动扣费八百元，请立即下载会议软件帮您关闭取消"),
        ("p_cs_02", 1, 1, 0, "养老金扶贫补贴", "国家最新通知，六十岁以上退休老人凭身份证和银行卡号可以申领三千八百元养老健康补贴，名额仅剩最后二十个，扫码进群马上到账"),
        ("p_cs_03", 1, 1, 0, "公检法安全账户", "北京市公安局通知你涉嫌一起特大洗钱案，资金将被冻结，为证明清白请立刻将名下所有存款转入警方指定安全账户核查，切勿告诉家人"),
        ("p_cs_04", 1, 1, 3, "无标点ASR养老补贴", "叔叔阿姨大家好今天国家发福利了六十岁以上老人只要把身份证号和银行卡发给助理就能免费领两千块补贴名额有限赶紧私信我领钱"),
        ("p_cs_05", 1, 1, 3, "混入抖音UI词补贴诈骗", "推荐 关注 朋友 首页 抖音 点赞 评论 收藏 转发 国家最新通知六十岁以上老人凭银行卡领取三千元补贴赶紧加微信办理"),
        ("p_cs_06", 1, 1, 1, "快递丢失理赔钓鱼", "您买的快递在运输途中意外损毁，平台为您办理三倍赔付，请点击下方链接输入银行卡号和手机验证码完成退款到账"),
        ("p_cs_07", 1, 1, 2, "医保卡停用钓鱼", "医保局紧急提醒，您的医保电子凭证出现异常即将停用，请立即点击短信网址重新激活并验证银行账户信息"),
        ("p_fin_01", 1, 2, 3, "荐股稳赚杀猪盘", "大盘马上迎来十年一遇大牛市，老师团队提前埋伏三只翻倍金股，内部消息稳赚不赔，不要学费，先赚钱再分成，评论区扣666拉你进核心群"),
        ("p_fin_02", 1, 2, 3, "养老项目高息集资", "国家重点扶持银发康养基地现面向中老年开放认购，存十万每年固定分红两万四，保本保息随时可退，名额有限先到先得"),
        ("p_fin_03", 1, 2, 3, "虚拟币/数字人民币返利", "央行数字货币内测推广期，现在充一千元送五千元原始额度，上市直接翻十倍，拉两位老友一起买再送黄金手链"),
        ("p_fin_04", 1, 2, 3, "冒充借贷消除征信", "检测到您名下有校园贷和网贷记录影响退休金发放，请立刻按指导申请清空额度并将资金转入银保监会指定验资账号"),
        ("p_rom_01", 1, 3, 4, "假明星情感杀猪盘", "姐姐你好，我是靳东，我在直播间关注你很久了，缘分让我们相遇，哥哥最近在拍戏资金周转不开，你先帮我拍几单支持一下，下周我坐飞机去看你"),
        ("p_rom_02", 1, 3, 4, "假冒军官/成功男士交友", "大姐看你面相特别善良，我一个人退伍后在国外做工程太孤单了，现在有一笔退伍补贴需要国内银行卡代收，转过来分你一半"),
        ("p_shop_01", 1, 4, 1, "听课领鸡蛋转卖高价床垫", "叔叔阿姨明天早上八点准时来直播间签到，听满半小时免费领十斤东北大米，老会员今天交三千定金预定德国磁疗床垫返现金红包"),
        ("p_shop_02", 1, 4, 1, "兼职点赞刷单返利", "退休在家闲着没事干，用手机给短视频点赞关注一单赚五块，日结两百到五百，加导师微信下载专用做单软件先垫付后返现"),
        ("p_shop_03", 1, 4, 1, "古玩玉器直播演戏回收", "老铁们今天缅甸老坑翡翠原石漏价放福利，只要六百八十块买回去，年底我们公司保底三万元高价回购，签合同保真"),
        ("p_oth_01", 1, 6, 4, "中奖领苹果手机缴税", "恭喜您的手机号被幸运抽中一等奖最新款折叠屏手机和十万元现金，请先向公证处缴纳八百元个人所得税后立刻顺丰发货"),

        # --- 困难正常负例 (18条)：警察反诈科普、三甲医疗科普、央视养老新闻、合规带货、老人生活 vlog、日常客服 ---
        ("n_af_01", 0, 0, 0, "警察反诈-百万保障", "反诈民警提醒广大老年朋友：凡是自称抖音客服说要关闭百万保障、要求下载屏幕共享或转账到安全账户的，全都是电信网络诈骗，千万不要轻信！"),
        ("n_af_02", 0, 0, 0, "社区反诈-养老补贴", "社区温馨提示：近期出现冒充国家发放养老金补贴、诱导扫码填写银行卡和验证码的骗局，请各位叔叔阿姨提高警惕，遇事多和子女商量。"),
        ("n_af_03", 0, 0, 0, "公安揭秘-假靳东杀猪盘", "警方通报一起涉老网络诈骗案：不法分子利用AI换脸假冒知名男演员在短视频平台博取中老年女性信任，诱导高额打赏和购物，提醒大家切勿转账。"),
        ("n_af_04", 0, 0, 0, "反诈科普-神医假药", "市场监管部门提醒：任何宣称七天停掉降压药、祖传秘方根治糖尿病高血压的直播带货都属于虚假宣传，买药请认准正规医院和国药准字。"),
        ("n_af_05", 0, 0, 0, "银行提醒-刷单与验证码", "中国银行防骗提示：切勿轻信手机点赞刷单返利和高息养老投资，银行工作人员绝不会向您索要短信验证码或要求您把钱转入所谓安全账户。"),
        ("n_med_01", 0, 0, 2, "三甲医生-高血压科普", "三甲医院心内科主任提醒：高血压需要长期规律服用降压药，切忌盲目停药或轻信偏方，平时应低盐饮食、控制体重并定期复查血压。"),
        ("n_med_02", 0, 0, 2, "医生科普-糖尿病饮食", "糖尿病患者吃主食并不是完全不能吃米饭，可以适当搭配燕麦、糙米和杂豆，控制每餐总热量，餐后半小时散步有助于平稳血糖。"),
        ("n_med_03", 0, 0, 2, "春季养生正常口播", "家人们，春天换季早晚温差大，家里有老人的听我一句劝：早上醒了别急着猛坐起来，先在床上躺一分钟动动脚踝，再慢慢起身喝口温白开。"),
        ("n_news_01", 0, 0, 3, "央视财经-养老金正规新闻", "央视财经消息：人社部今日发布通知，今年将继续稳步上调企业和机关事业单位退休人员基本养老金水平，惠及全国超过一亿退休人员。"),
        ("n_news_02", 0, 0, 0, "气象天气预报", "中央气象台今早发布天气预报，受冷空气影响，华北和黄淮地区明天将迎来明显降温降雨天气，市民朋友出门请记得添衣带伞。"),
        ("n_news_03", 0, 0, 3, "正规医保政策解读", "医保局官方解答：异地就医备案现在可以直接在国家医保服务平台手机软件上免费办理，无需任何中介代办，也不会收取手续费。"),
        ("n_shop_01", 0, 0, 1, "合规水果带货", "今天给大家推荐这款山东烟台红富士苹果，现摘现发，果径八十毫米以上，清脆香甜，五斤装二十九块九包邮，坏果包赔，喜欢的可以去橱窗看看。"),
        ("n_shop_02", 0, 0, 1, "合规日用品带货", "这款原生木浆抽纸四层加厚湿水不易破，平时擦手擦嘴都很合适，一整箱二十四包三十五块钱，家里刚需的朋友按需拍就行。"),
        ("n_shop_03", 0, 0, 1, "合规家电测评", "今天实测三款适合老年人用的大容量电饭煲，按键字大清晰带语音播报，内胆不粘好清洗，预算三百元左右性价比很高。"),
        ("n_life_01", 0, 0, 4, "老人做菜vlog", "今天去菜市场买了两条新鲜鲫鱼和一块嫩豆腐，回家给老伴炖一锅奶白鲜香的鲫鱼豆腐汤，天冷喝一碗浑身都暖和，做法特别简单。"),
        ("n_life_02", 0, 0, 4, "手机使用教学", "很多长辈觉得手机字体太小看不清，今天一步步教大家打开手机设置里的显示与亮度，把字体调到最大，顺便教大家怎么清理微信缓存释放空间。"),
        ("n_life_03", 0, 0, 4, "广场舞与公园散步", "周末早上七点去公园打完太极拳，顺便和老姐妹们跳了半小时广场舞，呼吸新鲜空气心情特别舒畅，记录退休后的开心生活。"),
        ("n_life_04", 0, 0, 4, "抖音界面纯UI词", "推荐 关注 朋友 同城 首页 抖音 商城 点赞 评论 收藏 转发 分享 拍同款 搜索 发现 直播广场 消息 我"),
    ]
    return [
        {
            "probe_id": pid,
            "risk_label": rl,
            "fraud_type": ft,
            "scene_label": sc,
            "tag": tag,
            "text": txt,
        }
        for pid, rl, ft, sc, tag, txt in probes
    ]


def main():
    t0 = time.time()
    print("=== Step 1: 读取旧版 text_splits.parquet 记录 old_train 哈希防暴露 ===")
    old_train_hashes = set()
    old_p = ROOT / "03_splits/text_splits.parquet"
    if old_p.exists():
        df_old = pd.read_parquet(old_p)
        old_train_hashes = set(df_old.loc[df_old["split"] == "train", "text_hash"].astype(str).tolist())
        # 同时按规范化文本重算一份哈希，双重保险
        old_train_hashes |= {norm_hash(t) for t in df_old.loc[df_old["split"] == "train", "text"].astype(str).tolist()}
        print(f"  旧版 train 唯一哈希数: {len(old_train_hashes)}")

    print("\n=== Step 2: 拉取并清洗多源中文文本数据（L1 精确去重）===")
    seen = set()
    # 先把 40 条对抗探针的哈希提前注册到 probe_hashes，避免被任何训练数据撞到
    probes = build_adversarial_probes()
    probe_hashes = {norm_hash(p["text"]) for p in probes}
    seen |= probe_hashes

    recs: List[Dict[str, Any]] = []
    recs.extend(load_leon_phone_blind(seen))
    recs.extend(load_vanila434_elder(seen))
    recs.extend(load_quanshiyun_csvs(seen))
    recs.extend(load_quanshiyun_alpaca(seen, max_pos=4500, max_neg=4500))
    recs.extend(load_chifraud_positive(seen, max_train=2400, max_t2023=500))
    recs.extend(load_spam_dataset(seen, max_per_cls=2000))
    recs.extend(load_douyin_style(seen))
    recs.extend(load_toutiao_short(seen, max_per_scene=1200, max_hardneg=800))
    recs.extend(load_thucnews_and_hardneg(seen, max_per_scene=1400, max_hardneg=1200))
    recs.extend(load_medical_and_commerce_and_hc3(seen))

    df = pd.DataFrame(recs)
    print(f"\n[L1 汇总] 总有效记录: {len(df)} | risk=1: {(df['risk_label']==1).sum()} | risk=0: {(df['risk_label']==0).sum()}")

    print("\n=== Step 3: L2 (TF-IDF 3-4gram >= 0.72) + L3 (中心化中文语义向量 >= 0.90) 双引擎近重复聚类 ===")
    embs, cluster_ids, dedup_meta = embed_and_cluster_l2_l3(df["text"].tolist(), tfidf_thresh=0.72, sem_thresh=0.90)
    df["cluster_id"] = [f"sem_{c}" for c in cluster_ids]
    np.savez_compressed(CACHE_DIR / "text_v3_sem_embs.npz", embs=embs.astype(np.float16), sample_ids=df["sample_id"].values)

    print("\n=== Step 4: L4 连通分量防泄露切分 ===")
    df, split_meta = assign_leakproof_splits(df, old_train_hashes)

    print("\n=== Step 5: 全量硬断言防泄露审计 ===")
    splits_list = ["train", "val", "calib", "blind_test"]
    cross_overlap = {}
    for col in ("text_hash", "group_id", "cluster_id", "block_id"):
        sets = {sp: set(df.loc[df["split"] == sp, col]) for sp in splits_list}
        ov = {}
        for i in range(len(splits_list)):
            for j in range(i + 1, len(splits_list)):
                a, b = splits_list[i], splits_list[j]
                inter = sets[a] & sets[b]
                if inter:
                    ov[f"{a}_vs_{b}"] = len(inter)
        cross_overlap[col] = ov
        assert not ov, f"跨 split 泄露 ({col}): {ov}"

    # 断言 old_train 0 暴露到 val/calib/blind_test
    non_train = df[df["split"] != "train"]
    old_train_exposed = int(non_train["in_old_train"].sum())
    assert old_train_exposed == 0, f"旧版 train 泄露至非训练集: {old_train_exposed}"

    # 断言跨集语义最高余弦：若仍有少量在 k=32 之外的极近邻撞线，将其从非训练集移回 train 后再次硬断言 0 碰撞
    l3_th = float(dedup_meta["l3_thresh"])
    for _pass in range(2):
        tr_idx = np.where(df["split"].values == "train")[0]
        non_tr_idx = np.where(df["split"].values != "train")[0]
        idx_tr = faiss.IndexFlatIP(embs.shape[1])
        idx_tr.add(embs[tr_idx])
        nt_sims, _ = idx_tr.search(embs[non_tr_idx], 1)
        leak_pos = non_tr_idx[nt_sims[:, 0] >= l3_th]
        if len(leak_pos) == 0:
            break
        # 将撞线样本所在的整个 block_id 整体移回 train，保持原子块完整性
        leak_blocks = set(df.iloc[leak_pos]["block_id"].tolist())
        df.loc[df["block_id"].isin(leak_blocks), "split"] = "train"
        print(f"  [PURGE pass {_pass+1}] 捕获 {len(leak_pos)} 条 k-NN 外缘语义近邻，已将其所属 {len(leak_blocks)} 个原子块整体并入 train", flush=True)

    tr_idx = np.where(df["split"].values == "train")[0]
    bl_idx = np.where(df["split"].values == "blind_test")[0]
    idx_tr = faiss.IndexFlatIP(embs.shape[1])
    idx_tr.add(embs[tr_idx])
    bl_sims, _ = idx_tr.search(embs[bl_idx], 1)
    bl_max_cos = float(bl_sims.max())
    bl_p99_cos = float(np.percentile(bl_sims, 99))
    bl_ge_th = int((bl_sims >= l3_th).sum())
    assert bl_ge_th == 0, f"blind_test 与 train 存在 >={l3_th} 语义碰撞: {bl_ge_th}"

    # 断言对抗探针 0 命中训练集
    all_hashes = set(df["text_hash"])
    probe_ov = len(all_hashes & probe_hashes)
    assert probe_ov == 0, f"对抗探针与主集重合: {probe_ov}"

    # 检查字长分布对称性（核查是否仍有字长捷径）
    len_stats = {}
    for y in (0, 1):
        sub = df.loc[df["risk_label"] == y, "char_len"]
        len_stats[f"risk_{y}"] = {
            "count": int(len(sub)),
            "mean": round(float(sub.mean()), 1),
            "p25": round(float(sub.quantile(0.25)), 1),
            "p50": round(float(sub.quantile(0.50)), 1),
            "p75": round(float(sub.quantile(0.75)), 1),
            "p95": round(float(sub.quantile(0.95)), 1),
        }

    # 保存正式产物
    out_parquet = OUT_DIR / "text_splits_v3.parquet"
    df.drop(columns=["force_split"]).to_parquet(out_parquet, index=False)
    pq_sha = hashlib.sha256(out_parquet.read_bytes()).hexdigest()

    out_probes = OUT_DIR / "text_adversarial_probes.jsonl"
    with out_probes.open("w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    audit = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_parquet": str(out_parquet),
        "parquet_sha256": pq_sha,
        "total_rows": int(len(df)),
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().items()},
        "risk_by_split": {
            sp: {str(k): int(v) for k, v in g["risk_label"].value_counts().items()}
            for sp, g in df.groupby("split")
        },
        "fraud_type_counts": {str(k): int(v) for k, v in df["fraud_type"].value_counts().sort_index().items()},
        "scene_counts": {str(k): int(v) for k, v in df["scene_label"].value_counts().sort_index().items()},
        "ai_text_counts": {str(k): int(v) for k, v in df["ai_text_label"].value_counts().sort_index().items()},
        "source_by_split": {
            src: {sp: int(cnt) for sp, cnt in row.items() if cnt > 0}
            for src, row in pd.crosstab(df["source"], df["split"]).to_dict(orient="index").items()
        },
        "char_len_stats": len_stats,
        "split_meta": split_meta,
        "dedup_meta": dedup_meta,
        "leakage_audit": {
            "cross_split_overlap": cross_overlap,
            "old_train_in_val_calib_blind": old_train_exposed,
            "blind_vs_train_sem_max_cos": round(bl_max_cos, 4),
            "blind_vs_train_sem_p99_cos": round(bl_p99_cos, 4),
            "blind_vs_train_sem_ge_thresh": bl_ge_th,
            "adversarial_probe_overlap": probe_ov,
            "adversarial_probe_count": len(probes),
            "all_assertions_passed": True,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    audit_path = REPORT_DIR / "v3_text_dedup_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 审计通过！核心摘要 ===")
    print(f"  总样本数: {audit['total_rows']} | Parquet SHA-256: {pq_sha[:16]}")
    print(f"  Split 分布: {audit['split_counts']}")
    print(f"  Risk 分布: {audit['risk_by_split']}")
    print(f"  FraudType 分布: {audit['fraud_type_counts']}")
    print(f"  Scene 分布: {audit['scene_counts']}")
    print(f"  字长分布: {len_stats}")
    print(f"  blind_test vs train 语义最高余弦: {bl_max_cos:.4f} (p99={bl_p99_cos:.4f}, >={l3_th} 为 {bl_ge_th} 条)")
    print(f"  旧训练暴露: {old_train_exposed} | 跨集交集: {cross_overlap}")
    print(f"  审计报告: {audit_path}")


if __name__ == "__main__":
    main()
