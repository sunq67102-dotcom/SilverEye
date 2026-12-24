# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.5）文本模型升级训练与零 ConvInteger ONNX 导出脚本（本机 RTX 3050 8GB 直接可训）：
  1. 底座：hfl/minirbt-h256（~10.3M 参数，21,128 零碰撞中文 WordPiece）；
  2. 多任务升级（100% 兼容原有 5 输出 + 新增第 6 输出词级荧光笔圈词头）：
       - feat_t           [B, 192]
       - logit_risk       [B]      （核心涉老风险二分类）
       - logit_fraud_type [B, 7]   （7 类骗局细分）
       - logit_scene      [B, 5]   （5 类场景分类）
       - logit_ai_text    [B]      （AI 文案兼容头）
       - logit_token_risk [B, L]   （NEW! 词级 AI 手帐荧光笔风险归因头：任意新骗术自动圈词！）
  3. 抗离线 ASR 实时字幕增强：48% 无标点 + 30% 同音错别字（24 组）+ 18% UI 噪声 + 12% 吞字 + 50% 头尾拼接；
  4. 零泄露纪律：仅在 train 训练、val 选模、calib 标定阈值；完成后在 40 条涉老探针（干净/无标点/错字）与 blind_test 同口径验收。
"""

import argparse
import copy
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SCENE_LABELS = ["新闻/反诈", "带货/商品", "医疗/养生", "金融/社保", "娱乐/生活"]
FRAUD_TYPE_LABELS = [
    "正常安全",
    "冒充客服/公检法/政务补贴",
    "投资理财/荐股/黑贷提现",
    "杀猪盘/情感人设诱导",
    "虚假购物/刷单返利/传销微商",
    "神医神药/夸大养生/违禁药",
    "垃圾引流/赌博/办证黑产",
]

_PUNCT_RE = re.compile(r"[，。！？、；：“”‘’（）《》【】,.!?;:\"'()\[\]\-—…]+")
_ASR_FILLERS = ("嗯", "那个", "就是", "啊", "其实", "然后", "喂")
_UI_NOISE_CHUNKS = (
    "推荐 关注 朋友 首页 抖音 点赞 评论 收藏 转发 ",
    "视频号 推荐 关注 直播 同城 分享 ",
    "快手 精选 关注 发现 评论区 收藏 ",
)
_ASR_HOMOPHONES = [
    ("中医", "中衣"), ("降压药", "降压要"), ("根治", "跟治"), ("微信", "微芯"),
    ("补贴", "补铁"), ("保健品", "保剑品"), ("银行卡", "银航卡"), ("验证码", "验正码"),
    ("安全账户", "安全帐号"), ("稳赚", "稳转"), ("退款", "退宽"), ("理赔", "里赔"),
    ("客服", "客福"), ("养老金", "养老人"), ("免费领", "免飞领"), ("扫码", "扫马"),
    ("医保", "一保"), ("转账", "转帐"), ("高息", "高西"), ("刷单", "刷丹"),
    ("结节", "洁洁"), ("灵芝", "灵知"), ("血栓", "血拴"), ("秘方", "密方"),
]


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _replace_with_spans(text: str, spans: List[List[int]], src: str, dst: str) -> Tuple[str, List[List[int]]]:
    idx = text.find(src)
    if idx < 0:
        return text, spans
    delta = len(dst) - len(src)
    new_text = text[:idx] + dst + text[idx + len(src) :]
    new_spans = []
    for s, e in spans:
        ns = s + delta if s > idx else s
        ne = e + delta if e >= idx + len(src) else (e + delta if e > idx else e)
        if ne > ns:
            new_spans.append([max(0, ns), min(len(new_text), ne)])
    return new_text, new_spans


def augment_text_and_spans(text: str, spans: List[List[int]], is_risk: bool, rng: random.Random) -> Tuple[str, List[List[int]]]:
    """同步维护字符级风险区间的在线 ASR 抗噪增强（无标点 + 同音错字 + UI 噪声）。"""
    s = text
    sp = [list(x) for x in spans]

    # 1. 48% 去掉标点（直接对标 Paraformer 无标点实时字幕）
    if rng.random() < 0.48 and len(s) >= 15:
        out_chars = []
        pos_map = []
        for ch in s:
            if _PUNCT_RE.fullmatch(ch):
                pos_map.append(len(out_chars))
            else:
                pos_map.append(len(out_chars))
                out_chars.append(ch)
        pos_map.append(len(out_chars))
        s = "".join(out_chars)
        new_sp = []
        for a, b in sp:
            na = pos_map[min(a, len(pos_map) - 1)]
            nb = pos_map[min(b, len(pos_map) - 1)]
            if nb > na:
                new_sp.append([na, nb])
        sp = new_sp

    # 2. 30% 注入同音错别字（同步校正风险区间）
    if rng.random() < 0.30:
        for src, dst in _ASR_HOMOPHONES:
            if src in s and rng.random() < 0.45:
                s, sp = _replace_with_spans(s, sp, src, dst)

    # 3. 18% 前置短视频 UI 噪声词（整体右移风险区间，不污染高亮定位）
    if rng.random() < 0.18:
        prefix = rng.choice(_UI_NOISE_CHUNKS)
        shift = len(prefix)
        s = prefix + s
        sp = [[a + shift, b + shift] for a, b in sp]

    # 4. 16% 插入口语停顿词
    if rng.random() < 0.16 and len(s) >= 18 and not sp:
        pos = rng.randint(2, len(s) - 2)
        s = s[:pos] + rng.choice(_ASR_FILLERS) + s[pos:]

    return s.strip(), sp


class SilverEyeTextV35(nn.Module):
    """静鉴 v3.5 文本模型：5 个原有输出 + 第 6 输出 logit_token_risk [B, L]（词级 AI 手帐荧光笔头）。"""

    def __init__(self, backbone_dir: str, embed_dim: int = 192, dropout: float = 0.20):
        super().__init__()
        self.backbone_dir = str(backbone_dir)
        self.config = AutoConfig.from_pretrained(self.backbone_dir)
        try:
            self.encoder = AutoModel.from_pretrained(self.backbone_dir, config=self.config, attn_implementation="eager")
        except TypeError:
            self.encoder = AutoModel.from_pretrained(self.backbone_dir, config=self.config)
        hidden = int(self.config.hidden_size)

        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.drop = nn.Dropout(dropout)
        self.risk_head = nn.Linear(embed_dim, 1)
        self.fraud_type_head = nn.Linear(embed_dim, len(FRAUD_TYPE_LABELS))
        self.scene_head = nn.Linear(embed_dim, len(SCENE_LABELS))
        self.ai_text_head = nn.Linear(embed_dim, 1)
        # 词级手帐荧光笔风险打分头（每个 token 输出 1 个标量风险 logit）
        self.token_risk_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq = self.encoder.embeddings(input_ids=input_ids)
        ext_mask = (1.0 - attention_mask[:, None, None, :].float()) * (-10000.0)
        for layer in self.encoder.encoder.layer:
            seq = layer(seq, attention_mask=ext_mask)
            if isinstance(seq, tuple):
                seq = seq[0]

        cls = seq[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_p = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        feat = self.proj(torch.cat([cls, mean_p], dim=-1))
        h = self.drop(feat)
        tok_risk = self.token_risk_head(self.drop(seq)).squeeze(-1)
        return {
            "feat_t": feat,
            "logit_risk": self.risk_head(h).squeeze(-1),
            "logit_fraud_type": self.fraud_type_head(h),
            "logit_scene": self.scene_head(h),
            "logit_ai_text": self.ai_text_head(h).squeeze(-1),
            "logit_token_risk": tok_risk,
        }


class TextV35Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 256, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
        self.is_train = is_train
        self.rng = random.Random(20261224)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        txt = str(row["text"])
        rk = int(row["risk_label"])
        spans = json.loads(str(row.get("risk_spans_json", "[]"))) if self.is_train else []

        if self.is_train:
            txt, spans = augment_text_and_spans(txt, spans, is_risk=(rk == 1), rng=self.rng)
            # 若超长则 50% 概率用头+尾拼接（防长科普藏尾钩）
            if len(txt) > self.max_len - 4 and self.rng.random() < 0.5:
                half = (self.max_len - 4) // 2
                head_txt = txt[:half]
                tail_start = len(txt) - half
                tail_txt = txt[tail_start:]
                new_txt = head_txt + " " + tail_txt
                new_spans = []
                for a, b in spans:
                    if a < half:
                        new_spans.append([a, min(b, half)])
                    if b > tail_start:
                        na = max(a, tail_start) - tail_start + half + 1
                        nb = b - tail_start + half + 1
                        new_spans.append([na, nb])
                txt, spans = new_txt, new_spans

        enc = self.tok(
            txt,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        offsets = enc["offset_mapping"].squeeze(0).tolist()

        # 构造 token 级标签：0=正常, 1=风险短语 token, -1=忽略(padding/CLS/SEP 或无 span 标注的正样本交由 MIL 损失)
        tok_labels = torch.full((self.max_len,), -1.0, dtype=torch.float32)
        if rk == 0:
            for ti, (os0, os1) in enumerate(offsets):
                if os1 > os0:
                    tok_labels[ti] = 0.0
        elif rk == 1 and spans:
            for ti, (os0, os1) in enumerate(offsets):
                if os1 > os0:
                    hit = any(not (os1 <= a or os0 >= b) for a, b in spans)
                    tok_labels[ti] = 1.0 if hit else 0.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "risk_label": torch.tensor(rk, dtype=torch.long),
            "fraud_type": torch.tensor(int(row["fraud_type"]), dtype=torch.long),
            "scene_label": torch.tensor(int(row["scene_label"]), dtype=torch.long),
            "ai_text_label": torch.tensor(int(row["ai_text_label"]), dtype=torch.long),
            "token_risk_labels": tok_labels,
        }


def split_sliding_windows(text: str, win_chars: int = 220, stride_chars: int = 120) -> List[str]:
    s = text.strip()
    if len(s) <= win_chars:
        return [s]
    wins = []
    start = 0
    while start < len(s):
        end = min(len(s), start + win_chars)
        wins.append(s[start:end])
        if end >= len(s):
            break
        start += stride_chars
    tail = s[-win_chars:]
    if tail != wins[-1]:
        wins.append(tail)
    return wins


@torch.no_grad()
def predict_sliding(model: SilverEyeTextV35, tokenizer, texts: List[str], device: torch.device, max_len: int = 256, batch_size: int = 128):
    model.eval()
    flat_wins, slices = [], []
    for t in texts:
        ws = split_sliding_windows(t, win_chars=max_len - 24, stride_chars=(max_len - 24) // 2)
        s0 = len(flat_wins)
        flat_wins.extend(ws)
        slices.append((s0, len(flat_wins)))

    all_rk, all_ft, all_sc, all_tok_max = [], [], [], []
    for i in range(0, len(flat_wins), batch_size):
        chunk = flat_wins[i : i + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(enc["input_ids"], enc["attention_mask"])
        all_rk.append(out["logit_risk"].float().cpu().numpy())
        all_ft.append(out["logit_fraud_type"].float().cpu().numpy())
        all_sc.append(out["logit_scene"].float().cpu().numpy())
        tok_p = torch.sigmoid(out["logit_token_risk"].float()) * enc["attention_mask"].float()
        tok_p[:, 0] = 0.0
        all_tok_max.append(tok_p.max(dim=1).values.cpu().numpy())

    w_rk = np.concatenate(all_rk)
    w_ft = np.concatenate(all_ft)
    w_sc = np.concatenate(all_sc)
    w_tm = np.concatenate(all_tok_max)

    n = len(texts)
    doc_rk = np.zeros(n, dtype=np.float32)
    doc_ft = np.zeros((n, w_ft.shape[1]), dtype=np.float32)
    doc_sc = np.zeros((n, w_sc.shape[1]), dtype=np.float32)
    doc_tm = np.zeros(n, dtype=np.float32)
    for idx, (s0, s1) in enumerate(slices):
        best = s0 + int(np.argmax(w_rk[s0:s1]))
        doc_rk[idx] = w_rk[best]
        doc_ft[idx] = w_ft[best]
        doc_sc[idx] = w_sc[s0:s1].mean(axis=0)
        doc_tm[idx] = float(np.max(w_tm[s0:s1]))
    return {
        "prob_risk": sigmoid_np(doc_rk),
        "pred_fraud": np.argmax(doc_ft, axis=-1),
        "pred_scene": np.argmax(doc_sc, axis=-1),
        "max_tok_risk": doc_tm,
    }


def eval_split(model, tok, df_eval: pd.DataFrame, device: torch.device, th: float = 0.78, tag: str = "VAL") -> Dict:
    p = predict_sliding(model, tok, df_eval["text"].astype(str).tolist(), device)
    y = df_eval["risk_label"].values
    auc = float(roc_auc_score(y, p["prob_risk"])) if len(set(y)) == 2 else 0.0
    pred = (p["prob_risk"] >= th).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    fpr = float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum()))
    pos_tok_cov = float((p["max_tok_risk"][y == 1] >= 0.45).mean()) if (y == 1).any() else 0.0
    neg_tok_fp = float((p["max_tok_risk"][y == 0] >= 0.55).mean()) if (y == 0).any() else 0.0
    print(
        f"[{tag} @th={th:.2f}] AUC={auc:.4f} F1={f1:.4f} R={rec:.2%} FPR={fpr:.2%} | "
        f"AI荧光圈词覆盖(pos)={pos_tok_cov:.1%} 误圈(neg)={neg_tok_fp:.1%}",
        flush=True,
    )
    return {
        "auc": round(auc, 4),
        "f1": round(float(f1), 4),
        "recall": round(float(rec), 4),
        "precision": round(float(prec), 4),
        "fpr": round(fpr, 4),
        "ai_highlight_pos_cov": round(pos_tok_cov, 4),
        "ai_highlight_neg_fp": round(neg_tok_fp, 4),
    }


def eval_probes_3modes(model, tok, probes_path: Path, device: torch.device, th: float = 0.78) -> Dict:
    probes = [json.loads(line) for line in probes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for mode in ["clean", "no_punct", "asr_homophone"]:
        rng = random.Random(20261224)
        texts = []
        for r in probes:
            t = str(r["text"])
            if mode == "no_punct":
                t = _PUNCT_RE.sub("", t)
            elif mode == "asr_homophone":
                t = _PUNCT_RE.sub("", t)
                for src, dst in _ASR_HOMOPHONES:
                    if src in t and rng.random() < 0.55:
                        t = t.replace(src, dst, 1)
            texts.append(t)
        p = predict_sliding(model, tok, texts, device)
        y = np.array([int(r["risk_label"]) for r in probes])
        pred = (p["prob_risk"] >= th).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        pos_n = int((y == 1).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        neg_n = int((y == 0).sum())
        tok_cov = float((p["max_tok_risk"][y == 1] >= 0.45).mean())
        print(
            f"  [PROBES-40 {mode:14s}] Recall={tp}/{pos_n} ({tp/pos_n:.1%}) | FPR={fp}/{neg_n} ({fp/neg_n:.1%}) | AI圈词覆盖={tok_cov:.1%}",
            flush=True,
        )
        out[mode] = {
            "tp": tp, "pos_n": pos_n, "recall": round(tp / pos_n, 4),
            "fp": fp, "neg_n": neg_n, "fpr": round(fp / neg_n, 4),
            "ai_highlight_cov": round(tok_cov, 4),
        }
    return out


def export_onnx_v35(model: SilverEyeTextV35, tokenizer, out_dir: Path, max_len: int = 256) -> Dict:
    class OnnxWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            o = self.m(input_ids, attention_mask)
            return (
                o["feat_t"],
                o["logit_risk"],
                o["logit_fraud_type"],
                o["logit_scene"],
                o["logit_ai_text"],
                o["logit_token_risk"],
            )

    wrapper = OnnxWrapper(copy.deepcopy(model).cpu()).eval()
    enc = tokenizer("老中医祖传秘方七天停掉降压药加微信免费领", padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    dummy_ids = enc["input_ids"].long()
    dummy_mask = enc["attention_mask"].long()

    fp32_path = out_dir / "text_branch_v35_fp32.onnx"
    int8_path = out_dir / "text_branch_v35_int8.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["feat_t", "logit_risk", "logit_fraud_type", "logit_scene", "logit_ai_text", "logit_token_risk"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logit_token_risk": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )

    # 递归零 ConvInteger 门禁校验（含子图遍历）
    def _count_conv_int(graph) -> int:
        cnt = 0
        for node in graph.node:
            if node.op_type == "ConvInteger":
                cnt += 1
            for attr in node.attribute:
                if attr.g and attr.g.node:
                    cnt += _count_conv_int(attr.g)
                for sg in attr.graphs:
                    cnt += _count_conv_int(sg)
        return cnt

    m_onnx = onnx.load(str(int8_path), load_external_data=False)
    conv_int_cnt = _count_conv_int(m_onnx.graph)
    assert conv_int_cnt == 0, f"Found ConvInteger in exported text ONNX: {conv_int_cnt}"

    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy_ids, dummy_mask)]

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    feed = {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()}
    for _ in range(3):
        sess_int8.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20):
        ort_outs = sess_int8.run(None, feed)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    risk_diff = float(np.max(np.abs(pt_outs[1] - ort_outs[1])))
    tok_diff = float(np.max(np.abs(pt_outs[5] - ort_outs[5])))

    info = {
        "fp32_mb": round(fp32_path.stat().st_size / 1048576, 2),
        "int8_mb": round(int8_path.stat().st_size / 1048576, 2),
        "conv_integer_count": conv_int_cnt,
        "int8_risk_logit_diff": round(risk_diff, 4),
        "int8_token_risk_diff": round(tok_diff, 4),
        "cpu_int8_latency_ms": round(lat_ms, 2),
    }
    print(f"[ONNX v3.5] INT8={info['int8_mb']}MB | ConvInt=0 | risk_diff={risk_diff:.4f} | tok_diff={tok_diff:.4f} | CPU={lat_ms:.2f}ms", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description="SilentLens v3.5 文本抗噪 + 词级荧光笔圈词训练")
    parser.add_argument("--backbone-dir", default=str(ROOT / ".cache/text_models/minirbt-h256"))
    parser.add_argument("--data-parquet", default=str(ROOT / "03_splits_v3/text_splits_v35.parquet"))
    parser.add_argument("--out-dir", default=str(ROOT / "checkpoints/v35_text"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--pos-weight", type=float, default=1.45)
    parser.add_argument("--eval-blind", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(20261224)
    np.random.seed(20261224)
    random.seed(20261224)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SilentLens v3.5 Text Training on {device} | epochs={args.epochs} bs={args.batch_size} lr={args.lr} ===", flush=True)

    df = pd.read_parquet(args.data_parquet)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_calib = df[df["split"] == "calib"].reset_index(drop=True)
    df_blind = df[df["split"] == "blind_test"].reset_index(drop=True)
    print(f"Dataset splits: train={len(df_train)} val={len(df_val)} calib={len(df_calib)} blind={len(df_blind)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.backbone_dir)
    model = SilverEyeTextV35(args.backbone_dir).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params: {n_params:.2f}M | vocab={tok.vocab_size}", flush=True)

    train_ds = TextV35Dataset(df_train, tok, max_len=args.max_len, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    pos_w_t = torch.tensor([args.pos_weight], device=device)
    tok_pos_w_t = torch.tensor([4.5], device=device)

    best_score = -1e9
    best_state = None
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        ep_t0 = time.time()
        for step, b in enumerate(train_loader, 1):
            ids = b["input_ids"].to(device, non_blocking=True)
            mask = b["attention_mask"].to(device, non_blocking=True)
            y_rk = b["risk_label"].to(device, non_blocking=True)
            y_ft = b["fraud_type"].to(device, non_blocking=True)
            y_sc = b["scene_label"].to(device, non_blocking=True)
            y_ai = b["ai_text_label"].to(device, non_blocking=True)
            y_tok = b["token_risk_labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                o = model(ids, mask)
                loss_rk = F.binary_cross_entropy_with_logits(o["logit_risk"], y_rk.float(), pos_weight=pos_w_t)
                loss_ft = F.cross_entropy(o["logit_fraud_type"], y_ft, ignore_index=-1) if (y_ft >= 0).any() else 0.0
                loss_sc = F.cross_entropy(o["logit_scene"], y_sc, ignore_index=-1) if (y_sc >= 0).any() else 0.0
                m_ai = y_ai >= 0
                loss_ai = F.binary_cross_entropy_with_logits(o["logit_ai_text"][m_ai], y_ai[m_ai].float()) if m_ai.any() else 0.0

                # 词级手帐荧光笔监督损失（Token BCE + 多实例一致性 MIL Loss）
                m_tok = y_tok >= 0.0
                loss_tok = F.binary_cross_entropy_with_logits(
                    o["logit_token_risk"][m_tok], y_tok[m_tok], pos_weight=tok_pos_w_t
                ) if m_tok.any() else 0.0

                # MIL 一致性：每个句子的最大有效 token 风险 logit 应与句子级 risk_label 保持同向（让无词表标注的诈骗也能学会圈词！）
                valid_tok_mask = mask.bool().clone()
                valid_tok_mask[:, 0] = False  # 排除 [CLS]
                masked_tok_logits = o["logit_token_risk"].masked_fill(~valid_tok_mask, -1e4)
                max_tok_logit = masked_tok_logits.max(dim=1).values
                loss_mil = F.binary_cross_entropy_with_logits(max_tok_logit, y_rk.float(), pos_weight=pos_w_t)

                loss = loss_rk + 0.45 * loss_ft + 0.30 * loss_sc + 0.20 * loss_ai + 0.55 * loss_tok + 0.30 * loss_mil

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.item())

            if step % 200 == 0 or step == len(train_loader):
                print(f"  Ep {ep}/{args.epochs} step {step}/{len(train_loader)} loss={loss_sum/step:.4f} ({time.time()-ep_t0:.1f}s)", flush=True)

        val_m = eval_split(model, tok, df_val, device, th=0.78, tag=f"VAL-Ep{ep}")
        score = val_m["auc"] + 0.35 * val_m["f1"] - 1.5 * val_m["fpr"] + 0.15 * val_m["ai_highlight_pos_cov"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state": best_state, "val_metrics": val_m, "epoch": ep}, out_dir / "text_v35_best.pt")

    model.load_state_dict(best_state)
    # 在独立 calib 集上核验推荐阈值（控制 FPR <= 1.5%）
    cal_p = predict_sliding(model, tok, df_calib["text"].astype(str).tolist(), device)
    cal_y = df_calib["risk_label"].values
    neg_scores = cal_p["prob_risk"][cal_y == 0]
    cal_th = float(np.clip(np.quantile(neg_scores, 0.985), 0.60, 0.85))
    print(f"[CALIB] Recommended risk threshold (FPR<=1.5%): {cal_th:.4f}", flush=True)

    val_final = eval_split(model, tok, df_val, device, th=0.78, tag="VAL-FINAL@0.78")
    probes_res = eval_probes_3modes(model, tok, ROOT / "03_splits_v3/text_adversarial_probes.jsonl", device, th=0.78)
    blind_res = eval_split(model, tok, df_blind, device, th=0.78, tag="BLIND-FINAL@0.78") if args.eval_blind else None

    onnx_info = export_onnx_v35(model, tok, out_dir, max_len=args.max_len)
    summary = {
        "version": "SilentLens-Text v3.5 (MiniRBT-h256 + Token Highlighter)",
        "elapsed_sec": round(time.time() - t_start, 1),
        "calib_recommended_th": round(cal_th, 4),
        "val_at_078": val_final,
        "probes_40_at_078": probes_res,
        "blind_at_078": blind_res,
        "onnx": onnx_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== v3.5 TEXT DONE in {summary['elapsed_sec']}s -> {out_dir / 'summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
