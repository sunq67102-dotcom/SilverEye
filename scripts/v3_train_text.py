"""
SilverEye-Base v3.0 文本模态方案 B 训练、校准、滑窗评测与 ONNX 导出脚手架。
彻底修复旧版 v2.1.1 文本分支的 5 大硬伤：
  1. 告别 2.3MB 随机初始化小网络 + 50.2% 碰撞率的哈希分词器 -> 改用真实中文预训练底座 (RBT3 / MiniRBT-H256) + 21,128 零碰撞 WordPiece 词表；
  2. 告别 192 字硬截断 -> 训练期随机头尾拼接/滑窗，推理期对长文本自动滑窗取最高风险段，彻底堵住“前科普、后卖神药藏尾钩”；
  3. 四项独立多任务头（带 -1 缺失标签掩码）：
       - risk_head: 核心风险二分类（正常=0 vs 涉老诈骗/夸大营销=1）
       - fraud_type_head: 7 类精细风险套路（正常 / 冒充客服公检法 / 理财黑贷 / 杀猪盘 / 购物刷单 / 神医神药 / 赌博黑产）
       - scene_head: 5 类场景（新闻反诈 / 带货消费 / 医疗养生 / 金融社保 / 娱乐生活口播）
       - ai_text_head: AI 文案兼容头（Masked，仅在有效样本监督）
  4. 严格隔离输出至 checkpoints/v3_text_candidates/<run_name>/，绝不覆盖 checkpoints/v3_baseline/；
  5. 支持 --smoke（本机 RTX 3050 极速冒烟验证吞吐/显存/滑窗/ONNX 导出）与完整训练（本机或云端 RTX 4090 一键开跑）。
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
from typing import Dict, List, Optional, Tuple

ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("TEMP", str(ROOT / ".cache/tmp"))
os.environ.setdefault("TMP", str(ROOT / ".cache/tmp"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from silvereye.monitor import TrainingMonitor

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
# 常见黑产谐音/拆字扰动表（仅训练期以低概率做鲁棒增强，增强抗谐音绕过能力）
_HOMOPHONE_MAP = {
    "微信": ("微芯", "威信", "加v", "V信"),
    "降压药": ("降压要", "降压品"),
    "根治": ("跟治", "彻底好"),
    "中医": ("中衣", "老医"),
    "转账": ("转帐", "打款"),
    "银行卡": ("卡号", "银卡"),
    "补贴": ("补帖", "福利款"),
}


def augment_text_online(text: str, is_risk: bool, rng: random.Random) -> str:
    """训练期在线短视频口播/ASR/UI混杂/谐音鲁棒增强（不改变标签本质）。"""
    s = text
    # 1. 35% 模拟无标点 ASR 字幕流
    if rng.random() < 0.35 and len(s) >= 15:
        s = _PUNCT_RE.sub(" ", s)
    # 2. 20% 插入口语停顿词
    if rng.random() < 0.20 and len(s) >= 16:
        pos = rng.randint(2, len(s) - 2)
        s = s[:pos] + rng.choice(_ASR_FILLERS) + s[pos:]
    # 3. 18% 在开头混入短视频 UI 干扰词（教会模型过滤界面词，不再被 UI 词洗白诈骗！）
    if rng.random() < 0.18:
        s = rng.choice(_UI_NOISE_CHUNKS) + s
    # 4. 15% 对风险文本轻度谐音替换（提升抗谐音绕过能力）
    if is_risk and rng.random() < 0.15:
        for k, alts in _HOMOPHONE_MAP.items():
            if k in s and rng.random() < 0.5:
                s = s.replace(k, rng.choice(alts), 1)
    # 5. 12% 模拟轻度 ASR 吞字 (4%-7%)
    if rng.random() < 0.12 and len(s) >= 20:
        drop_p = rng.uniform(0.03, 0.06)
        kept = [c for c in s if rng.random() > drop_p]
        if len(kept) >= 12:
            s = "".join(kept)
    return s.strip()


class SilverEyeTextV3(nn.Module):
    """
    基于中文预训练 Transformer 的多任务反诈与场景分析模型。
    同时输出 192d 归一化语义表征 feat_t（完全对齐 SilverEye 端侧协议）+ 4 组独立任务 Logits。
    """

    def __init__(self, backbone_dir: str, embed_dim: int = 192, dropout: float = 0.20):
        super().__init__()
        self.backbone_dir = str(backbone_dir)
        self.config = AutoConfig.from_pretrained(self.backbone_dir)
        # 必须显式指定 eager 注意力，避免 transformers 5.x SDPA 动态掩码在 ONNX 导出时被静态固化导致数值偏差
        self.encoder = AutoModel.from_pretrained(self.backbone_dir, config=self.config, attn_implementation="eager", use_kernels=False)
        hidden = int(self.config.hidden_size)

        # 融合 CLS + Attention-Masked Mean Pooling，对长文本末尾钩子更敏感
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

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 直接走 embeddings + 标准 4D float 掩码 + encoder.layer，彻底规避 transformers 5.x masking_utils 导出 ONNX 时的静态掩码错位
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
        return {
            "feat_t": feat,
            "logit_risk": self.risk_head(h).squeeze(-1),
            "logit_fraud_type": self.fraud_type_head(h),
            "logit_scene": self.scene_head(h),
            "logit_ai_text": self.ai_text_head(h).squeeze(-1),
        }


class TextV3Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 256, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
        self.is_train = is_train
        self.rng = random.Random(20261215)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        txt = str(row["text"])
        rk = int(row["risk_label"])
        if self.is_train:
            txt = augment_text_online(txt, is_risk=(rk == 1), rng=self.rng)
            # 若超长则 50% 概率用头+尾拼接（强化对长科普藏尾钩的敏感度）
            if len(txt) > self.max_len - 4 and self.rng.random() < 0.5:
                half = (self.max_len - 4) // 2
                txt = txt[:half] + " " + txt[-half:]
        enc = self.tok(
            txt,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "risk_label": torch.tensor(rk, dtype=torch.long),
            "fraud_type": torch.tensor(int(row["fraud_type"]), dtype=torch.long),
            "scene_label": torch.tensor(int(row["scene_label"]), dtype=torch.long),
            "ai_text_label": torch.tensor(int(row["ai_text_label"]), dtype=torch.long),
        }


def split_sliding_windows(text: str, win_chars: int = 220, stride_chars: int = 120) -> List[str]:
    """长文本自动滑窗切分，彻底防止超过 max_len 截断导致的“前科普后卖神药藏尾钩”漏报。"""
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
    # 确保末尾完整片段必被独立覆盖
    tail = s[-win_chars:]
    if tail != wins[-1]:
        wins.append(tail)
    return wins


@torch.no_grad()
def predict_texts_sliding(
    model: SilverEyeTextV3,
    tokenizer,
    texts: List[str],
    device: torch.device,
    max_len: int = 256,
    batch_size: int = 128,
    use_sliding: bool = True,
) -> Dict[str, np.ndarray]:
    """支持滑窗聚合的批量推理：风险分取全窗最大值（防藏尾钩），场景/子类取最高风险窗或均值。"""
    model.eval()
    flat_wins: List[str] = []
    doc_slices: List[Tuple[int, int]] = []
    for t in texts:
        ws = split_sliding_windows(t, win_chars=max_len - 24, stride_chars=(max_len - 24) // 2) if use_sliding else [t]
        s0 = len(flat_wins)
        flat_wins.extend(ws)
        doc_slices.append((s0, len(flat_wins)))

    all_rk, all_ft, all_sc, all_ai = [], [], [], []
    for i in range(0, len(flat_wins), batch_size):
        chunk = flat_wins[i : i + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(enc["input_ids"], enc["attention_mask"])
        all_rk.append(out["logit_risk"].float().cpu().numpy())
        all_ft.append(out["logit_fraud_type"].float().cpu().numpy())
        all_sc.append(out["logit_scene"].float().cpu().numpy())
        all_ai.append(out["logit_ai_text"].float().cpu().numpy())

    w_rk = np.concatenate(all_rk, axis=0)
    w_ft = np.concatenate(all_ft, axis=0)
    w_sc = np.concatenate(all_sc, axis=0)
    w_ai = np.concatenate(all_ai, axis=0)

    n = len(texts)
    doc_rk = np.zeros(n, dtype=np.float32)
    doc_ft = np.zeros((n, w_ft.shape[1]), dtype=np.float32)
    doc_sc = np.zeros((n, w_sc.shape[1]), dtype=np.float32)
    doc_ai = np.zeros(n, dtype=np.float32)

    for idx, (s0, s1) in enumerate(doc_slices):
        if s1 - s0 == 1:
            doc_rk[idx] = w_rk[s0]
            doc_ft[idx] = w_ft[s0]
            doc_sc[idx] = w_sc[s0]
            doc_ai[idx] = w_ai[s0]
        else:
            best_w = s0 + int(np.argmax(w_rk[s0:s1]))
            doc_rk[idx] = w_rk[best_w]
            doc_ft[idx] = w_ft[best_w]
            doc_sc[idx] = w_sc[s0:s1].mean(axis=0)
            doc_ai[idx] = w_ai[s0:s1].mean()

    return {
        "logit_risk": doc_rk,
        "prob_risk": 1.0 / (1.0 + np.exp(-np.clip(doc_rk, -40, 40))),
        "logit_fraud_type": doc_ft,
        "pred_fraud_type": np.argmax(doc_ft, axis=-1),
        "logit_scene": doc_sc,
        "pred_scene": np.argmax(doc_sc, axis=-1),
        "prob_ai": 1.0 / (1.0 + np.exp(-np.clip(doc_ai, -40, 40))),
    }


def evaluate_split(
    model: SilverEyeTextV3,
    tokenizer,
    df_eval: pd.DataFrame,
    device: torch.device,
    max_len: int = 256,
    risk_thresh: float = 0.5,
    tag: str = "VAL",
) -> Dict[str, object]:
    preds = predict_texts_sliding(model, tokenizer, df_eval["text"].astype(str).tolist(), device, max_len=max_len)
    y_rk = df_eval["risk_label"].values
    p_rk = preds["prob_risk"]
    rk_auc = float(roc_auc_score(y_rk, p_rk)) if len(set(y_rk)) == 2 else 0.0
    rk_pred = (p_rk >= risk_thresh).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_rk, rk_pred, average="binary", zero_division=0)
    fpr = float(((rk_pred == 1) & (y_rk == 0)).sum() / max(1, (y_rk == 0).sum()))

    m_ft = df_eval["fraud_type"].values >= 0
    ft_acc = float((preds["pred_fraud_type"][m_ft] == df_eval["fraud_type"].values[m_ft]).mean()) if m_ft.any() else 0.0

    m_sc = df_eval["scene_label"].values >= 0
    sc_acc = float((preds["pred_scene"][m_sc] == df_eval["scene_label"].values[m_sc]).mean()) if m_sc.any() else 0.0

    m_ai = df_eval["ai_text_label"].values >= 0
    ai_acc = float(((preds["prob_ai"][m_ai] >= 0.5) == df_eval["ai_text_label"].values[m_ai]).mean()) if m_ai.any() else 0.0

    by_source = {}
    for src, g in df_eval.groupby("source"):
        pos = g.index.values
        yr = g["risk_label"].values
        pr = p_rk[pos]
        d = {"n": int(len(g))}
        if (yr == 0).any():
            d["neg_n"] = int((yr == 0).sum())
            d["fpr"] = round(float((pr[yr == 0] >= risk_thresh).mean()), 4)
        if (yr == 1).any():
            d["pos_n"] = int((yr == 1).sum())
            d["tpr"] = round(float((pr[yr == 1] >= risk_thresh).mean()), 4)
        by_source[str(src)] = d

    res = {
        "tag": tag,
        "risk_auc": round(rk_auc, 4),
        "risk_f1": round(float(f1), 4),
        "risk_prec": round(float(prec), 4),
        "risk_rec": round(float(rec), 4),
        "risk_fpr": round(fpr, 4),
        "fraud_type_acc": round(ft_acc, 4),
        "scene_acc": round(sc_acc, 4),
        "ai_text_acc": round(ai_acc, 4),
        "by_source": by_source,
    }
    print(
        f"[{tag}] risk_AUC={rk_auc:.4f} F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.2%} | "
        f"fraud_type_acc={ft_acc:.2%} | scene_acc={sc_acc:.2%} | ai_acc={ai_acc:.2%}",
        flush=True,
    )
    return res


def evaluate_probes(
    model: SilverEyeTextV3,
    tokenizer,
    probes_path: Path,
    device: torch.device,
    max_len: int = 256,
    risk_thresh: float = 0.5,
) -> Dict[str, object]:
    if not probes_path.exists():
        return {}
    rows = [json.loads(line) for line in probes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = predict_texts_sliding(model, tokenizer, [r["text"] for r in rows], device, max_len=max_len, use_sliding=True)
    tp = fp = fn = tn = 0
    details = []
    for i, r in enumerate(rows):
        pr = float(preds["prob_risk"][i])
        hit = int(pr >= risk_thresh)
        y = int(r["risk_label"])
        if y == 1 and hit == 1:
            tp += 1
        elif y == 1 and hit == 0:
            fn += 1
        elif y == 0 and hit == 1:
            fp += 1
        else:
            tn += 1
        details.append({
            "probe_id": r["probe_id"],
            "tag": r["tag"],
            "y_risk": y,
            "prob_risk": round(pr, 4),
            "pred_fraud_type": FRAUD_TYPE_LABELS[int(preds["pred_fraud_type"][i])],
            "pred_scene": SCENE_LABELS[int(preds["pred_scene"][i])],
            "ok": (hit == y),
        })
    print(f"[PROBES 40条对抗压力测试] 涉老诈骗命中={tp}/{tp+fn} ({tp/max(1,tp+fn):.1%}) | 困难负例误报={fp}/{fp+tn} ({fp/max(1,fp+tn):.1%})", flush=True)
    return {
        "pos_recall": round(tp / max(1, tp + fn), 4),
        "neg_fpr": round(fp / max(1, fp + tn), 4),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "details": details,
    }


def export_onnx_and_verify(model: SilverEyeTextV3, tokenizer, out_dir: Path, max_len: int = 256) -> Dict[str, object]:
    """导出标准 ONNX (FP32 + INT8 动态量化) 并校验最大数值误差与 CPU 单条推理延迟。"""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class OnnxWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            out = self.m(input_ids, attention_mask)
            return out["feat_t"], out["logit_risk"], out["logit_fraud_type"], out["logit_scene"], out["logit_ai_text"]

    wrapper = OnnxWrapper(model.cpu()).eval()
    enc = tokenizer("测试中文反诈与场景推理", padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    dummy_ids = enc["input_ids"].long()
    dummy_mask = enc["attention_mask"].long()

    fp32_path = out_dir / "text_branch_v3_fp32.onnx"
    int8_path = out_dir / "text_branch_v3_int8.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["feat_t", "logit_risk", "logit_fraud_type", "logit_scene", "logit_ai_text"],
        dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    with torch.no_grad():
        pt_outs = [t.numpy() for t in wrapper(dummy_ids, dummy_mask)]

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32 = sess_fp32.run(None, {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()})
    max_diff_fp32 = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_fp32))

    # 额外用一条不同长度的真实反诈长句交叉核验动态掩码未被静态固化
    enc2 = tokenizer("警方提醒老年朋友切勿轻信自称官方客服要求关闭百万保障并转账至安全账户的电话诈骗套路！", padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    ids2, mask2 = enc2["input_ids"].long(), enc2["attention_mask"].long()
    with torch.no_grad():
        pt_outs2 = [t.numpy() for t in wrapper(ids2, mask2)]
    ort_fp32_2 = sess_fp32.run(None, {"input_ids": ids2.numpy(), "attention_mask": mask2.numpy()})
    max_diff_fp32 = max(max_diff_fp32, max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs2, ort_fp32_2)))

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    # 测 CPU 推理速度 (预热 3 次 + 测 20 次)
    feed = {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()}
    for _ in range(3):
        sess_int8.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20):
        ort_int8 = sess_int8.run(None, feed)
    ms_int8 = (time.perf_counter() - t0) * 1000.0 / 20.0
    max_diff_int8 = float(np.max(np.abs(pt_outs[1] - ort_int8[1])))

    info = {
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
        "fp32_max_abs_diff": round(max_diff_fp32, 6),
        "int8_risk_logit_diff": round(max_diff_int8, 4),
        "cpu_int8_latency_ms": round(ms_int8, 2),
    }
    assert max_diff_fp32 < 1e-3, f"ONNX FP32 导出数值误差超标: {max_diff_fp32}"
    print(f"[ONNX] FP32={info['fp32_mb']}MB (diff={info['fp32_max_abs_diff']}) | INT8={info['int8_mb']}MB | CPU={info['cpu_int8_latency_ms']}ms", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description="SilverEye v3 文本方案 B 训练与冒烟脚本")
    parser.add_argument("--backbone", default="rbt3", choices=["rbt3", "minirbt-h256"])
    parser.add_argument("--run-name", default="rbt3_smoke")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--smoke", action="store_true", help="本机极速冒烟：仅跑 60 步测吞吐、显存、滑窗评测与 ONNX 导出")
    parser.add_argument("--eval-blind", action="store_true", help="仅在正式冻结候选后开启 blind_test 验收")
    parser.add_argument("--monitor-port", type=int, default=6006, help="实时 Web 监控面板端口（0 表示禁用）")
    parser.add_argument("--pos-weight", type=float, default=1.35, help="核心风险二分类正样本温和权重，缓解 2.4:1 不均衡")
    args = parser.parse_args()

    torch.manual_seed(20261215)
    np.random.seed(20261215)
    random.seed(20261215)

    backbone_dir = ROOT / ".cache/text_models" / args.backbone
    if not backbone_dir.exists():
        raise FileNotFoundError(f"预训练底座不存在: {backbone_dir}，请先运行 scripts/v3_text_fetch.py")

    out_dir = ROOT / "checkpoints/v3_text_candidates" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 启动 6006 实时 Web 监控面板（零外部依赖，实时更新 Loss / AUC / GPU / 日志）
    mon_dir = ROOT / "reports" / "v3_text_live"
    monitor = TrainingMonitor(
        report_dir=mon_dir,
        port=args.monitor_port if args.monitor_port > 0 else 6006,
        enable_web=(args.monitor_port > 0),
        enable_tunnel=False,
        total_units=max(1, args.epochs + 1),
    )
    monitor.start()
    monitor.log(f"=== SilverEye Text v3 ({args.backbone}) on {device} | smoke={args.smoke} ===")

    df = pd.read_parquet(ROOT / "03_splits_v3/text_splits_v3.parquet")
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_calib = df[df["split"] == "calib"].reset_index(drop=True)
    df_blind = df[df["split"] == "blind_test"].reset_index(drop=True)

    if args.smoke:
        df_train = df_train.sample(min(len(df_train), args.batch_size * 60), random_state=42).reset_index(drop=True)
        df_val = df_val.sample(min(len(df_val), 400), random_state=42).reset_index(drop=True)
        args.epochs = 1

    tok = AutoTokenizer.from_pretrained(str(backbone_dir))
    model = SilverEyeTextV3(str(backbone_dir)).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    monitor.log(f"模型参数量: {n_params:.2f}M | vocab_size={tok.vocab_size} | train={len(df_train)} val={len(df_val)}")
    monitor.set_config({
        "任务模式": "方案 B · 文本单模态全量多任务微调",
        "预训练底座": f"{args.backbone} ({n_params:.2f}M, 词表 {tok.vocab_size})",
        "数据规模": f"train={len(df_train)} / val={len(df_val)} / calib={len(df_calib)} / blind={len(df_blind)}(封存)",
        "超参数": f"epochs={args.epochs}, bs={args.batch_size}x{args.grad_accum}, max_len={args.max_len}, lr={args.lr}, pos_w={args.pos_weight}",
        "防截断机制": "训练期头尾拼接+ASR/UI/谐音增强 | 推理期自动滑窗取最高风险段",
        "隔离输出": str(out_dir),
    })

    train_ds = TextV3Dataset(df_train, tok, max_len=args.max_len, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    history = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_train0 = time.time()
    seen_samples = 0
    pos_w_tensor = torch.tensor([args.pos_weight], dtype=torch.float32, device=device)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        steps = 0
        t_ep = time.time()
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for step, batch in enumerate(train_loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            y_rk = batch["risk_label"].to(device, non_blocking=True)
            y_ft = batch["fraud_type"].to(device, non_blocking=True)
            y_sc = batch["scene_label"].to(device, non_blocking=True)
            y_ai = batch["ai_text_label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(ids, mask)
                # 1. 核心风险二分类（高优先级，温和正类加权缓解 2.4:1 不均衡）
                loss = 1.8 * F.binary_cross_entropy_with_logits(out["logit_risk"], y_rk.float(), pos_weight=pos_w_tensor)
                # 2. 7 类精细诈骗套路（Masked）
                m_ft = y_ft >= 0
                if m_ft.any():
                    loss = loss + 1.0 * F.cross_entropy(out["logit_fraud_type"][m_ft], y_ft[m_ft], label_smoothing=0.05)
                # 3. 5 类场景（Masked）
                m_sc = y_sc >= 0
                if m_sc.any():
                    loss = loss + 0.9 * F.cross_entropy(out["logit_scene"][m_sc], y_sc[m_sc], label_smoothing=0.05)
                # 4. AI 文案兼容头（低权重 Masked，防干扰主任务）
                m_ai = y_ai >= 0
                if m_ai.any():
                    loss = loss + 0.4 * F.binary_cross_entropy_with_logits(out["logit_ai_text"][m_ai], y_ai[m_ai].float())
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

            step_loss = float(loss.item()) * args.grad_accum
            tot_loss += step_loss
            steps += 1
            seen_samples += ids.shape[0]
            if step == 1 or step % 20 == 0 or step == n_batches:
                cur_lr = float(optimizer.param_groups[0]["lr"])
                spd = (step * args.batch_size) / max(0.1, time.time() - t_ep)
                monitor.update_step(
                    stage="text",
                    stage_label=f"方案B · 文本多任务微调 ({args.backbone})",
                    epoch=ep,
                    epoch_total=args.epochs,
                    step=step,
                    step_total=n_batches,
                    loss=tot_loss / steps,
                    lr=cur_lr,
                    iter_speed=f"{spd:.1f} samples/s",
                    unit_base=0.0,
                )
            if step % 150 == 0 or step == n_batches:
                monitor.log(f"[Ep {ep}/{args.epochs} | Step {step}/{n_batches}] avg_loss={tot_loss/steps:.4f} lr={optimizer.param_groups[0]['lr']:.2e}")

        val_m = evaluate_split(model, tok, df_val, device, max_len=args.max_len, tag=f"VAL Ep {ep}")
        ep_probes = evaluate_probes(model, tok, ROOT / "03_splits_v3/text_adversarial_probes.jsonl", device, max_len=args.max_len, risk_thresh=0.5)
        score = val_m["risk_f1"] + 0.4 * val_m["fraud_type_acc"] + 0.4 * val_m["scene_acc"] - 1.5 * val_m["risk_fpr"]
        avg_loss = round(tot_loss / max(1, steps), 4)
        history.append({"epoch": ep, "loss": avg_loss, "val": val_m, "score": round(score, 4)})
        monitor.record_epoch(
            "text",
            {
                "epoch": ep,
                "train_loss": avg_loss,
                "risk_auc": val_m["risk_auc"],
                "composite": round(float(val_m["risk_f1"] * 0.5 + val_m["fraud_type_acc"] * 0.25 + val_m["scene_acc"] * 0.25), 4),
            },
            unit_after=float(ep),
        )
        monitor.log(
            f"[VAL Ep {ep}] AUC={val_m['risk_auc']:.4f} F1={val_m['risk_f1']:.4f} FPR={val_m['risk_fpr']:.2%} | "
            f"7类套路={val_m['fraud_type_acc']:.1%} 5类场景={val_m['scene_acc']:.1%} | "
            f"40探针命中={ep_probes.get('tp',0)}/{ep_probes.get('tp',0)+ep_probes.get('fn',0)} 误报={ep_probes.get('fp',0)}/{ep_probes.get('fp',0)+ep_probes.get('tn',0)}"
        )
        monitor.set_benchmarks({
            "最新 Val 风险 AUC": val_m["risk_auc"],
            "最新 Val 风险 F1 / 误报率": f"{val_m['risk_f1']:.4f} / {val_m['risk_fpr']:.2%}",
            "最新 7类诈骗套路准确率": f"{val_m['fraud_type_acc']:.1%}",
            "最新 5类场景分类准确率": f"{val_m['scene_acc']:.1%}",
            "40条涉老对抗探针 (命中 / 误报)": f"{ep_probes.get('tp',0)}/22 命中 | {ep_probes.get('fp',0)}/18 误报",
        })
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            torch.save({"backbone": args.backbone, "max_len": args.max_len, "epoch": ep, "state_dict": best_state}, out_dir / "best_text_v3.pt")
            monitor.log(f"  -> 刷新最优断点 (Ep {ep}, score={score:.4f})")

    train_sec = time.time() - t_train0
    throughput = seen_samples / max(0.1, train_sec)
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
    print(f"  [吞吐实测] {throughput:.1f} samples/sec | 峰值显存 {peak_vram_mb:.0f} MB | 训练耗时 {train_sec:.1f}s", flush=True)

    model.load_state_dict(best_state)
    model.to(device)
    torch.save({"backbone": args.backbone, "max_len": args.max_len, "state_dict": best_state}, out_dir / "best_text_v3.pt")
    tok.save_pretrained(str(out_dir / "tokenizer"))

    # 在独立 calib 集搜索最优风险阈值（控 FPR <= 2.5% 下最大化召回，若未达标则取最高 F1）
    monitor.update_step("text", "Calib 独立阈值标定与 ONNX 导出", args.epochs, args.epochs, 1, 2, unit_base=float(args.epochs))
    cal_preds = predict_texts_sliding(model, tok, df_calib["text"].astype(str).tolist(), device, max_len=args.max_len) if not args.smoke else None
    best_th = 0.5
    if cal_preds is not None:
        yc = df_calib["risk_label"].values
        pc = cal_preds["prob_risk"]
        best_f1 = -1.0
        for th in np.linspace(0.25, 0.85, 61):
            pr = (pc >= th).astype(int)
            fpr_c = ((pr == 1) & (yc == 0)).sum() / max(1, (yc == 0).sum())
            f1_c = f1_score(yc, pr, zero_division=0)
            if fpr_c <= 0.025 and f1_c > best_f1:
                best_f1 = f1_c
                best_th = float(th)
        if best_f1 < 0:
            best_th = 0.5
        monitor.log(f"[CALIB] 推荐风险阈值 th={best_th:.2f} (约束 FPR<=2.5%)")

    probe_res = evaluate_probes(model, tok, ROOT / "03_splits_v3/text_adversarial_probes.jsonl", device, max_len=args.max_len, risk_thresh=best_th)
    blind_res = evaluate_split(model, tok, df_blind, device, max_len=args.max_len, risk_thresh=best_th, tag="BLIND_TEST") if (args.eval_blind and not args.smoke) else None
    onnx_info = export_onnx_and_verify(model, tok, out_dir, max_len=args.max_len)

    summary = {
        "run_name": args.run_name,
        "backbone": args.backbone,
        "params_m": round(n_params, 2),
        "smoke": args.smoke,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "throughput_samples_per_sec": round(throughput, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "train_sec": round(train_sec, 1),
        "calib_threshold": round(best_th, 3),
        "history": history,
        "probes": probe_res,
        "blind_test": blind_res,
        "onnx": onnx_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    best_ep = max(history, key=lambda x: x["score"])
    monitor.set_benchmarks({
        "最优 Val 风险 AUC": best_ep["val"]["risk_auc"],
        "最优 Val 风险 F1 / 误报率": f"{best_ep['val']['risk_f1']:.4f} / {best_ep['val']['risk_fpr']:.2%}",
        "最优 7类诈骗套路准确率": f"{best_ep['val']['fraud_type_acc']:.1%}",
        "最优 5类场景分类准确率": f"{best_ep['val']['scene_acc']:.1%}",
        "Calib 独立标定阈值": f"{best_th:.2f} (约束 FPR<=2.5%)",
        "40条涉老对抗探针 (命中 / 误报)": f"{probe_res.get('tp',0)}/22 命中 | {probe_res.get('fp',0)}/18 误报",
        "导出 ONNX (INT8 体积 / CPU延迟 / 误差)": f"{onnx_info['int8_mb']}MB / {onnx_info['cpu_int8_latency_ms']}ms / diff={onnx_info['fp32_max_abs_diff']}",
    })
    monitor.set_status("done", stage_label="文本方案B训练与ONNX导出已完成", progress=1.0)
    monitor.log(f"[DONE] 候选产物已隔离保存至 {out_dir}")
    monitor.close()


if __name__ == "__main__":
    main()
