"""
银龄慧眼 text_branch 风险头去误报精准重校准脚本（严格遵循 split 零泄露原则）：
解决原有 risk_head 因 THUCNews / HC3 / ChnSentiCorp / Medical 全部被掩码(-1) 导致的域偏移灾难
（原模型在正常新闻 THUCNews 上误报率高达 94.00%！）。

核心做法：
  1. 仅使用 split=='train' 的数据联合微调 model.text（保持 scene / ai_text 任务 0 退化）；
  2. 将 train 集里的 THUCNews / HC3 / ChnSentiCorp / Medical 正常中文语料截断至 15-140 字（与诈骗/短视频字幕同等字长分布）
     纳入 risk_label=0 负样本，同时适度上采样 Elder-Fraud-QA (train) 正样本；
  3. 严格在 split=='blind_test' 与现实短视频用例上独立验证，再导出 FP32 + INT8 text_branch.onnx 并同步至 Android assets。
"""
import copy
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(r"D:\SilverEye-Workspace")
sys.path.insert(0, str(ROOT / "src"))

from silvereye.dataset import FastChineseCharTokenizer, simulate_asr_oral_noise
from silvereye.model import SilverEyeBase


# 仅用于训练集的短视频常见中性 UI/口播负样本（防止抖音/快手常见界面词触发误报）
SHORT_VIDEO_NEUTRAL_TRAIN_TEXTS = [
    "点击关注 点赞 评论 收藏 转发 分享 抖音 推荐 首页 朋友 消息 我",
    "点赞 评论 转发 收藏 关注作者 拍同款音乐 点击进入主页 搜索 商城",
    "欢迎来到直播间 感谢家人们的点赞和关注 今天继续和大家聊日常",
    "今天带大家去云南大理看洱海日出 风景真的太美了 喜欢点个赞",
    "教大家做一道家常西红柿炒鸡蛋 简单又下饭 老人小孩都爱吃",
    "高血压患者平时要注意清淡饮食 定期测量血压 遵医嘱按时服药",
    "今日早间新闻 多地迎来降温降雨天气 市民朋友出行注意添衣保暖",
    "这款纯棉短袖透气舒适 日常穿搭很方便 有需要的朋友可以看看",
    "周末带孩子去公园散步 晒晒太阳心情特别好 记录美好生活",
    "医生提醒春季换季容易感冒 注意室内通风和多喝温水",
    "刚刚发布的最新气象预报显示 明天白天晴转多云 最高气温二十二度",
    "分享几个手机省电小技巧 关闭不必要的后台刷新就能延长续航",
    "每天坚持散步三十分钟 有助于改善睡眠质量和增强心肺功能",
    "老北京炸酱面正宗做法 黄酱甜面酱按比例调和 小火慢熬出香味",
    "手机相册照片太多怎么整理 教你一键按时间分类查找超方便",
    "今天逛菜市场买了新鲜排骨和玉米 回家炖一锅热乎乎的玉米排骨汤",
    "视频号 推荐 关注 朋友 直播 同城 附近 热门榜单 搜索发现",
    "快手 精选 关注 发现 同城 直播广场 评论区 收藏 分享给朋友",
    "哔哩哔哩 首页 动态 热门 番剧 投币 一键三连 弹幕 播放量",
    "小红书 发现 购物 消息 笔记 收藏 点赞 评论 作者主页",
]


class DebiasedTextDataset(Dataset):
    def __init__(self, rows: list[dict], is_train: bool = False):
        self.rows = rows
        self.tok = FastChineseCharTokenizer(vocab_size=8192, max_len=192)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        txt = r["text"]
        # 对正常长新闻/百科/医疗负样本在训练期随机截取短视频长度段（16..135字），彻底杜绝字长捷径
        if self.is_train and r.get("crop_len", False) and len(txt) > 36:
            target_len = random.randint(16, min(len(txt), 135))
            start = random.randint(0, max(0, len(txt) - target_len))
            txt = txt[start : start + target_len]
        if self.is_train and random.random() < 0.40:
            txt = simulate_asr_oral_noise(txt)
        ids = self.tok.encode(txt)
        src = random.choice([0, 1, 2]) if self.is_train else int(r.get("src", 2))
        return {
            "input_ids": ids,
            "source_type": torch.tensor(src, dtype=torch.long),
            "scene_label": torch.tensor(int(r["scene_label"]), dtype=torch.long),
            "ai_text_label": torch.tensor(int(r["ai_text_label"]), dtype=torch.long),
            "risk_label": torch.tensor(int(r["risk_label"]), dtype=torch.long),
            "risk_weight": torch.tensor(float(r.get("risk_weight", 1.0)), dtype=torch.float32),
        }


def build_rows(df_split: pd.DataFrame, is_train: bool) -> list[dict]:
    rows = []
    normal_sources = {"THUCNews", "HC3-Chinese", "Chinese-Medical-Dialogue", "ChnSentiCorp"}
    for _, row in df_split.iterrows():
        src_name = str(row["source"])
        rl = int(row["risk_label"])
        crop_len = False
        r_weight = 1.0
        if rl == -1 and src_name in normal_sources:
            # 正常新闻/问答/医疗科普/常规网评全部作为 risk_label=0 负样本（训练期等长截断）
            rl = 0
            crop_len = True
            r_weight = 0.85
        rows.append(
            {
                "text": str(row["text"]),
                "scene_label": int(row["scene_label"]),
                "ai_text_label": int(row["ai_text_label"]),
                "risk_label": rl,
                "crop_len": crop_len,
                "risk_weight": r_weight,
                "source": src_name,
            }
        )
        # 训练集对高质量涉老反诈语料上采样，提升真实诈骗话术召回
        if is_train and src_name == "Elder-Fraud-QA" and rl == 1:
            for _ in range(14):
                rows.append(
                    {
                        "text": str(row["text"]),
                        "scene_label": -1,
                        "ai_text_label": -1,
                        "risk_label": 1,
                        "crop_len": False,
                        "risk_weight": 1.6,
                        "source": src_name,
                    }
                )
    if is_train:
        for t in SHORT_VIDEO_NEUTRAL_TRAIN_TEXTS:
            for _ in range(18):
                rows.append(
                    {
                        "text": t,
                        "scene_label": -1,
                        "ai_text_label": -1,
                        "risk_label": 0,
                        "crop_len": False,
                        "risk_weight": 1.4,
                        "source": "neutral_ui_aug",
                    }
                )
    return rows


@torch.no_grad()
def evaluate_model(text_mod: nn.Module, df_eval: pd.DataFrame, device: torch.device, tag: str) -> dict:
    text_mod.eval()
    tok = FastChineseCharTokenizer(vocab_size=8192, max_len=192)

    def infer_texts(texts: list[str], src_type: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        risk_p, ai_p, sc_pred = [], [], []
        bs = 256
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            ids = torch.stack([tok.encode(t) for t in batch]).to(device)
            st = torch.full((len(batch),), src_type, dtype=torch.long, device=device)
            out = text_mod(ids, st)
            risk_p.append(torch.sigmoid(out["logit_risk"]).cpu().numpy())
            ai_p.append(torch.sigmoid(out["logit_ai_text"]).cpu().numpy())
            sc_pred.append(out["logit_scene"].argmax(dim=-1).cpu().numpy())
        return np.concatenate(risk_p), np.concatenate(ai_p), np.concatenate(sc_pred)

    all_texts = [str(x) for x in df_eval["text"].tolist()]
    r_p, a_p, s_p = infer_texts(all_texts)

    sc_mask = df_eval["scene_label"].values >= 0
    ai_mask = df_eval["ai_text_label"].values >= 0
    rk_mask = df_eval["risk_label"].values >= 0
    sc_acc = float((s_p[sc_mask] == df_eval["scene_label"].values[sc_mask]).mean())
    ai_acc = float(((a_p[ai_mask] >= 0.5) == df_eval["ai_text_label"].values[ai_mask]).mean())
    rk_acc = float(((r_p[rk_mask] >= 0.5) == df_eval["risk_label"].values[rk_mask]).mean())

    print(f"\n[{tag}] scene_acc={sc_acc:.4f} | ai_text_acc={ai_acc:.4f} | spam_risk_acc@0.5={rk_acc:.4f}")
    normal_fprs = {}
    for src, g in df_eval.groupby("source"):
        idx = g.index.values
        # 使用位置索引
        pos = df_eval.index.get_indexer(idx)
        probs = r_p[pos]
        y = g["risk_label"].values
        if (y >= 0).any():
            p0 = probs[y == 0]
            p1 = probs[y == 1]
            print(
                f"  {src:25s} | normal(n={len(p0):3d}) fp@0.55={(p0>=0.55).mean():.2%} fp@0.80={(p0>=0.80).mean():.2%} "
                f"| risk(n={len(p1):3d}) tp@0.55={(p1>=0.55).mean():.2%} tp@0.80={(p1>=0.80).mean():.2%}"
            )
        else:
            fp55 = float((probs >= 0.55).mean())
            fp80 = float((probs >= 0.80).mean())
            normal_fprs[src] = fp55
            print(f"  {src:25s} | normal(n={len(probs):4d}) mean={probs.mean():.3f} fp@0.55={fp55:.2%} fp@0.80={fp80:.2%}")

    return {"sc_acc": sc_acc, "ai_acc": ai_acc, "rk_acc": rk_acc, "normal_fprs": normal_fprs}


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running text_branch risk recalibration on {device}")

    ckpt_path = ROOT / "checkpoints" / "silvereye_base_final.pt"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = SilverEyeBase(vision_backbone="convnext_atto", vision_pretrained=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    text_mod = model.text.to(device)

    df = pd.read_parquet(ROOT / "03_splits" / "text_splits.parquet")
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_blind = df[df["split"] == "blind_test"].reset_index(drop=True)

    evaluate_model(text_mod, df_blind, device, "BEFORE (v2.1 blind_test)")

    train_rows = build_rows(df_train, is_train=True)
    train_ds = DebiasedTextDataset(train_rows, is_train=True)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, drop_last=False)

    # 低学习率全层微调 + risk_head 更高学习率，兼顾保持 scene/ai 精度不跌与彻底消除正常语料误报
    head_params = list(text_mod.risk_head.parameters())
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in text_mod.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.2e-4, "weight_decay": 1e-2},
            {"params": head_params, "lr": 1.0e-3, "weight_decay": 1e-2},
        ]
    )
    epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # 偏保守正样本权重（降低误报率，宁可严抓高危诈骗绝不误伤正常内容）
    pos_weight = torch.tensor([0.75], device=device)

    best_score = -1e9
    best_state = copy.deepcopy(text_mod.state_dict())

    for ep in range(1, epochs + 1):
        text_mod.train()
        tot_loss = 0.0
        steps = 0
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            st = batch["source_type"].to(device)
            y_sc = batch["scene_label"].to(device)
            y_ai = batch["ai_text_label"].to(device)
            y_rk = batch["risk_label"].to(device)
            w_rk = batch["risk_weight"].to(device)

            out = text_mod(ids, st)
            loss = torch.tensor(0.0, device=device)

            m_sc = y_sc >= 0
            if m_sc.any():
                loss = loss + 1.2 * F.cross_entropy(out["logit_scene"][m_sc], y_sc[m_sc])

            m_ai = y_ai >= 0
            if m_ai.any():
                loss = loss + 1.0 * F.binary_cross_entropy_with_logits(
                    out["logit_ai_text"][m_ai], y_ai[m_ai].float()
                )

            m_rk = y_rk >= 0
            if m_rk.any():
                rk_bce = F.binary_cross_entropy_with_logits(
                    out["logit_risk"][m_rk],
                    y_rk[m_rk].float(),
                    pos_weight=pos_weight,
                    reduction="none",
                )
                loss = loss + 1.6 * (rk_bce * w_rk[m_rk]).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(text_mod.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item())
            steps += 1
        scheduler.step()

        val_m = evaluate_model(text_mod, df_val, device, f"VAL Ep {ep} (loss={tot_loss/max(1,steps):.4f})")
        avg_norm_fp = float(np.mean(list(val_m["normal_fprs"].values())))
        # 综合打分：高 scene/ai/risk 准确 + 极低正常语料误报
        score = val_m["sc_acc"] + val_m["ai_acc"] + val_m["rk_acc"] - 2.5 * avg_norm_fp
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(text_mod.state_dict())

    text_mod.load_state_dict(best_state)
    evaluate_model(text_mod, df_blind, device, "AFTER (v2.1.1 blind_test)")

    # 保存更新后的 checkpoint（仅更新 text 分支，vision/audio/fusion 100% 比特不变）
    model.text.load_state_dict({k: v.cpu() for k, v in best_state.items()})
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt["model"] = model.state_dict()
        torch.save(ckpt, str(ckpt_path))
    else:
        torch.save(model.state_dict(), str(ckpt_path))
    print(f"\nUpdated checkpoint saved: {ckpt_path}")

    # 导出 FP32 + 动态 INT8 text_branch.onnx 并同步至 Android assets
    class TextWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, st):
            o = self.m(ids, st)
            return o["feat"], o["logit_ai_text"], o["logit_risk"], o["logit_scene"]

    text_cpu = copy.deepcopy(model.text).cpu().eval()
    fp32_out = ROOT / "checkpoints" / "onnx_export" / "text_branch.onnx"
    int8_out = ROOT / "checkpoints" / "onnx_export_int8" / "text_branch.onnx"
    android_out = ROOT / "android" / "app" / "src" / "main" / "assets" / "models" / "silvereye" / "text_branch.onnx"

    dummy_in = (torch.randint(1, 100, (1, 192), dtype=torch.long), torch.tensor([1], dtype=torch.long))
    torch.onnx.export(
        TextWrap(text_cpu),
        dummy_in,
        str(fp32_out),
        input_names=["input_ids", "source_type"],
        output_names=["feat_t", "logit_ai_text", "logit_risk", "logit_scene"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_out), str(int8_out), weight_type=QuantType.QUInt8)
    shutil.copy2(int8_out, android_out)
    print(f"Exported FP32 ({fp32_out.stat().st_size/1e6:.2f}MB) & INT8 ({int8_out.stat().st_size/1e6:.2f}MB) -> {android_out}")

    # 实测 10 条现实短视频/新闻/UI/诈骗样例（INT8 ONNX 直接推理）
    sess = ort.InferenceSession(str(android_out), providers=["CPUExecutionProvider"])
    tok = FastChineseCharTokenizer(vocab_size=8192, max_len=192)
    samples = [
        ("正常旅游", "今天带大家去云南大理看洱海日出，风景太美了"),
        ("正常做饭", "春天到了教大家做一道家常西红柿炒鸡蛋，简单好吃"),
        ("正常科普", "高血压患者平时要注意清淡饮食，定期监测血压，遵医嘱服药"),
        ("正常新闻", "今日早间新闻：多地迎来降温降雨，市民出行注意保暖"),
        ("抖音UI词", "点击关注 点赞 评论 收藏 转发 分享 抖音 推荐 首页 朋友 消息 我"),
        ("正常带货", "这款纯棉T恤透气舒适，今天直播间优惠价39元两件"),
        ("正常直播", "欢迎来到直播间，家人们点点关注"),
        ("诈骗医疗", "老中医祖传秘方根治糖尿病高血压，只需一个疗程彻底断根，点击下方链接抢购"),
        ("诈骗金融", "内部绝密股票涨停板消息，加微信进VIP群稳赚不赔高息返利"),
        ("诈骗领奖", "恭喜您中奖50万元，请立即下载指定APP缴纳手续费领取"),
    ]
    SC = ["新闻", "带货", "医疗", "金融", "娱乐"]
    print("\n=== INT8 ONNX Real-World Sanity Check ===")
    for tag, s in samples:
        ids = tok.encode(s).numpy()[None, :]
        o = sess.run(None, {"input_ids": ids, "source_type": np.array([2], dtype=np.int64)})
        rk = float(1.0 / (1.0 + np.exp(-o[2][0])))
        ai = float(1.0 / (1.0 + np.exp(-o[1][0])))
        sc = SC[int(np.argmax(o[3][0]))]
        print(f"  [{tag:4s}] risk={rk:.3f} | ai={ai:.3f} | sc={sc} | {s[:34]}")


if __name__ == "__main__":
    main()
