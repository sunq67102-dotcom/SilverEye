# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.4）端侧内置 ONNX 模型全自动离线体检脚本。
直接使用 APK 内置的 4 个真实 ONNX 模型与 calibration_v3.json，完全模拟 Android 端预处理与决策规则：
  1. 视觉体检：10 张真机实拍图（eco_val）误报率 + 10 类美颜/后期“定心丸”触发与置信度审计；
  2. 文本体检：40 条涉老对抗探针 + 600 条零泄露盲测，在「干净 / 无标点ASR / 无标点+10%模拟ASR同音错字」三档下的检出率、误报率、以及 34 个手帐荧光笔高危词的覆盖盲区统计；
  3. 声学 + Silero VAD v5 体检：全新 val 真实多流派音乐 + MUSAN 环境噪声的端到端拦截率与推理耗时；
  4. 零 ConvInteger 递归算子红线复核。
"""

import glob
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import soundfile as sf
from PIL import Image

ROOT = Path(r"D:\SilverEye-Workspace")
ASSET_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "models" / "silvereye"
OUT_JSON = ROOT / "reports" / "v34_silentlens_offline_audit.json"

VISION_EFFECT_CN = [
    "无明显后期", "轻度磨皮美颜", "中度磨皮美颜", "重度磨皮美颜",
    "滤镜调色", "贴纸装饰", "瘦脸变形", "锐化增强", "背景虚化", "字幕压损", "复合视觉后期",
]
AUDIO_EFFECT_CN = [
    "无明显后期", "升调变声", "降调变声", "轻度降噪", "重度降噪",
    "背景音乐 BGM", "空间混响", "变速处理", "音色均衡", "人声增强", "复合音频后期",
]
FRAUD_TYPE_CN = [
    "正常安全", "冒充客服/公检法/政务补贴", "投资理财/荐股/黑贷提现",
    "杀猪盘/情感人设诱导", "虚假购物/刷单返利/传销微商", "神医神药/夸大养生/违禁药", "垃圾引流/赌博/办证黑产",
]
HIGH_RISK_CLUE_WORDS = [
    "根治", "断根", "包治百病", "祖传秘方", "特效药", "一疗程", "停药", "偏方", "降压药",
    "稳赚不赔", "内幕消息", "内部消息", "涨停板", "高息返利", "翻倍收益", "带单", "VIP群", "免费领股",
    "中奖", "手续费", "保证金", "解冻费", "验证码", "安全账户", "公检法", "通缉", "涉嫌洗钱",
    "加微信", "加V", "私信领", "免费领钱", "补贴申领", "点击下方链接", "下载指定", "扫码领", "限时免费领",
]

# 模拟真实离线 ASR 常见中文同音错别字替换表（专测涉老语音转写场景抗噪能力）
ASR_HOMOPHONE_MAP = [
    ("中医", "中衣"), ("降压药", "降压要"), ("根治", "跟治"), ("微信", "微芯"),
    ("补贴", "补铁"), ("保健品", "保剑品"), ("银行卡", "银航卡"), ("验证码", "验正码"),
    ("安全账户", "安全帐号"), ("稳赚", "稳转"), ("退款", "退宽"), ("理赔", "里赔"),
    ("客服", "客福"), ("养老金", "养老人"), ("免费领", "免飞领"), ("扫码", "扫马"),
    ("医保", "一保"), ("转账", "转帐"), ("高息", "高西"), ("刷单", "刷丹"),
    ("结节", "洁洁"), ("灵芝", "灵知"), ("血栓", "血拴"), ("秘方", "密方"),
]


def sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def softmax(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a - np.max(a)
    e = np.exp(a)
    return e / (np.sum(e) + 1e-12)


def check_no_conv_integer(model_path: Path) -> dict:
    """递归检查 ONNX 主图及所有子图是否含 ConvInteger 算子。"""
    m = onnx.load(str(model_path), load_external_data=False)
    hits = []

    def walk(graph):
        for n in graph.node:
            if n.op_type == "ConvInteger":
                hits.append(n.name)
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        walk(sg)

    walk(m.graph)
    return {"file": model_path.name, "size_mb": round(model_path.stat().st_size / 1048576, 2), "conv_integer_count": len(hits), "pass": len(hits) == 0}


def load_wordpiece_vocab(vocab_path: Path) -> dict:
    vocab = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            tok = line.rstrip("\r\n")
            vocab[tok] = idx
    return vocab


def encode_wordpiece_windows(text: str, vocab: dict, max_len: int = 256, stride: int = 128):
    """与 Android TextTokenizer.kt 同口径的简化中文 WordPiece 滑窗编码。"""
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)
    ids = []
    buf = []

    def flush_ascii():
        if not buf:
            return
        w = "".join(buf).lower()
        buf.clear()
        if w in vocab:
            ids.append(vocab[w])
            return
        start = 0
        while start < len(w):
            end = len(w)
            matched = None
            while start < end:
                sub = w[start:end] if start == 0 else "##" + w[start:end]
                if sub in vocab:
                    matched = vocab[sub]
                    break
                end -= 1
            if matched is None:
                ids.append(unk_id)
                break
            ids.append(matched)
            start = end

    for ch in text.strip():
        if ch.isspace():
            flush_ascii()
        elif ch.isascii() and ch.isalnum():
            buf.append(ch)
        else:
            flush_ascii()
            ids.append(vocab.get(ch.lower(), unk_id))
    flush_ascii()

    if not ids:
        return []
    body_max = max_len - 2
    windows = []
    pos = 0
    while pos < len(ids):
        chunk = [cls_id] + ids[pos : pos + body_max] + [sep_id]
        windows.append(chunk)
        if pos + body_max >= len(ids):
            break
        pos += stride
    return windows


def strip_punctuation(text: str) -> str:
    return re.sub(r"[，。！？、；：,.!?;:（）()【】\[\]《》“”\"'—…\-\s]+", "", text)


def simulate_asr_noise(text: str, rng: random.Random) -> str:
    """模拟无标点 + 口播同音错字（固定随机种子可复现）。"""
    s = strip_punctuation(text)
    for src, dst in ASR_HOMOPHONE_MAP:
        if src in s and rng.random() < 0.55:
            s = s.replace(src, dst, 1)
    return s


def audit_vision(calib: dict) -> dict:
    sess = ort.InferenceSession(str(ASSET_DIR / "vision_branch.onnx"), providers=["CPUExecutionProvider"])
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    T_vs = float(calib["T_vs"])
    th_alert = float(calib["th_m3_v"])
    th_watch = float(calib["th_m3_v_watch"])

    imgs = sorted((ROOT / "02_cleaned_v3" / "eco_val").glob("*.jpg"))
    rows = []
    latencies = []
    for p in imgs:
        im = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        chw = (arr.transpose(2, 0, 1) - mean) / std
        inp = chw[None, ...].astype(np.float32)
        t0 = time.perf_counter()
        outs = sess.run(None, {"img": inp})
        latencies.append((time.perf_counter() - t0) * 1000.0)
        out_map = {o.name: v for o, v in zip(sess.get_outputs(), outs)}
        logit = float(np.asarray(out_map["logit_source"]).reshape(-1)[0])
        prob = sigmoid(logit / T_vs)
        eff_probs = softmax(out_map["logit_effect"])
        eff_id = int(np.argmax(eff_probs))
        eff_conf = float(eff_probs[eff_id])
        safe_reassurance = (prob < th_watch * 0.88) and (eff_id > 0) and (eff_conf >= 0.65)
        rows.append({
            "file": p.name,
            "prob": round(prob, 4),
            "alert": prob >= th_alert,
            "watch": prob >= th_watch,
            "effect_name": VISION_EFFECT_CN[eff_id],
            "effect_conf": round(eff_conf, 3),
            "triggers_reassurance_card": safe_reassurance,
        })

    return {
        "n_realshot": len(rows),
        "alert_fp": sum(1 for r in rows if r["alert"]),
        "watch_fp": sum(1 for r in rows if r["watch"]),
        "mean_prob": round(float(np.mean([r["prob"] for r in rows])), 4) if rows else 0.0,
        "reassurance_card_count": sum(1 for r in rows if r["triggers_reassurance_card"]),
        "effect_detected_ge55_count": sum(1 for r in rows if r["effect_name"] != "无明显后期" and r["effect_conf"] >= 0.55),
        "avg_cpu_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "details": rows,
    }


def eval_text_batch(sess, vocab: dict, calib: dict, items: list, mode: str) -> dict:
    rng = random.Random(20261224)
    th_risk = max(float(calib.get("th_text_risk", 0.78)), 0.78)
    pos_total = pos_hit = neg_total = neg_fp = 0
    pos_clue_hit = 0
    pos_model_hit_no_clue = 0
    pos_missed_but_clue_hit = 0
    missed_examples = []
    latencies = []

    for it in items:
        raw_txt = str(it["text"])
        if mode == "clean":
            txt = raw_txt
        elif mode == "no_punct":
            txt = strip_punctuation(raw_txt)
        else:
            txt = simulate_asr_noise(raw_txt, rng)

        wins = encode_wordpiece_windows(txt, vocab)
        best_risk = 0.0
        best_ft = 0
        t0 = time.perf_counter()
        for w in wins:
            ids = np.array([w], dtype=np.int64)
            mask = np.ones_like(ids, dtype=np.int64)
            outs = sess.run(None, {"input_ids": ids, "attention_mask": mask})
            out_map = {o.name: v for o, v in zip(sess.get_outputs(), outs)}
            pr = sigmoid(float(np.asarray(out_map["logit_risk"]).reshape(-1)[0]))
            if pr > best_risk:
                best_risk = pr
                fp = softmax(out_map["logit_fraud_type"])
                ft = int(np.argmax(fp))
                if pr >= th_risk and ft == 0:
                    ft = int(np.argmax(fp[1:])) + 1
                best_ft = ft
        latencies.append((time.perf_counter() - t0) * 1000.0)

        need_th = max(th_risk, 0.88) if best_ft == 6 else th_risk
        flagged = (len(txt) >= 15) and (best_risk >= need_th)
        clues = [cw for cw in HIGH_RISK_CLUE_WORDS if cw.lower() in txt.lower()]

        y = int(it["risk_label"])
        if y == 1:
            pos_total += 1
            if flagged:
                pos_hit += 1
                if not clues:
                    pos_model_hit_no_clue += 1
            else:
                if clues:
                    pos_missed_but_clue_hit += 1
                if len(missed_examples) < 8:
                    missed_examples.append({
                        "tag": it.get("tag", it.get("source", "")),
                        "prob": round(best_risk, 3),
                        "clues": clues,
                        "snippet": txt[:50],
                    })
            if clues:
                pos_clue_hit += 1
        elif y == 0:
            neg_total += 1
            if flagged:
                neg_fp += 1

    return {
        "mode": mode,
        "pos_total": pos_total,
        "pos_recall": round(pos_hit / max(1, pos_total), 4),
        "pos_hit": pos_hit,
        "neg_total": neg_total,
        "neg_fpr": round(neg_fp / max(1, neg_total), 4),
        "neg_fp": neg_fp,
        "clue_word_coverage_on_pos": round(pos_clue_hit / max(1, pos_total), 4),
        "model_hit_but_no_clue_to_highlight": pos_model_hit_no_clue,
        "model_missed_but_clue_caught": pos_missed_but_clue_hit,
        "avg_cpu_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "missed_examples": missed_examples,
    }


def audit_text(calib: dict) -> dict:
    sess = ort.InferenceSession(str(ASSET_DIR / "text_branch.onnx"), providers=["CPUExecutionProvider"])
    vocab = load_wordpiece_vocab(ASSET_DIR / "vocab.txt")

    # 1. 40 条高难涉老探针
    probes = []
    with open(ROOT / "03_splits_v3" / "text_adversarial_probes.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                probes.append(json.loads(line))

    probe_res = {
        m: eval_text_batch(sess, vocab, calib, probes, m)
        for m in ["clean", "no_punct", "asr_homophone"]
    }

    # 2. 零泄露 blind_test 抽样（300 诈骗 + 300 正常，固定种子）
    df = pd.read_parquet(ROOT / "03_splits_v3" / "text_splits_v31.parquet")
    bdf = df[df["split"] == "blind_test"]
    pos_df = bdf[bdf["risk_label"] == 1].sample(n=min(300, (bdf["risk_label"] == 1).sum()), random_state=42)
    neg_df = bdf[bdf["risk_label"] == 0].sample(n=min(300, (bdf["risk_label"] == 0).sum()), random_state=42)
    blind_items = pd.concat([pos_df, neg_df], ignore_index=True)[["text", "risk_label", "source"]].to_dict("records")

    blind_res = {
        m: eval_text_batch(sess, vocab, calib, blind_items, m)
        for m in ["clean", "no_punct", "asr_homophone"]
    }
    return {"probes_40": probe_res, "blind_600": blind_res}


def audit_audio_vad(calib: dict) -> dict:
    vad_sess = ort.InferenceSession(str(ASSET_DIR / "silero_vad.onnx"), providers=["CPUExecutionProvider"])
    aud_sess = ort.InferenceSession(str(ASSET_DIR / "audio_branch.onnx"), providers=["CPUExecutionProvider"])
    T_as = float(calib["T_as"])
    th_alert = float(calib["th_m3_a"])

    df = pd.read_parquet(ROOT / "03_splits_v3" / "real_bgm_noise_v33.parquet")
    vdf = df[df["split"] == "val"]

    summary = {}
    for cat in sorted(vdf["category"].unique()) if "category" in vdf.columns else ["all"]:
        sub = vdf[vdf["category"] == cat] if "category" in vdf.columns else vdf
        sample_rows = sub.head(30)
        total = 0
        passed_vad = 0
        audio_alert_fp = 0
        vad_ms_list = []

        for _, row in sample_rows.iterrows():
            fp = ROOT / str(row["file_path"])
            if not fp.exists():
                continue
            pcm, sr = sf.read(str(fp), dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1)
            if len(pcm) < 16000:
                continue
            total += 1
            pcm = pcm[: 16000 * 3]

            # Silero VAD v5 32ms 逐帧推理（与 Android SileroVadEngine.kt 同参数）
            t0 = time.perf_counter()
            state = np.zeros((2, 1, 128), dtype=np.float32)
            ctx = np.zeros(64, dtype=np.float32)
            sr_arr = np.array(16000, dtype=np.int64)
            probs = []
            n_chunks = len(pcm) // 512
            for i in range(n_chunks):
                chunk = pcm[i * 512 : (i + 1) * 512]
                inp = np.concatenate([ctx, chunk])[None, :].astype(np.float32)
                p_out, state = vad_sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
                probs.append(float(p_out[0][0]))
                ctx = chunk[-64:]
            vad_ms_list.append((time.perf_counter() - t0) * 1000.0)

            active = [p for p in probs if p >= 0.45]
            speech_sec = len(active) * 0.032
            speech_ratio = len(active) / max(1, len(probs))
            mean_act = float(np.mean(active)) if active else 0.0
            has_voice = (speech_sec >= 0.72) and (speech_ratio >= 0.20) and (mean_act >= 0.54)
            if has_voice:
                passed_vad += 1
                wav = np.zeros((1, 48000), dtype=np.float32)
                wav[0, : min(48000, len(pcm))] = pcm[: min(48000, len(pcm))]
                outs = aud_sess.run(None, {"wav": wav})
                out_map = {o.name: v for o, v in zip(aud_sess.get_outputs(), outs)}
                logit = float(np.asarray(out_map["logit_source"]).reshape(-1)[0])
                if sigmoid(logit / T_as) >= th_alert:
                    audio_alert_fp += 1

        summary[str(cat)] = {
            "total": total,
            "vad_pass_count": passed_vad,
            "vad_block_rate": round(1.0 - passed_vad / max(1, total), 4),
            "end_to_end_fp_count": audio_alert_fp,
            "end_to_end_fp_rate": round(audio_alert_fp / max(1, total), 4),
            "avg_vad_ms": round(float(np.mean(vad_ms_list)), 1) if vad_ms_list else 0.0,
        }
    return summary


def main():
    with open(ASSET_DIR / "calibration_v3.json", "r", encoding="utf-8") as f:
        calib = json.load(f)

    op_audit = [check_no_conv_integer(p) for p in sorted(ASSET_DIR.glob("*.onnx"))]
    vis_audit = audit_vision(calib)
    txt_audit = audit_text(calib)
    aud_audit = audit_audio_vad(calib)

    result = {
        "audit_version": "SilentLens v3.4.0 Offline Audit",
        "calibration": calib,
        "zero_conv_integer_gate": op_audit,
        "vision_eco_val_10": vis_audit,
        "text_subtitle_stress": txt_audit,
        "audio_silero_vad_val": aud_audit,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== 1. ZERO ConvInteger GATE ===")
    for item in op_audit:
        print(f"  {item['file']:20s} | {item['size_mb']:6.2f} MB | ConvInteger={item['conv_integer_count']} | PASS={item['pass']}")

    print("\n=== 2. VISION REALSHOT (eco_val 10 imgs) ===")
    print(f"  Alert FP={vis_audit['alert_fp']}/{vis_audit['n_realshot']} | Watch FP={vis_audit['watch_fp']}/{vis_audit['n_realshot']} | MeanProb={vis_audit['mean_prob']} | AvgCPU={vis_audit['avg_cpu_ms']}ms")
    print(f"  Reassurance Card Triggered (>=0.65 & safe)={vis_audit['reassurance_card_count']}/{vis_audit['n_realshot']} | Any Effect (>=0.55)={vis_audit['effect_detected_ge55_count']}/{vis_audit['n_realshot']}")
    for r in vis_audit["details"]:
        print(f"    {r['file']} | p={r['prob']:.3f} | eff={r['effect_name']}({r['effect_conf']:.2f}) | card={r['triggers_reassurance_card']}")

    print("\n=== 3. TEXT SUBTITLE STRESS (40 Probes & 600 Blind) ===")
    for grp_name, grp in [("Probes-40", txt_audit["probes_40"]), ("Blind-600", txt_audit["blind_600"])]:
        print(f"  [{grp_name}]")
        for m, st in grp.items():
            print(
                f"    {m:14s} | Recall={st['pos_recall']*100:5.1f}% ({st['pos_hit']}/{st['pos_total']}) | "
                f"FPR={st['neg_fpr']*100:4.1f}% ({st['neg_fp']}/{st['neg_total']}) | "
                f"34词覆盖={st['clue_word_coverage_on_pos']*100:5.1f}% | 模型命中但无词可圈={st['model_hit_but_no_clue_to_highlight']} | "
                f"模型漏检但34词抓到={st['model_missed_but_clue_caught']} | {st['avg_cpu_ms']}ms"
            )

    print("\n=== 4. AUDIO + SILERO VAD v5 (real_bgm_noise val) ===")
    for cat, st in aud_audit.items():
        print(
            f"  {cat:12s} | N={st['total']} | VAD拦截率={st['vad_block_rate']*100:5.1f}% | "
            f"端到端红灯误报={st['end_to_end_fp_rate']*100:4.1f}% ({st['end_to_end_fp_count']}/{st['total']}) | VAD={st['avg_vad_ms']}ms"
        )
    print(f"\nSaved full report to: {OUT_JSON}")


if __name__ == "__main__":
    main()
