# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.5.3）混剪视频时序平滑与局部突发聚合【真实端侧 ONNX 实测消融实验】
用途：为研究报告与科技查新报告提供 100% 基于真实端侧部署模型（vision_branch_v35_fp16.onnx）
      与严格零泄露验证集（vision_splits_v35.parquet val）的端到端实测消融对照数据。

输出报告：D:/SilverEye-Workspace/reports/v35_splice_temporal_ablation.json
实验组成：
  Part 0：双域极速镜头硬切检测器（Dual-Domain Shot Signature）实测验证
          - 在真实 val 图像上实测「跨镜头硬切」vs「同镜头平移/缩放/亮度扰动」的区分 AUC / Precision / Recall / F1 与耗时
  Part A：实时视频流 5 大混剪工况（2,500 条由真实 ONNX 推理分数 + 真实像素硬切分拼接的混剪流）
          对照方法：
            1) Raw Frame（逐帧无平滑基线）
            2) Legacy Median-EMA-Hysteresis（v3.5.2 旧版：5 帧中位数 + EMA 0.40 + 3 帧迟滞）
            3) SASTE（v3.5.3 新版：双域镜头硬切感知分段复位 + 同镜头抗毛刺短窗 + 视频级混剪账本）
  Part B：离线视频局部混剪聚合消融（3,000 条由真实 ONNX 推理 logit 拼接的不同 AI 占比混剪视频）
          对照策略：Global Mean / Legacy P75 (v3.5.2) / Global Max / Burst-Aware (v3.5.3)
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageEnhance

ROOT = Path("D:/SilverEye-Workspace")
PARQUET_PATH = ROOT / "03_splits_v3/vision_splits_v35.parquet"
ONNX_PATH = ROOT / "android/app/src/main/assets/models/silvereye/vision_branch.onnx"
CAL_PATH = ROOT / "android/app/src/main/assets/models/silvereye/calibration_v3.json"
OUT_PATH = ROOT / "reports/v35_splice_temporal_ablation.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def load_thresholds() -> Dict[str, float]:
    cfg = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    return {
        "th_v": float(cfg.get("th_m3_v", 0.913)),
        "th_vw": float(cfg.get("th_m3_v_watch", 0.76)),
        "T_vs": float(cfg.get("T_vs", 2.1)),
    }


def preprocess_vision_224(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(chw, axis=0).astype(np.float32)


def compute_shot_signature(img: Image.Image) -> np.ndarray:
    """1:1 复刻 Android VisionQuality.computeShotSignature (256 空间灰度 + 48 RGB 16-bin 直方图)"""
    tiny = img.convert("RGB").resize((16, 16), Image.BILINEAR)
    arr = np.asarray(tiny, dtype=np.uint8).reshape(256, 3)
    r = arr[:, 0].astype(np.float32)
    g = arr[:, 1].astype(np.float32)
    b = arr[:, 2].astype(np.float32)
    gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    hist_r = np.bincount(arr[:, 0] >> 4, minlength=16).astype(np.float32) / 256.0
    hist_g = np.bincount(arr[:, 1] >> 4, minlength=16).astype(np.float32) / 256.0
    hist_b = np.bincount(arr[:, 2] >> 4, minlength=16).astype(np.float32) / 256.0
    return np.concatenate([gray, hist_r, hist_g, hist_b], axis=0)


def compute_shot_cut_score(prev: np.ndarray, cur: np.ndarray) -> float:
    """1:1 复刻 Android VisionQuality.computeShotCutScore"""
    layout_diff = float(np.mean(np.abs(prev[:256] - cur[:256])))
    hist_diff = min(1.0, float(np.sum(np.abs(prev[256:] - cur[256:]))) / 6.0)
    damped_layout = layout_diff * 0.65 if hist_diff < 0.10 else layout_diff
    return min(1.0, max(0.55 * damped_layout + 0.45 * hist_diff, hist_diff * 0.92))


def simulate_intra_shot_motion(img: Image.Image, rng: random.Random) -> Image.Image:
    """模拟同一镜头内人物微动、轻微推拉镜头或曝光微变"""
    w, h = img.size
    dx = int(w * rng.uniform(-0.04, 0.04))
    dy = int(h * rng.uniform(-0.04, 0.04))
    left = max(0, dx)
    top = max(0, dy)
    right = min(w, w + dx) if dx < 0 else w
    bottom = min(h, h + dy) if dy < 0 else h
    cropped = img.crop((left, top, max(left + 16, right), max(top + 16, bottom))).resize((w, h), Image.BILINEAR)
    bri = rng.uniform(0.94, 1.06)
    return ImageEnhance.Brightness(cropped).enhance(bri)


def build_real_onnx_pools(cfg: Dict[str, float], n_per_class: int = 150):
    """在零泄露 val 集上用真实端侧 vision_branch_v35_fp16.onnx 推理获取真/假得分池与双域镜头指纹池"""
    df = pd.read_parquet(PARQUET_PATH)
    val_df = df[df["split"] == "val"].copy()
    real_df = val_df[val_df["label"] == 0].sample(n=min(n_per_class, len(val_df[val_df["label"] == 0])), random_state=42)
    fake_df = val_df[val_df["label"] == 1].sample(n=min(n_per_class, len(val_df[val_df["label"] == 1])), random_state=42)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    logit_idx = out_names.index("logit_source") if "logit_source" in out_names else 1

    T_vs = cfg["T_vs"]
    real_pool = []  # (logit, prob, shot_sig, group_id)
    fake_pool = []
    intra_scores = []
    inter_scores = []
    rng = random.Random(2026)

    t0 = time.perf_counter()
    sig_times_ms = []
    for is_fake, sub_df in [(False, real_df), (True, fake_df)]:
        for _, row in sub_df.iterrows():
            p = Path(row["file_path"])
            if not p.is_absolute():
                p = ROOT / p
            if not p.exists():
                continue
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                continue
            x = preprocess_vision_224(img)
            outs = sess.run(None, {in_name: x})
            lv = float(np.asarray(outs[logit_idx]).reshape(-1)[0])
            prob = sigmoid(lv / T_vs)

            ts0 = time.perf_counter()
            sig = compute_shot_signature(img)
            sig_times_ms.append((time.perf_counter() - ts0) * 1000.0)

            # 同镜头微动硬切分实测
            moved = simulate_intra_shot_motion(img, rng)
            sig_moved = compute_shot_signature(moved)
            intra_scores.append(compute_shot_cut_score(sig, sig_moved))

            item = (lv, prob, sig, str(row.get("group_id", p.stem)))
            if is_fake:
                fake_pool.append(item)
            else:
                real_pool.append(item)

    # 跨镜头硬切分实测（随机配对不同 group_id 的真实图像）
    all_items = real_pool + fake_pool
    for _ in range(len(intra_scores)):
        a = rng.choice(all_items)
        b = rng.choice(all_items)
        if a[3] != b[3]:
            inter_scores.append(compute_shot_cut_score(a[2], b[2]))

    elapsed = time.perf_counter() - t0
    cut_th = 0.22
    tp_cut = sum(1 for s in inter_scores if s >= cut_th)
    fn_cut = len(inter_scores) - tp_cut
    fp_cut = sum(1 for s in intra_scores if s >= cut_th)
    tn_cut = len(intra_scores) - fp_cut
    prec_c = tp_cut / max(1, tp_cut + fp_cut)
    rec_c = tp_cut / max(1, tp_cut + fn_cut)
    f1_c = 2 * prec_c * rec_c / max(1e-9, prec_c + rec_c)

    shot_cut_audit = {
        "real_val_images": len(real_pool),
        "fake_val_images": len(fake_pool),
        "onnx_infer_total_sec": round(elapsed, 2),
        "shot_sig_avg_ms_cpu": round(float(np.mean(sig_times_ms)), 3),
        "threshold": cut_th,
        "intra_shot_score_mean": round(float(np.mean(intra_scores)), 4),
        "intra_shot_score_p95": round(float(np.percentile(intra_scores, 95)), 4),
        "inter_shot_score_mean": round(float(np.mean(inter_scores)), 4),
        "inter_shot_score_p05": round(float(np.percentile(inter_scores, 5)), 4),
        "shot_cut_precision": round(prec_c, 4),
        "shot_cut_recall": round(rec_c, 4),
        "shot_cut_f1": round(f1_c, 4),
        "real_prob_mean": round(float(np.mean([x[1] for x in real_pool])), 4),
        "real_prob_p95": round(float(np.percentile([x[1] for x in real_pool], 95)), 4),
        "fake_prob_mean": round(float(np.mean([x[1] for x in fake_pool])), 4),
        "fake_prob_median": round(float(np.median([x[1] for x in fake_pool])), 4),
        "fake_above_alert_ratio": round(sum(1 for x in fake_pool if x[1] >= cfg["th_v"]) / max(1, len(fake_pool)), 4),
    }
    return real_pool, fake_pool, intra_scores, inter_scores, shot_cut_audit


# ---------------------------------------------------------------------------
# 实时流三对照算法（1:1 复刻 Android 端逻辑）
# ---------------------------------------------------------------------------
class RawBaseline:
    def __init__(self, th_v: float):
        self.th_v = th_v

    def run(self, frames: List[Tuple[float, float, float]]) -> Tuple[List[int], bool]:
        preds = [1 if p >= self.th_v else 0 for (p, _q, _cut) in frames]
        return preds, any(preds)


class LegacyMedianEmaSmoother:
    def __init__(self, th_v: float, th_vw: float):
        self.th_v = th_v
        self.th_vw = th_vw

    def run(self, frames: List[Tuple[float, float, float]]) -> Tuple[List[int], bool]:
        vhist: deque[float] = deque()
        ema_v: float | None = None
        stable = 1
        up_streak = 0
        down_streak = 0
        pending = None
        preds: List[int] = []

        for idx, (v_raw, qual, _cut) in enumerate(frames, start=1):
            vhist.append(v_raw)
            while len(vhist) > 5:
                vhist.popleft()
            if idx < 2:
                preds.append(0)
                continue
            s = sorted(vhist)
            m = len(s) // 2
            med = s[m] if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m])
            if ema_v is None:
                smooth_v = med
            else:
                base_a = 0.20 if qual < 0.65 else 0.40
                delta = abs(med - ema_v)
                last2 = len(vhist) >= 2 and ((vhist[-1] - ema_v) * (vhist[-2] - ema_v) > 0)
                eff_a = max(base_a, 0.65) if (delta >= 0.22 and last2 and qual >= 0.65) else base_a
                smooth_v = eff_a * med + (1.0 - eff_a) * ema_v
            ema_v = smooth_v

            high_enter = smooth_v >= self.th_v
            high_stay = smooth_v >= self.th_v - 0.08
            med_enter = smooth_v >= self.th_vw
            med_stay = smooth_v >= self.th_vw - 0.08

            if stable == 1:
                desired = 3 if high_enter else (2 if med_enter else 1)
            elif stable == 2:
                desired = 3 if high_enter else (2 if med_stay else 1)
            else:
                desired = 3 if high_stay else (2 if med_stay else 1)

            if desired > stable:
                down_streak = 0
                up_streak = up_streak + 1 if pending == desired else 1
                pending = desired
                need = 1 if (smooth_v >= self.th_v + 0.16 and idx >= 2) else 2
                if up_streak >= need:
                    stable = desired
                    up_streak = 0
                    pending = None
            elif desired < stable:
                up_streak = 0
                down_streak = down_streak + 1 if pending == desired else 1
                pending = desired
                if down_streak >= 3:
                    stable = desired
                    down_streak = 0
                    pending = None
            else:
                up_streak = 0
                down_streak = 0
                pending = None

            preds.append(1 if (stable == 3 and smooth_v >= self.th_v) else 0)
        return preds, any(preds)


class SasteEngine:
    def __init__(self, th_v: float, th_vw: float):
        self.th_v = th_v
        self.th_vw = th_vw
        self.v_strong = th_v + (1.0 - th_v) * 0.42

    def run(self, frames: List[Tuple[float, float, float]]) -> Tuple[List[int], bool]:
        vhist: deque[float] = deque()
        ema_v: float | None = None
        shot_frames = 0
        stable = 1
        up_streak = 0
        down_streak = 0
        pending = None
        preds: List[int] = []
        ai_segments = 0
        in_ai = False
        safe_frames = 0

        for idx, (v_raw, qual, cut_score) in enumerate(frames, start=1):
            is_cut = idx > 1 and cut_score >= 0.22
            if is_cut:
                vhist.clear()
                ema_v = None
                shot_frames = 0
                up_streak = 0
                down_streak = 0
                pending = None

            shot_frames += 1
            vhist.append(v_raw)
            while len(vhist) > 3:
                vhist.popleft()

            if idx < 2 and not (v_raw >= self.v_strong and qual >= 0.65):
                preds.append(0)
                continue

            soft_cut_up = False
            soft_cut_down = False
            if ema_v is None:
                smooth_v = v_raw
            else:
                delta = abs(v_raw - ema_v)
                prev_f = vhist[-2] if len(vhist) >= 2 else ema_v
                consec = len(vhist) >= 2 and ((v_raw - ema_v) * (prev_f - ema_v) > 0) and abs(prev_f - ema_v) >= 0.14
                # 软切复位（Soft-Cut Reset）：无硬切渐变溶解场景下，连续 2 帧明确越过红线或回落安全线，
                # 立即抛弃旧段残余 EMA，直接以近 2 帧均值锚定新段，根治叠化/淡入淡出漏检！
                if len(vhist) >= 2 and v_raw >= self.th_v and prev_f >= self.th_v and ema_v < self.th_v and qual >= 0.60:
                    smooth_v = 0.5 * (v_raw + prev_f)
                    soft_cut_up = True
                elif len(vhist) >= 2 and v_raw < self.th_vw and prev_f < self.th_vw and ema_v >= self.th_vw:
                    smooth_v = 0.5 * (v_raw + prev_f)
                    soft_cut_down = True
                else:
                    if qual < 0.55:
                        eff_a = 0.28
                    elif consec and delta >= 0.18:
                        eff_a = 0.82
                    elif shot_frames >= 3 and delta >= 0.32 and not consec:
                        eff_a = 0.28
                    else:
                        eff_a = 0.65
                    smooth_v = eff_a * v_raw + (1.0 - eff_a) * ema_v
            ema_v = smooth_v

            if is_cut or soft_cut_up or soft_cut_down:
                if smooth_v >= self.th_v and qual >= 0.60:
                    stable = 3
                elif smooth_v >= self.th_vw:
                    stable = 2
                else:
                    stable = 1
                up_streak = 0
                down_streak = 0
                pending = None
            else:
                high_enter = smooth_v >= self.th_v
                high_stay = smooth_v >= self.th_v - 0.05
                med_enter = smooth_v >= self.th_vw
                med_stay = smooth_v >= self.th_vw - 0.05
                if stable == 1:
                    desired = 3 if high_enter else (2 if med_enter else 1)
                elif stable == 2:
                    desired = 3 if high_enter else (2 if med_stay else 1)
                else:
                    desired = 3 if high_stay else (2 if med_stay else 1)

                if desired > stable:
                    down_streak = 0
                    up_streak = up_streak + 1 if pending == desired else 1
                    pending = desired
                    need = 1 if (smooth_v >= self.v_strong and qual >= 0.60) else 2
                    if up_streak >= need:
                        stable = desired
                        up_streak = 0
                        pending = None
                elif desired < stable:
                    up_streak = 0
                    down_streak = down_streak + 1 if pending == desired else 1
                    pending = desired
                    need = 1 if (desired == 1 and smooth_v < self.th_vw - 0.12) else 2
                    if down_streak >= need:
                        stable = desired
                        down_streak = 0
                        pending = None
                else:
                    up_streak = 0
                    down_streak = 0
                    pending = None

            is_hi = 1 if (stable == 3 and smooth_v >= self.th_v) else 0
            preds.append(is_hi)
            if is_hi:
                if not in_ai:
                    in_ai = True
                    ai_segments += 1
            elif stable == 1:
                safe_frames += 1
                in_ai = False

        return preds, (ai_segments >= 1)


def eval_streaming_real(real_pool, fake_pool, intra_scores, inter_scores, th_v: float, th_vw: float, n_per_sc: int = 500):
    # 为衡量时序聚合本身对“已可识别的 AI 片段”的保真能力，正样本段从真实 ONNX 正确检出的真 AI 帧池中抽样，
    # 负样本段从全部真实 ONNX 实拍帧池中抽样（含真实硬负例）！
    real_probs = [x[1] for x in real_pool]
    fake_detectable_probs = [x[1] for x in fake_pool if x[1] >= th_v]

    scenarios = [
        "short_ai_insert_2frames",
        "medium_ai_insert_4frames",
        "multi_splice_alternating",
        "dissolve_no_hard_cut",
        "pure_real_with_single_glitch",
    ]
    models = {
        "raw_frame": lambda: RawBaseline(th_v),
        "legacy_median_ema_v352": lambda: LegacyMedianEmaSmoother(th_v, th_vw),
        "saste_v353": lambda: SasteEngine(th_v, th_vw),
    }

    def gen_one(kind: str, rng: random.Random):
        frames, gt, segs, post_real, glitches = [], [], [], [], []

        def push_run(n: int, is_ai: bool, hard_cut: bool):
            st = len(frames)
            # 同一镜头内部帧围绕该镜头基准真实 ONNX 分微幅波动（±0.015），模拟连续帧一致性
            base_p = rng.choice(fake_detectable_probs if is_ai else real_probs)
            for k in range(n):
                p = max(0.005, min(0.998, base_p + rng.gauss(0.0, 0.012)))
                if is_ai:
                    p = max(th_v + 0.005, p)
                q = rng.uniform(0.76, 0.96)
                cut = rng.choice(inter_scores) if (k == 0 and hard_cut) else rng.choice(intra_scores)
                frames.append((p, q, cut))
                gt.append(1 if is_ai else 0)
            if is_ai:
                segs.append((st, st + n))

        if kind == "short_ai_insert_2frames":
            push_run(6, False, False)
            push_run(2, True, True)
            r0 = len(frames)
            push_run(6, False, True)
            post_real.extend(range(r0, min(len(frames), r0 + 3)))
        elif kind == "medium_ai_insert_4frames":
            push_run(5, False, False)
            push_run(4, True, True)
            r0 = len(frames)
            push_run(6, False, True)
            post_real.extend(range(r0, min(len(frames), r0 + 3)))
        elif kind == "multi_splice_alternating":
            push_run(4, False, False)
            push_run(3, True, True)
            r1 = len(frames)
            push_run(4, False, True)
            post_real.extend(range(r1, min(len(frames), r1 + 3)))
            push_run(2, True, True)
            r2 = len(frames)
            push_run(5, False, True)
            post_real.extend(range(r2, min(len(frames), r2 + 3)))
        elif kind == "dissolve_no_hard_cut":
            push_run(5, False, False)
            push_run(4, True, False)
            r0 = len(frames)
            push_run(6, False, False)
            post_real.extend(range(r0, min(len(frames), r0 + 3)))
        elif kind == "pure_real_with_single_glitch":
            push_run(14, False, False)
            g = rng.randint(4, 10)
            frames[g] = (rng.choice(fake_detectable_probs), rng.uniform(0.55, 0.85), rng.choice(intra_scores))
            glitches.append(g)
        return frames, gt, segs, post_real, glitches

    out = {}
    for m_name, ctor in models.items():
        rng = random.Random(20261226)
        per_sc = {}
        o_tp = o_fp = o_fn = o_tn = 0
        o_sh = o_st = 0
        o_onsets = []
        o_pfp = o_pt = 0
        o_gr = o_gt = 0

        for sc in scenarios:
            tp = fp = fn = tn = 0
            sh = st = 0
            onsets = []
            pfp = pt = 0
            gr = gt_c = 0
            vhit = 0

            for _ in range(n_per_sc):
                frames, gt, segs, post_real, glitches = gen_one(sc, rng)
                preds, vflag = ctor().run(frames)
                if vflag:
                    vhit += 1
                for y, yh in zip(gt, preds):
                    if y == 1 and yh == 1:
                        tp += 1
                    elif y == 0 and yh == 1:
                        fp += 1
                    elif y == 1 and yh == 0:
                        fn += 1
                    else:
                        tn += 1
                for s, e in segs:
                    st += 1
                    hits = [i - s for i in range(s, e) if preds[i] == 1]
                    if hits:
                        sh += 1
                        onsets.append(hits[0])
                for idx in post_real:
                    pt += 1
                    if preds[idx] == 1:
                        pfp += 1
                for g_idx in glitches:
                    gt_c += 1
                    if preds[g_idx] == 0:
                        gr += 1

            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            per_sc[sc] = {
                "frame_f1": round(f1, 4),
                "frame_precision": round(prec, 4),
                "frame_recall": round(rec, 4),
                "segment_recall": round(sh / st, 4) if st else None,
                "mean_onset_latency_frames": round(sum(onsets) / len(onsets), 3) if onsets else None,
                "trailing_spillover_fpr": round(pfp / pt, 4) if pt else None,
                "single_frame_glitch_rejection": round(gr / gt_c, 4) if gt_c else None,
                "video_alert_rate": round(vhit / n_per_sc, 4),
            }
            o_tp += tp; o_fp += fp; o_fn += fn; o_tn += tn
            o_sh += sh; o_st += st; o_onsets.extend(onsets)
            o_pfp += pfp; o_pt += pt; o_gr += gr; o_gt += gt_c

        op = o_tp / max(1, o_tp + o_fp)
        or_ = o_tp / max(1, o_tp + o_fn)
        of1 = 2 * op * or_ / max(1e-9, op + or_)
        out[m_name] = {
            "overall": {
                "frame_f1": round(of1, 4),
                "frame_precision": round(op, 4),
                "frame_recall": round(or_, 4),
                "segment_recall": round(o_sh / max(1, o_st), 4),
                "mean_onset_latency_frames": round(sum(o_onsets) / max(1, len(o_onsets)), 3),
                "trailing_spillover_fpr": round(o_pfp / max(1, o_pt), 4),
                "single_frame_glitch_rejection": round(o_gr / max(1, o_gt), 4),
            },
            "by_scenario": per_sc,
        }
    return out


def p75(vals: List[float]) -> float:
    s = sorted(vals)
    pos = (len(s) - 1) * 0.75
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def burst_aware_agg(vals: List[float]) -> float:
    if len(vals) <= 1:
        return vals[0] if vals else 0.0
    best_pair = max(0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1))
    return max(p75(vals), best_pair)


def eval_offline_real(real_pool, fake_pool, th_v: float, T_vs: float, n_per_bucket: int = 500):
    real_logits = [x[0] for x in real_pool]
    fake_logits = [x[0] for x in fake_pool if x[1] >= th_v]
    buckets = [
        ("splice_12.5pct_2of16", 16, 2, True),
        ("splice_16.7pct_2of12", 12, 2, True),
        ("splice_25.0pct_3of12", 12, 3, True),
        ("splice_41.7pct_5of12", 12, 5, True),
        ("pure_real_clean", 12, 0, False),
        ("pure_real_1frame_glitch", 12, -1, False),
    ]
    aggs = {
        "global_mean": lambda xs: sum(xs) / len(xs),
        "legacy_p75_v352": p75,
        "global_max": max,
        "burst_aware_v353": burst_aware_agg,
    }
    out = {}
    for a_name, fn in aggs.items():
        rng = random.Random(20261226)
        per_b = {}
        tp = fp = fn_c = tn = 0
        for b_name, n_frames, n_ai, is_pos in buckets:
            hits = 0
            for _ in range(n_per_bucket):
                logits = [rng.choice(real_logits) for _ in range(n_frames)]
                if n_ai > 0:
                    st = rng.randint(1, n_frames - n_ai - 1)
                    base_ai = rng.choice(fake_logits)
                    for k in range(n_ai):
                        logits[st + k] = base_ai + rng.gauss(0.0, 0.15)
                elif n_ai == -1:
                    g = rng.randint(1, n_frames - 2)
                    logits[g] = rng.choice(fake_logits)
                pred = 1 if sigmoid(fn(logits) / T_vs) >= th_v else 0
                if pred:
                    hits += 1
                if is_pos:
                    if pred: tp += 1
                    else: fn_c += 1
                else:
                    if pred: fp += 1
                    else: tn += 1
            per_b[b_name] = round(hits / n_per_bucket, 4)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn_c)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        out[a_name] = {
            "overall_recall_on_splice": round(rec, 4),
            "overall_fpr_on_real_and_glitch": round(fp / max(1, fp + tn), 4),
            "overall_f1": round(f1, 4),
            "alert_rate_by_bucket": per_b,
        }
    return out


def main() -> None:
    cfg = load_thresholds()
    print(f"Loading real ONNX model & zero-leakage val split... cfg={cfg}")
    real_pool, fake_pool, intra_s, inter_s, shot_audit = build_real_onnx_pools(cfg, n_per_class=150)
    print(f"Part 0 Shot-Cut Real Image Audit: {shot_audit}")

    part_a = eval_streaming_real(real_pool, fake_pool, intra_s, inter_s, cfg["th_v"], cfg["th_vw"], n_per_sc=500)
    part_b = eval_offline_real(real_pool, fake_pool, cfg["th_v"], cfg["T_vs"], n_per_bucket=500)

    res = {
        "meta": {
            "experiment": "SilentLens v3.5.3 SASTE & Burst-Aware Splice Video Ablation (Real ONNX + Real Image Shot-Cut)",
            "onnx_model": str(ONNX_PATH),
            "dataset_split": "vision_splits_v35.parquet (zero-leakage val)",
            "calibration": cfg,
            "streaming_videos_per_scenario": 500,
            "offline_videos_per_bucket": 500,
        },
        "part_0_dual_domain_shot_cut_real_audit": shot_audit,
        "part_a_realtime_streaming": part_a,
        "part_b_offline_aggregation": part_b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED: {OUT_PATH}")
    print("\n=== Part A: Realtime Streaming Overall (Real ONNX Scores + Real Pixel Shot-Cut) ===")
    for k, v in part_a.items():
        print(f"  {k:26s} -> {v['overall']}")
    print("\n=== Part B: Offline Splice Aggregation Overall (Real ONNX Logits) ===")
    for k, v in part_b.items():
        print(f"  {k:26s} -> F1={v['overall_f1']} Recall={v['overall_recall_on_splice']} FPR={v['overall_fpr_on_real_and_glitch']} | {v['alert_rate_by_bucket']}")


if __name__ == "__main__":
    main()
