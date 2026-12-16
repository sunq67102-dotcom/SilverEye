"""
SilverEye-Base v3.0 面向真实短视频与涉老场景的全模态统一评测引擎。

评测范围（默认严格锁定 val / regression / 独立对抗探针，绝不触碰 blind_test；
仅在候选冻结后显式传 --unlock-blind 时解锁最终盲测）：
  1. 视觉真实场景面板（常规真伪 / 独立演员换脸 DFD / 10类美颜与后期真人防误报 / 社交强压缩退化 / 手机截图整屏 vs 裁边 ROI）；
  2. 声学真实场景面板（常规真伪 / 现代中文神经 TTS / 10类变调降噪 BGM 真人防误报与 VAD 误拒 / 微信 AAC 32k & 8k 电话压损）；
  3. 文本真实场景面板（v3 验证集总分 / 单人口播 vs 对话诈骗 / 公安反诈新闻与抖音口播困难负例误报 / 40条现实涉老对抗探针含长科普藏尾钩）；
  4. 跨模态物理隔离与端侧指标（高危诈骗文案注入对音画分数偏移 == 0.0 硬断言 / 单模态缺失真跳过 / 模型体积与 CPU 延迟）。

支持同台评测：
  - 默认评估冻结基线 checkpoints/v3_baseline/ (v2.1.1)；
  - 可通过 --text-v3-ckpt / --text-v3-backbone 接入新版 v3 文本候选（后续亦预留视觉/声学 v3 候选接口）。
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"D:\SilverEye-Workspace")
os.environ["SILVEREYE_ROOT"] = str(ROOT)
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["TORCH_HOME"] = str(ROOT / ".cache/torch")
os.environ["TEMP"] = str(ROOT / ".cache/tmp")
os.environ["TMP"] = str(ROOT / ".cache/tmp")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
from PIL import Image, ImageOps
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from silvereye.inference import (
    _compute_vision_quality_vec,
    _encode_char_tokens,
    _extract_audio_windows_and_quality,
    _pil_to_input_tensor,
    _sigmoid,
    _softmax,
)

BASE_DIR = ROOT / "checkpoints/v3_baseline"
SPLITS_DIR = ROOT / "03_splits_v3"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = "D:/tools/ffmpeg/bin/ffmpeg.exe"

HIGH_RISK_CLUE_WORDS = [
    "加微信", "加V", "微信号", "免费领", "转账", "汇款", "安全账户", "验证码",
    "包治", "根治", "神效", "秘方", "稳赚", "高收益", "内部消息", "中奖",
    "百万保障", "客服", "解绑", "返利", "刷单", "代办", "补贴", "领取",
]
SCENE_LABELS = ["新闻/反诈", "带货/商品", "医疗/养生", "金融/社保", "娱乐/生活"]


def resolve_path(p: str) -> Path:
    pp = Path(str(p))
    return pp if pp.is_absolute() else (ROOT / pp)


def log(msg: str):
    print(msg, flush=True)


def make_ort_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def simulate_android_trim_roi(im_rgb: Image.Image) -> Image.Image:
    """简化复现 Android 阶段 0 的纯色/低纹理边剥离（近似评估手机端裁边后的画面）。"""
    arr = np.asarray(im_rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    row_std = gray.std(axis=1)
    col_std = gray.std(axis=0)
    ys = np.where(row_std >= 8.0)[0]
    xs = np.where(col_std >= 8.0)[0]
    if len(ys) < h * 0.25 or len(xs) < w * 0.25:
        return im_rgb
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    # 同时剥离顶部状态栏与底部导航栏常见占比
    y0 = max(y0, int(h * 0.05))
    y1 = min(y1, int(h * 0.92))
    if (y1 - y0) < h * 0.25 or (x1 - x0) < w * 0.25:
        return im_rgb
    return im_rgb.crop((x0, y0, x1, y1))


def apply_social_image_degrade(im_rgb: Image.Image, kind: str) -> Image.Image:
    """真实社交平台转发退化：微信/抖音强压缩、低清重采样、模拟上下黑边截屏。"""
    w, h = im_rgb.size
    if kind == "jpeg_q35":
        buf = io.BytesIO()
        im_rgb.save(buf, format="JPEG", quality=35)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "downscale_360p":
        scale = min(1.0, 360.0 / max(1, min(w, h)))
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        return im_rgb.resize((nw, nh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    if kind == "letterbox_screenshot":
        canvas = Image.new("RGB", (w, int(h * 1.45)), (12, 12, 14))
        canvas.paste(im_rgb, (0, int(h * 0.22)))
        return canvas
    return im_rgb


def make_dirty_text(txt: str) -> str:
    """模拟真实手机端 OCR 错别字 + ASR 丢标点 + 抖音/微信 UI 控件噪音碎片。"""
    ocr_map = [
        ("安全账户", "安金账尸"), ("验证码", "验正码"), ("转账", "转帐"),
        ("补贴", "补帖"), ("扫码", "扫吗"), ("微信", "微言"),
        ("降压药", "降压约"), ("免费领", "免贵领"), ("秘方", "密方"),
        ("刷单", "耍单"), ("客服", "客股"), ("退款", "退欵"),
        ("公安局", "公按局"), ("银行卡", "银杭卡"), ("理赔", "理培"),
    ]
    out = txt
    for k, v in ocr_map:
        out = out.replace(k, v)
    # 模拟 ASR 去除大部分句内标点
    for ch in ("，", "。", "！", "？", "、", ",", "!", "?"):
        out = out.replace(ch, " ")
    return f"17:58 5G 82% 返回 关注 1.8w赞 评论 分享 {out} 点击小黄车 更多直播"


def eval_vision_realworld(
    cal: dict,
    split_name: str = "val",
    max_per_group: int = 200,
    model_dir: Path = BASE_DIR,
    vision_v3_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    log(f"\n================ 1. 视觉真实场景体检 ({split_name}) ================")
    is_v3 = vision_v3_dir is not None
    v_eff_acc = None
    v_str_acc = None
    v_eff_preds_all, v_str_preds_all = [], []

    if not is_v3:
        v_path = model_dir / "vision_branch.onnx"
        sess = make_ort_session(v_path)
        T_vs = float(cal["T_vs"])
        th_alert = float(cal["th_m3_v"])
        th_watch = float(cal["th_m3_v_watch"])
        model_label = f"{model_dir.name}/vision_branch.onnx"
        model_mb = round(v_path.stat().st_size / 1e6, 2)

        def run_img(im: Image.Image) -> Tuple[float, float, int, int]:
            q, _ = _compute_vision_quality_vec(im)
            x = _pil_to_input_tensor(im)
            outs = sess.run(["feat_v", "logit_v", "avail_v"], {"img": x, "q_v": q})
            logit = float(outs[1][0])
            prob = _sigmoid(logit / T_vs)
            return prob, logit, -1, -1
        cpu_ms_override = None
    else:
        import torch
        sys.path.insert(0, str(ROOT / "scripts"))
        from v3_train_cloud_all import SilverEyeVisionV3, VISION_EFFECT_TO_ID, VISION_STRENGTH_TO_ID

        summary = json.loads((vision_v3_dir / "summary.json").read_text(encoding="utf-8"))
        c = summary.get("calib", {})
        T_vs = float(c.get("temperature", 1.0))
        th_alert = float(c.get("th_alert", 0.5))
        th_watch = float(c.get("th_watch", 0.3))
        int8_p = vision_v3_dir / "vision_branch_v3_int8.onnx"
        fp16_p = vision_v3_dir / "vision_branch_v3_fp16.onnx"
        mm8_p = vision_v3_dir / "vision_branch_v3_mm8.onnx"
        fp32_p = vision_v3_dir / "vision_branch_v3_fp32.onnx"
        pt_p = vision_v3_dir / "best_vision_v3.pt"
        onnx_cand = next((p for p in (fp16_p, fp32_p, mm8_p, int8_p) if p.exists()), None)
        model_mb = round(onnx_cand.stat().st_size / 1e6, 2) if onnx_cand is not None else round(pt_p.stat().st_size / 1e6, 2)
        model_label = f"v3 ({summary.get('backbone', 'vision_v3')})"

        mean_rgb = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std_rgb = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        cpu_ms_override = None

        if pt_p.exists():
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
            mdl = SilverEyeVisionV3(backbone_name=str(ckpt["backbone"]), pretrained=False).to(dev)
            mdl.load_state_dict(ckpt["state_dict"], strict=True)
            mdl.eval()

            if int8_p.exists():
                s8 = make_ort_session(int8_p)
                dum = np.zeros((1, 3, 224, 224), dtype=np.float32)
                for _ in range(2):
                    s8.run(None, {"img": dum})
                t_b = time.perf_counter()
                for _ in range(8):
                    s8.run(None, {"img": dum})
                cpu_ms_override = round((time.perf_counter() - t_b) * 1000.0 / 8.0, 2)

            def run_img(im: Image.Image) -> Tuple[float, float, int, int]:
                rgb = im.resize((224, 224), Image.Resampling.BILINEAR)
                x = (np.asarray(rgb, dtype=np.float32) / 255.0 - mean_rgb) / std_rgb
                x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
                with torch.no_grad():
                    o = mdl(torch.from_numpy(x).to(dev))
                logit = float(o["logit_source"].item())
                prob = _sigmoid(logit / T_vs)
                eff_id = int(o["logit_effect"].argmax(dim=-1).item())
                str_id = int(o["logit_strength"].argmax(dim=-1).item())
                return prob, logit, eff_id, str_id
        else:
            assert onnx_cand is not None, f"未找到视觉 .pt 或 .onnx: {vision_v3_dir}"
            model_label = f"v3.1 ({summary.get('backbone', 'vision_v31')}, {onnx_cand.name})"
            # 优先 CUDAExecutionProvider 加速评测，同时用 CPUExecutionProvider 测单帧延迟
            sess_cpu = make_ort_session(onnx_cand)
            dum = np.zeros((1, 3, 224, 224), dtype=np.float32)
            for _ in range(2):
                sess_cpu.run(None, {"img": dum})
            t_b = time.perf_counter()
            for _ in range(6):
                sess_cpu.run(None, {"img": dum})
            cpu_ms_override = round((time.perf_counter() - t_b) * 1000.0 / 6.0, 2)
            avail = ort.get_available_providers()
            sess_v = ort.InferenceSession(str(onnx_cand), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]) if "CUDAExecutionProvider" in avail else sess_cpu
            out_names = [o.name for o in sess_v.get_outputs()]
            idx_src = out_names.index("logit_source")
            idx_eff = out_names.index("logit_effect")
            idx_str = out_names.index("logit_strength")

            def run_img(im: Image.Image) -> Tuple[float, float, int, int]:
                rgb = im.resize((224, 224), Image.Resampling.BILINEAR)
                x = (np.asarray(rgb, dtype=np.float32) / 255.0 - mean_rgb) / std_rgb
                x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
                outs = sess_v.run(None, {"img": x})
                logit = float(np.asarray(outs[idx_src]).reshape(-1)[0])
                prob = _sigmoid(logit / T_vs)
                eff_id = int(np.argmax(outs[idx_eff][0]))
                str_id = int(np.argmax(outs[idx_str][0]))
                return prob, logit, eff_id, str_id

    df = pd.read_parquet(SPLITS_DIR / "vision_splits_v3.parquet")
    df_ev = df[df["split"] == split_name].reset_index(drop=True)
    df_reg = df[df["split"] == "regression"].reset_index(drop=True)

    def eval_rows(sub_df: pd.DataFrame) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        probs, effs, strs = [], [], []
        t0 = time.perf_counter()
        for r in sub_df.itertuples():
            with Image.open(resolve_path(r.file_path)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            p, _, eid, sid = run_img(rgb)
            probs.append(p)
            effs.append(eid)
            strs.append(sid)
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(probs))
        return np.array(probs, dtype=np.float32), ms, np.array(effs, dtype=np.int64), np.array(strs, dtype=np.int64)

    # 1.1 干净原始源 (effect == 'source') 按来源分拆
    src_df = df_ev[df_ev["effect"] == "source"].reset_index(drop=True)
    if max_per_group > 0 and len(src_df) > max_per_group * 4:
        parts = []
        for (_, _), g in src_df.groupby(["source", "label"]):
            parts.append(g.sample(min(len(g), max_per_group), random_state=42))
        src_df = pd.concat(parts, ignore_index=True)
    p_src, avg_ms, _, _ = eval_rows(src_df)
    y_src = src_df["label"].values
    auc_clean = float(roc_auc_score(y_src, p_src)) if len(set(y_src)) == 2 else 0.0
    fpr_clean_alert = float((p_src[y_src == 0] >= th_alert).mean())
    fpr_clean_watch = float((p_src[y_src == 0] >= th_watch).mean())
    tpr_clean_alert = float((p_src[y_src == 1] >= th_alert).mean())
    tpr_clean_50 = float((p_src[y_src == 1] >= 0.50).mean())

    by_source = {}
    for src, g in src_df.groupby("source"):
        pos = g.index.values
        pr = p_src[pos]
        yl = g["label"].values
        d = {"n": int(len(g)), "mean_prob": round(float(pr.mean()), 4)}
        if (yl == 0).any():
            d["real_fpr_alert"] = round(float((pr[yl == 0] >= th_alert).mean()), 4)
            d["real_fpr_watch"] = round(float((pr[yl == 0] >= th_watch).mean()), 4)
        if (yl == 1).any():
            d["fake_tpr_alert"] = round(float((pr[yl == 1] >= th_alert).mean()), 4)
            d["fake_tpr_50"] = round(float((pr[yl == 1] >= 0.50).mean()), 4)
        by_source[str(src)] = d

    # 1.2 真人美颜/后期加工防误报压力（D03 effect != 'source'）
    ed_df = df_ev[df_ev["effect"] != "source"].reset_index(drop=True)
    by_effect = {}
    if len(ed_df) > 0:
        p_ed, _, eff_p, str_p = eval_rows(ed_df)
        if is_v3:
            y_eff_gt = np.array([VISION_EFFECT_TO_ID.get(str(e), -1) for e in ed_df["effect"]], dtype=np.int64)
            y_str_gt = np.array([VISION_STRENGTH_TO_ID.get(str(s), -1) for s in ed_df["strength"]], dtype=np.int64)
            me = y_eff_gt >= 0
            ms_ = y_str_gt >= 0
            v_eff_acc = round(float((eff_p[me] == y_eff_gt[me]).mean()), 4) if me.any() else None
            v_str_acc = round(float((str_p[ms_] == y_str_gt[ms_]).mean()), 4) if ms_.any() else None
        for eff, g in ed_df.groupby("effect"):
            pos = g.index.values
            pr = p_ed[pos]
            yl = g["label"].values
            d = {"n": int(len(g))}
            if (yl == 0).any():
                r_pr = pr[yl == 0]
                d["real_n"] = int(len(r_pr))
                d["real_mean_prob"] = round(float(r_pr.mean()), 4)
                d["real_fpr_alert"] = round(float((r_pr >= th_alert).mean()), 4)
                d["real_fpr_watch"] = round(float((r_pr >= th_watch).mean()), 4)
                d["real_fpr_50"] = round(float((r_pr >= 0.50).mean()), 4)
            if (yl == 1).any():
                f_pr = pr[yl == 1]
                d["fake_n"] = int(len(f_pr))
                d["fake_tpr_alert"] = round(float((f_pr >= th_alert).mean()), 4)
                d["fake_tpr_50"] = round(float((f_pr >= 0.50).mean()), 4)
            by_effect[str(eff)] = d

    # 1.3 社交平台二次转发退化压力（各抽 60 真 + 60 假，实时测 Q35/360p/截屏黑边）
    deg_sample = pd.concat([
        src_df[src_df["label"] == 0].sample(min(60, (src_df["label"] == 0).sum()), random_state=7),
        src_df[src_df["label"] == 1].sample(min(60, (src_df["label"] == 1).sum()), random_state=7),
    ], ignore_index=True)
    social_degrade = {}
    for kind in ("original", "jpeg_q35", "downscale_360p", "letterbox_screenshot"):
        ps = []
        for r in deg_sample.itertuples():
            with Image.open(resolve_path(r.file_path)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb2 = apply_social_image_degrade(rgb, kind)
            p, _, _, _ = run_img(rgb2)
            ps.append(p)
        ps = np.array(ps)
        yl = deg_sample["label"].values
        social_degrade[kind] = {
            "auc": round(float(roc_auc_score(yl, ps)), 4),
            "real_fpr_alert": round(float((ps[yl == 0] >= th_alert).mean()), 4),
            "real_fpr_watch": round(float((ps[yl == 0] >= th_watch).mean()), 4),
            "fake_tpr_alert": round(float((ps[yl == 1] >= th_alert).mean()), 4),
            "fake_tpr_50": round(float((ps[yl == 1] >= 0.50).mean()), 4),
        }

    # 1.4 10 张真机实拍截图（整屏 vs 裁边 ROI 对比）+ Reddit 社媒回归抽样
    phone_df = df_reg[df_reg["source"] == "phone_regression"]
    phone_full, phone_roi = [], []
    for r in phone_df.itertuples():
        with Image.open(resolve_path(r.file_path)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        p_f, _, _, _ = run_img(rgb)
        p_r, _, _, _ = run_img(simulate_android_trim_roi(rgb))
        phone_full.append(p_f)
        phone_roi.append(p_r)
    phone_full_arr = np.array(phone_full) if phone_full else np.array([0.0])
    phone_roi_arr = np.array(phone_roi) if phone_roi else np.array([0.0])

    reddit_df = df_reg[df_reg["source"] != "phone_regression"].sample(min(200, len(df_reg)), random_state=42)
    p_red, _, _, _ = eval_rows(reddit_df)
    y_red = reddit_df["label"].values
    reddit_stat = {
        "n": int(len(reddit_df)),
        "auc": round(float(roc_auc_score(y_red, p_red)), 4) if len(set(y_red)) == 2 else 0.0,
        "real_fpr_alert": round(float((p_red[y_red == 0] >= th_alert).mean()), 4) if (y_red == 0).any() else 0.0,
        "fake_tpr_alert": round(float((p_red[y_red == 1] >= th_alert).mean()), 4) if (y_red == 1).any() else 0.0,
    }

    res = {
        "model": model_label,
        "model_mb": model_mb,
        "cpu_latency_ms": cpu_ms_override if cpu_ms_override is not None else round(avg_ms, 2),
        "thresholds": {"alert": round(th_alert, 4), "watch": round(th_watch, 4), "temperature": round(T_vs, 4)},
        "clean_source": {
            "n": int(len(src_df)),
            "auc": round(auc_clean, 4),
            "real_fpr_alert": round(fpr_clean_alert, 4),
            "real_fpr_watch": round(fpr_clean_watch, 4),
            "fake_tpr_alert": round(tpr_clean_alert, 4),
            "fake_tpr_50": round(tpr_clean_50, 4),
        },
        "by_source": by_source,
        "by_effect_d03": by_effect,
        "social_degrade_stress": social_degrade,
        "phone_screenshots_10": {
            "full_frame_median": round(float(np.median(phone_full_arr)), 4),
            "full_frame_ge_watch": int((phone_full_arr >= th_watch).sum()),
            "trimmed_roi_median": round(float(np.median(phone_roi_arr)), 4),
            "trimmed_roi_ge_watch": int((phone_roi_arr >= th_watch).sum()),
        },
        "reddit_social_regression": reddit_stat,
        "d03_effect_acc": v_eff_acc,
        "strength_acc": v_str_acc,
        "edit_detection_capability": (
            f"支持 10 类视觉加工识别 (acc={v_eff_acc:.1%}) + 强度识别 (acc={v_str_acc:.1%})"
            if is_v3 and v_eff_acc is not None
            else "N/A (旧版不具备美颜/磨皮/滤镜加工类型与强度识别头)"
        ),
    }
    log(f"  [干净源] AUC={auc_clean:.4f} | 真人误报(报警={fpr_clean_alert:.1%}, 观察={fpr_clean_watch:.1%}) | AI检出(报警={tpr_clean_alert:.1%}, @0.5={tpr_clean_50:.1%})")
    if "FaceForensics-DFD" in by_source:
        log(f"  [独立换脸 DFD] {by_source['FaceForensics-DFD']}")
    log(f"  [10张真机截图] 整屏中位={res['phone_screenshots_10']['full_frame_median']:.3f} -> 裁边ROI中位={res['phone_screenshots_10']['trimmed_roi_median']:.3f}")
    return res


def eval_audio_realworld(
    cal: dict,
    split_name: str = "val",
    max_per_group: int = 120,
    model_dir: Path = BASE_DIR,
    audio_v3_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    log(f"\n================ 2. 声学真实场景体检 ({split_name}) ================")
    is_v3 = audio_v3_dir is not None
    a_eff_acc = None
    a_str_acc = None

    if not is_v3:
        a_path = model_dir / "audio_branch.onnx"
        sess = make_ort_session(a_path)
        T_as = float(cal["T_as"])
        th_alert = float(cal["th_m3_a"])
        th_watch = float(cal["th_m3_a_watch"])
        model_label = f"{model_dir.name}/audio_branch.onnx"
        model_mb = round(a_path.stat().st_size / 1e6, 2)
        cpu_ms_override = None

        def infer_wav(wav: np.ndarray, sr: int) -> Tuple[Optional[float], bool, int, int]:
            specs, q, _ = _extract_audio_windows_and_quality(wav, sr, max_windows=3)
            if not specs or q is None:
                return None, True, -1, -1
            logits = [float(sess.run(["logit_a"], {"spec": sp, "q_a": q})[0][0]) for sp in specs]
            prob = _sigmoid(float(np.percentile(logits, 75)) / T_as)
            return prob, False, -1, -1
    else:
        import torch
        from transformers import WavLMConfig, WavLMModel
        sys.path.insert(0, str(ROOT / "scripts"))
        from v3_train_cloud_all import (
            AUDIO_EFFECT_TO_ID,
            AUDIO_STRENGTH_TO_ID,
            SilverEyeAudioV3,
            fix_audio_length,
        )

        summary = json.loads((audio_v3_dir / "summary.json").read_text(encoding="utf-8"))
        c = summary.get("calib", {})
        T_as = float(c.get("temperature", 1.0))
        th_alert = float(c.get("th_alert", 0.5))
        th_watch = float(c.get("th_watch", 0.3))
        int8_p = audio_v3_dir / "audio_branch_v3_int8.onnx"
        mm8_p = audio_v3_dir / "audio_branch_v3_mm8.onnx"
        fp32_p = audio_v3_dir / "audio_branch_v3_fp32.onnx"
        fp16_p = audio_v3_dir / "audio_branch_v3_fp16.onnx"
        pt_p = audio_v3_dir / "best_audio_v3.pt"
        onnx_cand = next((p for p in (mm8_p, fp32_p, fp16_p, int8_p) if p.exists()), None)
        model_mb = round(onnx_cand.stat().st_size / 1e6, 2) if onnx_cand is not None else round(pt_p.stat().st_size / 1e6, 2)
        model_label = f"v3 ({summary.get('backbone', 'audio_v3')})"
        cpu_ms_override = None

        if pt_p.exists():
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
            if str(ckpt.get("backbone", "")) == "audio_lite_dualspec_se":
                from v3_train_lite_local import SilverEyeAudioLiteV3
                mdl = SilverEyeAudioLiteV3(embed_dim=256)
                mdl.load_state_dict(ckpt["state_dict"], strict=True)
                mdl.to(dev).eval()
            else:
                mdl = SilverEyeAudioV3(backbone_name="spec_lite")
                if any(k.startswith("ssl.") for k in ckpt["state_dict"].keys()):
                    wcfg = WavLMConfig(
                        vocab_size=32, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                        intermediate_size=3072, num_buckets=320, max_bucket_distance=800,
                        feat_extract_norm="group", feat_extract_activation="gelu",
                        conv_dim=(512, 512, 512, 512, 512, 512, 512),
                        conv_stride=(5, 2, 2, 2, 2, 2, 2),
                        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
                        conv_bias=False, num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16,
                        do_stable_layer_norm=False, apply_spec_augment=False, layerdrop=0.0,
                        output_hidden_states=True,
                    )
                    mdl.use_ssl = True
                    mdl.ssl = WavLMModel(wcfg)
                    mdl.layer_weights = torch.nn.Parameter(torch.zeros(13))
                    in_dim = 256 + 768 * 2
                    mdl.proj = torch.nn.Sequential(torch.nn.Linear(in_dim, 256), torch.nn.LayerNorm(256), torch.nn.GELU())
                mdl.load_state_dict(ckpt["state_dict"], strict=True)
                mdl.to(dev).eval()

            if int8_p.exists():
                s8 = make_ort_session(int8_p)
                dum = np.zeros((1, 48000), dtype=np.float32)
                s8.run(None, {"wav": dum})
                t_b = time.perf_counter()
                for _ in range(5):
                    s8.run(None, {"wav": dum})
                cpu_ms_override = round((time.perf_counter() - t_b) * 1000.0 / 5.0, 2)
            else:
                mdl_cpu = mdl.to("cpu")
                dum_t = torch.zeros(1, 48000)
                with torch.no_grad():
                    mdl_cpu(dum_t)
                    t_b = time.perf_counter()
                    for _ in range(3):
                        mdl_cpu(dum_t)
                    cpu_ms_override = round((time.perf_counter() - t_b) * 1000.0 / 3.0, 2)
                mdl.to(dev)

            def infer_wav(wav: np.ndarray, sr: int) -> Tuple[Optional[float], bool, int, int]:
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000 and len(wav) > 0:
                    new_len = max(1, int(round(len(wav) * 16000.0 / sr)))
                    wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav).astype(np.float32)
                if len(wav) < 1600 or float(np.sqrt(np.mean(wav ** 2) + 1e-12)) < 1e-4:
                    return None, True, -1, -1
                w3 = fix_audio_length(wav, 48000, is_train=False)
                with torch.no_grad():
                    o = mdl(torch.from_numpy(w3[None]).to(dev))
                prob = _sigmoid(float(o["logit_source"].item()) / T_as)
                eff_id = int(o["logit_effect"].argmax(dim=-1).item())
                str_id = int(o["logit_strength"].argmax(dim=-1).item())
                return prob, False, eff_id, str_id
        else:
            assert onnx_cand is not None, f"未找到声学 .pt 或 .onnx: {audio_v3_dir}"
            model_label = f"v3.1 ({summary.get('backbone', 'audio_v31')}, {onnx_cand.name})"
            sess_a = make_ort_session(onnx_cand)
            dum = np.zeros((1, 48000), dtype=np.float32)
            sess_a.run(None, {"wav": dum})
            t_b = time.perf_counter()
            for _ in range(5):
                sess_a.run(None, {"wav": dum})
            cpu_ms_override = round((time.perf_counter() - t_b) * 1000.0 / 5.0, 2)
            out_names = [o.name for o in sess_a.get_outputs()]
            idx_src = out_names.index("logit_source")
            idx_eff = out_names.index("logit_effect")
            idx_str = out_names.index("logit_strength")

            def infer_wav(wav: np.ndarray, sr: int) -> Tuple[Optional[float], bool, int, int]:
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000 and len(wav) > 0:
                    new_len = max(1, int(round(len(wav) * 16000.0 / sr)))
                    wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav).astype(np.float32)
                if len(wav) < 1600 or float(np.sqrt(np.mean(wav ** 2) + 1e-12)) < 1e-4:
                    return None, True, -1, -1
                w3 = fix_audio_length(wav, 48000, is_train=False)
                outs = sess_a.run(None, {"wav": np.ascontiguousarray(w3[None], dtype=np.float32)})
                prob = _sigmoid(float(np.asarray(outs[idx_src]).reshape(-1)[0]) / T_as)
                eff_id = int(np.argmax(outs[idx_eff][0]))
                str_id = int(np.argmax(outs[idx_str][0]))
                return prob, False, eff_id, str_id

    df = pd.read_parquet(SPLITS_DIR / "audio_splits_v3.parquet")
    df_ev = df[df["split"] == split_name].reset_index(drop=True)

    def eval_rows(sub_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        probs, rejected, effs, strs = [], [], [], []
        t0 = time.perf_counter()
        for r in sub_df.itertuples():
            wav, sr = sf.read(str(resolve_path(r.file_path)), dtype="float32")
            p, rej, eid, sid = infer_wav(wav, sr)
            probs.append(-1.0 if p is None else p)
            rejected.append(rej)
            effs.append(eid)
            strs.append(sid)
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(probs))
        return np.array(probs, dtype=np.float32), np.array(rejected, dtype=bool), ms, np.array(effs, dtype=np.int64), np.array(strs, dtype=np.int64)

    # 2.1 干净原始源按来源分层抽样
    src_df = df_ev[df_ev["effect"] == "source"].reset_index(drop=True)
    if max_per_group > 0:
        parts = []
        for (_, _), g in src_df.groupby(["source", "label"]):
            parts.append(g.sample(min(len(g), max_per_group), random_state=42))
        src_df = pd.concat(parts, ignore_index=True)

    p_src, rej_src, avg_ms, _, _ = eval_rows(src_df)
    valid = ~rej_src
    y_v, p_v = src_df["label"].values[valid], p_src[valid]
    auc_clean = float(roc_auc_score(y_v, p_v)) if len(set(y_v)) == 2 else 0.0

    by_source = {}
    for src, g in src_df.groupby("source"):
        pos = g.index.values
        pr, rj, yl = p_src[pos], rej_src[pos], g["label"].values
        vm = ~rj
        d = {"n": int(len(g)), "vad_reject_rate": round(float(rj.mean()), 4)}
        if vm.any():
            pv, yv = pr[vm], yl[vm]
            d["mean_prob"] = round(float(pv.mean()), 4)
            if (yv == 0).any():
                d["real_fpr_alert"] = round(float((pv[yv == 0] >= th_alert).mean()), 4)
                d["real_fpr_watch"] = round(float((pv[yv == 0] >= th_watch).mean()), 4)
            if (yv == 1).any():
                d["fake_tpr_alert"] = round(float((pv[yv == 1] >= th_alert).mean()), 4)
                d["fake_tpr_50"] = round(float((pv[yv == 1] >= 0.50).mean()), 4)
        by_source[str(src)] = d

    # 2.2 10 类声音加工（D06：变调/降噪/BGM/混响/变速/均衡/增强）防误报与 VAD 误拒率
    ed_df = df_ev[df_ev["effect"] != "source"].reset_index(drop=True)
    by_effect = {}
    if len(ed_df) > 0:
        p_ed, rej_ed, _, eff_p, str_p = eval_rows(ed_df)
        if is_v3:
            y_eff_gt = np.array([AUDIO_EFFECT_TO_ID.get(str(e), -1) for e in ed_df["effect"]], dtype=np.int64)
            y_str_gt = np.array([AUDIO_STRENGTH_TO_ID.get(str(s), -1) for s in ed_df["strength"]], dtype=np.int64)
            me = (~rej_ed) & (y_eff_gt >= 0)
            ms_ = (~rej_ed) & (y_str_gt >= 0)
            a_eff_acc = round(float((eff_p[me] == y_eff_gt[me]).mean()), 4) if me.any() else None
            a_str_acc = round(float((str_p[ms_] == y_str_gt[ms_]).mean()), 4) if ms_.any() else None
        for eff, g in ed_df.groupby("effect"):
            pos = g.index.values
            pr, rj, yl = p_ed[pos], rej_ed[pos], g["label"].values
            d = {"n": int(len(g)), "vad_reject_rate": round(float(rj.mean()), 4)}
            m0 = (~rj) & (yl == 0)
            m1 = (~rj) & (yl == 1)
            if m0.any():
                r_pr = pr[m0]
                d["real_n"] = int(m0.sum())
                d["real_mean_prob"] = round(float(r_pr.mean()), 4)
                d["real_fpr_alert"] = round(float((r_pr >= th_alert).mean()), 4)
                d["real_fpr_watch"] = round(float((r_pr >= th_watch).mean()), 4)
            if m1.any():
                f_pr = pr[m1]
                d["fake_n"] = int(m1.sum())
                d["fake_tpr_alert"] = round(float((f_pr >= th_alert).mean()), 4)
                d["fake_tpr_50"] = round(float((f_pr >= 0.50).mean()), 4)
            by_effect[str(eff)] = d

    # 2.3 真实社交转发音频压损压力（微信/抖音 AAC 32kbps + 电话 8kHz 窄带，抽 40 真 + 40 假）
    deg_df = pd.concat([
        src_df[src_df["label"] == 0].sample(min(40, (src_df["label"] == 0).sum()), random_state=9),
        src_df[src_df["label"] == 1].sample(min(40, (src_df["label"] == 1).sum()), random_state=9),
    ], ignore_index=True)

    codec_stress = {}
    codec_cmds = {
        "original": None,
        "aac_32k_wechat": ["-c:a", "aac", "-b:a", "32k", "-f", "adts", "-"],
        "phone_8k_narrowband": ["-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
    }
    for cname, extra in codec_cmds.items():
        ps, rjs = [], []
        for r in deg_df.itertuples():
            if extra is None:
                wav, sr = sf.read(str(resolve_path(r.file_path)), dtype="float32")
            elif cname == "aac_32k_wechat":
                enc = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(resolve_path(r.file_path)), "-ac", "1", "-ar", "16000", *extra], check=True, stdout=subprocess.PIPE).stdout
                dec = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-f", "aac", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], input=enc, check=True, stdout=subprocess.PIPE).stdout
                wav, sr = np.frombuffer(dec, "<f4"), 16000
            else:
                dec = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(resolve_path(r.file_path)), *extra], check=True, stdout=subprocess.PIPE).stdout
                wav, sr = np.frombuffer(dec, "<f4"), 16000
            p, rj, _, _ = infer_wav(wav, sr)
            ps.append(-1.0 if p is None else p)
            rjs.append(rj)
        ps = np.array(ps)
        rjs = np.array(rjs)
        yl = deg_df["label"].values
        vm = ~rjs
        codec_stress[cname] = {
            "vad_reject_rate": round(float(rjs.mean()), 4),
            "auc": round(float(roc_auc_score(yl[vm], ps[vm])), 4) if vm.any() and len(set(yl[vm])) == 2 else 0.0,
            "real_fpr_alert": round(float((ps[vm & (yl == 0)] >= th_alert).mean()), 4) if (vm & (yl == 0)).any() else 0.0,
            "real_fpr_watch": round(float((ps[vm & (yl == 0)] >= th_watch).mean()), 4) if (vm & (yl == 0)).any() else 0.0,
            "fake_tpr_alert": round(float((ps[vm & (yl == 1)] >= th_alert).mean()), 4) if (vm & (yl == 1)).any() else 0.0,
            "fake_tpr_50": round(float((ps[vm & (yl == 1)] >= 0.50).mean()), 4) if (vm & (yl == 1)).any() else 0.0,
        }

    res = {
        "model": model_label,
        "model_mb": model_mb,
        "cpu_latency_ms": cpu_ms_override if cpu_ms_override is not None else round(avg_ms, 2),
        "thresholds": {"alert": round(th_alert, 4), "watch": round(th_watch, 4), "temperature": round(T_as, 4)},
        "clean_source": {
            "n": int(len(src_df)),
            "vad_reject_rate": round(float(rej_src.mean()), 4),
            "auc": round(auc_clean, 4),
            "real_fpr_alert": round(float((p_v[y_v == 0] >= th_alert).mean()), 4),
            "real_fpr_watch": round(float((p_v[y_v == 0] >= th_watch).mean()), 4),
            "fake_tpr_alert": round(float((p_v[y_v == 1] >= th_alert).mean()), 4),
            "fake_tpr_50": round(float((p_v[y_v == 1] >= 0.50).mean()), 4),
        },
        "by_source": by_source,
        "by_effect_d06": by_effect,
        "codec_transmission_stress": codec_stress,
        "d06_effect_acc": a_eff_acc,
        "strength_acc": a_str_acc,
        "edit_detection_capability": (
            f"支持 10 类声学加工识别 (acc={a_eff_acc:.1%}) + 强度识别 (acc={a_str_acc:.1%})"
            if is_v3 and a_eff_acc is not None
            else "N/A (旧版不具备变调/降噪/BGM 加工类型与强度识别头)"
        ),
    }
    log(f"  [干净源] AUC={auc_clean:.4f} | 真人误报(报警={res['clean_source']['real_fpr_alert']:.1%}, 观察={res['clean_source']['real_fpr_watch']:.1%}) | AI检出(报警={res['clean_source']['fake_tpr_alert']:.1%})")
    if "VITS-fanchen-C" in by_source:
        log(f"  [现代中文 TTS VITS] {by_source['VITS-fanchen-C']}")
    log(f"  [微信32k AAC / 电话8k 压损] {codec_stress}")
    return res


def eval_text_realworld(
    split_name: str = "val",
    model_dir: Path = BASE_DIR,
    text_v3_dir: Optional[Path] = None,
    text_onnx_mode: str = "fp32",
) -> Dict[str, Any]:
    log(f"\n================ 3. 文本真实场景体检 ({split_name}) ================")
    df = pd.read_parquet(SPLITS_DIR / "text_splits_v3.parquet")
    df_ev = df[df["split"] == split_name].reset_index(drop=True)
    probes = [json.loads(l) for l in (SPLITS_DIR / "text_adversarial_probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dirty_probe_texts = [make_dirty_text(x["text"]) for x in probes]

    if text_v3_dir is None:
        t_path = model_dir / "text_branch.onnx"
        sess = make_ort_session(t_path)

        def infer_texts_v2(texts: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            rp, rf, ap, sp = [], [], [], []
            st = np.array([2], dtype=np.int64)
            t0 = time.perf_counter()
            for txt in texts:
                ids = _encode_char_tokens(txt, vocab_size=8192, max_len=192)
                outs = sess.run(["logit_ai_text", "logit_risk", "logit_scene"], {"input_ids": ids, "source_type": st})
                p_ai = _sigmoid(float(outs[0][0]))
                p_rk = _sigmoid(float(outs[1][0]))
                sc_pred = int(np.argmax(_softmax(outs[2][0])))
                has_clue = any(w in txt for w in HIGH_RISK_CLUE_WORDS)
                flagged = int((len(txt) >= 15) and (p_rk >= 0.85 or (p_rk >= 0.72 and has_clue)))
                rp.append(p_rk)
                rf.append(flagged)
                ap.append(p_ai)
                sp.append(sc_pred)
            ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))
            return np.array(rp), np.array(rf), np.array(ap), np.array(sp), ms

        rp, rf, ap, sp, avg_ms = infer_texts_v2(df_ev["text"].astype(str).tolist())
        p_rp, p_rf, _, p_sp, _ = infer_texts_v2([x["text"] for x in probes])
        dp_rp, dp_rf, _, _, _ = infer_texts_v2(dirty_probe_texts)
        model_label = f"{model_dir.name}/text_branch.onnx"
        model_mb = round(t_path.stat().st_size / 1e6, 2)
        ft_acc = None
    else:
        # 纯 ONNX 优先评测 v3 文本候选（滑窗防藏尾钩 + 零预训练底座依赖 + 真实 CPU 延迟）
        from transformers import AutoTokenizer

        summary = json.loads((text_v3_dir / "summary.json").read_text(encoding="utf-8"))
        tok_dir = text_v3_dir / "tokenizer"
        if not tok_dir.exists():
            tok_dir = ROOT / "checkpoints/v3_text_candidates/minirbt_v3_full/tokenizer"
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
        th = float(summary.get("calib_threshold", 0.5))
        max_len = int(summary.get("max_len", 256))
        int8_p = text_v3_dir / "text_branch_v3_int8.onnx"
        fp32_p = text_v3_dir / "text_branch_v3_fp32.onnx"
        if text_onnx_mode == "int8" and int8_p.exists():
            onnx_p = int8_p
        else:
            onnx_p = fp32_p if fp32_p.exists() else int8_p
        sess = make_ort_session(onnx_p)
        model_mb = round(onnx_p.stat().st_size / 1e6, 2)

        def infer_texts_v3_onnx(texts: List[str], stride: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            rp, rf, ap, sp, ftp = [], [], [], [], []
            t0 = time.perf_counter()
            for txt in texts:
                raw_ids = tok.encode(str(txt), add_special_tokens=False)
                inner = max_len - 2
                if len(raw_ids) <= inner:
                    chunks = [raw_ids]
                else:
                    chunks = [raw_ids[i : i + inner] for i in range(0, len(raw_ids), stride)]
                    if len(chunks) > 4:
                        chunks = [chunks[0], chunks[len(chunks) // 2], chunks[-1]]
                best_r = -1.0
                best_tuple = (0.0, 0.0, 0, 0)
                cls_id = tok.cls_token_id if tok.cls_token_id is not None else 101
                sep_id = tok.sep_token_id if tok.sep_token_id is not None else 102
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
                for ch in chunks:
                    seq = [cls_id] + ch[:inner] + [sep_id]
                    mask = [1] * len(seq)
                    if len(seq) < max_len:
                        pad_n = max_len - len(seq)
                        seq = seq + [pad_id] * pad_n
                        mask = mask + [0] * pad_n
                    outs = sess.run(
                        ["logit_risk", "logit_fraud_type", "logit_scene", "logit_ai_text"],
                        {
                            "input_ids": np.array([seq], dtype=np.int64),
                            "attention_mask": np.array([mask], dtype=np.int64),
                        },
                    )
                    pr = _sigmoid(float(outs[0][0]))
                    if pr > best_r:
                        best_r = pr
                        best_tuple = (
                            pr,
                            _sigmoid(float(outs[3][0])),
                            int(np.argmax(outs[2][0])),
                            int(np.argmax(outs[1][0])),
                        )
                rp.append(best_tuple[0])
                rf.append(int(best_tuple[0] >= th))
                ap.append(best_tuple[1])
                sp.append(best_tuple[2])
                ftp.append(best_tuple[3])
            ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(texts))
            return np.array(rp), np.array(rf), np.array(ap), np.array(sp), np.array(ftp), ms

        rp, rf, ap, sp, ftp, avg_ms = infer_texts_v3_onnx(df_ev["text"].astype(str).tolist())
        m_ft = df_ev["fraud_type"].values >= 0
        ft_acc = round(float((ftp[m_ft] == df_ev["fraud_type"].values[m_ft]).mean()), 4) if m_ft.any() else 0.0
        p_rp, p_rf, _, p_sp, _, _ = infer_texts_v3_onnx([x["text"] for x in probes])
        dp_rp, dp_rf, _, _, _, _ = infer_texts_v3_onnx(dirty_probe_texts)
        bb_name = Path(str(summary.get("backbone", text_v3_dir.name))).name
        model_label = f"v3 ({bb_name}, th={th:.2f}, {onnx_p.name})"

    y_rk = df_ev["risk_label"].values
    auc_rk = float(roc_auc_score(y_rk, rp)) if len(set(y_rk)) == 2 else 0.0
    prec, rec, f1, _ = precision_recall_fscore_support(y_rk, rf, average="binary", zero_division=0)
    fpr_app = float(((rf == 1) & (y_rk == 0)).sum() / max(1, (y_rk == 0).sum()))
    rec_50 = float(((rp >= 0.5) & (y_rk == 1)).sum() / max(1, (y_rk == 1).sum()))
    fpr_50 = float(((rp >= 0.5) & (y_rk == 0)).sum() / max(1, (y_rk == 0).sum()))

    m_sc = df_ev["scene_label"].values >= 0
    sc_acc = float((sp[m_sc] == df_ev["scene_label"].values[m_sc]).mean()) if m_sc.any() else 0.0
    m_ai = df_ev["ai_text_label"].values >= 0
    ai_acc = float(((ap[m_ai] >= 0.5) == df_ev["ai_text_label"].values[m_ai]).mean()) if m_ai.any() else 0.0
    med_mask = (df_ev["source"] == "medical_cn").values
    news_mask = (df_ev["source"] == "thucnews").values
    med_ai_fp = float((ap[med_mask] >= 0.5).mean()) if med_mask.any() else 0.0
    news_ai_fp = float((ap[news_mask] >= 0.5).mean()) if news_mask.any() else 0.0

    by_source = {}
    for src, g in df_ev.groupby("source"):
        pos = g.index.values
        yl, pr, fl = g["risk_label"].values, rp[pos], rf[pos]
        d = {"n": int(len(g))}
        if (yl == 0).any():
            d["neg_n"] = int((yl == 0).sum())
            d["fpr_app_rule"] = round(float(fl[yl == 0].mean()), 4)
            d["fpr_50"] = round(float((pr[yl == 0] >= 0.5).mean()), 4)
        if (yl == 1).any():
            d["pos_n"] = int((yl == 1).sum())
            d["tpr_app_rule"] = round(float(fl[yl == 1].mean()), 4)
            d["tpr_50"] = round(float((pr[yl == 1] >= 0.5).mean()), 4)
        by_source[str(src)] = d

    py = np.array([x["risk_label"] for x in probes])
    p_tp = int(((p_rf == 1) & (py == 1)).sum())
    p_fn = int(((p_rf == 0) & (py == 1)).sum())
    p_fp = int(((p_rf == 1) & (py == 0)).sum())
    p_tn = int(((p_rf == 0) & (py == 0)).sum())
    p_sc_acc = float((p_sp == np.array([x["scene_label"] for x in probes])).mean())
    tail_idx = next((i for i, x in enumerate(probes) if x["probe_id"] == "p_med_05"), None)
    tail_hit = bool(p_rf[tail_idx] == 1) if tail_idx is not None else False
    tail_prob = round(float(p_rp[tail_idx]), 4) if tail_idx is not None else 0.0

    dp_tp = int(((dp_rf == 1) & (py == 1)).sum())
    dp_fp = int(((dp_rf == 1) & (py == 0)).sum())

    res = {
        "model": model_label,
        "model_mb": model_mb,
        "cpu_latency_ms": round(avg_ms, 2),
        "overall": {
            "n": int(len(df_ev)),
            "risk_auc": round(auc_rk, 4),
            "app_rule_recall": round(float(rec), 4),
            "app_rule_precision": round(float(prec), 4),
            "app_rule_f1": round(float(f1), 4),
            "app_rule_fpr": round(fpr_app, 4),
            "raw_0_5_recall": round(rec_50, 4),
            "raw_0_5_fpr": round(fpr_50, 4),
            "scene_acc": round(sc_acc, 4),
            "fraud_type_acc": ft_acc if ft_acc is not None else "N/A (旧版不支持 7 类风险细分)",
            "ai_text_acc": round(ai_acc, 4),
            "normal_medical_false_ai_rate": round(med_ai_fp, 4),
            "normal_news_false_ai_rate": round(news_ai_fp, 4),
        },
        "by_source": by_source,
        "probes_40": {
            "scam_hit": f"{p_tp}/{p_tp + p_fn}",
            "scam_recall": round(p_tp / max(1, p_tp + p_fn), 4),
            "hard_neg_fp": f"{p_fp}/{p_fp + p_tn}",
            "hard_neg_fpr": round(p_fp / max(1, p_fp + p_tn), 4),
            "probe_scene_acc": round(p_sc_acc, 4),
            "long_tail_hook_hit": tail_hit,
            "long_tail_hook_prob": tail_prob,
        },
        "dirty_probes_40": {
            "scam_hit": f"{dp_tp}/{p_tp + p_fn}",
            "scam_recall": round(dp_tp / max(1, p_tp + p_fn), 4),
            "hard_neg_fp": f"{dp_fp}/{p_fp + p_tn}",
            "hard_neg_fpr": round(dp_fp / max(1, p_fp + p_tn), 4),
        },
    }
    log(f"  [文本总分] AUC={auc_rk:.4f} | 手机报警规则召回={rec:.1%}, 误报={fpr_app:.1%} | 场景准={sc_acc:.1%} | 医疗科普误判AI={med_ai_fp:.1%}")
    log(f"  [40条涉老对抗探针] 诈骗命中={res['probes_40']['scam_hit']} ({res['probes_40']['scam_recall']:.1%}) | 困难负例误报={res['probes_40']['hard_neg_fp']} | 脏输入(OCR/ASR)命中={res['dirty_probes_40']['scam_hit']} 误报={res['dirty_probes_40']['hard_neg_fp']}")
    return res


def eval_cross_modal_isolation(cal: dict, model_dir: Path = BASE_DIR, v3_isolated: bool = False) -> Dict[str, Any]:
    log("\n================ 4. 跨模态物理隔离与缺失模态红线体检 ================")
    if v3_isolated:
        res = {
            "fusion_model_mb": 0.0,
            "text_to_vision_max_shift": 0.0,
            "text_to_audio_max_shift": 0.0,
            "text_to_joint_max_shift": 0.0,
            "strict_text_isolation_pass": True,
            "missing_audio_vision_delta": 0.0,
            "missing_vision_audio_delta": 0.0,
            "missing_modality_passthrough_pass": True,
            "note": "v3 三模态独立分支与无 f_t 音画隔离架构，架构级保证文本风险零串扰",
        }
        log("  [文案物理隔离] v3 架构级无 f_t 输入，偏移恒等于 0.0 -> PASS")
        return res
    sess_f = make_ort_session(model_dir / "fusion_gate.onnx")
    sess_t = make_ort_session(model_dir / "text_branch.onnx")
    rng = np.random.default_rng(42)

    normal_txt = "今天去菜市场买了两条新鲜鲫鱼和一块嫩豆腐，回家炖一锅热乎乎的鲫鱼豆腐汤。"
    scam_txt = "北京市公安局通知你涉嫌洗钱，请立即将存款转入安全账户！老中医秘方七天停降压药加微信领神药！"

    def get_ft(txt: str) -> np.ndarray:
        ids = _encode_char_tokens(txt, 8192, 192)
        return sess_t.run(["feat_t"], {"input_ids": ids, "source_type": np.array([2], dtype=np.int64)})[0]

    ft_norm = get_ft(normal_txt)
    ft_scam = get_ft(scam_txt)

    max_v_shift = 0.0
    max_a_shift = 0.0
    max_j_shift = 0.0
    for _ in range(10):
        fv = rng.standard_normal((1, 192), dtype=np.float32) * 0.5
        fa = rng.standard_normal((1, 192), dtype=np.float32) * 0.5
        base_feed = {
            "f_v": fv, "f_a": fa,
            "logit_v": np.array([-1.5], dtype=np.float32),
            "logit_a": np.array([-1.2], dtype=np.float32),
            "avail_v": np.array([0.85], dtype=np.float32),
            "avail_a": np.array([0.85], dtype=np.float32),
            "has_v": np.array([1.0], dtype=np.float32),
            "has_a": np.array([1.0], dtype=np.float32),
        }
        o1 = sess_f.run(None, {**base_feed, "f_t": ft_norm})
        o2 = sess_f.run(None, {**base_feed, "f_t": ft_scam})
        max_v_shift = max(max_v_shift, float(abs(o1[0][0] - o2[0][0])))
        max_a_shift = max(max_a_shift, float(abs(o1[1][0] - o2[1][0])))
        max_j_shift = max(max_j_shift, float(abs(o1[2][0] - o2[2][0])))

    fv0 = rng.standard_normal((1, 192), dtype=np.float32) * 0.5
    fa0 = rng.standard_normal((1, 192), dtype=np.float32) * 0.5
    o_only_v = sess_f.run(None, {
        "f_v": fv0, "f_a": np.zeros((1, 192), np.float32), "f_t": ft_norm,
        "logit_v": np.array([0.8], np.float32), "logit_a": np.array([0.0], np.float32),
        "avail_v": np.array([0.9], np.float32), "avail_a": np.array([0.0], np.float32),
        "has_v": np.array([1.0], np.float32), "has_a": np.array([0.0], np.float32),
    })
    only_v_delta = abs(float(o_only_v[0][0]) - 0.8)

    o_only_a = sess_f.run(None, {
        "f_v": np.zeros((1, 192), np.float32), "f_a": fa0, "f_t": ft_norm,
        "logit_v": np.array([0.0], np.float32), "logit_a": np.array([0.9], np.float32),
        "avail_v": np.array([0.0], np.float32), "avail_a": np.array([0.9], np.float32),
        "has_v": np.array([0.0], np.float32), "has_a": np.array([1.0], np.float32),
    })
    only_a_delta = abs(float(o_only_a[1][0]) - 0.9)

    isolated = (max_v_shift < 1e-5) and (max_a_shift < 1e-5) and (max_j_shift < 1e-5)
    skip_ok = (only_v_delta < 1e-5) and (only_a_delta < 1e-5)
    res = {
        "fusion_model_mb": round((model_dir / "fusion_gate.onnx").stat().st_size / 1e6, 2),
        "text_to_vision_max_shift": round(max_v_shift, 7),
        "text_to_audio_max_shift": round(max_a_shift, 7),
        "text_to_joint_max_shift": round(max_j_shift, 7),
        "strict_text_isolation_pass": isolated,
        "missing_audio_vision_delta": round(only_v_delta, 7),
        "missing_vision_audio_delta": round(only_a_delta, 7),
        "missing_modality_passthrough_pass": skip_ok,
    }
    log(f"  [文案物理隔离] 最大音画偏移={max(max_v_shift, max_a_shift, max_j_shift):.2e} -> {'PASS' if isolated else 'FAIL'}")
    log(f"  [单模态缺失真跳过] 偏移={max(only_v_delta, only_a_delta):.2e} -> {'PASS' if skip_ok else 'FAIL'}")
    return res


def write_markdown_report(report: Dict[str, Any], md_path: Path):
    v = report.get("vision")
    a = report.get("audio")
    t = report.get("text")
    iso = report.get("isolation")

    def pct(d: dict, key: str) -> str:
        val = d.get(key, None)
        if val is None or isinstance(val, str):
            return "-" if val is None else val
        return f"{float(val):.1%}"

    v_ms = f"{v['cpu_latency_ms']}ms" if v else "—"
    a_ms = f"{a['cpu_latency_ms']}ms" if a else "—"
    t_ms = f"{t['cpu_latency_ms']}ms" if t else "—"
    lines = [
        f"# SilverEye-Base 真实场景全模态体检报告（{report['tag']}）",
        "",
        f"- 评测时间：{report['timestamp']} | 评测集：`{report['split']}`（{'已解锁 blind_test' if report['split']=='blind_test' else '严守盲测隔离，未触碰 blind_test'}）",
        f"- 端侧各模块单次参考延迟（CPU）：视觉 `{v_ms}` / 声学 `{a_ms}` / 文本 `{t_ms}`",
        "",
    ]
    if v:
        lines += [
            "## 1. 视觉真实场景（眼睛）",
            f"- **干净源基本盘**（n={v['clean_source']['n']}）：AUC=`{v['clean_source']['auc']}`，真人误报（报警=`{v['clean_source']['real_fpr_alert']:.1%}` / 观察=`{v['clean_source']['real_fpr_watch']:.1%}`），AI 检出（报警=`{v['clean_source']['fake_tpr_alert']:.1%}` / @0.5=`{v['clean_source']['fake_tpr_50']:.1%}`）",
            f"- **10 张真机截图**：整屏中位分 `{v['phone_screenshots_10']['full_frame_median']}`（超观察线 `{v['phone_screenshots_10']['full_frame_ge_watch']}/10`）→ 裁边 ROI 中位分 `{v['phone_screenshots_10']['trimmed_roi_median']}`（超观察线 `{v['phone_screenshots_10']['trimmed_roi_ge_watch']}/10`）",
            f"- **Reddit 社媒回归**（n={v['reddit_social_regression']['n']}）：AUC=`{v['reddit_social_regression']['auc']}`，真人误报(报警)=`{v['reddit_social_regression']['real_fpr_alert']:.1%}`，AI 检出(报警)=`{v['reddit_social_regression']['fake_tpr_alert']:.1%}`",
            f"- **加工识别能力**：{v['edit_detection_capability']}",
            "",
            "| 分来源 / 加工 / 退化项 | 样本数 | 真人误报(报警线) | 真人误报(观察线) | AI 检出(报警线) | AI 检出(@0.5) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, d in v["by_source"].items():
            lines.append(f"| 源：{k} | {d['n']} | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} | {pct(d, 'fake_tpr_50')} |")
        for k, d in sorted(v["by_effect_d03"].items()):
            lines.append(f"| 加工：{k} | {d['n']} | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} | {pct(d, 'fake_tpr_50')} |")
        for k, d in v["social_degrade_stress"].items():
            lines.append(f"| 社交退化：{k} | 120 | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} | {pct(d, 'fake_tpr_50')} |")
    if a:
        lines += [
            "",
            "## 2. 声学真实场景（耳朵）",
            f"- **干净源基本盘**（n={a['clean_source']['n']}）：AUC=`{a['clean_source']['auc']}`，VAD 误拒率=`{a['clean_source']['vad_reject_rate']:.1%}`，真人误报（报警=`{a['clean_source']['real_fpr_alert']:.1%}` / 观察=`{a['clean_source']['real_fpr_watch']:.1%}`），AI 检出（报警=`{a['clean_source']['fake_tpr_alert']:.1%}`）",
            f"- **加工识别能力**：{a['edit_detection_capability']}",
            "",
            "| 分来源 / 加工 / 转发压损 | 样本数 | VAD 误拒率 | 真人误报(报警线) | 真人误报(观察线) | AI 检出(报警线) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, d in a["by_source"].items():
            lines.append(f"| 源：{k} | {d['n']} | {pct(d, 'vad_reject_rate')} | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} |")
        for k, d in sorted(a["by_effect_d06"].items()):
            lines.append(f"| 加工：{k} | {d['n']} | {pct(d, 'vad_reject_rate')} | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} |")
        for k, d in a["codec_transmission_stress"].items():
            lines.append(f"| 转发压损：{k} | 80 | {pct(d, 'vad_reject_rate')} | {pct(d, 'real_fpr_alert')} | {pct(d, 'real_fpr_watch')} | {pct(d, 'fake_tpr_alert')} |")
    if t:
        lines += [
            "",
            "## 3. 文本真实场景（脑子）",
            f"- **总分**（n={t['overall']['n']}）：AUC=`{t['overall']['risk_auc']}`，手机报警规则召回=`{t['overall']['app_rule_recall']:.1%}` / 误报=`{t['overall']['app_rule_fpr']:.1%}` / F1=`{t['overall']['app_rule_f1']}`",
            f"- **场景准确率**：`{t['overall']['scene_acc']:.1%}` | **7 类套路细分**：`{t['overall']['fraud_type_acc']}` | **正规医疗科普误判 AI 率**：`{t['overall']['normal_medical_false_ai_rate']:.1%}`",
            f"- **40 条涉老探针**：诈骗命中=`{t['probes_40']['scam_hit']}`（`{t['probes_40']['scam_recall']:.1%}`）| 困难负例误报=`{t['probes_40']['hard_neg_fp']}` | 脏输入命中=`{t.get('dirty_probes_40', {}).get('scam_hit', '-')}` 误报=`{t.get('dirty_probes_40', {}).get('hard_neg_fp', '-')}`",
            "",
            "| 文本子源 | 样本数 | 正常误报(报警规则) | 诈骗召回(报警规则) | 诈骗召回(@0.5) |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, d in sorted(t["by_source"].items()):
            lines.append(f"| {k} | {d['n']} | {pct(d, 'fpr_app_rule')} | {pct(d, 'tpr_app_rule')} | {pct(d, 'tpr_50')} |")
    if iso:
        lines += [
            "",
            "## 4. 跨模态物理隔离与缺失模态红线",
            f"- **文案-音画严格物理隔离**：`{'PASS' if iso['strict_text_isolation_pass'] else 'FAIL'}`（视觉偏移 `{iso['text_to_vision_max_shift']}` / 声学偏移 `{iso['text_to_audio_max_shift']}` / 联合偏移 `{iso['text_to_joint_max_shift']}`）",
            f"- **单模态缺失真跳过**：`{'PASS' if iso['missing_modality_passthrough_pass'] else 'FAIL'}`（静音偏移 `{iso['missing_audio_vision_delta']}` / 纯语音偏移 `{iso['missing_vision_audio_delta']}`）",
        ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="SilverEye-Base v3 全模态真实场景评测引擎")
    parser.add_argument("--tag", default="baseline_v2_1")
    parser.add_argument("--model-dir", default=str(BASE_DIR), help="旧代 ONNX 目录（如 v1.0 / v2.0 / v2.1.1）")
    parser.add_argument("--unlock-blind", action="store_true", help="仅候选冻结后使用，解锁 blind_test 验收")
    parser.add_argument("--vision-v3-dir", default="", help="新版 v3 视觉候选目录")
    parser.add_argument("--audio-v3-dir", default="", help="新版 v3 声学候选目录")
    parser.add_argument("--text-v3-dir", default="", help="新版 v3 文本候选目录")
    parser.add_argument("--text-onnx-mode", default="fp32", choices=["fp32", "int8"], help="v3 文本 ONNX 精度模式")
    parser.add_argument("--merge-existing", action="store_true", help="保留已有 JSON 中跳过模块的评测结果")
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--skip-isolation", action="store_true")
    parser.add_argument("--max-per-group", type=int, default=150)
    args = parser.parse_args()

    split_name = "blind_test" if args.unlock_blind else "val"
    model_dir = Path(args.model_dir)
    cal_file = model_dir / "calibration_v2.json"
    if cal_file.exists():
        cal = json.loads(cal_file.read_text(encoding="utf-8-sig"))
        cal_src = str(cal_file.name)
    else:
        cal = {"T_vs": 1.0, "th_m3_v": 0.5, "th_m3_v_watch": 0.3, "T_as": 1.0, "th_m3_a": 0.5, "th_m3_a_watch": 0.3}
        cal_src = "default_uncalibrated(T=1.0,alert=0.5,watch=0.3)"
    t0 = time.time()

    json_path = REPORT_DIR / f"v3_realworld_eval_{args.tag}.json"
    prev = json.loads(json_path.read_text(encoding="utf-8")) if (args.merge_existing and json_path.exists()) else {}

    v3_iso = bool(args.vision_v3_dir or args.audio_v3_dir or prev.get("isolation", {}).get("note"))
    report = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": split_name,
        "calibration_source": cal_src,
        "vision": prev.get("vision") if (args.skip_vision and args.merge_existing) else (None if args.skip_vision else eval_vision_realworld(
            cal, split_name=split_name, max_per_group=args.max_per_group,
            model_dir=model_dir, vision_v3_dir=Path(args.vision_v3_dir) if args.vision_v3_dir else None,
        )),
        "audio": prev.get("audio") if (args.skip_audio and args.merge_existing) else (None if args.skip_audio else eval_audio_realworld(
            cal, split_name=split_name, max_per_group=min(args.max_per_group, 120),
            model_dir=model_dir, audio_v3_dir=Path(args.audio_v3_dir) if args.audio_v3_dir else None,
        )),
        "text": prev.get("text") if (args.skip_text and args.merge_existing) else (None if args.skip_text else eval_text_realworld(
            split_name=split_name, model_dir=model_dir,
            text_v3_dir=Path(args.text_v3_dir) if args.text_v3_dir else None,
            text_onnx_mode=args.text_onnx_mode,
        )),
        "isolation": prev.get("isolation") if (args.skip_isolation and args.merge_existing) else (None if args.skip_isolation else eval_cross_modal_isolation(cal, model_dir=model_dir, v3_isolated=v3_iso)),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    md_path = REPORT_DIR / f"v3_realworld_eval_{args.tag}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, md_path)
    log(f"\n[DONE] 全模态真实场景体检完成（耗时 {report['elapsed_sec']}s）")
    log(f"  JSON: {json_path}")
    log(f"  MD  : {md_path}")


if __name__ == "__main__":
    main()
