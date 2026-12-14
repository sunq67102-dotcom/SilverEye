"""
银龄慧眼（SilverEye-Base）本地纯 ONNX 端侧推理引擎。
直接加载训练导出并校验通过的 4 个端侧 ONNX 子图（共 27.55 MB FP32）：
  - vision_branch.onnx  (画面合成检测 + 质量门控)
  - audio_branch.onnx   (声音合成检测 + 质量门控)
  - text_branch.onnx    (5 类场景 + AI 文案 + 涉老诈骗/误导风险，与音画严格物理隔离)
  - fusion_gate.onnx    (音画质量门控协同融合 + 缺失模态真跳过)
支持任意短视频（.mp4/.mov/.mkv/.webm）、图片、音频、文本及桌面屏幕实时截取检测。
"""
import base64
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from PIL import Image, ImageGrab, ImageOps

from .env_config import CHECKPOINT_DIR, REPORT_DIR

SCENE_LABELS = {
    0: "新闻资讯",
    1: "带货消费",
    2: "医疗健康",
    3: "金融财经",
    4: "娱乐生活",
}

TARGET_SR = 16000
N_MELS = 80
AUDIO_FRAMES = 300
MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (np.sum(e) + 1e-12)


def _encode_char_tokens(text: str, vocab_size: int = 8192, max_len: int = 192) -> np.ndarray:
    ids = np.zeros((1, max_len), dtype=np.int64)
    text = (text or "").strip()
    if not text:
        return ids
    ids[0, 0] = 1
    for i, ch in enumerate(text[: max_len - 1]):
        h = int(hashlib.md5(ch.encode("utf-8")).hexdigest()[:8], 16)
        ids[0, i + 1] = 2 + (h % (vocab_size - 2))
    return ids


def _compute_vision_quality_vec(im_rgb: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    """100% 复现训练期 5 维视觉质量特征 q_v（laplacian, blockiness, brightness, contrast, entropy）。"""
    # 与清洗一致：先将最大边对齐到 <=512 再算质量指标
    w, h = im_rgb.size
    if max(w, h) > 512:
        sc = 512.0 / float(max(w, h))
        im_q = im_rgb.resize((max(96, int(round(w * sc))), max(96, int(round(h * sc)))), Image.Resampling.BICUBIC)
    else:
        im_q = im_rgb
    arr = np.asarray(im_q, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gh, gw = gray.shape
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gray_f = gray.astype(np.float32)
    if gh >= 16 and gw >= 16:
        v_diff = np.abs(gray_f[:, 7::8][:, :-1] - gray_f[:, 8::8][:, : gray_f[:, 7::8][:, :-1].shape[1]])
        h_diff = np.abs(gray_f[7::8, :][:-1, :] - gray_f[8::8, :][: gray_f[7::8, :][:-1, :].shape[0], :])
        in_v = np.abs(np.diff(gray_f, axis=1)).mean() + 1e-6
        in_h = np.abs(np.diff(gray_f, axis=0)).mean() + 1e-6
        blockiness = float(0.5 * (v_diff.mean() / in_v + h_diff.mean() / in_h))
    else:
        blockiness = 1.0
    brightness = float(gray_f.mean() / 255.0)
    contrast = float(gray_f.std() / 255.0)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-9)
    entropy = float(-(prob[prob > 0] * np.log2(prob[prob > 0])).sum())

    q = np.array(
        [
            np.log1p(max(0.0, lap_var)) / 8.0,
            min(3.0, max(0.0, blockiness)) / 3.0,
            brightness,
            contrast,
            entropy / 6.0,
        ],
        dtype=np.float32,
    )
    q = np.clip(q, 0.0, 2.0)[None, :]
    raw = {
        "sharpness_lap": round(lap_var, 1),
        "blockiness": round(blockiness, 3),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "entropy": round(entropy, 2),
    }
    return q, raw


def _pil_to_input_tensor(im_rgb: Image.Image, img_size: int = 224) -> np.ndarray:
    im_r = im_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
    x = np.asarray(im_r, dtype=np.float32) / 255.0
    x = (x - MEAN_RGB) / STD_RGB
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)


def _pil_to_thumb_b64(im_rgb: Image.Image, max_w: int = 240) -> str:
    im_c = im_rgb.copy()
    im_c.thumbnail((max_w, max_w), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im_c.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_audio_windows_and_quality(wav: np.ndarray, sr: int, max_windows: int = 4) -> Tuple[List[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """复现训练期声学 VAD 去静音 + RMS 响度归一 + 5 维质量向量 q_a + 最多 4 段 3s 滑窗特征。"""
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    wav = np.nan_to_num(wav.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raw_dur = len(wav) / float(TARGET_SR)
    if len(wav) < int(0.8 * TARGET_SR) or float(np.max(np.abs(wav))) < 1e-4:
        return [], None, {"has_voice": False, "reason": "静音或音频过短（<0.8秒）", "raw_dur_sec": round(raw_dur, 2)}

    frame_len, hop_len = 400, 160
    rms_frames = librosa.feature.rms(y=wav, frame_length=frame_len, hop_length=hop_len, center=False)[0]
    if len(rms_frames) < 10:
        return [], None, {"has_voice": False, "reason": "无有效音频帧", "raw_dur_sec": round(raw_dur, 2)}

    n_floor = float(np.percentile(rms_frames, 15)) + 1e-7
    s_level = float(np.percentile(rms_frames, 85)) + 1e-7
    active_thresh = max(n_floor * 2.3, s_level * 0.12, 1e-4)
    active_idx = np.where(rms_frames >= active_thresh)[0]
    if len(active_idx) == 0:
        return [], None, {"has_voice": False, "reason": "未检测到有效人声能量", "raw_dur_sec": round(raw_dur, 2)}

    st_s = max(0, int(active_idx[0] * hop_len) - int(0.05 * sr))
    ed_s = min(len(wav), int((active_idx[-1] + 1) * hop_len + frame_len) + int(0.05 * sr))
    trimmed = wav[st_s:ed_s]

    rms_t = librosa.feature.rms(y=trimmed, frame_length=frame_len, hop_length=hop_len, center=False)[0]
    nf_t = float(np.percentile(rms_t, 15)) + 1e-7
    sl_t = float(np.percentile(rms_t, 85)) + 1e-7
    snr_db = float(np.clip(20.0 * np.log10(sl_t / nf_t), -5.0, 50.0))
    speech_ratio = float((rms_t >= max(nf_t * 2.2, sl_t * 0.12, 1e-4)).mean())
    dur_sec = float(len(trimmed) / sr)
    speech_dur_sec = float(dur_sec * speech_ratio)

    if speech_dur_sec < 0.8:
        return [], None, {
            "has_voice": False,
            "reason": f"有效人声仅 {speech_dur_sec:.2f}s（<0.8s），已按缺失模态真跳过",
            "raw_dur_sec": round(raw_dur, 2),
            "speech_dur_sec": round(speech_dur_sec, 2),
        }

    # RMS 响度归一至 -20 dBFS
    cur_rms = float(np.sqrt(np.mean(trimmed**2)) + 1e-8)
    trimmed = trimmed * (0.1 / cur_rms)
    mx = float(np.max(np.abs(trimmed)))
    if mx > 0.98:
        trimmed = trimmed * (0.98 / mx)

    spec_bw = float(librosa.feature.spectral_bandwidth(y=trimmed[: TARGET_SR * 12], sr=sr, n_fft=512, hop_length=256).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y=trimmed[: TARGET_SR * 12], frame_length=512, hop_length=256).mean())

    q_a = np.clip(
        np.array(
            [
                min(6.0, max(0.0, speech_dur_sec)) / 6.0,
                speech_ratio,
                (snr_db + 5.0) / 55.0,
                min(8000.0, max(0.0, spec_bw)) / 8000.0,
                min(0.5, max(0.0, zcr)) / 0.5,
            ],
            dtype=np.float32,
        ),
        0.0,
        2.0,
    )[None, :]

    # 均匀切出最多 max_windows 个 3 秒片段分别提特征
    win_len = int(3.0 * TARGET_SR)
    n_tot = len(trimmed)
    chunks: List[np.ndarray] = []
    if n_tot <= win_len:
        reps = (win_len // max(1, n_tot)) + 1
        chunks.append(np.tile(trimmed, reps)[:win_len])
    else:
        n_win = min(max_windows, max(1, int(np.ceil(n_tot / win_len))))
        starts = np.linspace(0, n_tot - win_len, n_win, dtype=int)
        for s in starts:
            chunks.append(trimmed[s : s + win_len])

    specs: List[np.ndarray] = []
    for ch in chunks:
        mel = librosa.feature.melspectrogram(y=ch, sr=TARGET_SR, n_fft=512, hop_length=160, win_length=400, n_mels=N_MELS, fmin=20, fmax=7600)
        log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        d1 = librosa.feature.delta(log_mel, order=1)
        d2 = librosa.feature.delta(log_mel, order=2)
        feat = np.stack([log_mel, d1, d2], axis=0).astype(np.float32)
        t = feat.shape[-1]
        if t < AUDIO_FRAMES:
            feat = np.pad(feat, ((0, 0), (0, 0), (0, AUDIO_FRAMES - t)), mode="edge")
        elif t > AUDIO_FRAMES:
            feat = feat[:, :, :AUDIO_FRAMES]
        specs.append(feat[None, :, :, :])

    meta = {
        "has_voice": True,
        "raw_dur_sec": round(raw_dur, 2),
        "speech_dur_sec": round(speech_dur_sec, 2),
        "speech_ratio": round(speech_ratio, 3),
        "snr_db": round(snr_db, 1),
        "spec_bandwidth_hz": round(spec_bw, 0),
        "windows_analyzed": len(specs),
    }
    return specs, q_a, meta


class SilverEyeONNXEngine:
    """加载全部 4 个端侧 ONNX 子图与实测校准阈值，执行短视频/图/音/文一站式鉴伪。"""

    def __init__(self, onnx_dir: Optional[Path] = None, summary_path: Optional[Path] = None):
        self.onnx_dir = Path(onnx_dir) if onnx_dir else (CHECKPOINT_DIR / "onnx_export")
        self.summary_path = Path(summary_path) if summary_path else (REPORT_DIR / "full_train_summary.json")
        self.ffmpeg = shutil.which("ffmpeg") or r"D:\tools\ffmpeg\bin\ffmpeg.exe"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        self.sess_v = ort.InferenceSession(str(self.onnx_dir / "vision_branch.onnx"), sess_options=opts, providers=providers)
        self.sess_a = ort.InferenceSession(str(self.onnx_dir / "audio_branch.onnx"), sess_options=opts, providers=providers)
        self.sess_t = ort.InferenceSession(str(self.onnx_dir / "text_branch.onnx"), sess_options=opts, providers=providers)
        self.sess_f = ort.InferenceSession(str(self.onnx_dir / "fusion_gate.onnx"), sess_options=opts, providers=providers)

        # 读取真实校准温度与双线阈值（高置信红线 + 温和观察线）
        self.cal: Dict[str, float] = {
            "T_vs": 1.25, "T_as": 1.25, "T_vg": 1.25, "T_ag": 1.25, "T_j": 1.25,
            "th_m1_avg": 0.55, "th_m2_v": 0.85, "th_m2_a": 0.85,
            "th_m3_v": 0.85, "th_m3_a": 0.85,
            "th_m3_v_watch": 0.58, "th_m3_a_watch": 0.58,
        }
        self.model_version = "SilverEye-Base v2"
        self.param_summary: Dict[str, Any] = {}
        if self.summary_path.exists():
            try:
                js = json.loads(self.summary_path.read_text(encoding="utf-8"))
                if "calibration" in js:
                    self.cal.update(js["calibration"])
                if "model_version" in js:
                    self.model_version = str(js["model_version"])
                if "params" in js:
                    self.param_summary = js["params"]
            except Exception:
                pass

    def _run_vision_image(self, im_rgb: Image.Image) -> Dict[str, Any]:
        """
        V2 视觉双视角推理：整图缩放视角 + 中心原生高清局部裁切视角（防止高分辨率竖屏图缩 224 丢失微纹理）。
        当原图短边 >= 320px 时自动启用原生高清局部视角，融合取 0.45*full + 0.55*max(full, crop)。
        """
        q_v, raw_q = _compute_vision_quality_vec(im_rgb)
        x_full = _pil_to_input_tensor(im_rgb)
        feat_full, logit_full, avail_full = self.sess_v.run(["feat_v", "logit_v", "avail_v"], {"img": x_full, "q_v": q_v})
        lv_full = float(logit_full[0])
        prob_full = _sigmoid(lv_full / self.cal["T_vs"])

        w, h = im_rgb.size
        lv_final = lv_full
        feat_final = feat_full
        avail_final = float(avail_full[0])
        prob_crop: Optional[float] = None

        if min(w, h) >= 320:
            crop_side = max(224, int(min(w, h) * 0.55))
            x0 = max(0, (w - crop_side) // 2)
            # 略微偏中上（更易覆盖短视频主播面部区域）
            y0 = max(0, int((h - crop_side) * 0.42))
            im_crop = im_rgb.crop((x0, y0, x0 + crop_side, y0 + crop_side))
            q_c, _ = _compute_vision_quality_vec(im_crop)
            x_crop = _pil_to_input_tensor(im_crop)
            feat_crop, logit_crop, avail_crop = self.sess_v.run(["feat_v", "logit_v", "avail_v"], {"img": x_crop, "q_v": q_c})
            lv_crop = float(logit_crop[0])
            prob_crop = _sigmoid(lv_crop / self.cal["T_vs"])
            # 若高清局部捕获到更强的 AI 微伪影，提升权重但保持稳健防单视角偶发误报
            lv_final = 0.45 * lv_full + 0.55 * max(lv_full, lv_crop)
            feat_final = 0.5 * (feat_full + feat_crop)
            avail_final = 0.5 * (avail_final + float(avail_crop[0]))

        prob = _sigmoid(lv_final / self.cal["T_vs"])
        return {
            "feat_v": feat_final,
            "logit_v": lv_final,
            "prob_v_single": prob,
            "prob_full": prob_full,
            "prob_crop": prob_crop,
            "avail_v": avail_final,
            "quality": raw_q,
        }

    def _run_text(self, text: str) -> Optional[Dict[str, Any]]:
        txt = (text or "").strip()
        if not txt:
            return None
        ids = _encode_char_tokens(txt)
        st = np.array([2], dtype=np.int64)
        feat_t, l_ai, l_rk, l_sc = self.sess_t.run(
            ["feat_t", "logit_ai_text", "logit_risk", "logit_scene"],
            {"input_ids": ids, "source_type": st},
        )
        probs_sc = _softmax(l_sc[0])
        top_sc = int(np.argmax(probs_sc))
        too_short_for_ai = len(txt) < 15
        p_ai = None if too_short_for_ai else round(_sigmoid(float(l_ai[0])), 4)
        p_risk = round(_sigmoid(float(l_rk[0])), 4)
        return {
            "feat_t": feat_t,
            "char_len": len(txt),
            "scene_id": top_sc,
            "scene_name": SCENE_LABELS.get(top_sc, "其他"),
            "scene_conf": round(float(probs_sc[top_sc]), 4),
            "scene_probs": {SCENE_LABELS[i]: round(float(probs_sc[i]), 4) for i in range(len(probs_sc))},
            "ai_text_prob": p_ai,
            "ai_text_note": "文本不足 15 字，依据边界规范不强判 AI 生成" if too_short_for_ai else None,
            "risk_prob": p_risk,
            "risk_flagged": bool(p_risk >= 0.55),
        }

    def _fuse_and_advise(
        self,
        vis_agg: Optional[Dict[str, Any]],
        aud_agg: Optional[Dict[str, Any]],
        txt_res: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        has_v = 1.0 if vis_agg is not None else 0.0
        has_a = 1.0 if aud_agg is not None else 0.0

        f_v = vis_agg["feat_v"].astype(np.float32) if has_v else np.zeros((1, 192), dtype=np.float32)
        f_a = aud_agg["feat_a"].astype(np.float32) if has_a else np.zeros((1, 192), dtype=np.float32)
        f_t = txt_res["feat_t"].astype(np.float32) if txt_res is not None else np.zeros((1, 192), dtype=np.float32)

        lv_in = np.array([vis_agg["logit_v"] if has_v else 0.0], dtype=np.float32)
        la_in = np.array([aud_agg["logit_a"] if has_a else 0.0], dtype=np.float32)
        av_in = np.array([vis_agg["avail_v"] if has_v else 0.0], dtype=np.float32)
        aa_in = np.array([aud_agg["avail_a"] if has_a else 0.0], dtype=np.float32)
        hv_in = np.array([has_v], dtype=np.float32)
        ha_in = np.array([has_a], dtype=np.float32)

        ref_lv, ref_la, j_l = self.sess_f.run(
            ["refined_logit_v", "refined_logit_a", "joint_logit"],
            {"f_v": f_v, "f_a": f_a, "f_t": f_t, "logit_v": lv_in, "logit_a": la_in, "avail_v": av_in, "avail_a": aa_in, "has_v": hv_in, "has_a": ha_in},
        )

        pv_s = _sigmoid(float(lv_in[0]) / self.cal["T_vs"]) if has_v else None
        pa_s = _sigmoid(float(la_in[0]) / self.cal["T_as"]) if has_a else None
        pv_g = _sigmoid(float(ref_lv[0]) / self.cal["T_vg"]) if has_v else None
        pa_g = _sigmoid(float(ref_la[0]) / self.cal["T_ag"]) if has_a else None
        pj = _sigmoid(float(j_l[0]) / self.cal["T_j"]) if (has_v and has_a) else None

        # 分别按严格校准红线（稳健 5% FPR 高置信报警）与自动校准观察线（Watch）分级
        th_v_hi = self.cal["th_m3_v"]
        th_a_hi = self.cal["th_m3_a"]
        th_v_watch = float(self.cal.get("th_m3_v_watch", min(0.55, th_v_hi * 0.72)))
        th_a_watch = float(self.cal.get("th_m3_a_watch", min(0.55, th_a_hi * 0.72)))
        v_alert = bool(pv_g is not None and pv_g >= th_v_hi)
        a_alert = bool(pa_g is not None and pa_g >= th_a_hi)
        v_warn = bool(pv_g is not None and th_v_watch <= pv_g < th_v_hi)
        a_warn = bool(pa_g is not None and th_a_watch <= pa_g < th_a_hi)

        # M1 简单平均对比（展示“仅配音合成 / 仅画面合成”会不会被平均掩盖）
        m1_avg = round(0.5 * (pv_s + pa_s), 4) if (pv_s is not None and pa_s is not None) else None
        m1_alert = bool(m1_avg is not None and m1_avg >= self.cal["th_m1_avg"])

        # 生成适老化大白话风险提示卡（方向 E 落地）
        if v_alert and a_alert:
            level = "high"
            headline = "高度疑似 AI 全合成内容（画面与配音均异常）"
            advice = "这条视频的画面和配音都检测到明显 AI 合成痕迹，请千万不要轻信其中推荐的保健品、理财投资或中奖领钱信息！"
        elif a_alert and not v_alert:
            level = "high"
            headline = "警惕：画面似实拍，但配音高度疑似 AI 合成！"
            advice = "人物或场景可能是盗用的真实视频，但声音高度疑似 AI 配音（常见于冒充医生、专家或亲友带货/诈骗），切勿转账或下单！"
        elif v_alert and not a_alert:
            level = "high"
            headline = "警惕：画面高度疑似 AI 生成或换脸！"
            advice = "画面人物或场景检测到明显 AI 生成/换脸特征，即便声音听起来像真人，也请核实发布者真实身份，谨防假专家与假新闻！"
        elif v_warn or a_warn:
            level = "medium"
            headline = "发现轻度 AI 合成特征，建议谨慎核实"
            advice = "检测到一定程度的合成或重度美颜/变声痕迹（未达高危红线），如涉及花钱、领福利或健康建议，请先和家人商量核实。"
        else:
            level = "low"
            headline = "未见明显 AI 合成痕迹"
            advice = "音画检测整体符合常规实拍特征。但仍请留意：真人出镜也可能存在夸大宣传，切勿轻信高收益理财与包治百病神药。"

        if txt_res and txt_res.get("risk_flagged"):
            if level == "low":
                level = "medium"
            advice += f" 【文案预警】识别为「{txt_res['scene_name']}」类内容且含高风险营销/诱导话术（风险分 {int(txt_res['risk_prob']*100)}%），请格外提高警惕！"

        return {
            "verdict_level": level,
            "headline": headline,
            "elder_advice": advice,
            "has_vision": bool(has_v),
            "has_audio": bool(has_a),
            "vision_prob_single": round(pv_s, 4) if pv_s is not None else None,
            "audio_prob_single": round(pa_s, 4) if pa_s is not None else None,
            "vision_prob_gated": round(pv_g, 4) if pv_g is not None else None,
            "audio_prob_gated": round(pa_g, 4) if pa_g is not None else None,
            "joint_prob": round(pj, 4) if pj is not None else None,
            "vision_threshold": round(th_v_hi, 4),
            "audio_threshold": round(th_a_hi, 4),
            "vision_watch_threshold": round(th_v_watch, 4),
            "audio_watch_threshold": round(th_a_watch, 4),
            "model_version": self.model_version,
            "m1_simple_avg": m1_avg,
            "m1_alert": m1_alert,
            "m2_split_alert": bool((pv_s is not None and pv_s >= self.cal["th_m2_v"]) or (pa_s is not None and pa_s >= self.cal["th_m2_a"])),
            "m3_gated_alert": bool(v_alert or a_alert),
            "vision_alert": v_alert,
            "audio_alert": a_alert,
        }

    def analyze_image(self, img_bytes: bytes, text: str = "") -> Dict[str, Any]:
        t0 = time.time()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(img_bytes))).convert("RGB")
        v_res = self._run_vision_image(im)
        t_res = self._run_text(text)
        fusion = self._fuse_and_advise(v_res, None, t_res)
        return {
            "media_type": "image",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "summary": fusion,
            "vision_detail": {
                "frames": [{
                    "idx": 1, "time_sec": 0.0, "prob": round(v_res["prob_v_single"], 4),
                    "prob_full": round(v_res["prob_full"], 4),
                    "prob_crop": round(v_res["prob_crop"], 4) if v_res["prob_crop"] is not None else None,
                    "thumb": _pil_to_thumb_b64(im),
                }],
                "quality": v_res["quality"],
                "avail_weight": round(v_res["avail_v"], 3),
            },
            "audio_detail": {"has_voice": False, "reason": "纯图片输入，声学分支真跳过（零计算）"},
            "text_detail": {k: v for k, v in t_res.items() if k != "feat_t"} if t_res else None,
        }

    def analyze_audio_file(self, audio_path: Path, text: str = "") -> Dict[str, Any]:
        t0 = time.time()
        # 若非 WAV/FLAC（如 mp3/m4a），先用 ffmpeg 转 16kHz 单声道 WAV
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "norm.wav"
            try:
                wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            except Exception:
                subprocess.run(
                    [self.ffmpeg, "-y", "-i", str(audio_path), "-ac", "1", "-ar", str(TARGET_SR), str(wav_p)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
                wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)

        specs, q_a, a_meta = _extract_audio_windows_and_quality(wav, sr, max_windows=4)
        aud_agg = None
        win_scores = []
        if specs and q_a is not None:
            feats, logits, avails = [], [], []
            for i, sp in enumerate(specs):
                fa, la, aa = self.sess_a.run(["feat_a", "logit_a", "avail_a"], {"spec": sp, "q_a": q_a})
                feats.append(fa)
                lv = float(la[0])
                logits.append(lv)
                avails.append(float(aa[0]))
                win_scores.append({"idx": i + 1, "prob": round(_sigmoid(lv / self.cal["T_as"]), 4)})
            # 取 75% 分位 logit（稳健抵抗单窗纯音乐/停顿干扰）
            agg_logit = float(np.percentile(logits, 75))
            aud_agg = {
                "feat_a": np.mean(feats, axis=0),
                "logit_a": agg_logit,
                "avail_a": float(np.mean(avails)),
            }
            a_meta["windows"] = win_scores
            a_meta["avail_weight"] = round(aud_agg["avail_a"], 3)

        t_res = self._run_text(text)
        fusion = self._fuse_and_advise(None, aud_agg, t_res)
        return {
            "media_type": "audio",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "summary": fusion,
            "vision_detail": None,
            "audio_detail": a_meta,
            "text_detail": {k: v for k, v in t_res.items() if k != "feat_t"} if t_res else None,
        }

    def analyze_video_file(self, video_path: Path, text: str = "", max_frames: int = 8) -> Dict[str, Any]:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. 用 OpenCV 均匀抽取最多 max_frames 帧
            cap = cv2.VideoCapture(str(video_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur_sec = total_f / max(1.0, fps) if total_f > 0 else 0.0

            frames_pil: List[Tuple[float, Image.Image]] = []
            if total_f > 0:
                idxs = np.linspace(max(0, int(total_f * 0.05)), max(0, int(total_f * 0.95)), min(max_frames, total_f), dtype=int)
                for fi in sorted(set(int(x) for x in idxs)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        frames_pil.append((round(fi / max(1.0, fps), 2), Image.fromarray(rgb)))
            else:
                # 兜底顺序读
                k = 0
                while len(frames_pil) < max_frames:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if k % 15 == 0:
                        frames_pil.append((round(k / max(1.0, fps), 2), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
                    k += 1
            cap.release()

            # 2. 用 FFmpeg 提取 16kHz 单声道音轨（无音轨时自动容错跳过）
            wav_p = td_p / "audio.wav"
            has_audio_track = False
            try:
                proc = subprocess.run(
                    [self.ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(TARGET_SR), "-t", "60", str(wav_p)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
                has_audio_track = proc.returncode == 0 and wav_p.exists() and wav_p.stat().st_size > 2000
            except Exception:
                has_audio_track = False

            # 3. 逐帧视觉推理
            vis_agg = None
            frame_details = []
            if frames_pil:
                f_vecs, v_logits, v_avails = [], [], []
                for idx_i, (ts, im) in enumerate(frames_pil, 1):
                    vr = self._run_vision_image(im)
                    f_vecs.append(vr["feat_v"])
                    v_logits.append(vr["logit_v"])
                    v_avails.append(vr["avail_v"])
                    frame_details.append({
                        "idx": idx_i,
                        "time_sec": ts,
                        "prob": round(vr["prob_v_single"], 4),
                        "prob_full": round(vr["prob_full"], 4),
                        "prob_crop": round(vr["prob_crop"], 4) if vr["prob_crop"] is not None else None,
                        "thumb": _pil_to_thumb_b64(im, max_w=220),
                        "sharpness": vr["quality"]["sharpness_lap"],
                    })
                # 75% 分位 logit 汇总（防单帧黑屏/转场拉低，也不因单帧偶然噪声误报）
                vis_agg = {
                    "feat_v": np.mean(f_vecs, axis=0),
                    "logit_v": float(np.percentile(v_logits, 75)),
                    "avail_v": float(np.mean(v_avails)),
                }

            # 4. 声学多窗推理（无有效人声时真跳过）
            aud_agg = None
            a_meta: Dict[str, Any] = {"has_voice": False, "reason": "视频无音轨，声学分支真跳过"}
            if has_audio_track:
                wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
                specs, q_a, a_meta = _extract_audio_windows_and_quality(wav, sr, max_windows=4)
                if specs and q_a is not None:
                    a_vecs, a_logits, a_avails, win_scores = [], [], [], []
                    for wi, sp in enumerate(specs, 1):
                        fa, la, aa = self.sess_a.run(["feat_a", "logit_a", "avail_a"], {"spec": sp, "q_a": q_a})
                        a_vecs.append(fa)
                        lv = float(la[0])
                        a_logits.append(lv)
                        a_avails.append(float(aa[0]))
                        win_scores.append({"idx": wi, "prob": round(_sigmoid(lv / self.cal["T_as"]), 4)})
                    aud_agg = {
                        "feat_a": np.mean(a_vecs, axis=0),
                        "logit_a": float(np.percentile(a_logits, 75)),
                        "avail_a": float(np.mean(a_avails)),
                    }
                    a_meta["windows"] = win_scores
                    a_meta["avail_weight"] = round(aud_agg["avail_a"], 3)

        t_res = self._run_text(text)
        fusion = self._fuse_and_advise(vis_agg, aud_agg, t_res)
        return {
            "media_type": "video",
            "video_duration_sec": round(dur_sec, 1),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "summary": fusion,
            "vision_detail": {
                "frames": frame_details,
                "avail_weight": round(vis_agg["avail_v"], 3) if vis_agg else 0.0,
            } if vis_agg else None,
            "audio_detail": a_meta,
            "text_detail": {k: v for k, v in t_res.items() if k != "feat_t"} if t_res else None,
        }

    def analyze_screen_capture(self, center_crop: bool = True, text: str = "") -> Dict[str, Any]:
        """一键截取当前电脑屏幕（可选居中裁出短视频播放区）进行实时画面鉴伪！"""
        im = ImageGrab.grab().convert("RGB")
        if center_crop:
            w, h = im.size
            # 去掉上下任务栏/地址栏边缘，取中间核心内容区 72%
            im = im.crop((int(w * 0.14), int(h * 0.10), int(w * 0.86), int(h * 0.88)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        res = self.analyze_image(buf.getvalue(), text=text)
        res["media_type"] = "screen_capture"
        return res
