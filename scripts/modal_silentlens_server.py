# -*- coding: utf-8 -*-
"""
静鉴 · SilentLens v3.6.1 Modal Serverless GPU 云端全模态推理微服务
=================================================================
核心特性：
  1. 100% 模型计算全云端化（NVIDIA L4 GPU）：
     - vision_branch.onnx   (DINOv2-S FP16 + 16×16 局部伪造热力图 + 10 类后期，CUDA 批推理 ~5ms)
     - video_temporal.onnx  (Motion-Decoupled Temporal-Diff v3.5，按 session_id 维护同镜头 4-8 帧队列，<1ms)
     - silero_vad.onnx      (人声门控 + 15ms 交叉淡化无接缝人声提纯)
     - audio_branch.onnx    (v3.5.1-mid WavLM-6L + 24 槽 125ms 热力图 + 局部门控防毛刺 + 强 BGM 阻尼)
     - RapidOCR (PP-OCRv4)  (每帧同步高精度中文文字框检测与识别，产出原屏荧光坐标)
     - Faster-Whisper small (L4 GPU FP16 同步高质量带标点中文口播转写，~40ms)
     - text_branch.onnx     (MiniRBT v3.5 WordPiece 滑窗 + 词级荧光笔圈词 + 段落上下文复核)
  2. 极致省钱 Serverless 弹性：
     - `min_containers=0`, `scaledown_window=180`：空闲 3 分钟自动缩容为 0，零闲置费用！
  3. 端云协议 1:1 对齐 Android `FullDetectionReport`：
     - Android 切入「云端模式」后本地零 ONNX 推理、零手机发热，所有 UI/悬浮胶囊/荧光笔/24 槽热力条/无级震动无缝复用！

部署命令：
  modal volume create silentlens-v36-models
  modal volume put --force silentlens-v36-models android/app/src/main/assets/models/silvereye /silvereye
  modal deploy scripts/modal_silentlens_server.py
"""

# 注意：不启用 future annotations，确保 FastAPI 局部路由参数（Request/Header）直接绑定真实类型对象

import base64
import gzip
import io
import json
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "silentlens-cloud-v36"
VOLUME_NAME = "silentlens-v36-models"
DEFAULT_CLOUD_TOKEN = "sl-modal-v36-silentlens-2026"

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# 镜像内集成 CUDA 12 运行库 + ONNX Runtime GPU 1.22 + RapidOCR (PP-OCRv4) + Faster-Whisper + FastAPI
cloud_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "torch==2.6.0",
        "onnxruntime-gpu==1.22.0",
        "numpy<2.2",
        "opencv-python-headless>=4.10",
        "pillow>=10.4",
        "fastapi[standard]>=0.115",
        "pydantic>=2.8",
        "rapidocr-onnxruntime>=1.4.0",
        "faster-whisper>=1.1.0",
    )
)

# ==================== 静态词表与中文标签（与 Android 端 1:1 对齐） ====================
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
VISION_EFFECT_CN = [
    "无明显后期", "轻度磨皮美颜", "中度磨皮美颜", "重度磨皮美颜",
    "滤镜调色", "贴纸装饰", "瘦脸变形", "锐化增强", "背景虚化", "字幕压损", "复合视觉后期",
]
VISION_STRENGTH_CN = ["轻度", "中度", "重度"]
AUDIO_EFFECT_CN = [
    "无明显后期", "升调变声", "降调变声", "轻度降噪", "重度降噪",
    "背景音乐 BGM", "空间混响", "变速处理", "音色均衡", "人声增强", "复合音频后期",
]
AUDIO_STRENGTH_CN = ["轻度", "重度"]
HIGH_RISK_CLUE_WORDS = [
    "根治", "断根", "包治百病", "祖传秘方", "特效药", "一疗程", "停药", "偏方", "降压药",
    "稳赚不赔", "内幕消息", "内部消息", "涨停板", "高息返利", "翻倍收益", "带单", "VIP群", "免费领股",
    "中奖", "手续费", "保证金", "解冻费", "验证码", "安全账户", "公检法", "通缉", "涉嫌洗钱",
    "加微信", "加V", "私信领", "免费领钱", "补贴申领", "点击下方链接", "下载指定", "扫码领", "限时免费领",
    "验证帐号", "验证账号", "高风险帐号", "高风险账号", "自动注销", "数据泄漏", "数据泄露",
    "非法行为", "不同IP", "异地登录", "24小时内", "账户维护", "确认您的资料", "冻结账户", "立即验证",
]
UI_NOISE_PHRASES = [
    "搜你想看的", "全屏观看", "相关搜索", "发条评论，和大家一起讨论", "发条评论，说说你的感受",
    "分享你此刻的想法", "留下你的友善评论吧", "有爱评论，说点儿好听的", "有什么想法，展开说说",
    "个人观点，仅供参考", "疑似使用了 AI 生成技术，请谨慎甄别", "疑似使用了AI生成技术，请谨慎甄别",
    "屏幕共享中", "去汽水听", "听抖音", "拍同款", "查看原图", "AI处理",
    "开发者：", "版本号：", "功能 | 权限 | 隐私 | 备案",
    "团购", "商城", "首页", "消息", "展开", "章节", "下一章", "动图", "图文", "文字", "应用",
]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x))))))


def _softmax(arr):
    import numpy as np

    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a
    m = float(np.max(a))
    e = np.exp(np.clip(a - m, -40.0, 40.0))
    return e / (float(np.sum(e)) + 1e-12)


def _clean_short_video_ui_noise(raw: str) -> str:
    if not raw or not raw.strip():
        return ""
    s = raw
    for p in UI_NOISE_PHRASES:
        s = s.replace(p, " ")
    s = re.sub(r"@[\w\u4E00-\u9FA5·\-]+", " ", s)
    s = re.sub(r"\b\d{1,2}:\d{2}\b", " ", s)
    s = re.sub(r"\b\d+(\.\d+)?[万wWkK+]?\b", " ", s)
    s = re.sub(r"(^|\s)(搜索|直播|关注|推荐|体验|我|弹)(\s|$)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _count_cn(s: str) -> int:
    return sum(1 for ch in s if "\u4e00" <= ch <= "\u9fa5")


def _find_clue_words(text: str) -> List[str]:
    if not text:
        return []
    low = text.lower()
    seen = []
    for w in HIGH_RISK_CLUE_WORDS:
        if w.lower() in low and w not in seen:
            seen.append(w)
    return seen


class SimpleWordPieceTokenizer:
    """与 Android TextTokenizer.kt 1:1 对齐的 21,128 词中文 BERT WordPiece 分词器。"""

    def __init__(self, vocab_path: Path):
        self.vocab: Dict[str, int] = {}
        self.id_to_tok: List[str] = []
        with vocab_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                self.vocab[tok] = idx
                self.id_to_tok.append(tok)
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        cp = ord(ch)
        return (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF
        )

    def _tokenize(self, text: str) -> List[int]:
        out: List[int] = []
        buf = []

        def flush_buf():
            if not buf:
                return
            word = "".join(buf).lower()
            buf.clear()
            if word in self.vocab:
                out.append(self.vocab[word])
                return
            start = 0
            n = len(word)
            sub_ids = []
            while start < n:
                end = n
                cur = None
                while start < end:
                    sub = word[start:end]
                    if start > 0:
                        sub = "##" + sub
                    if sub in self.vocab:
                        cur = self.vocab[sub]
                        break
                    end -= 1
                if cur is None:
                    sub_ids = [self.unk_id]
                    break
                sub_ids.append(cur)
                start = end
            out.extend(sub_ids)

        for ch in text:
            if ch.isspace():
                flush_buf()
            elif self._is_cjk(ch) or (not ch.isalnum()):
                flush_buf()
                out.append(self.vocab.get(ch.lower(), self.unk_id))
            else:
                buf.append(ch)
        flush_buf()
        return out

    def encode_sliding_windows(self, text: str, max_len: int = 256, stride: int = 128):
        import numpy as np

        toks = self._tokenize(text)
        if not toks:
            return []
        body_max = max_len - 2
        windows = []
        st = 0
        while st < len(toks):
            seg = toks[st : st + body_max]
            ids = [self.cls_id] + seg + [self.sep_id]
            mask = [1] * len(ids)
            if len(ids) < max_len:
                pad_n = max_len - len(ids)
                ids.extend([self.pad_id] * pad_n)
                mask.extend([0] * pad_n)
            windows.append((
                np.asarray([ids], dtype=np.int64),
                np.asarray([mask], dtype=np.int64),
            ))
            if st + body_max >= len(toks):
                break
            st += stride
            if len(windows) >= 4:
                break
        return windows

    def extract_ai_phrases(self, input_ids, attention_mask, token_logits, prob_threshold: float = 0.56, max_phrases: int = 6) -> List[str]:
        ids = input_ids[0].tolist()
        mask = attention_mask[0].tolist()
        logits = token_logits.reshape(-1).tolist()
        n = min(len(ids), len(mask), len(logits))
        phrases: List[Tuple[str, float]] = []
        cur_chars: List[str] = []
        cur_scores: List[float] = []

        def flush():
            if not cur_chars:
                return
            p = "".join(cur_chars).strip()
            sc = sum(cur_scores) / max(1, len(cur_scores))
            cur_chars.clear()
            cur_scores.clear()
            if len(p) >= 2 and _count_cn(p) >= 1:
                phrases.append((p, sc))

        for i in range(n):
            if mask[i] == 0:
                flush()
                break
            tid = ids[i]
            if tid in (self.pad_id, self.cls_id, self.sep_id, self.unk_id):
                flush()
                continue
            prob = _sigmoid(logits[i])
            if prob >= prob_threshold:
                tok = self.id_to_tok[tid] if 0 <= tid < len(self.id_to_tok) else ""
                if tok.startswith("##"):
                    tok = tok[2:]
                if tok and not tok.startswith("["):
                    cur_chars.append(tok)
                    cur_scores.append(prob)
                else:
                    flush()
            else:
                flush()
        flush()
        phrases.sort(key=lambda x: x[1], reverse=True)
        out = []
        for p, _ in phrases:
            if p not in out:
                out.append(p)
            if len(out) >= max_phrases:
                break
        return out


@app.cls(
    gpu="L4",
    region="us-west",
    routing_region="us-west",
    image=cloud_image,
    volumes={"/models": model_volume},
    scaledown_window=180,
    min_containers=0,
    timeout=120,
)
@modal.concurrent(max_inputs=12)
class SilentLensCloudService:
    @modal.enter()
    def load_models(self):
        import numpy as np
        import onnxruntime as ort
        import torch
        from faster_whisper import WhisperModel
        from rapidocr_onnxruntime import RapidOCR

        # 预载 PyTorch CUDA/cuDNN 共享库，保证 ORT 1.22 CUDAExecutionProvider 零报错启用
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        torch_lib = Path(torch.__file__).resolve().parent.parent / "nvidia"
        if torch_lib.exists():
            libs = [str(p) for p in torch_lib.glob("*/lib") if p.is_dir()]
            os.environ["LD_LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])

        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.token = os.environ.get("SILENTLENS_CLOUD_TOKEN", DEFAULT_CLOUD_TOKEN)

        model_dir = Path("/models/silvereye")
        cal_p = model_dir / "calibration_v3.json"
        self.calib = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {}
        # 强制使用 v3.6.1 抗误报稳健校准下限
        self.calib.setdefault("T_vs", 2.1)
        self.calib.setdefault("T_as", 1.35)
        self.calib.setdefault("T_vt", 0.75)
        self.calib.setdefault("th_m3_v", 0.913)
        self.calib.setdefault("th_m3_a", 0.72)
        self.calib.setdefault("th_m3_v_watch", 0.76)
        self.calib.setdefault("th_m3_a_watch", 0.52)
        self.calib.setdefault("th_vt_watch", 0.86)
        self.calib.setdefault("th_vt_alert", 0.94)
        self.calib.setdefault("th_text_risk", 0.72)

        cuda_provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]

        def _make_sess(path: Path, use_cuda: bool = True):
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if not use_cuda:
                so.intra_op_num_threads = 2
            return ort.InferenceSession(str(path), sess_options=so, providers=cuda_provs if use_cuda else ["CPUExecutionProvider"])

        self.sess_v = _make_sess(model_dir / "vision_branch.onnx", use_cuda=True)
        self.sess_vt = _make_sess(model_dir / "video_temporal.onnx", use_cuda=True)
        self.sess_a = _make_sess(model_dir / "audio_branch.onnx", use_cuda=True)
        self.sess_t = _make_sess(model_dir / "text_branch.onnx", use_cuda=False)
        self.sess_vad = _make_sess(model_dir / "silero_vad.onnx", use_cuda=False)
        self.tokenizer = SimpleWordPieceTokenizer(model_dir / "vocab.txt")

        self.v_out_names = [o.name for o in self.sess_v.get_outputs()]
        self.vt_out_names = [o.name for o in self.sess_vt.get_outputs()]
        self.a_out_names = [o.name for o in self.sess_a.get_outputs()]
        self.t_out_names = [o.name for o in self.sess_t.get_outputs()]

        # PP-OCRv4 云端同步文字定位引擎
        self.ocr = RapidOCR()

        # Faster-Whisper small 缓存至持久化 Volume（首次自动下载，后续冷启动秒加载）
        whisper_dir = Path("/models/whisper_cache")
        whisper_dir.mkdir(parents=True, exist_ok=True)
        compute_type = "float16" if torch.cuda.is_available() else "int8"
        self.whisper = WhisperModel(
            "small",
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type=compute_type,
            download_root=str(whisper_dir),
        )
        try:
            model_volume.commit()
        except Exception:
            pass

        # 预热 GPU，消除首帧抖动（video_temporal.onnx 固化 T=8，不足 8 帧按训练口径尾帧补齐）
        self.sess_v.run(None, {"img": np.zeros((1, 3, 224, 224), dtype=np.float32)})
        self.sess_vt.run(None, {"seq_feat": np.zeros((1, 8, 268), dtype=np.float32)})
        self.sess_a.run(None, {"wav": np.zeros((1, 48000), dtype=np.float32)})

        # 客户端多会话同镜头视频时序状态池（按 session_id 隔离，自动淘汰过期会话）
        self.sessions_lock = threading.Lock()
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.stage_pool = ThreadPoolExecutor(max_workers=3)
        self.aux_pool = ThreadPoolExecutor(max_workers=2)
        self.loaded_models = [
            f"vision_branch.onnx ({self.sess_v.get_providers()[0]})",
            f"video_temporal.onnx ({self.sess_vt.get_providers()[0]})",
            f"audio_branch.onnx ({self.sess_a.get_providers()[0]})",
            "silero_vad.onnx (CPU)",
            "text_branch.onnx (MiniRBT v3.5 Token-HL)",
            "RapidOCR PP-OCRv4 (Async-Live / Sync-File)",
            f"Faster-Whisper small ({compute_type}, Async-Live / Sync-File)",
        ]

    # ---------- 会话状态管理 ----------
    def _get_session(self, sid: str) -> Dict[str, Any]:
        import numpy as np

        now = time.time()
        with self.sessions_lock:
            # 清理 10 分钟不活跃会话
            stale = [k for k, v in self.sessions.items() if now - v.get("ts", 0) > 600]
            for k in stale:
                self.sessions.pop(k, None)
            st = self.sessions.get(sid)
            if st is None:
                st = {
                    "ts": now,
                    "epoch": 0,
                    "temporal_q": deque(maxlen=8),
                    "prev_px": None,
                    "last_shot_sig": None,
                    "temporal_high_streak": 0,
                    "subtitles": deque(maxlen=4),
                    "rolling_subtitle": "",
                    "audio_ring": np.zeros(0, dtype=np.float32),
                    "audio_ring_ts": 0.0,
                    "cached_ocr": None,
                    "last_ocr_ts": 0.0,
                    "ocr_running": False,
                    "cached_asr": None,
                    "last_asr_ts": 0.0,
                    "asr_running": False,
                }
                self.sessions[sid] = st
            else:
                st["ts"] = now
            return st

    def _reset_session(self, sid: str) -> None:
        with self.sessions_lock:
            self.sessions.pop(sid, None)

    def _append_rolling_subtitle(self, st: Dict[str, Any], chunk: str) -> str:
        clean = chunk.strip()
        if len(clean) < 2:
            return st.get("rolling_subtitle", "")
        segs: deque = st["subtitles"]
        if segs:
            last = segs[-1]
            if last == clean or last.endswith(clean):
                return st["rolling_subtitle"]
            if clean.find(last) >= 0:
                segs.pop()
                segs.append(clean)
            else:
                max_ov = min(12, len(last), len(clean))
                ov = 0
                for L in range(max_ov, 1, -1):
                    if last.endswith(clean[:L]):
                        ov = L
                        break
                appended = clean[ov:] if ov > 0 else clean
                if appended.strip():
                    segs.append(appended if ov > 0 else f"，{appended}")
        else:
            segs.append(clean)
        joined = "".join(segs).lstrip("， ")
        st["rolling_subtitle"] = f"…{joined[-95:]}" if len(joined) > 96 else joined
        return st["rolling_subtitle"]

    # ---------- 视觉预处理 & 推理 ----------
    @staticmethod
    def _decode_b64_rgb(b64_str: str):
        import numpy as np
        from PIL import Image

        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    @staticmethod
    def _rgb_to_chw(rgb):
        import cv2
        import numpy as np

        im = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        return ((im.transpose(2, 0, 1) - mean) / std).astype(np.float32)

    @staticmethod
    def _compute_shot_sig(rgb):
        import cv2
        import numpy as np

        tiny = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA)
        gray = (0.299 * tiny[:, :, 0] + 0.587 * tiny[:, :, 1] + 0.114 * tiny[:, :, 2]).reshape(-1) / 255.0
        hist = []
        for ch in range(3):
            h = np.bincount((tiny[:, :, ch].reshape(-1) >> 4), minlength=16).astype(np.float32) / 256.0
            hist.append(h)
        return np.concatenate([gray.astype(np.float32), *hist], axis=0)

    @staticmethod
    def _compute_shot_cut_score(prev_sig, cur_sig) -> float:
        import numpy as np

        if prev_sig is None or cur_sig is None or prev_sig.shape != cur_sig.shape:
            return 0.0
        layout_diff = float(np.mean(np.abs(prev_sig[:256] - cur_sig[:256])))
        hist_diff = min(1.0, float(np.sum(np.abs(prev_sig[256:] - cur_sig[256:]))) / 6.0)
        damped = layout_diff * 0.65 if hist_diff < 0.10 else layout_diff
        return float(min(1.0, max(0.55 * damped + 0.45 * hist_diff, hist_diff * 0.92)))

    @staticmethod
    def _extract_px_frame(rgb):
        import cv2
        import numpy as np

        g = cv2.cvtColor(cv2.resize(rgb, (64, 64)), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lap = cv2.Laplacian(g, cv2.CV_32F)
        c32 = cv2.resize(rgb, (32, 32)).reshape(-1, 3)
        h = np.concatenate([np.bincount(c32[:, ch] >> 4, minlength=16).astype(np.float32) / len(c32) for ch in range(3)])
        return (g, lap, h)

    @staticmethod
    def _compute_px_diff_stats(prev_px, cur_px):
        import numpy as np

        g_cur, lap_cur, h_cur = cur_px
        if prev_px is None:
            return np.array([0.0, 0.0, 0.0, float(np.mean(np.abs(lap_cur))), float(np.std(lap_cur)), 0.0, 1.0], dtype=np.float32)
        g_prev, lap_prev, h_prev = prev_px
        diff = np.abs(g_cur - g_prev)
        lap_diff = np.abs(lap_cur - lap_prev)
        hist_drift = float(np.sum(np.abs(h_cur - h_prev))) / 6.0
        blocks = diff.reshape(4, 16, 4, 16).mean(axis=(1, 3))
        blk_ratio = float(min(8.0, float(np.max(blocks)) / (float(np.mean(blocks)) + 1e-4))) / 8.0
        return np.array([
            float(np.mean(diff)), float(np.std(diff)), float(np.percentile(diff, 95)),
            float(np.mean(lap_diff)), float(np.std(lap_diff)), hist_drift, blk_ratio,
        ], dtype=np.float32)

    @staticmethod
    def _build_feat_268(feat_v, logit_v: float, patch_map_probs, px_stats):
        import numpy as np

        out = np.zeros(268, dtype=np.float32)
        out[:256] = feat_v[:256]
        out[256] = float(logit_v)
        if patch_map_probs is not None and len(patch_map_probs) == 256:
            pm = np.asarray(patch_map_probs, dtype=np.float32)
            top40 = float(np.mean(np.sort(pm)[-40:]))
            out[257:261] = [float(np.mean(pm)), float(np.max(pm)), top40, float(np.std(pm))]
        out[261:268] = px_stats[:7]
        return out

    def _run_vision_batch(self, rgbs: List[Any]):
        import numpy as np

        x = np.stack([self._rgb_to_chw(im) for im in rgbs], axis=0).astype(np.float32)
        outs = self.sess_v.run(None, {"img": x})
        m = {name: val for name, val in zip(self.v_out_names, outs)}
        feats = np.asarray(m["feat_v"], dtype=np.float32)
        logits = np.asarray(m["logit_source"], dtype=np.float32).reshape(-1)
        effs = np.asarray(m["logit_effect"], dtype=np.float32)
        strs = np.asarray(m["logit_strength"], dtype=np.float32)
        pmaps = np.asarray(m["patch_risk_map"], dtype=np.float32) if "patch_risk_map" in m else None
        results = []
        for i in range(len(rgbs)):
            pm = None
            if pmaps is not None:
                pm_flat = pmaps[i].reshape(-1)
                pm = (1.0 / (1.0 + np.exp(-np.clip(pm_flat, -30.0, 30.0)))).astype(np.float32)
            # 简易清晰度权重
            g = rgbs[i].mean(axis=2) / 255.0
            avail = float(min(1.0, max(0.55, 0.65 + 0.35 * float(np.std(g)))))
            results.append({
                "feat": feats[i],
                "logit": float(logits[i]),
                "eff_probs": _softmax(effs[i]),
                "str_probs": _softmax(strs[i]),
                "patch_map": pm,
                "avail": avail,
            })
        return results

    def _infer_video_temporal(self, seq_list: List[Any]) -> Optional[Dict[str, Any]]:
        import numpy as np

        if len(seq_list) < 4:
            return None
        sl = list(seq_list[-8:])
        valid_len = len(sl)
        # 严格对齐训练数据增强口径：4..7 帧使用尾帧重复补齐至固定 T=8，确保 Transformer Reshape 节点 100% 稳定
        while len(sl) < 8:
            sl.append(sl[-1])
        x = np.stack(sl, axis=0)[None].astype(np.float32)  # [1, 8, 268]
        outs = self.sess_vt.run(None, {"seq_feat": x})
        m = {name: val for name, val in zip(self.vt_out_names, outs)}
        logit = float(np.asarray(m["logit_temporal"]).reshape(-1)[0])
        t_vt = float(self.calib.get("T_vt", 0.75))
        prob = _sigmoid(logit / t_vt)
        fam_raw = np.asarray(m["frame_anomaly_map"]).reshape(-1)[:valid_len]
        fam = [_sigmoid(float(v) / t_vt) for v in fam_raw]
        return {"logit": logit, "prob": prob, "frameAnomalyMap": fam, "frameCount": valid_len}

    def _analyze_vision_live_or_video(self, frames_b64: List[str], frame_times: List[float], media_elements: List[Dict[str, Any]], media_type: str, session_st: Optional[Dict[str, Any]]):
        import numpy as np

        if not frames_b64:
            return None, 0.0

        t_vs = float(self.calib.get("T_vs", 2.1))
        rgbs = [self._decode_b64_rgb(b) for b in frames_b64]

        # 离线多帧视频（>=2 帧）：批量 GPU 一次性跑完全部帧 + 自动跑 Temporal-Diff v3.5！
        if len(rgbs) >= 2:
            batch_out = self._run_vision_batch(rgbs)
            logits = [o["logit"] for o in batch_out]
            avails = [o["avail"] for o in batch_out]
            eff_avg = np.mean([o["eff_probs"] for o in batch_out], axis=0)
            str_avg = np.mean([o["str_probs"] for o in batch_out], axis=0)
            eff_id = int(np.argmax(eff_avg))
            eff_conf = float(eff_avg[eff_id])
            str_id = int(np.argmax(str_avg))

            # Burst-Aware 局部连续 2 帧 + P75 聚合
            p75 = float(np.percentile(logits, 75))
            best_pair = max(0.5 * (logits[i] + logits[i + 1]) for i in range(len(logits) - 1))
            agg_logit = max(p75, best_pair)

            # 同步抽取 268 维特征序列跑 Temporal-Diff v3.5
            vt_out = None
            if len(rgbs) >= 4:
                prev_px = None
                seq_feats = []
                for rgb, o in zip(rgbs, batch_out):
                    cur_px = self._extract_px_frame(rgb)
                    px_stats = self._compute_px_diff_stats(prev_px, cur_px)
                    prev_px = cur_px
                    seq_feats.append(self._build_feat_268(o["feat"], o["logit"], o["patch_map"], px_stats))
                vt_out = self._infer_video_temporal(seq_feats)

            frame_details = []
            for idx, o in enumerate(batch_out):
                t_sec = frame_times[idx] if idx < len(frame_times) else float(idx)
                p_s = _sigmoid(o["logit"] / t_vs)
                frame_details.append({"index": idx + 1, "timeSec": t_sec, "probSingle": p_s, "probFull": p_s, "probCrop": None})

            top_eff = sorted([(VISION_EFFECT_CN[i], float(eff_avg[i])) for i in range(len(VISION_EFFECT_CN))], key=lambda x: x[1], reverse=True)[:3]
            return {
                "available": True,
                "logitV": agg_logit,
                "probSingle": _sigmoid(agg_logit / t_vs),
                "availWeight": float(np.mean(avails)),
                "usedDualView": False,
                "frames": frame_details,
                "pageElements": [],
                "effectId": eff_id,
                "effectName": VISION_EFFECT_CN[eff_id],
                "effectConf": eff_conf,
                "strengthName": VISION_STRENGTH_CN[str_id] if eff_id > 0 else "",
                "topEffects": [[k, v] for k, v in top_eff],
                "temporalAvailable": vt_out is not None,
                "temporalProb": vt_out["prob"] if vt_out else None,
                "temporalLogit": vt_out["logit"] if vt_out else None,
                "temporalFrameCount": vt_out["frameCount"] if vt_out else len(rgbs),
                "temporalFrameAnomalyMap": vt_out["frameAnomalyMap"] if vt_out else None,
            }, 0.0

        # 单帧实时模式（live_guard / image）：GPU 批量一次扫全元素 + 双视角高清裁切 + 同镜头时序队列
        full_rgb = rgbs[0]
        H, W = full_rgb.shape[:2]
        shot_cut_score = 0.0
        if session_st is not None and media_type == "live_guard":
            cur_sig = self._compute_shot_sig(full_rgb)
            shot_cut_score = self._compute_shot_cut_score(session_st.get("last_shot_sig"), cur_sig)
            session_st["last_shot_sig"] = cur_sig
            if shot_cut_score >= 0.34:
                session_st["temporal_q"].clear()
                session_st["prev_px"] = None
                session_st["temporal_high_streak"] = 0

        # 组装元素裁剪框（无 DOM 框时回退整图）
        boxes = media_elements[:8] if media_elements else [{
            "normLeft": 0.0, "normTop": 0.0, "normRight": 1.0, "normBottom": 1.0,
            "areaRatio": 1.0, "centerWeight": 1.0, "classHint": "FullFrame", "stableKey": "cloud_main",
        }]
        # 单主视频占比 >= 0.30 只扫主画面
        boxes.sort(key=lambda b: float(b.get("areaRatio", 0.5)) * float(b.get("centerWeight", 1.0)), reverse=True)
        if len(boxes) > 1 and float(boxes[0].get("areaRatio", 0.0)) >= 0.30:
            boxes = boxes[:1]

        crops = []
        valid_boxes = []
        for b in boxes:
            x0 = max(0, min(W - 16, int(float(b.get("normLeft", 0.0)) * W)))
            y0 = max(0, min(H - 16, int(float(b.get("normTop", 0.0)) * H)))
            x1 = max(x0 + 16, min(W, int(float(b.get("normRight", 1.0)) * W)))
            y1 = max(y0 + 16, min(H, int(float(b.get("normBottom", 1.0)) * H)))
            crops.append(full_rgb[y0:y1, x0:x1])
            valid_boxes.append(b)

        # 单框时在 GPU 上白嫖高清中心裁剪双视角（一次 batch=2，几乎零额外耗时！）
        use_dual = len(crops) == 1 and min(crops[0].shape[0], crops[0].shape[1]) >= 260
        if use_dual:
            ch, cw = crops[0].shape[:2]
            side = max(224, int(min(ch, cw) * 0.55))
            cx0 = max(0, (cw - side) // 2)
            cy0 = max(0, int((ch - side) * 0.42))
            crop_center = crops[0][cy0 : cy0 + side, cx0 : cx0 + side]
            batch_out = self._run_vision_batch([crops[0], crop_center])
            full_o, crop_o = batch_out[0], batch_out[1]
            elem_outs = [{
                "feat": 0.5 * (full_o["feat"] + crop_o["feat"]),
                "logit": 0.45 * full_o["logit"] + 0.55 * max(full_o["logit"], crop_o["logit"]),
                "eff_probs": 0.5 * (full_o["eff_probs"] + crop_o["eff_probs"]),
                "str_probs": 0.5 * (full_o["str_probs"] + crop_o["str_probs"]),
                "patch_map": full_o["patch_map"],
                "avail": 0.5 * (full_o["avail"] + crop_o["avail"]),
                "p_full": _sigmoid(full_o["logit"] / t_vs),
                "p_crop": _sigmoid(crop_o["logit"] / t_vs),
            }]
        else:
            raw_outs = self._run_vision_batch(crops)
            elem_outs = [{**o, "p_full": _sigmoid(o["logit"] / t_vs), "p_crop": None} for o in raw_outs]

        raw_ws = [
            max(0.01, float(b.get("areaRatio", 0.5))) * float(b.get("centerWeight", 1.0)) * max(0.25, o["avail"])
            for b, o in zip(valid_boxes, elem_outs)
        ]
        w_sum = sum(raw_ws) + 1e-6
        norm_ws = [w / w_sum for w in raw_ws]

        page_elements = []
        frame_details = []
        w_logit = 0.0
        w_avail = 0.0
        peak_logit = -1e9
        for i, (b, o, w) in enumerate(zip(valid_boxes, elem_outs, norm_ws)):
            l = o["logit"]
            p = _sigmoid(l / t_vs)
            w_logit += l * w
            w_avail += o["avail"] * w
            if l > peak_logit:
                peak_logit = l
            hint = str(b.get("classHint", ""))
            lbl = "视频" if any(k in hint.lower() for k in ("video", "surface", "texture", "player")) else "画面"
            # 实时模式下仅当存在疑似伪造风险 (>=0.45) 时才回传 256 维热力图，节省 ~2KB/帧 JSON 体积
            need_patch = (media_type != "live_guard") or (p >= 0.45)
            page_elements.append({
                "index": i + 1,
                "normLeft": round(float(b.get("normLeft", 0.0)), 4),
                "normTop": round(float(b.get("normTop", 0.0)), 4),
                "normRight": round(float(b.get("normRight", 1.0)), 4),
                "normBottom": round(float(b.get("normBottom", 1.0)), 4),
                "areaRatio": round(float(b.get("areaRatio", 1.0)), 4),
                "weight": round(float(w), 4),
                "prob": round(p, 4),
                "logit": round(l, 4),
                "label": lbl,
                "stableKey": str(b.get("stableKey", "")),
                "availWeight": round(o["avail"], 4),
                "patchRiskMap": [round(float(v), 3) for v in o["patch_map"].tolist()] if (need_patch and o["patch_map"] is not None) else None,
            })
            frame_details.append({"index": i + 1, "timeSec": 0.0, "probSingle": p, "probFull": o["p_full"], "probCrop": o["p_crop"]})

        agg_logit = elem_outs[0]["logit"] if len(elem_outs) == 1 else (0.45 * w_logit + 0.55 * max(w_logit, peak_logit))
        eff_avg = np.mean([o["eff_probs"] for o in elem_outs], axis=0)
        str_avg = np.mean([o["str_probs"] for o in elem_outs], axis=0)
        eff_id = int(np.argmax(eff_avg))
        eff_conf = float(eff_avg[eff_id])
        str_id = int(np.argmax(str_avg))
        top_eff = sorted([(VISION_EFFECT_CN[i], float(eff_avg[i])) for i in range(len(VISION_EFFECT_CN))], key=lambda x: x[1], reverse=True)[:3]

        # 实时同镜头视频时序复核（单视频模式满 4~8 帧即自动调用 Motion-Decoupled Temporal-Diff v3.5）
        vt_out = None
        vt_frame_cnt = 0
        if session_st is not None and media_type == "live_guard" and len(elem_outs) == 1:
            cur_px = self._extract_px_frame(full_rgb)
            px_stats = self._compute_px_diff_stats(session_st.get("prev_px"), cur_px)
            session_st["prev_px"] = cur_px
            feat268 = self._build_feat_268(elem_outs[0]["feat"], elem_outs[0]["logit"], elem_outs[0]["patch_map"], px_stats)
            session_st["temporal_q"].append(feat268)
            vt_frame_cnt = len(session_st["temporal_q"])
            if vt_frame_cnt >= 4:
                vt_out = self._infer_video_temporal(list(session_st["temporal_q"]))
                if vt_out is not None:
                    th_vt_alert = float(self.calib.get("th_vt_alert", 0.94))
                    if vt_out["prob"] >= th_vt_alert:
                        session_st["temporal_high_streak"] = session_st.get("temporal_high_streak", 0) + 1
                    else:
                        session_st["temporal_high_streak"] = 0
                    # 连续 2 窗确认防单次时序误报
                    if vt_out["prob"] >= th_vt_alert and session_st["temporal_high_streak"] < 2:
                        vt_out["prob"] = min(vt_out["prob"], th_vt_alert - 0.02)
        elif session_st is not None and len(elem_outs) >= 2:
            session_st["temporal_q"].clear()
            session_st["prev_px"] = None
            session_st["temporal_high_streak"] = 0

        return {
            "available": True,
            "logitV": agg_logit,
            "probSingle": _sigmoid(agg_logit / t_vs),
            "availWeight": w_avail,
            "usedDualView": use_dual,
            "frames": frame_details,
            "pageElements": page_elements,
            "effectId": eff_id,
            "effectName": VISION_EFFECT_CN[eff_id],
            "effectConf": eff_conf,
            "strengthName": VISION_STRENGTH_CN[str_id] if eff_id > 0 else "",
            "topEffects": [[k, v] for k, v in top_eff],
            "temporalAvailable": vt_out is not None,
            "temporalProb": vt_out["prob"] if vt_out else None,
            "temporalLogit": vt_out["logit"] if vt_out else None,
            "temporalFrameCount": vt_out["frameCount"] if vt_out else vt_frame_cnt,
            "temporalFrameAnomalyMap": vt_out["frameAnomalyMap"] if vt_out else None,
        }, shot_cut_score

    # ---------- 声学 VAD + 24 槽 v3.5.1-mid + Faster-Whisper ASR（支持增量环形音频 + 异步不阻塞字幕） ----------
    def _run_whisper_sync(self, speech_pcm, speech_sec: float, session_st: Optional[Dict[str, Any]], expected_epoch: Optional[int] = None):
        import numpy as np

        t_a0 = time.perf_counter()
        try:
            segs, _ = self.whisper.transcribe(
                speech_pcm[: 6 * 16000].astype(np.float32),
                language="zh",
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            txt = "".join(s.text for s in segs).strip()
            if session_st is not None:
                if expected_epoch is not None and session_st.get("epoch") != expected_epoch:
                    return None, (time.perf_counter() - t_a0) * 1000.0
                rolled = self._append_rolling_subtitle(session_st, txt) if txt else session_st.get("rolling_subtitle", "")
            else:
                rolled = txt
            asr_ms = (time.perf_counter() - t_a0) * 1000.0
            res = {
                "ran": True,
                "transcript": rolled or txt,
                "audioDurSec": speech_sec,
                "elapsedMs": int(asr_ms),
                "note": "Modal L4 GPU Faster-Whisper small",
            }
            if session_st is not None:
                session_st["cached_asr"] = res
            return res, asr_ms
        except Exception as ex:
            asr_ms = (time.perf_counter() - t_a0) * 1000.0
            return {
                "ran": False,
                "transcript": "",
                "audioDurSec": speech_sec,
                "elapsedMs": int(asr_ms),
                "note": str(ex),
            }, asr_ms

    def _schedule_async_asr(self, speech_pcm, speech_sec: float, session_st: Dict[str, Any]):
        now = time.time()
        if session_st.get("asr_running") or (now - session_st.get("last_asr_ts", 0.0)) < 1.8:
            return
        session_st["asr_running"] = True
        session_st["last_asr_ts"] = now
        ep = session_st.get("epoch", 0)
        pcm_copy = speech_pcm[: 6 * 16000].copy()

        def _worker():
            try:
                self._run_whisper_sync(pcm_copy, speech_sec, session_st, expected_epoch=ep)
            finally:
                session_st["asr_running"] = False

        self.aux_pool.submit(_worker)

    def _schedule_async_ocr(self, frames_b64: List[str], session_st: Dict[str, Any]):
        if not frames_b64:
            return
        now = time.time()
        if session_st.get("ocr_running") or (now - session_st.get("last_ocr_ts", 0.0)) < 1.4:
            return
        session_st["ocr_running"] = True
        session_st["last_ocr_ts"] = now
        ep = session_st.get("epoch", 0)
        first_b64 = frames_b64[0]

        def _worker():
            try:
                res, _ = self._run_ocr([first_b64])
                if res is not None and session_st.get("epoch") == ep:
                    session_st["cached_ocr"] = res
            finally:
                session_st["ocr_running"] = False

        self.aux_pool.submit(_worker)

    def _analyze_audio_and_asr(
        self,
        pcm_b64: Optional[str],
        pcm_gzip: bool,
        capture_restricted: bool,
        run_asr: bool,
        session_st: Optional[Dict[str, Any]],
        pcm_is_delta: bool = False,
        async_aux: bool = False,
    ):
        import numpy as np

        now_ts = time.time()
        pcm = None
        if pcm_b64:
            raw_bytes = base64.b64decode(pcm_b64)
            if pcm_gzip:
                raw_bytes = gzip.decompress(raw_bytes)
            incoming = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if session_st is not None and pcm_is_delta:
                prev_ring = session_st.get("audio_ring")
                if prev_ring is not None and len(prev_ring) > 0 and (now_ts - session_st.get("audio_ring_ts", 0.0)) <= 4.5:
                    merged = np.concatenate([prev_ring, incoming], axis=0)
                else:
                    merged = incoming
                max_ring = int(3.2 * 16000)
                if len(merged) > max_ring:
                    merged = merged[-max_ring:]
                session_st["audio_ring"] = merged
                session_st["audio_ring_ts"] = now_ts
                pcm = merged
            else:
                pcm = incoming
                if session_st is not None:
                    max_ring = int(3.2 * 16000)
                    session_st["audio_ring"] = incoming[-max_ring:] if len(incoming) > max_ring else incoming
                    session_st["audio_ring_ts"] = now_ts
        elif session_st is not None and pcm_is_delta and (not capture_restricted):
            prev_ring = session_st.get("audio_ring")
            if prev_ring is not None and len(prev_ring) >= 8000 and (now_ts - session_st.get("audio_ring_ts", 0.0)) <= 2.2:
                pcm = prev_ring

        if pcm is None or len(pcm) == 0:
            cached_asr = session_st.get("cached_asr") if (async_aux and session_st is not None) else None
            return {
                "available": False, "logitA": 0.0, "probSingle": 0.0, "availWeight": 0.0,
                "rawDurSec": 0.0, "speechDurSec": 0.0, "speechRatio": 0.0, "snrDb": 0.0, "specBandwidthHz": 0.0,
                "windows": [], "skipReason": "当前软件限制听声或设备静音" if capture_restricted else "无音频流，声学与 ASR 跳过",
                "effectId": 0, "effectName": "无明显后期", "effectConf": 0.0, "strengthName": "",
                "topEffects": [], "vadSpeechRatio": 0.0, "vadActiveMeanProb": 0.0,
                "captureRestricted": capture_restricted, "frameRiskMap": None, "localPeakProb": 0.0,
            }, cached_asr, 0.0

        raw_dur = len(pcm) / 16000.0
        if len(pcm) < 8000:
            cached_asr = session_st.get("cached_asr") if (async_aux and session_st is not None) else None
            return {
                "available": False, "logitA": 0.0, "probSingle": 0.0, "availWeight": 0.0,
                "rawDurSec": raw_dur, "speechDurSec": 0.0, "speechRatio": 0.0, "snrDb": 0.0, "specBandwidthHz": 0.0,
                "windows": [], "skipReason": "音频过短(<0.5s)", "effectId": 0, "effectName": "无明显后期",
                "effectConf": 0.0, "strengthName": "", "topEffects": [], "vadSpeechRatio": 0.0,
                "vadActiveMeanProb": 0.0, "captureRestricted": capture_restricted, "frameRiskMap": None, "localPeakProb": 0.0,
            }, cached_asr, 0.0

        # 基础 RMS 估算 SNR 与能量底线
        rms_all = float(np.sqrt(np.mean(pcm ** 2) + 1e-10))
        if rms_all < 0.0025:
            return {
                "available": False, "logitA": 0.0, "probSingle": 0.0, "availWeight": 0.0,
                "rawDurSec": raw_dur, "speechDurSec": 0.0, "speechRatio": 0.0, "snrDb": 0.0, "specBandwidthHz": 0.0,
                "windows": [], "skipReason": "当前软件限制听声或设备静音" if capture_restricted else "音频静音，声学跳过",
                "effectId": 0, "effectName": "无明显后期", "effectConf": 0.0, "strengthName": "",
                "topEffects": [], "vadSpeechRatio": 0.0, "vadActiveMeanProb": 0.0,
                "captureRestricted": capture_restricted, "frameRiskMap": None, "localPeakProb": 0.0,
            }, None, 0.0

        # Silero VAD v5 帧级人声检测 + 15ms 交叉淡化无接缝人声提纯
        n_frames_energy = max(1, len(pcm) // 160)
        f_rms = np.sqrt(np.mean(pcm[: n_frames_energy * 160].reshape(n_frames_energy, 160) ** 2, axis=1) + 1e-10)
        snr_db = float(np.clip(20.0 * math.log10((float(np.percentile(f_rms, 85)) + 1e-7) / (float(np.percentile(f_rms, 15)) + 1e-7)), -5.0, 50.0))

        chunk_sz = 512
        ctx_sz = 64
        eval_len = min(len(pcm), 9 * 16000)
        n_chunks = eval_len // chunk_sz
        probs = np.zeros(n_chunks, dtype=np.float32)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(ctx_sz, dtype=np.float32)
        sr_arr = np.array(16000, dtype=np.int64)
        for i in range(n_chunks):
            seg = pcm[i * chunk_sz : (i + 1) * chunk_sz]
            inp = np.concatenate([ctx, seg], axis=0)[None].astype(np.float32)
            out_p, state = self.sess_vad.run(None, {"input": inp, "state": state, "sr": sr_arr})
            probs[i] = float(out_p[0][0])
            ctx = seg[-ctx_sz:]

        active = probs >= 0.45
        active_cnt = int(np.sum(active))
        speech_sec = active_cnt * (chunk_sz / 16000.0)
        speech_ratio = active_cnt / max(1, n_chunks)
        active_mean_prob = float(np.mean(probs[active])) if active_cnt > 0 else 0.0

        if speech_sec < 0.72 or speech_ratio < 0.20 or active_mean_prob < 0.54:
            return {
                "available": False, "logitA": 0.0, "probSingle": 0.0, "availWeight": 0.0,
                "rawDurSec": raw_dur, "speechDurSec": speech_sec, "speechRatio": speech_ratio,
                "snrDb": snr_db, "specBandwidthHz": 0.0, "windows": [],
                "skipReason": f"未检测到清晰说话人声（纯配乐/BGM 已跳过，人声占比 {int(speech_ratio * 100)}%）",
                "effectId": 0, "effectName": "无明显后期", "effectConf": 0.0, "strengthName": "",
                "topEffects": [], "vadSpeechRatio": speech_ratio, "vadActiveMeanProb": active_mean_prob,
                "captureRestricted": False, "frameRiskMap": None, "localPeakProb": 0.0,
            }, None, 0.0

        # 保留带 ±3 帧缓冲的人声区间，非连续接缝做 15ms (240 样本) 交叉淡化消除假拼接缝
        keep = np.zeros(n_chunks, dtype=bool)
        for i in range(n_chunks):
            if probs[i] >= 0.45:
                keep[max(0, i - 3) : min(n_chunks, i + 4)] = True
        kept_idx = np.where(keep)[0]
        if len(kept_idx) < int(n_chunks * 0.88) and len(kept_idx) * (chunk_sz / 16000.0) >= 0.85:
            out_buf = np.zeros(len(kept_idx) * chunk_sz, dtype=np.float32)
            fade = 240
            wp = 0
            prev_i = -1
            for ci in kept_idx:
                seg = pcm[ci * chunk_sz : (ci + 1) * chunk_sz].copy()
                out_buf[wp : wp + chunk_sz] = seg
                if prev_i >= 0 and ci != prev_i + 1 and wp >= fade:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    out_buf[wp - fade : wp] *= (1.0 - ramp)
                    out_buf[wp : wp + fade] *= ramp
                wp += chunk_sz
                prev_i = int(ci)
            speech_pcm = out_buf
        else:
            speech_pcm = pcm[:eval_len]

        # 切 3s 窗口（最多 3 窗）并做 RMS=0.08 归一化
        win_len = 48000
        if len(speech_pcm) <= win_len:
            reps = (win_len + len(speech_pcm) - 1) // len(speech_pcm)
            chunks = [np.tile(speech_pcm, reps)[:win_len]]
        else:
            n_win = min(3, max(1, int(math.ceil(len(speech_pcm) / win_len))))
            chunks = []
            for wi in range(n_win):
                st = 0 if n_win == 1 else int((len(speech_pcm) - win_len) * wi / (n_win - 1))
                chunks.append(speech_pcm[st : st + win_len])

        norm_chunks = []
        for ch in chunks:
            r = float(np.sqrt(np.mean(ch ** 2) + 1e-8))
            norm_chunks.append(np.clip(ch * (0.08 / r), -1.0, 1.0).astype(np.float32) if r > 1e-4 else ch.astype(np.float32))

        x_wav = np.stack(norm_chunks, axis=0)
        outs = self.sess_a.run(None, {"wav": x_wav})
        m = {name: val for name, val in zip(self.a_out_names, outs)}
        l_src = np.asarray(m["logit_source"], dtype=np.float32).reshape(-1)
        l_eff = np.asarray(m["logit_effect"], dtype=np.float32)
        l_str = np.asarray(m["logit_strength"], dtype=np.float32)
        f_map = np.asarray(m["frame_risk_map"], dtype=np.float32) if "frame_risk_map" in m else None

        t_as = float(self.calib.get("T_as", 1.35))
        eff_logits = []
        win_details = []
        best_map = None
        best_top4 = 0.0
        best_comb = -1.0

        for wi in range(len(norm_chunks)):
            p_g = _sigmoid(float(l_src[wi]) / t_as)
            frm_probs = None
            top4 = 0.0
            if f_map is not None:
                frm_probs = [_sigmoid(float(v) / t_as) for v in f_map[wi].reshape(-1)]
                top4 = float(np.mean(sorted(frm_probs, reverse=True)[:4]))
                # v3.6.1 防电音零散毛刺连续槽门控
                max_r65 = cur_r65 = max_r78 = cur_r78 = 0
                for p in frm_probs:
                    if p >= 0.65:
                        cur_r65 += 1; max_r65 = max(max_r65, cur_r65)
                    else:
                        cur_r65 = 0
                    if p >= 0.78:
                        cur_r78 += 1; max_r78 = max(max_r78, cur_r78)
                    else:
                        cur_r78 = 0
                if max_r78 >= 6:
                    p_comb = max(p_g, 0.86 * top4)
                elif max_r65 >= 4 and p_g >= 0.28:
                    p_comb = max(p_g, 0.78 * top4)
                else:
                    p_comb = 0.85 * p_g + 0.15 * top4
                p_comb = min(1.0, max(0.0, p_comb))
                pc = min(1.0 - 1e-5, max(1e-5, p_comb))
                el = math.log(pc / (1.0 - pc)) * t_as
            else:
                p_comb = p_g
                el = float(l_src[wi])

            eff_logits.append(el)
            win_details.append({"index": wi + 1, "probSingle": p_comb, "frameRiskMap": [round(x, 4) for x in frm_probs] if frm_probs else None})
            if frm_probs is not None and p_comb >= best_comb:
                best_comb = p_comb
                best_map = [round(x, 4) for x in frm_probs]
                best_top4 = top4

        agg_logit = eff_logits[0] if len(eff_logits) == 1 else max(
            float(np.percentile(eff_logits, 75)),
            max(0.5 * (eff_logits[i] + eff_logits[i + 1]) for i in range(len(eff_logits) - 1)),
        )
        eff_avg = np.mean([_softmax(l_eff[i]) for i in range(len(norm_chunks))], axis=0)
        str_avg = np.mean([_softmax(l_str[i]) for i in range(len(norm_chunks))], axis=0)
        eff_id = int(np.argmax(eff_avg))
        eff_conf = float(eff_avg[eff_id])
        str_id = int(np.argmax(str_avg))

        # v3.6.1 强 BGM / 歌唱音乐温和阻尼保护
        if agg_logit > 0.0:
            is_bgm_mix = eff_id in (5, 6, 10) and eff_conf >= 0.40
            low_vad = active_mean_prob < 0.84
            low_snr_sparse = snr_db < 9.5 or speech_ratio < 0.58
            if low_vad and (is_bgm_mix or low_snr_sparse):
                agg_logit *= 0.58
            elif low_vad or (is_bgm_mix and low_snr_sparse):
                agg_logit *= 0.74
            elif is_bgm_mix:
                agg_logit *= 0.84

        top_eff = sorted([(AUDIO_EFFECT_CN[i], float(eff_avg[i])) for i in range(len(AUDIO_EFFECT_CN))], key=lambda x: x[1], reverse=True)[:3]
        audio_res = {
            "available": True,
            "logitA": agg_logit,
            "probSingle": _sigmoid(agg_logit / t_as),
            "availWeight": 1.0,
            "rawDurSec": raw_dur,
            "speechDurSec": speech_sec,
            "speechRatio": speech_ratio,
            "snrDb": snr_db,
            "specBandwidthHz": 3200.0,
            "windows": win_details,
            "skipReason": None,
            "effectId": eff_id,
            "effectName": AUDIO_EFFECT_CN[eff_id],
            "effectConf": eff_conf,
            "strengthName": AUDIO_STRENGTH_CN[str_id] if eff_id > 0 else "",
            "topEffects": [[k, v] for k, v in top_eff],
            "vadSpeechRatio": speech_ratio,
            "vadActiveMeanProb": active_mean_prob,
            "captureRestricted": False,
            "frameRiskMap": best_map,
            "localPeakProb": best_top4,
        }

        # Faster-Whisper L4 GPU 转写：实时守护异步零阻塞回填缓存，离线完整文件同步全量转写
        asr_res = None
        asr_ms = 0.0
        if run_asr:
            if async_aux and session_st is not None:
                self._schedule_async_asr(speech_pcm, speech_sec, session_st)
                asr_res = session_st.get("cached_asr")
            else:
                asr_res, asr_ms = self._run_whisper_sync(speech_pcm, speech_sec, session_st)

        return audio_res, asr_res, asr_ms

    # ---------- 云端同步 PP-OCRv4 ----------
    def _run_ocr(self, frames_b64: List[str]):
        if not frames_b64:
            return None, 0.0
        t0 = time.perf_counter()
        rgb = self._decode_b64_rgb(frames_b64[0])
        H, W = rgb.shape[:2]
        res, _ = self.ocr(rgb)
        lines: List[str] = []
        boxes: List[Dict[str, Any]] = []
        if res:
            for item in res[:18]:
                poly, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if not txt or score < 0.50:
                    continue
                xs = [float(p[0]) / max(1, W) for p in poly]
                ys = [float(p[1]) / max(1, H) for p in poly]
                lines.append(txt)
                boxes.append({
                    "text": txt,
                    "normLeft": max(0.0, min(1.0, min(xs))),
                    "normTop": max(0.0, min(1.0, min(ys))),
                    "normRight": max(0.0, min(1.0, max(xs))),
                    "normBottom": max(0.0, min(1.0, max(ys))),
                    "source": "ocr_cloud",
                })
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ran": True,
            "lines": lines,
            "mergedText": " ".join(lines),
            "boxCount": len(boxes),
            "elapsedMs": int(ms),
            "note": "Modal Cloud PP-OCRv4",
            "textBoxes": boxes,
        }, ms

    # ---------- 物理隔离文本风控 + 词级荧光笔 + 段落级原屏复核 ----------
    def _infer_text(self, ocr_text: str, asr_text: str, a11y_text: str, manual_text: str = "") -> Optional[Dict[str, Any]]:
        parts = []
        if manual_text.strip():
            parts.append(manual_text.strip())
        c_ocr = _clean_short_video_ui_noise(ocr_text)
        c_a11y = _clean_short_video_ui_noise(a11y_text)
        c_asr = asr_text.strip()
        if c_ocr:
            parts.append(c_ocr)
        if c_a11y:
            parts.append(c_a11y)
        if c_asr:
            parts.append(c_asr)
        combined = " ".join(parts).strip()
        if not combined or (not manual_text.strip() and _count_cn(combined) < 12):
            return None

        src_summary = " + ".join(
            [k for k, v in [("云端PP-OCR", c_ocr), ("无障碍节点", c_a11y), ("云端Whisper-ASR", c_asr), ("手动文本", manual_text.strip())] if v]
        )
        windows = self.tokenizer.encode_sliding_windows(combined, 256, 128)
        if not windows:
            return None

        best_risk = -1.0
        best_ai = 0.0
        best_sc = [0.0] * len(SCENE_LABELS)
        best_ft = [0.0] * len(FRAUD_TYPE_LABELS)
        best_phrases: List[str] = []

        for ids, mask in windows:
            outs = self.sess_t.run(None, {"input_ids": ids, "attention_mask": mask})
            m = {name: val for name, val in zip(self.t_out_names, outs)}
            pr = _sigmoid(float(m["logit_risk"].reshape(-1)[0]))
            if pr > best_risk:
                best_risk = pr
                best_ai = _sigmoid(float(m["logit_ai_text"].reshape(-1)[0]))
                best_sc = _softmax(m["logit_scene"]).tolist()
                best_ft = _softmax(m["logit_fraud_type"]).tolist()
                if "logit_token_risk" in m:
                    best_phrases = self.tokenizer.extract_ai_phrases(ids, mask, m["logit_token_risk"], 0.56, 6)

        too_short = len(combined) < 15
        top_sc = int(max(range(len(best_sc)), key=lambda i: best_sc[i]))
        top_ft = int(max(range(len(best_ft)), key=lambda i: best_ft[i]))
        top_ft_conf = best_ft[top_ft]
        eff_th = max(float(self.calib.get("th_text_risk", 0.72)), 0.78)
        if best_risk >= eff_th and top_ft == 0 and len(best_ft) > 1:
            top_ft = int(max(range(1, len(best_ft)), key=lambda i: best_ft[i]))
            top_ft_conf = best_ft[top_ft]
        need_th = max(eff_th, 0.88) if top_ft == 6 else eff_th
        rule_clues = _find_clue_words(combined)
        strong_phish = (
            len(rule_clues) >= 4
            and best_risk >= 0.45
            and not any(k in combined for k in ("反诈", "警方提醒", "切勿轻信", "科普"))
        )
        flagged = (not too_short) and (best_risk >= need_th or strong_phish)
        eff_risk = max(best_risk, 0.84) if strong_phish else best_risk
        if flagged and top_ft == 0:
            top_ft = 1
            top_ft_conf = max(top_ft_conf, 0.78)

        matched = (best_phrases[:6] if best_phrases else rule_clues[:4]) if flagged else []
        return {
            "available": True,
            "sourceSummary": src_summary,
            "rawCombinedText": combined,
            "ocrText": ocr_text.strip(),
            "asrText": asr_text.strip(),
            "a11yText": a11y_text.strip(),
            "charLen": len(combined),
            "sceneId": top_sc,
            "sceneName": SCENE_LABELS[top_sc],
            "sceneConf": best_sc[top_sc],
            "sceneProbs": {SCENE_LABELS[i]: best_sc[i] for i in range(len(SCENE_LABELS))},
            "aiTextProb": None if too_short else best_ai,
            "aiTextNote": "文本不足 15 字，依据边界规范不强判 AI 文案" if too_short else None,
            "riskProb": eff_risk,
            "riskFlagged": flagged,
            "fraudTypeId": top_ft if flagged else 0,
            "fraudTypeName": FRAUD_TYPE_LABELS[top_ft] if flagged else "正常安全",
            "fraudTypeConf": top_ft_conf if flagged else best_ft[0],
            "fraudProbs": {FRAUD_TYPE_LABELS[i]: best_ft[i] for i in range(len(FRAUD_TYPE_LABELS))},
            "matchedClueWords": matched,
        }

    def _locate_highlights(self, keywords: List[str], ocr_boxes: List[Dict[str, Any]], a11y_boxes: List[Dict[str, Any]], is_high_risk: bool) -> List[Dict[str, Any]]:
        clean_kws = [k.strip() for k in keywords if len(k.strip()) >= 2][:6]
        if not clean_kws or not is_high_risk:
            return []
        out: List[Dict[str, Any]] = []

        def _add(cand):
            for old in out:
                ix = max(0.0, min(old["normRight"], cand["normRight"]) - max(old["normLeft"], cand["normLeft"]))
                iy = max(0.0, min(old["normBottom"], cand["normBottom"]) - max(old["normTop"], cand["normTop"]))
                inter = ix * iy
                a1 = max(1e-6, (old["normRight"] - old["normLeft"]) * (old["normBottom"] - old["normTop"]))
                a2 = max(1e-6, (cand["normRight"] - cand["normLeft"]) * (cand["normBottom"] - cand["normTop"]))
                if inter / min(a1, a2) > 0.55:
                    return
            out.append(cand)

        # 按纵坐标聚合 OCR 段落并逐段做上下文语义复核
        clusters: List[List[Dict[str, Any]]] = []
        for b in sorted(ocr_boxes, key=lambda x: x["normTop"]):
            if clusters:
                prev = clusters[-1][-1]
                gap_y = b["normTop"] - prev["normBottom"]
                ov_x = min(b["normRight"], prev["normRight"]) - max(b["normLeft"], prev["normLeft"])
                if -0.02 <= gap_y <= 0.045 and ov_x > -0.10:
                    clusters[-1].append(b)
                    continue
            clusters.append([b])

        for cl in clusters:
            if len(out) >= 6:
                break
            cl_txt = "".join(x["text"] for x in cl).strip()
            if _count_cn(cl_txt) < 10:
                continue
            blk = self._infer_text("", "", "", cl_txt)
            if not blk or (not blk["riskFlagged"] and blk["riskProb"] < 0.72):
                continue
            blk_kws = blk["matchedClueWords"] or clean_kws
            for box in cl:
                txt = box["text"]
                bw = max(0.02, box["normRight"] - box["normLeft"])
                for kw in blk_kws[:5]:
                    idx = txt.lower().find(kw.lower())
                    if idx < 0:
                        continue
                    L = max(1.0, float(len(txt)))
                    fs = min(0.94, max(0.0, idx / L))
                    fe = min(1.0, max(fs + 0.06, (idx + len(kw)) / L))
                    l = min(0.95, max(0.01, box["normLeft"] + bw * fs))
                    r = min(0.99, max(l + 0.04, box["normLeft"] + bw * fe))
                    _add({"keyword": kw, "normLeft": l, "normTop": box["normTop"], "normRight": r, "normBottom": box["normBottom"], "isHighRisk": True})

        for box in a11y_boxes:
            if len(out) >= 6:
                break
            txt = str(box.get("text", "")).strip()
            if _count_cn(txt) < 12:
                continue
            blk = self._infer_text("", "", "", txt)
            if not blk or (not blk["riskFlagged"] and blk["riskProb"] < 0.72):
                continue
            blk_kws = blk["matchedClueWords"] or clean_kws
            bw = max(0.02, float(box["normRight"]) - float(box["normLeft"]))
            bh = max(0.012, float(box["normBottom"]) - float(box["normTop"]))
            est_lines = max(txt.count("\n") + 1, min(16, max(2, int(bh / 0.028)))) if (bh > 0.055 and len(txt) >= 18) else 1
            for kw in blk_kws[:5]:
                idx = txt.lower().find(kw.lower())
                if idx < 0:
                    continue
                if est_lines == 1:
                    L = max(1.0, float(len(txt)))
                    fs = min(0.94, max(0.0, idx / L))
                    fe = min(1.0, max(fs + 0.06, (idx + len(kw)) / L))
                    l = min(0.95, max(0.01, float(box["normLeft"]) + bw * fs))
                    r = min(0.99, max(l + 0.04, float(box["normLeft"]) + bw * fe))
                    _add({"keyword": kw, "normLeft": l, "normTop": float(box["normTop"]), "normRight": r, "normBottom": float(box["normBottom"]), "isHighRisk": True})
                else:
                    cpl = max(6.0, len(txt) / float(est_lines))
                    li = min(est_lines - 1, max(0, int(idx / cpl)))
                    cs = min(0.85, max(0.0, (idx - li * cpl) / cpl))
                    span = min(1.0 - cs, max(0.14, len(kw) / cpl))
                    lh = bh / float(est_lines)
                    t = min(0.96, max(0.02, float(box["normTop"]) + li * lh))
                    b_y = min(0.99, max(t + 0.018, t + lh))
                    l = min(0.94, max(0.01, float(box["normLeft"]) + bw * cs))
                    r = min(0.99, max(l + 0.06, l + bw * span))
                    _add({"keyword": kw, "normLeft": l, "normTop": t, "normRight": r, "normBottom": b_y, "isHighRisk": True})
        return out[:6]

    # ---------- 物理隔离双轨决策 ----------
    def _fuse_and_advise(self, vis: Optional[Dict[str, Any]], aud: Optional[Dict[str, Any]], txt: Optional[Dict[str, Any]], rolling_sub: str) -> Dict[str, Any]:
        has_v = bool(vis and vis.get("available"))
        has_a = bool(aud and aud.get("available"))
        t_vs = float(self.calib.get("T_vs", 2.1))
        t_as = float(self.calib.get("T_as", 1.35))
        th_v = float(self.calib.get("th_m3_v", 0.913))
        th_a = float(self.calib.get("th_m3_a", 0.72))
        th_vw = float(self.calib.get("th_m3_v_watch", 0.76))
        th_aw = float(self.calib.get("th_m3_a_watch", 0.52))
        th_vt_w = float(self.calib.get("th_vt_watch", 0.86))
        th_vt_a = float(self.calib.get("th_vt_alert", 0.94))

        pv_s = _sigmoid(vis["logitV"] / t_vs) if has_v else None
        pa_s = _sigmoid(aud["logitA"] / t_as) if has_a else None

        v_eff_note = None
        if has_v and vis["effectId"] > 0 and vis["effectConf"] >= 0.65:
            v_eff_note = f"画面后期：{vis['strengthName']}{vis['effectName']}"
        a_eff_note = None
        if has_a and aud["effectId"] > 0 and aud["effectConf"] >= 0.65:
            a_eff_note = f"声音后期：{aud['strengthName']}{aud['effectName']}"

        vt_prob = vis.get("temporalProb") if (has_v and vis.get("temporalAvailable")) else None
        vt_frames = int(vis.get("temporalFrameCount", 0)) if has_v else 0
        single_not_strongly_real = pv_s is None or pv_s >= 0.15
        vt_alert = vt_prob is not None and vt_prob >= th_vt_a and single_not_strongly_real
        vt_watch = vt_prob is not None and (not vt_alert) and vt_prob >= th_vt_w

        eff_pv = pv_s
        if pv_s is not None and vt_prob is not None and vt_alert:
            eff_pv = max(pv_s, vt_prob)
        elif pv_s is not None and vt_prob is not None and vt_watch:
            eff_pv = max(pv_s, min(th_v - 0.03, max(th_vw, 0.5 * (pv_s + vt_prob))))

        v_alert = (pv_s is not None and pv_s >= th_v) or vt_alert
        a_alert = pa_s is not None and pa_s >= th_a
        v_warn = (not v_alert) and ((pv_s is not None and pv_s >= th_vw) or vt_watch)
        a_warn = (not a_alert) and (pa_s is not None and pa_s >= th_aw)

        text_flagged = bool(txt and txt.get("riskFlagged"))
        fraud_label = txt["fraudTypeName"] if text_flagged else None
        tips = ["重要或涉及钱财、健康的内容，建议先通过官方渠道或家人核实。"]
        if text_flagged:
            tips = ["文案命中高危诱导话术，切忌仓促点击陌生链接、转账或透露验证码。"]

        if not has_v and not has_a:
            level = "MEDIUM" if text_flagged else "INSUFFICIENT"
            headline = f"警惕：检测到【{fraud_label}】高危话术！" if text_flagged else "音画证据不足，暂时无法判断"
            advice = "文案命中高危风险特征，请勿轻信或转账！" if text_flagged else "未采集到有效画面或足够人声。"
        elif v_alert and a_alert:
            level = "HIGH"
            headline = "高度疑似 AI 全合成视频（画面与配音均异常）"
            advice = "画面与配音均检出明显 AI 合成特征，请切勿轻信其中导流或推销信息！"
        elif a_alert:
            level = "HIGH"
            headline = "警惕：画面似实拍，但配音高度疑似 AI 合成！"
            advice = "人物画面可能来自实拍素材，但声音高度疑似 AI 配音，涉及资金与健康务必核实！"
        elif v_alert:
            level = "HIGH"
            only_vt = (pv_s is None or pv_s < th_v) and vt_alert
            headline = "警惕：跨帧运动时序检出高度疑似 AI 生成视频！" if only_vt else "警惕：画面高度疑似 AI 生成或换脸！"
            advice = (
                f"单帧画质虽逼真，但跨 {vt_frames} 帧运动差分检出显著 AI 文生视频伪影（{int(vt_prob * 100)}%），请核实来源。"
                if only_vt else "视频画面检出明显 AI 生成或换脸痕迹，请核实发布者官方身份。"
            )
        elif v_warn or a_warn:
            level = "MEDIUM"
            headline = "发现轻度 AI 合成特征，建议谨慎核实"
            advice = "检出轻度异常特征（未达高危红线），如涉及花钱、领福利或用药请多方核实。"
        else:
            level = "LOW"
            eff_sum = " · ".join([x for x in [v_eff_note, a_eff_note] if x])
            headline = "未见 AI 伪造（仅检测到正常后期）" if eff_sum else "未见明显 AI 合成痕迹"
            advice = f"已识别为正常真人后期修饰（{eff_sum}），未见 AI 伪造特征。" if eff_sum else "音画特征整体符合常规实拍。"

        p_j = (1.0 - (1.0 - eff_pv) * (1.0 - pa_s)) if (eff_pv is not None and pa_s is not None) else (eff_pv if eff_pv is not None else pa_s)
        m1_avg = 0.5 * (pv_s + pa_s) if (pv_s is not None and pa_s is not None) else None

        return {
            "level": level,
            "headline": headline,
            "elderAdvice": advice,
            "verifyTips": tips,
            "hasVision": has_v,
            "hasAudio": has_a,
            "visionProbSingle": pv_s,
            "audioProbSingle": pa_s,
            "visionProbGated": eff_pv,
            "audioProbGated": pa_s,
            "jointProb": p_j,
            "visionThreshold": th_v,
            "audioThreshold": th_a,
            "visionWatchThreshold": th_vw,
            "audioWatchThreshold": th_aw,
            "m1SimpleAvg": m1_avg,
            "m1Alert": bool(m1_avg is not None and m1_avg >= float(self.calib.get("th_m1_avg", 0.7965))),
            "m2SplitAlert": v_alert or a_alert,
            "m3GatedAlert": v_alert or a_alert,
            "visionAlert": v_alert,
            "audioAlert": a_alert,
            "visionEffectNote": v_eff_note,
            "audioEffectNote": a_eff_note,
            "textRiskFlagged": text_flagged,
            "textFraudTypeName": fraud_label,
            "textRiskProb": txt["riskProb"] if txt else None,
            "isV3Isolated": True,
            "rollingSubtitle": rolling_sub,
            "visionRawLogit": vis["logitV"] if has_v else None,
            "audioRawLogit": aud["logitA"] if has_a else None,
            "visionTemp": t_vs,
            "audioTemp": t_as,
            "temporalProb": vt_prob,
            "temporalAlert": vt_alert,
            "temporalWatch": vt_watch,
            "temporalFrameCount": vt_frames,
            "audioFrameRiskMap": aud.get("frameRiskMap") if has_a else None,
        }

    # ---------- FastAPI ASGI 应用 ----------
    @modal.asgi_app()
    def web(self):
        from fastapi import Body, FastAPI, Header, HTTPException
        from fastapi.middleware.gzip import GZipMiddleware

        api = FastAPI(title="SilentLens Cloud GPU Inference API", version="3.7.2")
        api.add_middleware(GZipMiddleware, minimum_size=500, compresslevel=4)

        def _check_auth(x_token: Optional[str]):
            if self.token and x_token != self.token:
                raise HTTPException(status_code=401, detail="Invalid X-SilentLens-Token")

        @api.get("/health")
        def health(x_silentlens_token: Optional[str] = Header(default=None)):
            _check_auth(x_silentlens_token)
            return {
                "status": "ok",
                "version": "3.7.2-silentlens-uswest",
                "region": "us-west",
                "gpu": self.gpu_name,
                "models": self.loaded_models,
                "calib": {
                    "T_vs": self.calib.get("T_vs"),
                    "T_as": self.calib.get("T_as"),
                    "th_m3_v": self.calib.get("th_m3_v"),
                    "th_m3_a": self.calib.get("th_m3_a"),
                },
            }

        @api.post("/v1/reset")
        def reset_ctx(body: dict = Body(default={}), x_silentlens_token: Optional[str] = Header(default=None)):
            _check_auth(x_silentlens_token)
            sid = str(body.get("sessionId", "default"))
            self._reset_session(sid)
            return {"ok": True, "sessionId": sid}

        @api.post("/v1/analyze")
        def analyze(body: dict = Body(default={}), x_silentlens_token: Optional[str] = Header(default=None)):
            _check_auth(x_silentlens_token)
            t0 = time.perf_counter()

            session_id = str(body.get("sessionId", "default"))
            media_type = str(body.get("mediaType", "live_guard"))
            source_label = str(body.get("sourceLabel", "云端极速检测"))
            frames_b64 = list(body.get("framesJpegBase64") or [])
            frame_times = [float(x) for x in (body.get("frameTimesSec") or [])]
            media_elements = list(body.get("mediaElements") or [])
            pcm_b64 = body.get("pcm16kBase64")
            pcm_gzip = bool(body.get("pcmGzip", True))
            pcm_is_delta = bool(body.get("pcmIsDelta", False))
            reset_session = bool(body.get("resetSession", False))
            async_aux = bool(body.get("asyncAux", media_type == "live_guard"))
            audio_restricted = bool(body.get("audioCaptureRestricted", False))
            a11y_text = str(body.get("a11yText") or "")
            a11y_boxes = list(body.get("a11yTextBoxes") or [])
            manual_text = str(body.get("manualText") or "")
            run_ocr = bool(body.get("runOcr", True))
            run_asr = bool(body.get("runAsr", True))

            if reset_session:
                self._reset_session(session_id)
            st = self._get_session(session_id) if media_type.startswith("live_") else None

            # 1+2. 实时守护走极速双路并行（Vision+Temporal-Diff GPU || VAD+Audio GPU），OCR/Whisper 彻底解耦到后台异步线程池，主通道 25-55ms 秒回！
            def _do_vis():
                tv0 = time.perf_counter()
                out_v = self._analyze_vision_live_or_video(
                    frames_b64, frame_times, media_elements, media_type, st
                )
                return out_v, int((time.perf_counter() - tv0) * 1000)

            def _do_aud():
                ta0 = time.perf_counter()
                a_r, asr_r, asr_ms_f = self._analyze_audio_and_asr(
                    pcm_b64, pcm_gzip, audio_restricted, run_asr, st,
                    pcm_is_delta=pcm_is_delta,
                    async_aux=async_aux,
                )
                a_ms_i = int(asr_ms_f)
                aud_ms_i = max(0, int((time.perf_counter() - ta0) * 1000) - a_ms_i)
                return a_r, asr_r, aud_ms_i, a_ms_i

            f_vis = self.stage_pool.submit(_do_vis)
            f_aud = self.stage_pool.submit(_do_aud)

            if async_aux and st is not None:
                if run_ocr and frames_b64:
                    self._schedule_async_ocr(frames_b64, st)
                ocr_res = st.get("cached_ocr")
                ocr_ms = 0
            elif run_ocr and frames_b64:
                f_ocr = self.stage_pool.submit(lambda: self._run_ocr(frames_b64))
                ocr_res, ocr_ms_f = f_ocr.result()
                ocr_ms = int(ocr_ms_f)
            else:
                ocr_res, ocr_ms = None, 0

            (vis_res, shot_cut_score), vision_ms = f_vis.result()
            aud_res, asr_res, audio_ms, asr_ms = f_aud.result()

            # 4. 物理隔离文本风控与词级高亮
            tt0 = time.perf_counter()
            ocr_txt = ocr_res["mergedText"] if ocr_res else ""
            asr_txt = asr_res["transcript"] if asr_res else (st.get("rolling_subtitle", "") if st else "")
            txt_res = self._infer_text(ocr_txt, asr_txt, a11y_text, manual_text)
            text_ms = int((time.perf_counter() - tt0) * 1000)

            # 5. 双轨物理隔离融合 + 原屏荧光坐标复核
            tf0 = time.perf_counter()
            rolling = (st.get("rolling_subtitle", "") if st else "") or asr_txt
            verdict = self._fuse_and_advise(vis_res, aud_res, txt_res, rolling)
            highlights = self._locate_highlights(
                txt_res["matchedClueWords"] if txt_res else [],
                ocr_res["textBoxes"] if ocr_res else [],
                a11y_boxes,
                verdict["textRiskFlagged"],
            )
            fusion_ms = int((time.perf_counter() - tf0) * 1000)
            total_ms = int((time.perf_counter() - t0) * 1000)

            return {
                "id": uuid.uuid4().hex[:8],
                "timestampMs": int(time.time() * 1000),
                "sourceLabel": source_label,
                "mediaType": media_type,
                "shotCutScore": round(float(shot_cut_score), 4),
                "verdict": verdict,
                "vision": vis_res,
                "audio": aud_res,
                "ocr": ocr_res,
                "asr": asr_res,
                "text": txt_res,
                "screenKeywordHighlights": highlights,
                "telemetry": {
                    "totalMs": total_ms,
                    "decodeMs": 0,
                    "visionMs": vision_ms,
                    "audioMs": audio_ms,
                    "ocrMs": ocr_ms,
                    "asrMs": asr_ms,
                    "textMs": text_ms,
                    "fusionMs": fusion_ms,
                    "gpuName": self.gpu_name,
                    "activeTierName": "云端 GPU 极速",
                    "activeBackendLabel": f"Modal US-West ({self.gpu_name})",
                    "modelVersion": f"SilentLens v3.7.2 US-West ({self.gpu_name})",
                },
            }

        return api
