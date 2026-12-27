# -*- coding: utf-8 -*-
"""
静鉴（SilentLens v3.5）声学零泄露多源数据集一键准备脚本（全断点续传 + 三层零泄露门禁）

数据来源（全部公开权威、支持分片级断点续传）：
  1. CFAD (SpeechAntiSpoofingBenchmarks/CFAD)
     - seen_clean_fake & seen_clean_real -> 按说话人隔离划入 train / val / calib
     - unseen_clean_fake & unseen_clean_real -> 100% 永久封存仅入 blind_test（跨声码器零泄露！）
  2. AISHELL-1 (AISHELL/AISHELL-1)
     - 14 个独立中文说话人 tar 包：10 进 train / 1 进 val / 1 进 calib / 2 彻底未见说话人仅入 blind_test
  3. InTheWild (SpeechAntiSpoofingBenchmarks/InTheWild)
     - 3 个野外社媒真假语音分片，按 group_id 严格隔离进 train / val / calib / blind_test
  4. 外部现代商用神经中文 TTS 独立盲测考卷（Edge-TTS 4 种中文神经音色，100% 永不入训！）
  5. 10 类严格 split 隔离的真实声学后期加工（复用 02_cleaned_v3/real_bgm_noise 的真实短视频 BGM/噪声，
     对称覆盖真人与 AI，与 Android 端 AUDIO_EFFECT_CN 11 类 1:1 对齐！）

输出：
  - 02_cleaned_v3/v35_audio/<source>/<split>/*.flac (16 kHz mono FLAC)
  - 03_splits_v3/audio_splits_v35.parquet
  - reports/v35_audio_data_audit.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

ROOT = Path(os.environ.get("SILVEREYE_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))
from silvereye.v35_cockpit import CockpitClient

AUDIO_EFFECTS = [
    "source",
    "pitch_up",
    "pitch_down",
    "denoise_light",
    "denoise_heavy",
    "music",
    "reverb",
    "tempo",
    "timbre_eq",
    "speech_enhance",
    "audio_mix",
]


def resample_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != 16000 and len(wav) > 0:
        new_len = max(1, int(round(len(wav) * 16000.0 / sr)))
        wav = np.interp(np.linspace(0, len(wav) - 1, new_len), np.arange(len(wav)), wav).astype(np.float32)
    return wav


def decode_audio_bytes(raw: bytes) -> Optional[Tuple[np.ndarray, int]]:
    try:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        wav = resample_16k(wav, sr)
        if len(wav) < 8000 or float(np.sqrt(np.mean(wav ** 2) + 1e-12)) < 1e-4:
            return None
        # 截断超长音频至 8 秒，节约磁盘与解码 IO
        if len(wav) > 16000 * 8:
            wav = wav[: 16000 * 8]
        return wav, 16000
    except Exception:
        return None


def wav_sha256(wav: np.ndarray) -> str:
    q = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    return hashlib.sha256(q.tobytes()).hexdigest()[:24]


def write_flac_atomic(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.flac")
    sf.write(str(tmp), np.clip(wav, -1.0, 1.0).astype(np.float32), sr, format="FLAC")
    tmp.replace(path)


def extract_cfad_group(utt_id: str) -> str:
    m = re.search(r"(SSB\d+|BAC\d+|S\d+|sp\d+|p\d+|spk\d+)", utt_id, flags=re.IGNORECASE)
    if m:
        return f"cfad_{m.group(1).lower()}"
    parts = utt_id.split("_")
    return f"cfad_{parts[-2] if len(parts) >= 2 else utt_id}"


def assign_split_by_group(group_id: str, ratios=(0.80, 0.10, 0.10)) -> str:
    h = int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < ratios[0]:
        return "train"
    if h < ratios[0] + ratios[1]:
        return "val"
    return "calib"


def apply_audio_effect(
    wav: np.ndarray,
    effect: str,
    strength: str,
    bgm_pool: List[Path],
    rng: random.Random,
) -> np.ndarray:
    """严格与 Android 端 AUDIO_EFFECT_CN 10 类后期 1:1 对齐的纯 DSP + 真实短视频 BGM 处理器。"""
    sr = 16000
    x = wav.astype(np.float32).copy()
    heavy = (strength == "heavy")

    if effect == "pitch_up":
        factor = rng.uniform(1.14, 1.24) if heavy else rng.uniform(1.05, 1.11)
        idx = np.arange(0, len(x), factor)
        idx = idx[idx < len(x) - 1]
        y = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        return resample_16k(y, int(sr / factor)) if len(y) < 16000 else y
    if effect == "pitch_down":
        factor = rng.uniform(0.78, 0.87) if heavy else rng.uniform(0.90, 0.95)
        idx = np.arange(0, len(x), factor)
        idx = idx[idx < len(x) - 1]
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    if effect in ("denoise_light", "denoise_heavy"):
        # 频域谱减近似轻/重度降噪门控
        f, t, Z = signal.stft(x, fs=sr, nperseg=512, noverlap=256)
        mag = np.abs(Z)
        floor = np.percentile(mag, 35 if effect == "denoise_heavy" else 18, axis=1, keepdims=True)
        alpha = 1.6 if effect == "denoise_heavy" else 0.85
        new_mag = np.maximum(mag - alpha * floor, 0.08 * mag)
        _, y = signal.istft(new_mag * np.exp(1j * np.angle(Z)), fs=sr, nperseg=512, noverlap=256)
        return np.clip(y[: len(x)], -1.0, 1.0).astype(np.float32)
    if effect == "music":
        if bgm_pool:
            bp = rng.choice(bgm_pool)
            try:
                bw, bsr = sf.read(str(bp), dtype="float32")
                bw = resample_16k(bw, bsr)
                if len(bw) < len(x):
                    bw = np.tile(bw, (len(x) // max(1, len(bw))) + 1)[: len(x)]
                else:
                    st = rng.randint(0, len(bw) - len(x))
                    bw = bw[st : st + len(x)]
                snr_db = rng.uniform(4.0, 9.0) if heavy else rng.uniform(11.0, 18.0)
                s_rms = float(np.sqrt(np.mean(x ** 2) + 1e-8))
                b_rms = float(np.sqrt(np.mean(bw ** 2) + 1e-8))
                gain = (s_rms / (10.0 ** (snr_db / 20.0))) / b_rms
                return np.clip(x + bw * gain, -1.0, 1.0).astype(np.float32)
            except Exception:
                pass
        # 兜底合成柔和和弦垫底音
        t_ax = np.arange(len(x), dtype=np.float32) / sr
        pad = 0.04 * (np.sin(2 * np.pi * 220 * t_ax) + 0.6 * np.sin(2 * np.pi * 330 * t_ax))
        return np.clip(x + pad, -1.0, 1.0).astype(np.float32)
    if effect == "reverb":
        ir_len = int(sr * (0.28 if heavy else 0.14))
        t_ir = np.arange(ir_len, dtype=np.float32) / sr
        decay = np.exp(-t_ir * (10.0 if heavy else 18.0))
        ir = np.zeros(ir_len, dtype=np.float32)
        ir[0] = 1.0
        for d_ms in (18, 37, 63, 95, 138):
            pos = int(d_ms * sr / 1000)
            if pos < ir_len:
                ir[pos] = (0.35 if heavy else 0.22) * decay[pos]
        y = signal.fftconvolve(x, ir, mode="full")[: len(x)]
        peak = float(np.max(np.abs(y)) + 1e-6)
        return np.clip(y * min(1.0, 0.95 / peak), -1.0, 1.0).astype(np.float32)
    if effect == "tempo":
        rate = rng.choice([rng.uniform(0.84, 0.91), rng.uniform(1.10, 1.20)]) if heavy else rng.uniform(1.03, 1.08)
        new_n = max(8000, int(len(x) / rate))
        return np.interp(np.linspace(0, len(x) - 1, new_n), np.arange(len(x)), x).astype(np.float32)
    if effect == "timbre_eq":
        b, a = signal.butter(3, [250 / 8000.0, 3200 / 8000.0], btype="bandpass")
        mid = signal.lfilter(b, a, x).astype(np.float32)
        mix = 0.75 if heavy else 0.45
        return np.clip((1 - mix) * x + mix * mid * 1.25, -1.0, 1.0).astype(np.float32)
    if effect == "speech_enhance":
        # 高频预加重 + 轻度动态压缩（播音人声增强）
        pre = np.append(x[0], x[1:] - 0.85 * x[:-1])
        y = np.tanh((1.6 if heavy else 1.25) * (0.65 * x + 0.35 * pre))
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    if effect == "audio_mix":
        y = apply_audio_effect(x, "music", strength, bgm_pool, rng)
        y = apply_audio_effect(y, "reverb", "light", bgm_pool, rng)
        return y
    return x


def load_bgm_pools(root: Path) -> Dict[str, List[Path]]:
    pq = root / "03_splits_v3/real_bgm_noise_v33.parquet"
    pools: Dict[str, List[Path]] = {"train": [], "val": [], "calib": []}
    if not pq.exists():
        return pools
    df = pd.read_parquet(pq)
    for r in df.itertuples():
        sp = str(r.split)
        if sp in pools:
            fp = root / str(r.file_path)
            if fp.exists():
                pools[sp].append(fp)
    return pools


def generate_edge_tts_blind(out_dir: Path, n_target: int, cockpit: CockpitClient) -> List[Dict[str, Any]]:
    """生成 100% 永不入训的现代商用级中文神经 TTS 独立盲测集（Edge-TTS 4 种主流短视频配音音色）。"""
    flag = out_dir / ".edge_tts_done"
    meta_p = out_dir / "edge_tts_meta.json"
    if flag.exists() and meta_p.exists():
        rows = json.loads(meta_p.read_text(encoding="utf-8"))
        cockpit.log(f"[AudioData] 复用已缓存 Edge-TTS 独立盲测集: {len(rows)} 条")
        return rows

    try:
        import edge_tts  # type: ignore
    except Exception:
        cockpit.log("[AudioData] WARN: edge_tts 未安装，跳过 Edge-TTS 外部盲测生成（将仍保留 CFAD-unseen + InTheWild + AISHELL 盲测）")
        return []

    voices = [
        "zh-CN-XiaoxiaoNeural",
        "zh-CN-YunxiNeural",
        "zh-CN-YunjianNeural",
        "zh-CN-XiaoyiNeural",
    ]
    scripts = [
        "家人们注意了，今天给大家分享一个非常实用的日常健康小技巧，看完记得点赞收藏。",
        "根据最新气象部门发布的消息，本周华东地区气温将迎来明显波动，出门请及时添衣。",
        "这款产品采用了全新的升级工艺，原价三百九十八元，今天直播间限时特惠只要九十九。",
        "如果您收到陌生短信声称账户异常需要点击链接核验，请务必第一时间通过官方客服确认。",
        "很多朋友问我平时剪辑短视频用什么软件，其实只要掌握基础的镜头节奏和字幕排版就够了。",
        "老中医提醒大家，日常饮食要清淡规律，切勿轻信网上流传的所谓七天根治偏方。",
        "欢迎来到今天的科技快报，人工智能正在加速走向手机端离线推理，更好保护个人隐私。",
        "通知各位用户，您开通的保障服务将于今晚零点自动续费，如需取消请立即联系工作人员。",
        "地铁通勤时很多人习惯静音刷手机，如果能够实时看到字幕和内容真伪提示就会安心很多。",
        "近期股市行情震荡明显，专家建议普通投资者理性配置资产，不要轻信所谓内部稳赚消息。",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    async def _gen_all():
        idx = 0
        for i in range(n_target):
            v = voices[i % len(voices)]
            txt = scripts[i % len(scripts)] + f" 第{i + 1}条测试播报。"
            rate = ["-8%", "+0%", "+8%", "+15%"][i % 4]
            fp_flac = out_dir / f"edge_{i:04d}_{v.split('-')[-1]}.flac"
            if not fp_flac.exists():
                mp3_tmp = out_dir / f"edge_{i:04d}.mp3"
                try:
                    comm = edge_tts.Communicate(txt, voice=v, rate=rate)
                    await comm.save(str(mp3_tmp))
                    wav, sr = sf.read(str(mp3_tmp), dtype="float32")
                    wav = resample_16k(wav, sr)
                    write_flac_atomic(fp_flac, wav, 16000)
                except Exception:
                    continue
                finally:
                    mp3_tmp.unlink(missing_ok=True)
            try:
                wav, _ = sf.read(str(fp_flac), dtype="float32")
                rows.append({
                    "sample_id": f"edgetts_{i:04d}",
                    "dataset": "EdgeTTS-Blind",
                    "source": f"edge_tts_{v.split('-')[-1]}",
                    "file_path": str(fp_flac.relative_to(ROOT)).replace("\\", "/"),
                    "group_id": f"edgetts_{v}",
                    "label": 1,
                    "split": "blind_test",
                    "effect": "source",
                    "strength": "none",
                    "sha256": wav_sha256(wav),
                })
                idx += 1
            except Exception:
                continue

    try:
        asyncio.run(_gen_all())
    except Exception as e:
        cockpit.log(f"[AudioData] Edge-TTS 合成异常（已降级安全跳过）: {e}")

    if rows:
        meta_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        flag.write_text("1", encoding="utf-8")
        cockpit.log(f"[AudioData] 成功生成外部未见神经 TTS 盲测集: {len(rows)} 条")
    return rows


def generate_modern_tts_train(out_dir: Path, cockpit: CockpitClient) -> List[Dict[str, Any]]:
    """
    生成跨音色/跨口音现代神经中文 TTS 训练、验证与校准池（8 个独立音色）：
    - 严守零泄露铁律：绝不使用盲测集的 4 个标准普通话音色 (Xiaoxiao/Yunxi/Yunjian/Xiaoyi)！
    - 6 个独立音色进 train（390 条），1 个独立音色进 val（45 条），1 个独立音色进 calib（45 条）。
    """
    flag = out_dir / ".modern_tts_train_done"
    meta_p = out_dir / "modern_tts_train_meta.json"
    if flag.exists() and meta_p.exists():
        rows = json.loads(meta_p.read_text(encoding="utf-8"))
        cockpit.log(f"[AudioData] 复用已缓存 8 音色现代神经 TTS 训练池: {len(rows)} 条")
        return rows

    try:
        import edge_tts  # type: ignore
    except Exception:
        cockpit.log("[AudioData] WARN: edge_tts 未安装，跳过现代神经 TTS 训练池生成")
        return []

    voice_plan = [
        ("zh-CN-YunyangNeural", "train", 65),
        ("zh-CN-YunxiaNeural", "train", 65),
        ("zh-CN-liaoning-XiaobeiNeural", "train", 65),
        ("zh-CN-shaanxi-XiaoniNeural", "train", 65),
        ("zh-TW-HsiaoChenNeural", "train", 65),
        ("zh-TW-YunJheNeural", "train", 65),
        ("zh-TW-HsiaoYuNeural", "val", 45),
        ("zh-HK-HiuGaaiNeural", "calib", 45),
    ]
    topics = [
        "今天给大家聊聊手机省电和后台清理的几个实用设置，操作起来非常简单。",
        "很多人刷短视频习惯全程静音，只看字幕其实很容易被合成配音误导。",
        "刚接到社区物业群通知，明天上午九点到十一点小区将进行水压例行检修。",
        "这套公开课主要介绍端侧人工智能如何在断网状态下完成实时音视频推理。",
        "大家在网上看到所谓高收益内部理财项目时，一定要先核实机构资质再做决定。",
        "周末天气预报显示晴转多云，微风三到四级，非常适合带着家人去公园散步。",
        "做自媒体剪辑视频的时候，画面转场和背景音乐音量一定要提前调均衡。",
        "医生建议秋冬季节早晚温差较大，中老年朋友晨练之前记得先充分热身。",
        "刚才快递小哥打来电话说包裹已经放进楼下智能柜，下班记得扫码取件。",
        "最新发布的离线声学检测模型能够在手机本地几十毫秒内识别出拼接伪造片段。",
        "图书馆新到了一批科普读物和编程指南，凭读者证可以免费借阅三十天。",
        "请注意辨别陌生来电，凡是要求屏幕共享或者转账到安全账户的都要提高警惕。",
        "这台笔记本电脑升级固态硬盘以后开机速度快了不少，编译代码也不再卡顿。",
        "听障朋友在观看没有字幕的新闻播报时，往往需要借助震动和视觉高亮辅助理解。",
        "厨房做饭时记得提前打开抽油烟机，保持室内空气流通对呼吸健康很有帮助。",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    idx = 0
    for v, sp, cnt in voice_plan:
        for k in range(cnt):
            txt = topics[(idx + k) % len(topics)] + f" 编号{k + 1}，补充说明第{(k % 7) + 1}点。"
            rate = ["-10%", "-3%", "+0%", "+6%", "+14%"][k % 5]
            pitch = ["-4Hz", "+0Hz", "+4Hz"][k % 3]
            jobs.append((idx, v, sp, txt, rate, pitch))
            idx += 1

    rows: List[Dict[str, Any]] = []

    async def _gen_batch():
        sem = asyncio.Semaphore(6)

        async def _one(j_idx, v, sp, txt, rate, pitch):
            fp_flac = out_dir / sp / f"mtts_{j_idx:04d}_{v.split('-')[-1]}.flac"
            async with sem:
                if not fp_flac.exists():
                    fp_flac.parent.mkdir(parents=True, exist_ok=True)
                    mp3_tmp = out_dir / sp / f"mtts_{j_idx:04d}.mp3"
                    try:
                        comm = edge_tts.Communicate(txt, voice=v, rate=rate, pitch=pitch)
                        await comm.save(str(mp3_tmp))
                        wav, sr = sf.read(str(mp3_tmp), dtype="float32")
                        wav = resample_16k(wav, sr)
                        write_flac_atomic(fp_flac, wav, 16000)
                    except Exception:
                        return None
                    finally:
                        mp3_tmp.unlink(missing_ok=True)
            try:
                wav, _ = sf.read(str(fp_flac), dtype="float32")
                return {
                    "sample_id": f"mtts_{j_idx:04d}",
                    "dataset": "ModernTTS-Train",
                    "source": f"mtts_{v.split('-')[-1]}",
                    "file_path": str(fp_flac.relative_to(ROOT)).replace("\\", "/"),
                    "group_id": f"mtts_{v}",
                    "label": 1,
                    "split": sp,
                    "effect": "source",
                    "strength": "none",
                    "sha256": wav_sha256(wav),
                }
            except Exception:
                return None

        res = await asyncio.gather(*[_one(*j) for j in jobs])
        for item in res:
            if item is not None:
                rows.append(item)

    try:
        asyncio.run(_gen_batch())
    except Exception as e:
        cockpit.log(f"[AudioData] 8 音色现代 TTS 训练池异常: {e}")

    if rows:
        meta_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        flag.write_text("1", encoding="utf-8")
        cockpit.log(f"[AudioData] 成功生成 8 音色跨口音现代神经 TTS 训练池: {len(rows)} 条（与盲测 4 音色 100% 物理隔离！）")
    return rows


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(ROOT))
    ap.add_argument("--smoke", action="store_true", help="极速冒烟模式：仅本地生成少量合成样本验证全链路与零泄露门禁")
    ap.add_argument("--cfad-per-shard", type=int, default=2200)
    ap.add_argument("--itw-per-shard", type=int, default=1800)
    ap.add_argument("--aishell-speakers", type=int, default=14)
    ap.add_argument("--effects-per-class", type=int, default=550)
    ap.add_argument("--edge-tts-n", type=int, default=120)
    ap.add_argument("--cockpit-dir", type=str, default="reports/v35_cloud_cockpit")
    args = ap.parse_args()

    ROOT = Path(args.data_root)
    cockpit = CockpitClient(ROOT / args.cockpit_dir)
    out_pq = ROOT / "03_splits_v3/audio_splits_v35.parquet"
    audit_p = ROOT / "reports/v35_audio_data_audit.json"
    done_flag = ROOT / "02_cleaned_v3/v35_audio/.prepare_done"

    if not args.smoke and done_flag.exists() and out_pq.exists() and audit_p.exists():
        cockpit.set_stage("audio_data", "1. 声学零泄露数据准备", state="skipped", progress_pct=12.0)
        cockpit.log(f"[AudioData] 命中已完成断点，直接复用: {out_pq}")
        return

    cockpit.set_stage("audio_data", "1. 声学零泄露数据准备", state="running", progress_pct=2.0)
    base_dir = ROOT / "02_cleaned_v3/v35_audio"
    base_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261227)
    rows: List[Dict[str, Any]] = []

    if args.smoke:
        # 本地零外网 2 秒冒烟模式：构造 80 条带不同频谱特征的合法波形，验证零泄露切分与训练导出全流程
        cockpit.log("[AudioData SMOKE] 生成 80 条本地冒烟音频样本（零外网依赖）...")
        t = np.arange(48000, dtype=np.float32) / 16000.0
        for i in range(80):
            y = i % 2
            sp = ["train"] * 56 + ["val"] * 8 + ["calib"] * 8 + ["blind_test"] * 8
            split = sp[i]
            f0 = (260 + (i % 7) * 25) if y == 1 else (140 + (i % 7) * 18)
            wav = 0.25 * np.sin(2 * np.pi * f0 * t) + 0.08 * np.sin(2 * np.pi * (f0 * 2.1) * t)
            wav += 0.02 * np.random.RandomState(i).randn(48000).astype(np.float32)
            eff = "source" if i < 60 else AUDIO_EFFECTS[1 + (i % 10)]
            fp = base_dir / "smoke" / split / f"sm_{i:03d}.flac"
            write_flac_atomic(fp, wav, 16000)
            rows.append({
                "sample_id": f"sm_{i:03d}",
                "dataset": "SmokeAudio",
                "source": "smoke_fake" if y == 1 else "smoke_real",
                "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                "group_id": f"sm_grp_{split}_{i}",
                "label": y,
                "split": split,
                "effect": eff,
                "strength": "none" if eff == "source" else ("light" if i % 2 == 0 else "heavy"),
                "sha256": wav_sha256(wav),
            })
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        # --- 1. CFAD（seen 进 train/val/calib；unseen 100% 永久封存仅入 blind_test！）---
        cockpit.log("[AudioData] 1/5 拉取并解码 CFAD 黄金分片（断点幂等）...")
        cfad_info = api.dataset_info("SpeechAntiSpoofingBenchmarks/CFAD", files_metadata=True)
        cfad_pqs = sorted([s.rfilename for s in cfad_info.siblings if s.rfilename.startswith("data/test-") and s.rfilename.endswith(".parquet")])
        # 挑 6 片全覆盖 seen_fake(0,3), seen_real(6,13), unseen_fake(9,11)
        pick_idx = [i for i in (0, 3, 6, 9, 11, 13) if i < len(cfad_pqs)]
        for s_i, idx in enumerate(pick_idx, 1):
            fn = cfad_pqs[idx]
            shard_tag = f"cfad_{idx:02d}"
            meta_cache = base_dir / f".{shard_tag}_rows.json"
            if meta_cache.exists():
                sub_rows = json.loads(meta_cache.read_text(encoding="utf-8"))
                rows.extend(sub_rows)
                cockpit.log(f"  [CFAD {s_i}/{len(pick_idx)}] 命中断点缓存: {shard_tag} ({len(sub_rows)} 条)")
                continue
            lp = hf_hub_download("SpeechAntiSpoofingBenchmarks/CFAD", fn, repo_type="dataset")
            df_s = pd.read_parquet(lp)
            if len(df_s) > args.cfad_per_shard:
                df_s = df_s.sample(args.cfad_per_shard, random_state=42 + idx).reset_index(drop=True)
            sub_rows = []
            for r in df_s.itertuples():
                uid = str(getattr(r, "utterance_id", f"{shard_tag}_{r.Index}"))
                lbl = int(getattr(r, "label", 0))
                aud_obj = getattr(r, "audio", None)
                raw_bytes = aud_obj.get("bytes") if isinstance(aud_obj, dict) else None
                if not raw_bytes:
                    continue
                dec = decode_audio_bytes(raw_bytes)
                if dec is None:
                    continue
                wav, sr = dec
                is_unseen = ("unseen" in uid.lower())
                grp = extract_cfad_group(uid)
                if is_unseen:
                    split = "blind_test"
                    grp = f"unseen_{grp}"
                else:
                    split = assign_split_by_group(grp)
                fp = base_dir / "cfad" / split / f"{re.sub(r'[^A-Za-z0-9_-]', '_', uid)}.flac"
                if not fp.exists():
                    write_flac_atomic(fp, wav, sr)
                sub_rows.append({
                    "sample_id": uid,
                    "dataset": "CFAD-Unseen" if is_unseen else "CFAD-Seen",
                    "source": "cfad_unseen_fake" if (is_unseen and lbl == 1) else ("cfad_unseen_real" if is_unseen else ("cfad_seen_fake" if lbl == 1 else "cfad_seen_real")),
                    "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                    "group_id": grp,
                    "label": lbl,
                    "split": split,
                    "effect": "source",
                    "strength": "none",
                    "sha256": wav_sha256(wav),
                })
            meta_cache.write_text(json.dumps(sub_rows, ensure_ascii=False), encoding="utf-8")
            rows.extend(sub_rows)
            cockpit.log(f"  [CFAD {s_i}/{len(pick_idx)}] 解码完成: {shard_tag} -> {len(sub_rows)} 条")

        # --- 2. AISHELL-1（按独立说话人彻底零泄露隔离，最后 2 位说话人永久进 blind_test！）---
        cockpit.log("[AudioData] 2/5 拉取并解码 AISHELL-1 多说话人真人库...")
        cockpit.set_stage("audio_data", "1. 声学数据: AISHELL-1 说话人零泄露拉取", state="running", progress_pct=5.0)
        ai_info = api.dataset_info("AISHELL/AISHELL-1", files_metadata=True)
        ai_tars = sorted([s.rfilename for s in ai_info.siblings if s.rfilename.endswith(".tar.gz") and "/wav/" in s.rfilename])[: args.aishell_speakers]
        for s_i, fn in enumerate(ai_tars):
            spk = Path(fn).name.replace(".tar.gz", "")
            meta_cache = base_dir / f".aishell_{spk}_rows.json"
            if meta_cache.exists():
                sub_rows = json.loads(meta_cache.read_text(encoding="utf-8"))
                rows.extend(sub_rows)
                continue
            # 严格按说话人隔离：最后 2 位 -> blind_test，倒数第 3 -> calib，倒数第 4 -> val，其余 -> train
            if s_i >= len(ai_tars) - 2:
                split = "blind_test"
            elif s_i == len(ai_tars) - 3:
                split = "calib"
            elif s_i == len(ai_tars) - 4:
                split = "val"
            else:
                split = "train"
            tp = hf_hub_download("AISHELL/AISHELL-1", fn, repo_type="dataset")
            sub_rows = []
            with tarfile.open(tp, "r:gz") as tf:
                members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".wav")]
                rng.shuffle(members)
                for m in members[:320]:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    dec = decode_audio_bytes(fobj.read())
                    if dec is None:
                        continue
                    wav, sr = dec
                    stem = Path(m.name).stem
                    fp = base_dir / "aishell1" / split / f"{stem}.flac"
                    if not fp.exists():
                        write_flac_atomic(fp, wav, sr)
                    sub_rows.append({
                        "sample_id": f"aishell_{stem}",
                        "dataset": "AISHELL-1",
                        "source": "aishell1_unseen_real" if split == "blind_test" else "aishell1_real",
                        "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                        "group_id": f"aishell_spk_{spk}",
                        "label": 0,
                        "split": split,
                        "effect": "source",
                        "strength": "none",
                        "sha256": wav_sha256(wav),
                    })
            meta_cache.write_text(json.dumps(sub_rows, ensure_ascii=False), encoding="utf-8")
            rows.extend(sub_rows)
            cockpit.log(f"  [AISHELL-1 {s_i+1}/{len(ai_tars)}] {spk} ({split}) -> {len(sub_rows)} 条")

        # --- 3. InTheWild（野外名人/社媒真假语音，扩展至 7 分片全面反超 v3.1 野外覆盖）---
        cockpit.log("[AudioData] 3/5 拉取并解码 InTheWild 野外语音分片 (7片)...")
        cockpit.set_stage("audio_data", "1. 声学数据: InTheWild 7分片全覆盖", state="running", progress_pct=7.0)
        itw_info = api.dataset_info("SpeechAntiSpoofingBenchmarks/InTheWild", files_metadata=True)
        itw_pqs = sorted([s.rfilename for s in itw_info.siblings if s.rfilename.startswith("data/test-") and s.rfilename.endswith(".parquet")])[:7]
        for s_i, fn in enumerate(itw_pqs):
            meta_cache = base_dir / f".itw_{s_i:02d}_rows.json"
            if meta_cache.exists():
                rows.extend(json.loads(meta_cache.read_text(encoding="utf-8")))
                continue
            lp = hf_hub_download("SpeechAntiSpoofingBenchmarks/InTheWild", fn, repo_type="dataset")
            df_s = pd.read_parquet(lp)
            if len(df_s) > args.itw_per_shard:
                df_s = df_s.sample(args.itw_per_shard, random_state=100 + s_i).reset_index(drop=True)
            sub_rows = []
            for r in df_s.itertuples():
                uid = str(getattr(r, "utterance_id", f"ITW_{s_i}_{r.Index}"))
                lbl = int(getattr(r, "label", 0))
                aud_obj = getattr(r, "audio", None)
                raw_bytes = aud_obj.get("bytes") if isinstance(aud_obj, dict) else None
                if not raw_bytes:
                    continue
                dec = decode_audio_bytes(raw_bytes)
                if dec is None:
                    continue
                wav, sr = dec
                grp = f"itw_{uid}"
                # 第 3 片中抽 25% 作野外盲测，其余按 group_id 隔离
                if s_i == 2 and (int(hashlib.md5(grp.encode()).hexdigest()[:4], 16) % 4 == 0):
                    split = "blind_test"
                else:
                    split = assign_split_by_group(grp)
                fp = base_dir / "inthewild" / split / f"{re.sub(r'[^A-Za-z0-9_-]', '_', uid)}.flac"
                if not fp.exists():
                    write_flac_atomic(fp, wav, sr)
                sub_rows.append({
                    "sample_id": uid,
                    "dataset": "InTheWild",
                    "source": "itw_fake" if lbl == 1 else "itw_real",
                    "file_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                    "group_id": grp,
                    "label": lbl,
                    "split": split,
                    "effect": "source",
                    "strength": "none",
                    "sha256": wav_sha256(wav),
                })
            meta_cache.write_text(json.dumps(sub_rows, ensure_ascii=False), encoding="utf-8")
            rows.extend(sub_rows)
            cockpit.log(f"  [InTheWild {s_i+1}/{len(itw_pqs)}] -> {len(sub_rows)} 条")

        # --- 4. 现代商用神经中文 TTS（4 音色永久盲测 + 8 独立音色零泄露跨口音训练池）---
        cockpit.set_stage("audio_data", "1. 声学数据: 现代神经中文 TTS (8训/4盲音色零泄露)", state="running", progress_pct=9.0)
        rows.extend(generate_edge_tts_blind(base_dir / "edge_tts_blind", args.edge_tts_n, cockpit))
        rows.extend(generate_modern_tts_train(base_dir / "modern_tts_train", cockpit))

        # --- 5. 10 类严格 split 隔离声学后期增强（对称覆盖真人+AI，不碰 blind_test）---
        cockpit.set_stage("audio_data", "1. 声学数据: 10 类 split 隔离后期加工合成", state="running", progress_pct=10.5)
        eff_cache = base_dir / ".effects_v35_rows.json"
        if eff_cache.exists():
            eff_rows = json.loads(eff_cache.read_text(encoding="utf-8"))
            rows.extend(eff_rows)
            cockpit.log(f"  [Effects] 命中缓存: {len(eff_rows)} 条")
        else:
            bgm_pools = load_bgm_pools(ROOT)
            df_base = pd.DataFrame(rows)
            eff_rows = []
            for eff in AUDIO_EFFECTS[1:]:
                for sp, quota in [("train", int(args.effects_per_class * 0.78)), ("val", int(args.effects_per_class * 0.11)), ("calib", int(args.effects_per_class * 0.11))]:
                    sub = df_base[(df_base["split"] == sp) & (df_base["effect"] == "source")]
                    if len(sub) == 0:
                        continue
                    # 真人与 AI 各取一半，严格对称防标签捷径！
                    half = max(1, quota // 2)
                    p0 = sub[sub["label"] == 0]
                    p1 = sub[sub["label"] == 1]
                    picks = []
                    if len(p0) > 0:
                        picks.append(p0.sample(min(half, len(p0)), random_state=42 + AUDIO_EFFECTS.index(eff)))
                    if len(p1) > 0:
                        picks.append(p1.sample(min(half, len(p1)), random_state=142 + AUDIO_EFFECTS.index(eff)))
                    if not picks:
                        continue
                    picked = pd.concat(picks, ignore_index=True)
                    for k, r in enumerate(picked.itertuples()):
                        strength = "light" if (k % 2 == 0) else "heavy"
                        if eff == "denoise_light":
                            strength = "light"
                        elif eff == "denoise_heavy":
                            strength = "heavy"
                        src_fp = ROOT / str(r.file_path)
                        if not src_fp.exists():
                            continue
                        try:
                            wav, sr = sf.read(str(src_fp), dtype="float32")
                            y_wav = apply_audio_effect(wav, eff, strength, bgm_pools.get(sp, []), rng)
                            out_fp = base_dir / "effects" / sp / eff / f"{r.sample_id}_{eff}_{strength}.flac"
                            if not out_fp.exists():
                                write_flac_atomic(out_fp, y_wav, 16000)
                            eff_rows.append({
                                "sample_id": f"{r.sample_id}_{eff}",
                                "dataset": f"D06_v35_{eff}",
                                "source": str(r.source),
                                "file_path": str(out_fp.relative_to(ROOT)).replace("\\", "/"),
                                "group_id": str(r.group_id),
                                "label": int(r.label),
                                "split": sp,
                                "effect": eff,
                                "strength": strength,
                                "sha256": wav_sha256(y_wav),
                            })
                        except Exception:
                            continue
            eff_cache.write_text(json.dumps(eff_rows, ensure_ascii=False), encoding="utf-8")
            rows.extend(eff_rows)
            cockpit.log(f"  [Effects] 10 类 split 隔离后期合成完毕: {len(eff_rows)} 条")

    # 汇总与三层严格零泄露审计
    df = pd.DataFrame(rows).drop_duplicates(subset=["sha256"]).reset_index(drop=True)
    splits = ["train", "val", "calib", "blind_test"]
    grp_sets = {s: set(df[df["split"] == s]["group_id"].astype(str)) for s in splits}
    sha_sets = {s: set(df[df["split"] == s]["sha256"].astype(str)) for s in splits}
    overlaps_grp = {}
    overlaps_sha = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            overlaps_grp[f"{a}_vs_{b}"] = len(grp_sets[a] & grp_sets[b])
            overlaps_sha[f"{a}_vs_{b}"] = len(sha_sets[a] & sha_sets[b])

    train_sources = set(df[df["split"] == "train"]["dataset"].astype(str))
    assert all(v == 0 for v in overlaps_grp.values()), f"ZERO-LEAKAGE VIOLATION (group_id): {overlaps_grp}"
    assert all(v == 0 for v in overlaps_sha.values()), f"ZERO-LEAKAGE VIOLATION (sha256): {overlaps_sha}"
    assert "EdgeTTS-Blind" not in train_sources and "CFAD-Unseen" not in train_sources, "Blind dataset leaked into train!"

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)

    audit = {
        "output_parquet": str(out_pq),
        "total_rows": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "labels": df["label"].value_counts().to_dict(),
        "datasets": df["dataset"].value_counts().to_dict(),
        "effects": df["effect"].value_counts().to_dict(),
        "zero_leakage_group_overlaps": overlaps_grp,
        "zero_leakage_sha256_overlaps": overlaps_sha,
        "external_blind_in_train": 0,
        "status": "PASS",
    }
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.smoke:
        done_flag.write_text("1", encoding="utf-8")
    cockpit.set_stage("audio_data", "1. 声学零泄露数据准备", state="done", progress_pct=12.0)
    cockpit.log(f"[AudioData PASS] 总样本 {len(df)} 条 | splits={audit['splits']} | 零泄露断言全 0 PASS!")


if __name__ == "__main__":
    main()
