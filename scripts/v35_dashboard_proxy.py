#!/usr/bin/env python3
"""静鉴 · SilentLens v3.5 本地实时指挥台增强代理（http://127.0.0.1:6006）。

零中断增强层：
- 不触碰、不重启云端正在运行的 7 阶段训练主进程；
- 后台每 1.5s 拉取上游 SSH 隧道 http://127.0.0.1:6007/api/status；
- 自动维护按阶段隔离的 Step 级 Loss / LR / 吞吐脉搏历史并持久化至 reports/v35_live_proxy_cache.json；
- 自动解析声学 Pro/Mid Epoch 指标、24槽时序定位 F1、ONNX 体积与 AEGIS 视频抽帧/时序头指标；
- 内置自动健康诊断规则引擎（GPU 温度/利用率/显存、Loss 收敛走势、过拟合、核心红线达标）；
- 对外渲染蓝白实验室满级动效 + 真 3D 圆柱老虎机滚筒 + 5 大交互式 Canvas 图表面板 src/silvereye/v35_dashboard.html。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"D:\SilverEye-Workspace")
HTML_PATH = ROOT / "src/silvereye/v35_dashboard.html"
CACHE_PATH = ROOT / "reports/v35_live_proxy_cache.json"
UPSTREAM_URL = os.environ.get("SILENTLENS_UPSTREAM_URL", "http://127.0.0.1:6007/api/status")
LISTEN_PORT = int(os.environ.get("SILENTLENS_PROXY_PORT", "6006"))

RE_SPD = re.compile(r"([\d.]+)")
RE_ONNX_MB = re.compile(r"(?:mm8_mb|onnx_mb)['\"]?\s*[:=]\s*([\d.]+)")
RE_VID_DONE = re.compile(r"ONNX=([\d.]+)\s*MB")
RE_CFAD = re.compile(r"\[CFAD\s+(\d+)/(\d+)\].*?->\s*(\d+)\s*条")
RE_AISHELL = re.compile(r"\[AISHELL-1\s+(\d+)/(\d+)\]")
RE_ITW = re.compile(r"\[InTheWild\s+(\d+)/(\d+)\]")

_lock = threading.Lock()
_state: Dict[str, Any] = {
    "status": "running",
    "stage": "init",
    "stage_label": "正在连接云端 6007 隧道...",
    "epoch": 0,
    "epoch_total": 0,
    "step": 0,
    "step_total": 0,
    "overall_progress": 0.0,
    "current_loss": None,
    "current_lr": None,
    "loss_delta": None,
    "iter_speed": "--",
    "elapsed_sec": 0.0,
    "prior_elapsed_sec": 0.0,
    "eta_sec": None,
    "resume_note": "断点续训就绪",
    "pipeline_stages": [],
    "stage_states": {},
    "audio_history": [],
    "video_history": [],
    "audio_pk_rows": [],
    "video_pk_rows": [],
    "active_track": "audio_data",
    "track_epochs": {"audio_pro": [], "audio_mid": [], "video_temporal": []},
    "track_onnx_mb": {"audio_pro": None, "audio_mid": None, "video_temporal": None},
    "step_history": [],
    "gpu_history": [],
    "health_alerts": [],
    "data_substep": "等待数据阶段回报",
    "gpu": {},
    "logs": [],
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "upstream_ok": False,
}
_last_step_key = ""
_last_gpu_low_streak = 0
_last_gpu_sample_ts = 0.0


def _load_cache() -> None:
    if not CACHE_PATH.exists():
        return
    try:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        with _lock:
            for k in ("step_history", "gpu_history", "track_onnx_mb"):
                if k in cached and cached[k]:
                    _state[k] = cached[k]
    except Exception:
        pass


def _save_cache() -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _lock:
            payload = {
                "step_history": _state["step_history"][-800:],
                "gpu_history": _state["gpu_history"][-300:],
                "track_onnx_mb": _state["track_onnx_mb"],
            }
        tmp = CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except Exception:
        pass


def _split_audio_history(aud_hist: List[Dict[str, Any]]) -> None:
    pro_eps, mid_eps = [], []
    for r in aud_hist:
        tag = str(r.get("tag") or "")
        if tag.startswith("M"):
            mid_eps.append(r)
        else:
            pro_eps.append(r)
    pro_eps.sort(key=lambda x: int(x.get("epoch") or 0))
    mid_eps.sort(key=lambda x: int(x.get("epoch") or 0))
    _state["track_epochs"]["audio_pro"] = pro_eps
    _state["track_epochs"]["audio_mid"] = mid_eps


def _parse_logs_extra(logs: List[str]) -> None:
    substep = _state.get("data_substep") or "准备中"
    for line in logs:
        if "[AudioData]" in line:
            substep = line.split("[AudioData]", 1)[-1].strip()
        elif "[CFAD " in line:
            m = RE_CFAD.search(line)
            if m:
                substep = f"CFAD 分片 {m.group(1)}/{m.group(2)}（本片 {m.group(3)} 条）"
            else:
                substep = line.split("]", 1)[-1].strip()
        elif "[AISHELL-1 " in line:
            m = RE_AISHELL.search(line)
            if m:
                substep = f"AISHELL-1 说话人 {m.group(1)}/{m.group(2)}"
        elif "[InTheWild " in line:
            m = RE_ITW.search(line)
            if m:
                substep = f"InTheWild 野外语音 {m.group(1)}/{m.group(2)}"
        elif "[Effects]" in line:
            substep = line.split("[Effects]", 1)[-1].strip()
        elif "[AudioData PASS]" in line:
            substep = line.split("[AudioData PASS]", 1)[-1].strip()
        elif "[VideoFeat]" in line:
            substep = line.split("[VideoFeat]", 1)[-1].strip()

        if "[Aud v3.5-pro DONE]" in line:
            m = RE_ONNX_MB.search(line)
            if m:
                _state["track_onnx_mb"]["audio_pro"] = float(m.group(1))
        elif "[Aud v3.5-mid DONE]" in line:
            m = RE_ONNX_MB.search(line)
            if m:
                _state["track_onnx_mb"]["audio_mid"] = float(m.group(1))
        elif "[VideoTemporal DONE]" in line:
            m = RE_VID_DONE.search(line)
            if m:
                _state["track_onnx_mb"]["video_temporal"] = float(m.group(1))
    _state["data_substep"] = substep


def _compute_health_alerts() -> List[Dict[str, str]]:
    global _last_gpu_low_streak
    alerts: List[Dict[str, str]] = []
    gpu = _state.get("gpu") or {}
    util = gpu.get("util_pct")
    temp = gpu.get("temp_c")
    mem_used = gpu.get("mem_used_mb") or 0
    mem_tot = gpu.get("mem_total_mb") or 0
    stage = str(_state.get("stage") or "init")
    status = str(_state.get("status") or "running")

    if temp is not None:
        if temp >= 82:
            alerts.append({"level": "bad", "tag": "高温预警", "msg": f"GPU 核心温度达 {temp:.0f}°C，接近降频阈值，请注意散热。"})
        elif temp >= 75:
            alerts.append({"level": "warn", "tag": "温度提示", "msg": f"GPU 核心温度 {temp:.0f}°C，处于中高负载区间。"})

    gpu_stage = stage in ("audio_pro", "audio_mid", "video_temporal")
    if status == "running":
        if not gpu_stage:
            alerts.append({"level": "info", "tag": "CPU/IO 阶段", "msg": f"当前处于「{_state.get('stage_label', stage)}」，以网络拉取/音频解码/特征缓存为主，GPU 暂歇属正常。"})
        elif util is not None and _state.get("step", 0) > 10:
            if util < 45:
                _last_gpu_low_streak += 1
                if _last_gpu_low_streak >= 4:
                    alerts.append({"level": "warn", "tag": "算力瓶颈", "msg": f"GPU 利用率持续偏低 ({util:.0f}%)，可能受音频重采样或磁盘 IO 限制。"})
            else:
                _last_gpu_low_streak = 0
                alerts.append({"level": "ok", "tag": "算力充沛", "msg": f"GPU 利用率 {util:.0f}% · 显存 {mem_used/1024:.1f}/{mem_tot/1024:.0f} GB · {temp or '--'}°C 满血运行。"})

    # 当前活跃训练轨道的 Step Loss 诊断
    if gpu_stage:
        steps = [p for p in _state["step_history"] if p.get("track") == stage and p.get("loss") is not None]
        if len(steps) >= 8:
            recent = [p["loss"] for p in steps[-5:]]
            prev = [p["loss"] for p in steps[-10:-5]]
            r_avg, p_avg = sum(recent) / len(recent), sum(prev) / len(prev)
            if any(x != x for x in recent):
                alerts.append({"level": "bad", "tag": "数值异常", "msg": f"{stage} 检测到 NaN Loss，请立即检查训练日志！"})
            elif r_avg > p_avg * 1.65:
                alerts.append({"level": "warn", "tag": "Loss 抬升", "msg": f"{stage} 近期 Loss 出现波动（{p_avg:.3f} → {r_avg:.3f}）。"})
            elif r_avg < p_avg:
                alerts.append({"level": "ok", "tag": "收敛健康", "msg": f"{stage} Loss 稳步下行：{p_avg:.3f} → {r_avg:.3f}。"})

    # 声学 Mid / Pro 红线研判
    mid_eps = _state["track_epochs"].get("audio_mid") or []
    pro_eps = _state["track_epochs"].get("audio_pro") or []
    aud_eps = mid_eps if mid_eps else pro_eps
    aud_tag = "声学 Mid-6L" if mid_eps else "声学 Pro-12L"
    if aud_eps:
        le = aud_eps[-1]
        fpr = float(le.get("real_fpr") or 0.0)
        f1 = float(le.get("frame_f1") or 0.0)
        auc = float(le.get("val_auc") or 0.0)
        if fpr <= 0.05 and auc >= 0.95:
            alerts.append({"level": "ok", "tag": "声学红线通关", "msg": f"{aud_tag} Ep {le.get('epoch')} AUC={auc:.4f} · 24槽F1={f1*100:.1f}% · 真人误报 {fpr*100:.2f}% (≤5% 达标！)"})
        else:
            alerts.append({"level": "info", "tag": "声学攻坚", "msg": f"{aud_tag} Ep {le.get('epoch')} AUC={auc:.4f} · 24槽F1={f1*100:.1f}% · 真人误报 {fpr*100:.2f}%。"})

    # 视频时序头 OOD 研判
    vid_eps = _state["track_epochs"].get("video_temporal") or []
    if vid_eps:
        le = vid_eps[-1]
        ood_auc = float(le.get("ood_auc") or 0.0)
        ood_tpr = float(le.get("ood_tpr") or 0.0)
        lvl = "ok" if ood_auc >= 0.85 else "info"
        alerts.append({"level": lvl, "tag": "Sora/Kling OOD", "msg": f"Temporal-Diff Ep {le.get('epoch')} OOD AUC={ood_auc:.4f} · 检出率 {ood_tpr*100:.1f}%。"})

    # 日志错误检测
    recent_logs = (_state.get("logs") or [])[-12:]
    if any(re.search(r"Traceback|RuntimeError|CUDA out of memory|Exception", l) for l in recent_logs):
        alerts.append({"level": "bad", "tag": "日志告警", "msg": "最近 12 行日志出现异常关键字，请切换到「训练日志」查看详情。"})

    if not alerts:
        alerts.append({"level": "info", "tag": "巡检正常", "msg": "未检测到异常告警，云端 7 阶段流水线稳定运行中。"})
    return alerts


def _poll_loop() -> None:
    global _last_step_key, _last_gpu_sample_ts
    tick = 0
    while True:
        try:
            with urllib.request.urlopen(UPSTREAM_URL, timeout=4) as r:
                raw = json.loads(r.read().decode("utf-8"))
            with _lock:
                _state["upstream_ok"] = True
                for k in (
                    "status", "stage", "stage_label", "epoch", "epoch_total",
                    "step", "step_total", "overall_progress", "current_loss",
                    "current_lr", "iter_speed", "elapsed_sec", "prior_elapsed_sec",
                    "eta_sec", "resume_note", "pipeline_stages", "stage_states",
                    "audio_history", "video_history", "audio_pk_rows", "video_pk_rows",
                    "gpu", "logs", "updated_at",
                ):
                    if k in raw:
                        _state[k] = raw[k]

                _split_audio_history(_state.get("audio_history") or [])
                _state["track_epochs"]["video_temporal"] = sorted(
                    list(_state.get("video_history") or []),
                    key=lambda x: int(x.get("epoch") or 0),
                )
                _parse_logs_extra(_state.get("logs") or [])

                st_id = str(raw.get("stage") or "init")
                if st_id in ("audio_pro", "audio_mid", "video_temporal"):
                    _state["active_track"] = st_id
                elif _state["track_epochs"]["video_temporal"]:
                    _state["active_track"] = "video_temporal"
                elif _state["track_epochs"]["audio_mid"]:
                    _state["active_track"] = "audio_mid"
                elif _state["track_epochs"]["audio_pro"]:
                    _state["active_track"] = "audio_pro"
                else:
                    _state["active_track"] = st_id

                # 记录 Step 级曲线
                ep = int(raw.get("epoch") or 0)
                st = int(raw.get("step") or 0)
                st_tot = int(raw.get("step_total") or 0)
                loss = raw.get("current_loss")
                skey = f"{st_id}:{ep}:{st}:{loss}"
                if st_id in ("audio_pro", "audio_mid", "video_temporal", "video_extract") and (ep > 0 or st > 0) and skey != _last_step_key:
                    _last_step_key = skey
                    spd_m = RE_SPD.search(str(raw.get("iter_speed") or ""))
                    spd = float(spd_m.group(1)) if spd_m else 0.0
                    same_track = [p for p in _state["step_history"] if p.get("track") == st_id and p.get("loss") is not None]
                    prev_loss = same_track[-1]["loss"] if same_track else None
                    if loss is not None and prev_loss is not None:
                        _state["loss_delta"] = round(float(loss) - float(prev_loss), 4)
                    _state["step_history"].append({
                        "track": st_id,
                        "epoch": ep,
                        "step": st,
                        "step_total": st_tot,
                        "loss": round(float(loss), 4) if loss is not None else None,
                        "lr": float(raw["current_lr"]) if raw.get("current_lr") is not None else None,
                        "speed": round(spd, 1),
                        "label": f"{st}/{st_tot}" if st_id == "video_extract" else f"{st_id.split('_')[-1]} E{ep}·S{st}",
                        "ts": time.strftime("%H:%M:%S"),
                    })
                    if st_id == "video_extract" and st_tot > 0:
                        rem_s = int((st_tot - st) / max(0.5, spd)) if spd > 0 else 0
                        eta_txt = f"{rem_s // 60}m {rem_s % 60:02d}s" if rem_s > 0 else "计算中"
                        _state["data_substep"] = f"GPU 抽帧 {st}/{st_tot} 条 ({100.0*st/st_tot:.1f}%) · {spd:.1f} vid/s · 剩 ~{eta_txt}"
                        _state.setdefault("_synth_logs", []).append(
                            f"[{time.strftime('%H:%M:%S')}] [VideoFeat GPU] 已抽 {st}/{st_tot} 条 ({100.0*st/st_tot:.1f}%) · {spd:.1f} vid/s · 预计剩余 {eta_txt}"
                        )
                        _state["_synth_logs"] = _state["_synth_logs"][-30:]
                    if len(_state["step_history"]) > 800:
                        _state["step_history"] = _state["step_history"][-800:]

                # 将代理合成的实时抽帧心跳日志无缝拼接到末尾，让日志终端实时滚动
                if st_id == "video_extract" and _state.get("_synth_logs"):
                    base_logs = list(raw.get("logs") or [])
                    _state["logs"] = (base_logs + _state["_synth_logs"])[-120:]

                # 每 4 秒采样一次 GPU/进度遥测曲线（让数据准备阶段也有动态呼吸脉搏）
                now_ts = time.time()
                if now_ts - _last_gpu_sample_ts >= 4.0:
                    _last_gpu_sample_ts = now_ts
                    g = raw.get("gpu") or {}
                    _state["gpu_history"].append({
                        "ts": time.strftime("%H:%M:%S"),
                        "util": float(g.get("util_pct") or 0.0),
                        "mem_pct": round(100.0 * float(g.get("mem_used_mb") or 0.0) / max(1.0, float(g.get("mem_total_mb") or 1.0)), 1),
                        "temp": float(g.get("temp_c") or 0.0),
                        "prog": float(raw.get("overall_progress") or 0.0),
                    })
                    if len(_state["gpu_history"]) > 300:
                        _state["gpu_history"] = _state["gpu_history"][-300:]

                _state["health_alerts"] = _compute_health_alerts()
            tick += 1
            if tick % 4 == 0:
                _save_cache()
        except Exception as e:
            with _lock:
                _state["upstream_ok"] = False
                _state["stage_label"] = f"等待上游隧道响应 ({type(e).__name__})"
        time.sleep(1.5)


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/api/status"):
            with _lock:
                payload = json.dumps(_state, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path in ("/", "/index.html"):
            html = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            self.send_response(404)
            self.end_headers()


def main() -> None:
    _load_cache()
    t = threading.Thread(target=_poll_loop, daemon=True)
    t.start()
    bind_host = os.environ.get("SILENTLENS_BIND_HOST", "0.0.0.0")
    srv = ThreadingHTTPServer((bind_host, LISTEN_PORT), ProxyHandler)
    print(f"[SilentLens v3.5 Cockpit Proxy] http://{bind_host}:{LISTEN_PORT} <- upstream {UPSTREAM_URL}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
