#!/usr/bin/env python3
"""SilverEye v3.2 本地实时指挥台代理服务（http://127.0.0.1:6008）。

零中断增强层：
- 不触碰、不重启云端正在运行的训练进程；
- 后台每 1.5s 拉取 http://127.0.0.1:6007/api/status；
- 自动结构化解析 v3.2 日志中的 Epoch 指标、ONNX 导出体积、calib 阈值与 Step 级 Loss/LR/速度；
- 自动执行健康诊断规则引擎（过拟合 / Loss 突增或停滞 / GPU 利用率瓶颈 / 温度预警 / 视频误报达标）；
- 持久化 step_history 与 tier_epochs 到 reports/v32_live_proxy_cache.json，刷新浏览器曲线不丢；
- 对外提供全新蓝白简约 + 满级动效 + 真 3D 老虎机滚筒面板 src/silvereye/dashboard.html。
"""

from __future__ import annotations

import ast
import json
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(r"D:\SilverEye-Workspace")
HTML_PATH = ROOT / "src/silvereye/dashboard.html"
CACHE_PATH = ROOT / "reports/v32_live_proxy_cache.json"
UPSTREAM_URL = "http://127.0.0.1:6007/api/status"
LISTEN_PORT = 6008

RE_EP = re.compile(
    r"\[Vis v3\.2-(pro|mid|lite) Ep (\d+)/(\d+)\]\s+"
    r"AUC=([\d.]+)\s+gen=([\d.]+)\s+vidAUC=([\d.]+)\s+"
    r"视频真误报=([\d.]+)%\s+UI误报=([\d.]+)%\s+"
    r"全真误报=([\d.]+)%\s+加工准=([\d.]+)%"
)
RE_ONNX = re.compile(r"\[Vis v3\.2-(pro|mid|lite) ONNX\]\s+(\{.*?\})\s*\|\s*calib=(\{.*?\})")
RE_START = re.compile(r"\[Vision v3\.2-(pro|mid|lite)\]")
RE_SPD = re.compile(r"([\d.]+)")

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
    "eta_sec": None,
    "active_tier": "pro",
    "tier_status": {"pro": "queued", "mid": "queued", "lite": "queued"},
    "tier_epochs": {"pro": [], "mid": [], "lite": []},
    "tier_onnx": {"pro": {}, "mid": {}, "lite": {}},
    "tier_calib": {"pro": {}, "mid": {}, "lite": {}},
    "step_history": [],
    "health_alerts": [],
    "gpu": {},
    "logs": [],
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
_last_step_key = ""
_last_gpu_low_streak = 0


def _load_cache() -> None:
    if not CACHE_PATH.exists():
        return
    try:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        with _lock:
            for k in ("tier_epochs", "tier_onnx", "tier_calib", "step_history"):
                if k in cached and cached[k]:
                    _state[k] = cached[k]
    except Exception:
        pass


def _save_cache() -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _lock:
            payload = {
                "tier_epochs": _state["tier_epochs"],
                "tier_onnx": _state["tier_onnx"],
                "tier_calib": _state["tier_calib"],
                "step_history": _state["step_history"][-600:],
            }
        tmp = CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except Exception:
        pass


def _parse_logs_into_state(logs: List[str], active_stage: str, status: str) -> None:
    seen_tiers = set()
    for line in logs:
        ms = RE_START.search(line)
        if ms:
            seen_tiers.add(ms.group(1))
        me = RE_EP.search(line)
        if me:
            t, ep, _, auc, gen, vid_auc, vid_fpr, ui_fpr, all_fpr, d03_acc = me.groups()
            ep_i = int(ep)
            rec = {
                "epoch": ep_i,
                "loss": None,
                "auc_all": float(auc),
                "auc_general_v31": float(gen),
                "auc_video_v32": float(vid_auc),
                "real_video_fpr": float(vid_fpr) / 100.0,
                "ui_poster_fpr": float(ui_fpr) / 100.0,
                "real_fpr_alert": float(all_fpr) / 100.0,
                "d03_effect_acc": float(d03_acc) / 100.0,
            }
            # 若 step_history 有该档位该 epoch 的最新 loss，自动回填
            ep_losses = [
                p["loss"]
                for p in _state["step_history"]
                if p.get("tier") == t and p.get("epoch") == ep_i and p.get("loss") is not None
            ]
            if ep_losses:
                rec["loss"] = round(ep_losses[-1], 4)

            arr = _state["tier_epochs"].setdefault(t, [])
            existing = next((x for x in arr if x["epoch"] == ep_i), None)
            if existing is None:
                arr.append(rec)
                arr.sort(key=lambda x: x["epoch"])
            else:
                if rec["loss"] is not None:
                    existing["loss"] = rec["loss"]
                for k, v in rec.items():
                    if k != "loss":
                        existing[k] = v

        mo = RE_ONNX.search(line)
        if mo:
            t, onnx_s, cal_s = mo.groups()
            try:
                _state["tier_onnx"][t] = ast.literal_eval(onnx_s)
                _state["tier_calib"][t] = ast.literal_eval(cal_s)
            except Exception:
                pass

    # 判定当前活跃档位与三档状态机
    active_tier = _state["active_tier"]
    m_st = re.match(r"vis_(pro|mid|lite)", str(active_stage or ""))
    if m_st:
        active_tier = m_st.group(1)
    elif "lite" in seen_tiers:
        active_tier = "lite"
    elif "mid" in seen_tiers:
        active_tier = "mid"
    elif "pro" in seen_tiers:
        active_tier = "pro"
    _state["active_tier"] = active_tier

    for t in ("pro", "mid", "lite"):
        if status == "done" or _state["tier_onnx"].get(t):
            _state["tier_status"][t] = "done" if (_state["tier_onnx"].get(t) or t in seen_tiers) else "queued"
        elif t == active_tier and t in seen_tiers:
            _state["tier_status"][t] = "running"
        elif t in seen_tiers and t != active_tier:
            # 后续档位已启动则前档位可视为已完成
            _state["tier_status"][t] = "done"
        else:
            _state["tier_status"][t] = "queued"


def _compute_health_alerts() -> List[Dict[str, str]]:
    global _last_gpu_low_streak
    alerts: List[Dict[str, str]] = []
    gpu = _state.get("gpu") or {}
    util = gpu.get("util_pct")
    temp = gpu.get("temp_c")
    mem_used = gpu.get("mem_used_mb") or 0
    mem_tot = gpu.get("mem_total_mb") or 0

    if temp is not None:
        if temp >= 82:
            alerts.append({"level": "bad", "tag": "高温预警", "msg": f"GPU 核心温度达 {temp}°C，接近降频阈值，建议关注散热。"})
        elif temp >= 75:
            alerts.append({"level": "warn", "tag": "温度提示", "msg": f"GPU 核心温度 {temp}°C，处于中高负载区间。"})
    if util is not None and _state.get("status") == "running" and _state.get("step", 0) > 25:
        if util < 55:
            _last_gpu_low_streak += 1
            if _last_gpu_low_streak >= 4:
                alerts.append({"level": "warn", "tag": "算力瓶颈", "msg": f"GPU 利用率持续偏低 ({util}%)，可能受 DataLoader 解码或 IO 限制。"})
        else:
            _last_gpu_low_streak = 0
            alerts.append({"level": "ok", "tag": "算力充沛", "msg": f"GPU 利用率 {util}% · 显存 {mem_used/1024:.1f}/{mem_tot/1024:.0f} GB，满血吞吐中。"})

    # 曲线与 Loss 趋势诊断（严格只看当前活跃档位，绝不把 pro 与 mid 混算）
    t = _state.get("active_tier", "pro")
    steps = [p for p in (_state.get("step_history") or []) if (p.get("tier") or "pro") == t]
    if len(steps) >= 8:
        recent = [p["loss"] for p in steps[-6:] if p.get("loss") is not None]
        prev = [p["loss"] for p in steps[-12:-6] if p.get("loss") is not None]
        if recent and prev:
            if any(x != x for x in recent):
                alerts.append({"level": "bad", "tag": "数值异常", "msg": f"v3.2-{t} 检测到 NaN Loss，请立即检查训练日志！"})
            elif sum(recent) / len(recent) > (sum(prev) / len(prev)) * 1.65:
                alerts.append({"level": "warn", "tag": "Loss 波动", "msg": f"v3.2-{t} 近期 Loss 出现明显抬升。"})
            elif sum(recent) / len(recent) < sum(prev) / len(prev):
                alerts.append({"level": "ok", "tag": "收敛健康", "msg": f"v3.2-{t} Loss 稳步下行：{sum(prev)/len(prev):.3f} → {sum(recent)/len(recent):.3f}"})

    # 当前档位过拟合与红线检查
    eps = _state["tier_epochs"].get(t) or []
    if len(eps) >= 3:
        last3 = eps[-3:]
        if last3[-1]["auc_all"] < last3[-2]["auc_all"] < last3[-3]["auc_all"]:
            alerts.append({"level": "warn", "tag": "过拟合风险", "msg": f"v3.2-{t} 全量 AUC 连续 2 轮回落，将依赖最优权重回滚保护。"})
    if eps:
        le = eps[-1]
        fpr = le.get("real_video_fpr", 1.0)
        if fpr <= 0.05:
            alerts.append({"level": "ok", "tag": "红线通关", "msg": f"v3.2-{t} Ep {le['epoch']} 视频真误报降至 {fpr*100:.2f}% (≤5% 达标！)"})
        else:
            alerts.append({"level": "info", "tag": "攻坚中", "msg": f"v3.2-{t} 当前视频真误报 {fpr*100:.2f}%，距 ≤5% 目标还差 {(fpr-0.05)*100:.2f} pt。"})

    if not alerts:
        alerts.append({"level": "info", "tag": "巡检正常", "msg": "未检测到异常告警，正在持续采集训练遥测数据。"})
    return alerts


def _poll_loop() -> None:
    global _last_step_key
    tick = 0
    while True:
        try:
            with urllib.request.urlopen(UPSTREAM_URL, timeout=4) as r:
                raw = json.loads(r.read().decode("utf-8"))
            with _lock:
                for k in (
                    "status", "stage", "stage_label", "epoch", "epoch_total",
                    "step", "step_total", "overall_progress", "current_loss",
                    "current_lr", "iter_speed", "elapsed_sec", "eta_sec", "gpu", "logs", "updated_at"
                ):
                    if k in raw:
                        _state[k] = raw[k]

                _parse_logs_into_state(raw.get("logs") or [], raw.get("stage", ""), raw.get("status", "running"))

                # 记录 Step 级曲线
                t_key = _state["active_tier"]
                ep = int(raw.get("epoch") or 0)
                st = int(raw.get("step") or 0)
                loss = raw.get("current_loss")
                skey = f"{t_key}:{ep}:{st}"
                if ep > 0 and st > 0 and loss is not None and skey != _last_step_key:
                    _last_step_key = skey
                    spd_m = RE_SPD.search(str(raw.get("iter_speed") or ""))
                    spd = float(spd_m.group(1)) if spd_m else 0.0
                    prev_loss = _state["step_history"][-1]["loss"] if _state["step_history"] else None
                    if prev_loss is not None:
                        _state["loss_delta"] = round(float(loss) - float(prev_loss), 4)
                    _state["step_history"].append({
                        "tier": t_key,
                        "epoch": ep,
                        "step": st,
                        "loss": round(float(loss), 4),
                        "lr": float(raw["current_lr"]) if raw.get("current_lr") is not None else None,
                        "speed": round(spd, 1),
                        "label": f"{t_key} E{ep}·S{st}",
                        "ts": time.strftime("%H:%M:%S"),
                    })
                    if len(_state["step_history"]) > 600:
                        _state["step_history"] = _state["step_history"][-600:]

                # 用实时已知总轮数重新精准估算 overall_progress 与 ETA
                _state["health_alerts"] = _compute_health_alerts()
            tick += 1
            if tick % 4 == 0:
                _save_cache()
        except Exception as e:
            with _lock:
                _state["stage_label"] = f"等待上游 6007 响应 ({type(e).__name__})"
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
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path in ("/", "/index.html"):
            html = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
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
    srv = ThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), ProxyHandler)
    print(f"[Dashboard v2] Blue-White Lab UI live at http://127.0.0.1:{LISTEN_PORT} (upstream {UPSTREAM_URL})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
