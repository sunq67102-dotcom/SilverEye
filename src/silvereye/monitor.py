"""
银龄慧眼（SilverEye-Base）实时训练监控服务与公网面板模块。
特性：
  1. 零第三方 Web 依赖（纯 Python 标准库 ThreadingHTTPServer），极低内存/CPU 占用，绝不拖慢训练；
  2. 默认监听 0.0.0.0:6006（直接兼容 AutoDL / 恒源云 / 阿里云等云端平台的“自定义服务 6006 公网入口”）；
  3. 零外部 CDN 依赖（内嵌暗黑科研风 HTML5 + 原生 Canvas 实时折线图，手机/电脑自适应，3 秒自动刷新）；
  4. 支持可选 Cloudflare Quick Tunnel（--public-tunnel / ENABLE_TUNNEL=1），在无端口映射的机器上自动生成免费 HTTPS 公网链接；
  5. 持久化状态至 reports/live_status.json 与 reports/metrics_history.jsonl，断点续训重启后历史曲线无缝恢复。
"""
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SilverEye-Base 实时训练监控面板</title>
<style>
  :root {
    --bg: #0b1020; --card: #131a2e; --border: #222d4a;
    --text: #e6edf7; --muted: #8b9bb8; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 18px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
  h1 { font-size: 20px; margin: 0; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 12px; padding: 3px 10px; border-radius: 999px; font-weight: 600; background: #1e293b; color: var(--accent); border: 1px solid var(--border); }
  .badge.running { background: rgba(56,189,248,.15); color: var(--accent); border-color: rgba(56,189,248,.4); }
  .badge.done { background: rgba(52,211,153,.15); color: var(--green); border-color: rgba(52,211,153,.4); }
  .badge.error { background: rgba(251,113,133,.15); color: var(--rose); border-color: rgba(251,113,133,.4); }
  .grid { display: grid; gap: 14px; }
  .grid-4 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .card h2 { font-size: 14px; margin: 0 0 10px 0; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .4px; display: flex; justify-content: space-between; align-items: center; }
  .kpi { font-size: 24px; font-weight: 700; color: var(--text); }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-wrap { width: 100%; height: 10px; background: #1e293b; border-radius: 6px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); transition: width .4s ease; }
  canvas { width: 100%; height: 210px; display: block; background: #0d1426; border-radius: 8px; border: 1px solid #1d2742; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1d2742; }
  th { color: var(--muted); font-weight: 500; }
  td.val { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: var(--accent); text-align: right; }
  .logs { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; background: #090d1a; border: 1px solid #1d2742; border-radius: 8px; padding: 10px; height: 220px; overflow-y: auto; white-space: pre-wrap; color: #cbd5e1; }
  .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }
  .mt { margin-top: 14px; }
  .url-box { font-size: 12px; color: var(--green); word-break: break-all; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>银龄慧眼 · SilverEye-Base 实时训练监控 <span id="stBadge" class="badge">连接中...</span></h1>
      <div id="pubUrl" class="url-box"></div>
    </div>
    <div class="sub" id="lastUpd">上次刷新：--</div>
  </header>

  <div class="grid grid-4">
    <div class="card">
      <h2>当前阶段 / 进度</h2>
      <div class="kpi" id="curStage">--</div>
      <div class="sub" id="curStep">Epoch -- | Step --</div>
      <div class="bar-wrap"><div id="progBar" class="bar-fill" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>实时 Loss & 学习率</h2>
      <div class="kpi" id="curLoss">--</div>
      <div class="sub" id="curLr">LR: -- | Speed: --</div>
    </div>
    <div class="card">
      <h2>GPU / 显存 / 温度</h2>
      <div class="kpi" id="gpuUtil">--</div>
      <div class="sub" id="gpuMem">--</div>
    </div>
    <div class="card">
      <h2>耗时 / 断点续训</h2>
      <div class="kpi" id="elapsed">--</div>
      <div class="sub" id="resumeInfo">断点状态：--</div>
    </div>
  </div>

  <div class="grid grid-2 mt">
    <div class="card">
      <h2>Phase 1 · 视觉模态（Vision）
        <span class="legend"><span><i class="dot" style="background:#38bdf8"></i>Val AUC</span><span><i class="dot" style="background:#fbbf24"></i>Train Loss</span></span>
      </h2>
      <canvas id="cVision" width="600" height="210"></canvas>
    </div>
    <div class="card">
      <h2>Phase 1 · 声学模态（Audio）
        <span class="legend"><span><i class="dot" style="background:#34d399"></i>Val AUC</span><span><i class="dot" style="background:#fbbf24"></i>Train Loss</span></span>
      </h2>
      <canvas id="cAudio" width="600" height="210"></canvas>
    </div>
    <div class="card">
      <h2>Phase 1 · 文本与场景（Text）
        <span class="legend"><span><i class="dot" style="background:#a78bfa"></i>Composite</span><span><i class="dot" style="background:#38bdf8"></i>Risk AUC</span><span><i class="dot" style="background:#fbbf24"></i>Loss</span></span>
      </h2>
      <canvas id="cText" width="600" height="210"></canvas>
    </div>
    <div class="card">
      <h2>Phase 2 · 质量门控融合（AV Fusion）
        <span class="legend"><span><i class="dot" style="background:#fb7185"></i>Val Loss</span><span><i class="dot" style="background:#fbbf24"></i>Train Loss</span></span>
      </h2>
      <canvas id="cFusion" width="600" height="210"></canvas>
    </div>
  </div>

  <div class="grid grid-2 mt">
    <div class="card">
      <h2>训练超参数与数据规模</h2>
      <table id="cfgTable"><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>Phase 3 盲测战报（M1/M2/M3 & 未知生成器/声码器）</h2>
      <table id="benchTable"><tbody><tr><td colspan="2" class="sub">等待 Phase 3 评测完成...</td></tr></tbody></table>
    </div>
  </div>

  <div class="card mt">
    <h2>实时训练日志（自动滚动最新 60 行）</h2>
    <div class="logs" id="logBox">等待日志输出...</div>
  </div>
</div>

<script>
function fmtSec(s) {
  if (s == null || isNaN(s)) return "--";
  s = Math.max(0, Math.floor(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}h ${m}m ${sec}s` : (m > 0 ? `${m}m ${sec}s` : `${sec}s`);
}

function drawChart(canvasId, seriesList) {
  const c = document.getElementById(canvasId);
  if (!c) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 44, r: 16, t: 16, b: 26 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const allVals = [];
  let maxX = 1;
  seriesList.forEach(s => {
    (s.data || []).forEach(pt => {
      if (pt.y != null && isFinite(pt.y)) allVals.push(pt.y);
      if (pt.x > maxX) maxX = pt.x;
    });
  });

  // Grid
  ctx.strokeStyle = "#1d2742";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
  }

  if (allVals.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.fillText("等待该阶段数据...", pad.l + 16, pad.t + ph / 2);
    return;
  }

  let minY = Math.min(...allVals), maxY = Math.max(...allVals);
  if (Math.abs(maxY - minY) < 1e-4) { minY -= 0.1; maxY += 0.1; }
  else { const m = (maxY - minY) * 0.12; minY = Math.max(0, minY - m); maxY += m; }

  ctx.fillStyle = "#8b9bb8";
  ctx.font = "11px monospace";
  for (let i = 0; i <= 4; i++) {
    const val = maxY - ((maxY - minY) * i) / 4;
    const y = pad.t + (ph * i) / 4 + 4;
    ctx.fillText(val.toFixed(2), 4, y);
  }

  seriesList.forEach(s => {
    const pts = (s.data || []).filter(p => p.y != null && isFinite(p.y));
    if (pts.length === 0) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = pad.l + (maxX <= 1 ? pw * 0.5 : ((p.x - 1) / (maxX - 1)) * pw);
      const y = pad.t + (1 - (p.y - minY) / (maxY - minY)) * ph;
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = s.color;
    pts.forEach(p => {
      const x = pad.l + (maxX <= 1 ? pw * 0.5 : ((p.x - 1) / (maxX - 1)) * pw);
      const y = pad.t + (1 - (p.y - minY) / (maxY - minY)) * ph;
      ctx.beginPath(); ctx.arc(x, y, 3.2, 0, Math.PI * 2); ctx.fill();
    });
  });

  // X axis labels
  ctx.fillStyle = "#8b9bb8";
  ctx.fillText("Ep 1", pad.l, H - 6);
  if (maxX > 1) ctx.fillText(`Ep ${maxX}`, W - pad.r - 30, H - 6);
}

function renderKV(tableId, obj) {
  const tb = document.querySelector(`#${tableId} tbody`);
  if (!obj || Object.keys(obj).length === 0) return;
  tb.innerHTML = Object.entries(obj).map(([k, v]) =>
    `<tr><th>${k}</th><td class="val">${typeof v === "object" ? JSON.stringify(v) : v}</td></tr>`
  ).join("");
}

async function poll() {
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    const d = await r.json();
    const b = document.getElementById("stBadge");
    b.textContent = d.status === "done" ? "训练已完成" : (d.status === "error" ? "异常中断" : "训练进行中");
    b.className = "badge " + (d.status || "running");
    document.getElementById("lastUpd").textContent = "上次刷新：" + (d.updated_at || "--");
    document.getElementById("pubUrl").textContent = d.public_url ? ("公网访问地址：" + d.public_url) : "";

    document.getElementById("curStage").textContent = d.stage_label || d.stage || "--";
    document.getElementById("curStep").textContent = `Epoch ${d.epoch || 0}/${d.epoch_total || 0} | Batch ${d.step || 0}/${d.step_total || 0} | 总进度 ${((d.overall_progress || 0) * 100).toFixed(1)}%`;
    document.getElementById("progBar").style.width = `${Math.min(100, Math.max(0, (d.overall_progress || 0) * 100))}%`;

    document.getElementById("curLoss").textContent = d.current_loss != null ? Number(d.current_loss).toFixed(4) : "--";
    document.getElementById("curLr").textContent = `LR: ${d.current_lr != null ? Number(d.current_lr).toExponential(2) : "--"} | ${d.iter_speed || "--"}`;

    const g = d.gpu || {};
    document.getElementById("gpuUtil").textContent = g.name ? `${g.util_pct != null ? g.util_pct + "%" : "Active"}` : "CPU";
    document.getElementById("gpuMem").textContent = g.name ? `${g.name} | 显存 ${g.mem_used_mb || 0}/${g.mem_total_mb || 0} MB | ${g.temp_c || "--"}°C` : "无 CUDA GPU";

    document.getElementById("elapsed").textContent = fmtSec(d.elapsed_sec);
    const etaTxt = d.eta_sec != null ? `ETA ~${fmtSec(d.eta_sec)}` : "计算中";
    document.getElementById("resumeInfo").textContent = `${etaTxt} | 断点: ${d.resume_note || "已启用"}`;

    const h = d.history || {};
    drawChart("cVision", [
      { color: "#38bdf8", data: (h.vision || []).map(x => ({ x: x.epoch, y: x.val_auc })) },
      { color: "#fbbf24", data: (h.vision || []).map(x => ({ x: x.epoch, y: x.train_loss })) },
    ]);
    drawChart("cAudio", [
      { color: "#34d399", data: (h.audio || []).map(x => ({ x: x.epoch, y: x.val_auc })) },
      { color: "#fbbf24", data: (h.audio || []).map(x => ({ x: x.epoch, y: x.train_loss })) },
    ]);
    drawChart("cText", [
      { color: "#a78bfa", data: (h.text || []).map(x => ({ x: x.epoch, y: x.composite })) },
      { color: "#38bdf8", data: (h.text || []).map(x => ({ x: x.epoch, y: x.risk_auc })) },
      { color: "#fbbf24", data: (h.text || []).map(x => ({ x: x.epoch, y: x.train_loss })) },
    ]);
    drawChart("cFusion", [
      { color: "#fb7185", data: (h.fusion || []).map(x => ({ x: x.epoch, y: x.val_loss })) },
      { color: "#fbbf24", data: (h.fusion || []).map(x => ({ x: x.epoch, y: x.train_loss })) },
    ]);

    renderKV("cfgTable", d.config);
    if (d.benchmarks && Object.keys(d.benchmarks).length > 0) {
      renderKV("benchTable", d.benchmarks);
    }

    const logBox = document.getElementById("logBox");
    if (d.logs && d.logs.length > 0) {
      const atBottom = logBox.scrollTop + logBox.clientHeight >= logBox.scrollHeight - 24;
      logBox.textContent = d.logs.join("\n");
      if (atBottom) logBox.scrollTop = logBox.scrollHeight;
    }
  } catch (e) {
    document.getElementById("stBadge").textContent = "等待重连...";
  }
}
poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""


def query_gpu_stats() -> Dict[str, Any]:
    """轻量读取 GPU 型号、显存、利用率和温度（兼容 Windows/Linux）。"""
    if not torch.cuda.is_available():
        return {"name": None}
    info: Dict[str, Any] = {
        "name": torch.cuda.get_device_name(0),
        "mem_used_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024)),
        "mem_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)),
        "util_pct": None,
        "temp_c": None,
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            info["util_pct"] = int(float(parts[0]))
            info["mem_used_mb"] = int(float(parts[1]))
            info["mem_total_mb"] = int(float(parts[2]))
            info["temp_c"] = int(float(parts[3]))
    except Exception:
        pass
    return info


class TrainingMonitor:
    """线程安全的实时训练状态中心 + 内嵌 Web 仪表盘 + 可选 Cloudflare 公网隧道。"""

    def __init__(
        self,
        report_dir: Path,
        port: int = 6006,
        enable_web: bool = True,
        enable_tunnel: bool = False,
        total_units: int = 41,
    ):
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.status_file = self.report_dir / "live_status.json"
        self.history_file = self.report_dir / "metrics_history.jsonl"
        self.port = int(port)
        self.enable_web = enable_web
        self.enable_tunnel = enable_tunnel
        self.total_units = max(1, int(total_units))
        self.completed_units = 0.0
        self.start_time = time.time()
        self.prior_elapsed = 0.0
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._tunnel_proc: Optional[subprocess.Popen] = None
        self._logs: deque = deque(maxlen=80)
        self._last_gpu_ts = 0.0
        self._gpu_cache: Dict[str, Any] = {}

        self.state: Dict[str, Any] = {
            "status": "running",
            "stage": "init",
            "stage_label": "初始化中",
            "epoch": 0,
            "epoch_total": 0,
            "step": 0,
            "step_total": 0,
            "overall_progress": 0.0,
            "current_loss": None,
            "current_lr": None,
            "iter_speed": "--",
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "resume_note": "全新训练",
            "public_url": "",
            "config": {},
            "history": {"vision": [], "audio": [], "text": [], "fusion": []},
            "tier_epochs": {"pro": [], "mid": [], "lite": []},
            "step_history": [],
            "benchmarks": {},
            "gpu": {},
            "logs": [],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def start(self) -> None:
        if self.enable_web:
            self._start_http_server()
        if self.enable_web and self.enable_tunnel:
            self._start_public_tunnel()

    def _start_http_server(self) -> None:
        monitor_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # 静默 HTTP 访问日志，不刷屏训练终端

            def do_GET(self) -> None:
                if self.path.startswith("/api/status"):
                    payload = json.dumps(monitor_ref.snapshot(), ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path in ("/", "/index.html"):
                    tpl = Path(__file__).resolve().parent / "dashboard.html"
                    html = tpl.read_bytes() if tpl.exists() else DASHBOARD_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                else:
                    self.send_response(404)
                    self.end_headers()

        # 若指定端口被占用，自动顺延尝试，保证不阻断训练
        for offset in range(10):
            cand_port = self.port + offset
            try:
                self._server = ThreadingHTTPServer(("0.0.0.0", cand_port), Handler)
                self.port = cand_port
                t = threading.Thread(target=self._server.serve_forever, daemon=True)
                t.start()
                self.log(f"[Monitor] Live Web Dashboard listening at http://0.0.0.0:{self.port} (云端平台可直接打开 6006 自定义服务)")
                return
            except OSError:
                continue
        self.log("[Monitor] WARN: Failed to bind dashboard port; continuing without HTTP server.")

    def _ensure_cloudflared(self) -> Optional[str]:
        existing = shutil.which("cloudflared")
        if existing:
            return existing
        bin_dir = self.report_dir.parent / ".cache" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        sys_name = platform.system().lower()
        arch = platform.machine().lower()
        if sys_name == "linux" and arch in ("x86_64", "amd64"):
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            dst = bin_dir / "cloudflared"
        elif sys_name == "windows":
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
            dst = bin_dir / "cloudflared.exe"
        else:
            return None

        if dst.exists() and dst.stat().st_size > 5_000_000:
            return str(dst)
        try:
            self.log("[Monitor] Downloading standalone cloudflared for zero-config public HTTPS URL...")
            urllib.request.urlretrieve(url, str(dst))
            if sys_name != "windows":
                dst.chmod(dst.stat().st_mode | stat.S_IEXEC)
            return str(dst)
        except Exception as e:
            self.log(f"[Monitor] WARN: cloudflared download skipped ({e}); use cloud platform port {self.port} directly.")
            return None

    def _start_public_tunnel(self) -> None:
        cf = self._ensure_cloudflared()
        if not cf:
            return
        try:
            self._tunnel_proc = subprocess.Popen(
                [cf, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{self.port}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def _watch():
                pat = re.compile(r"https://[a-zA-Z0-9\-]+\.trycloudflare\.com")
                assert self._tunnel_proc is not None and self._tunnel_proc.stdout is not None
                for line in self._tunnel_proc.stdout:
                    m = pat.search(line)
                    if m:
                        url = m.group(0)
                        with self._lock:
                            self.state["public_url"] = url
                        self.log(f"[Monitor] PUBLIC DASHBOARD URL: {url}")
                        self._flush_status_file()
                        break

            threading.Thread(target=_watch, daemon=True).start()
        except Exception as e:
            self.log(f"[Monitor] WARN: public tunnel failed to start ({e}).")

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(msg, flush=True)
        with self._lock:
            self._logs.append(line)

    def set_config(self, cfg: Dict[str, Any]) -> None:
        with self._lock:
            self.state["config"] = cfg
        self._flush_status_file()

    def restore_history(self, history: Dict[str, List[Dict[str, Any]]], prior_elapsed: float, completed_units: float, note: str) -> None:
        with self._lock:
            for k in ("vision", "audio", "text", "fusion"):
                if k in history:
                    self.state["history"][k] = list(history[k])
            self.prior_elapsed = float(prior_elapsed)
            self.completed_units = float(completed_units)
            self.state["resume_note"] = note
        self._flush_status_file()

    def update_step(
        self,
        stage: str,
        stage_label: str,
        epoch: int,
        epoch_total: int,
        step: int,
        step_total: int,
        loss: Optional[float] = None,
        lr: Optional[float] = None,
        iter_speed: str = "--",
        unit_base: float = 0.0,
    ) -> None:
        frac = (step / max(1, step_total)) if step_total > 0 else 0.0
        cur_units = unit_base + max(0, epoch - 1) + frac
        prog = min(0.99, cur_units / self.total_units)
        elapsed = self.prior_elapsed + (time.time() - self.start_time)
        session_units = max(0.0, cur_units - self.completed_units)
        session_time = max(1e-3, time.time() - self.start_time)
        eta = ((self.total_units - cur_units) / (session_units / session_time)) if session_units > 0.05 else None

        with self._lock:
            self.state.update({
                "stage": stage,
                "stage_label": stage_label,
                "epoch": epoch,
                "epoch_total": epoch_total,
                "step": step,
                "step_total": step_total,
                "overall_progress": round(prog, 4),
                "current_loss": round(loss, 4) if loss is not None else self.state["current_loss"],
                "current_lr": lr if lr is not None else self.state["current_lr"],
                "iter_speed": iter_speed,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta, 1) if eta is not None else None,
            })
            if loss is not None and epoch > 0 and step > 0:
                tier_k = stage.split("_", 1)[1] if stage.startswith("vis_") else stage
                sh = self.state.setdefault("step_history", [])
                sh.append({
                    "tier": tier_k,
                    "epoch": epoch,
                    "step": step,
                    "loss": round(float(loss), 4),
                    "lr": float(lr) if lr is not None else None,
                    "speed": float(iter_speed.split()[0]) if iter_speed and iter_speed[0].isdigit() else 0.0,
                    "label": f"{tier_k} E{epoch}·S{step}",
                    "ts": time.strftime("%H:%M:%S"),
                })
                if len(sh) > 600:
                    del sh[:-600]

    def record_epoch(self, stage: str, metrics: Dict[str, Any], unit_after: float) -> None:
        elapsed = self.prior_elapsed + (time.time() - self.start_time)
        rec = {"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **metrics}
        with self._lock:
            # 支持原有 vision/audio/text/fusion 以及任意新多档 stage (如 vis_pro / vis_mid / vis_lite)
            hist_arr = self.state["history"].setdefault(stage, [])
            hist_arr[:] = [x for x in hist_arr if x.get("epoch") != metrics.get("epoch")]
            hist_arr.append(metrics)
            if stage.startswith("vis_"):
                tk = stage.split("_", 1)[1]
                te = self.state.setdefault("tier_epochs", {}).setdefault(tk, [])
                te[:] = [x for x in te if x.get("epoch") != metrics.get("epoch")]
                te.append(metrics)
            self.state["overall_progress"] = round(min(0.99, unit_after / self.total_units), 4)
            self.state["elapsed_sec"] = round(elapsed, 1)
        try:
            with self.history_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
        self._flush_status_file()

    def set_benchmarks(self, bench: Dict[str, Any]) -> None:
        with self._lock:
            self.state["benchmarks"] = bench
        self._flush_status_file()

    def set_status(self, status: str, stage_label: Optional[str] = None, progress: Optional[float] = None) -> None:
        with self._lock:
            self.state["status"] = status
            if stage_label is not None:
                self.state["stage_label"] = stage_label
            if progress is not None:
                self.state["overall_progress"] = round(progress, 4)
            self.state["elapsed_sec"] = round(self.prior_elapsed + (time.time() - self.start_time), 1)
            if status == "done":
                self.state["eta_sec"] = 0.0
        self._flush_status_file()

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        if now - self._last_gpu_ts >= 3.0:
            self._gpu_cache = query_gpu_stats()
            self._last_gpu_ts = now
        with self._lock:
            snap = dict(self.state)
            snap["gpu"] = dict(self._gpu_cache)
            snap["logs"] = list(self._logs)
            snap["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            snap["elapsed_sec"] = round(self.prior_elapsed + (now - self.start_time), 1) if snap["status"] == "running" else snap["elapsed_sec"]
            return snap

    def _flush_status_file(self) -> None:
        try:
            tmp = self.status_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.status_file)
        except Exception:
            pass

    def close(self) -> None:
        self._flush_status_file()
        if self._tunnel_proc is not None:
            try:
                self._tunnel_proc.terminate()
            except Exception:
                pass
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
