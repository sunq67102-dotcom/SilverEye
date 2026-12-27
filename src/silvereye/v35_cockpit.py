# -*- coding: utf-8 -*-
"""
SilentLens v3.5 云端双任务实时训练驾驶舱（AutoDL 6006 端口免配置直连）
特性：
  - 零外部 CDN 依赖（纯原生 HTML/CSS/SVG + JSON 轮询），内网/手机浏览器打开秒渲染；
  - 完整跟踪 7 阶段流水线（声学数据 -> 声学Pro -> 声学Mid+24槽 -> 声学盲测PK -> 视频AEGIS抽帧 -> 时序头训练 -> OOD消融）；
  - 持久化断点恢复：重启继续训练时自动回读 live_status.json，历史曲线与已完成阶段无缝衔接；
  - 实时采集 nvidia-smi 显存 / 利用率 / 温度，并支持前端实时渲染双模态曲线、对比大表与滚动日志。
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

PIPELINE_STAGES = [
    ("audio_data", "1. 声学零泄露数据准备"),
    ("audio_pro", "2. 声学 Pro-12L 教师"),
    ("audio_mid", "3. 声学 Mid-6L + 24槽热力"),
    ("audio_audit", "4. 声学 v3.1 vs v3.5 盲测PK"),
    ("video_extract", "5. AEGIS 视频帧特征抽取"),
    ("video_temporal", "6. 时序运动头 Temporal-Diff"),
    ("video_audit", "7. Sora/Kling OOD 消融导出"),
]

COCKPIT_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>静鉴 · SilentLens v3.5 云端双模态训练实时驾驶舱</title>
<style>
  :root {
    --bg: #f4f7fb; --card: #ffffff; --border: #e2e8f0;
    --ink: #0f172a; --muted: #64748b; --blue: #2563eb; --blue-soft: #eff6ff;
    --green: #059669; --green-soft: #ecfdf5; --amber: #d97706; --amber-soft: #fffbeb;
    --red: #e11d48; --red-soft: #fff1f2; --mono: "JetBrains Mono", Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--ink); }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 18px 20px 36px; }
  .top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 16px 20px; box-shadow: 0 2px 10px rgba(15,23,42,.04); }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo { width: 40px; height: 40px; border-radius: 12px; background: linear-gradient(135deg,#2563eb,#0ea5e9); color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 16px; }
  .title { font-size: 18px; font-weight: 800; letter-spacing: .2px; }
  .sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .pill { font-size: 12px; font-weight: 700; padding: 5px 12px; border-radius: 999px; border: 1px solid var(--border); background: #f8fafc; }
  .pill.running { background: var(--blue-soft); color: var(--blue); border-color: #bfdbfe; }
  .pill.done { background: var(--green-soft); color: var(--green); border-color: #a7f3d0; }
  .pill.error { background: var(--red-soft); color: var(--red); border-color: #fecdd3; }
  .pill.resume { background: var(--amber-soft); color: var(--amber); border-color: #fde68a; }

  .stages { display: grid; grid-template-columns: repeat(7, minmax(130px, 1fr)); gap: 8px; margin-top: 14px; overflow-x: auto; }
  .st { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 10px 11px; transition: .2s; }
  .st.running { border-color: var(--blue); background: var(--blue-soft); box-shadow: 0 0 0 2px rgba(37,99,235,.12); }
  .st.done { border-color: #a7f3d0; background: var(--green-soft); }
  .st.skipped { border-color: #cbd5e1; background: #f8fafc; opacity: .85; }
  .st .st-t { font-size: 11.5px; font-weight: 700; line-height: 1.3; }
  .st .st-s { font-size: 11px; margin-top: 5px; color: var(--muted); font-family: var(--mono); }
  .st.running .st-s { color: var(--blue); font-weight: 700; }
  .st.done .st-s { color: var(--green); font-weight: 700; }

  .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 14px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; }
  .kpi .k { font-size: 12px; color: var(--muted); font-weight: 600; }
  .kpi .v { font-size: 22px; font-weight: 800; margin-top: 4px; font-family: var(--mono); }
  .kpi .d { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-bg { height: 9px; background: #e2e8f0; border-radius: 99px; overflow: hidden; margin-top: 8px; }
  .bar-fg { height: 100%; background: linear-gradient(90deg, #2563eb, #06b6d4); border-radius: 99px; transition: width .4s ease; }

  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-top: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
  .card h3 { margin: 0 0 10px; font-size: 14.5px; font-weight: 800; display: flex; justify-content: space-between; align-items: center; }
  .chart-box { width: 100%; height: 220px; background: #fafcff; border: 1px solid #eef2f7; border-radius: 10px; overflow: hidden; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid #eef2f7; }
  th { background: #f8fafc; color: #334155; font-weight: 700; font-size: 11.5px; }
  td.num { font-family: var(--mono); font-weight: 700; }
  .good { color: var(--green); }
  .warn { color: var(--amber); }
  .bad { color: var(--red); }
  .logs { background: #0f172a; color: #e2e8f0; border-radius: 12px; padding: 12px 14px; font-family: var(--mono); font-size: 11.8px; line-height: 1.55; height: 260px; overflow-y: auto; white-space: pre-wrap; word-break: break-all; }
  .muted { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <div class="logo">静鉴</div>
      <div>
        <div class="title">SilentLens v3.5 云端双模态训练实时驾驶舱</div>
        <div class="sub">声学 v3.5 (WavLM-12L→6L + 24槽时序定位) × 视频时序头 Temporal-Diff v3.5 (AEGIS Sora/Kling OOD)</div>
      </div>
    </div>
    <div class="badges">
      <span id="statusPill" class="pill running">● 运行中</span>
      <span id="resumePill" class="pill resume">断点续训就绪</span>
      <span id="updPill" class="pill">更新: --</span>
    </div>
  </div>

  <div id="stagesBar" class="stages"></div>

  <div class="grid4">
    <div class="kpi">
      <div class="k">当前阶段 / 进度</div>
      <div id="kStage" class="v" style="font-size:16px">--</div>
      <div class="bar-bg"><div id="overallBar" class="bar-fg" style="width:0%"></div></div>
      <div id="kStep" class="d">Epoch -- · Step -- · 总进度 0%</div>
    </div>
    <div class="kpi">
      <div class="k">实时 Loss / 学习率 / 吞吐</div>
      <div id="kLoss" class="v">--</div>
      <div id="kSpeed" class="d">LR: -- · 速度: --</div>
    </div>
    <div class="kpi">
      <div class="k">GPU 遥测（nvidia-smi）</div>
      <div id="kGpu" class="v" style="font-size:16px">--</div>
      <div id="kGpuDetail" class="d">显存 -- · 利用率 -- · 温度 --</div>
    </div>
    <div class="kpi">
      <div class="k">已运行 / 预计剩余 (ETA)</div>
      <div id="kTime" class="v">--</div>
      <div id="kEta" class="d">预计剩余: 计算中...</div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3><span>📈 声学 v3.5 实时收敛曲线（AUC / 24槽定位 F1 / 真人误报）</span><span id="audMeta" class="muted">--</span></h3>
      <div id="chartAudio" class="chart-box"></div>
    </div>
    <div class="card">
      <h3><span>🎬 视频时序头 Temporal-Diff v3.5 收敛曲线（Val AUC / OOD 跃升）</span><span id="vidMeta" class="muted">--</span></h3>
      <div id="chartVideo" class="chart-box"></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3><span>🏆 声学严苛盲测大 PK（现役 v3.1-mid vs 新训 v3.5-mid ONNX）</span><span id="audPkTag" class="muted">等待阶段 4</span></h3>
      <table>
        <thead><tr><th>盲测工况（零泄露）</th><th>旧版 v3.1</th><th>新版 v3.5</th><th>提升</th></tr></thead>
        <tbody id="tblAudioPk"><tr><td colspan="4" class="muted">声学训练完成后自动开展 7 大极端工况同口径盲测 PK...</td></tr></tbody>
      </table>
    </div>
    <div class="card">
      <h3><span>🚀 视频 Sora / Kling 跨家族 OOD 消融（单帧 vs 时序运动头）</span><span id="vidPkTag" class="muted">等待阶段 7</span></h3>
      <table>
        <thead><tr><th>AEGIS Hard OOD 指标</th><th>仅单帧 v3.5-mid</th><th>+Temporal-Diff</th><th>提升</th></tr></thead>
        <tbody id="tblVideoPk"><tr><td colspan="4" class="muted">视频时序头训练完成后自动在 Sora/Kling 436 条困难视频上评测...</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="card" style="margin-top:14px">
    <h3><span>🖥️ 云端实时日志终端（最近 120 行）</span><span id="logCount" class="muted">0 行</span></h3>
    <div id="logBox" class="logs">等待云端任务日志接入...</div>
  </div>
</div>

<script>
const fmtDur = s => {
  if (s == null || isNaN(s)) return "--";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2,'0')}m` : `${m}m ${String(sec).padStart(2,'0')}s`;
};
const fmtPct = v => (v == null || isNaN(v)) ? "--" : (v * 100).toFixed(1) + "%";

function renderSvgChart(elId, rows, series) {
  const el = document.getElementById(elId);
  if (!rows || rows.length === 0) {
    el.innerHTML = `<div style="height:100%;display:flex;align-items:center;justify-content:center;color:#94a3b8;font-size:12.5px">等待首轮 Epoch 指标回报...</div>`;
    return;
  }
  const W = 540, H = 210, padL = 42, padR = 16, padT = 22, padB = 26;
  const cw = W - padL - padR, ch = H - padT - padB;
  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const y = padT + ch * (i / 4);
    const val = (1 - i / 4).toFixed(2);
    grid += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL-6}" y="${y+3}" font-size="10" fill="#64748b" text-anchor="end">${val}</text>`;
  }
  let paths = "", legend = "";
  series.forEach((sr, idx) => {
    const pts = rows.map((r, i) => {
      const x = padL + (rows.length === 1 ? cw / 2 : cw * (i / (rows.length - 1)));
      const raw = r[sr.key];
      if (raw == null || isNaN(raw)) return null;
      const v = Math.max(0, Math.min(1, Number(raw)));
      const y = padT + ch * (1 - v);
      return [x, y, v];
    }).filter(Boolean);
    if (pts.length > 0) {
      const d = pts.map((p, i) => (i === 0 ? `M${p[0]},${p[1]}` : `L${p[0]},${p[1]}`)).join(" ");
      paths += `<path d="${d}" fill="none" stroke="${sr.color}" stroke-width="2.2"/>`;
      pts.forEach(p => { paths += `<circle cx="${p[0]}" cy="${p[1]}" r="3" fill="${sr.color}"/>`; });
      const lastV = pts[pts.length - 1][2];
      legend += `<g transform="translate(${padL + idx * 140}, 12)"><rect width="9" height="9" rx="2" fill="${sr.color}" y="-8"/><text x="13" y="0" font-size="10.5" fill="#1e293b" font-weight="600">${sr.label}: ${(lastV*100).toFixed(1)}%</text></g>`;
    }
  });
  let xLabels = "";
  rows.forEach((r, i) => {
    const x = padL + (rows.length === 1 ? cw / 2 : cw * (i / (rows.length - 1)));
    xLabels += `<text x="${x}" y="${H-8}" font-size="9.5" fill="#64748b" text-anchor="middle">${r.tag || ('E'+r.epoch)}</text>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">${grid}${paths}${legend}${xLabels}</svg>`;
}

function renderPkTable(elId, rows) {
  const tb = document.getElementById(elId);
  if (!rows || rows.length === 0) return;
  tb.innerHTML = rows.map(r => {
    const cls = r.delta_positive === true ? "good" : (r.delta_positive === false ? "bad" : "");
    return `<tr><td>${r.metric}</td><td class="num">${r.old}</td><td class="num good">${r.new}</td><td class="num ${cls}">${r.delta}</td></tr>`;
  }).join("");
}

async function poll() {
  try {
    const res = await fetch("/api/status?t=" + Date.now());
    const d = await res.json();

    const sp = document.getElementById("statusPill");
    sp.className = "pill " + (d.status || "running");
    sp.textContent = d.status === "done" ? "✓ 全部完成" : (d.status === "error" ? "✕ 异常中断（可断点续训）" : "● 运行中");
    document.getElementById("resumePill").textContent = "续训状态: " + (d.resume_note || "正常");
    document.getElementById("updPill").textContent = "更新: " + (d.updated_at || "--");

    const stMap = d.stage_states || {};
    document.getElementById("stagesBar").innerHTML = (d.pipeline_stages || []).map(([id, label]) => {
      const s = stMap[id] || "queued";
      const txt = s === "done" ? "✓ 已完成" : (s === "running" ? "● 进行中" : (s === "skipped" ? "↷ 已跳过(复用)" : "◌ 排队中"));
      return `<div class="st ${s}"><div class="st-t">${label}</div><div class="st-s">${txt}</div></div>`;
    }).join("");

    document.getElementById("kStage").textContent = d.stage_label || "--";
    const pct = Math.max(0, Math.min(100, Number(d.overall_progress || 0)));
    document.getElementById("overallBar").style.width = pct.toFixed(1) + "%";
    document.getElementById("kStep").textContent = `Epoch ${d.epoch||0}/${d.epoch_total||0} · Step ${d.step||0}/${d.step_total||0} · 总进度 ${pct.toFixed(1)}%`;

    document.getElementById("kLoss").textContent = d.current_loss != null ? Number(d.current_loss).toFixed(4) : "--";
    document.getElementById("kSpeed").textContent = `LR: ${d.current_lr != null ? Number(d.current_lr).toExponential(2) : '--'} · 速度: ${d.iter_speed || '--'}`;

    const g = d.gpu || {};
    document.getElementById("kGpu").textContent = g.name || "CPU / 准备中";
    document.getElementById("kGpuDetail").textContent = g.mem_total_mb
      ? `显存 ${(g.mem_used_mb/1024).toFixed(1)}/${(g.mem_total_mb/1024).toFixed(1)} GB · 利用率 ${g.util_pct}% · ${g.temp_c}℃`
      : "当前阶段运行于 CPU 或无 GPU";

    document.getElementById("kTime").textContent = fmtDur(d.elapsed_sec);
    document.getElementById("kEta").textContent = "预计剩余: " + (d.status === "done" ? "已完成" : fmtDur(d.eta_sec));

    const audRows = d.audio_history || [];
    document.getElementById("audMeta").textContent = `${audRows.length} epochs`;
    renderSvgChart("chartAudio", audRows, [
      { key: "val_auc", label: "Val AUC", color: "#2563eb" },
      { key: "frame_f1", label: "24槽定位F1", color: "#059669" },
      { key: "real_fpr", label: "真人误报", color: "#e11d48" },
    ]);

    const vidRows = d.video_history || [];
    document.getElementById("vidMeta").textContent = `${vidRows.length} epochs`;
    renderSvgChart("chartVideo", vidRows, [
      { key: "val_auc", label: "Val AUC", color: "#0284c7" },
      { key: "ood_auc", label: "Sora/Kling AUC", color: "#7c3aed" },
      { key: "ood_tpr", label: "OOD 检出", color: "#059669" },
    ]);

    if (d.audio_pk_rows && d.audio_pk_rows.length) {
      document.getElementById("audPkTag").textContent = "零泄露实测已完成 ✓";
      renderPkTable("tblAudioPk", d.audio_pk_rows);
    }
    if (d.video_pk_rows && d.video_pk_rows.length) {
      document.getElementById("vidPkTag").textContent = "AEGIS Hard 436 视频实测 ✓";
      renderPkTable("tblVideoPk", d.video_pk_rows);
    }

    const logs = d.logs || [];
    document.getElementById("logCount").textContent = `${logs.length} 行`;
    const box = document.getElementById("logBox");
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    box.textContent = logs.join("\n") || "等待日志...";
    if (atBottom) box.scrollTop = box.scrollHeight;
  } catch (e) {}
}
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


def query_gpu_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="ignore").strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 5:
            return {
                "name": parts[0],
                "mem_used_mb": float(parts[1]),
                "mem_total_mb": float(parts[2]),
                "util_pct": float(parts[3]),
                "temp_c": float(parts[4]),
            }
    except Exception:
        pass
    return {}


class CockpitClient:
    """
    轻量文件共享状态客户端：
    - 独立监控 Web 服务（监听 6006 端口）持续读取 `live_status.json`；
    - 任何阶段脚本（数据准备、声学训练、视频抽帧、时序头训练）只需实例化 CockpitClient 即可实时写入面板，
      即使单个子脚本异常退出或重启续训，6006 Web 服务与历史指标曲线永不丢失！
    """

    def __init__(self, state_dir: Path, total_units: float = 100.0):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.state_dir / "live_status.json"
        self.lock = threading.Lock()
        self.total_units = max(1.0, float(total_units))
        self.start_ts = time.time()
        self.state = self._load_or_init()

    def _load_or_init(self) -> Dict[str, Any]:
        if self.status_path.exists():
            try:
                old = json.loads(self.status_path.read_text(encoding="utf-8"))
                old["resume_note"] = f"已从历史状态续接 ({time.strftime('%H:%M:%S')})"
                old["status"] = "running"
                return old
            except Exception:
                pass
        return {
            "status": "running",
            "stage": "init",
            "stage_label": "初始化云端环境",
            "epoch": 0,
            "epoch_total": 0,
            "step": 0,
            "step_total": 0,
            "overall_progress": 0.0,
            "current_loss": None,
            "current_lr": None,
            "iter_speed": "--",
            "elapsed_sec": 0.0,
            "prior_elapsed_sec": 0.0,
            "eta_sec": None,
            "resume_note": "全新启动（支持断点续训）",
            "pipeline_stages": [list(x) for x in PIPELINE_STAGES],
            "stage_states": {k: "queued" for k, _ in PIPELINE_STAGES},
            "audio_history": [],
            "video_history": [],
            "audio_pk_rows": [],
            "video_pk_rows": [],
            "gpu": {},
            "logs": [],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _flush(self) -> None:
        self.state["elapsed_sec"] = float(self.state.get("prior_elapsed_sec", 0.0)) + (time.time() - self.start_ts)
        self.state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.status_path)

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            logs: List[str] = list(self.state.get("logs", []))
            logs.append(line)
            if len(logs) > 120:
                logs = logs[-120:]
            self.state["logs"] = logs
            self._flush()

    def set_stage(self, stage_id: str, label: str, state: str = "running", progress_pct: Optional[float] = None) -> None:
        with self.lock:
            self.state["stage"] = stage_id
            self.state["stage_label"] = label
            st_map = self.state.setdefault("stage_states", {})
            st_map[stage_id] = state
            if progress_pct is not None:
                self.state["overall_progress"] = round(float(progress_pct), 2)
            self.state["gpu"] = query_gpu_info()
            self._flush()

    def update_step(
        self,
        stage_id: str,
        label: str,
        epoch: int,
        epoch_total: int,
        step: int,
        step_total: int,
        loss: Optional[float] = None,
        lr: Optional[float] = None,
        speed: str = "--",
        overall_progress: Optional[float] = None,
    ) -> None:
        with self.lock:
            self.state["stage"] = stage_id
            self.state["stage_label"] = label
            self.state.setdefault("stage_states", {})[stage_id] = "running"
            self.state["epoch"] = int(epoch)
            self.state["epoch_total"] = int(epoch_total)
            self.state["step"] = int(step)
            self.state["step_total"] = int(step_total)
            if loss is not None:
                self.state["current_loss"] = round(float(loss), 5)
            if lr is not None:
                self.state["current_lr"] = float(lr)
            self.state["iter_speed"] = speed
            if overall_progress is not None:
                p = max(0.0, min(100.0, float(overall_progress)))
                self.state["overall_progress"] = round(p, 2)
                elapsed = time.time() - self.start_ts
                if p > 1.5 and elapsed > 5.0:
                    self.state["eta_sec"] = round(elapsed * (100.0 - p) / p, 1)
            self.state["gpu"] = query_gpu_info()
            self._flush()

    def append_audio_epoch(self, rec: Dict[str, Any]) -> None:
        with self.lock:
            hist = self.state.setdefault("audio_history", [])
            hist = [r for r in hist if r.get("tag") != rec.get("tag")]
            hist.append(rec)
            self.state["audio_history"] = hist
            self._flush()

    def append_video_epoch(self, rec: Dict[str, Any]) -> None:
        with self.lock:
            hist = self.state.setdefault("video_history", [])
            hist = [r for r in hist if r.get("tag") != rec.get("tag")]
            hist.append(rec)
            self.state["video_history"] = hist
            self._flush()

    def set_audio_pk(self, rows: List[Dict[str, Any]]) -> None:
        with self.lock:
            self.state["audio_pk_rows"] = rows
            self._flush()

    def set_video_pk(self, rows: List[Dict[str, Any]]) -> None:
        with self.lock:
            self.state["video_pk_rows"] = rows
            self._flush()

    def finish(self, status: str = "done", note: str = "") -> None:
        with self.lock:
            self.state["status"] = status
            if status == "done":
                self.state["overall_progress"] = 100.0
                self.state["eta_sec"] = 0.0
            if note:
                self.state["resume_note"] = note
            self.state["prior_elapsed_sec"] = float(self.state.get("prior_elapsed_sec", 0.0)) + (time.time() - self.start_ts)
            self.start_ts = time.time()
            self._flush()


def serve_cockpit(state_dir: Path, port: int = 6006) -> None:
    """独立常驻 6006 Web 监控服务（推荐在 run_v35_autodl_all.sh 开头后台启动）。"""
    status_path = Path(state_dir) / "live_status.json"
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    if not status_path.exists():
        CockpitClient(state_dir)._flush()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/status"):
                try:
                    data = json.loads(status_path.read_text(encoding="utf-8"))
                except Exception:
                    data = {"status": "running", "logs": ["初始化中..."]}
                data["gpu"] = query_gpu_info() or data.get("gpu", {})
                payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path in ("/", "/index.html"):
                html = COCKPIT_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("0.0.0.0", int(port)), Handler)
    print(f"[SilentLens Cockpit] Running at http://0.0.0.0:{port} (state: {status_path})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", type=str, default="reports/v35_cloud_cockpit")
    ap.add_argument("--port", type=int, default=6006)
    args = ap.parse_args()
    serve_cockpit(Path(args.state_dir), port=args.port)
