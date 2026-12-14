"""
银龄慧眼（SilverEye）端侧极速优化（SM8975 真机实测）、文本风控去误报重校准与
实时跨应用守护架构（快慢双通道 + 施密特迟滞防抖 + 无障碍 DOM 多元素红框）
出版物级学术可视化图表生成脚本（Anthropic Editorial 暖宣纸风格，输出 240 DPI PNG + 矢量 SVG）。

所有数据均严格取自：
  1. SM8975 (M154FF) 真机 DeviceBenchmarkRunner.kt 实测输出；
  2. recalibrate_text_risk.py 在 03_splits/text_splits.parquet 全量 blind_test 上的前后对比；
  3. 真实图文混排帖子整屏 vs DOM ROI 裁边 vs 全屏大图 ONNX 推理实测。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

WS = Path(__file__).resolve().parents[1]
OUT_DIR = WS / "docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 统一 Anthropic Editorial 暖纸学术色板
BG_CANVAS = "#F4F1EA"
BG_CARD = "#FCFBF8"
BG_SUBTLE = "#EDE8DC"
BORDER = "#CFC8B8"
INK = "#141413"
INK_SUB = "#534F47"
INK_MUTED = "#847E73"
C_BEFORE = "#9E8F82"   # 暖灰（优化前）
C_WARN = "#D97757"     # 陶土橙（过渡/观察）
C_AFTER = "#3E7B5E"    # 深鼠尾草绿（优化后）
C_RED = "#B84A39"      # 绛红（高危/瓶颈）
C_SLATE = "#3E5C76"    # 学院蓝
C_PURPLE = "#6D5A87"   # 雅紫

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": BG_CANVAS,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 1.0,
    "xtick.color": INK_SUB,
    "ytick.color": INK_SUB,
    "text.color": INK,
    "grid.color": "#E5DFD2",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor=BG_CANVAS)
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"[CHART OK] {stem}.png & .svg")


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.set_axisbelow(True)


def chart_07_sm8975_latency() -> None:
    """图 7：SM8975 骁龙 8 Elite 旗舰真机全链路耗时优化前后对比 + 后端矩阵热力图。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.32)

    # --- 左图：优化前后分阶段延迟对比（对数刻度清晰呈现 2150ms -> 15.5ms 与 780ms -> 64.3ms）---
    style_axes(ax1)
    stages = [
        "端到端实时闭环\n(悬浮窗主鉴伪)",
        "PP-OCRv4 整帧\n(576→448px 异步)",
        "Paraformer-ASR\n(3s口播含FBank)",
        "VisionQuality\n(384重复→224 LUT)",
        "vision_branch\n(4T自旋→XNN-2T)",
    ]
    before_ms = [780.0, 145.0, 101.5, 185.1, 2150.1]
    after_ms = [64.3, 40.1, 25.8, 11.2, 15.5]
    speedups = ["12.1× (且0阻塞)", "3.6× (后台异步)", "3.9× (稀疏Mel)", "16.5× (单遍LUT)", "138.7× (根治自旋)"]

    y = np.arange(len(stages))
    h = 0.35
    ax1.barh(y + h / 2, before_ms, h, label="优化前 (ORT CPU-4T + 串行阻塞 + 稠密预处理)", color=C_RED, alpha=0.82, edgecolor=BG_CARD)
    ax1.barh(y - h / 2, after_ms, h, label="优化后 (XNNPACK-2T 零自旋 + 稀疏DSP + 快慢双通道)", color=C_AFTER, edgecolor=BG_CARD)

    ax1.set_xscale("log")
    ax1.set_xlim(5, 16000)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_xlabel("单次耗时（ms，对数刻度，越短越快）", fontsize=10, color=INK_SUB)
    ax1.set_title("A. 各关键瓶颈端侧实测加速对比（SM8975 真机）", fontsize=11.6, fontweight="bold", pad=12, loc="left")
    ax1.grid(axis="x", alpha=0.75)

    for i, (b, a, sp) in enumerate(zip(before_ms, after_ms, speedups)):
        ax1.text(b * 1.12, i + h / 2, f"{b:.1f} ms", va="center", ha="left", fontsize=8.6, color=C_RED, fontweight="bold")
        ax1.text(a * 1.14, i - h / 2, f"{a:.1f} ms  [{sp}]", va="center", ha="left", fontsize=8.6, color="#1D4D38", fontweight="bold")

    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.4, ncol=1)

    # --- 右图：SM8975 真机 6 子模型 × 5 执行后端毫秒矩阵热力图 ---
    models = [
        "vision (INT8)",
        "audio (INT8)",
        "text (INT8)",
        "ocr_det (448)",
        "ocr_rec (1框)",
        "paraformer (3s)",
    ]
    backends = ["CPU-2T", "CPU-4T", "XNN-2T", "XNN-4T", "NNAPI"]
    # 严格取自 SM8975 真机微基准首轮（含 4T 自旋踩踏实测）与次轮稳定实测
    mat = np.array([
        [51.2, 2150.1, 16.8, 18.3, 135.1],
        [8.5, 7.6, 8.8, 8.7, 37.7],
        [3.0, 2.4, 3.2, 3.2, 34.4],
        [19.6, 25.7, 30.6, 30.6, 23.2],
        [14.3, 16.3, 24.3, 19.7, 19.7],
        [22.5, 19.4, 68.4, 39.4, 391.3],
    ])
    log_mat = np.log10(mat + 1.0)
    im = ax2.imshow(log_mat, cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=2.8)
    ax2.set_xticks(np.arange(len(backends)))
    ax2.set_xticklabels(backends, fontsize=9.5, fontweight="bold")
    ax2.set_yticks(np.arange(len(models)))
    ax2.set_yticklabels(models, fontsize=9.5, fontweight="bold")
    ax2.set_title("B. 执行后端矩阵实测（ms · 异构三丛集 CPU）", fontsize=11.8, fontweight="bold", pad=12, loc="left")

    # 高亮最终选定的最优混编组合（视觉走 XNN-2T，其余走 CPU-2T 零自旋）
    chosen = [(0, 2), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]
    for i in range(len(models)):
        for j in range(len(backends)):
            val = mat[i, j]
            txt = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
            col = "white" if log_mat[i, j] > 2.05 else INK
            ax2.text(j, i, txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
    for (ci, cj) in chosen:
        rect = patches.Rectangle((cj - 0.48, ci - 0.48), 0.96, 0.96, linewidth=2.4, edgecolor=C_AFTER, facecolor="none")
        ax2.add_patch(rect)

    ax2.text(
        0.0, -0.15,
        "绿框为最终端侧混编策略：视觉启用 XNNPACK-2T（避开 4T 异构核自旋雪崩），其余走 CPU-2T 零自旋（锁双 5.01GHz 超大核）。",
        transform=ax2.transAxes, fontsize=8.4, color=INK_SUB,
    )

    fig.suptitle("SilverEye 端侧极致性能剖析：骁龙 8 Elite（SM8975）从 500–1000+ ms 降至 64.3 ms 实时闭环", fontsize=13.5, fontweight="bold", y=1.02)
    save_both(fig, "07_android_sm8975_latency_breakdown")


def chart_08_text_risk_recalibration() -> None:
    """图 8：文本风控域偏移诊断与去误报重校准效果（全量盲测 n=2,483 + 10 类现实样例）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.6), gridspec_kw={"width_ratios": [1.06, 1.12]})
    fig.subplots_adjust(wspace=0.52)

    # --- 左图：4 大正常中文盲测语料误报率对比（@0.55 与 @0.80）---
    style_axes(ax1)
    corpora = [
        "THUCNews\n正常新闻\n(n=1,225)",
        "HC3-Chinese\n正常问答\n(n=732)",
        "ChnSentiCorp\n正常网评\n(n=197)",
        "Medical-Dial\n正常医疗\n(n=329)",
    ]
    before_55 = [67.10, 24.86, 20.30, 1.22]
    before_80 = [38.94, 13.80, 12.69, 0.00]
    after_55 = [0.24, 0.14, 0.00, 0.00]
    after_80 = [0.00, 0.00, 0.00, 0.00]

    x = np.arange(len(corpora))
    w = 0.21
    b1 = ax1.bar(x - 1.5 * w, before_55, w, label="修复前 @0.55（严重域偏移）", color=C_RED, edgecolor=BG_CARD)
    b2 = ax1.bar(x - 0.5 * w, before_80, w, label="修复前 @0.80", color=C_WARN, edgecolor=BG_CARD)
    b3 = ax1.bar(x + 0.5 * w, after_55, w, label="重校准后 @0.55", color=C_SLATE, edgecolor=BG_CARD)
    b4 = ax1.bar(x + 1.5 * w, after_80, w, label="重校准后 @0.80（全线 0%）", color=C_AFTER, edgecolor=BG_CARD)

    # 错落标注极小值高度，彻底避免柱顶数值横向粘连
    for bi, (bars, col) in enumerate([(b1, C_RED), (b2, "#9A4A2E"), (b3, C_SLATE), (b4, "#1D4D38")]):
        for bar in bars:
            hv = bar.get_height()
            if hv == 0.0:
                label_s = "0%"
            elif hv < 1.0:
                label_s = f"{hv:.2f}%"
            else:
                label_s = f"{hv:.1f}%"
            y_off = 1.2 + (2.8 if (hv < 1.5 and bi == 2) else 0.0)
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + y_off, label_s, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax1.set_ylim(0, 76)
    ax1.set_xticks(x)
    ax1.set_xticklabels(corpora, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("正常语料误报率 FPR（%，越低越好）", fontsize=10, color=INK_SUB)
    ax1.set_title("A. 全量盲测集 2,483 条正常文本误报率断崖下降", fontsize=11.4, fontweight="bold", pad=12, loc="left")
    ax1.grid(axis="y", alpha=0.75)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.4, ncol=2)

    # --- 右图：现实短视频 / UI / 诈骗样例 riskProb 哑铃对比图 ---
    style_axes(ax2)
    cases = [
        "[诈骗] 股票内幕VIP群稳赚高息",
        "[诈骗] 中奖50万下载APP缴手续费",
        "[UI噪音] 抖音按钮(关注/点赞/商城)",
        "[正常] 早间天气降温新闻播报",
        "[正常] 高血压清淡饮食医嘱科普",
        "[正常] 家常西红柿炒鸡蛋教程",
        "[正常] 云南大理洱海日出风景",
        "[正常] 纯棉T恤39元直播间带货",
        "[正常] 直播间欢迎家人们点关注",
    ]
    p_before = [0.943, 0.758, 0.779, 0.534, 0.450, 0.214, 0.206, 0.186, 0.097]
    p_after = [0.999, 0.995, 0.002, 0.000, 0.016, 0.018, 0.000, 0.004, 0.000]
    y2 = np.arange(len(cases))[::-1]

    # 画风险区间底色
    ax2.axvspan(0.85, 1.04, color=C_RED, alpha=0.08, label="端侧高置信风控红线区 (≥0.85)")
    ax2.axvline(0.55, color=C_WARN, linestyle=":", linewidth=1.2, label="旧阈值 (0.55)")
    ax2.axvline(0.85, color=C_RED, linestyle="--", linewidth=1.4)

    for yi, pb, pa in zip(y2, p_before, p_after):
        ax2.plot([pb, pa], [yi, yi], color=BORDER, linewidth=2.2, zorder=2)
    ax2.scatter(p_before, y2, color=C_BEFORE, s=68, zorder=3, label="修复前 v2.1 (未纳正常语料)")
    ax2.scatter(p_after, y2, color=[C_RED if i < 2 else C_AFTER for i in range(len(cases))], s=82, zorder=4, edgecolors=BG_CARD, linewidth=0.9, label="重校准后 INT8 ONNX (红=真诈骗 / 绿=正常)")

    for idx, (yi, pb, pa) in enumerate(zip(y2, p_before, p_after)):
        if idx == 2:
            ax2.annotate("UI误报清零 (0.779→0.002)", xy=(pa, yi), xytext=(0.14, yi + 0.42),
                         arrowprops=dict(arrowstyle="->", color=C_AFTER, lw=1.2),
                         fontsize=8.0, fontweight="bold", color="#1D4D38", va="center",
                         bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_CARD, edgecolor="none", alpha=0.88))
        elif idx < 2:
            ax2.text(pa - 0.02, yi + 0.25, f"{pa:.3f}", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=C_RED)
        else:
            ax2.text(pa + 0.025, yi, f"{pa:.3f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1D4D38")

    ax2.set_xlim(-0.04, 1.06)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(cases, fontsize=8.9, fontweight="bold")
    ax2.set_xlabel("text_branch.onnx (INT8) 风险概率 riskProb", fontsize=10, color=INK_SUB)
    ax2.set_title("B. 现实短视频 / UI 按钮 / 反诈样例概率分离度对比", fontsize=11.4, fontweight="bold", pad=12, loc="left")
    ax2.grid(axis="x", alpha=0.75)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.0, ncol=2)

    fig.suptitle("文本风控头去域偏移重校准：正常新闻误报 67.1% → 0.00%，真实诈骗命中升至 0.995+", fontsize=13.5, fontweight="bold", y=1.02)
    save_both(fig, "08_text_risk_recalibration_fpr")


def chart_09_live_arch_and_dom_roi() -> None:
    """图 9：端侧实时守护三大核心工程机制（快慢双通道 + 迟滞防抖与交互清零 + DOM多元素ROI加权实测）。"""
    fig = plt.figure(figsize=(15.6, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], hspace=0.58, wspace=0.26)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # --- Panel A: 快慢双通道并发与 3s 环形音频缓冲架构图 ---
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 6.2)
    axA.axis("off")
    axA.set_title("A. 快慢双通道解耦 & 后台 3s 环形音频缓冲", fontsize=11.6, fontweight="bold", loc="left", pad=8)

    def box(ax, x, y, w, h, title, sub, fc, ec, title_col=INK):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6, color=INK_SUB)

    box(axA, 0.2, 4.3, 2.5, 1.4, "MediaProjection", "实时截屏 + 3s 环形音频\n0ms 零阻塞快照取音", BG_CARD, C_SLATE)
    box(axA, 3.3, 4.3, 3.2, 1.4, "快通道 · 主鉴伪 (35–65ms)", "DOM多元素Vision + 稀疏Audio\n+ Text + Fusion 立刻出分", "#EAF3EE", C_AFTER, "#1D4D38")
    box(axA, 7.1, 4.3, 2.7, 1.4, "悬浮窗 & 穿透红框", "实时概率徽章 + 开发者红框\n普通模式防抖稳态弹窗", "#FCF2F0", C_RED, C_RED)

    box(axA, 0.2, 1.4, 2.5, 1.5, "无障碍 DOM 树", "提取多元素坐标 + 正文\n5维交互信号瞬清防抖", BG_CARD, C_PURPLE, C_PURPLE)
    box(axA, 3.3, 1.4, 3.2, 1.5, "慢通道 · 异步协程 (0阻塞)", "PP-OCRv4 (40ms 画面变动)\nParaformer-ASR (26ms 有声)", "#FDF6EE", C_WARN, "#9A4A2E")
    box(axA, 7.1, 1.4, 2.7, 1.5, "原子语义缓存", "仅更新字幕/口播/场景提示\n物理隔离·永不抬高AI等级", BG_SUBTLE, BORDER)

    arr_kw = dict(arrowstyle="-|>", lw=1.6, color=INK_SUB)
    axA.annotate("", xy=(3.22, 5.0), xytext=(2.78, 5.0), arrowprops=arr_kw)
    axA.annotate("", xy=(7.02, 5.0), xytext=(6.58, 5.0), arrowprops=arr_kw)
    axA.annotate("", xy=(3.22, 4.55), xytext=(2.78, 2.55), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_PURPLE, ls="--"))
    axA.annotate("", xy=(3.22, 2.15), xytext=(2.78, 4.45), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_WARN, ls="--"))
    axA.annotate("", xy=(7.02, 2.15), xytext=(6.58, 2.15), arrowprops=dict(arrowstyle="-|>", lw=1.5, color=C_WARN))
    axA.annotate("", xy=(5.1, 4.22), xytext=(8.2, 2.98), arrowprops=dict(arrowstyle="-|>", lw=1.3, color=INK_MUTED, ls=":"))
    axA.text(5.0, 0.45, "注：旧版同步录 2.4s 音 + 6 阶段串行（500–1000+ ms） → 新版双通道并发彻底消除外挂拖累。", ha="center", fontsize=8.0, color=INK_SUB)

    # --- Panel B: 施密特双阈值迟滞状态机 + 5 维交互瞬清示意 ---
    style_axes(axB)
    t_steps = np.arange(1, 21)
    raw_p = np.array([0.22, 0.25, 0.84, 0.28, 0.26, 0.78, 0.83, 0.76, 0.81, 0.77, 0.82, 0.75, 0.80, 0.18, 0.15, 0.19, 0.14, 0.16, 0.15, 0.17])
    # 模拟 5 帧中位数 + EMA(0.32) 并在 t=14（划屏切换）清零重置
    smooth_p = np.zeros_like(raw_p)
    win = []
    ema = None
    for idx, p in enumerate(raw_p):
        if idx == 13:  # t=14 交互滑屏，瞬间清零防抖！
            win.clear()
            ema = None
        win.append(p)
        if len(win) > 5:
            win.pop(0)
        med = float(np.median(win))
        ema = med if ema is None else (0.32 * med + 0.68 * ema)
        smooth_p[idx] = ema

    axB.axhspan(0.72, 0.80, color=C_WARN, alpha=0.14, label="迟滞保护带 (红线-0.08 ~ 红线)")
    axB.axhline(0.80, color=C_RED, linestyle="--", linewidth=1.4, label="高危升档红线 (需连续≥2帧)")
    axB.axhline(0.72, color=C_WARN, linestyle=":", linewidth=1.3, label="高危降档下限 (需连续≥4帧)")
    axB.plot(t_steps, raw_p, "o--", color=C_BEFORE, linewidth=1.3, markersize=4.5, alpha=0.85, label="单帧原始概率（含毛刺/边界晃动）")
    axB.plot(t_steps, smooth_p, "s-", color=C_AFTER, linewidth=2.4, markersize=5.2, label="时序平滑曲线 (5帧中位+EMA)")

    axB.axvline(13.5, color=C_PURPLE, linestyle="-.", linewidth=1.6)
    axB.text(13.7, 0.91, "点击/滑动/切页\n瞬间 reset() 清防抖", fontsize=8.0, fontweight="bold", color=C_PURPLE, va="top")
    axB.annotate("单帧毛刺\n被中位数滤除", xy=(3, raw_p[2]), xytext=(1.3, 0.62),
                 arrowprops=dict(arrowstyle="->", color=INK_SUB, lw=1.2), fontsize=7.8, fontweight="bold", color=INK_SUB)
    axB.annotate("边界晃动由迟滞带\n锁定不横跳", xy=(10, smooth_p[9]), xytext=(5.6, 0.22),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=7.9, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_CARD, edgecolor=C_RED, lw=0.7, alpha=0.92))

    axB.set_xlim(0.5, 20.5)
    axB.set_ylim(0.0, 1.02)
    axB.set_xlabel("实时采样帧序号（~240ms/帧）", fontsize=9.5, color=INK_SUB)
    axB.set_ylabel("视觉 AI 合成概率", fontsize=9.5, color=INK_SUB)
    axB.set_title("B. 施密特双阈值迟滞防抖 & 5 维交互瞬清状态机", fontsize=11.6, fontweight="bold", loc="left", pad=8)
    axB.grid(alpha=0.7)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=7.6, ncol=2)

    # --- Panel C: 无障碍 DOM 多元素拆解 + 显著度加权峰值 & 真实图文页实测验证 ---
    axC.set_xlim(0, 15)
    axC.set_ylim(0, 4.6)
    axC.axis("off")
    axC.set_title("C. 无障碍 DOM 多元素精细拆解、显著度加权峰值聚合与真实图文页实测验证", fontsize=11.6, fontweight="bold", loc="left", pad=8)

    # 左侧：真实图文帖测试柱状对比（嵌入子坐标轴）
    sub_ax = axC.inset_axes([0.02, 0.14, 0.36, 0.76])
    style_axes(sub_ax)
    cats = ["图文帖整屏\n(含白底UI与正文)", "DOM ROI 裁边\n(自动剥离白边UI)", "点开全屏大图\n(1/1 纯净画面)"]
    vals = [0.605, 0.866, 0.892]
    cols = [C_BEFORE, C_AFTER, C_SLATE]
    xs = np.arange(len(cats))
    bars = sub_ax.bar(xs, vals, width=0.52, color=cols, edgecolor=BG_CARD)
    sub_ax.set_xticks(xs)
    sub_ax.set_xticklabels(cats, fontsize=8.3)
    sub_ax.axhline(0.80, color=C_RED, linestyle="--", linewidth=1.2)
    sub_ax.text(-0.42, 0.825, "高危红线 (0.80)", fontsize=7.8, color=C_RED, fontweight="bold", ha="left",
                bbox=dict(boxstyle="round,pad=0.14", facecolor=BG_CARD, edgecolor="none", alpha=0.88))
    for b, v in zip(bars, vals):
        sub_ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK)
    sub_ax.set_ylim(0, 1.06)
    sub_ax.set_ylabel("vision_branch AI 概率", fontsize=8.8, color=INK_SUB)
    sub_ax.set_title("小红书真实 AI 图文帖同屏对比", fontsize=9.8, fontweight="bold", pad=6)
    sub_ax.grid(axis="y", alpha=0.7)
    sub_ax.tick_params(axis="x", labelsize=8.3)

    # 中间：多元素加权峰值数学公式与机制卡片
    card1 = patches.FancyBboxPatch((6.15, 0.35), 4.65, 3.85, boxstyle="round,pad=0.14,rounding_size=0.18", facecolor=BG_CARD, edgecolor=BORDER, linewidth=1.4)
    axC.add_patch(card1)
    axC.text(8.48, 3.82, "页面级多元素显著度加权峰值公式", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK)
    axC.text(8.48, 3.05, r"$w_i \propto \mathrm{Area}_i \times \mathrm{CenterWeight}_i \times \max(0.25, \mathrm{Avail}_i)$", ha="center", va="center", fontsize=9.5, color=C_SLATE)
    axC.text(8.48, 2.25, r"$L_{\mathrm{page}} = 0.45 \cdot \sum_i w_i l_i \;+\; 0.55 \cdot \max\!\left(\sum_i w_i l_i,\; L_{\max,\mathrm{sig}}\right)$", ha="center", va="center", fontsize=9.8, color=C_RED)
    axC.text(
        8.48, 1.15,
        "• 无障碍 DOM 提取全部可见 ImageView / VideoView\n"
        "• 过滤 <2.5% 小头像图标 + NMS (IoU>0.68) 嵌套去重\n"
        "• 单元素微内缩 2.5% 避开圆角与红框，彻底零自激干扰\n"
        "• 兼顾全盘分布与单张显著 AI 假图，不稀释、不误报",
        ha="center", va="center", fontsize=8.2, color=INK_SUB, linespacing=1.45,
    )

    # 右侧：开发者穿透红框标注示意卡片
    card2 = patches.FancyBboxPatch((11.15, 0.35), 3.65, 3.85, boxstyle="round,pad=0.14,rounding_size=0.18", facecolor="#1C1B19", edgecolor=C_WARN, linewidth=1.6)
    axC.add_patch(card2)
    axC.text(12.98, 3.85, "开发者模式 · 全屏穿透红框", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#FAF8F4")
    # 模拟双列卡片红绿框
    r_red = patches.Rectangle((11.42, 1.45), 1.48, 1.85, linewidth=2.2, edgecolor="#E05A47", facecolor="#E05A4733")
    axC.add_patch(r_red)
    axC.text(12.16, 3.43, "#1 AI高危 87%", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#E05A47", edgecolor="none"))
    axC.text(12.16, 2.38, "AI 合成图\n(38%屏)", ha="center", va="center", fontsize=7.6, color="#FCE8E4")

    r_grn = patches.Rectangle((13.08, 1.85), 1.48, 1.45, linewidth=1.6, edgecolor="#57A67D", facecolor="#57A67D22")
    axC.add_patch(r_grn)
    axC.text(13.82, 3.43, "#2 正常 12%", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#4C7A61", edgecolor="none"))
    axC.text(13.82, 2.58, "实拍插图\n(21%屏)", ha="center", va="center", fontsize=7.6, color="#D8EFE2")

    axC.text(12.98, 0.85, "FLAG_NOT_TOUCHABLE 100% 触摸穿透\n切普通模式或滑屏瞬间自动隐藏清零", ha="center", va="center", fontsize=7.7, color="#CFC8B8", linespacing=1.4)

    fig.suptitle("银龄慧眼 Android 跨应用实时守护核心工程架构（零阻塞 · 抗横跳 · DOM 级精细鉴伪）", fontsize=13.5, fontweight="bold", y=0.98)
    save_both(fig, "09_android_live_architecture_and_dom_roi")


if __name__ == "__main__":
    chart_07_sm8975_latency()
    chart_08_text_risk_recalibration()
    chart_09_live_arch_and_dom_roi()
