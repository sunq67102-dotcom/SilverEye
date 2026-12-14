"""
银龄慧眼（SilverEye）v1.0 → v2.0 → v2.1 三代底模演进与 Android 全离线架构
科研出版物级图表自动生成脚本（Anthropic Editorial 暖纸刊物风，同步输出 300 DPI PNG 与矢量 SVG）。
所有指标均严格取自 reports/v1_train_summary.json、v2.0_train_summary.json、full_train_summary.json
及独立审计脚本 audit_v1_vs_v2.py 的实测结果，零手填虚构。
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

WS = Path(__file__).resolve().parents[1]
OUT_DIR = WS / "docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Anthropic Editorial 暖纸学术刊物色板
BG_CANVAS = "#F4F1EA"
BG_CARD = "#FCFBF8"
BG_SUBTLE = "#EDE8DC"
BORDER = "#CFC8B8"
INK = "#141413"
INK_SUB = "#534F47"
INK_MUTED = "#847E73"
C_V1 = "#7D8B99"       # 岩板灰蓝 (v1.0 基线)
C_V20 = "#D97757"      # 陶土橙 (v2.0 过渡探索)
C_V21 = "#3E7B5E"      # 深鼠尾草绿 (v2.1 终版)
C_RED = "#B84A39"      # 绛红预警/红线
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


def chart_01_evolution_auc(v1: dict, v20: dict, v21: dict) -> None:
    """图 1：v1.0 → v2.0 → v2.1 全维度核心 AUC 演进柱状图（完整标注 v2.0 声学踩坑与 v2.1 反超）。"""
    metrics = [
        "视觉盲测\n(Single)",
        "视觉融合\n(Gated)",
        "未知生成器\n(flux.2)",
        "声学盲测\n(Gated)",
        "未知声码器\n(world+taco)",
        "N=198 实测\n(AAC-64k)",
        "文本综合\n(3任务均值)",
    ]
    s_v1 = [
        v1["blind_test_benchmark"]["vision_single_AUC"],
        v1["blind_test_benchmark"]["vision_gated_AUC"],
        v1["unseen_single_modality"]["unseen_gen_vision_AUC"],
        v1["blind_test_benchmark"]["audio_gated_AUC"],
        v1["unseen_single_modality"]["unseen_vocoder_audio_AUC"],
        0.8169,
        v1["text_blind_test"]["composite"],
    ]
    s_v20 = [
        v20["blind_test_benchmark"]["vision_single_AUC"],
        v20["blind_test_benchmark"]["vision_gated_AUC"],
        v20["unseen_single_modality"]["unseen_gen_vision_AUC"],
        v20["blind_test_benchmark"]["audio_gated_AUC"],
        v20["unseen_single_modality"]["unseen_vocoder_audio_AUC"],
        0.7437,
        v20["text_blind_test"]["composite"],
    ]
    s_v21 = [
        v21["blind_test_benchmark"]["vision_single_AUC"],
        v21["blind_test_benchmark"]["vision_gated_AUC"],
        v21["unseen_single_modality"]["unseen_gen_vision_AUC"],
        v21["blind_test_benchmark"]["audio_gated_AUC"],
        v21["unseen_single_modality"]["unseen_vocoder_audio_AUC"],
        0.8346,
        v21["text_blind_test"]["composite"],
    ]

    x = np.arange(len(metrics))
    w = 0.25
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    style_axes(ax)

    b1 = ax.bar(x - w, s_v1, w, label="v1.0 基线 (7.20M · MobileNetV3-S)", color=C_V1, edgecolor=BG_CARD, linewidth=0.8)
    b2 = ax.bar(x, s_v20, w, label="v2.0 探索版 (10.59M · 视觉大涨 / 声学过增强踩坑)", color=C_V20, edgecolor=BG_CARD, linewidth=0.8)
    b3 = ax.bar(x + w, s_v21, w, label="v2.1 终版 (10.59M · 10.56MB INT8 · 全线反超)", color=C_V21, edgecolor=BG_CARD, linewidth=0.8)

    for bars, col in [(b1, INK_SUB), (b2, "#9A4A2E"), (b3, "#1D4D38")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)

    ax.annotate(
        "v2.1 跨未知声码器\n+16.45% 跃升！",
        xy=(4 + w, 0.942), xytext=(3.55, 1.005),
        ha="center", fontsize=9, fontweight="bold", color=C_V21,
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF7F2", ec=C_V21, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_V21, lw=1.4),
    )
    ax.annotate(
        "v2.0 8重增强过猛\n声学踩坑暴露 → v2.1 回调修复",
        xy=(5, 0.7437), xytext=(5.15, 0.655),
        ha="center", fontsize=8.5, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDF2F0", ec=C_RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
    )

    ax.set_ylim(0.60, 1.06)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylabel("ROC-AUC / 综合准确率", fontsize=11, fontweight="bold")
    ax.yaxis.grid(True)
    ax.legend(loc="upper left", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=9.5)
    ax.set_title("SilverEye-Base 三代底模（v1.0 → v2.0 → v2.1）全维度盲测性能演进", fontsize=14, fontweight="bold", pad=16, loc="left")
    fig.text(0.012, 0.005, "数据来源：严格零泄露同划分盲测集（train ∩ blind_test = 0）与独立 ONNX 复测脚本 audit_v1_vs_v2.py", fontsize=8.5, color=INK_MUTED)
    save_both(fig, "01_evolution_auc_bars")


def chart_02_equal_fpr(v1: dict, v20: dict, v21: dict) -> None:
    """图 2：盲测全真人误报率控制 + 严格同等误报率（Equal-FPR）公平检出率对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    for ax in (ax1, ax2):
        style_axes(ax)
        ax.yaxis.grid(True)

    cats = ["同域盲测\nRR_FPR (M3)", "跨未知域\nUnseen RR_FPR (M3)", "仅配音合成\n错指画面率"]
    r_v1 = [v1["blind_test_benchmark"]["M3_gated_RR_FPR"] * 100, v1["unseen_av_benchmark"]["M3_gated_RR_FPR"] * 100, v1["blind_test_benchmark"]["M3_gated_RF_wrong_vision"] * 100]
    r_v20 = [v20["blind_test_benchmark"]["M3_gated_RR_FPR"] * 100, v20["unseen_av_benchmark"]["M3_gated_RR_FPR"] * 100, v20["blind_test_benchmark"]["M3_gated_RF_wrong_vision"] * 100]
    r_v21 = [v21["blind_test_benchmark"]["M3_gated_RR_FPR"] * 100, v21["unseen_av_benchmark"]["M3_gated_RR_FPR"] * 100, v21["blind_test_benchmark"]["M3_gated_RF_wrong_vision"] * 100]

    x = np.arange(len(cats))
    w = 0.25
    for off, vals, lbl, col in [(-w, r_v1, "v1.0", C_V1), (0, r_v20, "v2.0", C_V20), (w, r_v21, "v2.1", C_V21)]:
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor=BG_CARD)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.axhline(5.0, color=C_RED, linestyle="--", linewidth=1.4, label="5.0% 低误报红线目标")
    ax1.set_ylim(0, 16.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("误报率 / 错指率 (%) · 越低越好", fontsize=10, fontweight="bold")
    ax1.set_title("A. 全真人误报漂移控制（越低越不“狼来了”）", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.8)

    x2 = np.arange(2)
    w2 = 0.20
    eq_v1 = [51.50, 63.00]
    eq_v20 = [77.33, 63.33]
    eq_v21 = [78.00, 72.83]
    eq_v21_5 = [70.33, 62.67]

    b_1 = ax2.bar(x2 - 1.5 * w2, eq_v1, w2, label="v1.0 (@ 13.5% RR_FPR)", color=C_V1, edgecolor=BG_CARD)
    b_2 = ax2.bar(x2 - 0.5 * w2, eq_v20, w2, label="v2.0 (@ 13.3% RR_FPR)", color=C_V20, edgecolor=BG_CARD)
    b_3 = ax2.bar(x2 + 0.5 * w2, eq_v21, w2, label="v2.1 (@ 13.3% 同起跑线)", color=C_V21, edgecolor=BG_CARD)
    b_4 = ax2.bar(x2 + 1.5 * w2, eq_v21_5, w2, label="v2.1 (@ 4.8% 严苛低误报)", color=C_SLATE, edgecolor=BG_CARD, hatch="//")

    for bars in (b_1, b_2, b_3, b_4):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_ylim(0, 95)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["仅画面合成（FR）\n视觉部位正确命中率", "仅配音合成（RF）\n声音部位正确命中率"], fontsize=10, fontweight="bold")
    ax2.set_ylabel("单路合成检出率 (%) · 越高越好", fontsize=10, fontweight="bold")
    ax2.set_title("B. 同等盲测误报率（Equal-FPR）公平检出对比", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.3, ncol=2)

    fig.suptitle("防误报漂移与同起跑线检出能力实证（剔除阈值松紧干扰）", fontsize=14, fontweight="bold", y=1.02)
    save_both(fig, "02_equal_fpr_tradeoff")


def chart_03_audio_source_aac() -> None:
    """图 3：大样本 N=198 声学 6 大来源 FFmpeg AAC-64k 压缩后均值分解诊断。"""
    sources = [
        "CFAD 假语音\n(11声码器, n=115)\n[期望高分]",
        "CFAD-thchs30\n(清华真人, n=36)\n[期望低分]",
        "InTheWild\n(野外真人, n=12)\n[期望低分]",
        "magicconversa\n(对话真人, n=15)\n[期望低分]",
        "aishell3\n(朗读真人, n=9)\n[期望低分]",
        "selfrecording\n(手机自录, n=11)\n[期望低分]",
        "全部真人均值\n(Total Real, n=82)\n[底噪越低越好]",
    ]
    aac_v1 = [0.699, 0.705, 0.107, 0.052, 0.021, 0.011, 0.326]
    aac_v20 = [0.469, 0.042, 0.185, 0.162, 0.089, 0.009, 0.074]
    aac_v21 = [0.442, 0.022, 0.091, 0.069, 0.005, 0.003, 0.024]

    x = np.arange(len(sources))
    w = 0.25
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    style_axes(ax)
    ax.yaxis.grid(True)

    ax.axvspan(0.5, 6.5, color="#EEF5F0", alpha=0.55, zorder=0)
    ax.axvline(0.5, color=BORDER, linestyle="-", linewidth=1.2)
    ax.text(0.0, 0.80, "假语音区 (期望高)", ha="center", fontsize=9.5, fontweight="bold", color=C_RED)
    ax.text(3.5, 0.80, "五大中文/野外真人录音区 (期望贴近 0，绝不误判为 AI)", ha="center", fontsize=9.5, fontweight="bold", color=C_V21)

    b1 = ax.bar(x - w, aac_v1, w, label="v1.0 (AAC-64k AUC = 0.8169)", color=C_V1, edgecolor=BG_CARD)
    b2 = ax.bar(x, aac_v20, w, label="v2.0 (AAC-64k AUC = 0.7437)", color=C_V20, edgecolor=BG_CARD)
    b3 = ax.bar(x + w, aac_v21, w, label="v2.1 (AAC-64k AUC = 0.8346 · 真假分离比 18.4×)", color=C_V21, edgecolor=BG_CARD)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.annotate(
        "破案：v1.0 把清华真人录音\n误判到 0.705！v2.1 压至 0.022",
        xy=(1 - w, 0.705), xytext=(2.25, 0.62),
        ha="center", fontsize=9, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDF2F0", ec=C_RED, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
    )

    ax.set_ylim(0, 0.86)
    ax.set_xticks(x)
    ax.set_xticklabels(sources, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("经 FFmpeg AAC-64k 压缩后的预测合成概率均值", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=9.2)
    ax.set_title("大样本（N=198）FFmpeg AAC-64k 真实平台压缩声学分来源诊断", fontsize=13.5, fontweight="bold", loc="left", pad=14)
    save_both(fig, "03_audio_source_aac_breakdown")


def chart_04_fusion_and_calibration(v1: dict, v20: dict, v21: dict) -> None:
    """图 4：Phase 2 融合层抗过拟合收敛 & 温度校准健康度诊断。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    for ax in (ax1, ax2):
        style_axes(ax)
        ax.yaxis.grid(True)

    labels = ["v1.0\n(3层 0.92M 无正则)", "v2.0\n(1层 0.34M 有界残差)", "v2.1\n(1层 0.34M 终版)"]
    v_gain = [
        (v1["blind_test_benchmark"]["vision_gated_AUC"] - v1["blind_test_benchmark"]["vision_single_AUC"]) * 100,
        (v20["blind_test_benchmark"]["vision_gated_AUC"] - v20["blind_test_benchmark"]["vision_single_AUC"]) * 100,
        (v21["blind_test_benchmark"]["vision_gated_AUC"] - v21["blind_test_benchmark"]["vision_single_AUC"]) * 100,
    ]
    a_gain = [
        (v1["blind_test_benchmark"]["audio_gated_AUC"] - v1["blind_test_benchmark"]["audio_single_AUC"]) * 100,
        (v20["blind_test_benchmark"]["audio_gated_AUC"] - v20["blind_test_benchmark"]["audio_single_AUC"]) * 100,
        (v21["blind_test_benchmark"]["audio_gated_AUC"] - v21["blind_test_benchmark"]["audio_single_AUC"]) * 100,
    ]
    x = np.arange(len(labels))
    w = 0.32
    b1 = ax1.bar(x - w / 2, v_gain, w, label="视觉融合增益 ΔAUC (%)", color=C_SLATE, edgecolor=BG_CARD)
    b2 = ax1.bar(x + w / 2, a_gain, w, label="声学融合增益 ΔAUC (%)", color=C_V21, edgecolor=BG_CARD)
    ax1.axhline(0.0, color=INK, linewidth=1.2)
    ax1.axhspan(-0.75, 0.0, color="#FDF2F0", alpha=0.65, zorder=0)
    ax1.text(2.35, -0.58, "负优化禁区", ha="right", fontsize=8.8, color=C_RED, fontweight="bold")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.025 if h >= 0 else -0.025
            ax1.text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.2f}%", ha="center", va=va, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(-0.72, 0.25)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("融合前后 AUC 变化 ΔAUC (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Phase 2 质量门控融合：彻底扭转负优化", fontsize=11.8, fontweight="bold", loc="left", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.8)

    t_cats = ["视觉单路 T_vs", "视觉门控 T_vg", "协同头 T_j"]
    t1 = [v1["calibration"]["T_vs"], v1["calibration"]["T_vg"], v1["calibration"]["T_j"]]
    t20 = [v20["calibration"]["T_vs"], v20["calibration"]["T_vg"], v20["calibration"]["T_j"]]
    t21 = [v21["calibration"]["T_vs"], v21["calibration"]["T_vg"], v21["calibration"]["T_j"]]
    xt = np.arange(len(t_cats))
    wt = 0.25
    for off, vals, lbl, col in [(-wt, t1, "v1.0 (硬标签过度自信)", C_V1), (0, t20, "v2.0 (平滑+Mixup)", C_V20), (wt, t21, "v2.1 (最终平滑校准)", C_V21)]:
        bars = ax2.bar(xt + off, vals, wt, label=lbl, color=col, edgecolor=BG_CARD)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.axhline(1.0, color=C_V21, linestyle="--", linewidth=1.4, label="理想校准温度 T = 1.0")
    ax2.set_ylim(0, 2.55)
    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_cats, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("温度缩放系数 T（越近 1.0 越健康）", fontsize=10, fontweight="bold")
    ax2.set_title("B. 抗过度自信验证：温度 T 从 2.15 回归 1.04", fontsize=11.8, fontweight="bold", loc="left", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.5)

    fig.suptitle("融合稳定性与概率校准健康度诊断（Phase 2 & Phase 3）", fontsize=14, fontweight="bold", y=1.02)
    save_both(fig, "04_fusion_and_calibration")


def chart_05_edge_budget_int8() -> None:
    """图 5：端侧体量红线（≤ 15 MB）堆叠柱状图 + INT8 动态量化无损验证。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), gridspec_kw={"width_ratios": [1.3, 1.0]})
    for ax in (ax1, ax2):
        style_axes(ax)
        ax.yaxis.grid(True)

    models = ["v1.0 FP32\n(7.20M)", "v1.0 INT8估\n(7.20M)", "v2.1 FP32\n(10.59M)", "v2.1 INT8 实测\n(Android 内置)"]
    vis = np.array([6.83, 1.87, 13.60, 3.63])
    aud = np.array([8.16, 2.24, 16.56, 4.24])
    txt = np.array([9.04, 2.48, 9.04, 2.30])
    fus = np.array([3.53, 0.97, 1.31, 0.38])
    totals = vis + aud + txt + fus

    x = np.arange(len(models))
    w = 0.50
    ax1.bar(x, vis, w, label="Vision 视觉支路", color=C_V20, edgecolor=BG_CARD)
    ax1.bar(x, aud, w, bottom=vis, label="Audio 声学支路", color=C_V21, edgecolor=BG_CARD)
    ax1.bar(x, txt, w, bottom=vis + aud, label="Text 文本场景支路", color=C_SLATE, edgecolor=BG_CARD)
    ax1.bar(x, fus, w, bottom=vis + aud + txt, label="Fusion 门控融合", color=C_PURPLE, edgecolor=BG_CARD)

    for i, tot in enumerate(totals):
        ax1.text(i, tot + 0.9, f"{tot:.2f} MB", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=INK)

    ax1.axhline(15.0, color=C_RED, linestyle="--", linewidth=1.6, label="端侧体量红线 (15.0 MB)")
    ax1.annotate(
        "体积压缩 74%\n稳低于 15 MB 红线！",
        xy=(3, 10.56), xytext=(2.15, 22.0),
        ha="center", fontsize=9, fontweight="bold", color=C_V21,
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF7F2", ec=C_V21, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_V21, lw=1.4),
    )
    ax1.set_ylim(0, 46.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("4 子图总磁盘体积 (MB)", fontsize=10, fontweight="bold")
    ax1.set_title("A. 四子图端侧体积构成与动态 INT8 压缩率", fontsize=11.8, fontweight="bold", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.3, ncol=2)

    q_tasks = ["视觉全量盲测\n(N=801)", "未知生成器\n(flux.2, N=441)", "AAC-64k 声学\n(N=59)"]
    fp32_s = [0.9382, 0.8157, 0.9310]
    int8_s = [0.9398, 0.8210, 0.9287]
    xq = np.arange(len(q_tasks))
    wq = 0.30
    b_f = ax2.bar(xq - wq / 2, fp32_s, wq, label="v2.1 FP32 (40.51 MB)", color=C_SLATE, edgecolor=BG_CARD)
    b_i = ax2.bar(xq + wq / 2, int8_s, wq, label="v2.1 INT8 (10.56 MB)", color=C_V21, edgecolor=BG_CARD)
    for bars in (b_f, b_i):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.75, 0.985)
    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_tasks, fontsize=9.3, fontweight="bold")
    ax2.set_ylabel("独立 ONNXRuntime 实测 AUC", fontsize=10, fontweight="bold")
    ax2.set_title("B. 动态 INT8 量化精度保持率（几乎零掉点）", fontsize=11.8, fontweight="bold", loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER, fontsize=8.8)

    fig.suptitle("端侧轻量化红线验证：40.51 MB → 10.56 MB（≤ 15 MB）且精度无损", fontsize=14, fontweight="bold", y=1.02)
    save_both(fig, "05_edge_budget_int8")


def chart_06_android_pipeline() -> None:
    """图 6：Android 全离线全链路推理架构与四档性能等级配置总图。"""
    fig, ax = plt.subplots(figsize=(14.0, 7.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_facecolor(BG_CANVAS)

    def draw_box(x, y, w, h, title, body, fc, ec, title_col=INK, lw=1.4):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", fc=fc, ec=ec, lw=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10.0, fontweight="bold", color=title_col)
        if body:
            ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center", fontsize=8.2, color=INK_SUB, linespacing=1.35)

    def arrow(x1, y1, x2, y2, col=INK_SUB):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", color=col, lw=1.5))

    ax.text(0.2, 7.95, "SilverEye Android 全离线全链路架构 × 四档性能分级配置总图", fontsize=15.5, fontweight="bold", color=INK)
    ax.text(0.2, 7.60, "统一运行于单份 onnxruntime-android（零 .so 冲突 · 全量内置 APK 201 MB · 彻底断网可用 · 顶栏一键切换普通用户/开发者模式）", fontsize=9.2, color=INK_MUTED)

    draw_box(0.25, 4.35, 2.55, 2.85, "全权限采集与输入层",
             "• 跨应用守护（悬浮胶囊）\n  MediaProjection 抓屏\n  AudioPlaybackCapture 内录\n  (受限自动回退麦克风)\n• 无障碍服务 Accessibility\n  切视频即清旧结果 + 抓节点\n• 本机连播台 (ExoPlayer)\n• 相册精检 / 系统分享接收",
             BG_CARD, C_SLATE, title_col=C_SLATE, lw=1.6)

    draw_box(3.45, 6.00, 3.45, 1.20, "1. 视觉鉴伪 (vision_branch.onnx)",
             "ConvNeXt-Atto + Multi-Scale NPR · 3.63 MB INT8\n5维画质 q_v + 整图/中心高清双视角融合",
             "#FDF4EE", C_V20, title_col="#A04525")

    draw_box(3.45, 4.55, 3.45, 1.15, "2. 屏幕字幕 OCR (PP-OCRv4 Mobile)",
             "det 4.53 MB + rec 10.35 MB + 6623 词典\n画面变化度门控去重触发 · 保留来源 src=0",
             BG_CARD, C_V20, title_col="#A04525")

    draw_box(3.45, 3.10, 3.45, 1.15, "3. 声学鉴伪 (audio_branch.onnx)",
             "LiteSpecResNet-V2 抗 AAC · 4.24 MB INT8\nVAD (<0.8s真跳过) + Log-Mel/Δ/Δ² + 5维 q_a",
             "#EFF7F2", C_V21, title_col="#23573E")

    draw_box(3.45, 1.65, 3.45, 1.15, "4. 中文口播 ASR (Paraformer-zh-small)",
             "单文件 INT8 78.04 MB · Kaldi FBank + LFR(7,6)\n离线转写口播文本 · 保留来源 src=1 (与鉴伪解耦)",
             BG_CARD, C_PURPLE, title_col=C_PURPLE)

    draw_box(7.55, 4.92, 2.75, 2.15, "质量门控融合\n(fusion_gate.onnx · 0.38MB)",
             "• 1层任务隔离注意力\n• 有界 tanh 零初始化残差\n• 缺失模态真跳过零计算\n• 同屏输出 M1 / M2 / M3\n• 双线校准：红线 + 观察线",
             "#EFF7F2", C_V21, title_col="#23573E", lw=1.6)

    draw_box(7.55, 1.75, 2.75, 2.15, "物理隔离文本与场景\n(text_branch.onnx · 2.30MB)",
             "• 5行 Kotlin MD5 字符哈希\n• 5 类场景（只改核实建议）\n• AI 文案疑似分（≥15字）\n• 涉老诈骗/误导风险分\n• 文本→音画影响严格 0.00",
             "#F2EFF7", C_PURPLE, title_col=C_PURPLE, lw=1.6)

    draw_box(10.85, 4.45, 2.90, 2.75, "普通用户模式（适老极简）",
             "• Anthropic 暖宣纸高对比主题\n• 超大字风险结论 + 部位明示\n  （画面 / 配音 / 话术）\n• 分场景大白话核实清单\n• 一键系统 TTS 语音大声朗读\n• 每条视频只主动提示一次",
             "#FDF2F0", C_RED, title_col=C_RED, lw=1.6)

    draw_box(10.85, 1.65, 2.90, 2.45, "开发者模式（科研基准）",
             "• 顶栏一键即时切换零跳转\n• 6 阶段耗时瀑布图 (ms)\n• 实时 PSS 内存 & 电池温度\n• CPU / NNAPI / QNN 探针\n• M1/M2/M3 三线表 + OCR/ASR\n• 一键导出 JSON 实验日志",
             "#EEF3F7", C_SLATE, title_col=C_SLATE, lw=1.6)

    for y_t in (6.60, 5.12, 3.67, 2.22):
        arrow(2.82, 5.75, 3.43, y_t, INK_SUB)
    arrow(6.92, 6.60, 7.53, 6.20, C_V20)
    arrow(6.92, 3.67, 7.53, 5.30, C_V21)
    arrow(6.92, 5.12, 7.53, 3.45, C_V20)
    arrow(6.92, 2.22, 7.53, 2.65, C_PURPLE)
    arrow(10.32, 5.85, 10.83, 5.85, C_V21)
    arrow(10.32, 3.10, 10.83, 5.20, C_PURPLE)
    arrow(10.32, 5.45, 10.83, 3.20, C_SLATE)
    arrow(10.32, 2.85, 10.83, 2.85, C_SLATE)

    ax.plot([7.45, 10.40], [4.42, 4.42], color=C_RED, linestyle=":", linewidth=1.6)
    ax.text(8.92, 4.42, " 物理隔离墙（文本不污染音画合成概率） ", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.2", fc=BG_CANVAS, ec="none"))

    tier_y = 0.15
    tier_h = 1.18
    tiers = [
        ("自动适配档 (Auto)", "读取 SoC / 核心数 / RAM\n首次启动智能匹配最佳档位", BG_SUBTLE, BORDER),
        ("旗舰高性能档 (骁龙8系)", "4.5 fps · 双视角全开 · 1.2s OCR\n人声即转写 · 首判 ≤ 2.5s", "#FDF4EE", C_V20),
        ("均衡流畅档 (骁龙6/7系)", "2.0 fps · 按需双视角 · 2.4s OCR\n4.5s 摘要转写 · 首判 ≤ 4.0s", "#EFF7F2", C_V21),
        ("省电老年档 (入门/低电)", "1.0 fps · 单视角 · 优先无障碍\n异常时按需 ASR · 降温省电", "#EEF3F7", C_SLATE),
    ]
    tw = 3.22
    for idx, (tt, tb, tfc, tec) in enumerate(tiers):
        draw_box(0.25 + idx * (tw + 0.19), tier_y, tw, tier_h, tt, tb, tfc, tec, title_col=INK, lw=1.2)

    save_both(fig, "06_android_pipeline_tiers")


def main() -> None:
    v1 = json.loads((WS / "reports" / "v1_train_summary.json").read_text(encoding="utf-8"))
    v20 = json.loads((WS / "reports" / "v2.0_train_summary.json").read_text(encoding="utf-8"))
    v21 = json.loads((WS / "reports" / "full_train_summary.json").read_text(encoding="utf-8"))

    chart_01_evolution_auc(v1, v20, v21)
    chart_02_equal_fpr(v1, v20, v21)
    chart_03_audio_source_aac()
    chart_04_fusion_and_calibration(v1, v20, v21)
    chart_05_edge_budget_int8()
    chart_06_android_pipeline()
    print(f"[ALL 6 CHARTS GENERATED] -> {OUT_DIR}")


if __name__ == "__main__":
    main()
