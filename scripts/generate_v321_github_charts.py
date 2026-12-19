#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SilverEye（银龄慧眼）v1.0 → v3.2.1-mid-vad GitHub 出版级高清可视化图表生成器。

严格基于项目已落盘的真实同口径评测数据生成 6 张高信息密度极简蓝白科研图表（PNG 220dpi + SVG）：
  10_v1_to_v321_hero_evolution.png           : 全七代三模态盲测全景演进 + 误报率断崖清零
  11_v32_vision_shortcut_fix_and_realshot.png: v3.2 视觉对称视频域反捷径专项 & 13张实拍图清零
  12_v321_silero_vad_bgm_ablation.png        : v3.2.1 Silero VAD v5 抗 BGM/噪声 610条真实消融
  13_pareto_frontier_and_quantization_audit.png: 精度-体积帕累托前沿 & DINOv2 mm8 量化风险审计
  14_multimodal_radar_and_text_guard.png     : 六维能力雷达对照 & 文本物理隔离风控跃迁
  15_v321_system_architecture_and_pipeline.png: v3.2.1-mid-vad 全离线双轨物理隔离系统架构图
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(r"D:\SilverEye-Workspace")
CHART_DIR = WORKSPACE / "docs" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# 注册 Windows 微软雅黑 / 等线字体，确保中文锐利无方块
for fpath in [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\Deng.ttf",
    r"C:\Windows\Fonts\Dengb.ttf",
]:
    if Path(fpath).exists():
        try:
            fm.fontManager.addfont(fpath)
        except Exception:
            pass

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DengXian", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["savefig.facecolor"] = "#FFFFFF"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

# 极简蓝白现代科研配色
C_INK = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#94A3B8"
C_GRID = "#E2E8F0"
C_PANEL = "#F8FAFC"
C_BLUE = "#2563EB"
C_BLUE_LT = "#DBEAFE"
C_TEAL = "#0D9488"
C_GREEN = "#10B981"
C_GREEN_LT = "#D1FAE5"
C_RED = "#EF4444"
C_RED_LT = "#FEE2E2"
C_AMBER = "#F59E0B"
C_AMBER_LT = "#FEF3C7"
C_PURPLE = "#7C3AED"
C_PURPLE_LT = "#EDE9FE"
C_SLATE = "#64748B"


def save_chart(fig: plt.Figure, stem: str) -> None:
    png_path = CHART_DIR / f"{stem}.png"
    svg_path = CHART_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"[OK] {png_path.name} ({png_path.stat().st_size / 1024:.1f} KB)")


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(C_PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=C_SUB, labelsize=9.5)
    ax.grid(True, axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


# ==============================================================================
# Chart 10: 全七代三模态盲测全景演进 + 误报率断崖清零
# ==============================================================================
def make_chart_10() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "SilverEye 全七代演进全景：三模态零样本盲测跃迁 × 真实场景误报断崖清零",
        fontsize=15, fontweight="bold", color=C_INK, y=0.99,
    )
    fig.text(
        0.5, 0.935,
        "统一现代盲测考卷（Tiny-GenImage 未见视觉家族 / Kokoro·eSpeak·SAPI 未见声码器 / 未来年份涉老黑产文本）与真机实拍/真实背景音消融实测",
        ha="center", fontsize=9.8, color=C_SUB,
    )

    # 左图：三模态盲测 AUC 跨代曲线
    gens = ["v1.0", "v2.0", "v2.1.1", "v3-lite", "v3-pro", "v3.1-lite", "v3.1-mid", "v3.1-pro", "v3.2.1-mid\n(正式封版)"]
    x = np.arange(len(gens))
    vis_blind = [0.6143, 0.5973, 0.5963, 0.5955, 0.7455, 0.6334, 0.7088, 0.7683, 0.7445]
    aud_blind = [0.1081, 0.0057, 0.0112, 0.7926, 0.9559, 0.9107, 0.9226, 0.9685, 0.9226]
    txt_blind = [0.7198, 0.7444, 0.8356, 0.9923, 0.9909, 0.9898, 0.9898, 0.9876, 0.9898]

    style_ax(ax1)
    ax1.axvspan(2.5, 8.4, color="#EFF6FF", alpha=0.55, zorder=0)
    ax1.text(5.45, 0.06, "v3 方案 B 范式跃迁区（预训练底座 + 后期解耦 + 物理隔离）", ha="center", fontsize=8.8, color=C_BLUE, fontweight="bold")

    ax1.plot(x, txt_blind, marker="s", lw=2.3, ms=6.5, color=C_PURPLE, label="文本风险 Blind AUC（含未来年份黑产）")
    ax1.plot(x, aud_blind, marker="^", lw=2.3, ms=7.0, color=C_TEAL, label="声学鉴伪 Blind AUC（未见中文 TTS + 陌生真人）")
    ax1.plot(x, vis_blind, marker="o", lw=2.6, ms=7.2, color=C_BLUE, label="视觉鉴伪 Blind AUC（Tiny-GenImage 未见家族）")

    # 重点数据标注
    for idx, val, dy in [(2, 0.5963, -0.065), (6, 0.7088, -0.065), (7, 0.7683, 0.035), (8, 0.7445, -0.068)]:
        ax1.annotate(f"{val:.4f}", (idx, val), xytext=(0, 12 if dy > 0 else -16), textcoords="offset points",
                     ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)
    for idx, val, off in [(2, 0.0112, (-16, 10)), (3, 0.7926, (22, -4)), (7, 0.9685, (0, 10)), (8, 0.9226, (0, -16))]:
        ax1.annotate(f"{val:.3f}", (idx, val), xytext=off, textcoords="offset points",
                     ha="center", fontsize=8.3, fontweight="bold", color=C_TEAL)
    ax1.annotate("0.990", (8, 0.9898), xytext=(-4, 9), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold", color=C_PURPLE)
    ax1.annotate("0.836", (2, 0.8356), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.3, color=C_PURPLE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(gens, fontsize=8.6)
    ax1.set_ylim(-0.02, 1.09)
    ax1.set_ylabel("Zero-Shot Blind Test AUC", fontsize=10, fontweight="bold", color=C_INK)
    ax1.set_title("A. 三模态零样本盲测跨代跃升（v1.0 → v3.2.1-mid-vad）", fontsize=11.2, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.6, bbox_to_anchor=(0.99, 0.13))

    # 右图：真实场景五大误报痛点清零对比（水平哑铃/分组条形图）
    style_ax(ax2, grid_axis="x")
    items = [
        "13张抖音/小红书实拍\n视觉 ROI 误报",
        "Val 真实视频帧\n视觉误报率",
        "未见真实环境音效\n声学红灯误报",
        "未见真实流行音乐\n声学红灯误报",
        "未知真人 AISHELL\n声学盲测误报",
    ]
    before = [69.2, 94.7, 87.5, 58.3, 74.9]
    after = [0.0, 8.7, 0.0, 4.2, 0.0]
    labels_b = ["v3.1-mid: 69%", "v3.1-mid: 94.7%", "v3.2.0裸跑: 87.5%", "v3.2.0裸跑: 58.3%", "v2.1.1: 74.9%"]
    labels_a = ["v3.2.1: 0.0% (0/13)", "v3.2.1: 8.7% (-86pt)", "v3.2.1: 0.0% (0/24)", "v3.2.1: 4.2% (1/24)", "v3.2.1: 0.0%"]

    y = np.arange(len(items))
    h = 0.34
    ax2.barh(y - h / 2, before, height=h, color="#FCA5A5", edgecolor=C_RED, linewidth=0.9, label="迭代前（历史痛点基线）")
    ax2.barh(y + h / 2, after, height=h, color=C_GREEN, edgecolor="#047857", linewidth=0.9, label="v3.2.1-mid-vad 正式封版")

    for i in range(len(items)):
        ax2.text(before[i] + 1.5, y[i] - h / 2, labels_b[i], va="center", fontsize=8.3, color="#B91C1C", fontweight="bold")
        ax2.text(max(after[i], 0.8) + 1.5, y[i] + h / 2, labels_a[i], va="center", fontsize=8.5, color="#047857", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(items, fontsize=8.8, color=C_INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("真实场景误报率 FPR (%) — 越低越好", fontsize=10, fontweight="bold", color=C_INK)
    ax2.set_title("B. 五大真实场景误报痛点断崖清零", fontsize=11.2, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.6)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_chart(fig, "10_v1_to_v321_hero_evolution")


# ==============================================================================
# Chart 11: v3.2 视觉对称视频域反捷径专项攻坚对比图
# ==============================================================================
def make_chart_11() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), gridspec_kw={"width_ratios": [0.95, 1.15, 1.15]})
    fig.suptitle(
        "v3.2 视觉专项攻坚：消除视频帧单类捷径，13 张真实短视频 ROI 误报 9/13 → 0/13 归零",
        fontsize=14.5, fontweight="bold", color=C_INK, y=0.99,
    )
    fig.text(
        0.5, 0.93,
        "数据对称修复（+5,275 帧 / 403 独立视频，跨集重叠=0，盲测重叠=0）+ 反视频暗光/磨皮/YUV420 增强 → 实拍清零且 Blind Test 同步跃升",
        ha="center", fontsize=9.5, color=C_SUB,
    )

    # 左：训练集视频帧 REAL vs FAKE 对称修复
    ax = axes[0]
    style_ax(ax)
    cats = ["v3.1 训练集\n(极端单类捷径)", "v3.2 训练集\n(对称修复后)"]
    reals = [0, 3313]
    fakes = [816, 1986]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, reals, width=w, color=C_GREEN, edgecolor="#047857", label="真人视频帧 (REAL)")
    b2 = ax.bar(x + w / 2, fakes, width=w, color="#93C5FD", edgecolor=C_BLUE, label="伪造视频帧 (FAKE)")
    for bars, col in [(b1, "#047857"), (b2, C_BLUE)]:
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 70, f"{int(v):,}", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=C_RED if v == 0 else col)
    ax.annotate("病根：0 张真人视频帧！\n模型把视频画质当成 AI", xy=(0 - w / 2, 260), xytext=(-0.38, 2250),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                fontsize=8.5, color="#B91C1C", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=C_RED_LT, edgecolor=C_RED, lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(0, 3950)
    ax.set_ylabel("训练视频帧样本数", fontsize=9.8, fontweight="bold", color=C_INK)
    ax.set_title("A. 训练集视频帧对称分布修复", fontsize=11, fontweight="bold", color=C_INK, pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.5)

    # 中：lite / mid / pro 三档 Val 视频域 AUC 与误报暴降
    ax = axes[1]
    style_ax(ax)
    tiers = ["lite\n(ConvNeXt-Atto)", "mid ★\n(DINOv2-S FP16)", "pro\n(DINOv2-B FP16)"]
    x = np.arange(len(tiers))
    auc_31 = [0.4546, 0.4701, 0.5224]
    auc_32 = [0.7214, 0.7918, 0.7921]
    fpr_31 = [77.9, 94.7, 88.7]
    fpr_32 = [0.4, 8.7, 5.3]

    ax.bar(x - 0.18, auc_31, width=0.34, color="#CBD5E1", edgecolor=C_SLATE, label="v3.1 Val 视频域 AUC")
    ax.bar(x + 0.18, auc_32, width=0.34, color=C_BLUE, edgecolor="#1D4ED8", label="v3.2 Val 视频域 AUC")
    for i in range(3):
        ax.text(x[i] - 0.18, auc_31[i] + 0.018, f"{auc_31[i]:.3f}", ha="center", fontsize=8.3, color=C_SUB)
        ax.text(x[i] + 0.18, auc_32[i] + 0.018, f"{auc_32[i]:.3f}\n(+{auc_32[i]-auc_31[i]:.2f})", ha="center",
                fontsize=8.4, fontweight="bold", color=C_BLUE)
        # 在图底部附注误报压降胶囊
        ax.text(x[i], 0.09, f"误报 {fpr_31[i]:.1f}% → {fpr_32[i]:.1f}%", ha="center", fontsize=8.0,
                fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=C_GREEN_LT, edgecolor=C_GREEN, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=9.0)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Val 视频域 AUC", fontsize=9.8, fontweight="bold", color=C_INK)
    ax.set_title("B. 三档 Val 视频域 AUC 暴涨 & 误报暴降", fontsize=11, fontweight="bold", color=C_INK, pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.4)

    # 右：13 张真实短视频实拍图 ROI 误报数 + Blind Test 同步变化
    ax = axes[2]
    style_ax(ax)
    roi_31 = [5, 9, 9]
    roi_32 = [4, 0, 4]
    blind_31 = [0.6248, 0.6833, 0.7615]
    blind_32 = [0.5994, 0.7445, 0.7305]

    ax.bar(x - 0.18, roi_31, width=0.34, color="#FCA5A5", edgecolor=C_RED, label="v3.1 ROI 误报数")
    ax.bar(x + 0.18, roi_32, width=0.34, color=C_GREEN, edgecolor="#047857", label="v3.2 ROI 误报数")
    for i in range(3):
        ax.text(x[i] - 0.18, roi_31[i] + 0.30, f"{roi_31[i]}/13", ha="center", fontsize=8.8, color="#B91C1C", fontweight="bold")
        txt_after = f"{roi_32[i]}/13\n(零误报!)" if roi_32[i] == 0 else f"{roi_32[i]}/13"
        dy_a = -0.95 if i == 0 else 0.30
        col_a = "#FFFFFF" if i == 0 else "#047857"
        ax.text(x[i] + 0.18, roi_32[i] + dy_a, txt_after, ha="center", fontsize=8.6, color=col_a, fontweight="bold")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(C_PURPLE)
    ax_r.plot(x, blind_31, marker="o", ls="--", lw=1.6, color="#A78BFA", label="v3.1 Blind AUC")
    ax_r.plot(x, blind_32, marker="D", ls="-", lw=2.2, color=C_PURPLE, label="v3.2 Blind AUC")
    ax_r.annotate("0.7445 (+0.061)", (1, 0.7445), xytext=(22, 14), textcoords="offset points",
                  ha="center", fontsize=8.4, fontweight="bold", color=C_PURPLE,
                  bbox=dict(boxstyle="round,pad=0.22", facecolor=C_PURPLE_LT, edgecolor=C_PURPLE, lw=0.7))
    ax_r.set_ylim(0.45, 0.94)
    ax_r.set_ylabel("Blind Test AUC (Tiny-GenImage)", fontsize=9.4, color=C_PURPLE, fontweight="bold")
    ax_r.tick_params(axis="y", colors=C_PURPLE, labelsize=8.8)

    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=9.0)
    ax.set_ylim(0, 14.2)
    ax.set_ylabel("13 张真实短视频实拍 ROI 误报数 (越低越好)", fontsize=9.4, fontweight="bold", color=C_INK)
    ax.set_title("C. 13 张真实实拍图清零 × Blind Test 反超", fontsize=11, fontweight="bold", color=C_INK, pad=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_chart(fig, "11_v32_vision_shortcut_fix_and_realshot")


# ==============================================================================
# Chart 12: v3.2.1 Silero VAD v5 抗 BGM & 真实嘈杂音效消融图
# ==============================================================================
def make_chart_12() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.5), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.suptitle(
        "v3.2.1-mid-vad 端侧声学抗 BGM / 嘈杂音效加固：Silero VAD v5 (2.14 MB) 零重训精准消融",
        fontsize=14.5, fontweight="bold", color=C_INK, y=0.99,
    )
    fig.text(
        0.5, 0.93,
        "评测基准：610 条全新构建真实背景音库（lewtun/music_genres 360条 + MUSAN 真实环境音效 250条，532 独立源音频，跨集重叠=0）",
        ha="center", fontsize=9.5, color=C_SUB,
    )

    # 左图：纯背景音误报率断崖消融
    style_ax(ax1)
    scenes = ["合成纯 BGM\n(15 条)", "未见真实环境音效\n(MUSAN val, 24 条)", "未见真实流行音乐\n(music_genres val, 24 条)"]
    raw_fpr = [100.0, 87.5, 58.3]
    vad_fpr = [0.0, 0.0, 4.2]
    x = np.arange(len(scenes))
    w = 0.34
    ax1.bar(x - w / 2, raw_fpr, width=w, color="#FCA5A5", edgecolor=C_RED, label="v3.2.0 裸跑（仅能量/频带门控）")
    ax1.bar(x + w / 2, vad_fpr, width=w, color=C_GREEN, edgecolor="#047857", label="v3.2.1-mid-vad（+Silero VAD v5 2.14MB）")
    for i in range(3):
        ax1.text(x[i] - w / 2, raw_fpr[i] + 2.2, f"{raw_fpr[i]:.1f}%", ha="center", fontsize=9.2, fontweight="bold", color="#B91C1C")
        ax1.text(x[i] + w / 2, vad_fpr[i] + 2.2, f"{vad_fpr[i]:.1f}%\n(-{raw_fpr[i]-vad_fpr[i]:.1f}pt)", ha="center",
                 fontsize=8.8, fontweight="bold", color="#047857")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenes, fontsize=9.0)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("纯背景音红灯误报率 FPR@0.68 (%)", fontsize=9.8, fontweight="bold", color=C_INK)
    ax1.set_title("A. 纯音乐与环境音效红灯误报消融对比", fontsize=11.2, fontweight="bold", color=C_INK, pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.5)

    # 右图：真人说话 + 真实流行音乐 / 真实噪声 across SNR (+10, +5, 0, -3 dB)
    style_ax(ax2)
    snrs = ["+10 dB\n(轻度背景)", "+5 dB\n(中等嘈杂)", "0 dB\n(与人声等响)", "-3 dB\n(背景比人声响一倍)"]
    xs = np.arange(len(snrs))
    p_music = [0.0147, 0.0278, 0.0263, 0.0565]
    p_noise = [0.0066, 0.0107, 0.0206, 0.0563]

    # 警戒线与安全走廊
    ax2.axhspan(0.0, 0.45, color=C_GREEN_LT, alpha=0.35, label="安全放行走廊 (< 0.45，零误报)")
    ax2.axhline(0.68, color=C_RED, ls="--", lw=1.6, label="声学高危红线 (th_alert = 0.68)")
    ax2.axhline(0.45, color=C_AMBER, ls=":", lw=1.5, label="声学观察黄线 (th_watch = 0.45)")

    ax2.plot(xs, p_music, marker="o", lw=2.5, ms=7.5, color=C_BLUE, label="真人说话 + 未见真实流行音乐 (红灯 0/24)")
    ax2.plot(xs, p_noise, marker="s", lw=2.5, ms=7.2, color=C_TEAL, label="真人说话 + 未见真实环境噪声 (红灯 0/24)")

    for i in range(4):
        ax2.annotate(f"{p_music[i]:.3f}", (xs[i], p_music[i]), xytext=(0, 10), textcoords="offset points",
                     ha="center", fontsize=8.8, fontweight="bold", color=C_BLUE)
        ax2.annotate(f"{p_noise[i]:.3f}", (xs[i], p_noise[i]), xytext=(0, -15), textcoords="offset points",
                     ha="center", fontsize=8.6, fontweight="bold", color=C_TEAL)

    ax2.text(1.5, 0.25, "全档位红灯误报 = 0.0% (0/24) · 黄灯误报 = 0.0% (0/24)\n证明 WavLM-6L 本体极强抗噪，入口 Silero VAD 门控即可彻底止血",
             ha="center", va="center", fontsize=8.9, color="#047857", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor=C_GREEN, lw=1.0))

    ax2.set_xticks(xs)
    ax2.set_xticklabels(snrs, fontsize=8.8)
    ax2.set_ylim(-0.08, 0.96)
    ax2.set_ylabel("v3.1-mid 声学分支输出 AI 概率均值", fontsize=9.8, fontweight="bold", color=C_INK)
    ax2.set_title("B. 真人说话叠加真实音乐/噪声严苛 SNR 压力测试", fontsize=11.2, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.9, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_chart(fig, "12_v321_silero_vad_bgm_ablation")


# ==============================================================================
# Chart 13: 视觉精度-体积帕累托前沿 & DINOv2 mm8 量化风险实锤审计
# ==============================================================================
def make_chart_13() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.suptitle(
        "端侧黄金选型依据：视觉精度–体积帕累托前沿 × DINOv2 动态量化 (mm8) 退化实锤审计",
        fontsize=14.5, fontweight="bold", color=C_INK, y=0.99,
    )
    fig.text(
        0.5, 0.93,
        "以端侧体积、Blind Test 泛化、真实短视频防误报三维权衡锁定 v3.2-mid FP16 (41.79 MB)，并以实测数据否决 DINOv2 mm8 量化",
        ha="center", fontsize=9.5, color=C_SUB,
    )

    # 左图：视觉模型帕累托前沿（横轴体积 MB 对数刻度，纵轴 Blind Test AUC，颜色表实拍/视频域健康度）
    style_ax(ax1, grid_axis="both")
    models = [
        ("v2.1.1 (3.8M)", 3.81, 0.5963, C_MUTED, "o", 90, (24, 14)),
        ("v3-lite (3.8M)", 3.81, 0.5955, C_SLATE, "o", 90, (24, -18)),
        ("v3.1-lite\n(13.6M)", 13.62, 0.6248, "#94A3B8", "o", 120, (-2, 12)),
        ("v3.2-lite\n(13.6M)", 13.62, 0.5994, C_TEAL, "s", 140, (28, -14)),
        ("v3.2-mid-mm8\n(22.5M 退化)", 22.45, 0.6773, C_AMBER, "X", 170, (-34, 12)),
        ("v3.1-mid\n(41.8M 误报高)", 41.79, 0.6833, C_RED, "o", 170, (2, -26)),
        ("v3.2-mid FP16 ★\n(41.8M 主力王者)", 41.79, 0.7445, C_BLUE, "*", 380, (-12, 14)),
        ("v3.2-pro FP16\n(164.2M)", 164.24, 0.7305, C_PURPLE, "D", 180, (-24, -24)),
        ("v3.1-pro\n(164.2M 误报高)", 164.24, 0.7615, "#FCA5A5", "o", 170, (-28, 11)),
    ]
    # 绘制 v3.2 推荐帕累托前沿连线
    ax1.plot([13.62, 41.79], [0.5994, 0.7445], color=C_BLUE, ls="--", lw=1.8, alpha=0.75, zorder=2, label="v3.2 端侧推荐前沿")
    ax1.annotate("", xy=(41.79, 0.741), xytext=(41.79, 0.687),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=2.2))
    ax1.text(46.0, 0.713, "+0.0612 Blind\n实拍 9/13→0/13", fontsize=8.3, color="#047857", fontweight="bold")

    for name, mb, auc, col, mk, sz, off in models:
        ax1.scatter(mb, auc, s=sz, c=col, marker=mk, edgecolors="#0F172A" if mk == "*" else "#FFFFFF", linewidths=1.1, zorder=4)
        ap = dict(arrowstyle="-", color="#CBD5E1", lw=0.8) if mb < 5 or "mm8" in name else None
        ax1.annotate(name, (mb, auc), xytext=off, textcoords="offset points", ha="center",
                     arrowprops=ap,
                     fontsize=8.0, fontweight="bold" if "★" in name else "normal",
                     color=C_BLUE if "★" in name else C_INK)

    ax1.set_xscale("log")
    ax1.set_xticks([4, 10, 20, 42, 80, 165])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(2.6, 260)
    ax1.set_ylim(0.555, 0.805)
    ax1.set_xlabel("视觉分支 ONNX 体积 (MB，对数坐标)", fontsize=9.8, fontweight="bold", color=C_INK)
    ax1.set_ylabel("Blind Test AUC (Tiny-GenImage 未见家族)", fontsize=9.8, fontweight="bold", color=C_INK)
    ax1.set_title("A. 视觉分支精度–体积帕累托前沿（锁定 v3.2-mid FP16）", fontsize=11, fontweight="bold", color=C_INK, pad=10)

    # 右图：v3.2-mid FP16 vs MM8 四项核心指标硬核对照
    style_ax(ax2)
    metrics = ["Blind Test\nAUC ↑", "Val 视频域\nAUC ↑", "Val 真人视频\n放行率(1-FPR) ↑", "13张实拍图\nROI无误报率 ↑"]
    fp16_vals = [0.7445, 0.7918, 1.0 - 0.087, 1.000]
    mm8_vals = [0.6773, 0.5755, 1.0 - 0.395, 0.605]
    xm = np.arange(len(metrics))
    w = 0.34
    ax2.bar(xm - w / 2, fp16_vals, width=w, color=C_BLUE, edgecolor="#1D4ED8", label="v3.2-mid FP16 (41.79 MB · 采用)")
    ax2.bar(xm + w / 2, mm8_vals, width=w, color="#FDE68A", edgecolor=C_AMBER, label="v3.2-mid MM8 (22.45 MB · 弃用)")

    for i in range(len(metrics)):
        ax2.text(xm[i] - w / 2, fp16_vals[i] + 0.02, f"{fp16_vals[i]:.3f}" if i < 2 else f"{fp16_vals[i]*100:.1f}%",
                 ha="center", fontsize=8.4, fontweight="bold", color=C_BLUE)
        lbl_m = f"{mm8_vals[i]:.3f}" if i < 2 else (f"{mm8_vals[i]*100:.1f}%" if i == 2 else "退化弃用")
        ax2.text(xm[i] + w / 2, mm8_vals[i] + 0.02, lbl_m, ha="center", fontsize=8.1, fontweight="bold", color="#B45309")

    ax2.text(1.5, 1.24, "结论：DINOv2 MM8 致视频域 AUC 暴跌 -0.216、误报飙至 39.5%（Pro 偏移 1.46）→ 坚决锁定 FP16",
             ha="center", va="center", fontsize=8.1, color="#92400E", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor=C_AMBER_LT, edgecolor=C_AMBER, lw=0.9))

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=8.5)
    ax2.set_ylim(0, 1.48)
    ax2.set_ylabel("归一化指标分值 (越高越好)", fontsize=9.8, fontweight="bold", color=C_INK)
    ax2.set_title("B. DINOv2-Small FP16 vs MM8 量化风险审计", fontsize=11, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_chart(fig, "13_pareto_frontier_and_quantization_audit")


# ==============================================================================
# Chart 14: 六维能力雷达图 & 文本物理隔离风控跨代跃迁
# ==============================================================================
def make_chart_14() -> None:
    fig = plt.figure(figsize=(15.4, 6.5))
    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    ax2 = fig.add_subplot(1, 2, 2)

    fig.suptitle(
        "整机六维实战能力跃迁 × 文本物理隔离与 7 类涉老诈骗风控突破",
        fontsize=14.5, fontweight="bold", color=C_INK, y=0.985,
    )
    fig.text(
        0.5, 0.935,
        "全面对比 v2.1.1 上线旧基线 → v3.1-mid → v3.2.1-mid-vad 正式封版在真机全维度的实战短板补齐",
        ha="center", fontsize=9.5, color=C_SUB,
    )

    # 左：六维能力雷达图
    cats = ["视觉 Blind\n泛化", "真实短视频\n防误报(1-FPR)", "声学 Blind\n泛化", "纯音乐/噪声\n免疫(1-FPR)", "涉老话术\n报警 F1", "跨模态物理\n零串扰"]
    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    v21 = [0.596, 0.35, 0.05, 0.20, 0.557, 0.15]
    v31 = [0.709, 0.31, 0.923, 0.27, 0.940, 1.00]
    v321 = [0.745, 1.00, 0.923, 0.979, 0.940, 1.00]
    for arr in (v21, v31, v321):
        arr.append(arr[0])

    ax1.set_facecolor(C_PANEL)
    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(cats, fontsize=8.8, fontweight="bold", color=C_INK)
    ax1.tick_params(axis="x", pad=16)
    ax1.set_ylim(0, 1.08)
    ax1.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax1.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7.8, color=C_MUTED)
    ax1.grid(color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.spines["polar"].set_color("#CBD5E1")

    ax1.plot(angles, v21, color=C_MUTED, lw=1.8, ls="--", label="v2.1.1（历史轻量基线）")
    ax1.fill(angles, v21, color=C_MUTED, alpha=0.10)
    ax1.plot(angles, v31, color=C_AMBER, lw=2.0, ls="-.", label="v3.1-mid（视觉视频域&BGM短板）")
    ax1.fill(angles, v31, color=C_AMBER, alpha=0.12)
    ax1.plot(angles, v321, color=C_BLUE, lw=2.8, label="v3.2.1-mid-vad（正式封版 · 无短板）")
    ax1.fill(angles, v321, color=C_BLUE, alpha=0.22)

    ax1.set_title("A. 三代端侧主力整机六维实战雷达", fontsize=11.0, fontweight="bold", color=C_INK, pad=24)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.3)

    # 右：文本风控跨代能力对照
    style_ax(ax2)
    t_metrics = ["真实场景\n风险 AUC ↑", "盲测报警\nF1 Score ↑", "5 类场景\n分类准 ↑", "医疗科普\n零误判 ↑", "7 类骗局\n细分准 ↑"]
    t_v10 = [0.4810, 0.6747, 0.586, 1.0 - 0.445, 0.0]
    t_v21 = [0.6814, 0.5572, 0.604, 1.0 - 0.092, 0.0]
    t_v31 = [0.9875, 0.9401, 0.824, 1.000, 0.865]
    t_pro = [0.9901, 0.9657, 0.895, 1.000, 0.898]

    xt = np.arange(len(t_metrics))
    w = 0.20
    ax2.bar(xt - 1.5 * w, t_v10, width=w, color="#CBD5E1", label="v1.0 (MD5 8K词表)")
    ax2.bar(xt - 0.5 * w, t_v21, width=w, color="#94A3B8", label="v2.1.1 (重校准轻量版)")
    ax2.bar(xt + 0.5 * w, t_v31, width=w, color=C_BLUE, label="v3.1 端侧 MiniRBT INT8 (26MB)")
    ax2.bar(xt + 1.5 * w, t_pro, width=w, color=C_PURPLE, label="v3.1-pro 云端教师")

    for i in range(len(t_metrics)):
        # 端侧柱值竖直/稍低居中，教师柱值抬高错层，杜绝碰撞
        ax2.text(xt[i] + 0.5 * w, t_v31[i] - 0.075, f"{t_v31[i]*100:.1f}%", ha="center", va="center",
                 fontsize=7.3, fontweight="bold", color="#FFFFFF", rotation=90)
        ax2.text(xt[i] + 1.5 * w, t_pro[i] + 0.02, f"{t_pro[i]*100:.1f}%", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=C_PURPLE)
    ax2.text(4 - 1.0 * w, 0.04, "不支持", ha="center", fontsize=7.8, color=C_SUB)

    ax2.set_xticks(xt)
    ax2.set_xticklabels(t_metrics, fontsize=8.8)
    ax2.set_ylim(0, 1.36)
    ax2.set_ylabel("指标得分 (0 ~ 1.0)", fontsize=9.8, fontweight="bold", color=C_INK)
    ax2.set_title("B. 文本风控跨代跃迁（21,128 WordPiece + 物理隔离）", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=8.1)

    fig.tight_layout(rect=[0, 0.14, 1, 0.90])
    save_chart(fig, "14_multimodal_radar_and_text_guard")


# ==============================================================================
# Chart 15: v3.2.1-mid-vad 全离线双轨物理隔离 + 快慢并发系统架构全景图
# ==============================================================================
def make_chart_15() -> None:
    fig, ax = plt.subplots(figsize=(16.0, 8.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    fig.suptitle(
        "SilverEye v3.2.1-mid-vad 全离线端侧多模态守护系统架构全景（100% 本地推理 · 零 ConvInteger · 16 KB 对齐）",
        fontsize=14.2, fontweight="bold", color=C_INK, y=0.97,
    )

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec="#CBD5E1", title_col=C_INK, lw=1.4, title_fs=9.8, body_fs=8.3):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col, zorder=4)
        if body:
            ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=body_fs, color=C_SUB, linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, col=C_SLATE, lw=1.6, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.8",
                              color=col, linewidth=lw, linestyle=ls, zorder=5)
        ax.add_patch(arr)

    # 1. 顶部输入层
    box(0.4, 7.25, 4.7, 1.0, "屏幕实时画面采集 (MediaProjection)",
        "切屏清残影 + 420ms 滑屏稳帧静默期\n自家主界面/非媒体页自动零推理静默待机", fc="#F8FAFC", ec=C_BLUE, title_col=C_BLUE)
    box(5.65, 7.25, 4.7, 1.0, "跨应用 3.0s 环形音频采集",
        "AudioPlaybackCapture 系统内录优先\n禁内录 1.6s 自动切换麦克风兜底（停播即释放）", fc="#F8FAFC", ec=C_TEAL, title_col=C_TEAL)
    box(10.9, 7.25, 4.7, 1.0, "无障碍 DOM 树 & 异步语义通道",
        "~30Hz 实时媒体框坐标跟踪 + 屏幕可见节点文字\n慢通道并发：PP-OCRv4 + Paraformer-zh-small INT8", fc="#F8FAFC", ec=C_PURPLE, title_col=C_PURPLE)

    # 2. 中上层：前置智能门控层（极速过滤误报源）
    box(0.4, 5.45, 4.7, 1.25, "视觉前置门控 & 单视频单主框",
        "• VisionQuality UI/纯文字海报像素跳过 (<0.5ms)\n• 主视频块占比 ≥30% 仅扫 1 个主框（耗时砍半）\n• 画面清晰度权重 avail_v 传入时序平滑降权糊帧",
        fc="#EFF6FF", ec=C_BLUE, title_col=C_BLUE)
    box(5.65, 5.45, 4.7, 1.25, "Silero VAD v5 真人声门控 [v3.2.1 新增]",
        "• 2.14 MB ONNX（全子图零 ConvInteger，<2ms）\n• 拦截纯 BGM/鼓点/环境噪声（误报 87.5%→0.0%）\n• 剥离句间纯音乐空档，提纯 3s 说话人声片段",
        fc="#ECFDF5", ec=C_GREEN, title_col="#047857", lw=1.8)
    box(10.9, 5.45, 4.7, 1.25, "短视频 UI 控件噪声清洗器",
        "• 剔除抖音/快手固定按钮、点赞数与免责声明\n• 有效中文 <12 字跳过，长文案 256/128 滑窗\n• 慢通道独立协程运行，绝对 0ms 阻塞主鉴伪帧",
        fc="#F5F3FF", ec=C_PURPLE, title_col=C_PURPLE)

    arrow(2.75, 7.25, 2.75, 6.72, C_BLUE)
    arrow(8.00, 7.25, 8.00, 6.72, C_TEAL)
    arrow(13.25, 7.25, 13.25, 6.72, C_PURPLE)
    # 提纯人声顺便送往异步 ASR
    arrow(10.37, 6.08, 10.88, 6.08, C_TEAL, ls="--")

    # 3. 中下层：三模态核心推理引擎层（全部 100% 零 ConvInteger）
    box(0.4, 3.25, 4.7, 1.65, "视觉分支 · v3.2-mid (41.79 MB)",
        "DINOv2-Small FP16 + NPRLite (CPU-2T 零自旋)\n• 校准：T=1.50 / 红线 0.775 / 黄线 0.48\n• 输出：真伪分 + 10 类视觉后期 + 强度\n★ 13张实拍图 ROI 0/13 零误报 · Blind 0.7445",
        fc="#FFFFFF", ec=C_BLUE, title_col=C_BLUE, lw=2.0)
    box(5.65, 3.25, 4.7, 1.65, "声学分支 · v3.1-mid (76.60 MB)",
        "WavLM-6L MM8 + SpecAux（3s 16kHz 原始波形）\n• 校准：T=1.40 / 红线 0.68 / 黄线 0.45\n• 输出：真伪分 + 10 类声学后期 + 嘈杂阻尼保护\n★ Blind 0.9226 · 叠加真实音乐 -3dB 误报 0.0%",
        fc="#FFFFFF", ec=C_TEAL, title_col=C_TEAL, lw=2.0)
    box(10.9, 3.25, 4.7, 1.65, "文本分支 · v3.1 (25.98 MB)",
        "MiniRBT-h256 INT8 + 21,128 零碰撞 WordPiece\n• 校准：风险线 0.78（黑产引流 0.88）+ 2帧防抖\n• 输出：7 类涉老骗局细分 + 5 类场景 + AI文案\n★ Blind AUC 0.9898 · 医疗科普误判 AI 0.0%",
        fc="#FFFFFF", ec=C_PURPLE, title_col=C_PURPLE, lw=2.0)

    arrow(2.75, 5.45, 2.75, 4.92, C_BLUE)
    arrow(8.00, 5.45, 8.00, 4.92, C_GREEN)
    arrow(13.25, 5.45, 13.25, 4.92, C_PURPLE)

    # 物理隔离虚线屏障（竖直隔断音画轨与文本轨）
    ax.plot([10.63, 10.63], [0.45, 4.95], color=C_RED, ls="--", lw=2.0, zorder=6)
    ax.text(10.63, 2.72, "架构级物理隔离屏障\n(偏移恒为 0.000)\n文本永不污染音画分", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#B91C1C", zorder=7,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=C_RED_LT, edgecolor=C_RED, lw=1.1))

    # 4. 底部双轨独立决策与适老化交互层
    box(0.4, 0.45, 9.95, 1.85, "音画 AI 真伪独立决策轨（LiveTemporalSmoother 稳帧防横跳引擎）",
        "• 前 2~3 帧预热采样 + 窗口中位数初始化 EMA（剔除片头脏帧）+ 低清糊帧自动降权\n"
        "• 施密特双阈值迟滞状态机（升档 2 帧确认 / 降档 3 帧确认 / 0.08 迟滞保护带，杜绝红黄绿反复横跳）\n"
        "• 切入纯 BGM 段连续 2 帧无声自动清空旧音频分；区分「正常美颜/BGM 后期」与「高危 AI 伪造」\n"
        "→ 普通适老模式：大字白话防骗弹窗 + 自动 TTS 语音播报（每视频限弹一次）｜ 开发者模式：实时穿透红框 & 耗时/PSS 遥测",
        fc="#EFF6FF", ec=C_BLUE, title_col=C_BLUE, lw=1.8)

    box(10.9, 0.45, 4.7, 1.85, "涉老话术独立预警轨",
        "• 仅独立输出【7类具体骗局】警示\n  （公检法/理财/杀猪盘/刷单/神医/黑产）\n• 仅在文字置信度达标时给出\n  对应场景（医疗/金融/带货）核实建议\n• 严禁修改或抬升音画 AI 合成等级",
        fc="#F5F3FF", ec=C_PURPLE, title_col=C_PURPLE, lw=1.8)

    arrow(2.75, 3.25, 3.5, 2.32, C_BLUE)
    arrow(8.00, 3.25, 7.2, 2.32, C_TEAL)
    arrow(13.25, 3.25, 13.25, 2.32, C_PURPLE)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_chart(fig, "15_v321_system_architecture_and_pipeline")


def main() -> None:
    make_chart_10()
    make_chart_11()
    make_chart_12()
    make_chart_13()
    make_chart_14()
    make_chart_15()
    print("=== All 6 GitHub publication-grade charts generated! ===")


if __name__ == "__main__":
    main()
