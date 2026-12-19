# 银龄慧眼（SilverEye）工作区文档总索引（`v1.0` → `v3.2.1-mid-vad`）

本目录收录项目从 `v1.0` 到 `v3.2.1-mid-vad` 正式封版全过程的架构设计、迭代复盘、端侧优化、评测榜单与科研审计文档。

---

## 一、全生命周期总览（推荐首读）

| 文档 | 覆盖范围 | 核心内容 |
| :--- | :---: | :--- |
| [**PROJECT_EVOLUTION_v1.0_to_v3.2.1.md**](PROJECT_EVOLUTION_v1.0_to_v3.2.1.md) | **`v1.0 → v3.2.1-mid-vad`** | **全 7 代演进全景总览**：时间线、全代际同口径指标表、逐代问题与解法复盘、十大工程红线与完整开源发布清单 |
| [**根目录 README.md**](../README.md) | 项目主页 | 项目定位、最新 `v3.2.1-mid-vad` 战绩摘要、架构图解、复现与编译指南 |

---

## 二、分代专项技术复盘文档

| 阶段 | 文档路径 | 核心主题 |
| :--- | :--- | :--- |
| **`v1.0 → v2.1`** | [reports/v1_vs_v2_comparison.md](../reports/v1_vs_v2_comparison.md) | 三代轻量基座同台零泄露打假审计（含 `v2.0` 声学过增强退步实录与 `v2.1` 反超证据） |
| **`v2.1` 端侧优化** | [android_edge_optimization_report.md](android_edge_optimization_report.md) | `SM8975` 真机 `500–1000+ ms → 64.3 ms` 提速全链路、16 KB 对齐、文本风控零误报重校准与跨应用守护架构 |
| **`v3.0` 架构筹备** | [v3_handoff_spec.md](v3_handoff_spec.md) / [v3_model_handoff.md](v3_model_handoff.md) / [v3_model_schedule.md](v3_model_schedule.md) | 方案 B 范式升级设计：预训练底座、10 类后期解耦、物理隔离双轨与训练排期 |
| **`v3.0` 数据审计** | [v3_dataset_progress.md](v3_dataset_progress.md) | `v3` 三模态数据集采集、去重与零泄露切分底账 |
| **`v3.1` 全量迭代** | [v31_full_iteration_report.md](v31_full_iteration_report.md) | 零 `ConvInteger` 红线、58 种现代 AI 补盲、UI/海报零误报、前几秒稳帧预热与 `lite/mid/pro` 八档总榜 |
| **`v3.2 → v3.2.1`** | [v32_vision_iteration_report.md](v32_vision_iteration_report.md) | 视觉对称视频域反捷径专项（13 张实拍图 ROI `0/13` 零误报）+ `v3.2.1-mid-vad` 端侧 `Silero VAD v5` 抗 BGM 加固封版 |

---

## 三、核心横向评测榜单与审计数据（`reports/`）

| 报告文件 | 说明 |
| :--- | :--- |
| [reports/v3_five_gen_leaderboard.md](../reports/v3_five_gen_leaderboard.md) | `v1.0 → v3.1` 八档同堂真实场景 Val 横向天梯总榜 |
| [reports/v3_five_gen_leaderboard_blind.md](../reports/v3_five_gen_leaderboard_blind.md) | `v1.0 → v3.1` 八档同堂零样本盲测（Blind Test）总榜 |
| [reports/v32_comparison_board.md](../reports/v32_comparison_board.md) | `v3.1` vs `v3.2` 视觉专项同口径终局对照 + `mm8` 量化风险对照 |
| [reports/v32_data_audit.json](../reports/v32_data_audit.json) | `v3.2` 对称视频帧数据集零泄漏与盲测去重审计 |
| [reports/v33_audio_bgm_audit.json](../reports/v33_audio_bgm_audit.json) | 610 条真实多流派音乐/环境噪声库零泄漏审计与 `Silero VAD v5` 消融基线 |

---

## 四、可视化图表与前期研究归档

- `docs/charts/`：9 组高分辨率（PNG + SVG）性能、消融、延迟与端侧架构配图；
- `docs/project_archive/`：项目立项汇总、专利查新证据库、拍摄清单与早期研究台账；
- [ROADMAP.md](ROADMAP.md)：早期多阶段规划演进路线图。
