# 静鉴 · SilentLens 工作区文档总索引（`v1.0` → `v3.5.0-silentlens`）

> 项目已正式升级并更名为 **静鉴 · SilentLens**（面向听障与全年龄静音场景的端侧全离线多模态 AI 鉴伪与感官代偿系统；历史底座 `SilverEye` 归档文档完整保留以供科研溯源）。

---

## 一、核心必读文档（推荐首读）

| 文档 | 覆盖范围 | 核心内容 |
| :--- | :---: | :--- |
| [**根目录 AGENTS.md**](../AGENTS.md) | **最新官方定位与协作铁律** | 给所有开发者与 AI Agent 的最高交接手册：最新“去过度老年化”普适定位、四模态 `v3.5` 资产清单、工程红线与构建命令 |
| [**根目录 README.md**](../README.md) | **项目主页 (`v3.5.0-silentlens`)** | 项目定位、双模型 `v3.5` 实测战报、感官代偿交互与一键复现/安装指南 |
| [**ACCESSIBILITY_SENSORY_COMPENSATION_SPEC.md**](ACCESSIBILITY_SENSORY_COMPENSATION_SPEC.md) | **感官代偿与交互规范** | 无声/听障场景感官代偿映射矩阵、两段式悬浮胶囊、50%–100% 无级语义震动与轻手帐荧光笔视觉标注规范 |
| [**PROJECT_EVOLUTION_v1.0_to_v3.2.1.md**](PROJECT_EVOLUTION_v1.0_to_v3.2.1.md) | `v1.0 → v3.2.1-mid-vad` | 历史七代演进全景复盘、同口径横向评测与工程踩坑档案 |

---

## 二、`v3.5` 最新模型与端侧验收报告（`reports/`）

| 报告文件 | 说明 |
| :--- | :--- |
| [reports/v35_all_models_gate_audit.json](../reports/v35_all_models_gate_audit.json) | `v3.5` 全四模态端侧 ONNX 递归零 `ConvInteger` 终审门禁与体积/校验和总表 |
| [reports/v35_text_vs_v34_onnx_audit.json](../reports/v35_text_vs_v34_onnx_audit.json) | 文本 `v3.5` 端侧 INT8 ONNX 同口径压测（抗无标点/错字 ASR + 95.3% AI 荧光笔圈词实测） |
| [reports/v35_vision_vs_v34_onnx_audit.json](../reports/v35_vision_vs_v34_onnx_audit.json) | 视觉 `v3.5-mid` 端侧 FP16 ONNX 真机 10 截屏对比（后期检出 `0/10 → 9/10` + 16×16 热力图实测） |
| [reports/v35_text_data_audit.json](../reports/v35_text_data_audit.json) / [reports/v35_vision_data_audit.json](../reports/v35_vision_data_audit.json) | `v3.5` 文本（43,633 条）与视觉（19,447 张）数据集零泄露硬门禁审计底账 |

---

## 三、历史分代技术复盘与基线档案（`v1.0 → v3.2.1`）

| 阶段 | 文档路径 | 核心主题 |
| :--- | :--- | :--- |
| **`v1.0 → v2.1`** | [reports/v1_vs_v2_comparison.md](../reports/v1_vs_v2_comparison.md) | 轻量基座同台零泄露对比审计 |
| **`v2.1` 端侧优化** | [android_edge_optimization_report.md](android_edge_optimization_report.md) | 移动端推理提速、16 KB 对齐与跨应用守护架构 |
| **`v3.0` 架构与数据** | [v3_handoff_spec.md](v3_handoff_spec.md) / [v3_model_handoff.md](v3_model_handoff.md) / [v3_dataset_progress.md](v3_dataset_progress.md) | 预训练三模态底座、10 类后期解耦与物理隔离双轨设计 |
| **`v3.1` 全量迭代** | [v31_full_iteration_report.md](v31_full_iteration_report.md) | 零 `ConvInteger` 红线、58 种现代 AI 补盲、UI 零误报与三档总榜 |
| **`v3.2 → v3.2.1`** | [v32_vision_iteration_report.md](v32_vision_iteration_report.md) | 视频域反捷径专项与端侧 `Silero VAD v5` 抗 BGM 加固 |
| **演进路线** | [ROADMAP.md](ROADMAP.md) | 静鉴（SilentLens）持续演进方向与开放课题 |
