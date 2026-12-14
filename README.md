# 银龄慧眼（SilverEye）—— 面向老年群体的全离线多模态短视频 AI 合成鉴伪与风险提示系统

> **最新里程碑 `SilverEye-Base v2.1` + Android 全离线版** · `10.587 M` 参数 · **实测 4 子图 INT8 仅 `10.56 MB`（≤ 15 MB 端侧红线）** · 内置开源中文 **PP-OCRv4 + Paraformer-zh-small ASR** · 三代实证打假审计（[Releases](https://github.com/sunq67102-dotcom/SilverEye/releases)）

![三代底模全维度演进](docs/charts/01_evolution_auc_bars.png)

---

## 一、三代通用底模演进全景（`v1.0 → v2.0 → v2.1`）

我们坚持**严格零泄露同盲测集对比**（复核 `train ∩ blind_test = 0`、`train ∩ calib = 0`、`calib ∩ blind_test = 0`）与**零隐瞒科研审计**（完整保留 `v2.0` 因声学增强过猛导致的退步教训，详见 [reports/v1_vs_v2_comparison.md](reports/v1_vs_v2_comparison.md) 与复测脚本 [scripts/audit_v1_vs_v2.py](scripts/audit_v1_vs_v2.py)）：

| 评测维度 | 核心指标 | `v1.0` 基线 | `v2.0`（声学过增强踩坑） | **`v2.1`（克制增强终版）** | `v2.1` vs `v1.0` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **端侧体量** | 总参数 / 实测 INT8 体积 | 7.204 M / ~7.56 MB | 10.587 M / 10.55 MB | **10.587 M / 10.56 MB** | 稳控 ≤ 15 MB 红线 |
| **视觉盲测** | 独立 ONNX 801 图 AUC（FP32 / INT8） | 0.9247 | 0.9382 / 0.9398 | **0.9382 / 0.9398** | **+1.51%** |
| **视觉融合** | `vision_single → vision_gated` AUC | 0.9221 → 0.9167（负） | 0.9395 → 0.9397 | **0.9395 → 0.9396（正）** | **+2.29%** |
| **未知视觉生成器** | `flux.2-klein-9b` AUC (N=441, INT8) | 0.7691 | 0.8157 / 0.8210 | **0.8157 / 0.8210** | **+5.19%** |
| **声学盲测** | `audio_single → audio_gated` AUC | 0.9031 → 0.9015（负） | 0.8508 → 0.8495（跌） | **0.9056 → 0.9058（正）** | **+0.43%** |
| **双盲未知声码器** | `world + tacohifigan` AUC | 0.7485 | 0.7320（跌） | **0.9130** | **+16.45%** |
| **大样本 N=198 声学** | Clean AUC / **FFmpeg AAC-64k AUC** | 0.8173 / 0.8169 | 0.7392 / 0.7437（跌） | **0.8282 / 0.8346** | **+1.09% / +1.77%** |
| **误报漂移控制** | 盲测全真人 `M3_gated_RR_FPR` | 13.50%（严重漂移） | 2.17% | **1.83%**（严格 ≤ 5%） | **-11.67%** |
| **同等误报公平比** | `FR 视觉 / RF 声学` @ `13.3% RR_FPR` | 51.50% / 63.00% | 77.33% / 63.33% | **78.00% / 72.83%** | **+26.5% / +9.83%** |
| **文本盲测** | 场景 Acc / AI 文案 / 风险 AUC | 95.95 / 97.29 / 94.64% | 96.80 / 98.36 / 95.03% | **96.80 / 98.36 / 95.03%** | **全线提升** |

### 核心可视化实证图表（全自动数据驱动，零手工修图）

| 防误报漂移 & 同起跑线检出对比 | 大样本 N=198 FFmpeg AAC-64k 分来源诊断 |
| :---: | :---: |
| ![防误报与同起跑线检出](docs/charts/02_equal_fpr_tradeoff.png) | ![AAC-64k 分来源诊断](docs/charts/03_audio_source_aac_breakdown.png) |

| Phase 2 融合稳定性 & 温度校准健康度 | 端侧 15 MB 体量红线 & 动态 INT8 量化无损 |
| :---: | :---: |
| ![融合与温度校准诊断](docs/charts/04_fusion_and_calibration.png) | ![端侧体量与 INT8 量化](docs/charts/05_edge_budget_int8.png) |

---

## 二、Android 全离线全链路版（内置 OCR + ASR + 四档性能分级）

完整 Android 工程位于 [`android/`](android/)，所有模型统一运行于**单份 `onnxruntime-android`**（零 `.so` 符号冲突，彻底断网离线运行）：

![Android 全离线全链路架构与四档性能配置](docs/charts/06_android_pipeline_tiers.png)

- **全量内置离线模型**：
  - **`SilverEye-Base v2.1` 四子图 INT8（`10.56 MB`）**：`vision_branch (3.63 MB)` + `audio_branch (4.24 MB)` + `text_branch (2.30 MB)` + `fusion_gate (0.38 MB)`；
  - **开源中文屏幕 OCR（`14.88 MB`）**：`PP-OCRv4 Mobile ONNX`（`det 4.53 MB` + `rec 10.35 MB` + 6623 字词典，画面变化度门控去重触发）；
  - **开源中文语音 ASR（`78.04 MB`）**：`Paraformer-zh-small INT8 ONNX`（纯 Kotlin Kaldi FBank + LFR(7,6) + CMVN，与声学鉴伪解耦）；
- **全权限跨应用守护 & 本地实测台**：
  - 跨应用悬浮胶囊（`SYSTEM_ALERT_WINDOW` + `MediaProjection` + Android 10+ `AudioPlaybackCapture` 内录 / 麦克风兜底）+ 无障碍服务（`AccessibilityService`，感知滑屏切视频自动清除旧结果 + 抓取标题/商品节点文字）；
  - 内置 **类抖音上下滑本机短视频连续播放台（Media3 ExoPlayer）**、**相册/文件全链路精检台** 与 **系统分享接收**；
- **Anthropic 暖纸适老 UI × 顶栏一键双模式切换**：
  - **普通用户模式**：超大高对比字体 + 部位明示（画面 / 配音 / 话术）+ 大白话分场景核实建议 + 一键系统 TTS 语音播报；
  - **开发者模式**：即时展开 6 阶段端到端耗时瀑布（ms）、实时 PSS 内存、电池温度、CPU / NNAPI / 高通 QNN 探针、M1/M2/M3 三线表、OCR/ASR 原文调试窗与 JSON 实验日志导出；
- **四档性能等级配置**：支持 **自动适配（Auto） / 旗舰高性能（骁龙 8 系 4.5 fps） / 均衡流畅档（骁龙 6/7 系 2 fps） / 省电老年档（1 fps 按需 ASR）**，按需平衡首判速度与机身温控。

> 如需直接体验，请前往 [Releases](https://github.com/sunq67102-dotcom/SilverEye/releases) 下载 `v2.1-base-android` 附带的离线 APK；如需从源码自行编译，先运行 `python scripts/prepare_android_assets.py` 一键拉齐 OCR/ASR 权重与 INT8 量化，再在 `android/` 下执行 Gradle `:app:assembleDebug` 即可。

---

## 三、仓库结构全景

```text
SilverEye/
├── README.md                              # 项目总览、三代性能演进图谱与快速上手
├── android/                               # Android 全离线 App（Kotlin + Compose + ExoPlayer + 统一 ORT + 无障碍/悬浮窗）
├── docs/
│   ├── charts/                            # 6 组三代演进与端侧架构科研图表（PNG 240DPI + 矢量 SVG）
│   ├── ROADMAP.md                         # 通用底模演进路线 & 五大候选研究方向全景（A-E 严格中立）
│   └── project_archive/                   # 完整项目阶段资料包（汇总/研究台账/五方向图解/查新证据库/申报依据）
├── src/silvereye/
│   ├── model.py                           # SilverEyeBase v2.1 (10.59M)：ConvNeXt-Atto+多尺度NPR / LiteSpecResNet-V2 / 2L-Text / 有界残差Fusion
│   ├── augmentations.py                   # 国产短视频画面退化 + 原生高清裁切 + GPU 批量抗 AAC 声学前端 + SpecAugment
│   ├── dataset.py                         # 四模态 Dataset + ASR 口语噪声增强 + 确定性中文字符哈希分词器
│   ├── monitor.py & dashboard.html        # 6006 实时监控服务（Anthropic 暖纸刊物风 + 公网隧道）
│   ├── inference.py & demo_ui.html        # 纯 ONNXRuntime 本地推理引擎（整图+高清局部双视角 + 红线/观察线分级）
│   └── env_config.py                      # Windows / Linux 自适应路径与 .cache 隔离（自动镜像）
├── scripts/
│   ├── 00~05_prepare_*.py                 # 全模态零泄露清洗、多声码器均衡与反捷径体检管线
│   ├── train_silvereye_base.py            # 三阶段训练引擎（原子断点续训 + 增量分支热加载 + 双线校准 + ONNX 校验）
│   ├── audit_v1_vs_v2.py                  # 独立打假审计脚本（同台 ONNX 复测 + Equal-FPR + N=198 AAC-64k 分来源拆解）
│   ├── prepare_android_assets.py          # 一键 INT8 量化 + 下载 PP-OCRv4 & Paraformer-zh-small 填入 Android assets
│   ├── generate_release_charts.py         # 全自动读取实测 JSON 生成 6 组刊物风图表
│   └── run_local_demo.py                  # 本地实时 AI 短视频/图片/音频/网页录屏鉴伪台（端口 7860）
├── checkpoints/
│   ├── silvereye_base_final.pt            # SilverEye-Base v2.1 完整最终权重
│   ├── onnx_export/                       # 4 个 FP32 ONNX 子图（40.51 MB，误差 ≤ 3.22e-6）
│   └── onnx_export_int8/                  # 4 个动态 INT8 ONNX 子图（实测合计仅 10.56 MB！）
└── reports/
    ├── v1_vs_v2_comparison.md             # v1.0 → v2.0 → v2.1 完整打假审计对比报告
    ├── v1_train_summary.json / v2.0_train_summary.json / full_train_summary.json
    ├── data_audit_report.md               # 全模态零泄露与反捷径体检报告（PASS）
    └── silvereye_base_cached_features.npz # 离线特征与 logits 缓存（供 CPU 0 算力消融）
```

---

## 四、快速上手（电脑实时检测台 & 从零复现）

### 1. 启动电脑本地实时鉴伪检测台（加载 `SilverEye-Base v2.1`）
```bash
pip install -r requirements.txt
python scripts/run_local_demo.py --host 127.0.0.1 --port 7860
```
打开 `http://127.0.0.1:7860` 即可拖入任意短视频/图片/音频、按 `Win+Shift+S` 后 `Ctrl+V` 粘贴截图秒测，或一键录制 4 秒网页音画检测。

### 2. 复现训练与独立打假审计
```bash
# 全量训练 v2.1（支持断点续训与 6006 实时面板）
python scripts/train_silvereye_base.py --data-root . --resume --vision-backbone convnext_atto --vision-pretrained

# 独立复测与三代图表生成
python scripts/audit_v1_vs_v2.py
python scripts/generate_release_charts.py
```

---

## 五、开源数据许可与合规声明

本项目严格遵守所有上游开源数据集与开源模型（`PP-OCRv4` Apache-2.0、`Paraformer` / `sherpa-onnx` Apache-2.0、`ONNX Runtime` MIT）许可协议，**仓库中不包含任何原始或切片后的第三方音视频/图像数据集文件**。完整许可清单及协议原文归档于 [00_manifests/license_registry.csv](00_manifests/license_registry.csv) 与 [00_manifests/licenses/](00_manifests/licenses/)。
