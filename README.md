# 银龄慧眼（SilverEye）—— 面向老年群体的全离线多模态短视频 AI 合成鉴伪与风险提示系统

<p align="center">
  <strong>全离线端侧多模态 AI 合成鉴伪底模（最新封版 <code>v3.2.1-mid-vad</code> / 历史轻量基线 <code>v2.1</code>） × 开源 OCR/ASR/Silero VAD 全链路 Android 实时守护系统</strong>
</p>

<p align="center">
  <img alt="Latest Release" src="https://img.shields.io/badge/Latest_Release-v3.2.1--mid--vad-2563EB?style=flat-square" />
  <img alt="Vision Realshot" src="https://img.shields.io/badge/13_Real_ShortVideo_ROI_FPR-0%2F13_(0%25)-3E7B5E?style=flat-square" />
  <img alt="Audio BGM Guard" src="https://img.shields.io/badge/Real_Noise_/_BGM_FPR-0.0%25_/_4.2%25-3E7B5E?style=flat-square" />
  <img alt="Blind Vision" src="https://img.shields.io/badge/v3.2--mid_Blind_AUC-0.7445_(FPR_0.5%25)-3E5C76?style=flat-square" />
  <img alt="Android 15/16" src="https://img.shields.io/badge/Android-16KB_Page_Aligned-6D5A87?style=flat-square" />
  <img alt="Privacy" src="https://img.shields.io/badge/Inference-100%25_Offline_On--Device-141413?style=flat-square" />
</p>

> **最新正式版 [`v3.2.1-mid-vad`](https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.2.1-mid-vad) 里程碑摘要**（详载 [docs/v32_vision_iteration_report.md](docs/v32_vision_iteration_report.md) 与 [reports/v32_comparison_board.md](reports/v32_comparison_board.md)）：
> - **视觉 `v3.2-mid`（`DINOv2-Small FP16`, `41.79 MB`）**：消除 `v3.1` 视频帧单类捷径，13 张真实小红书/抖音短视频 ROI 误报从 **`9/13 (69%)` 清零至 `0/13 (0%)`**，`Blind Test (Tiny-GenImage)` AUC 跃升至 **`0.7445`（`FPR 0.5%`）**，单视频单主框优化显著压降推理耗时；
> - **声学 `v3.1-mid`（`WavLM-6L MM8`, `76.60 MB`）+ `Silero VAD v5`（`2.14 MB`）**：端侧全子图零 `ConvInteger` 工业级人声门控与句间 BGM 空档剥离，未见真实环境音效误报从 **`87.5% → 0.0%`**，未见真实多流派音乐误报从 **`58.3% → 4.2%`**；
> - **文本 `v3.1`（`MiniRBT-h256 INT8`, `25.98 MB`）**：架构级物理隔离双轨决策（音画真伪轨与涉老话术风险轨零串扰），21,128 词零碰撞 WordPiece + 7 类涉老骗局细分。

> **项目核心定位**：针对短视频平台中日益泛滥的“AI 换脸假医生 / AI 克隆配音带货 / 虚假健康养生与金融理财诈骗”，**银龄慧眼（SilverEye）** 构建了一套**完全在手机本地断网运行、严格保护隐私、可实时跨应用守护**的多模态 AI 合成鉴伪与适老化风险提示系统。项目贯通 **零泄露多模态数据集构建 → 多代通用底模演进与独立打假审计 → 端侧量化与执行后端深度调优 → 跨应用实时守护工程落地** 完整闭环（预编译离线签名 Release APK 见 [Releases](https://github.com/sunq67102-dotcom/SilverEye/releases)）。

![三代底模全维度演进](docs/charts/01_evolution_auc_bars.png)

---

## 目录导航

1. [核心设计哲学与技术亮点](#一核心设计哲学与技术亮点)
2. [模型架构与物理隔离机制（SilverEye-Base v2.1）](#二模型架构与物理隔离机制silvereye-base-v21)
3. [三代通用底模演进与独立打假审计（v1.0 → v2.0 → v2.1）](#三三代通用底模演进与独立打假审计v10--v20--v21)
4. [文本风控头域偏移诊断与零误报重校准](#四文本风控头域偏移诊断与零误报重校准)
5. [Android 全离线端侧优化：SM8975 真机 `500–1000+ ms → 64.3 ms`](#五android-全离线端侧优化sm8975-真机-5001000-ms--643-ms)
6. [跨应用实时守护三大原创工程机制（防横跳 · DOM 多元素加权 · 穿透红框）](#六跨应用实时守护三大原创工程机制防横跳--dom-多元素加权--穿透红框)
7. [四档端侧性能分级与全量内置模型资产清单](#七四档端侧性能分级与全量内置模型资产清单)
8. [代码仓库全景结构](#八代码仓库全景结构)
9. [完整复现指南（PC 实时台 / 训练与审计 / Android 构建与真机压测）](#九完整复现指南pc-实时台--训练与审计--android-构建与真机压测)
10. [研究路线与开源数据合规声明](#十研究路线与开源数据合规声明)

---

## 一、核心设计哲学与技术亮点

| 维度 | 核心设计准则 | 实测量化达成指标 |
| :--- | :--- | :--- |
| **隐私与离线红线** | 100% 端侧本地推理，绝不上传用户屏幕画面、音频或浏览记录 | 全部模型统一运行于单份 `onnxruntime-android:1.22.0`（支持 Android 15/16 **16 KB 页面对齐**零警告） |
| **端侧轻量化红线** | 核心四模态底模动态 INT8 总体积严格控制在 `≤ 15 MB` | `10.587 M` 参数，4 子图 INT8 实测仅 **`10.56 MB`** |
| **任务物理隔离** | 文本/场景/话术分支与音画 AI 鉴伪分支物理隔离：话术与场景**只调整核实建议，严禁反向污染或抬高音画 AI 合成概率** | 融合层 `3×3` 注意力偏置 `iso_bias` 数学阻断文本流向音画；端侧后处理严格隔离永不越界抬级 |
| **反捷径与科研诚信** | 严格分源/分组零泄露切分（`train ∩ blind_test = 0`），反分辨率/码率/字长捷径体检，完整公开踩坑与复测脚本 | 盲测全真人误报率 `RR_FPR` 从 `13.50%` 压至 **`1.83%`**；未知声码器 AUC 达 **`0.9130 (+16.45%)`** |
| **端侧实时无感体验** | 面向旗舰与中低端手机的分级调度、快慢双通道并发解耦、迟滞防抖与 DOM 级精细鉴伪 | 骁龙 8 Elite (`SM8975`) 快通道闭环 **`64.3 ms`**；正常中文语料文本误报率 **`0.00% (@0.80)`** |

---

## 二、模型架构与物理隔离机制（`SilverEye-Base v2.1`）

`SilverEyeBase`（源码见 [src/silvereye/model.py](src/silvereye/model.py)）采用**四子图解耦 + 质量门控融合**架构，支持任意缺失模态的**零计算真跳过**（例如纯图片跳过声学与 ASR、无有效人声 `<0.8s` 跳过声学与 ASR）：

```text
┌─────────────────────────────┐   ┌─────────────────────────────┐   ┌─────────────────────────────────┐
│ VisionEncoder (3.547M)      │   │ AudioEncoder (4.338M)       │   │ LiteTextSceneEncoder (2.366M)   │
│ • ConvNeXt-Atto 视觉骨干    │   │ • 多尺度时间/频带卷积茎     │   │ • 确定性 MD5 字符哈希分词器     │
│ • 2×2 / 4×4 多尺度 NPR 分支 │   │ • 4 阶段双 SE 残差块        │   │   (8192 词表，零外部词表依赖)   │
│ • 5 维视觉质量门控 q_v      │   │ • 5 维声学质量门控 q_a      │   │ • 2 层共享中文 Transformer      │
│ • 整图 + 原生高清裁切双视角 │   │ • 80d Slaney Log-Mel+Δ+ΔΔ   │   │ • 3 头：5类场景 / AI文案 / 风险 │
└──────────────┬──────────────┘   └──────────────┬──────────────┘   └────────────────┬────────────────┘
               │ (f_v, logit_v, avail_v)         │ (f_a, logit_a, avail_a)           │ (物理隔离：iso_bias = -1e4)
               └──────────────┬──────────────────┘                                   │ 仅用于场景化核实建议，
                              ▼                                                      │ 绝不流向音画鉴伪头！
            ┌─────────────────────────────────────────────┐                          │
            │ QualityGatedAVFusion (0.335M)               │◄─────────────────────────┘
            │ • 1 层任务隔离注意力（3×3 iso_bias 掩码）   │
            │ • 零初始化有界 tanh 残差修正 (|delta|≤0.65) │
            │ • 单样本级缺失模态真屏蔽 + 双线温度校准     │
            └─────────────────────┬───────────────────────┘
                                  ▼
              音画分路红线 / 观察线判定 + M1/M2/M3 对照 + 适老化大白话建议与 TTS 语音播报
```

- **视觉抗短视频二次压缩退化**：引入多尺度 `2×2` / `4×4` 局部邻域像素关系（`NPRLiteBranch`），配合国产短视频退化增强（随机缩放、二次 JPEG、轻度模糊）与**整图 + 原生中心高清裁切双视角推理**，避免高分辨率图像缩放至 `224×224` 时丢失 AI 生成微纹理。
- **声学抗 `AAC-64k` 有损压缩与 BGM 混音**：前端内置 VAD 静音裁剪（`< 0.8 s` 真跳过）、`-20 dBFS` RMS 响度归一、GPU 批量频带滚降/压缩模拟与免版权 MUSAN BGM 混音增强，同时精确控制增强强度避免破坏高频声码器伪影线索。
- **有界残差质量门控融合（根治 Phase 2 过拟合负优化）**：`QualityGatedAVFusion` 采用 1 层 192 维轻量注意力 + 训练期特征 Dropout (`0.35`) 与 Logit 高斯抖动，最终修正头零初始化并施加 `0.65 * tanh(·)` 严界，确保融合起点严格不劣于单路最优分数。

---

## 三、三代通用底模演进与独立打假审计（`v1.0 → v2.0 → v2.1`）

为确保评估 100% 客观可信，项目编写了独立复测脚本 [scripts/audit_v1_vs_v2.py](scripts/audit_v1_vs_v2.py)，在同一盲测集上对三代导出 ONNX 模型做同台零泄露复测（详载于 [reports/v1_vs_v2_comparison.md](reports/v1_vs_v2_comparison.md)）。我们完整保留了 `v2.0` 因声学 8 重增强过猛导致 AUC 下滑的负向实验记录，以及 `v2.1` 回调克制增强档后的全面反超：

| 评测维度 | 核心指标 | `v1.0` 基线 | `v2.0`（声学过增强退步） | **`v2.1`（克制增强终版）** | `v2.1` vs `v1.0` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **端侧体量** | 总参数 / 实测 INT8 体积 | 7.204 M / ~7.56 MB | 10.587 M / 10.55 MB | **10.587 M / 10.56 MB** | 稳控 ≤ 15 MB 红线 |
| **零泄露体检** | `train ∩ blind_test` / `calib ∩ blind_test` | 0 / 0 | 0 / 0 | **0 / 0（PASS）** | 严格分源/分组隔离 |
| **视觉盲测** | 独立 ONNX 801 图 AUC（FP32 / INT8） | 0.9247 | 0.9382 / 0.9398 | **0.9382 / 0.9398** | **+1.51%** |
| **视觉融合增益** | `vision_single → vision_gated` AUC | 0.9221 → 0.9167 *(负)* | 0.9395 → 0.9397 | **0.9395 → 0.9396 *(正)*** | 消除 Phase 2 负优化 |
| **未知视觉生成器** | `flux.2-klein-9b` AUC (`N = 441`, INT8) | 0.7691 | 0.8157 / 0.8210 | **0.8157 / 0.8210** | **+5.19%** |
| **声学盲测** | `audio_single → audio_gated` AUC | 0.9031 → 0.9015 *(负)* | 0.8508 → 0.8495 *(跌)* | **0.9056 → 0.9058 *(正)*** | 全面反超且双路正增益 |
| **双盲未知声码器** | `world + tacohifigan` AUC | 0.7485 | 0.7320 *(跌)* | **0.9130** | **+16.45%** |
| **真实压缩复测** | 大样本 `N = 198` Clean / **FFmpeg `AAC-64k`** | 0.8173 / 0.8169 | 0.7392 / 0.7437 *(跌)* | **0.8282 / 0.8346** | **+1.09% / +1.77%** |
| **真人误报漂移** | 盲测全真人 `M3_gated_RR_FPR` | 13.50% *(严重漂移)* | 2.17% | **1.83%** *(严控 ≤ 5%)* | **-11.67%** |
| **同误报公平比** | `FR 视觉 / RF 声学` @ `13.3% RR_FPR` | 51.50% / 63.00% | 77.33% / 63.33% | **78.00% / 72.83%** | **+26.50% / +9.83%** |
| **严苛误报检出** | `FR 视觉 / RF 声学` @ `4.83% RR_FPR` | — | — | **70.33% / 62.67%** | 严控打扰下高检出 |
| **文本盲测** | 场景 Acc / AI 文案 / 风险 AUC | 95.95 / 97.29 / 94.64% | 96.80 / 98.36 / 95.03% | **96.80 / 98.36 / 95.03%** | 全线提升 |

| 防误报漂移 & 同起跑线检出对比 | 大样本 `N = 198` FFmpeg `AAC-64k` 分来源诊断 |
| :---: | :---: |
| ![防误报与同起跑线检出](docs/charts/02_equal_fpr_tradeoff.png) | ![AAC-64k 分来源诊断](docs/charts/03_audio_source_aac_breakdown.png) |

| Phase 2 融合稳定性 & 温度校准健康度 | 端侧 15 MB 体量红线 & 动态 INT8 量化无损 |
| :---: | :---: |
| ![融合与温度校准诊断](docs/charts/04_fusion_and_calibration.png) | ![端侧体量与 INT8 量化](docs/charts/05_edge_budget_int8.png) |

---

## 四、文本风控头域偏移诊断与零误报重校准

在真机跨应用实测阶段，我们暴露出一个极具代表性的现实域偏移问题：初期 `text_branch.onnx` 在常规短视频与新闻信息流上产生了极高的“文案风险误报”。经全量盲测审计定位，根本原因由三重因素叠加构成：
1. **正常中文语料掩码导致的分布缺失**：早期去字长捷径阶段将 `THUCNews` / `HC3-Chinese` / `ChnSentiCorp` / `Chinese-Medical-Dialogue` 的 `risk_label` 全部设为 `-1`，导致 `risk_head` 仅在垃圾短信与日常微信闲聊上训练，将正常新闻、百科科普与带货文案普遍误判为垃圾营销（`THUCNews` 误报率高达 **`67.10%`**）；
2. **无障碍抓取 UI 按钮污染**：短视频 App 界面的 `点赞 / 评论 / 收藏 / 转发 / 关注 / 商城 / 推荐` 按钮文字串单独送入旧模型即可触发 `riskProb = 0.779`；
3. **端侧后处理越界抬级**：旧版 `fuseAndAdvise` 允许文案风险将音画 `LOW` 抬升至 `MEDIUM`，违背任务物理隔离原则。

**解决路径**（脚本 [scripts/recalibrate_text_risk.py](scripts/recalibrate_text_risk.py)，详细报告见 [docs/android_edge_optimization_report.md](docs/android_edge_optimization_report.md)）：
- 仅在 `split == 'train'` 上将正常新闻/百科/医疗/网评按 `16–135` 字等长随机截断（严防字长捷径）纳入 `risk_label = 0`，同时对高质量涉老反诈语料 `Elder-Fraud-QA (train)` 14× 上采样，保持 `vision/audio/fusion` 权重 100% 比特不变；
- 端侧在无障碍层跳过按钮与导航控件、在引擎层彻底移除 `LOW → MEDIUM` 越界抬级、建立高置信双门槛（`charLen ≥ 15` 且 `pRisk ≥ 0.85`）与细分场景建议置信度门控（`sceneConf ≥ 0.65`）。

![文本风控去误报重校准效果](docs/charts/08_text_risk_recalibration_fpr.png)

| 全量零泄露盲测集 / 现实样例 | 修复前 (`@0.55` / `@0.80`) | **重校准后 (`@0.55` / `@0.80`)** | 改善效果 |
| :--- | :---: | :---: | :--- |
| **`THUCNews` 正常新闻** (`n = 1,225`) | `67.10%` / `38.94%` | **`0.24%` / `0.00%`** | 彻底消除正经新闻误报 |
| **`HC3-Chinese` 正常问答** (`n = 732`) | `24.86%` / `13.80%` | **`0.14%` / `0.00%`** | 科普问答零误报 |
| **`ChnSentiCorp` 正常网评** (`n = 197`) | `20.30%` / `12.69%` | **`0.00%` / `0.00%`** | 正常商品评论零误报 |
| **`Chinese-Medical-Dialogue` 正常医疗** (`n = 329`) | `1.22%` / `0.00%` | **`0.00%` / `0.00%`** | 正规医学科普零误报 |
| **抖音 UI 按钮文字串** (`关注/点赞/商城…`) | `riskProb = 0.779` | **`riskProb = 0.002`** + 无障碍过滤 | UI 噪音误报彻底归零 |
| **真实高危金融/领奖诈骗**（股票 VIP / 中奖手续费） | `0.943` / `0.758` | **`0.999` / `0.995`** | 真实涉诈精准高分命中 |

---

## 五、Android 全离线端侧优化：SM8975 真机 `500–1000+ ms → 64.3 ms`

在直连的高通骁龙 8 Elite 旗舰真机（`M154FF / SM8975`，`2×5.01 GHz + 3×4.03 GHz + 3×3.74 GHz`）上，我们通过内置微基准测试框架 [DeviceBenchmarkRunner.kt](android/app/src/main/java/com/silvereye/app/engine/DeviceBenchmarkRunner.kt) 对全链路执行毫秒级剖析，定位并攻克了四大端侧性能瓶颈：

![SM8975 真机端侧延迟剖析与后端矩阵](docs/charts/07_android_sm8975_latency_breakdown.png)

1. **根治异构多核 `CPU-4T` 自旋锁雪崩（`2150.1 ms → 15.5 ms`，加速 `138.7×`）**：实测发现 `vision_branch`（动态 `ConvInteger`）在三丛集 CPU 上开 `4T` 默认自旋锁（`allow_spinning=1`）会触发严重跨核同步踩踏；将其切至 **`XNNPACK-2T` + 零自旋**，其余 5 个子模型锁 **`CPU-2T` 零自旋**（吃满双 `5.01 GHz` 超大核），同时实测证实动态量化模型走 `NNAPI` 因频繁回退拷贝反而慢 3–5×。
2. **消除纯 Kotlin 预处理热点（提速 `4× ~ 16×`）**：
   - [VisionQuality.kt](android/app/src/main/java/com/silvereye/app/engine/VisionQuality.kt)：修复每帧重复调用质量计算的 Bug，合并 `prepareVisionInput` 单次缩图同步产出 `q_v` 与 NCHW 张量 + 256 阶归一化 LUT 查表；
   - [SignalDsp.kt](android/app/src/main/java/com/silvereye/app/engine/SignalDsp.kt)：将 `80×257` 稠密 Mel 滤波器（94% 为零元素）压缩为非零区间稀疏表（数学 100% 比特一致）+ 512 点 FFT 位反转与旋转因子预计算查表，3 秒 `Paraformer-ASR` 全链路耗时从 `101.5 ms` 降至 **`25.8 ms`**。
3. **快慢双通道彻底解耦 + 独立后台 3 秒环形音频缓冲**：
   - [FloatingGuardService.kt](android/app/src/main/java/com/silvereye/app/service/FloatingGuardService.kt) 将同步 `2.4s` 录音阻塞改造为独立 IO 协程持续写入 3 秒环形缓冲区，主循环 **0 ms 零等待取音**；
   - [FullPipelineCoordinator.kt](android/app/src/main/java/com/silvereye/app/engine/FullPipelineCoordinator.kt) 将高频主鉴伪快通道（`Vision + Audio + Text + Fusion`，实测均值 **`64.3 ms`**）与低频外挂语义慢通道（`PP-OCRv4 40.1 ms`、`Paraformer-ASR 25.8 ms`，独立协程异步并发）彻底解耦，外挂模型对主鉴伪延迟 **0 阻塞**。

---

## 六、跨应用实时守护三大原创工程机制（防横跳 · DOM 多元素加权 · 穿透红框）

![端侧跨应用实时守护核心架构与 DOM 多元素加权](docs/charts/09_android_live_architecture_and_dom_roi.png)

1. **施密特双阈值迟滞状态机 + 5 维交互瞬清（[LiveTemporalSmoother.kt](android/app/src/main/java/com/silvereye/app/engine/LiveTemporalSmoother.kt)）**：
   - **5 帧中位数 + EMA(`α=0.32`) 滤波**剔除镜头转场单帧毛刺；
   - **双阈值迟滞保护带（`±0.08`）+ 连续帧确认**（升档连续 `≥ 2` 帧、降档连续 `≥ 4` 帧跌破下限），彻底解决“建议核实 ↔ 疑似 AI”反复横跳；
   - **5 维交互瞬清**：通过无障碍服务监听目标 App 的**点击（`TYPE_VIEW_CLICKED`）、滑动（`TYPE_VIEW_SCROLLED`）、切页（`TYPE_WINDOW_STATE_CHANGED`）、正文汉字 Jaccard `< 0.45` 变更、画面切变 `> 0.20`**（排除自身悬浮窗操作），任一触发瞬间清空防抖状态与音频缓存重新采样。
2. **无障碍 DOM 多元素精细拆解 + 显著度加权峰值融合**：
   - 解决小红书图文帖、朋友圈九宫格、公众号文章等“白底嵌图”页面整屏 UI 稀释待检图像微纹理的问题（实测同一 AI 帖子整屏直测仅 `p = 0.605` 漏检，DOM ROI 自动裁边后跃升至 **`p = 0.866`**，与全屏大图 `0.892` 高度吻合）；
   - [SilverEyeAccessibilityService.kt](android/app/src/main/java/com/silvereye/app/service/SilverEyeAccessibilityService.kt) 基于真实全屏物理分辨率提取全部可见媒体控件，滤除小头像与图标并做 NMS（`IoU > 0.68`）嵌套去重，精选 Top 2–4 个独立元素逐一去白边+微内缩 `2.5%`（防圆角与外缘红框自激干扰）精检，再按显著度加权峰值公式聚合：
     $$w_i \propto \mathrm{Area}_i \times \mathrm{CenterWeight}_i \times \max(0.25, \mathrm{Avail}_i), \quad L_{\mathrm{page}} = 0.45 \sum_i w_i l_i + 0.55 \max\!\left(\sum_i w_i l_i,\; L_{\max,\mathrm{sig}}\right)$$
3. **开发者模式全屏透明穿透红框标注层（[DevElementOverlayView.kt](android/app/src/main/java/com/silvereye/app/service/DevElementOverlayView.kt)）**：
   - 开发者模式下直接在屏幕真实物理坐标系下为每个被检元素绘制**高危朱红框（带四角瞄准角标 + 淡红遮罩）/ 观察橙框 / 正常绿细框**及独立概率角标（如 `#1 图片 AI高危 87% · 41%屏`），采用 `FLAG_NOT_TOUCHABLE` 100% 触摸穿透不阻断任何手势，切回普通用户模式或交互重置时瞬间自动隐藏清零。

---

## 七、四档端侧性能分级与全量内置模型资产清单

![Android 全离线全链路架构与四档性能配置](docs/charts/06_android_pipeline_tiers.png)

### 7.1 全量内置离线模型（统一 `onnxruntime-android:1.22.0`，零 `.so` 冲突，16 KB 对齐）
| 模块 | 模型文件 | 精度 | 端侧体积 | 核心职责 |
| :--- | :--- | :---: | :---: | :--- |
| **视觉鉴伪** | `models/silvereye/vision_branch.onnx` | 动态 INT8 | `3.63 MB` | `ConvNeXt-Atto + Multi-Scale NPR + q_v`（XNNPACK-2T `15.5 ms`） |
| **声学鉴伪** | `models/silvereye/audio_branch.onnx` | 动态 INT8 | `4.24 MB` | `LiteSpecResNet-V2 + q_a` 抗 AAC-64k（CPU-2T `9.4 ms`） |
| **文本与场景** | `models/silvereye/text_branch.onnx` | 动态 INT8 | `2.30 MB` | 5 类场景 + AI 文案 + 去误报重校准风险头（CPU-2T `2.9 ms`） |
| **质量门控融合** | `models/silvereye/fusion_gate.onnx` | 动态 INT8 | `0.38 MB` | 任务物理隔离有界残差融合（CPU-2T `0.1 ms`） |
| **开源屏幕 OCR** | `PP-OCRv4 Mobile (det + rec)` | FP32 | `14.88 MB` | 6623 汉字字幕/标题识别（448px 后台异步 `40.1 ms`） |
| **开源语音 ASR** | `Paraformer-zh-small` | INT8 | `78.04 MB` | 离线中文口播转写（稀疏 Kaldi FBank + LFR，3s 全程 `25.8 ms`） |

### 7.2 四档硬件性能分级（[PerformanceTier.kt](android/app/src/main/java/com/silvereye/app/config/PerformanceTier.kt)）
- **自动适配（`AUTO`）**：按本机 SoC 型号、CPU 核数与总内存自动映射最优档位；
- **旗舰高性能（`FLAGSHIP`，骁龙 8 系 / 天玑 9300+）**：`4.5 fps` 采样、最多同时精检 `4` 个 DOM 元素、全开双视角与实时异步 OCR/ASR；
- **均衡流畅档（`BALANCED`，骁龙 6/7 系中端机）**：`2.0 fps` 采样、最多 `3` 个 DOM 元素、按需双视角与 2.4s 去重 OCR；
- **省电老年档（`ECO`，入门机 / 老年机）**：`1.0 fps` 采样、最多 `2` 个 DOM 元素、优先无障碍文字少跑 OCR、按需触发 ASR，兼顾长时控温。

---

## 八、代码仓库全景结构

```text
SilverEye/
├── README.md                                  # 项目完整技术文档、实测指标总表与复现指南
├── android/                                   # Android 全离线全链路 App（Kotlin + Compose + Media3 + ORT 1.22）
│   └── app/src/main/java/com/silvereye/app/
│       ├── config/                            # PerformanceTier 四档性能配置 & AppSettings 双模式仓库
│       ├── model/                             # DetectionModels（含 MediaElementBox / PageElementScore）
│       ├── engine/
│       │   ├── SilverEyeOrtEngine.kt          # XNNPACK-2T/CPU-2T 混编引擎 + DOM 多元素加权峰值 + 物理隔离融合
│       │   ├── VisionQuality.kt               # 单遍 224 LUT 预处理 + DOM/投影 ROI 自动裁边 + 2.5% 防自激内缩
│       │   ├── SignalDsp.kt                   # 稀疏 Mel 滤波器 + 预计算 512 点 FFT + VAD + Kaldi LFR 前端
│       │   ├── PaddleOcrEngine.kt             # PP-OCRv4 Mobile ONNX 448px + LUT 端侧中文 OCR
│       │   ├── ParaformerAsrEngine.kt         # Paraformer-zh-small INT8 ONNX 离线中文口播转写
│       │   ├── LiveTemporalSmoother.kt        # 5 帧中位数 + EMA + 施密特双阈值迟滞状态机
│       │   ├── FullPipelineCoordinator.kt     # 快慢双通道并发协调引擎 + 本地音视频/图文全链路精检
│       │   └── DeviceBenchmarkRunner.kt       # 真机 ADB 广播触发毫秒微基准压测器
│       ├── service/
│       │   ├── SilverEyeAccessibilityService.kt # DOM 多元素提取去重 + UI 噪音清洗 + 5 维交互瞬清信号
│       │   ├── DevElementOverlayView.kt       # 开发者模式全屏 100% 触摸穿透红框标注层
│       │   └── FloatingGuardService.kt        # 跨应用悬浮胶囊 + 后台 3s 环形音频缓冲 + 适老弹窗/TTS
│       └── ui/                                # Anthropic 暖宣纸适老主题 & 四大功能页（守护/连播/精检/配置）
├── docs/
│   ├── charts/                                # 9 组科研出版物级图表（240 DPI PNG + 矢量 SVG）
│   ├── android_edge_optimization_report.md    # 端侧 SM8975 延迟剖析、文本去误报与实时守护深度技术报告
│   ├── ROADMAP.md                             # 通用底模演进路线 & 五大候选研究方向（A–E 严格中立）
│   └── project_archive/                       # 完整前期阶段资料归档
├── src/silvereye/
│   ├── model.py                               # SilverEyeBase v2.1 完整 PyTorch 架构定义（10.587M）
│   ├── augmentations.py                       # 短视频画面退化 + 原生高清裁切 + GPU 抗 AAC 声学前端
│   ├── dataset.py                             # 四模态 Dataset + ASR 口语噪声模拟 + MD5 确定性分词器
│   ├── inference.py & demo_ui.html            # PC 端纯 ONNXRuntime 实时检测引擎与暖纸风 Web 界面
│   └── monitor.py & dashboard.html            # 6006 训练实时监控面板
├── scripts/
│   ├── 00~05_prepare_*.py                     # 零泄露多模态数据清洗、声码器均衡与反捷径审计管线
│   ├── train_silvereye_base.py                # 三阶段断点续训引擎 + 双线校准 + ONNX 校验
│   ├── audit_v1_vs_v2.py                      # 三代底模独立打假复测脚本（Equal-FPR + N=198 AAC-64k）
│   ├── recalibrate_text_risk.py               # 文本风险头零泄露去域偏移重校准与 INT8 导出脚本
│   ├── prepare_android_assets.py              # 一键动态 INT8 量化与 OCR/ASR 模型装填脚本
│   ├── generate_release_charts.py             # 图 1–6 三代演进与端侧架构图表生成脚本
│   ├── generate_edge_v22_charts.py            # 图 7–9 SM8975 延迟剖析、文本去误报与 DOM 红框架构图表脚本
│   └── run_local_demo.py                      # 本地实时网页检测台启动脚本（端口 7860）
├── checkpoints/
│   ├── silvereye_base_final.pt                # SilverEye-Base v2.1（含重校准文本头）完整权重
│   ├── onnx_export/                           # 4 个 FP32 ONNX 子图（数值误差 ≤ 3.22e-6）
│   └── onnx_export_int8/                      # 4 个动态 INT8 ONNX 子图（合计仅 10.56 MB）
└── reports/
    ├── v1_vs_v2_comparison.md                 # v1.0 → v2.0 → v2.1 完整打假审计对比报告
    ├── v1_train_summary.json / v2.0_train_summary.json / full_train_summary.json
    └── data_audit_report.md                   # 全模态零泄露与反捷径体检报告（PASS）
```

---

## 九、完整复现指南（PC 实时台 / 训练与审计 / Android 构建与真机压测）

### 1. 启动 PC 本地实时鉴伪检测台（加载 `SilverEye-Base v2.1`）
```bash
pip install -r requirements.txt
python scripts/run_local_demo.py --host 127.0.0.1 --port 7860
```
浏览器打开 `http://127.0.0.1:7860`，支持拖入短视频/图片/音频、`Ctrl+V` 粘贴截图秒测及 4 秒网页音画录制检测。

### 2. 复现模型训练、文本去误报重校准、独立审计与全部 9 组图表
```bash
# 三阶段通用底模训练（支持原子断点续训与 6006 实时面板）
python scripts/train_silvereye_base.py --data-root . --resume --vision-backbone convnext_atto --vision-pretrained

# 文本风控头零泄露去误报重校准与 INT8 ONNX 导出
python scripts/recalibrate_text_risk.py

# 独立同台打假复测 + 全部 9 组学术图表一键再生
python scripts/audit_v1_vs_v2.py
python scripts/generate_release_charts.py
python scripts/generate_edge_v22_charts.py
```

### 3. Android 全离线 APK 从源码编译与真机微基准压测
```bash
# 一键装填 INT8 底模与开源 PP-OCRv4 / Paraformer-zh-small 资产
python scripts/prepare_android_assets.py

# 使用 JDK 17 + Android SDK 35 编译 APK
cd android && ./gradlew :app:assembleDebug

# 安装至真机并一键触发分阶段毫秒微基准压测
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am broadcast -n com.silvereye.app/.engine.BenchmarkReceiver -a com.silvereye.app.BENCHMARK
adb shell "run-as com.silvereye.app cat files/bench_result.txt"
```

---

## 十、研究路线与开源数据合规声明

- **后续研究方向全景（严格中立评估）**：详载于 [docs/ROADMAP.md](docs/ROADMAP.md)，系统对比了五条潜在学术深化路线（A. 跨平台抗压缩视觉声学增强 / B. 低延迟跨模态音画同步取证 / C. 面向银发群体的可解释证据溯源与交互评测 / D. 端侧异构 NPU 静态量化编译优化 / E. 开放域涉老诈骗多模态基准集构建）。
- **开源许可与隐私合规**：本项目严格遵循全部上游开源数据集及开源推理组件许可协议（`PP-OCRv4` Apache-2.0、`Paraformer` / `sherpa-onnx` Apache-2.0、`ONNX Runtime` MIT）。**仓库不包含任何第三方原始音视频或图像数据集文件**，完整许可清单归档于 [00_manifests/license_registry.csv](00_manifests/license_registry.csv) 与 [00_manifests/licenses/](00_manifests/licenses/)。
