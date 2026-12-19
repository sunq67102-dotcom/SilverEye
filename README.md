# 银龄慧眼（SilverEye）—— 全离线多模态短视频 AI 合成鉴伪与适老化防诈实时守护系统

<p align="center">
  <strong>100% 端侧全离线推理 · 视觉 <code>v3.2-mid</code> (DINOv2-Small FP16) × 声学 <code>v3.1-mid</code> (WavLM-6L MM8) × <code>Silero VAD v5</code> × 文本 <code>v3.1</code> (MiniRBT-h256 INT8)</strong>
</p>

<p align="center">
  <a href="https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.2.1-mid-vad"><img alt="Latest Release" src="https://img.shields.io/badge/Release-v3.2.1--mid--vad-2563EB?style=for-the-badge&logo=github" /></a>
  <img alt="Realshot FPR" src="https://img.shields.io/badge/13张实拍短视频_ROI误报-0%2F13_(0%25)-10B981?style=for-the-badge" />
  <img alt="Audio BGM Guard" src="https://img.shields.io/badge/真实噪声_%2F_BGM误报-0.0%25_%2F_4.2%25-0D9488?style=for-the-badge" />
  <img alt="Zero ConvInteger" src="https://img.shields.io/badge/ONNX_ARM64-Zero_ConvInteger-7C3AED?style=for-the-badge" />
  <img alt="Android 16KB" src="https://img.shields.io/badge/Android_15%2F16-16KB_Page_Aligned-0F172A?style=for-the-badge" />
  <img alt="100% Offline" src="https://img.shields.io/badge/Privacy-100%25_On--Device_Offline-475569?style=for-the-badge" />
</p>

<p align="center">
  <a href="https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.2.1-mid-vad">📦 下载正式签名 Release APK & 全套开源 ONNX 权重</a>
  &nbsp;·&nbsp;
  <a href="docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md">📘 v1.0 → v3.2.1 全七代演进全景报告</a>
  &nbsp;·&nbsp;
  <a href="docs/README.md">🗂️ 工作区文档总索引</a>
  &nbsp;·&nbsp;
  <a href="#五开箱即用正式-release-apk-与完全开源模型权重">🚀 一键安装与复现</a>
</p>

---

> **项目定位**：面向老年群体在抖音、小红书、微信视频号等平台高频遭遇的 **“AI 换脸假专家 / AI 克隆配音带货 / 伪造新闻与涉老理财保健品诈骗”**，**银龄慧眼（SilverEye）** 历经 **`v1.0 → v2.0 → v2.1 → v3.0 → v3.1 → v3.2 → v3.2.1-mid-vad`** 七代实战打磨，构建了一套**完全在手机本地断网运行、代码与模型全量开源、跨应用无感悬浮实时守护**的多模态 AI 合成鉴伪与适老化风险提示系统。

![SilverEye 全七代演进全景：三模态零样本盲测跃迁 × 真实场景误报断崖清零](docs/charts/10_v1_to_v321_hero_evolution.png)

---

## 目录导航

1. [为什么实验室 0.99 AUC 的模型上真机却狂误报？银龄慧眼五大核心范式](#一为什么实验室-099-auc-的模型上真机却狂误报银龄慧眼五大核心范式)
2. [系统全景架构（`v3.2.1-mid-vad` 全离线双轨物理隔离 × 快慢并发）](#二系统全景架构v321-mid-vad-全离线双轨物理隔离--快慢并发)
3. [全七代同口径横向评测总榜与多维可视化对比（`v1.0 → v3.2.1-mid-vad`）](#三全七代同口径横向评测总榜与多维可视化对比v10--v321-mid-vad)
4. [三大真实世界硬核攻坚实录（问题 → 实锤根因 → 解决 → 消融验证）](#四三大真实世界硬核攻坚实录问题--实锤根因--解决--消融验证)
5. [开箱即用：正式 Release APK 与完全开源模型权重](#五开箱即用正式-release-apk-与完全开源模型权重)
6. [历史基线与负向实验透明档案（`v1.0 → v2.1` 独立打假审计）](#六历史基线与负向实验透明档案v10--v21-独立打假审计)
7. [仓库全景结构、文档体系导航与一键复现/编译指南](#七仓库全景结构文档体系导航与一键复现编译指南)
8. [科研零泄露铁律与开源数据合规声明](#八科研零泄露铁律与开源数据合规声明)

---

## 一、为什么实验室 0.99 AUC 的模型上真机却狂误报？银龄慧眼五大核心范式

大量公开 Deepfake 检测器在论文测试集上动辄 `0.99+ AUC`，但真正装进手机刷抖音、小红书时却迅速崩盘：**暗光手机实拍真人被判 AI、正常美颜滤镜被判换脸、纯 BGM 和句间停顿被判 AI 语音、科技博主聊 AI 科普被判诈骗、滑屏前 2 秒红黄绿反复横跳**。

银龄慧眼历时七代真机闭环攻坚，形成了五项面向真实国产短视频生态的工程与算法范式：

| 核心范式 | 解决的真实世界痛点 | `v3.2.1-mid-vad` 实测量化成果 |
| :--- | :--- | :--- |
| **1. 对称去捷径与后期解耦** | 消除“把视频压缩画质/暗光/正常美颜当成 AI”的伪特征捷径 | 13 张真实抖音/小红书短视频 ROI 误报 **`9/13 (69%) → 0/13 (0%)`**；同步识别 10 类视觉美颜 + 10 类声学后期，区分“正常后期”与“AI 伪造” |
| **2. 工业级入口人声门控** | 纯 BGM、鼓点、现场音效与口播句间停顿绕过能量门控导致声学爆红 | 内置 **`2.14 MB` `Silero VAD v5`**（全子图零 `ConvInteger`）+ 句间 BGM 剥离，未见真实环境音效误报 **`87.5% → 0.0%`**，未见流行音乐 **`58.3% → 4.2%`** |
| **3. 架构级物理隔离双轨** | 正常科普/反诈/科技讨论文案触发风控后反向污染音画 AI 评分 | 彻底移除含文本特征 `f_t` 的融合门控，音画真伪轨与涉老话术风险轨数学绝对隔离（**偏移恒为 `0.000`**）；医疗科普误判 AI **`0.0%`** |
| **4. 全线零 `ConvInteger` 与精度审计** | Android ARM64 ORT 不支持动态 INT8 `ConvInteger`；`DINOv2 mm8` 量化引发视频域退化 | 强制递归算子门禁；以实测数据否决 `DINOv2 mm8`，锁定 `FP16 + CPU-2T 零自旋` + 单视频单主框；全包通过 Android 15/16 **16 KB 页面对齐** |
| **5. 时序稳帧与适老化防打扰** | 切视频前 2 秒残影/糊帧误报、阈值边界红黄绿反复横跳、满屏专业术语老人看不懂 | 切屏清残影 + 420ms 稳帧静默 + 预热中位数初始化 EMA + 施密特双阈值迟滞状态机；普通模式大字白话防骗卡片 + 自动 TTS 语音播报 |

---

## 二、系统全景架构（`v3.2.1-mid-vad` 全离线双轨物理隔离 × 快慢并发）

系统采用 **「前置极速门控 → 三模态核心引擎 → 架构级物理隔离双轨 → 时序稳帧状态机」** 四层端侧全离线架构，快通道（视觉 + 声学 + Silero VAD + 文本推理）与慢通道（后台异步 `PP-OCRv4` + `Paraformer-zh-small INT8`）完全解耦并发，单份 `onnxruntime-android:1.22.0` 统一驱动全部模型：

![SilverEye v3.2.1-mid-vad 全离线端侧多模态守护系统架构全景](docs/charts/15_v321_system_architecture_and_pipeline.png)

### 实时跨应用守护状态机与防横跳闭环

```mermaid
flowchart LR
    A["跨应用切屏 / 滑屏 / 待机"] -->|清空残影 + 420ms 稳帧静默| B["前置门控层<br/>UI海报像素跳过 & Silero VAD v5"]
    B -->|有效画面 单视频单主框| C["v3.2-mid 视觉<br/>DINOv2-S FP16 · 41.79 MB"]
    B -->|提纯 3s 说话人声| D["v3.1-mid 声学<br/>WavLM-6L MM8 · 76.60 MB"]
    B -.->|异步慢通道 0ms 阻塞| E["PP-OCRv4 + Paraformer ASR<br/>UI噪声清洗 → MiniRBT INT8"]
    C --> F["音画真伪独立轨<br/>前2~3帧中位数预热 + 施密特迟滞平滑"]
    D --> F
    E -.->|物理隔离 · 零串扰| G["7类涉老话术独立预警轨<br/>2帧确认防抖 · 场景化核实建议"]
    F --> H["适老模式：大字白话卡片 + TTS播报<br/>开发者模式：穿透红框 + 耗时/PSS 遥测"]
    G --> H
```

### 端侧全量内置模型资产清单（`v3.2.1-mid-vad`，100% 离线、全员零 `ConvInteger`）

| 模态 / 引擎 | 模型版本与骨干网络 | 精度 / 体积 | 校准阈值 | 核心输出能力 |
| :--- | :--- | :---: | :---: | :--- |
| **视觉鉴伪（主力）** | **`v3.2-mid`** `DINOv2-Small` + `NPRLite` | `FP16` / **`41.79 MB`** | `T=1.50` · 黄 `0.48` / 红 `0.775` | AI 生成/换脸真伪 + **10 类视觉后期**（磨皮/滤镜/贴纸/瘦脸/压损等）+ 强度 |
| **声学鉴伪（主力）** | **`v3.1-mid`** `WavLM-6L` + `SpecAux` | `MM8` / **`76.60 MB`** | `T=1.40` · 黄 `0.45` / 红 `0.68` | 直接吃 3s 16kHz 波形，AI 克隆真伪 + **10 类声学后期**（变声/降噪/BGM/混响等）+ 强度 |
| **人声门控（新增）** | **`Silero VAD v5`** (LSTM) | `FP32` / **`2.14 MB`** | 帧阈 `0.45` · 占比 `≥20%` | 32ms 帧级真人声活动检测，拦截纯 BGM/环境音并剥离句间纯音乐空档 |
| **涉老话术风控** | **`v3.1`** `MiniRBT-h256` (21,128 WordPiece) | `INT8` / **`25.98 MB`** | 风险 `0.78`（黑产 `0.88`） | **7 类涉老诈骗套路细分** + 5 类场景 + AI 文案概率（长文案 256/128 滑窗防藏尾钩） |
| **端侧辅助引擎** | `PP-OCRv4` + `Paraformer-zh-small INT8` | 内置于 Release APK | 异步慢通道并发 | 屏幕字幕/标题识别 + 中文口播转写（预计算稀疏 Mel + 旋转因子 FFT 提速 4~15×） |

---

## 三、全七代同口径横向评测总榜与多维可视化对比（`v1.0 → v3.2.1-mid-vad`）

所有代际模型均使用**真实导出态 ONNX** 在完全相同的**现代真实场景验证卷（Val）**与**整库封存零样本盲测卷（Blind Test）**下同台评测（详载 [docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md](docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md)、[reports/v3_five_gen_leaderboard_blind.md](reports/v3_five_gen_leaderboard_blind.md) 与 [reports/v32_comparison_board.md](reports/v32_comparison_board.md)）。

### 3.1 整机全代际盲测与端侧核心指标总榜

| 代际版本 | 定位说明 | 视觉 Blind AUC | 实拍短视频 ROI 误报↓ | 声学 Blind AUC | 未知真人声学误报↓ | 纯噪声 / 纯音乐误报↓ | 文本 Blind AUC / F1 | 物理隔离 | 核心三模态体积 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1.0` | 初代轻量基线 | `0.6143` | — *(10图中位 0.904)* | `0.1081` | `96.9%` | — | `0.7198` / `0.6747` | PASS | `28.91 MB` |
| `v2.0` | 第二代轻量基座 | `0.5973` | — *(10图中位 0.653)* | `0.0057` | `96.2%` | — | `0.7444` / `0.6826` | PASS | `42.48 MB` |
| `v2.1.1` | 轻量端侧旧封版 | `0.5963` | — *(10图中位 0.656)* | `0.0112` | `74.9%` | — | `0.8356` / `0.5572` | FAIL | `11.07 MB` |
| `v3-lite` | v3 蒸馏轻量档 | `0.5955` | — *(10图中位 0.599)* | `0.7926` | `0.5%` | — | **`0.9923`** / `0.9569` | PASS | `34.62 MB` |
| `v3-pro` | v3 云端满血教师 | `0.7455` | — *(10图中位 0.565)* | `0.9559` | `0.1%` | — | `0.9909` / `0.9583` | PASS | `299.55 MB` |
| `v3.1-lite` | v3.1 极速轻量档 | `0.6334` | `5/13 (38%)` | `0.9107` | **`0.0%`** | — | `0.9898` / `0.9401` | PASS | `48.17 MB` |
| `v3.1-mid` | v3.1 端侧主力档 | `0.7088` | `9/13 (69%)` | `0.9226` | **`0.0%`** | `87.5% / 58.3%` | `0.9898` / `0.9401` | PASS | `144.50 MB` |
| `v3.1-pro` | v3.1 云端满血教师 | **`0.7683`** | `9/13 (69%)` | **`0.9685`** | **`0.0%`** | — | `0.9876` / **`0.9657`** | PASS | `448.39 MB` |
| **`v3.2.1-mid-vad` ★** | **当前正式封版（Release）** | **`0.7445`** *(FPR 0.5%)* | **`0/13 (0%)`** | **`0.9226`** | **`0.0%`** | **`0.0% / 4.2%`** | **`0.9898` / `0.9401`** | **PASS** | **`146.64 MB`** *(含VAD)* |

### 3.2 整机六维实战能力雷达 × 文本物理隔离风控跨代跃迁

![整机六维实战能力跃迁 × 文本物理隔离与 7 类涉老诈骗风控突破](docs/charts/14_multimodal_radar_and_text_guard.png)

### 3.3 视觉精度–体积帕累托前沿 × DINOv2 `mm8` 量化风险实锤审计

端侧并非“压缩越小越好”。通过同源对照审计，我们实锤了 **`DINOv2` 动态量化 `mm8` 会导致视频域 AUC 暴跌 `-0.216`、真人视频误报从 `8.7%` 恶化至 `39.5%`**（`v3.2-pro mm8` 在 96 张同源图上更出现高达 `1.46` 的系统性 logit 偏移），因此端侧视觉坚决禁用 `mm8`，锁定 **`v3.2-mid FP16`（`41.79 MB`）** 黄金甜点：

![端侧黄金选型依据：视觉精度–体积帕累托前沿 × DINOv2 动态量化 (mm8) 退化实锤审计](docs/charts/13_pareto_frontier_and_quantization_audit.png)

---

## 四、三大真实世界硬核攻坚实录（问题 → 实锤根因 → 解决 → 消融验证）

### 攻坚一：视觉 `v3.2` 对称视频域反捷径专项 —— 13 张真实抖音/小红书短视频 `9/13 → 0/13` 清零

- **现象**：`v3.1-mid` 在实验室 Val 视觉 AUC 已高达 `0.9967`，且声学/文本在真机 13 张真实短视频测试中双双 `0/13` 零误报毕业，但视觉分支对室内暗光、特写美颜、口播类真实短视频仍有 **`9/13 (69%)`** 的严重误报。
- **根因定位**：盘点 `vision_splits_v31.parquet` 揪出隐藏极深的**视频帧单类捷径**——训练集中的视频帧竟然是 **`REAL 0 张 vs FAKE 816 张`**！模型将“手机视频压缩块效应 + 低照度噪点 + 皮肤磨皮”直接当成了 AI 伪造特征。
- **专项修复（详载 [docs/v32_vision_iteration_report.md](docs/v32_vision_iteration_report.md)）**：
  1. 零泄漏构建 `vision_splits_v32.parquet`（净增 **`+5,275` 张视频帧 / 403 个独立视频**，回收同源 `Celeb-DF` REAL 1,075 张 + 补齐 `WildDeepfake` 双类对称 REAL 2,800 / FAKE 1,400），将训练视频帧分布扭转为 **`REAL 3,313 vs FAKE 1,986`**（跨集源视频重叠 = **`0`**，盲测 `SHA256` 重叠 = **`0`**）；
  2. 新增反视频捷径对称在线增强（暗光高 ISO、影视调色、磨皮/运动模糊、YUV 4:2:0 + JPEG `Q22~58` 块效应，严格保护 `D03` 加工标签不失真）；
  3. 端侧配合 **单视频单主框策略**（主视频块占比 `>= 30%` 时仅扫 1 框，砍半推理耗时）与 `CPU-2T 零自旋` 会话配置。
- **验证战果**：不仅 13 张实拍图 ROI 误报从 **`9/13` 清零至 `0/13`（均分 `0.672 → 0.278`）**，`Val` 视频域误报暴降 **`-86.0 pt`**，而且完全未见过的 `Blind Test (Tiny-GenImage)` 还**同步反向大涨 `+0.0612` 至 `0.7445`（FPR `0.5%`）**！

![v3.2 视觉专项攻坚：消除视频帧单类捷径，13 张真实短视频 ROI 误报 9/13 → 0/13 归零](docs/charts/11_v32_vision_shortcut_fix_and_realshot.png)

| 模型档位 | 精度 / 体积 | 校准 `T / th_alert` | `Blind Test` (`Tiny-GenImage`) | `Val` 视频域 AUC | `Val` 真人视频误报↓ | `Reddit` 真实回归 | 13 张实拍图 ROI 误报 / 均分↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3.1-lite` → **`v3.2-lite`** | `FP32 / 13.62M` | `1.25 / 0.747` | `0.6248` → `0.5994` *(FPR 3.0%)* | `0.4546` → **`0.7214`** (`+0.267`) | `77.9%` → **`0.4%`** | `0.736` → `0.726` | `5/13` → `4/13 (31%)` |
| `v3.1-mid` → **`v3.2-mid` ★** | **`FP16 / 41.79M`** | **`1.50 / 0.775`** | `0.6833` → **`0.7445`** (`+0.061`, `FPR 0.5%`) | `0.4701` → **`0.7918`** (`+0.322`) | `94.7%` → **`8.7%`** | `0.809` → **`0.855`** | `9/13` → **`0/13 (0%) / 0.278`** |
| `v3.1-pro` → **`v3.2-pro`** | `FP16 / 164.24M` | `1.70 / 0.500` | `0.7615` → `0.7305` *(FPR 0.5%)* | `0.5224` → **`0.7921`** (`+0.270`) | `88.7%` → **`5.3%`** | `0.864` → **`0.894`** | `9/13` → `4/13 (31%) / 0.313` |

---

### 攻坚二：声学 `v3.2.1` 端侧 `Silero VAD v5` 抗 BGM 加固 —— 610 条真实音乐/噪声零重训消融

- **现象**：真机刷短视频时，纯 BGM 配乐视频与口播停顿空档偶发声学红灯误报。本地用现役 `audio_branch.onnx` 实测 15 条纯 BGM，直接 `15/15` 全红（均分 `0.920`）。
- **根因定位**：核查 `02_cleaned/bgm_noise` 发现仅含 60 条代码合成正弦和弦（0 条真实音乐与环境音效），且原 `SignalDsp` 能量/频带门控无法阻挡能量同样集中在 `125~3800Hz` 的纯音乐和环境声。
- **专项修复与 610 条真实库验证（详载 [reports/v33_audio_bgm_audit.json](reports/v33_audio_bgm_audit.json)）**：
  1. 端侧集成 **`Silero VAD v5` ONNX（`2.14 MB`，全子图递归零 `ConvInteger`）**（[SileroVadEngine.kt](android/app/src/main/java/com/silvereye/app/engine/SileroVadEngine.kt)），逐 32ms 帧精准判别说话人声、直接拦截纯 BGM/环境音，并**自动剥离 3 秒窗口里的片头/句间纯音乐空档**重组纯净人声段；
  2. 增加强背景掩蔽温和阻尼保护，并修复切入纯 BGM 段时旧音频分数残留锁死屏幕的时序 Bug；
  3. 独立拉取构建 **610 条全新真实背景音验证集**（`lewtun/music_genres` 360 首真实多流派音乐 + `MUSAN` 250 条真实环境音效，532 独立源音频，跨集重叠 = `0`）做消融压测：
     - 未见真实环境音效误报：**`87.5% → 0.0%`（0/24）**；
     - 未见真实多流派音乐误报：**`58.3% → 4.2%`（1/24）**；
     - 真人清晰口播叠加未见真实音乐/噪声至 **`SNR -3 dB`**（背景比人声响一倍）：现役 `v3.1-mid` 本体红灯误报恒为 **`0.0%`（0/24）**！

![v3.2.1-mid-vad 端侧声学抗 BGM / 嘈杂音效加固：Silero VAD v5 零重训精准消融](docs/charts/12_v321_silero_vad_bgm_ablation.png)

---

### 攻坚三：Android 真机全链路极限打磨（零 `ConvInteger` · 稳帧预热 · 跨应用追踪）

1. **零 `ConvInteger` 算子铁律**：抓出 Android ORT ARM64 不支持动态 INT8 `ConvInteger(10)` 导致的静默无数据故障，建立全自动递归算子门禁 `assert_no_conv_integer`，端侧 4 大核心 ONNX 全部零报错加载；
2. **根治“短视频前几秒不准”**：切屏/切视频瞬间清空上一帧缓存 + **420 ms 滑屏稳帧静默期** + 禁内录切麦克风提速至 `1.6s` + 前 2~3 帧诚实展示预热态并用**窗口中位数初始化 EMA**；
3. **跨应用防横跳与 DOM 精细鉴伪**：无障碍 ~30Hz 实时跟踪媒体坐标 + 施密特双阈值迟滞状态机（升档 2 帧 / 降档 3 帧 / `0.08` 保护带）+ `<0.5 ms` UI/纯文字海报跳过 + 自家主界面零依赖防自扫。

| 骁龙 8 Elite (`SM8975`) 端侧预处理与快通道提速分解 | 跨应用实时守护 · DOM 多元素加权与穿透红框架构 |
| :---: | :---: |
| ![SM8975 端侧延迟拆解](docs/charts/07_android_sm8975_latency_breakdown.png) | ![跨应用实时守护架构](docs/charts/09_android_live_architecture_and_dom_roi.png) |

---

## 五、开箱即用：正式 Release APK 与完全开源模型权重

本项目坚持**代码、训练/评测脚本、端侧模型权重与预编译签名 APK 完全开源公开**。所有最新正式版资产均已上传至 [**GitHub Release `v3.2.1-mid-vad`**](https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.2.1-mid-vad)：

| 公开下载资产 | 大小 | SHA-256（前 16 位） | 用途说明 |
| :--- | :---: | :---: | :--- |
| [**`SilverEye-v3.2.1-mid-vad-release.apk`**](https://github.com/sunq67102-dotcom/SilverEye/releases/download/v3.2.1-mid-vad/SilverEye-v3.2.1-mid-vad-release.apk) | `324.42 MB` | `3b357cac77d1d665` | **Android 正式签名全离线 APK**（`arm64-v8a`/`x86_64`，Android 10+，16 KB 对齐，`zipalign` & `apksigner` 双 PASS，开箱即用） |
| [**`SilverEye-v3.2.1-edge-models-mid.zip`**](https://github.com/sunq67102-dotcom/SilverEye/releases/download/v3.2.1-mid-vad/SilverEye-v3.2.1-edge-models-mid.zip) | `120.78 MB` | `83bd6f6a347c4917` | **端侧主力四件套开源 ONNX 包**（视觉 `v3.2-mid FP16` + 声学 `v3.1-mid MM8` + 文本 `v3.1 INT8` + `Silero VAD v5` + 校准与词表） |
| [**`SilverEye-v3.2-vision-all-tiers-onnx.zip`**](https://github.com/sunq67102-dotcom/SilverEye/releases/download/v3.2.1-mid-vad/SilverEye-v3.2-vision-all-tiers-onnx.zip) | `209.99 MB` | `f659e38d55d6ca14` | **`v3.2` 视觉专项全三档开源 ONNX 权重**（`pro FP16` / `mid FP16` / `lite FP32 & FP16` + 汇总与对比榜单） |
| [**`SHA256SUMS.txt`**](https://github.com/sunq67102-dotcom/SilverEye/releases/download/v3.2.1-mid-vad/SHA256SUMS.txt) | `316 B` | — | 以上全部公开资产完整 SHA-256 校验清单 |

> **真机安装提示**：支持 Android 10 及以上设备（含 Android 15/16 16 KB 页面机型）；若先前安装过 `debug` 测试版，请先卸载旧测试版再安装正式签名 Release APK。

---

## 六、历史基线与负向实验透明档案（`v1.0 → v2.1` 独立打假审计）

为坚持科研透明与可复现原则，本仓库完整保留 `v1.0 → v2.0 → v2.1` 轻量基座（`10.56 MB` INT8）的全部独立打假审计结果，包括 **`v2.0` 因声学 8 重增强过猛导致 AUC 退步的负向实验记录**以及 `v2.1` 回调克制增强后的全面反超证据（详载 [reports/v1_vs_v2_comparison.md](reports/v1_vs_v2_comparison.md) 与 [docs/android_edge_optimization_report.md](docs/android_edge_optimization_report.md)）。

<details>
<summary><strong>点击展开查看 v1.0 → v2.0 → v2.1 历史轻量基座（10.56 MB）完整审计表与 6 张经典配图</strong></summary>

| 评测维度 | 核心指标 | `v1.0` 基线 | `v2.0`（声学过增强退步） | **`v2.1`（克制增强终版）** | `v2.1` vs `v1.0` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **端侧体量** | 总参数 / 实测 INT8 体积 | `7.204 M` / `7.56 MB` | `10.587 M` / `10.55 MB` | **`10.587 M` / `10.56 MB`** | 稳控 ≤ 15 MB |
| **视觉盲测** | 独立 ONNX 801 图 AUC (INT8) | `0.9247` | `0.9398` | **`0.9398`** | `+1.51%` |
| **未知视觉生成器** | `flux.2-klein-9b` (`N = 441`) | `0.7691` | `0.8210` | **`0.8210`** | `+5.19%` |
| **未知声码器** | `world + tacohifigan` AUC | `0.7485` | `0.7320` *(跌)* | **`0.9130`** | **`+16.45%`** |
| **真实压缩声学** | `N=198` Clean / `FFmpeg AAC-64k` | `0.8173 / 0.8169` | `0.7392 / 0.7437` *(跌)* | **`0.8282 / 0.8346`** | `+1.09% / +1.77%` |
| **全真人误报漂移** | 盲测 `M3_gated_RR_FPR` ↓ | `13.50%` | `2.17%` | **`1.83%`** | **`-11.67 pt`** |
| **文本风控重校准** | `THUCNews` 正常中文误报率 ↓ | — | `67.10%` | **`0.00% (@0.80)`** | 彻底治愈 |

| 三代底模全维度演进 | 防误报与同起跑线检出对比 |
| :---: | :---: |
| ![三代底模全维度演进](docs/charts/01_evolution_auc_bars.png) | ![防误报与同起跑线检出](docs/charts/02_equal_fpr_tradeoff.png) |

| 大样本 AAC-64k 分来源诊断 | 文本风控去误报重校准效果 |
| :---: | :---: |
| ![AAC-64k 分来源诊断](docs/charts/03_audio_source_aac_breakdown.png) | ![文本风控重校准](docs/charts/08_text_risk_recalibration_fpr.png) |

</details>

---

## 七、仓库全景结构、文档体系导航与一键复现/编译指南

### 7.1 代码与文档全景结构

```text
SilverEye/
├── README.md                                  # 项目全景主页（当前文档）
├── docs/
│   ├── README.md                              # 全工作区 Markdown 文档总索引
│   ├── PROJECT_EVOLUTION_v1.0_to_v3.2.1.md    # v1.0 → v3.2.1-mid-vad 全七代演进全景报告
│   ├── v32_vision_iteration_report.md         # v3.2 视觉反捷径专项 + v3.2.1 Silero VAD 加固复盘
│   ├── v31_full_iteration_report.md           # v3.1 三档矩阵与端侧痛点攻坚复盘
│   ├── android_edge_optimization_report.md    # Android 端侧提速、16KB对齐与文本风控重校准报告
│   ├── v3_handoff_spec.md / v3_model_*.md     # v3.0 方案 B 架构规范、数据进度与排期
│   ├── charts/                                # 15 组出版级高清配图（PNG 220dpi + SVG）
│   └── project_archive/                       # 立项汇总、查新证据库、专利核对与研究台账
├── android/                                   # Android 全离线 App 完整工程（Kotlin + Compose + ORT 1.22）
│   └── app/src/main/
│       ├── assets/models/silvereye/           # 内置 v3.2-mid 视觉 / v3.1-mid 声学 / v3.1 文本 / Silero VAD v5
│       └── java/com/silvereye/app/
│           ├── engine/                        # SilverEyeOrtEngine · SileroVadEngine · SignalDsp · LiveTemporalSmoother
│           ├── service/                       # FloatingGuardService · SilverEyeAccessibilityService
│           └── ui/                            # 适老化极简主界面 + 开发者深度透视 HUD
├── src/silvereye/                             # Python 模型定义、监控面板（dashboard.html）与推理库
├── scripts/                                   # 全流程数据构建、零泄漏审计、云端训练、评测与图表生成脚本
│   ├── v32_build_vision_data.py               # v3.2 对称视频域视觉数据集构建与零泄漏审计
│   ├── v32_train_vision.py                    # v3.2 反视频捷径视觉训练与导出（含零 ConvInteger 门禁）
│   ├── v33_build_audio_bgm_data.py            # 610 条真实多流派音乐/环境噪声库构建与 Silero VAD 消融
│   ├── v3_realworld_eval.py                   # 多代同考卷真实场景与零样本盲测统一评测引擎
│   └── generate_v321_github_charts.py         # GitHub 出版级高清可视化图表一键复现脚本
└── reports/                                   # 各代横向榜单（Markdown）与 JSON 审计底表
```

### 7.2 快速编译与复现命令

#### A. Android 端侧源码一键编译
```powershell
cd android
# 首次拉取第三方开源辅助引擎（PP-OCRv4 与 Paraformer-zh-small INT8，核心四模态模型已直接内置于仓库）
python ..\scripts\prepare_android_assets.py
# 编译调试包或正式签名包（若配置了本地 keystore.properties 则自动启用 RSA v1/v2/v3 正式签名）
.\gradlew assembleDebug
.\gradlew assembleRelease
```

#### B. Python 端侧同口径评测与图表一键复现
```powershell
pip install -r requirements.txt
# 复现 610 条真实音乐/环境噪声库构建与 Silero VAD v5 消融基线
python scripts/v33_build_audio_bgm_data.py
# 复现本页 6 张出版级高清数据可视化图表
python scripts/generate_v321_github_charts.py
```

---

## 八、科研零泄露铁律与开源数据合规声明

1. **严格零泄露与盲测封存**：全周期坚持源视频/源曲目/说话人分组切分 + `SHA256` & `64-bit dHash (hamming ≤ 4)` 跨集去重门禁（`blind_sha256_overlap = 0`），严禁训练期接触封存盲测集（`Tiny-GenImage`、`Kokoro/eSpeak/SAPI`、`chifraud_t2023`）。
2. **隐私与数据边界**：所有真实个人截图与本地测试样例严格留存本地绝不入库；仓库仅包含代码、审计汇总指标、开源模型权重与数据拉取复现脚本，不违规再分发受限第三方原始数据集。
3. **开源生态致谢**：本项目在开源生态基础上构建，感谢 `DINOv2`、`WavLM`、`MiniRBT`、`ConvNeXt`、`Silero VAD`、`ONNX Runtime`、`PaddleOCR (PP-OCRv4)`、`FunASR (Paraformer)` 以及 `Celeb-DF`、`WildDeepfake`、`OpenFake`、`AISHELL-1`、`CFAD`、`MUSAN`、`music_genres` 等开源项目与数据集作者。

---

<p align="center">
  <strong>银龄慧眼 SilverEye · 让每一次 AI 合成检测都留在用户自己的手机里</strong>
</p>
