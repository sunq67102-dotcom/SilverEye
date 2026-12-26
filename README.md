# 静鉴 · SilentLens —— 面向听障与全年龄静音场景的端侧全离线多模态 AI 鉴伪与感官代偿系统

<p align="center">
  <strong>无声之处，明辨真伪 · 100% 端侧全离线推理</strong><br/>
  视觉 <code>v3.5-mid</code> (DINOv2-Small FP16 + 16×16 伪造热力图) × 声学 <code>v3.1-mid</code> (WavLM-6L MM8) × <code>Silero VAD v5</code> × 文本 <code>v3.5</code> (MiniRBT INT8 + AI 荧光圈词头)
</p>

<p align="center">
  <a href="https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.5.3-silentlens"><img alt="Latest Release" src="https://img.shields.io/badge/Release-v3.5.3--silentlens-2563EB?style=for-the-badge&logo=github" /></a>
  <img alt="SASTE Splice Recall" src="https://img.shields.io/badge/混剪短AI片段检出-100%25_(SASTE)-EF4444?style=for-the-badge" />
  <img alt="Vision Effect Fix" src="https://img.shields.io/badge/真机美颜后期识别-9%2F10_(合成95%25)-10B981?style=for-the-badge" />
  <img alt="AI Token Highlighter" src="https://img.shields.io/badge/AI词级荧光圈词覆盖-95.3%25_(上下文审查)-0D9488?style=for-the-badge" />
  <img alt="Zero ConvInteger" src="https://img.shields.io/badge/ONNX_ARM64-Zero_ConvInteger-7C3AED?style=for-the-badge" />
  <img alt="Android 16KB" src="https://img.shields.io/badge/Android_15%2F16-16KB_Page_Aligned-0F172A?style=for-the-badge" />
  <img alt="100% Offline" src="https://img.shields.io/badge/Privacy-100%25_On--Device_Offline-475569?style=for-the-badge" />
</p>

<p align="center">
  <a href="https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.5.3-silentlens">📦 下载 SilentLens v3.5.3 正式签名 APK 与开源权重</a>
  &nbsp;·&nbsp;
  <a href="AGENTS.md">🧭 开发者与 AI Agent 协作规范 (AGENTS.md)</a>
  &nbsp;·&nbsp;
  <a href="docs/ACCESSIBILITY_SENSORY_COMPENSATION_SPEC.md">✨ 感官代偿与交互设计规范</a>
  &nbsp;·&nbsp;
  <a href="docs/README.md">🗂️ 全量文档与历史档案索引</a>
</p>

---

> **项目定位**：在地铁通勤、办公室、深夜不方便开外放，以及天生/后天听障或听力退化等**无声 / 弱听觉短视频浏览场景**中，用户往往面临双重信息盲区——既听不见隐藏在正常画面背后的 **AI 克隆假配音**，又因为缺乏声音辅助线索而过度怀疑画面，极易把正常的美颜磨皮、调色滤镜和视频压缩误判为 AI 造假（无障碍安全研究表明，缺失听觉线索时真实视频误报焦虑可飙升至 **29.7%**）。
>
> **静鉴 · SilentLens**（前身开源技术底座 `SilverEye`，历经 **`v1.0 → v3.5.3-silentlens`** 持续迭代）构建了一套**完全在手机本地离线运行、零隐私上传、跨应用实时守护**的多模态 AI 鉴伪与视觉/触觉感官代偿系统：用**手帐荧光视觉标注 + 50%–100% 无级语义震动 + 正常后期定心丸 + SASTE 混剪镜头分段时间轴**，让每一个人即使关掉声音，也能一眼看清、一摸即知内容真伪。

![多模态演进全景](docs/charts/10_v1_to_v321_hero_evolution.png)

---

## 目录导航

1. [为什么无声场景更需要“鉴伪 + 感官代偿”？五大核心范式](#一为什么无声场景更需要鉴伪--感官代偿五大核心范式)
2. [`v3.5.0-silentlens` 重磅升级：应用感官代偿 × 双模型全面进化](#二v350-silentlens-重磅升级应用感官代偿--双模型全面进化)
3. [系统全景架构（全离线双轨物理隔离 × 感官代偿输出层）](#三系统全景架构全离线双轨物理隔离--感官代偿输出层)
4. [全代际同口径实测总榜（`v1.0 → v3.5.0-silentlens`）](#四全代际同口径实测总榜v10--v350-silentlens)
5. [开箱即用：Release APK 下载与端侧开源模型清单](#五开箱即用release-apk-下载与端侧开源模型清单)
6. [本地复现训练与 Android 编译指南](#六本地复现训练与-android-编译指南)
7. [科研零泄露铁律与开源合规声明](#七科研零泄露铁律与开源合规声明)

---

## 一、为什么无声场景更需要“鉴伪 + 感官代偿”？五大核心范式

普通用户与听障用户在静音刷抖音、小红书、微信视频号时，传统单模态“给一个冰冷 AI 百分比”的检测工具根本不好用：**真实美颜视频狂报红灯、纯 BGM 被判 AI 配音、离线语音转字幕丢标点带错字就漏检、外放语音播报既吵人又帮不到听障用户**。

静鉴（SilentLens）围绕真实移动端生态与无障碍感官代偿，沉淀出五项核心范式：

| 核心范式 | 解决的真实痛点 | `v3.5.0-silentlens` 实测战果 |
| :--- | :--- | :--- |
| **1. 后期解耦与“正常后期定心丸”** | 消除静音看片时把正常美颜/调色/花字误认成 AI 换脸的焦虑 | 视觉 `v3.5-mid` 彻底修复后期头反教 Bug：真机 10 张截屏检出正常美颜/后期 **`0/10 → 9/10`**，合成短视频后期召回 **`95.0%`**，正常美颜视频直接给出安心提示 |
| **2. 听觉线索视觉化 + 词级 AI 荧光笔** | 听不见配音内容、离线字幕无标点/同音错字导致硬编码词表大面积漏圈 | 端侧离线 `Paraformer-ASR` 滚动字幕 + 文本 `v3.5` 新增 **`logit_token_risk`** 词级荧光笔头：无标点+错字探针召回 **`22.7% → 63.6%`（ONNX）/ `72.7%`（PT）**，盲测 AI 自动圈词覆盖率 **`95.27%`**（旧版仅 `16.3%~23.3%`） |
| **3. 50%–100% 无级语义触觉震动** | 听障与静音场景无法依赖 TTS 外放播报 | 基于 `VibratorManager` 实现 50%–100% AI 风险无级线性调幅 + 4 套固定复杂语义节律（仅配音异常声波起伏 / 仅画面异常快门三连 / 音画同假交错重锤 / 高危话术沉稳双敲），切屏即止震 |
| **4. 入口级人声门控 + 架构级双轨物理隔离** | 纯 BGM/环境音误报；科普/讨论文案反向污染音画 AI 分数 | 内置 `2.14 MB` `Silero VAD v5`（噪声拦截 `100%`、BGM 拦截 `90%`）；音画真伪轨与话术风险轨数学绝对隔离（串扰恒为 `0.000`） |
| **5. 16×16 局部伪造热力图 + 全线零 `ConvInteger`** | 只报分不指部位；Android ARM64 ORT 动态量化崩溃 | 视觉 `v3.5-mid` 零增重（`41.82 MB` FP16）新增 `patch_risk_map [1,16,16]` 真假分离度 **8×**；4 个端侧 ONNX 全员递归 `ConvInteger = 0`，通过 Android 15/16 **16 KB 页面对齐** |
| **6. SASTE 镜头感知混剪鉴伪 + 离线突发聚合（`v3.5.3`）** | 实拍穿插短 AI 片段被滑窗均值/P75 稀释漏检，或切回实拍后拖尾误报误震 | 双域极速镜头硬切（`0.59 ms`，`F1 96.1%`）+ 硬/软切双模复位 + 悬浮窗**片段真伪时间轴**：实时混剪片段检出 **`0.08% → 100.0%`**（延迟 `0.22` 帧、拖尾 `0.01%`、毛刺抑制 `95.6%`）；离线 12.5% 局部混剪检出 **`0.0% → 98.0%`**（综合 `F1 99.25%`） |

---

## 二、`v3.5.0-silentlens` 重磅升级：应用感官代偿 × 双模型全面进化

### 2.1 应用交互全面升级（双模式：`静鉴 | 研发`）
- **两段式动态悬浮胶囊**：收起态先亮 AI 风险程度，紧接着直接点出具体病灶（如“配音疑似 AI”“画面疑似伪造”“正常美颜放心看”），无需层层点开就能瞬间获取结论。
- **手帐风视觉证据披露卡**：普通「静鉴」模式展开后，采用高对比度手帐荧光笔自动圈画字幕/文案中的风险词组，画面异常时配合低干扰暖色高光标出可疑区域；仅配音异常时保持画面洁净不画框。
- **静音友好与无级震动**：默认关闭自动 TTS 语音外放，提供连播页「🔇 静音演示」与设置页 5 档手心试震体验；高危支持“震动 2 秒 → 停顿 1.8 秒 → 未划走再提醒一次”。
- **研发模式专业 HUD**：一键切至「研发」模式即可展开三页签明细（`权重与AI率 | 后期与话术 | OCR/ASR`），直出各分支权重、校准前后 Logit/温度 `T`、Top-3 后期分布与 7 类话术概率。

### 2.2 文本 `v3.5`：抗 ASR 错字 + 词级 AI 荧光笔头（[详细对比报告](reports/v35_text_vs_v34_onnx_audit.json)）

| 同口径压测项目（`@th=0.78`） | 旧版 `v3.4` 端侧模型 | **`v3.5` 端侧 INT8 ONNX (`26.0 MB`, `3.99 ms`)** | `v3.5` PyTorch 全量 |
| :--- | :---: | :---: | :---: |
| **40 条口语探针 · 干净文本召回** | `31.8%` (7/22) | **`81.8%`** (18/22) | **`86.4%`** (19/22) |
| **40 条口语探针 · 无标点 ASR 召回** | `27.3%` (6/22) | **`68.2%`** (15/22) | **`77.3%`** (17/22) |
| **40 条口语探针 · 无标点+同音错字召回** | `22.7%` (5/22) | **`63.6%`** (14/22) | **`72.7%`** (16/22) |
| **40 条口语探针 · 反诈/正常硬负例误报** | `0.0%` | **`0.0%`（三工况零误报）** | **`0.0%`** |
| **独立盲测召回 / FPR** | `85.3%` / `1.0%` | **`91.7%`** / `1.67%`（600 抽样） | **`90.5%`** / `1.80%`（全量 3,647 条，`AUC 0.9915`） |
| **手帐荧光笔自动圈词覆盖（命中诈骗句）** | `23.3%`（错字 `16.3%`） | **`95.27%`**（正常误圈仅 `2.0%`） | **`95.6%`** |

### 2.3 视觉 `v3.5-mid`：修复后期头反教 + 9:19.5 手机竖屏抗误报 + 16×16 伪造热力图（[详细对比报告](reports/v35_vision_vs_v34_onnx_audit.json)）

| 同口径端侧实测（FP16 ONNX） | 旧版 `v3.4` (`41.79 MB`) | **`v3.5-mid` (`41.82 MB`, `44.98 ms`)** |
| :--- | :---: | :---: |
| **本地 10 张真机竖屏截屏 · 识别出正常后期** | `0 / 10`（全报“无明显后期”） | **`9 / 10`**（彻底根治反教 Bug） |
| **本地 10 张真机竖屏截屏 · 触发“正常后期定心丸”** | `0 / 10` | **`2 / 10`**（双门禁严格把关，AI 假图零误放） |
| **真机 AI 假图检出 / 真人截屏红灯误报** | `2 / 2` 检出 / `0 / 7` 误报 | **`2 / 2` 检出**（`88.7%`、`92.2%`） / **`0 / 7` 误报** |
| **合成短视频真机后期召回 / 10 类后期准 / 强度准** | 失效 | **`95.0%`** / **`71.4%`** / **`89.4%`** |
| **验证集通用 AUC / 干净 AUC / UI 误报 / 视频真误报** | — | **`0.9782`** / **`0.9557`** / **`0.0%`** / **`1.97%`** |
| **`16×16` 局部伪造热力图（真图 vs 假图 Top-16%）** | 无 | **`0.1013` vs `0.8115`**（8 倍清晰分离） |

### 2.4 `v3.5.1 → v3.5.3` 真机体验与混剪视频核心突破（[真实 ONNX 消融报告](reports/v35_splice_temporal_ablation.json)）
- **原屏幕上下文语义荧光笔圈词（`v3.5.1–v3.5.2`）**：修复静止聊天/图文页稳帧超时卡死；取消“见词就划”静态词表扫屏，在全屏穿透层逐段落/气泡调用 `v3.5` 文本上下文复核（`~3.5 ms/块`），仅在上下文确认高危的消息内直接用半透明手帐荧光笔圈亮 AI 指认短语，正常文章/科普零误划。
- **SASTE 镜头感知分段鉴伪 + 离线 Burst-Aware 局部突发聚合（`v3.5.3`）**：针对实拍与 AI 交替穿插的混剪视频，引入双域镜头硬切检测（`16×16` 空间布局 + `48-bin` RGB 直方图，`0.59 ms`、`F1 = 96.11%`）、硬切 0 帧 + 软切 2 帧双模分段复位、视频级混剪账本、悬浮窗**片段真伪时间轴色条**与切回实拍瞬时止震。

| 真实部署 `vision_branch_v35_fp16.onnx` 实测消融（`val` 零泄露） | 旧版基线 (`v3.5.2` Median-EMA / P75) | **`v3.5.3` SASTE / Burst-Aware** |
| :--- | :---: | :---: |
| **实时混剪（2,500 条流）· 帧级 F1 / 短 AI 片段检出率** | `0.05%` / `0.08%` | **`95.99%`** / **`100.0%`** |
| **实时混剪 · 切入响应延迟 / 切回实拍拖尾 FPR / 单帧毛刺抑制** | `3.00` 帧 / `0.33%` / `100%` | **`0.22` 帧**（硬切 `0.04`） / **`0.01%`** / **`95.6%`** |
| **离线局部混剪（3,000 视频）· 12.5% / 16.7% / 25% 占比检出** | `0.0%` / `0.0%` / `0.0%` | **`98.0%`** / **`97.8%`** / **`99.0%`** |
| **离线局部混剪 · 综合 F1 / 单帧花屏毛刺误报率** | `38.77%` / `0.0%` | **`99.25%`** / **`0.6%`**（对比 Max `100%` 误报） |

---

## 三、系统全景架构（全离线双轨物理隔离 × 感官代偿输出层）

```mermaid
flowchart LR
    A["跨应用短视频 / 静音连播"] -->|切屏止震 + 稳帧去残影| B["前置门控层<br/>UI海报过滤 & Silero VAD v5"]
    B -->|有效视频帧| C["视觉 v3.5-mid<br/>DINOv2-S FP16 · 41.82 MB<br/>真伪 + 10类后期 + 16×16热力图"]
    B -->|提纯 3s 说话人声| D["声学 v3.1-mid<br/>WavLM-6L MM8 · 76.60 MB<br/>真伪 + 10类声学后期"]
    B -.->|异步慢通道 0ms 阻塞| E["PP-OCRv4 + Paraformer-ASR<br/>滚动字幕 → 文本 v3.5 INT8<br/>风险 + 7类套路 + AI荧光圈词"]
    C --> F["音画真伪独立轨<br/>施密特双阈值迟滞 + 正常后期定心丸"]
    D --> F
    E -.->|架构级物理隔离 · 零串扰| G["话术风控独立轨<br/>词级荧光笔短语提取"]
    F --> H["感官代偿输出层<br/>静鉴模式：两段式胶囊 + 手帐荧光标注 + 50-100%无级语义震动<br/>研发模式：三页签权重 / 概率 / 后期 / ASR 实时 HUD"]
    G --> H
```

---

## 四、全代际同口径实测总榜（`v1.0 → v3.5.0-silentlens`）

完整历史演进复盘与消融实验详见 [docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md](docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md)、[reports/v3_five_gen_leaderboard_blind.md](reports/v3_five_gen_leaderboard_blind.md) 与 [reports/v35_all_models_gate_audit.json](reports/v35_all_models_gate_audit.json)。

| 代际版本 | 核心里程碑 | 视觉能力 | 声学能力 | 文本与感官代偿 | 物理隔离 & 零 `ConvInteger` | 核心权重体积 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `v1.0 → v2.1` | 轻量端侧基线与 64ms 优化 | 轻量 CNN（Blind AUC `0.596`） | 频谱轻量流 | 哈希分词基线 | 逐步演进 | `11–42 MB` |
| `v3.0 → v3.1` | 预训练三模态范式升级 | DINOv2-S + 58 种现代 AI 补盲 | WavLM-6L（盲测 AUC `0.9226` / 未知真人 `0.0%` 误报） | MiniRBT 21k 词表（Blind AUC `0.9898`） | PASS | `144.50 MB` |
| `v3.2.1-mid-vad` | 反视频捷径 + Silero VAD v5 | 13 张实拍 ROI `0/13` 误报，Blind AUC `0.7445` | 噪声/BGM 误报 `0.0% / 4.2%` | 物理隔离双轨 | PASS | `146.64 MB` |
| **`v3.5.3-silentlens` ★** | **SASTE 镜头感知混剪鉴伪 + 上下文原屏圈词 + 感官代偿** | **真机后期 `9/10` + 16×16 热力图 + SASTE 混剪检出 `100%` + 离线 Burst `F1 99.25%`** | **沿用 `WavLM-6L` + `Silero VAD v5`（噪声拦截 100% / BGM 90%）** | **抗错字 ASR 召回 `63.6%+` + 上下文原屏荧光笔 + 片段时间轴 + 切镜瞬时止震** | **PASS (4/4)** | **`146.56 MB`** |

---

## 五、开箱即用：Release APK 下载与端侧开源模型清单

前往 [**GitHub Releases (`v3.5.3-silentlens`)**](https://github.com/sunq67102-dotcom/SilverEye/releases/tag/v3.5.3-silentlens) 即可直接下载已签名的正式版安装包 **`SilentLens-v3.5.3-release.apk`**（内置全套离线鉴伪模型、`PP-OCRv4` 与 `Paraformer-zh-small INT8`，安装后断网开箱即用，无需配置云端 API）。

仓库直接内置全部核心端侧 ONNX 模型与标定文件（`android/app/src/main/assets/models/silvereye/`）：

| 文件 | 作用 | 体积 | `ConvInteger` | 输出张量 |
| :--- | :--- | :---: | :---: | :--- |
| `vision_branch.onnx` | 视觉 `v3.5-mid`（DINOv2-S FP16 + 16×16 热力图） | `41.82 MB` | `0` ✅ | `feat_v`, `logit_source`, `logit_effect`, `logit_strength`, `patch_risk_map` |
| `audio_branch.onnx` | 声学 `v3.1-mid`（WavLM-6L MM8） | `76.60 MB` | `0` ✅ | `feat_a`, `logit_source`, `logit_effect`, `logit_strength` |
| `silero_vad.onnx` | `Silero VAD v5` 人声入口门控 | `2.14 MB` | `0` ✅ | `output`, `stateN` |
| `text_branch.onnx` | 文本 `v3.5`（MiniRBT INT8 + 词级荧光笔头） | `26.00 MB` | `0` ✅ | `feat_t`, `logit_risk`, `logit_fraud_type`, `logit_scene`, `logit_ai_text`, `logit_token_risk` |
| `calibration_v3.json` | Platt 温度缩放与各分支分级阈值配置 | `< 1 KB` | — | `T_vs=2.1`, `T_as=1.4`, `th_text_risk=0.72` |

---

## 六、本地复现训练与 Android 编译指南

### 6.1 模型一键复现（单张 8GB 消费级显卡如 RTX 3050 即可全量跑通）

```bash
# 1. 文本 v3.5：构建零泄露数据集 + 本地训练 (约10分钟) + 端侧 INT8 ONNX 同口径对比
python scripts/v35_build_text_data.py
python scripts/v35_train_text.py --epochs 4 --batch-size 48 --eval-blind
python scripts/v35_compare_text_audit.py

# 2. 视觉 v3.5-mid：自动拉齐 1.94 万张零泄露多源数据集 + 本地 8GB 训练 (约20分钟) + 真机对比
python scripts/v35_prepare_vision_data.py
python scripts/v35_train_vision.py --tiers mid --mid-epochs 10 --local-8gb --num-workers 2
python scripts/v35_eval_vision_eco.py

# （可选）云端单卡三档满血蒸馏 pro -> mid -> lite
bash 04_packed/run_v35_vision_cloud.sh
```

### 6.2 Android 编译与单元测试

```bash
# 补齐第三方离线 OCR / ASR 权重（若首次从源码编译）
python scripts/prepare_android_assets.py

# 运行核心感官代偿与无级震动单元测试 + 构建 Release APK
cd android
gradle testDebugUnitTest assembleRelease
```

---

## 七、科研零泄露铁律与开源合规声明

1. **零泄露硬门禁**：所有盲测集（`blind_test`）、40 条对抗口语探针（`text_adversarial_probes.jsonl`）及本地真机验证截屏（`eco_val`）均通过 `SHA-256`、`64-bit dHash`（汉明距离 ≤ 4）与 `10-gram` 硬隔离，严禁进入训练流程。
2. **隐私安全承诺**：本系统所有推理、字幕转写、OCR 识别与悬浮提示均在手机本地离线完成，不联网上传用户的任何截屏、录音或浏览记录。
3. **开源数据合规**：仓库不直接二次分发第三方原始多媒体数据集，所有数据均通过 `scripts/` 提供的公开下载脚本按原始开源协议在本地或云端按需构建，许可登记见 `00_manifests/licenses/`。
