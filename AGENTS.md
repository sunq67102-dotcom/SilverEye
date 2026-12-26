# AGENTS.md — 静鉴 · SilentLens 项目交接与工程协作规范

> **致所有接手本项目的人类开发者与 AI Agent**：请先通读本文件再改动代码、文档或训练模型。本文件确立项目的**最新官方定位、产品边界、架构红线与实测资产索引**。

---

## 1. 最新产品定位（最高优先级 · 禁止漂移）

- **官方名称**：**静鉴 · SilentLens**（Slogan：**无声之处，明辨真伪**）
- **核心定位**：**面向听障群体与全年龄静音场景的移动端全离线多模态 AI 鉴伪与感官代偿系统**。
- **历史命名说明**：早期立项曾使用 `银龄慧眼（SilverEye）`，GitHub 仓库名 `SilverEye` 与 Android 包名 `com.silvereye.app` 仅作技术向后兼容保留。**所有面向用户的新文案、文档、UI、Release 说明统一以「静鉴 · SilentLens」为准。**

### 重要边界：严禁“过度老年人向”
- **核心人群是全年龄、普适性的**：
  1. **天生及后天听障人士**（在无声状态下观看短视频时无法获取听觉线索，最易遭遇 AI 假配音漏判，或因过度依赖视觉细节而对真实美颜视频产生 29.7% 高误报焦虑）；
  2. **全年龄段静音刷视频用户**（通勤地铁、办公室、图书馆、深夜不方便开外放的大众群体）；
  3. **随年龄增长伴随听力退化的群体**（老年性耳背是听觉受限人群的自然最大基数之一，被系统自然包容，但**绝不把产品狭隘包装为“老年人专用防骗软件”**）。
- **文案与设计原则**：现代、克制、清透、高对比度、无说教感；避免“银龄专用 / 老年机 / 给爸妈用 / 适老化防骗”等窄化标签，统一表达为**听障无障碍、静音浏览、视觉辅助、感官代偿、内容鉴伪**。

---

## 2. 当前版本与端侧四模态模型资产（`v3.5.3-silentlens`）

端侧 100% 离线运行，单份 `onnxruntime-android:1.22.0` 驱动，全部位于 `android/app/src/main/assets/models/silvereye/`，**100% 通过递归全子图零 `ConvInteger` 硬门禁**：

| 模态 / 引擎 | 实际模型版本 | 精度 / 体积 | 核心能力与最新实测突破 |
| :--- | :--- | :---: | :--- |
| **视觉鉴伪** | **`v3.5-mid`** `DINOv2-Small` + `NPRLite` + `16×16` 热力图头 | `FP16` / `41.82 MB` | 修复旧版后期头反教 Bug，真机 10 张截屏后期检出 **`0/10 → 9/10`**、合成短视频后期召回 **`95.0%`**、UI 误报 `0.0%`、新增 `patch_risk_map [B,16,16]` 真假分离度 8× |
| **声学鉴伪** | **`v3.1-mid`** `WavLM-6L` + `SpecAux` | `MM8` / `76.60 MB` | 直读 3s 16kHz 原始波形，真伪 + 10 类声学后期解耦；未知真人盲测 `0.0%` 误报 |
| **人声门控** | **`Silero VAD v5`** | `FP32` / `2.14 MB` | 32ms 帧级人声活动检测，真实环境噪声拦截 `100.0%`、多流派 BGM 拦截 `90.0%` |
| **文本风控** | **`v3.5`** `MiniRBT-h256` + 词级荧光笔头 `logit_token_risk` | `INT8` / `26.00 MB` | 抗无标点/同音错字 ASR 字幕（40 探针错字召回 **`22.7% → 63.6%` ONNX / `72.7%` PT**，FPR 恒 `0.0%`），盲测 AI 荧光笔自动圈词覆盖 **`95.27%`**（旧版硬编码词表仅 `16.3%~23.3%`） |
| **辅助离线引擎** | `PP-OCRv4` + `Paraformer-zh-small INT8` | 随 Release APK 打包 | 屏幕标题/字幕识别 + 静音视频原音轨实时离线字幕转写（不纳入 Git 主仓库，由脚本拉取） |

标定配置见 [`android/app/src/main/assets/models/silvereye/calibration_v3.json`](android/app/src/main/assets/models/silvereye/calibration_v3.json)。

---

## 3. 核心交互与设计规范（双模式：`静鉴 | 研发`）

1. **视觉体系**：严格保持 **白 · 灰 · 清透科技蓝** 平铺内容层（禁止全屏背景模糊或花哨渐变），仅在顶栏分段胶囊、底栏 Dock 与跨应用悬浮窗使用 Glasmio 液态玻璃交互层。
2. **两段式悬浮胶囊**：收起态先呈 AI 真伪程度，紧接着在胶囊上直出核心问题病灶（如 `配音疑似 AI` / `画面疑似伪造` / `正常美颜放心看`）；展开态为轻手帐风证据披露卡 + **AI 词级荧光笔自动圈画**风险短语与字幕对照；研发模式提供三页签 HUD（`权重与AI率 | 后期与话术 | OCR/ASR`）。
3. **无级语义触觉反馈**（`HapticAlertManager.kt`）：AI 风险率 `50%–100%` 无级线性映射马达振幅（`1..255`），绑定 4 套固定辨识节律（仅配音异常声波起伏 / 仅画面异常快门三连 / 音画同假交错重锤 / 高危话术沉稳双敲），高危停顿复震，切视频/点击/待机即刻止震。
4. **“正常后期定心丸”机制**：当画面识别为常规美颜/滤镜/压缩且未达 AI 警戒线时，明确安抚为“正常后期实拍，非 AI 换脸”，直击静音与听障场景下的高误报焦虑。
5. **原屏幕上下文语义荧光圈词（`v3.5.2`）**：严禁静态词表“见词就划”，全屏穿透层仅在整屏上下文高危且单段落/气泡经 `v3.5` 模型复核高危后，才直接于原屏幕文字位置绘制手帐荧光笔圈画。
6. **SASTE 镜头感知混剪鉴伪与局部突发聚合（`v3.5.3`）**：双域镜头硬切检测（`0.59 ms`）+ 硬/软切双模分段复位 + 视频级混剪账本 + 悬浮窗片段真伪时间轴色条 + 切回实拍瞬时止震；离线视频采用 Burst-Aware 局部连续突发聚合替代 P75/均值（实测消融见 `reports/v35_splice_temporal_ablation.json`）。

---

## 4. 不可违背的工程与科研红线

1. **科研零泄露铁律**：绝不允许 `blind_test`、`regression`、`02_cleaned_v3/eco_val`（真机截屏）或 `03_splits_v3/text_adversarial_probes.jsonl`（40 条探针）进入任何训练集。所有数据构建脚本必须保留 `SHA-256` + `dHash` / `10-gram` 硬断言。
2. **架构级双轨物理隔离**：音画真伪轨与文本话术风险轨必须保持数学物理隔离，严禁让文本特征 `f_t` 反向污染音画 AI 评分。
3. **端侧零 `ConvInteger` 门禁**：任何导出进 Android 的 ONNX 模型，必须通过递归全子图遍历验证 `ConvInteger == 0`。
4. **`DINOv2` 视觉禁用 `mm8` 动态量化**：实测 `DINOv2 mm8` 会导致视频域严重退化，端侧视觉必须坚持 `FP16`。
5. **存储与安全红线**：
   - 本地大数据集、缓存、`.pt` 训练权重一律留在 `D:\SilverEye-Workspace\` 且保持在 `.gitignore` 内，**绝不提交 `.pt`、`.tar`、`.apk`、`.jks`、`keystore.properties` 到 Git**；
   - Android 正式签名 Release APK 与开源模型权重通过 **GitHub Releases** 分发。

---

## 5. 快速开发、复现与构建命令

### 5.1 模型训练与离线验收（本机 RTX 3050 8GB 可直接全量运行）
- **文本 `v3.5` 数据构建 + 训练 + 端侧 INT8 ONNX 同口径压测**：
  - `python scripts/v35_build_text_data.py`
  - `python scripts/v35_train_text.py --epochs 4 --batch-size 48 --eval-blind`
  - `python scripts/v35_compare_text_audit.py`
- **视觉 `v3.5-mid` 数据构建 + 本地 8GB 训练 + 端侧 FP16 ONNX 真机对比**：
  - `python scripts/v35_prepare_vision_data.py`
  - `python scripts/v35_train_vision.py --tiers mid --mid-epochs 10 --local-8gb --num-workers 2`
  - `python scripts/v35_eval_vision_eco.py`
  - 云端三档满血（`pro -> mid -> lite`）一键启动：`bash 04_packed/run_v35_vision_cloud.sh`

### 5.2 Android 编译、单测与 Release 验签（Windows 工作站环境）
- 环境变量：`JAVA_HOME=D:\dev\jdk-21`、`ANDROID_HOME=D:\dev\android-sdk`、`GRADLE_USER_HOME=D:\dev\gradle-home`
- 单元测试：`gradle testDebugUnitTest`（`android/app/src/test/java/com/silvereye/app/SilentLensUnitTest.kt`）
- 正式签名打包：`gradle assembleRelease`（产物位于 `android/app/build/outputs/apk/release/app-release.apk`，发布前需经 `apksigner verify`）

---

## 6. 核心文档与脚本索引

- 项目主页：[README.md](README.md)
- 感官代偿与交互规范：[docs/ACCESSIBILITY_SENSORY_COMPENSATION_SPEC.md](docs/ACCESSIBILITY_SENSORY_COMPENSATION_SPEC.md)
- 文档总索引：[docs/README.md](docs/README.md)
- 历史演进档案（`v1.0 → v3.2.1`）：[docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md](docs/PROJECT_EVOLUTION_v1.0_to_v3.2.1.md)
- 最新 `v3.5` 验收与消融报告：`reports/v35_all_models_gate_audit.json`、`reports/v35_text_vs_v34_onnx_audit.json`、`reports/v35_vision_vs_v34_onnx_audit.json`、`reports/v35_splice_temporal_ablation.json`（复现脚本：`scripts/eval_v35_splice_ablation.py`）
