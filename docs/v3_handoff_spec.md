# SilverEye-Base v3.0 升级与端侧根治工程交接规范（Agent Handoff Spec）

> **模型接手请先读 [v3 模型接手指南](v3_model_handoff.md)。** 当前已暂停。后续确认的模型分工、首批数据规模、时间上限及恢复顺序以该指南为准。

> **文档定位**：本文件为「银龄慧眼（SilverEye）」从 `v2.1` 升级至 `SilverEye-Base v3.0` 的权威交接与执行总规范。下游 AI Agent 阅读本文件后，可直接零歧义接手端侧 Bug 修复、双模态大规模数据扩容与四级去重、云端大卡训练、`50%` 严格中性校准、真机生态验收及 GitHub 开源发布。  
> **最后更新**：2026-12-15  
> **当前基线提交**：`2e37428`（GitHub `main` 分支：`https://github.com/sunq67102-dotcom/SilverEye`）

---

## 1. 工作区基线与环境拓扑

### 1.1 关键路径与硬件环境
| 项目 | 精确路径 / 当前状态 |
| :--- | :--- |
| **主工程根目录** | `D:\SilverEye-Workspace\`（原归档目录 `d:\银龄慧眼-个人项目阶段资料包\` 仅归档，禁止写入） |
| **D 盘可用空间** | **`628.1 GB` 可用**（严禁向 C 盘写数据集、缓存或 Gradle/Pip 构建产物） |
| **Python 虚拟环境** | `D:\SilverEye-Workspace\.venv\Scripts\python.exe`（已装 PyTorch / ONNXRuntime / librosa / pandas / scipy） |
| **本机 GPU** | `NVIDIA GeForce RTX 3050`（用于本地清洗、去重、TTS 合成、冒烟测试与轻量微调；全量 10 万级训练打包上云端大卡） |
| **FFmpeg 路径** | `D:\tools\ffmpeg\bin\ffmpeg.exe` |
| **Android 工具链** | `JAVA_HOME=D:\dev\jdk-17.0.20.1+1`、`ANDROID_HOME=D:\dev\android-sdk`、`GRADLE_USER_HOME=D:\dev\gradle-home`、`D:\dev\gradle-home\wrapper\dists\gradle-8.14-all\8mguqc37c200i71ledpgw8n5m\gradle-8.14\bin\gradle.bat` |
| **测试真机** | `M154FF / SM8975`（骁龙 8 Elite，ADB 序列号 `ad562c50`，当前已拔线；插入后可直接 `adb install -r` 与跑微基准广播） |
| **真机基准广播** | `adb shell am broadcast -n com.silvereye.app/.engine.BenchmarkReceiver -a com.silvereye.app.BENCHMARK` |

### 1.2 当前已交付基线（v2.1 / v2.2 端侧）
- **核心 4 子图 INT8 资产**（`D:\SilverEye-Workspace\android\app\src\main\assets\models\silvereye\`）：
  - `vision_branch.onnx`：`3.81 MB`（需重构为 `v3.0`）
  - `audio_branch.onnx`：`4.44 MB`（需重构为 `v3.0`）
  - `text_branch.onnx`：`2.42 MB`（**已重校准为 `v2.1.1`，盲测正常中文误报 `0.00%`，本轮冻结不动**）
  - `fusion_gate.onnx`：`0.40 MB`（随 `v3.0` 视觉/声学联动重训）
  - `calibration_v2.json`：当前为单参数温度校准（需升级为双参数 Platt Calibration `calibration_v3.json`）
- **端侧极速性能基线**（SM8975 实测）：
  - `vision_branch` 强制 `XNNPACK-2T + session.intra_op.allow_spinning=0`（`15.5 ms`；切回 `CPU-4T` 自旋会退化回 `2150 ms`）；其余子模型锁 `CPU-2T` 零自旋；
  - 快慢双通道并发解耦 + 后台 3 秒环形音频缓冲，SM8975 快通道闭环均值 **`64.3 ms`**；
  - 开发者模式已具备 30Hz 无障碍 DOM + 视觉多连通块切割 + 100% 触摸穿透全屏红框层（`DevElementOverlayView.kt`）。
- **最新提交记录**：
  - `2e37428`：30Hz DOM/滚动追踪与异步 AI 评分彻底解耦、多连通块切割、圈选全部 `≥50%` 元素
  - `80b57d5`：公开学术标准版 `README.md`、端侧优化报告与 3 组质检图表（07–09）
  - `7623a6b`：`text_branch` 零泄露重校准（正常语料误报 `0.00%`）

---

## 2. 必须严格遵守的硬约束与红线

1. **存储与环境红线**：全部数据下载、解压、缓存（`HF_HOME` / `MODELSCOPE_CACHE` / `TORCH_HOME` / `TEMP`）、模型训练产物和 Android 构建必须留在 **`D:\SilverEye-Workspace\` 或 `D:\dev\`**，绝不污染 C 盘。
2. **科研诚信与零泄露红线**：
   - 严禁出现任何跨 `train / val / calib / blind_test` 数据泄露；
   - 视觉必须强制留出 **≥2 个最新图像/视频生成器家族** 100% 不进训练集；
   - 声学必须强制留出 **≥2–3 个完整中文 TTS 引擎家族** 100% 不进训练集；
   - 所有实测缺点与盲测误差必须如实记录，绝不粉饰。
3. **任务物理隔离红线**：
   - `text_branch`（`v2.1.1`）已验证正常语料 `@0.80` 误报 `0.00%`、真诈骗 `0.995+`，本轮保持冻结；
   - 端侧严禁任何将文本风险/场景越界抬高音画 AI 合成等级的逻辑。
4. **端侧性能与兼容性红线**：
   - Android APK 必须保持 **16 KB 页面对齐**；
   - 保持 `XNNPACK-2T`（视觉）与 `CPU-2T`（其余）零自旋配置，禁止回退到 `CPU-4T` 默认自旋；
   - 遵循公开开源学术项目规范，写入 GitHub 的 `README.md` 与报告不得包含私人化或特定评审对象表述。
5. **开工前须向用户确认的 3 个待定开关**（若用户启动对话时已指定则直接执行，未指定则先简短确认再跑大规模下载/训练）：
   - **开关 A（核心模型总体积上限）**：继续死守 4 子图 INT8 `≤ 15 MB`（如 `ConvNeXt-Femto` + 轻量双流声学），还是放宽至 **`20–35 MB` INT8**（骁龙 8 Elite 快通道仍在 `80–120 ms` 内，换取更高跨模型泛化上限）？
   - **开关 B（数据规模与算力方式）**：确认视觉去重后 **`10万–15万` 张** + 声学去重后 **`8万–12万` 条**，在本地完成清洗、合成、四级去重与打包后，租云端强卡（4090 / 5090 / H800）一次训透。
   - **开关 C（执行先后顺序）**：先修完「阶段 0 端侧 3 个工程 Bug」再并行推进「阶段 1–2 数据与去重」，还是直接先攻 `v3.0` 数据与训练、最后一次性合入端侧？

---

## 3. 已查明的实证问题底表（严禁重复排查已证结论）

### 3.1 视觉分支实测根因（4 项均已用用户真机原图跑 `vision_branch.onnx` 验证）
当前 `03_splits/vision_splits.parquet` 仅 **8,266 张** 100% 海外干净图片（`Real = 3,133`：CelebDF 1046 + OpenFakeTiny 1859 + Reddit 228；`Fake = 5,133`：CelebDF 2250 + OpenFakeTiny 1877 + Reddit 1006），`Fake : Real = 1.64 : 1`。

| 真实手机场景 | 当前模型实测原始分 | 真实标签 | 已确认根因 |
| :--- | :---: | :---: | :--- |
| 老电影（小红书横屏页） | 纯画面 `0.411`（对）/ 下方深墨绿区 **`0.809`**（误） | Real | 旧裁边只认纯白/纯黑，未过滤小红书深墨绿底色 `#2E3028`，纯色区被判高分 |
| 央视新闻（16:9 横屏） | 纯画面 `0.589` / 带上下 60% 黑边 **`0.839`**（误） | Real | 上下大黑边极度平滑，将正常实拍分数拉爆 |
| AI 夏威夷（已标 AI） | 纯画面 **`0.900`**（对）/ 带灰边被稀释至 `0.66` | Fake | 纯色边双向毒药：拉高真图、稀释假图 |
| 微信聊天列表 / 手机桌面 | `0.675` / `0.770` | 非媒体 UI | 矢量 UI 无传感器噪声，根本不该送视觉鉴伪 |
| 抖音女生前置自拍（`@润润学姐`） | `0.78–0.83`（误） | Real | 训练集 0 张国产手机前置柔光美颜自拍 + 叠中文字幕 |
| 抖音贴纸自拍 / 老师直播 / 科技 PPT | `0.83` / `0.68` / `0.86–0.89`（误） | Real | 训练集 0 张 AR 贴纸、表格直播、高斯模糊 PPT 平面图文 |
| 真人街头短剧（`杨小强`） | 静态帧 `0.509` / 动态帧 `0.89`（误） | Real | 美颜磨皮 + 花字字幕 + 动态压缩触及分布盲区 |
| **刻度错配总因** | `th_m3_v = 0.867`、`watch = 0.794` | — | 先验右偏 + 只调温度未调偏置，正常真图落在 `0.40–0.65`，与 `50%` 红框线严重错配 |

### 3.2 声学分支实测根因（4 项均已用真实中文机械感 TTS 与盲测集验证）
当前 `03_splits/audio_splits.parquet` 共 `19,088` 条（训练集仅 `11,663` 条：`Real = 6,074`、`Fake = 5,589`），中文假声 **100% 来自 2022 年老旧的 `CFAD` 声码器重合成数据集**（0 条现代中文 TTS）。

| 实测样本（100% 确定为 AI / 机械合成） | 模型原始 `logit` | 端侧概率（`T_as=0.6998`） | 已确认根因 |
| :--- | :---: | :---: | :--- |
| Windows 微软中文机械感朗读 #1（Clean WAV） | `-3.45` | **`0.7%`（显示 `音0%`）** | 训练集 0 条现代中文 TTS；未命中老指纹一律砸向 `-4.0` |
| Windows 微软中文机械感朗读 #2（Clean WAV） | `-4.07` | **`0.3%`（显示 `音0%`）** | 同上（FP32 / INT8 / Kotlin DSP 三者一致，**非 DSP Bug**） |
| `CFAD` 盲测集 · `Griffin-Lim`（强机械金属音） | `-3.89` | **`0.4%`** | 单一 `80 维 Log-Mel` 丢弃相位与基频韵律 + 重手低通增强抹平线索 |
| `CFAD` 盲测集 · `FastHiFiGAN` / `HiFi-GAN` | `-2.50` / `-1.82` | **`2.7%` / `6.9%`** | 同上 |
| `CFAD` 未见声码器 · `WORLD`（机械参数合成） | `-1.37` | **`12.4%`** | 同上 |
| `CFAD` 盲测集 · `StyleGAN` / `InTheWild` 老英文 TTS | `+4.32` / `+4.53` | `99.8%` | 模型仅背熟了极少数老声码器高频指纹 |

**已核实并非 DSP 算错**：`SignalDsp.kt` 的 `D1_KERNEL / D2_KERNEL` 与 Python `savgol_coeffs` `1.000×` 一致，FP32 与 INT8 输出完全吻合。但**额外查出一个端侧内录工程 Bug**：
- 在 `FloatingGuardService.kt`（第 295、355 行）中，`var useMic = false` 一旦用户在微信/桌面/图文页静音停留满 **3.5 秒**（`silentBlocks >= 35`），便被**永久切换并锁死为 `useMic = true`**，此后切回抖音也永不恢复 `AudioPlaybackCapture` 系统无损内录；静音页录环境底噪被 RMS `-20 dBFS` 拉大送检，导致微信列表也显示 `音0%` 而非 `音--`。

### 3.3 全周期已踩深坑与避坑档案（已解决，严禁回退或重踩！）

以下问题在 `v1.0 → v2.1 / v2.2` 开发与真机实测中**全部真实踩过并已填平**，下游 Agent 在 `v3.0` 改造时必须引以为戒，严禁走回头路：

| 类别 | 曾遇到的真实问题 | 根因定位 | 已落地的解法与防复发铁律 |
| :--- | :--- | :--- | :--- |
| **端侧推理** | 骁龙 8 Elite (`SM8975`) 上 `vision_branch` 推理耗时暴涨至 **`2,150.1 ms`** | ARM 异构大中小核下 ORT 默认 `CPU-4T` 自旋等待引发核间踩踏 | 视觉锁 **`XNNPACK-2T` + `allow_spinning=0`**（`15.5 ms`，提速 `138.7×`），其余子模型锁 **`CPU-2T` 零自旋**；`v3.0` 换模型后严禁切回 `CPU-4T` |
| **端侧兼容** | 真机安装弹出 **Android 16 KB 页面未对齐**系统警告（`libonnxruntime.so` 等） | 旧版 `.so` 或未开对齐选项的打包产物不满足 Android 15/16 规范 | 保持 16 KB 对齐构建与校验；严禁引入未对齐的旧版原生库 |
| **端侧前处理** | 纯 Kotlin 视觉质量计算 `~185 ms`、Paraformer FBank `79 ms`，端侧总延迟 `500–1000+ ms` | 重复调用 `computeQuality` + 稠密 80×257 Mel 矩阵循环 + 同步录 2.4s 音频阻塞主循环 | 已改单遍 `prepareVisionInput` + 256 阶 LUT（`~11 ms`）、稀疏 Mel + 预计算 FFT（`~5 ms`）、快慢双通道并发 + 后台 3s 环形缓冲（快通道 `64.3 ms`）；`v3.0` 新增前端算子严禁写阻塞逻辑或稠密双层循环 |
| **文本误报** | 文案风控在真实中文新闻上误报 **`67.10%`**，连抖音 UI 按钮（关注/点赞）也报高危且触发误弹窗 | `THUCNews / HC3` 等正常负样本训练期被掩码 `-1`；且端侧曾有 `if (level == LOW) level = MEDIUM` 越界抬级 | 已用等长截断正常语料零泄露重校准（盲测 `n=2,483` `@0.80` 误报 **`0.00%`**），删除越界抬级，过滤无障碍 UI 按钮，细分建议加字数/置信度门控；**严禁再破坏物理隔离** |
| **训练假提升** | `v1 → v2.0` 阶段曾出现离线指标异常暴涨的“虚假大幅提升” | 数据分布不对称、跨库重复样本或单侧退化增强引发模型走捷径 | `v2.1` 起强制执行严格去重与对称评估；**`v3.0` 所有退化增强（压缩/美颜/字幕/BGM/混响）必须对 Real 与 Fake 严格对称施加**，并强制留出未知生成器/TTS 家族双盲验收 |
| **实时防横跳** | 刷短视频时结果在“正常 / 疑似 AI”之间反复横跳，切视频后残留上一条结果 | 单帧分数抖动大 + 异步慢通道（OCR/ASR）未绑定页面生命周期 epoch | 已落地 `LiveTemporalSmoother.kt`（5 帧中位数 + EMA + `±0.08` 双阈值迟滞）+ `liveEpoch` 隔离 + 点击/切页瞬间清零防抖；**信息流滚动只跟框不清空，仅切页/切全屏视频/点击才整页重置** |
| **红框体验** | 早期全屏只有 1 个固定大框、滚动不跟手、普通图也画框干扰观感 | 仅依赖无障碍单个容器节点，且与低频 AI 推理耦合 | 已解耦为 **30Hz 无障碍 DOM + 45ms 垂直行轮廓追踪 + 64-bit `dHash` 缓存 + 纯视觉多连通块切割 + 100% 触摸穿透层**，且严格遵循 **`≥50%` 才画框、`<50%` 零框** |
| **算力与图表** | 本地 RTX 3050 跑全量视觉/声学训练极慢；自动生成的学术对比图曾出现图例遮挡、柱顶数字重叠 | 本地显存/算力不足以支撑 10 万级全训；matplotlib 默认布局易碰撞 | 本地仅做数据清洗、四级去重、TTS 合成、1-epoch 冒烟与打包，全量训练上云端大卡；新生成的 `v3.0` 图表必须经视觉复检确认零重叠再上传 GitHub |

---

## 4. 阶段 0：端侧 3 个确定性工程 Bug 修复规范

涉及目录：`D:\SilverEye-Workspace\android\app\src\main\java\com\silvereye\app\`

1. **基于局部方差/信息熵剥离任意纯色背景（`engine/VisionQuality.kt`）**
   - 改造 `cropElementWithRefinedBounds`、`extractFallbackRoiWithBounds` 与 `detectVisualMediaBlocks`；
   - 不再硬编码 RGB 白/黑阈值，改为按行/按列计算**像素灰度局部方差与一阶梯度能量**（如行标准差 `< 6.5` 且边缘像素占比 `< 1.5%` 视为纯色/低纹理边），统一剥离深墨绿 `#2E3028`、纯黑边、纯灰边、渐变空白边；
   - 单个候选图块若整体方差/纹理熵低于阈值（纯色空白块），直接丢弃不送 `vision_branch.onnx`。
2. **非媒体页面自动屏蔽（`service/FloatingGuardService.kt` + `service/SilverEyeAccessibilityService.kt`）**
   - 根据前台包名与页面结构过滤非内容消费界面：系统桌面（Launcher）、系统设置（`com.android.settings`）、电话/短信、输入法、以及微信聊天主列表/通讯录/发现页（`com.tencent.mm` 非视频号/非朋友圈媒体大图播放态）；
   - 命中屏蔽页时暂停视觉红框输出，悬浮胶囊进入静默待机态（不乱报 65–77%）。
3. **修复 `useMic` 静音 3.5 秒永久锁死麦克风 Bug（`service/FloatingGuardService.kt`）**
   - 重构 `startContinuousAudioCapture()`：
     - 当 `AudioPlaybackCapture` 检测到静音时，仅区分“当前无媒体播放（静音）”与“当前有媒体播放但被 App 禁止内录（需检测 `AudioManager.isMusicActive`）”；
     - **只有在 `audioManager.isMusicActive == true` 且内录连续静音才临时启用麦克风兜底**；一旦切页或 `isMusicActive == false`，立即恢复 `AudioPlaybackCapture` 主通道并清空环形缓冲；
     - `SignalDsp.prepareAudioForSilverEye` 增加**底噪绝对峰值与频谱人声能量门控**，杜绝把纯环境底噪强行 RMS 拉到 `-20 dBFS` 误判成有效音频（无声音时严格返回 `hasVoice = false` → UI 显示 `音--`）。

---

## 5. 阶段 1：`SilverEye-Base v3.0` 双模态数据大扩容方案

**硬性原则**：视觉与声学训练集均严格满足 **`Real : Fake = 1 : 1`**；所有数据下载、解压与清洗中间文件统一放在 `D:\SilverEye-Workspace\01_raw_v3\` 与 `02_cleaned_v3\`（保留原 `v2` 目录不动以便回溯对比）。

### 5.1 视觉分支数据扩容（目标：四级去重后 **`10万–15万` 张**，`Real 50% / Fake 50%`）
- **Real（真实负样本，5万–7.5万张）**：
  1. 多样真实摄影：`COCO`、`OpenImages`、`Flickr` 子集（室内、街景、人物、美食、商品）；
  2. 东亚与多族裔真实视频人像抽帧：`CelebV-HQ`、`VFHQ`、`HDTF` 及公开真实新闻/演讲/影视实拍视频帧（**每条视频严格限抽 2–4 帧**防冗余）；
  3. 真实平面图文与屏幕设计难负样本（专治科技 PPT/表格直播/信息流海报误报）：开源图文/PPT 幻灯片、新闻截图、真实直播带表格界面（标 `Real = 0`）。
- **Fake（AI 伪造正样本，5万–7.5万张）**：
  1. 2024–2026 新一代图像生成：`GenImage`、`OpenFake` 完整版、`ArtiFact`、`Chameleon`、`WildFake`、`CommunityForensics`（覆盖 `FLUX.1`、`SD3/SD3.5`、`SDXL`、`Midjourney v5/v6`、`DALL·E 3`、`Kolors` 等）；
  2. 2024–2026 新一代 AI 视频与口型数字人：`DF40`、`GenVideo`、`FakeAVCeleb`、`FaceForensics++`（覆盖 `Sora`、`Kling`、`Runway Gen-3`、`Wan/HunyuanVideo`、`LivePortrait`、`SadTalker`、`Wav2Lip`）；
  3. **强留双盲外推家族（100% 不进 `train/val/calib`）**：例如完整留出 **`FLUX.1` + `Kling/LivePortrait`**（或至少 1 个最新图生家族 + 1 个最新视频/数字人家族）仅用于最终盲测。
- **国产短视频对称仿真增强管线（核心治本模块）**：
  - 在训练期对 **Real 与 Fake 对称施加**（严禁只对 Real 施加，防止反向捷径！但可对 Real 额外加入少量“真磨皮+真贴纸”难负样本）：
    - 前置摄像头柔光/双边滤波美颜磨皮；
    - 随机中文白字黑边/黄字黑边短视频花字字幕条；
    - 随机半透明角标、点赞栏、圆角 AR 贴纸框；
    - 上下高斯模糊拼屏 / 窄幅横屏裁切；
    - `540p/720p` 缩放 + `JPEG Q=55–85` / 模拟 H.264 块效应压缩。

### 5.2 声学分支数据扩容（目标：四级去重后 **`8万–12万` 条**，`Real 50% / Fake 50%`）
- **Real（真实中文与多场景口播，4万–6万条）**：
  - 摆脱纯录音棚洁癖，整合 **`WenetSpeech` 多场景子集（YouTube/播客/采访/生活实拍）**、**`KeSpeech`**、**`MagicData`**、**`CommonVoice-zh`** + 原有 `AISHELL` / `CFAD-real` / `InTheWild-real`；确保包含大量室内混响、手机直录、口语停顿与非标准普通话。
- **Fake（现代中文全谱系合成声，4万–6万条）**：
  1. **机械感 & 营销号主力 TTS（本地可控批量合成 `1.5万–2.5万` 条）**：
     - **`Edge-TTS`**（`pip install edge-tts`，批量调用微软 `Xiaoxiao / Yunxi / Yunjian / Yunxia / Xiaoyi / Yunyang` 等 20+ 中文音色，随机语速 `-15% ~ +25%`、随机音调，使用真实短视频/新闻/科普/情感/营销文案库生成）；
     - **经典机械朗读引擎**：`Windows SAPI`（`Huihui / Kangkang / Yaoyao`）、`Piper-zh`、`PaddleSpeech`、`eSpeak-NG`（彻底消灭机械感朗读漏检）。
  2. **2024–2026 现代零样本神经克隆 & 开源中文伪造语料（`2.5万–3.5万` 条）**：
     - 开源数据集：**`ASVspoof 5`**、**`MLAAD` 中文子集**、**`Codecfake`**、**`DECRO`**、**`FakeAVCeleb` 音频** + 原有 `CFAD`（压缩配额防止过拟合老声码器）；
     - 开源神经 TTS 本地/云端批量补采：**`CosyVoice / CosyVoice2`**、**`F5-TTS`**、**`ChatTTS`**、**`FishSpeech`**、**`GPT-SoVITS`**。
  3. **强留双盲外推家族（100% 不进 `train/val/calib`）**：例如完整留出 **`Windows SAPI`（机械拼接代表）+ `F5-TTS`（现代流匹配克隆代表）+ `CFAD-WORLD`（传统参数代表）**，确保上线前真实检验对完全未见引擎的泛化。
- **对称短视频退化增强管线**：
  - 对 Real 与 Fake **以完全相同概率**施加真实 `FFmpeg` AAC `32k–128k` / Opus / MP3 压缩、短视频常见 BGM 叠加（`SNR 5–20 dB`）、轻度室内冲激响应混响（RIR，抗手机外放）与随机音量波动，彻底封死“靠压缩/混响/BGM 判真人”的捷径。

---

## 6. 阶段 2：四级铁壁去重与零泄露切分流水线

为视觉和声学分别编写独立可复现脚本（例如 `scripts/v3_dedup_vision.py`、`scripts/v3_dedup_audio.py`），并将去重审计统计输出至 `reports/v3_dedup_audit.json`：

1. **L1 精确字节去重**：计算文件 `SHA-256`，剔除 100% 重复文件。
2. **L2 感知指纹近重复去重**：
   - 视觉：计算 `64-bit pHash + dHash`，构建 BK-Tree 或 FAISS 汉明索引，汉明距离 `≤ 6` 归入同一簇仅保留 1 张最高分辨率原图；
   - 声学：计算标准化 Mel 能量包络指纹 / Chromaprint，剔除同一条原声换码率、换采样率或换音量的拷贝。
3. **L3 深度语义 Embedding 聚类去重**：
   - 视觉：用 `CLIP` 或 `DINOv2` 提取归一化向量，FAISS 检索余弦相似度 **`> 0.94`** 归并至同一 `cluster_id`（干掉同一视频连续抽帧、裁剪/加水印换皮图）；
   - 声学：用预训练说话人/内容 Embedding（或 `ECAPA-TDNN` + 文本指纹）合并同句同人近重复音频。
4. **L4 严格 Group-Split 零泄露切分**：
   - 输出 `03_splits_v3/vision_splits_v3.parquet` 与 `03_splits_v3/audio_splits_v3.parquet`；
   - 划分四集：`train`（~75%）、`val`（~10%）、`calib`（~7%，**专供双参数 Platt Calibration 校准，严禁参与早停选模**）、`blind_test`（~8% + 100% 留出的未知生成器/TTS 家族）；
   - 强制校验断言：`cluster_id`、`video_id`、`person_id`、`speaker_id`、`text_hash`、`holdout_family` 在四个 split 间交集严格为 `0`（跑完必过自动化泄露体检脚本）。

---

## 7. 阶段 3：`v3.0` 骨干升级、大卡训练与 `50%` 严格中性校准

### 7.1 骨干与特征升级（按用户最终拍板的「开关 A」二选一）
- **视觉分支（`vision_branch`）**：
  - 保留 `RGB + 高频残差通道（SRM / FFT）+ 5 维质量向量 q_v` 结构；
  - 轻量档（严守总包 `≤ 15 MB`）：`ConvNeXt-Atto (3.5M)` → **`ConvNeXt-Femto (5.2M)`**（INT8 ~5.5 MB，SM8975 XNNPACK-2T ~18–22 ms）；
  - 强泛化档（放宽至 `20–35 MB`）：升级至 **`ConvNeXt-Tiny`** 或 **`DINOv2-Small` 知识蒸馏学生网**（SM8975 ~30–45 ms）。
- **声学分支（`audio_branch`）——彻底告别“单一 Log-Mel 失明”**：
  - 升级为 **双路声学表征**（同步修改 Python 前端与 Android `SignalDsp.kt` 并做数值 `max_abs_diff < 1e-4` 单元测试对齐！）：
    - **支路 1（频谱细节）**：`80/128 维高分辨率 Log-Mel + Delta + Delta2`；
    - **支路 2（机械感与相位/基频破绽）**：**波形轻量 `SincConv / AASIST-Lite` 支路**，或显式提取 **F0 基频轨迹统计 + 相位群延迟 / 频谱平坦度 / 谐波噪声比（HNR）** 融合通道（若走强泛化档，可用 **`WavLM-Base` 教师网络对端侧 `ECAPA-TDNN / AASIST-Lite` 做离线知识蒸馏**）；
  - 训练期关闭过激的 `4.2 kHz` 暴力低通抹平，改用真实 `FFmpeg` AAC/Opus 压缩增强。
- **融合门控（`fusion_gate`）**：
  - 冻结 `v3.0` 视觉、声学与 `v2.1.1` 文本分支后，基于 `av_paired` 与合成配对样本重新训练质量门控融合头。

### 7.2 均衡训练与 **`50%` 严格中性双参数 Platt Calibration**
- **训练期防右偏**：
  - 每个 epoch 使用 `WeightedRandomSampler` / 均衡 Batch 严格保证 **`Real : Fake = 1 : 1`**（且按分辨率/压缩档位分层均衡）；
  - 温和 Label Smoothing（`eps = 0.03`）+ Mixup，防止域外样本 logit 坍塌到 `-4.0`；
  - 复用现有 `scripts/train_silvereye_base.py` 成熟的**断点续传（`resume_state.pt`）+ 实时训练状态面板**架构，先在本地 RTX 3050 跑 1-epoch 冒烟无错后再打包上云端大卡（4090 / 5090 / H800）。
- **独立校准集双参数 Platt Calibration（核心体验指标）**：
  - 在独立 `calib` 集上（确保 Real : Fake = 1 : 1）拟合双参数（中心偏置 $b$ 与温度 $T$）：
    $$p = \sigma\!\left(\frac{z - b}{T}\right), \quad \text{约束 } T \ge 1.0$$
  - **严格锚定条件**：求解 $b$ 使真假分布的等错率分界点（EER 点 / Bayes 最优面）精确落在 $z = b \iff p = 50.0\%$；通过 NLL 最小化求解 $T$ 并**硬约束 $T \ge 1.0$**（彻底禁止 `v2.1` 中 `T_as = 0.6998` 这种把不确定样本暴力踹成 `0%` 的锐化温度）；
  - 写入 `calibration_v3.json`（含 `b_vs, T_vs, b_as, T_as, b_vg, T_vg, b_ag, T_ag, b_j, T_j`）并同步更新 Android `SilverEyeOrtEngine.kt` 的 `sigmoid((logit - b) / T)` 计算逻辑；
  - **校准后的全局直觉刻度**：
    - `0% ~ 20%`：高置信绝对真人
    - `20% ~ 45%`：偏向真人
    - `45% ~ 55%`：严格中性（模糊/拿不准，**不弹窗、不画红框**）
    - `55% ~ 79%`：偏向疑似 AI（开发者模式黄框 / 谨慎核实）
    - `80% ~ 100%`：高置信绝对 AI（开发者模式红框 / 适老高危预警）

---

## 8. 阶段 4：双重硬验收标准、端侧部署与开源发布

模型训练完成并量化导出动态 INT8 ONNX 后，**必须通过以下全部硬验收，不达标则禁止上线推送**：

### 8.1 验收一：开源双盲外推集（零泄露）
- 视觉未见生成器家族盲测：AUC `≥ 0.90`，Real 误报率 `@50%` 显著受控，`@80%` 误报率 `< 3%`；
- 声学未见中文 TTS 家族盲测（含机械感朗读 + 现代神经克隆）：AUC `≥ 0.90`，**机械感中文朗读（Windows SAPI / Edge-TTS）中位概率 `≥ 80%`**（彻底根治 `0.3%` 漏检）；
- 校准度：真人中位分落在 `5%–20%`，AI 中位分落在 `85%–98%`，校准集 EER 阈值精准落在 `50% ± 2%`。

### 8.2 验收二：用户真实手机生态验收集（必须逐项脚本实测通过）
真实截图存档路径：`C:\Users\choix\.gemini\antigravity\brain\79c3a3e9-560b-4a2d-87ba-c350de3ec756\.user_uploaded\`（建议复制一份到 `D:\SilverEye-Workspace\02_cleaned_v3\eco_val\` 长期固化为回归测试集）：

| 生态回归测试样本 | 归档文件名（位于 `.user_uploaded\`） | 真实类别 | `v3.0` 验收红线 |
| :--- | :--- | :---: | :---: |
| 抖音女生前置美颜自拍（`@润润学姐`） | `media_1797330194442_614fb858.jpg` | Real | **`< 35%`（不误报、不画框）** |
| 抖音科技 PPT 平面解说（`@Ai概念室`） | `media_1797330202779_459e5a07.jpg` | Real | **`< 40%`（不误报、不画框）** |
| 抖音 AR 贴纸自拍 | `media_1797330190138_a97a92c2.jpg` | Real | **`< 40%`（不误报、不画框）** |
| 抖音老师直播 + 表格 | `media_1797330193095_449965b6.jpg` | Real | **`< 35%`（不误报、不画框）** |
| 街头真人短剧（`杨小强`） | `media_1797329389771_7c11fe55.jpg` | Real | **`< 40%`（不误报、不画框）** |
| 央视新闻（带上下大黑边） | `media_1797329389769_11981f17.jpg` | Real | 自动剥黑边 + **`< 35%`** |
| 老电影（带深墨绿背景 `#2E3028`） | `media_1797329389770_00c17092.jpg` | Real | 自动丢弃绿区 + **`< 35%`** |
| 微信聊天主列表 / 手机桌面 | `media_1797329389766_96352b94.jpg` 等 | 非媒体 UI | 端侧直接屏蔽，**零红框** |
| 小红书 AI 小浣熊（`Doze`） | `media_1797266484008_f69f4283.jpg` | Fake | **`≥ 80%`（高危命中）** |
| AI 夏威夷（横屏带灰边） | `media_1797329389770_db5e9e6b.jpg` | Fake | 自动剥灰边 + **`≥ 80%`** |
| 微软 SAPI / Edge-TTS 机械感中文朗读（Clean + AAC 64k） | 脚本现成生成 10 条（多音色/语速） | Fake | **全员 `≥ 80%`**（告别 `0.3%`） |
| 真实中文自拍/播客带噪音口播（Clean + AAC 64k） | 独立真声盲测 20 条 | Real | **中位 `< 20%`，误报率 `< 5%`** |

### 8.3 端侧部署与 GitHub 开源交付
1. 导出 FP32 + 动态 INT8 ONNX，编写 Python vs Kotlin 前端数值对齐单测（保证视觉/声学张量 `max_abs_diff < 1e-4`）；
2. 编译 16 KB 对齐 APK，插入真机后执行 `adb install -r` 与 `BenchmarkReceiver` 全项微基准压测；
3. 生成 `v1.0 → v2.1 → v3.0` 全套暖纸学术风对比图表（PNG + SVG，须经视觉检查零文字重叠），更新公开学术版 `README.md`、`docs/` 报告并推送 GitHub Release `v3.0-base-android`。

---

## 9. 下游 Agent 接手启动检查清单（Quick-Start）

1. **先读盘核验**：确认当前 git HEAD、完整通读本文档第 3 节（含 **3.1/3.2 未解根因** 与 **3.3 全周期避坑档案**），并阅读 `src/silvereye/` 核心模型定义与 `android/.../engine/SilverEyeOrtEngine.kt`、`VisionQuality.kt`、`SignalDsp.kt`、`FloatingGuardService.kt`；
2. **确认 3 个开关**：如用户未在首句指定第 2 节的开关 A/B/C，用 3 行以内问题向用户拍板后再启动耗时任务；
3. **固化回归集**：第一步把 `.user_uploaded/` 里的真机生态截图复制到 `D:\SilverEye-Workspace\02_cleaned_v3\eco_val\`，并建立一键回归评分脚本 `scripts/eval_v3_eco_regression.py`；
4. **分阶段小步交付**：每完成一个阶段（阶段 0 端侧修复 → 阶段 1–2 数据与四级去重审计报告 → 阶段 3 本地冒烟 + 云端训练打包与校准 → 阶段 4 生态验收 + APK + GitHub Release），均以客观实测数据向用户汇报后再推进下一阶段。
