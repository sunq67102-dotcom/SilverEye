# 银龄慧眼（SilverEye）端侧推理极限优化、文本风控去域偏移重校准与跨应用实时守护技术报告

> 本文档系统记录 `SilverEye-Base v2.1` 在移动端（以高通骁龙 8 Elite / `SM8975` 真机为基准平台）落地全离线跨应用实时监测过程中发现的四大真实工程与算法瓶颈、量化诊断实验、核心算法/系统级解决路径及优化前后严格实测对照。

---

## 1. 端侧全链路延迟深度剖析与 `500–1000+ ms → 64.3 ms` 加速工程

### 1.1 问题背景与真机微基准实验设计
在 `SilverEye-Base v2.1` 四子图动态 INT8 量化体积压至 **`10.56 MB`** 并集成开源 `PP-OCRv4 Mobile`（`14.88 MB`）与 `Paraformer-zh-small INT8`（`78.04 MB`）后，我们在骁龙 8 Elite 旗舰真机（`M154FF / SM8975`，三丛集异构八核：`2×5.01 GHz + 3×4.03 GHz + 3×3.74 GHz`，配备 Hexagon V85 NPU）上实测初期版本的跨应用悬浮窗实时耗时仍高达 **`500–1000+ ms`**。

为彻底杜绝经验主义盲调，我们在端侧构建了可复现的分阶段微基准压测工具 [DeviceBenchmarkRunner.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/engine/DeviceBenchmarkRunner.kt)（支持通过 `adb shell am broadcast -n com.silvereye.app/.engine.BenchmarkReceiver -a com.silvereye.app.BENCHMARK` 一键在真机复现），对预处理与 6 大 ONNX 子模型 × 5 种执行后端（`CPU-2T / CPU-4T / XNNPACK-2T / XNNPACK-4T / NNAPI`）展开逐毫秒排查。

![SM8975 真机延迟剖析与执行后端矩阵](charts/07_android_sm8975_latency_breakdown.png)

### 1.2 真机剖析定位的四大核心瓶颈
1. **异构多核 `CPU-4T` 自旋锁雪崩（最大性能杀手）**：
   - `vision_branch.onnx`（`ConvNeXt-Atto` 动态量化，含 46 个 `ConvInteger` + 52 个 `DynamicQuantizeLinear`）在 `SM8975` 上使用 ORT 默认 `CPU-4T`（默认开启 `session.intra_op.allow_spinning=1`）时，4 个线程跨 `5.01 GHz` 超大核与 `3.74 GHz` 核心发生频繁同步屏障踩踏，**单次推理实测飙升至 `2150.1 ms`**（实际运行呈 400–2150 ms 剧烈抖动）。
   - 当视觉会话切换至 **`XNNPACK-2T`（`intra_op_num_threads=1` 配合 XNNPACK 2 线程）并显式关闭自旋锁（`session.intra_op.allow_spinning=0`）**，单次视觉推理直接稳定在 **`15.5–16.8 ms`（提速 128–138×）**。
   - 同时真机实测表明，`NNAPI` 对动态量化模型存在大量算子切分与 CPU↔NPU 内存拷贝回退，导致 `vision (135.1 ms)`、`audio (37.7 ms)`、`paraformer (391.3 ms)` 全面慢于 CPU/XNNPACK 方案；而其余 5 个子模型绑定 **`CPU-2T` 零自旋** 恰好吃满双 `5.01 GHz` 超大核，实现极低延迟与极低功耗发热的帕累托最优。
2. **纯 Kotlin 预处理热点耗时超过神经网络本体 4–11 倍**：
   - 视觉质量提取 `VisionQuality.computeQuality(384px)` 原版单次耗时 `61.7 ms`，且 `inferVisionFrames` 存在外层与内层重复调用缺陷（叠加双视角每帧浪费 `~185 ms`）；
   - `Paraformer` 语音前端 `extractParaformerLfrFeatures(3s)` 因采用 `80×257` 稠密 Mel 滤波器矩阵乘加（其中 94% 元素严格为 `0.0`）与循环内实时三角函数计算，吃掉 **`79.0 ms`**——是 78 MB 神经网络本体推理（`19.4–22.5 ms`）的 4 倍。
3. **串行阻塞架构导致外挂 OCR / ASR 拖累主鉴伪服务**：
   - 初期版本将 `Vision → PP-OCRv4 → Audio DSP/ONNX → Paraformer-ASR → Text → Fusion` 全部串行置于同一把互斥锁内，且每帧同步调用 `captureAudioSnippet(2.4s)` 干等录完 2.4 秒音频再推理。

### 1.3 四大系统级提速改造与真机前后对照
| 改造模块 | 核心工程实现 | SM8975 优化前 | SM8975 优化后 | 加速比 / 收益 |
| :--- | :--- | :---: | :---: | :---: |
| **执行后端混编与零自旋** | `vision_branch` 绑定 `XNNPACK-2T`；`audio/text/fusion/OCR/ASR` 绑定 `CPU-2T` + `allow_spinning=0` | `2150.1 ms` *(4T抖动)* | **`15.5 ms`** | **138.7×**，彻底消除异构核踩踏 |
| **视觉预处理单遍化与 LUT** | 合并 `prepareVisionInput` 单次缩放 `224px` 同步产出 `q_v` 与 NCHW 张量 + 256 阶归一化查表 LUT，消除重复调用 | `~185.1 ms/帧` | **`~11.2 ms/帧`** | **16.5×**，零浮点除法 |
| **声学 DSP 稀疏 Mel + 预计算 FFT** | 将 `80×257` 稠密 Mel 滤波器压缩为非零区间 `[startBin..endBin]` 稀疏表（数学 100% 比特一致）+ 512 点位反转与旋转因子查表 | `101.5 ms` *(3s ASR全程)* | **`25.8 ms`** *(3s ASR全程)* | **3.9×**，精度零损 |
| **PP-OCRv4 轻量化与异步解耦** | 检测边长 `576→448px` + BGR 256-LUT + 无障碍长文本节流，保留 FP32 保障 6623 类汉字识别准确率 | `~145.0 ms` *(同步阻塞)* | **`40.1 ms`** *(后台异步)* | **主路径 0 ms 阻塞** |
| **快慢双通道 + 3s 环形音频缓冲** | 独立 IO 协程持续写入 `48,000` 点（3s）环形音频缓冲，主鉴伪快通道 0ms 取音、独立运行 `Vision+Audio+Text+Fusion` | **`500–1000+ ms`** *(含2.4s录音阻塞)* | **`64.3 ms`** *(双视角闭环均值)* | **~12× 提速，稳定 15+ FPS 级响应** |

---

## 2. 文本风控头域偏移诊断与零误报重校准

### 2.1 根因审计：为何正常视频普遍触发“文案高风险”？
在真机实测反馈“几乎所有正常短视频均触发文案风险提示”后，我们对 `text_branch.onnx`（`LiteTextSceneEncoder`）展开全量盲测审计（`03_splits/text_splits.parquet`，严格零泄露 `split == 'blind_test'`），定位出三重叠加根因：

1. **训练阶段掩码导致的严重域偏移（Domain Shift）**：前期去字长捷径阶段将 `THUCNews`（12,000 条正常新闻）、`HC3-Chinese`（8,000 条正常问答）、`Chinese-Medical-Dialogue`（3,000 条正常问诊）、`ChnSentiCorp`（2,000 条正常评论）的 `risk_label` 全部掩码置为 `-1`，导致 `risk_head` 训练时仅见过 `Chinese-Spam-Dataset`（垃圾短信 vs 微信口语闲聊）。模型由此习得畸形边界——将一切正式书面语、新闻播报及商品介绍统统判为垃圾诈骗，在 **`THUCNews` 正常新闻盲测集上误报率高达 `67.10%`（`@0.55`） / `38.94%`（`@0.80`）**。
2. **无障碍 UI 按钮噪音污染**：`SilverEyeAccessibilityService` 原版直接采集短视频 App 界面按钮（`点赞 / 评论 / 收藏 / 转发 / 关注 / 推荐 / 首页 / 商城`），该串纯 UI 按钮文本单独喂入旧模型即输出 `riskProb = 0.779`。
3. **融合后处理越界抬级**：`fuseAndAdvise` 中原有 `if (level == LOW) level = MEDIUM` 逻辑违背了项目「文本与音画物理隔离」原则，将文案误报强行抬高为主风险弹窗。

![文本风控去误报重校准效果](charts/08_text_risk_recalibration_fpr.png)

### 2.2 标本兼治的重校准方案与全量盲测验证
我们通过独立脚本 [recalibrate_text_risk.py](file:///D:/SilverEye-Workspace/scripts/recalibrate_text_risk.py) 在不改动 `vision_branch / audio_branch / fusion_gate` 任何权重的前提下，仅在 `split == 'train'` 上对 `model.text` 实施联合去偏微调：
- **等长随机截断负样本注入**：将 `train` 集中的 `THUCNews / HC3 / ChnSentiCorp / Medical` 正常语料随机截断至 `16–135` 字（与诈骗短语和短视频字幕完全同分布，彻底杜绝字长捷径）纳入 `risk_label = 0`；同时对 `Elder-Fraud-QA (train)` 正样本 14× 上采样，引入偏保守正权重 `pos_weight = 0.75`。
- **端侧三重制度兜底**：
  1. [SilverEyeAccessibilityService.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/service/SilverEyeAccessibilityService.kt) 跳过 `Button / ImageButton / Tab` 控件并过滤 UI 噪音与纯计数；
  2. [SilverEyeOrtEngine.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/engine/SilverEyeOrtEngine.kt) 彻底移除 `LOW → MEDIUM` 越界抬级代码，恢复严格物理隔离，并设立高置信双门槛（`charLen ≥ 15` 且 `pRisk ≥ 0.85` 或 `pRisk ≥ 0.72` 叠加高危线索词）；
  3. 细分行业核实建议增加**场景置信度门控**（仅当 `charLen ≥ 15` 且 `sceneConf ≥ 0.65` 时输出医疗/金融/带货专属建议，杜绝纯娱乐或无字全屏图误出看病提示）。

| 盲测集语料 / 现实验证样例（零泄露 `blind_test`） | 修复前误报/分值 (`@0.55` / `@0.80`) | 重校准后 (`@0.55` / `@0.80`) | 结论 |
| :--- | :---: | :---: | :--- |
| **`THUCNews` 正常新闻** (`n = 1,225`) | `67.10%` / `38.94%` | **`0.24%` / `0.00%`** | 彻底消除正经新闻误报 |
| **`HC3-Chinese` 正常问答** (`n = 732`) | `24.86%` / `13.80%` | **`0.14%` / `0.00%`** | 正常科普/百科零误报 |
| **`ChnSentiCorp` 正常商品评价** (`n = 197`) | `20.30%` / `12.69%` | **`0.00%` / `0.00%`** | 常规带货评论零误报 |
| **`Chinese-Medical-Dialogue` 正常医疗** (`n = 329`) | `1.22%` / `0.00%` | **`0.00%` / `0.00%`** | 正规医嘱科普零误报 |
| **抖音 UI 按钮文本串** (`关注/点赞/商城…`) | `riskProb = 0.779` | **`riskProb = 0.002`** + 无障碍层过滤 | UI 噪音彻底清零 |
| **真实高危金融/领奖诈骗**（股票 VIP 群 / 中奖手续费） | `0.943` / `0.758` | **`0.999` / `0.995`** | 真实涉诈高置信精准命中 |

---

## 3. 跨应用实时守护三大原创工程机制

![跨应用实时守护架构、迟滞防抖与 DOM 多元素加权](charts/09_android_live_architecture_and_dom_roi.png)

### 3.1 施密特双阈值迟滞状态机 + 5 维交互瞬清（根治结果反复横跳）
在 4–5 fps 高频实时视频流中，单帧无状态阈值判定极易因镜头切换、特效闪光或边界抖动造成状态标签在「暂未见异常 ↔ 建议核实 ↔ 疑似 AI」之间剧烈闪烁。为此我们实现 [LiveTemporalSmoother.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/engine/LiveTemporalSmoother.kt)：
- **抗脉冲双层滤波**：维护最近 5 帧中位数滤波（直接剔除单帧转场离群毛刺）+ 一阶指数滑动平均 $\text{EMA}_t = 0.32 \cdot \text{Med}_5 + 0.68 \cdot \text{EMA}_{t-1}$；
- **施密特触发器迟滞保护带（Hysteresis Margin = `0.08`）**：升档须连续 `≥ 2` 帧越过红线/观察线，降档须连续 `≥ 4` 帧跌破「红线 `- 0.08`」才回落，彻底消除阈值边界横跳；
- **5 维交互与内容变更瞬清机制**：监听目标 App 的 **点击（`TYPE_VIEW_CLICKED`）、滑动（`TYPE_VIEW_SCROLLED`）、切页（`TYPE_WINDOW_STATE_CHANGED`）、正文汉字 Jaccard `< 0.45` 变更、画面切变 `> 0.20`**（同时排除自身悬浮窗交互），任一触发瞬间清空平滑状态、旧音频缓冲与异步语义缓存，从第 1 帧干净重算。

### 3.2 无障碍 DOM 多元素精细拆解、显著度加权峰值与穿透红框标注
针对小红书图文帖、朋友圈九宫格、公众号多图文章等「白底嵌图」信息流中**整屏 UI 留白严重稀释视觉微纹理**的痛点（实测同一 AI 小浣熊图文帖，整屏直测仅 `p = 0.605` 漏检，裁出主体图后跃升至 `p = 0.866`，与全屏大图 `0.892` 高度一致）：
1. **无障碍 DOM 多元素提取与 NMS 去重**：基于全屏真实物理分辨率（`maximumWindowMetrics`）采集页面全部可见 `ImageView / DraweeView / PhotoView / SurfaceView / TextureView / VideoView`，过滤 `< 2.5%` 小头像与图标，通过 IoU `> 0.68` / 包含率 `> 0.85` 去重保留内层紧致框，按显著度精选 Top 2–4 个独立元素（无障碍未开启时无缝回退 `64×128` 极速行列投影裁边）。
2. **微内缩防自激裁剪**：对每个元素剥离容器内部纯白/纯黑留白边，并向内微缩 `2.5%` 避开卡片圆角与外缘红框，彻底杜绝录屏自激反馈。
3. **页面级显著度加权峰值聚合**：
   $$w_i \propto \mathrm{Area}_i \times \mathrm{CenterWeight}_i \times \max(0.25, \mathrm{Avail}_i), \quad \sum_i w_i = 1$$
   $$L_{\mathrm{page}} = 0.45 \cdot \sum_i w_i l_i + 0.55 \cdot \max\!\left(\sum_i w_i l_i,\; L_{\max,\mathrm{sig}}\right)$$
   兼顾全盘分布与多图混排中的单张高危 AI 假图（不因多张正常图稀释单张假图，也不因角落微小缩略图误报全屏）。
4. **开发者模式全屏透明穿透红框层（[DevElementOverlayView.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/service/DevElementOverlayView.kt)）**：通过 `FLAG_NOT_TOUCHABLE | FLAG_LAYOUT_IN_SCREEN` 全屏覆盖层实时为每个元素精准绘制高危朱红框（带四角瞄准线）/ 观察橙框 / 正常绿细框与独立 AI 概率角标，100% 触摸穿透不影响任何手势操作，切换至普通用户模式或交互重置时瞬间隐藏清零。

---

## 4. 可复现基准命令
```bash
# 1. 复现文本风控头零泄露重校准与盲测打假审计
python scripts/recalibrate_text_risk.py

# 2. 重新生成本报告全部 240 DPI 学术可视化图表（PNG + SVG）
python scripts/generate_edge_v22_charts.py

# 3. Android 真机 ADB 一键触发全链路微基准压测（结果输出至 Logcat SilverEyeBench 与 files/bench_result.txt）
adb shell am broadcast -n com.silvereye.app/.engine.BenchmarkReceiver -a com.silvereye.app.BENCHMARK
adb shell "run-as com.silvereye.app cat files/bench_result.txt"
```
