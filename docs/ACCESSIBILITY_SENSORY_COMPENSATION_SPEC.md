# 静鉴 · SilentLens 无障碍与感官代偿交互规范
> **定位升维**：**面向听障群体与全年龄静音场景的端侧分模态感官代偿鉴伪系统（Sensory-Compensatory Deepfake Defense）**  
> **文档版本**：v2.0（已落地实现 · 对应 `v3.5.0-silentlens` 全离线双模型版本）  
> **更新日期**：2026-12-24  

---

## 1. 背景洞察与普适定位

### 1.1 为什么“听障无障碍”与“全年龄静音刷视频”是同一个高频刚需？
- **全年龄普适场景，而非小众或单一群体工具**：在地铁通勤、办公室、图书馆、深夜不方便开外放等日常场景中，绝大多数人都习惯静音刷短视频；再加上天生/后天听障人士，以及随年龄增长出现听力退化（老年性耳背）的人群，**“缺失或弱化听觉线索时的音视频真伪判断”是覆盖全年龄层的普适刚需**。
- **前沿学术痛点——高误报率导致的“信任崩塌”**：针对无障碍安全的前沿研究表明，现有深度伪造检测长期忽视无声/听障使用场景——缺失听觉线索时，用户判别 AI 合成视频的准确率显著下降（**76.4% vs. 88.0%**），且最突出的困扰并非“漏掉假视频”，而是**把大量真实视频误判为 AI 合成（误报率 29.7% vs. 11.2%）**。
- **核心成因**：深度伪造判别高度依赖视听跨模态一致性；当用户无法获取听觉线索时，只能过度依赖视觉细节，极易把正常的美颜磨皮、锐化滤镜、低码率压缩或常规剪辑误读为“AI 造假”，陷入“看什么都不敢信”的认知疲惫。

### 1.2 核心价值与产品特色
- **保留硬核端侧底座，升级全新品牌「静鉴 · SilentLens」**：完整继承零泄露多模态训练体系与端侧 ONNX 优化成果，面向全年龄静音与听障场景重构交互语言与模型输出头。
- **既抓听不见的假配音，更破 29.7% 高误报焦虑**：将多模态解耦鉴伪转化为直观的视觉手帐标注、无级触觉反馈与“正常后期定心丸”，无说教感、不贴狭隘年龄标签。

---

## 2. 技术底座映射：零换技术栈，天然复用现有资产

SilverEye Android `v3.3.0-liquid` 底层已具备完整实现感官代偿所需的全部引擎能力，**无需重训模型或更换推理框架**，仅通过**输出语义层 + 交互代偿层**即可完成落地：

```mermaid
flowchart LR
    subgraph Engine["现有端侧多模态引擎（零模型改动）"]
        V["视觉分支 + v3 10类后期解耦<br/>(visionAlert / visionEffectNote)"]
        A["声学分支 + Silero VAD + v3 声学后期<br/>(audioAlert / audioEffectNote)"]
        T["离线 ASR 转写 + OCR + DOM<br/>+ 7类高危话术物理隔离轨"]
        R["无障碍 DOM 元素坐标<br/>(pageElements)"]
    end

    subgraph Semantic["新增：分模态感官代偿语义层"]
        S1["可信通道免检证明<br/>(消除视觉过度怀疑)"]
        S2["正常后期定心丸<br/>(直击 29.7% 高误报率)"]
        S3["听觉证据视觉转译<br/>(配音状态 + ASR 关键字幕)"]
    end

    subgraph UI["交互代偿层（保留白灰蓝平铺 + Glasmio 液态玻璃）"]
        U1["触觉震动分级告警<br/>(替代听障无效 TTS)"]
        U2["120fps 悬浮窗听觉代偿卡<br/>(字幕 + 三重无障碍编码)"]
        U3["画面异常轻定位框<br/>(仅视觉可疑时温和提示)"]
    end

    V --> S1 & S2
    A --> S1 & S2 & S3
    T --> S3
    R --> U3
    S1 & S2 & S3 --> U1 & U2
```

| 现有核心资产（已实现） | 源码落点 | 面向听障 / 重听用户的直接代偿价值 |
| :--- | :--- | :--- |
| **音/画独立判定与门控阈值** | `DetectionModels.kt` (`FusionVerdict`)、`SilverEyeOrtEngine.kt` | 明确区分「仅声音造假 / 仅画面造假 / 音画同假」，避免用户因听不到声音而怀疑真实画面 |
| **v3 加工/合成解耦（10 类美颜 + 10 类声学后期）** | `VisionResult.effectName`、`AudioResult.effectName` | **破除 29.7% 高误报的核心武器**：明确告知“这是正常美颜/调色实拍，不是 AI 换脸” |
| **端侧离线 ASR 语音转写 + 7 类话术隔离轨** | `AsrResult.transcript`、`TextResult.fraudTypeName` | 把听不见的配音内容直接可视化为字幕与高危话术标签，让听障用户一眼看清“声音里在说什么” |
| **跨应用 120fps 实时硬件局部模糊悬浮窗** | `FloatingGuardService.kt`、`FloatingOverlayContent.kt` | 跨抖音/微信视频号等任意 App 实时呈现视觉代偿结论，不挡原画面、不触发全屏模糊 |
| **元素级空间定位层** | `DevElementOverlayView.kt` | 当且仅当画面分支可疑时，可温和标出异常画面区域，降低视觉排查负担 |

---

## 3. 模式架构设计

### 3.1 入口形态对比（待最终拍板）

| 方案 | 界面入口 | 优点 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **方案 A（推荐日常使用）** | 顶栏液态玻璃分段保持简洁 **`守护 \| 研发`**；在首页状态栏与设置页放置醒目的 **「听障 / 静音视觉代偿」一键开关**（开启后自动关闭默认 TTS 朗读、启用触觉震动 + 听觉代偿卡） | 顶栏视觉最干净；“适老”与“听障代偿”可自由叠加（例如重听老人可同时保留超大字适老布局 + 震动 + 字幕代偿） | 强调“银龄重听与听障一体”的真实日常产品体验 |
| **方案 B（答辩演示极直观）** | 顶栏 `GlasmioSegmentedControl` 直接改为三段：**`适老 \| 听障 \| 研发`** | 评委一眼看见「听障」是一等公民模式，答辩现场一滑即切、动效冲击力强 | 比赛答辩现场快速对比展示 |

> **兼容建议**：底层数据模型统一采用独立的 `hearingCompensationEnabled: Boolean`（或 `GuardProfile { ELDER_VOICE, DEAF_VISUAL, DEVELOPER }`），无论 UI 选方案 A 还是方案 B，核心逻辑完全同一套。

---

## 4. 分模态感官代偿输出语义矩阵（直击 29.7% 误报痛点）

在普通适老模式保留现有大白话反诈播报的同时，开启**听障 / 静音视觉代偿**后，由独立的语义格式化器将 `FusionVerdict` + `FullDetectionReport` 映射为**“可信通道免检 + 异常定位 + 行动指引”**三段式无障碍表达：

| 判定场景（引擎输入条件） | 状态徽章（图标+文字） | 代偿主标题（大字一眼懂） | 消除误报 / 视觉聚焦指引 | 听觉代偿副条 | 触觉震动编码 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 仅声音异常**<br>`audioAlert && !visionAlert` | `⚠ 仅配音异常` | **画面可信 · 异常仅在配音** | **画面为正常实拍，无需反复怀疑人物画面**；风险来自听不见的 AI 合成配音（常见于盗用真人素材配假声音）。 | 显示配音状态 `AI 克隆高危` + 离线 ASR 转写片段 | 双短一长告警脉冲（`0, 70, 60, 70, 60, 180ms`） |
| **2. 仅画面异常**<br>`visionAlert && !audioAlert` | `⚠ 仅画面异常` | **声音正常 · 请重点核查画面** | 配音通道未见异常，**请重点观察人物面部边缘、口型与光影**，切勿轻信出镜身份。 | 显示配音状态 `正常人声`（或 `无明显人声`） | 三连短促视觉提醒（`0, 80, 70, 80, 70, 80ms`） |
| **3. 音画双异常**<br>`visionAlert && audioAlert` | `✕ 音画双异常` | **高危：画面与配音均疑似 AI 合成** | 视觉与听觉线索同时检出合成证据，请直接远离其中转账、保健品或领福利引导。 | 显示 `AI 配音高危` + ASR 关键句 | 强双长警报脉冲（`0, 200, 90, 260ms`） |
| **4. 双轨安全 + 正常后期**<br>`level == LOW && effectNote != null` | `✓ 实拍可信` | **实拍可信（含正常后期，非 AI 伪造）** | **专门破除误报焦虑**：已识别出常规后期修饰（如美颜/锐化/降噪），**未见 AI 换脸或克隆证据**，可放心观看。 | 显示 `正常人声 / 后期修饰` + 简明字幕 | 无震动（静默安心） |
| **5. 双轨安全 + 纯实拍**<br>`level == LOW && effectNote == null` | `✓ 音画可信` | **音画均未见 AI 合成痕迹** | 画面与声音特征均符合常规实拍，无需额外怀疑画面真实性。 | 显示 `正常人声` 或 `纯音乐/静音` | 无震动 |
| **6. 中度警示 / 独立话术预警**<br>`level == MEDIUM \|\| textRiskFlagged` | `! 谨慎核实` | **发现可疑特征 / 命中高危话术** | 若命中 7 类涉诈话术（如神效保健、冒充亲友/公检法），直接高亮具体套路名称与触发原文，不让用户盲猜。 | 高亮展示命中的 ASR / OCR 原句 | 单次轻提醒短振（`0, 90ms`） |

---

## 5. 听觉代偿交互规范（WCAG 2.1 对齐）

### 5.1 触觉震动分级告警（替代无效的自动语音朗读）
- 开启听障视觉代偿后，**自动抑制自动 TTS 朗读**（避免在公共场合外放打扰且用户本身听不见），同时仍保留可点击的「字幕/全文查看」入口。
- 接入 Android 12+ `VibratorManager` + `VibrationEffect.createWaveform`，通过**可区分的震动节律**传递风险等级（高危声音 vs 高危画面 vs 话术轻提醒），并遵守 `alertOncePerVideo`（每条视频只触发一次，绝不烦人连震）。

### 5.2 跨应用悬浮窗「听觉代偿卡」（适配 `v3.3.0-liquid` 120fps 实时模糊玻璃）
- **收起态（极简小圆点）**：保持 0fps 零耗电静态圆点；命中仅声音异常 / 画面异常时，颜色随风险切换并伴随单次震动，点击即雾聚展开。
- **展开态（白灰蓝液态玻璃卡）**：
  - **三轨可视化分部位卡片升级**：从简单的 `正常 / 异常 / 跳过` 升级为带明确图标与可信度短语的三重编码：`✓ 画面可信` / `⚠ 配音疑似AI` / `✓ 话术正常`（不单靠红绿颜色区分，兼顾色弱用户）。
  - **底部操作栏听觉代偿替换**：
    - 普通适老模式：主按钮为「🔊 语音播报」+ 次按钮「主界面」；
    - 听障代偿模式：主区域升级为 **「听觉实况转写条」**（一行展示配音状态徽章 + 离线 ASR 实时字幕摘要，点击可进详情页查看完整 OCR/ASR/DOM 文本）+ 右侧「主界面」按钮。

### 5.3 无障碍语义与屏幕阅读器兼容
- 全量交互组件与状态卡片补齐 `Modifier.semantics(mergeDescendants = true)` 与精准中文 `contentDescription`，保证同时兼容 Android `TalkBack` 与系统大字体缩放（`fontScale` 1.0x–1.5x 布局不截断）。

### 5.4 空间视觉轻定位（可选开关）
- 复用现有 [DevElementOverlayView.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/service/DevElementOverlayView.kt) 的低透明度安全穿透层（`alpha = 0.76f`，严格避免 Android 12+ Untrusted Touch 遮挡）：
  - 当听障模式下检出**画面分支高危**且存在明确多图/视频坐标时，可温和标出可疑视觉区域；
  - 当**仅声音异常**时保持屏幕洁净不画框，从空间层面强化“画面没问题，问题在配音”的直觉。

---

## 6. Android 端文件级工程改造清单

所有改动严格遵守当前项目的**白 · 灰 · 清透科技蓝**设计规范与 **平铺内容层 + Glasmio 悬浮液态玻璃交互层** 原则：

| 序号 | 文件路径 | 类型 | 核心改造内容 |
| :---: | :--- | :---: | :--- |
| 1 | [AppSettings.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/config/AppSettings.kt) | 修改 | 新增 `hearingCompensationMode`（听障视觉代偿）、`hapticAlertEnabled`（触觉震动提醒）、`visualBoxHintForDeaf`（画面异常轻定位）持久化配置 |
| 2 | `app/src/main/java/com/silvereye/app/accessibility/SensoryCompensationFormatter.kt` | 新增 | 纯函数语义格式化引擎：输入 `FullDetectionReport`，输出第 4 节定义的 6 类分模态免误判文案、通道状态胶囊文本、ASR 字幕摘要与无障碍图标键 |
| 3 | `app/src/main/java/com/silvereye/app/accessibility/HapticAlertManager.kt` | 新增 | 封装 Android 12+ `VibratorManager` / `VibrationEffect` 分级触觉波形，支持区分“仅配音高危 / 仅画面高危 / 音画双高危 / 中危话术” |
| 4 | [AndroidManifest.xml](file:///D:/SilverEye-Workspace/android/app/src/main/AndroidManifest.xml) | 修改 | 补充 `<uses-permission android:name="android.permission.VIBRATE" />` 权限声明 |
| 5 | [FloatingGuardService.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/service/FloatingGuardService.kt) | 修改 | 将 `hearingCompensationEnabled` 同步进 `OverlayUiState`；高危触发时听障模式改走 `HapticAlertManager` 震动而非自动 TTS；按需控制画面异常轻定位层 |
| 6 | [FloatingOverlayContent.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/service/FloatingOverlayContent.kt) | 修改 | 听障模式下渲染「可信通道免检标题 + 图形/文字/颜色三重编码分部位卡 + 听觉实况 ASR 字幕代偿条」 |
| 7 | [CommonWidgets.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/ui/components/CommonWidgets.kt) | 修改 | 升级 `CompactReportCard` 与 `ReportPartTripletRow`，在听障模式下展示“画面可信/后期定心丸”与听觉字幕预览，并统一补充 `semantics` |
| 8 | [ReportDetailScreen.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/ui/screens/ReportDetailScreen.kt) | 修改 | 详情页顶部增加「感官代偿摘要卡」与完整「听觉转写（ASR）+ 画面字幕（OCR）对照区」，高危话术词高亮展示 |
| 9 | [GuardHomeScreen.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/ui/screens/GuardHomeScreen.kt) / [SettingsScreen.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/ui/screens/SettingsScreen.kt) / [MainActivity.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/MainActivity.kt) | 修改 | 接入模式/开关入口（方案 A 或 B），支持实时预览震动反馈与代偿语义说明 |
| 10 | [FeedPlayerScreen.kt](file:///D:/SilverEye-Workspace/android/app/src/main/java/com/silvereye/app/ui/screens/FeedPlayerScreen.kt) | 修改 | 连播演示页液态玻璃浮层同步适配听障视觉代偿视图，确保静音播放时也能完整演示分模态归因与 ASR 字幕 |

---

## 7. 评估指标与答辩 60 秒真机演示剧本

### 7.1 可量化的用户研究评估设计（适合写入论文/申报书）
招募小样本对照测试（模拟静音/听障视角条件 vs 常规条件，或真实听障/重听老年志愿者），准备 3 类平衡样本（① 纯实拍含美颜后期、② 真人画面 + AI 克隆配音、③ AI 换脸视频）：
- **核心指标 1（直击论文发现）**：真实视频**误报率（FPR）**对比（无工具盲判 vs 仅给总分提示 vs SilverEye 分模态+后期解耦代偿提示）；
- **核心指标 2（防漏检）**：仅声音造假视频的**检出准确率**（听障静音条件下盲判几乎接近随机 50%，接入听觉代偿后预期显著拉升）；
- **核心指标 3（交互负担）**：单条视频**决策耗时（秒）**与 **NASA-TLX 认知负荷评分**。

### 7.2 答辩现场 60 秒一镜到底演示流程
1. **0–15s（抛痛点与静音场景）**：手机调至**静音**打开「听障视觉代偿」开关，播放一段“真人出镜 + 明显美颜滤镜”的常规实拍视频——说明听障/重听用户最容易把这种画面误判成 AI 假视频。
2. **15–30s（破除 29.7% 误报）**：悬浮玻璃卡展开显示 **`✓ 实拍可信（含正常美颜后期，非 AI 伪造）`**，同时展示 `画面可信 / 声音正常`，一秒打消怀疑。
3. **30–50s（抓出听不见的假配音）**：切到一段“盗用专家真实画面 + AI 克隆声音推销保健品”的视频——手机完全静音，但手心立刻触发**双短一长震动**，悬浮卡自动浮现 **`⚠ 画面可信 · 异常仅在配音`**，底部直接滚动出离线 ASR 转写出的高危推销话术。
4. **50–60s（收尾升华）**：强调全过程 **100% 端侧离线运行、零上传隐私、120fps 实时悬浮守护**，把多模态解耦真正交到银龄重听与听障群体手里。

---

## 8. 下一步实施前需确认的 3 个决策

1. **入口形式**：选 **方案 A**（顶栏保持 `守护 | 研发`，首页与设置页加醒目「听障视觉代偿」开关），还是 **方案 B**（顶栏液态玻璃直接三段 `适老 | 听障 | 研发`）？
2. **听障模式下的屏幕画面框选**：当检出「仅画面异常」时，是否默认开启温和的视觉定位框（可随时在设置里关闭）？
3. **是否同步更新仓库 `README.md` 与 `ROADMAP.md`**：在代码落地并真机验证后，是否一并把这套无障碍感官代偿叙事同步写进 GitHub 主页文档？
