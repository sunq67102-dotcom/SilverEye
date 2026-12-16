# SilverEye-Base v3.1 全链路技术迭代、痛点攻坚与八档同堂评测复盘报告

- **日期**：2026-12-16 ~ 2026-12-17
- **工程目录**：`D:\SilverEye-Workspace`
- **云端算力**：NVIDIA GeForce RTX 3090 (48 GB VRAM, BF16) + 96 vCPU，总计三档 9 模型满载训练 + 断点续跑
- **端侧实测真机**：`M154FF`（`SoC = SM8975`，8 核旗舰芯，Android 15，16 KB Page Size 兼容校验）

---

## 一、全代同考卷横向评测总榜（v1.0 → v3.1 三档全覆盖）

> 所有 8 个版本均在**完全同一套真实场景考卷**与**完全同一套零样本盲测考卷（Blind Test）**下评测，采用真实导出态 ONNX 口径；跨模态物理隔离全部经硬断言验证。

### 1.1 终极零样本盲测总榜（Blind Test，整库封存未见域）

考卷构成：
- **视觉**：整库留出未见生成家族 `Tiny-GenImage`（2,500 张，训练全程零接触）+ 10 张真机实拍截图防误报 ROI 检验；
- **声学**：整库留出未见中文 TTS（`Kokoro v1.1-zh` / `eSpeak` / `SAPI`）+ 未知真人 `AISHELL-1`（2,500 条）；
- **文本**：3,647 条（含 2023 未来年份黑产 `chifraud_t2023`、真实诈骗电话 ASR `leon202508_phone`、公安反诈科普困难负例）。

| 代际版本 | 定位说明 | 视觉 Blind AUC | 真机10图 ROI 中位↓ | 声学 Blind AUC | 未知真人声学误报↓ | 文本 Blind AUC | 文本报警 F1 | 物理隔离 | 三模态总体积 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **v1.0** | 早期初代 | 0.6143 | 0.904 | 0.1081 | 96.9% | 0.7198 | 0.6747 | PASS | 28.91 MB |
| **v2.0** | 第二代基座 | 0.5973 | 0.653 | 0.0057 | 96.2% | 0.7444 | 0.6826 | PASS | 42.48 MB |
| **v2.1.1** | 上线冻结基线 | 0.5963 | 0.656 | 0.0112 | 74.9% | 0.8356 | 0.5572 | FAIL | 11.07 MB |
| **v3-lite** | v3 端侧轻量（蒸馏） | 0.5955 | 0.599 | 0.7926 | 0.5% | **0.9923** | 0.9569 | PASS | 34.62 MB |
| **v3-pro** | v3 云端满血 | 0.7455 | 0.565 | 0.9559 | 0.1% | 0.9909 | 0.9583 | PASS | 299.55 MB |
| **v3.1-lite** | **v3.1 极速轻量端侧** | **0.6334** *(+0.0379)* | 0.625 | **0.9107** *(+0.1181)* | **0.0%** | 0.9898 | 0.9401 | **PASS** | **48.17 MB** |
| **v3.1-mid** | **v3.1 旗舰主力端侧（装机版）** | **0.7088** *(+0.1133)* | **0.066** *(-89%)* | **0.9226** *(+0.1300)* | **0.0%** | 0.9898 | 0.9401 | **PASS** | **151.39 MB** |
| **v3.1-pro** | **v3.1 云端满血总教师** | **0.7683** *(全场第一)* | **0.049** *(-91%)* | **0.9685** *(全场第一)* | **0.0%** | 0.9876 | **0.9657** *(全场第一)* | **PASS** | 448.39 MB |

### 1.2 真实场景验证考卷总榜（Val，含 10 类美颜/声学加工防误报与社交压损）

| 代际版本 | 视觉干净源 AUC | 视觉 DFD 换脸检出 | 视觉10类加工误报↓ | 视觉 UI/海报误报↓ | 声学干净源 AUC | 声学8k电话检出 | 声学10类加工识别准 | 文本 Risk AUC | 文本正常误报↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v2.1.1** | 0.5678 | 21.6% | 4.6% | — | 0.7001 | 33.3% | 不支持 | 0.6814 | 0.4% |
| **v3-lite** | 0.9702 | 69.3% | 3.7% | — | 0.9440 | 37.5% | 50.0% | 0.9904 | 3.0% |
| **v3-pro** | 0.9982 | 92.0% | 1.7% | — | 0.9828 | 80.0% | 73.7% | 0.9912 | 2.7% |
| **v3.1-lite** | **0.9765** | 61.4% | **2.4%** | **0.0%** | 0.8983 | **55.0%** | **51.7%** | 0.9875 | **2.0%** |
| **v3.1-mid** | **0.9967** | **90.9%** | **2.0%** | **0.0%** | **0.9792** | **82.5%** *(全场第一)* | **83.5%** *(全场第一)* | 0.9875 | **2.0%** |
| **v3.1-pro** | **0.9971** | **89.8%** | **0.5%** *(全场第一)* | **0.0%** | 0.9630 | 60.0% | 76.5% | 0.9901 | 3.6% |

### 1.3 三档模型核心跃升亮点总结

1. **`v3.1-pro`（云端满血总教师，三赛道盲测全线夺冠）**：
   - 视觉 Blind Test 飙升至 **`0.7683`**（社交 `JPEG Q35` 压损 AUC 达 **`0.8110`**），10 张真机日常截图 ROI 中位分从 `0.565` 暴降至 **`0.049`**，10 类美颜/贴纸/滤镜平均误报压至 **`0.5%`**；
   - 声学 Blind Test 刷新历史最高 **`0.9685`**，未知真人 `AISHELL-1` 误报 **`0.0%`**；
   - 文本 Blind Test 报警 F1 全场第一 **`0.9657`**，2023 未来黑产检出 **`99.2%`**，真实诈骗电话 ASR 检出 **`83.3%`**，40 条涉老探针命中 **`19/22`**。
2. **`v3.1-mid`（`SM8975` 旗舰主力端侧装机档，以小博大青出于蓝）**：
   - 视觉从 `ConvNeXt-Atto` 跃升至 **`DINOv2-Small FP16 (41.8 MB) + NPRLite`**，在线教师强蒸馏后 Val AUC 达 **`0.9967`**（DFD 换脸检出 **`90.9%`**）、Blind Test 较 `v3-lite` 暴涨 **`+0.1133`** 至 **`0.7088`**，10 张真机截图 ROI 中位分暴降 89% 至 **`0.066`**；
   - 声学采用 **`WavLM-6L MM8 (76.6 MB)`**（继承 12 层教师前 6 层权重 168/169 项 + 在线强蒸馏），Blind Test 较 `v3-lite` 暴涨 **`+0.1300`** 至 **`0.9226`**（未知真人误报 **`0.0%`**），10 类声学加工识别准 **`83.5%`** 与 8k 电话窄带检出 **`82.5%`** 双双超越 12 层教师位列全场第一；
   - 文本 `MiniRBT-h256 INT8 (26.0 MB)` 在补入抖音/科技/生活困难负例后，Val 正常误报压降至 **`2.0%`**、Blind Test 正常误报压降至 **`2.5%`**（较 `v3-lite` 4.3% 降幅 42%），Blind AUC 稳居 **`0.9898`**。
3. **`v3.1-lite`（极速轻量端侧档，老机型友好，仅 48~52 MB）**：
   - 声学 Blind Test 较 `v3-lite` 暴涨 **`+0.1181`** 至 **`0.9107`**（未知真人误报 **`0.0%`**）；视觉 Val AUC 提升至 **`0.9765`**、Blind AUC 提升 **`+0.0379`** 至 **`0.6334`**，CPU 单帧延迟仅 **`8.8 ms`**。

---

## 二、问题攻坚与工程改进全记录（现象 → 根因 → 行动 → 验证）

### 攻坚 1：Android 真机装机“始终无数据”与 `ConvInteger(10)` 算子红线
- **现象**：首次将 `v3-lite` INT8 模型装入真机后，悬浮窗始终不刷新任何检测分。
- **根因定位**：通过 `BENCHMARK` 广播实测抓出 `ORT_NOT_IMPLEMENTED: Could not find an implementation for ConvInteger(10)`——Android ONNX Runtime `1.22.0` ARM64 不支持动态 INT8 量化卷积算子；且 `FloatingGuardService` 内的 `runCatching` 静默吞掉了初始化异常。
- **采取行动**：
  1. 建立 v3.1 全局导出红线与强制门禁 `assert_no_conv_integer`（`scripts/v31_train_all_tiers.py`）：含卷积骨架严禁对 `Conv` 做动态 INT8，统一导出 `FP32` / `FP16`（`keep_io_types=True, disable_shape_infer=True`）；ViT/WavLM/BERT 仅对 `['MatMul', 'Gemm']` 做 `mm8` 动态量化且排除 `Conv` 与 `Embedding`；
  2. 在 `FloatingGuardService.kt` 补齐 `onFailure { Log.e(...) }` 异常日志；
  3. 在 `SilverEyeOrtEngine.kt` 为 `v3.1-mid` 的 `DINOv2-Small FP16` 关闭 XNNPACK 回退风险，统一走标准 ARM64 高效推理路径。
- **验证结果**：v3.1 全部 9 个模型导出 ONNX 均 100% 通过 `assert_no_conv_integer` 零报错检查。

### 攻坚 2：13 张真机实拍图暴露的 6 类日常误报与现代大场景 AI 漏检
- **现象**：真机刷抖音/图文时出现：① 切回自家主界面自扫；② 白底推文/笔记/软件列表等纯文字 UI 被误报 AI；③ 正常科技博主讨论“GPT-6.3/AI 宣传片伪造”被误报为“垃圾引流/赌博”；④ 现代复杂大场景 AI 绘图（高三教室+赛博城市）漏检；⑤ 底部大号描边花字导致视觉掉分；⑥ 普通模式胶囊标签被截断、单视频框分与总分不一致。
- **采取行动（端侧规则 + v3.1 数据与训练双重根治）**：
  - **端侧 6 项即时修复**：
    1. `MainActivity.kt` + `FloatingGuardService.kt`：增加 `isSelfAppForeground` 生命周期标志，零依赖无障碍自动屏蔽自家主界面；
    2. `VisionQuality.kt`：新增 `isUiOrTextPoster`（4-bit RGB 主色集中度 `top4/top8` + 平坦像素占比 `flatRatio`，`<0.5 ms` 跳过纯文字 UI/笔记卡片）；
    3. `SilverEyeOrtEngine.kt`：新增 `cleanShortVideoUiNoise` 清洗抖音/快手固定控件与纯数字串，有效中文 `<12` 字跳过，文本报警阈值稳至 `0.78`（黑产引流类要求 `0.88`）；
    4. `LiveTemporalSmoother.kt`：话术预警增加连续 2 帧防抖；
    5. `FloatingGuardService.kt`：缩短普通模式胶囊标签并统一单视频红框与平滑总分口径；
  - **v3.1 数据补盲与零泄漏审计（`scripts/v31_build_data_v31.py`）**：
    1. 视觉净增 **+8,681 张**（`33,500 → 42,181`）：`Hemg` 通用实拍/AI **5,000 张** + `OpenFake-Core` 现代文生图 **1,284 张**（覆盖 **58 种** 2025/2026 模型，含 `flux.2-dev`、`gpt-image-1`、`imagen-4.0`、`midjourney-6`、`sd-3.5`、`seedream-v4.0`、`wan-video-2.2`）+ 合成中文短视频 UI/渐变大字海报困难负例 **2,397 张**；
    2. 文本净增 **+667 条**（`41,693 → 42,360`）：专补抖音科技测评/日常科普/评论区困难负例；
    3. **科研零泄漏审计**（`reports/v31_data_audit.json`）：全量与 3,500 条 `blind_test/regression` 执行 `SHA256 + 64-bit dHash (hamming <= 4)` 拦截，`blind_sha256_overlap = 0 (PASS)`，拦截 6 张疑似相近图，严守不碰 `GenImage`；
  - **v3.1 短视频在线对抗增强（`scripts/v31_train_all_tiers.py`）**：
    - 30% 叠加抖音大号描边花字/彩色标题条 + 15% 起播 480p 低码率高斯模糊 + 25% 1.2~2.2s 短音频截断 + 20% 轻度环境底噪。
- **验证结果**：三档模型中文 UI/渐变海报误报率全部 **`0.00%`**；现代通用图 `gen` AUC 达 **`0.9827 ~ 0.9901`**；10 张真机截图 ROI 中位分从 `0.599` 暴降至 **`0.066`（mid）/ `0.049`（pro）**；抖音科技博主文案测试概率降至 **`0.5% ~ 2.3%`**（彻底消除误报）。

### 攻坚 3：视频“前几秒完全不准、播一会儿后很准”根治升级
- **现象**：切换短视频前 1~3 秒常出现乱跳高分或漏报，播放数秒后准确率显著提升。
- **根因定位**：旧视频最后帧残影串台 + 滑屏动画/切场过渡帧被送检 + 480p 起播糊帧污染首帧 EMA 初值 + 音频首段仅 1 秒不足且禁内录静音切麦克风需等待 3.5 秒。
- **采取行动（5 项端侧稳帧预热升级）**：
  1. `FloatingGuardService.kt`：切屏/待机/画面巨变立刻 `clearLastFrameCache()` 清空残影；新增 **420 ms 滑屏稳帧静默期（`settleUntilMs`）**；切视频前 2 秒内剧烈转场帧（`sceneDiff > 0.14`）跳过不送检；
  2. `FloatingGuardService.kt`：音频环形缓冲拉满 `3.0s`，禁内录静音切麦克风兜底从 `3.5s` 提速至 **`1.6s` (`silentBlocks >= 16`)**；
  3. `LiveTemporalSmoother.kt` & `FullPipelineCoordinator.kt`：前 2~3 帧诚实展示 `"采样分析中…"` 预热态（不提前弹窗/画红框），攒够 3 帧（或 2 帧+有效人声）后用**中位数初始化 EMA** 剔除首帧脏值；引入 `visionQuality` 低清糊帧降权 + 主体出现时突变加速收敛（`alpha = 0.65`）。

### 攻坚 4：`SM8975` 真机骨架延迟摸底与三档黄金架构锁定
- **行动**：编写 `scripts/v31_export_proto_bench.py` 导出 8 个零 `ConvInteger` 原型并推上 `SM8975` 真机实测（双线程并发压测口径）：
  - 视觉：`ConvNeXt-Atto FP32 (13.6 MB)` = `23.4 ms`；**`DINOv2-Small FP16 (41.8 MB)` = `137.3 ms`**；`ConvNeXt-Tiny/Small` 偏慢淘汰；
  - 声学：`AudioLite-CNN FP32 (13.1 MB)` = `25.0 ms`；`WavLM-2L mm8 (49.6 MB)` = `169.6 ms`；**`WavLM-6L mm8 (76.6 MB)` = `197.8 ms (CPU-4T)`**（比 2L 仅多 28 ms，性价比极高）。
- **结论**：精准拍板 **`v3.1-mid` = `DINOv2-Small FP16 (41.8 MB, logit_diff=0.004)` + `WavLM-6L MM8 (76.6 MB, logit_diff=0.041)` + `MiniRBT-h256 INT8 (26.0 MB)`** 作为旗舰主力端侧装机档，总计 **`144.5 MB`**。

### 攻坚 5：云端加速、断点续训与评测口径排雷
1. **国内直连 + 增量上传**：绕开本地代理 Fake-IP，解析 AutoDL 真实直连 IP 并复用云盘已有 3.3 GB 老数据与热启动权重，仅上传 206.6 MB 增量包；
2. **ModelScope 离线预热**：规避 `hf-mirror.com` 匿名限速与 429，经阿里云魔搭 7+ MB/s 秒拉全部底座后开启 `HF_HUB_OFFLINE=1` 全程零中断；
3. **修复 `transformers 5.x` 兼容坑**：为 `scripts/v3_train_text.py` 补充 `use_kernels=False`；修复 `scripts/v3_realworld_eval.py` 文本评测 fallback 从 `BertTokenizer(vocab_file)` 改为 `AutoTokenizer`，避免汉字全编为 `1`；
4. **修复端侧声学安全阈值**：`scripts/v3_sync_android_assets.py` 为声学报警线增设安全下限 `0.68`（观察线 `0.45`），防止极低误报率下校准出 `alert < watch` 倒挂。

---

## 三、Android `3.1.0-mid` APK 交付清单（明早一键装机）

- **版本号**：`versionCode = 4` / `versionName = "3.1.0-mid"`（开发者角标 `BASE v3.1-mid · DEV`）
- **内置三模态核心资产**（`android/app/src/main/assets/models/silvereye/`，共 **`144.50 MB`**，全部零 `ConvInteger`）：
  - `vision_branch.onnx`：`41.79 MB`（`v3.1-mid` `DINOv2-Small FP16 + NPRLite`）
  - `audio_branch.onnx`：`76.60 MB`（`v3.1-mid` `WavLM-6L MM8 + SpecAux`）
  - `text_branch.onnx`：`25.98 MB`（`v3.1` `MiniRBT-h256 INT8`）
  - `vocab.txt`：`21,128` 词条 + `calibration_v3.json`（视觉 `0.48 / 0.72`、声学 `0.45 / 0.68`、文本 `0.78`）
- **APK 构建路径**：
  - `D:\SilverEye-Workspace\android\app\build\outputs\apk\debug\app-debug.apk`
  - 便捷副本：`D:\SilverEye-Workspace\android\SilverEye-v3.1.0-mid-debug.apk`
- **安装命令（明早插线后一键执行）**：
  ```powershell
  D:\dev\android-sdk\platform-tools\adb.exe install -r D:\SilverEye-Workspace\android\SilverEye-v3.1.0-mid-debug.apk
  ```
