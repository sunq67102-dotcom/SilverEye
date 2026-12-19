# SilverEye-Base v3.2 视觉专项迭代与攻坚复盘报告

> 日期：2026-12-19 | 分支：`main` | 对应端侧版本：**`3.2.0-mid` (`versionCode = 6`)**
> 策略：保持已毕业的声学（`v3.1-mid WavLM-6L MM8`）与文本（`v3.1 MiniRBT-h256 INT8`）不动，集中火力根治视觉分支对真实短视频的误报顽疾。

---

## 1. 核心问题定位：`v3.1` 为何误报 9/13 真人视频？

在用户上传的 13 张真实小红书/抖音短视频实拍图中，离线复测发现 `v3.1` 声学与文本均达到 **13/13 零误报**，唯独视觉 `DINOv2`（`v3.1-mid` / `v3.1-pro`）误报高达 **9/13（69%）**。

进一步审计 `03_splits_v3/vision_splits_v31.parquet` 与预处理脚本 `scripts/v3_images.py` 定位到致命的 **Real/Fake 源不对称**：

- **`REAL (0)` 训练集（17,668 张）**：100% 为静态高清图与合成海报（`LFW`, `FFHQ`, `OpenFakeTiny`, `Hemg-General`, `v31_ui_posters`, `OpenFake-Core`），**真实视频帧 = `0` 张**；
- **`FAKE (1)` 训练集（15,490 张）**：包含全库唯一带视频解码压缩/暗光/动态模糊的来源（`with_id_celeb-df` 759 张 + `FaceForensics-DFD` 57 张 = **816 张，100% 标为 FAKE**）。
- **根因**：`v3_images.py` 提取 `with_id_celeb-df` 时直接丢弃了全部 `Real` 帧，导致 `DINOv2` 学成 **“静态单反/海报 = 真；视频解码压损帧 = 假”** 的数据集捷径。在本次补齐未见视频验证集后回测证实，`v3.1-mid-fp16` 的 `Val` 真人视频误报率高达 **`94.7%`**（`VidAUC 0.4701`，几乎反着猜），`v3.1-pro-fp16` 误报率高达 **`88.7%`**（`VidAUC 0.5224`），`v3.1-lite` 误报率 **`77.9%`**（`VidAUC 0.4546`）。

---

## 2. `v3.2` 专项修复方案

### A. 对称视频数据集构建（`scripts/v32_build_vision_data.py` → `03_splits_v3/vision_splits_v32.parquet`）
- 数据规模：**`42,181 → 47,456`（+5,275 张，403 个独立视频）**，严格保留 `v3` / `v31` 原文件不覆盖。
- **本地零下载回收**：从本地 HF 缓存完整回收被丢弃的 `with_id_celeb-df` 同源 **`REAL` 1,075 张**（178 个独立视频）；与 `FAKE` 共享源视频号的 148 个视频全部归入 `train`（925 张），仅从完全独立的 30 个 `real-only` 视频划分 `val (75)` 与 `calib (75)`，**跨集源视频重叠 = `0`**。
- **互联网真实视频双类对称补齐**：并发拉取 `xingjunm/WildDeepfake` 真实视频帧 **`REAL` 2,800 张**（143 个视频）+ **`FAKE` 1,400 张**（82 个视频），避免模型反向学成“紧裁剪视频帧 = 真”。
- **零泄漏红线**：绝不触碰 `GenImage` 保护 `Tiny-GenImage` 盲测纯洁性；执行 `SHA256 + 64-bit dHash (<=4)` 门禁（拦截 2 张盲测近重复），`blind_sha256_overlap = 0`（PASS）。

### B. 反视频捷径对称在线增强（`scripts/v32_train_vision.py`）
对 `source` 原图对称施加（单图退化池限制最多叠加 2 项，`D03` 加工标签样本改用保标签轻量增强以免覆盖磨皮/滤镜/锐化真值）：
1. **暗光低照度 + 高 ISO 亮度/色度传感器噪点**（30%）
2. **影视调色 / 冷暖色温偏移 / 饱和对比度变化**（22%）
3. **定向线性运动模糊 / 双边滤波轻度美颜磨皮**（25%）
4. **YUV 4:2:0 色度下采样 + 低码率 JPEG `Q22~58` 块效应模拟**（40%）
5. 保留抖音大号描边花字（30%）、黑边截屏（15%）、社交缩略重采样（25%）。

### C. 独立视频域选模与双约束校准
- 新增视频域独立指标 `auc_video_v32` / `real_video_fpr` / `fake_video_tpr`，选模打分公式重罚 `real_video_fpr (-1.8)`。
- 校准阶段 `fit_temperature_and_thresholds_v32` 在 Platt 温度标定后同时约束全量 REAL 与视频 REAL 误报率，并设安全下限 **`th_alert >= 0.50`**，杜绝 `v3.1` 出现的 `th_alert = 0.35` 过敏感问题。

### D. 工程排查与监控升级
- 发现并修复 3 个云端隐患：① 预打包 `convnext_atto` Windows 软链在 Linux 悬空；② `run_v32_cloud.sh` 先覆盖 `refs/main` 导致离线加载失配；③ 本地旧 `dinov2_small.safetensors` 为非 `reg4` 版本导致 `mid` 位置编码维度不匹配（改为 ModelScope 直拉正版 `reg4` 权重 84.2 MB）。
- 升级全新 **极简浅灰纯白实时训练指挥台**（[dashboard.html](file:///D:/SilverEye-Workspace/src/silvereye/dashboard.html) + [v32_dashboard_proxy.py](file:///D:/SilverEye-Workspace/scripts/v32_dashboard_proxy.py)），支持单模型曲线隔离、3D 十棱柱物理翻滚数字滚筒、一句话总览条、六维雷达与帕累托前沿图，并同步升级 `src/silvereye/monitor.py`。
- 云端 `RTX 4080 SUPER (32 GB, BF16)` 总训练耗时 **29.7 分钟**，全部 3 档 ONNX 导出通过零 `ConvInteger` 门禁。

---

## 3. `v3.1` vs `v3.2` 同口径评测结果

| 模型 | 精度 / 体积 | `Blind Test`<br>(`Tiny-GenImage`) | `Val` 视频域<br>`AUC / 真人误报` | `Reddit` 真实回归<br>`AUC / 误报` | 13 张实拍图<br>`ROI 误报 / 均分` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v3.1-lite` | `FP32 / 13.6M` | `0.6248` (`FPR 5.3%`) | `0.4546 / 77.9%` | `0.7360` | `5/13 (38%) / 0.436` |
| **`v3.2-lite`** | `FP32 / 13.6M` | `0.5994` (`FPR 3.0%`) | **`0.7214 / 0.4%`** | `0.7260` | `4/13 (31%) / 0.486` |
| `v3.1-mid` | `FP16 / 41.8M` | `0.6833` (`FPR 2.0%`) | `0.4701 / 94.7%` | `0.8092 (15.0%)` | `9/13 (69%) / 0.672` |
| **`v3.2-mid` ★** | **`FP16 / 41.8M`** | **`0.7445` (`FPR 0.5%`)** | **`0.7918 / 8.7%`** | **`0.8548 (9.0%)`** | **`0/13 (0%) / 0.278`** |
| `v3.1-pro` | `FP16 / 164.2M` | `0.7615` (`FPR 1.5%`) | `0.5224 / 88.7%` | `0.8637 (13.0%)` | `9/13 (69%) / 0.663` |
| **`v3.2-pro`** | `FP16 / 164.2M` | `0.7305` (`FPR 0.5%`) | **`0.7921 / 5.3%`** | **`0.8937 (21.0%)`** | `4/13 (31%) / 0.313` |

*(注：前 2 行为 `600/919/400` 同批评测；后 4 行 `FP16` 为 `400/300/250` 同批严格等口径对比；13 张实拍图为全量复测，均不入库。)*

### 关键发现
1. **`v3.2-mid-fp16` 成为端侧主力王者**：
   - 13 张真实小红书/抖音短视频 ROI 误报从 **`9/13 (69%)` 清零至 `0/13 (0%)`**（均分从 `0.672` 降至 `0.278`），`FULL` 全屏误报也从 **`9/13 (69%)` 降至 `2/13 (15%)`**；
   - `Val` 视频域 AUC 从 **`0.4701` 暴涨至 `0.7918`（`+0.3217`）**，误报从 **`94.7%` 砸至 `8.7%`（`-86.0 pt`）**；
   - **`Blind Test (Tiny-GenImage)` 同步跃升 `+0.0612`**（`0.6833 → 0.7445`，误报压至 **`0.5%`**），证明消除画质捷径后模型真正学到了可泛化的 AI 生成特征。
2. **量化风险实锤（禁用 `DINOv2 mm8`）**：
   - `v3.2-mid-mm8` 量化后视频域大幅退化（`VidAUC 0.5755`, `VidFPR 39.5%`）；
   - `v3.2-pro-mm8` 与 `fp16` 在相同 96 张盲测样本上出现显著 logit 偏移（`mean -3.777` vs `-5.242`），动态量化不稳定。因此端侧坚决选用 **`FP16`（`41.79 MB`）**。
3. **`v3.2-lite` 视频域修复显著**：`VidAUC` 从 `0.4546` 跃升至 `0.7214`（`+0.2668`），`VidFPR` 压至 `0.4%`，`D03` 加工准升至 `81.1%`（较 `v3.1-lite` `+7.7 pt`）。

---

## 4. Android `3.2.0-mid` 端侧升级摘要

- **资产组合（总计 `144.50 MB`，全员零 `ConvInteger`）**：
  - 视觉：`v3.2-mid`（`DINOv2-Small FP16`, `41.79 MB`, `T=1.50, th_alert=0.7746, th_watch=0.48`）
  - 声学：`v3.1-mid`（`WavLM-6L MM8`, `76.60 MB`, `T=1.40, th_alert=0.68, th_watch=0.45`）
  - 文本：`v3.1`（`MiniRBT-h256 INT8`, `25.98 MB`, `th_risk=0.78`）
- **推理优化**（`SilverEyeOrtEngine.kt`）：
  - 视觉 `FP16 ViT` 会话改走 `CPU-2T 零自旋`（`preferXnnpack = false`），规避 XNNPACK FP16 回退抖动；
  - `mergeDomAndVisualBlocks` 新增**单视频单主框**策略：主画面块占比 `>= 30%` 时仅扫描 1 个主框，将单帧 `DINOv2-Small` 推理耗时大幅压降。
- 版本号升至 `versionCode = 6` / `versionName = "3.2.0-mid"`，构建产物 `android/SilverEye-v3.2.0-mid-debug.apk`。

---

## 5. `v3.2.1-mid-vad` 端侧声学抗 BGM / 嘈杂音效加固（封版发布）

真机 `3.2.0-mid` 实测期间，视觉真人误报已显著改善，但暴露出**纯 BGM 与带嘈杂背景音效短视频偶发音频误报**问题。

### 根因实锤与 610 条真实背景音库摸底
- 核查发现原训练期 `02_cleaned/bgm_noise` 仅含 60 条代码合成正弦和弦（0 条真实音乐/环境噪声），且原 `SignalDsp.kt` 能量/频带门控无法拦截能量集中在 `125~3800Hz` 的纯音乐与环境音效，导致纯 BGM 与口播句间停顿空档被直接送入声学模型；
- 新建 [scripts/v33_build_audio_bgm_data.py](../scripts/v33_build_audio_bgm_data.py) 从开源库拉取构建 **610 条 16kHz 真实背景音验证库**（`lewtun/music_genres` 多流派真实流行音乐 360 条 + `FluidInference/musan` 真实环境音效 250 条，532 个独立源文件，跨 `train / val / calib` 重叠 = `0`，审计报告 [reports/v33_audio_bgm_audit.json](../reports/v33_audio_bgm_audit.json)）。

### 端侧架构级修复（+2.14 MB 零 `ConvInteger`，免重训精准止血）
1. **集成工业级 `Silero VAD v5` ONNX**（[SileroVadEngine.kt](../android/app/src/main/java/com/silvereye/app/engine/SileroVadEngine.kt)，`2.14 MB`，全子图递归审计零 `ConvInteger`）：逐 32ms 帧精准识别说话人声，拦截纯音乐/鼓点/环境噪声；
2. **句间 BGM 空档剥离**：自动切除 3 秒滑窗中的片头与句间纯 BGM 段，仅将提纯后的纯净说话片段重组送入 `audio_branch.onnx` 与 `Paraformer-ASR`；
3. **嘈杂背景温和阻尼保护**（[SilverEyeOrtEngine.kt](../android/app/src/main/java/com/silvereye/app/engine/SilverEyeOrtEngine.kt)）：当 Silero VAD 检测到人声被强背景音明显掩蔽且声学后期头识别为 `背景音乐 BGM / 复合后期` 时，对边缘正分施加温和阻尼（清晰 AI 配音 VAD 置信度 `>0.90`，零衰减）；
4. **修复切入纯 BGM 段旧分残留**（[LiveTemporalSmoother.kt](../android/app/src/main/java/com/silvereye/app/engine/LiveTemporalSmoother.kt)）：连续 2 帧无有效人声自动清空历史音频平滑缓存，避免旧分数锁死屏幕。

### 全新 `val` 真实音乐 & 环境噪声实测消融结果

| 评测场景（全新未见 `val` 样本） | `v3.2.0` 裸跑（无 Silero VAD） | **`v3.2.1-mid-vad`（上线后）** | 变化 |
| :--- | :---: | :---: | :---: |
| **纯真实环境音效/噪声**（24 条） | 均分 `0.842` ｜ 红灯 **`87.5%`** | 放行 `0.0%` ｜ 红灯 **`0.0%` (0/24)** | **`-87.5 pt`** |
| **纯真实多流派音乐**（24 条） | 均分 `0.641` ｜ 红灯 **`58.3%`** | 放行 `16.7%` ｜ 红灯 **`4.2%` (1/24)** | **`-54.1 pt`** |
| 真人清晰口播 + 真实音乐（`SNR +10 ~ -3 dB`） | 红灯 `0.0%`（均分 `0.015~0.057`） | 红灯 **`0.0%`** | 零漏杀稳态 |
| 真人清晰口播 + 真实噪声（`SNR +10 ~ -3 dB`） | 红灯 `0.0%`（均分 `0.007~0.056`） | 红灯 **`0.0%`** | 零漏杀稳态 |

- 端侧正式封版：`versionCode = 7` / `versionName = "3.2.1-mid-vad"`，同步发布正式签名 Release APK 与 GitHub Release（Tag `v3.2.1-mid-vad`）。
