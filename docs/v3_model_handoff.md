# SilverEye-Base v3.0 模型接手指南

**2026-12-16 · 视觉 + 声学（66,000 条）与新版文本（41,693 条）三模态训练前准备与防泄露审计已全部 100% 收口，文本方案 B 冒烟与 ONNX 导出验证已全绿通过！**
- 视觉/声学正式切分：`03_splits_v3/vision_splits_v3.parquet`（33,500 条，SHA-256 `efa4e250b9189685…`）、`03_splits_v3/audio_splits_v3.parquet`（32,500 条，SHA-256 `97952f0ce87eddd4…`）及 `reports/v3_dedup_audit.json`；
- **新增 v3 文本正式切分（用户确认升级文本模态）**：`03_splits_v3/text_splits_v3.parquet`（**41,693 条**，SHA-256 `ed675fe93a729913…`；`train 33,159 / val 2,445 / calib 2,442 / blind_test 3,647`）、40 条独立对抗压力探针 `03_splits_v3/text_adversarial_probes.jsonl` 及 `reports/v3_text_dedup_audit.json`（L1 规范化哈希 + L2 字符 3–4 gram 模板 + L3 中心化中文语义三重去重，跨 split 全维 0 交集，旧训练 0 暴露，`blind_test` 整库留出 `leon202508_phone` 电话 ASR、`chifraud_t2023` 未来年份黑产与 `vanila434` 涉老留出集）；
- **文本方案 B 前提验证通过**：`scripts/v3_train_text.py`（`hfl/minirbt-h256` 10.45M 底座 + 21,128 零碰撞中文词表 + 长文案滑窗防藏尾钩 + 4 任务 Masked 多头）本机 RTX 3050 冒烟实测 `237.0 samples/sec`、峰值显存 `1,537 MB`、INT8 ONNX 仅 `10.62 MB`（双句变长校验误差 `2e-06`、CPU 单条 `8.28 ms`）。**尚未启动正式全量训练**，下一步可直接在本机 ~12 分钟跑完文本全量正式训练，或同步准备视觉/声学方案 B 打包上云。

主目录为 `D:\SilverEye-Workspace`，当前 `main` 已推至 `71a7bf0`（含 Android 端侧阶段 0 修复）。本指南、`reports/v3_dedup_audit.json` 和 `scripts/v3_*` 脚本保留在本地工作区，未提交。原中文资料包只读。

## 已确定的范围

- 只做模型、数据、模型评测及接口交付。用户选择“媒体加工分析助手”。分别给出音画合成、加工类型、加工强度、证据是否充分。多种加工可以同时存在。不能用一个合成分数猜处理原因，不能把置信度当作美颜程度。
- 真实来源上的美颜、磨皮、滤镜、贴纸、降噪、补帧保留真实来源标签。变声单列“原声改变”，传统变调不可直接等同 AI 克隆。缺标签标未知。文案风险与音画严格隔离，冻结 v2.1.1 文本分支。
- 保留生成图像与视频、合成配音、数字人、换脸、克隆、口型驱动的研究范围。性能优先，暂不设体积上限，优先压低真人误报。预训练、专用特征、蒸馏按实验收益选用。
- 首批 D01–D08 合计目标约 66,000 份，包含派生版本。暂缓大规模扩容、全模型联训和付费云训练。预算按小样本实测再决定。用户已确认方向，无需重复询问旧文档里的三个开关。
- 后续每次模型迭代从开始处理本轮任务到汇报最多 150 分钟。按[限时排期](v3_model_schedule.md)执行。原[交接规范](v3_handoff_spec.md)第 3 节保留历史故障证据，第 8 节保留发布验收参考。旧版阶段 0、扩容计划和发布步骤不代表当前待执行操作。

## 当前已通过审计的实物（精确 66,000 条，零缺口）

下列数据已由 [v3_export_audit.py](../scripts/v3_export_audit.py) 全量校验落盘至 `03_splits_v3/` 与 `reports/v3_dedup_audit.json`（`vision_splits_v3.parquet` SHA-256 `efa4e250b9189685…`；`audio_splits_v3.parquet` SHA-256 `97952f0ce87eddd4…`）：

| 集合 | 首批目标 | 已审计实数与透明说明 |
|---|---:|---|
| D01 真实画面 | 10,000 | **10,000**（`train 8,500 / val 750 / calib 750`；全 `.jpg`；FFHQ 3,620 + LFW 4,561 + OpenFakeTiny 1,819） |
| D02 合成画面 | 10,000 | **10,000**（`train 8,500 / val 750 / calib 750`；全 `.jpg`；SFHQ 4,619 + StyleGAN 3,184 + OpenFakeTiny 1,452 + CelebDF 502 + 独立演员换脸 **FaceForensics-DFD 243**，其中 DFD 零演员重叠覆盖 `train 41 / val 88 / calib 114`） |
| D03 视觉加工 | 10,000 | **10,000**（10 种加工各 500 Real + 500 Fake，严格继承父 split；**100% 统一 `.jpg (Q=95)`** 消灭格式捷径；磨皮已升级为「中心椭圆 + YCrCb 肤色软掩码」并诚实标注为模拟处理） |
| D04 真人录音 | 10,000 | **10,000**（`train 8,000 / val 1,000 / calib 1,000`；全 `.flac` 且 100% `≥ 0.8s`；`CFAD-selfrecording` 1,412 条 `unresolved` 整块锁在 `train` 侧，经 3D-Speaker 跨集声纹体检最高余弦仅 **`0.5667`**） |
| D05 合成声音 | 10,000 | **10,000**（`train 8,000 / val 1,000 / calib 1,000`；全 `.flac` 且 100% `≥ 0.8s`；含 `VITS-fanchen-C` 1,500 条：`train 1,032 / val 233 / calib 235`，其余为 CFAD 7,810 + InTheWild 690） |
| D06 声音加工 | 10,000 | **10,000**（10 种加工各 500 Real + 500 Fake，全 `.flac`，**100% 严格 `≥ 0.8s`（0 条例外）**，严格继承父 split，BGM 按 split 隔离） |
| D07 场景回归 | 1,000 | **1,000**（10 张真机截图 `phone_regression` + 990 张 `OpenFakeTiny-Reddit`；全 `.jpg`；仅作回归，与 D08 交集为 0） |
| D08 家族盲测 | 5,000 | **5,000（0 缺口）**（视觉 Tiny-GenImage 对称 **2,500**；音频对称 **2,500** = AISHELL-1 1,250 + **eSpeak 417 + Kokoro v1.1-zh 多音色现代神经 TTS 417 + SAPI 416**，三大独立家族均衡全覆盖） |

[暂停记录](v3_dataset_progress.md)保留原始统计。旧版回归已完成 10 张整屏诊断和 20 组音频对照，结果在 `02_cleaned_v3/eco_val/baseline_v2_1.json`。这些案例已看过，只能回归。整屏诊断不代表 Android 裁边后的表现。

## 第 1 步　核对现场和补齐缺口

先在 PowerShell 做只读核验。若 HEAD、清单或脚本不同，先确认后续修改，再决定从哪里继续。

```powershell
Set-Location D:\SilverEye-Workspace
git --no-optional-locks status -sb
git rev-parse HEAD
Get-ChildItem .cache/v3prep,03_splits_v3,checkpoints/v3_baseline
Get-Content checkpoints/v3_baseline/SHA256SUMS | ForEach-Object {
    $digest, $name = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path 'checkpoints/v3_baseline' $name)).Hash -ne $digest) { throw $name }
}
```

所有临时文件、缓存、模型和数据保存在工程或 `D:\dev`。保留 `01_raw_v3/`、`02_cleaned_v3/`、`.cache/v3prep/`、`.cache/v3pkgs/`、`.cache/v3audio/` 与旧版原数据。先核实源文件可用范围及许可，私人截图留在本地。脚本依赖本机虚拟环境和缓存的 FAISS、sherpa-onnx、Pedalboard、DINOv2 及 3D-Speaker。不要清空缓存重来。

**以下命令仅供恢复时逐项执行。** 每条结束检查退出码和产物，失败先处理原因。音频有现成中间结果，能独立推进。视觉只缺 140k 的一个分片，停时有 53 个分块。先核对本地元数据与目标 SHA-256，沿用分块。该下载器读取 main 并按本地摘要检查拼接结果，已存在的完整文件会被跳过，需单独校验。若来源不能使用，修改视觉输入清单后重新统计缺口。

```powershell
$py = 'D:\SilverEye-Workspace\.venv\Scripts\python.exe'
$env:TEMP = $env:TMP = "$PWD\.cache\tmp"
$env:HF_HOME = "$PWD\.cache\huggingface"
$env:TORCH_HOME = "$PWD\.cache\torch"
$env:MODELSCOPE_CACHE = "$PWD\.cache\modelscope"
$env:NUMBA_CACHE_DIR = "$PWD\.cache\numba"
& $py -B scripts/v3_fetch_chunks.py 'TheKernel01/140k-Real-and-Fake-Faces:data/train:0:1'
& $py -B scripts/v3_images.py faces
& $py -B scripts/v3_features.py vision faces
```

确认 `.cache/v3prep/faces.parquet` 与 `faces.npz` 行号、ID 一致。现有 originals、cdf、tiny、sfhq 已有清单和特征。音频有 audio 的 5 份和 neural 的 1 份特征。内容改变时只重建受影响的清单和特征，随后重新聚类。

## 第 2 步　修复切分，再批量派生

1. 先修 [v3_select.py](../scripts/v3_select.py)。当前 D08 按类别各取最多 1,250，只检查两类存在。之前因合成少 8 条而失败，放宽断言后未复跑。优先补足 8 条通过去重的新留出朗读，或按较小类对称取 1,242 条并记录实际缺口。禁止重复填充。新增样本须进入清单及特征，重新去重。
2. 检查旧版训练暴露。当前分配没有按 `old_split` 排除旧训练样本。若继承旧权重，旧训练样本及其同源组只能留在训练侧或隔离。缺失的说话人、人物、文案和来源 ID 必须补查或隔离，不能把空字段当作独立身份。核查 D07 与 D08 之间的交集。确认留出家族和别名完全未进入训练、验证、校准。旧版见过的家族单列。未验证最新生成器及现代中文克隆前不得宣称通过外推验收。
3. 按顺序运行下列前两条。旧版 `vision_grouped.parquet` 缺少新增来源，不能传 `reuse`。核对两个 `*_pick.parquet` 的来源分布、类别、跨集交集后，才执行后两条。

```powershell
& $py -B scripts/v3_select.py audio
& $py -B scripts/v3_select.py vision
& $py -B scripts/v3_edits.py audio
& $py -B scripts/v3_edits.py vision
```

4. [加工脚本](../scripts/v3_edits.py)每种处理计划 1,000 份，真、假来源各 500。抽查各档效果、重复、变声与自然音高混淆。所有派生项继承父样本分组和切分。加工标签与来源标签分开，避免通过 PNG/JPEG 格式、压缩或背景音乐猜标签。
5. **最终合并、审计及导出脚本仍需编写。** 上述命令只产生缓存。合并各模态的 `*_pick.parquet` 与 `*_edits.parquet`，检查每条路径、可解码性、摘要、父子对应、标签、来源授权及各集实数。验证跨集 SHA、感知与语义近重复簇、视频、人物、说话人、文本、父源和留出家族。未知信息单列覆盖率。核查训练真假均衡、验证选模、校准独立、回归和封存盲测各自用途。
6. 审计通过后输出 `03_splits_v3/vision_splits_v3.parquet`、`03_splits_v3/audio_splits_v3.parquet` 及 `reports/v3_dedup_audit.json`。记录版本摘要、各集样本数、排除理由和短缺。先汇报，禁止拿未通过审计的缓存直接训练。

## 第 3 步　模型迭代与交付

首轮建议验证变调与自然高低音的区别。复用冻结的声学特征，只训练一个加工检测头，按说话人分组，同一原声与变调版配对。用验证集比较自然原声误报、变调召回、不同处理算法的泛化和拒判比例。若只测了一种算法，结论限于该算法。之后逐轮验证中文 TTS、降噪、磨皮，再评估融合。首轮训练入口、加工头和评测代码仍待实现。

使用 [run_v3_iteration.py](../scripts/run_v3_iteration.py) 包住整轮本机流程。默认上限 8,700 秒，启动前耗时须从中扣除。第 105 分钟停优化，第 130 分钟完成评测，第 145 分钟终止计算，150 分钟内汇报。阶段节点需由流水线执行，计时器只管总时限和子进程。失败不替换稳定权重。新目录保存候选，避免旧训练脚本默认写回基线。每轮记录耗时、数据版本、改动、指标、失败样本和保留决定。

候选稳定后在独立校准集拟合偏置和温度，单独检查概率可靠性与强度等级。冻结后才开最终盲测。交付 ONNX、校准参数、预处理、标签字典、参考推理和测试向量给 Android 负责人。由应用侧完成数值对齐和真机验收。每次暂停更新这份指南的日期、最后通过的检查、失败原因和下一条可执行操作。
