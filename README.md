# 银龄慧眼（SilverEye）—— 面向老年群体的多模态短视频 AI 合成鉴伪与风险提示系统

> **统一轻量底座 `SilverEye-Base v1` · 7.204 M 参数 · 4 路端侧 ONNX（INT8 ~7.56 MB）· 全维度零泄露数据治理 · 本地实时鉴伪检测台**

![银龄慧眼多模态系统架构](docs/project_archive/01%20%E9%A1%B9%E7%9B%AE%E6%B1%87%E6%80%BB/%E5%A4%9A%E6%A8%A1%E6%80%81%E5%80%99%E9%80%89%E6%9E%B6%E6%9E%84.png)

---

## 一、项目全景与仓库结构

本仓库集中收纳了 **「银龄慧眼」** 项目截至目前的全部核心资产：统一基础模型架构、全链路开源数据清洗与零泄露体检管线、支持 Epoch 级原子断点续训与 Anthropic 风格实时监控面板的训练引擎、已训练完成的 **`SilverEye-Base v1` 完整权重与 4 个端侧 ONNX 模型**、本地实时短视频鉴伪检测台，以及完整的项目研究档案与后续演进路线。

```text
SilverEye/
├── README.md                              # 项目总览与快速上手指南
├── requirements.txt                       # Python 依赖清单
├── docs/
│   ├── ROADMAP.md                         # 通用底模 V2 升级清单 & 五大候选研究方向全景（A-E 中立梳理）
│   └── project_archive/                   # 完整项目阶段资料包（汇总/研究台账/五方向图解/查新证据库/申报依据）
├── src/silvereye/
│   ├── model.py                           # SilverEyeBase (7.204M)：MobileNetV3+NPR / LiteSpecResNet-SE / 2L-Text / QualityGatedFusion
│   ├── augmentations.py                   # 短视频视觉退化 + 内存BGM缓存 + 37×加速 GPU 批量 STFT/Log-Mel/Delta 前端
│   ├── dataset.py                         # 四模态 Dataset 与确定性中文字符哈希分词器
│   ├── monitor.py & dashboard.html        # 零外部依赖实时监控服务（6006 端口 + Anthropic 暖纸刊物风界面 + 公网隧道）
│   ├── inference.py & demo_ui.html        # 纯 ONNXRuntime 本地推理引擎与实时 AI 视频/截图鉴伪台前端
│   └── env_config.py                      # Windows / Linux 云端自适应路径与缓存隔离配置
├── scripts/
│   ├── 00_register_licenses.py            # 开源数据集许可证自动备案归档
│   ├── 01_prepare_vision.py               # 视觉五道安检清洗、5维画质特征与 pHash 去重
│   ├── 02_prepare_audio.py                # 声学多声码器均衡抽样、VAD 去静音与双盲说话人切分
│   ├── 03_prepare_text.py                 # 中文文本三任务清洗与长度捷径消除
│   ├── 04_prepare_av_paired.py            # 严格 split 内隔离构造音画四组合（RR / RF / FR / FF）
│   ├── 05_shortcut_audit.py               # 全模态跨集零泄露 & 物理属性偏移（Cohen's d）自动体检器
│   ├── 06_pack_for_cloud.py               # 云端强卡无压缩高速 tar 一键部署打包器
│   ├── 07_ingest_local_videos.py          # 自建实拍短视频接入脚本
│   ├── train_silvereye_base.py            # 三阶段自动接力训练引擎（原子断点续训 + 困难样本挖掘 + 公平校准 + ONNX 校验）
│   └── run_local_demo.py                  # 本地实时 AI 短视频/图片/音频/网页录屏鉴伪台（端口 7860）
├── 00_manifests/                          # 全部开源许可证原文（CC-BY-4.0 / Apache-2.0 / MIT）与清洗统计 JSON
├── 04_packed/run_on_cloud.sh              # 云端强卡一键启动脚本（默认断点续训 + 6006 监控面板）
├── checkpoints/
│   ├── silvereye_base_phase1.pt           # V1 Phase 1 三路单模态最优基线权重（27.7 MB）
│   ├── silvereye_base_final.pt            # V1 完整融合最终权重（27.7 MB）
│   └── onnx_export/                       # 4 个已通过 ONNXRuntime 校验的端侧 ONNX 模型（总计 27.56 MB FP32）
└── reports/
    ├── data_audit_report.md               # 全模态零泄露与反捷径体检报告（PASS）
    ├── full_train_summary.json            # V1 完整训练与 5 套盲测战报
    ├── live_status.json & metrics_history.jsonl  # 完整逐 Epoch 训练曲线持久化日志
    └── silvereye_base_cached_features.npz # 离线特征与 logits 缓存（供 CPU 0 算力反复消融/画图）
```

---

## 二、核心架构设计亮点（`SilverEye-Base`，7.204 M 参数）

1. **三模态四路输入 + 物理任务隔离**：
   - **视觉分支（1.784 M）**：`MobileNetV3-Small` + 局部高频残差支路 `NPR-Lite` + 5 维画质门控（清晰度/块效应/亮度/对比度/熵）。
   - **声学分支（2.137 M）**：`LiteSpecResNet-SE`（均值+标准差统计池化）+ 5 维声学质量门控（有效人声时长/占比/SNR/频谱带宽/过零率）。
   - **文本与场景分支（2.366 M）**：零外部词表哈希分词 + 2 层 192d 标准 Transformer，独立输出 5 类场景、AI 文案与涉老风险；通过**固定加性注意力掩码 + `detach` 双保险**，文本内容变化对音画鉴伪输出的影响经单元测试验证严格为 `0.00e+00`。
   - **质量门控融合（0.917 M）**：保留独立分路证据，支持单样本级缺失模态注意力屏蔽（无有效人声或画面缺失时真跳过计算，绝不将静音误判为真人）。
2. **100% 端侧标准算子**：彻底规避 PyTorch 私有融合 Transformer 算子，4 个 ONNX 子图在 ONNXRuntime 下最大数值误差均 `≤ 1.79e-6`。

---

## 三、`SilverEye-Base v1` 数据规模与零泄露实测战报

### 1. 本地精洗数据资产与反捷径体检（详见 [reports/data_audit_report.md](reports/data_audit_report.md)）

| 模态 | 精洗总量 | 核心构成与防泄露隔离 | 零泄露 / 物理捷径体检 |
| :--- | ---: | :--- | :--- |
| **视觉（Vision）** | **8,266 张** | `OpenFakeTiny` 全 6 分片（`core` 3,736 + 社媒二次压缩 `reddit` 1,234，占比 60.1%）+ `CelebDF-WithID`（1,036 独立视频，3,296 张）；留出 `flux.2-klein-9b`（118 张）作未知生成器盲测 | `phash` / `group_id` **零泄露 PASS**；全指标无 `HIGH` 捷径（`width/height/laplacian/brightness` 全 `LOW`） |
| **声学（Audio）** | **19,088 条** + 60 BGM | `CFAD` 10 分片（**11 种训练集假语音声码器/机制** + **5 大中文真人库含真实手机自录**）+ `InTheWild` 野外底噪（1,600 条）+ `AISHELL-1`；精准说话人隔离（`train=1,634 / calib=174 / val=218 / blind_test=219` 位）；双盲留出 `world`(450) + `tacohifigan`(24) | `speaker_id` / `fingerprint` **零泄露 PASS**；`train ∩ unseen` 说话人交集严格为 `0`；无 `HIGH` 捷径 |
| **文本与场景（Text）** | **31,105 条** | `HC3-Chinese`、`THUCNews`、中文医疗问答、`ChnSentiCorp`、`Chinese-Spam-Dataset`、`Elder-Fraud-QA` | `text_hash` / `group_id` **零泄露 PASS**；风险任务消除长短文捷径 |
| **音画配对（AV Paired）** | **22,000 对** | 在各自 split 内部严格隔离构造 `RR / RF / FR / FF` 四组合，完整对齐 5 维质量向量 | 实体与说话人跨集 **零泄露 PASS** |

### 2. V1 完整盲测成绩与 ONNX 校验（详见 [reports/full_train_summary.json](reports/full_train_summary.json)）

| 评测任务 / 指标 | V1 实测结果 | 备注 |
| :--- | :---: | :--- |
| **文本盲测（3,090 条）** | 场景 **`95.95%`** ｜ AI 文案 AUC **`0.9729`** ｜ 风险 AUC **`0.9464`** | 综合 `0.9596`，与验证集零落差 |
| **视觉盲测（同域 / 未知新生成器）** | 同域 AUC **`0.9221`** ｜ `flux.2-klein-9b` AUC **`0.7691`** | 单图 ONNX 推理 ~28 ms |
| **声学盲测（同域 / 双盲未知声码器）** | 同域 AUC **`0.9031`** ｜ `world+tacohifigan` AUC **`0.7485`** | 单段 ONNX 推理 ~47 ms |
| **音画对照（同 5% 校准基线）** | `FR` 检出：**M1 平均 `25.5%` → M2 分路 `52.83%`**；`RF` 错指画面：**M3 仅 `1.0%`**；`Unseen` 误报：**M3 `7.67%` 最低** | 实证单路合成会被简单平均掩盖 |
| **4 路端侧 ONNX 校验** | `vision`(6.83M) / `audio`(8.16M) / `text`(9.04M) / `fusion`(3.53M) | 最大误差 **`≤ 1.79e-6`**，INT8 估算 ~7.56 MB |

---

## 四、快速上手

### 1. 直接运行本地实时 AI 视频鉴伪检测台（无需重训，开箱即用）
克隆仓库并安装依赖后，直接加载 `checkpoints/onnx_export/` 下的 4 个 ONNX 模型即可本地实测：

```bash
pip install -r requirements.txt
python scripts/run_local_demo.py --host 127.0.0.1 --port 7860
```
浏览器打开 `http://127.0.0.1:7860`，支持：
- 拖入任意 `.mp4 / .mov / .mkv / .webm` 短视频、图片或音频（需系统已安装 `ffmpeg`）；
- 刷网页视频时按 `Win+Shift+S` 截图 → 页面内 `Ctrl+V` 粘贴秒测；
- 点击 **“选取窗口/标签页截帧检测”** 或 **“录制 4 秒网页音画检测”** 直接检测正在播放的网页短视频。

### 2. 从零复现数据清洗与完整训练（支持断点续训与 6006 实时监控面板）
```bash
# 1. 许可登记与四路开源数据下载清洗（需联网，原始与清洗数据不随仓库分发）
python scripts/00_register_licenses.py
python scripts/01_prepare_vision.py
python scripts/02_prepare_audio.py
python scripts/03_prepare_text.py
python scripts/04_prepare_av_paired.py
python scripts/05_shortcut_audit.py

# 2. 启动三阶段训练（GPU 批量频谱加速 + Epoch 级断点续训 + 6006 实时监控面板）
python scripts/train_silvereye_base.py \
  --data-root . \
  --resume \
  --vision-pretrained \
  --batch-size 64 \
  --num-workers 4 \
  --monitor-port 6006
```
若部署至云端强卡（如 RTX 4090 / AutoDL），可运行 `python scripts/06_pack_for_cloud.py` 生成单文件高速 tar 包，并在云端执行 `bash run_on_cloud.sh`（加 `ENABLE_TUNNEL=1` 可自动开启公网 HTTPS 监控链接）。

---

## 五、开源数据许可与合规声明

本项目严格遵守所有上游开源数据集许可协议，**仓库中不包含任何原始或切片后的第三方音视频/图像数据集文件**，仅提供清洗复现脚本、聚合统计表与模型权重。完整许可清单及协议原文归档于 [00_manifests/license_registry.csv](00_manifests/license_registry.csv) 与 [00_manifests/licenses/](00_manifests/licenses/)。
