# SilverEye-Base 本地数据清洗与反捷径体检报告

生成时间：`2026-12-14 21:04:19`

## 1. 视觉模态体检（Vision）
- 精洗样本总量：**8,266** 张 | 划分：`{'train': np.int64(5932), 'blind_test': np.int64(801), 'val': np.int64(778), 'calib': np.int64(637), 'unseen_gen_test': np.int64(118)}`
- 跨集零泄露检查：`[{'key': 'phash', 'zero_leakage': True, 'overlaps': {}}, {'key': 'group_id', 'zero_leakage': True, 'overlaps': {}}]`

| 属性 | 真样本均值 | 假样本均值 | Cohen's d | 捷径风险 |
| :--- | ---: | ---: | ---: | :---: |
| `width` | 360.997 | 343.198 | 0.141 | **LOW** |
| `height` | 346.308 | 351.943 | 0.044 | **LOW** |
| `laplacian_var` | 1211.383 | 614.27 | 0.367 | **LOW** |
| `blockiness` | 1.038 | 1.11 | 0.6 | **MEDIUM** |
| `brightness` | 0.431 | 0.398 | 0.229 | **LOW** |

## 2. 声学模态体检（Audio）
- 精洗样本总量：**19,088** 条（全统一 16kHz 单声道 + 响度归一 + 去首尾绝对静音）| 划分：`{'train': np.int64(12113), 'calib': np.int64(2272), 'val': np.int64(2191), 'blind_test': np.int64(2038), 'unseen_vocoder_test': np.int64(474)}`
- 跨集零泄露检查：`[{'key': 'speaker_id', 'zero_leakage': True, 'overlaps': {}}, {'key': 'fingerprint', 'zero_leakage': True, 'overlaps': {}}]`

| 属性 | 真人均值 | 合成均值 | Cohen's d | 捷径风险 |
| :--- | ---: | ---: | ---: | :---: |
| `duration_sec` | 4.102 | 3.328 | 0.57 | **MEDIUM** |
| `speech_dur_sec` | 2.752 | 2.083 | 0.675 | **MEDIUM** |
| `speech_ratio` | 0.67 | 0.621 | 0.533 | **MEDIUM** |
| `snr_db` | 20.524 | 17.358 | 0.499 | **MEDIUM** |
| `spec_bandwidth_hz` | 1442.117 | 1590.27 | 0.585 | **MEDIUM** |

## 3. 文本与场景模态体检（Text & Scene）
- 精洗样本总量：**31,105** 条 | 划分：`{'train': np.int64(22412), 'blind_test': np.int64(3090), 'val': np.int64(3084), 'calib': np.int64(2519)}`
- 跨集零泄露检查：`[{'key': 'text_hash', 'zero_leakage': True, 'overlaps': {}}, {'key': 'group_id', 'zero_leakage': True, 'overlaps': {}}]`

| 属性 | 负类均值 | 正类均值 | Cohen's d | 捷径风险 |
| :--- | ---: | ---: | ---: | :---: |
| `char_len` | 162.902 | 222.477 | 0.702 | **MEDIUM** |
| `char_len` | 16.949 | 33.646 | 0.498 | **MEDIUM** |

## 4. 音画四组合配对表体检（AV Paired）
- 配对总量：**22,000** 条
- 视觉实体 & 说话人跨集零泄露检查：`[{'key': 'vision_group_id', 'zero_leakage': True, 'overlaps': {}}, {'key': 'audio_speaker_id', 'zero_leakage': True, 'overlaps': {}}]`

---
### 总体放行结论：**PASS（全部零泄露）**

> 说明：若某物理属性（如 `width` / `snr_db` / `char_len`）显示 `MEDIUM/HIGH` 偏移，训练期 DataLoader 必须强制启用统一随机裁剪缩放、BGM 混音重编码或长度截断对齐，避免模型利用物理分布捷径作弊。