---
dataset_info:
  features:
  - name: image
    dtype: image
  - name: label
    dtype: string
  - name: original_file_name
    dtype: string
  splits:
  - name: train
    num_bytes: 1009870392.28
    num_examples: 73660
  - name: validation
    num_bytes: 107841531.05
    num_examples: 9975
  - name: test
    num_bytes: 133852812.125
    num_examples: 10165
  download_size: 1196075366
  dataset_size: 1251564735.455
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---
