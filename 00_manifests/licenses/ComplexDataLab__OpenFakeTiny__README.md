---
dataset_info:
- config_name: core
  features:
  - name: image
    dtype: image
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: model
    dtype: string
  - name: type
    dtype: string
  - name: release_date
    dtype: string
  splits:
  - name: train
    num_bytes: 1735566609
    num_examples: 1250
  - name: validation
    num_bytes: 1596576694
    num_examples: 1250
  - name: test
    num_bytes: 730876732
    num_examples: 1250
  download_size: 4070018486
  dataset_size: 4063020035
- config_name: reddit
  features:
  - name: image
    dtype: image
  - name: prompt
    dtype: string
  - name: label
    dtype: string
  - name: model
    dtype: string
  - name: type
    dtype: string
  - name: release_date
    dtype: string
  splits:
  - name: test
    num_bytes: 822343181
    num_examples: 1250
  download_size: 806656744
  dataset_size: 822343181
configs:
- config_name: core
  data_files:
  - split: train
    path: core/train-*
  - split: validation
    path: core/validation-*
  - split: test
    path: core/test-*
- config_name: reddit
  data_files:
  - split: test
    path: reddit/test-*
---
