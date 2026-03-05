# Massive-Multi-Domain-UIE
This repository contains the code of our research paper MMUIE[]

## Installation
To ensure a clean setup and avoid dependency conflicts, it is highly recommended to use a virtual environment (venv or conda).
```
# Create the environment
conda create -n my_env_name python=3.10

# Activate the environment
conda activate my_env_name

# Install Dependencies
pip install -r requirements.txt
```

## Data
|Dataset|Link|
|-----|-----|
|MMUIE|https://huggingface.co/datasets/shuyi-zsy/MMUIE|
|Re-DocRED|https://github.com/tonytan48/Re-DocRED|
|DWIE|https://github.com/klimzaporojets/DWIE|
|SciERC|https://nlp.cs.washington.edu/sciIE/|

## Experiments

[//]: # (训练好的模型可以在https://huggingface.co/shuyi-zsy/MMUIE上找到。如果需要使用自己的数据进行训练，可以按照下面的步骤进行。)
The trained models can be found at https://huggingface.co/shuyi-zsy/DocUIE. If you need to train with custom data, you can follow the steps below. Alternatively, for convenience, you may use automated pipelines, such as [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for inference. Simply modify the model and dataset parameters.
### 1) fine-tuning
```
cd bash
bash finetune.sh
```
### 2) inference
```
cd bash
bash inference.sh
```
### 3) evaluation
```
cd bash
bash eval.sh
```
### 4) dataset construction (optional)

[//]: # (处理好的数据放在了Data文件夹里，如果需要重新处理数据，可以按照下面的步骤进行。)
The processed data is in the `/Data` folder. If you need to reprocess the data, you can follow the steps below.
- Convert data format for training and evaluation.
    ```
    cd bash
    bash convert_data.sh
    ```
- Merge RE data and NER data for training.
    ```
    cd bash
    bash merge_re_ner.sh
    ```
- Merge data from different domains for training.
    ```
    cd bash
    bash merge_domains.sh
    ```
