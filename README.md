# Transformer-from-Scratch 实验报告

## 📘 项目简介

本项目实现了一个 **从零构建的 Transformer 模型**，包含编码器（Encoder）和解码器（Decoder）结构，支持多头注意力、前馈网络、残差连接与层归一化。
同时在进阶部分引入了：

* 学习率调度（CosineAnnealing）

* 梯度裁剪

* AdamW 优化器

* 模型保存与加载

* BLEU 分数评估

* 消融实验（A/B/C/D 四组配置）

## ⚙️ 环境与依赖

### 环境要求

* Python >= 3.9

* PyTorch >= 2.0

* datasets

* sacrebleu

* matplotlib

* tqdm

### 安装依赖

```bash
pip install torch datasets sacrebleu matplotlib tqdm
```

## 💻 硬件要求

由于本实验使用 **小规模平行语料（opus_books 英法子集）**，
可以在 **CPU 或单张 GPU（>=4GB 显存）** 上运行。

示例测试运行环境：

* Device: CPU (Intel i7)

* Memory: 16GB RAM

* OS: Windows 10

* Conda env: transformer

## 🚀 运行命令（可复现实验）

### 1️⃣ 基础 Transformer 模型

```bash
conda activate transformer
cd src
python train.py --epochs 10 --batch_size 32 --lr 1e-4 --seed 42
```

### 2️⃣ 进阶版本（带稳定性技巧 + 消融实验）

```bash
conda activate transformer
cd src
python train_advanced.py --epochs 10 --batch_size 32 --lr 1e-4 --seed 42 --device cpu
```

> 若使用 GPU，请将 `--device cpu` 改为 `--device cuda`。

## 🎯 随机种子固定（确保结果可复现）

项目中使用如下函数确保训练结果稳定：

```python
import torch, random, numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
```

## 📊 消融实验说明

| 实验名称  | 参数配置                                      | 训练损失 (Val) | BLEU      | 说明              |
| ----- | ----------------------------------------- | ---------- | --------- | --------------- |
| **A** | 2 层 Encoder/Decoder, 4 Heads, dropout=0.1 | 4.2167     | 14.71     | baseline        |
| **B** | 1 层 Encoder/Decoder, 4 Heads              | 4.5147     | 10.11     | 层数较少，效果下降       |
| **C** | 2 层, 8 Heads                              | 4.4100     | 16.03     | 注意力头数增加，稍优      |
| **D** | 2 层, 4 Heads, dropout=0.0                 | **4.0342** | **19.18** | 去掉 dropout，效果最佳 |

## 📈 可视化输出

训练过程中自动保存 `training_curves.png`，展示：

* 训练集与验证集的 Loss 变化

* BLEU 分数随 epoch 变化

示例图：
（运行完后将在 `outputs/` 文件夹生成）

## 🧠 文件结构

```
transformer-from-scratch/
│
├── src/
│   ├── model.py             # Transformer 模型定义
│   ├── data_iwslt.py        # 数据加载模块（opus_books 小语料）
│   ├── train.py             # 基础训练脚本
│   ├── train_advanced.py    # 带稳定性技巧与消融实验
│   └── utils.py             # 可选工具函数
│
├── outputs/                 # 模型权重与曲线
└── README.md                # 本文件
```

## 🧩 参考文献

* Vaswani et al., *Attention is All You Need*, NeurIPS 2017

* Hugging Face Datasets: https://huggingface.co/datasets/opus_books

* BLEU Evaluation: https://aclanthology.org/P02-1040/

