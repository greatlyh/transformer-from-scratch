#!/bin/bash
# ===============================================
#  Transformer from Scratch - Training Script
#  Author: 刘怡慧
#  Description: Run reproducible Transformer training
# ===============================================

# ✅ 1. 设置随机种子与设备
SEED=42
DEVICE=cpu   # or "cuda" if GPU is available

# ✅ 2. 设置超参数
EPOCHS=10
BATCH_SIZE=32
LR=5e-4

# ✅ 3. 输出实验信息
echo "🚀 Starting Transformer training..."
echo "Seed: $SEED | Device: $DEVICE | Epochs: $EPOCHS | Batch size: $BATCH_SIZE | LR: $LR"

# ✅ 4. 运行主训练脚本
python ./src/train_advanced.py \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --lr $LR \
  --seed $SEED \
  --device $DEVICE

# ✅ 5. 实验完成提示
echo "✅ Experiment completed successfully!"
