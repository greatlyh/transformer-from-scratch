# src/train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import TransformerSeq2Seq
from data import get_dataloader



# ---------- 超参数 ----------
vocab_size = 50
d_model = 64
num_layers = 2
num_heads = 4
d_ff = 128
epochs = 10
batch_size = 32
lr = 1e-3

# ---------- 设备 ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------- 数据 ----------
dataloader = get_dataloader(batch_size=16)

# ---------- 模型 ----------
model = TransformerSeq2Seq(
    vocab_size=vocab_size,
    d_model=d_model,
    num_layers=num_layers,
    num_heads=num_heads,
    d_ff=d_ff,
)
model = model.to(device)

# ---------- 优化器 & 损失函数 ----------
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略 padding（如果有）

# ---------- 训练循环 ----------
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for src, tgt_in, tgt_out in dataloader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

        # 前向传播
        logits, _ = model(src, tgt_in)
        # logits: (B, T, vocab_size)
        # tgt_out: (B, T)
        loss = criterion(logits.view(-1, vocab_size), tgt_out.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f}")

print("✅ Training finished successfully!")
