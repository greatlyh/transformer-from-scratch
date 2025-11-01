# src/train_iwslt.py
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from model import TransformerSeq2Seq
from data_iwslt import get_dataloader

# ---------- 超参数 ----------
d_model = 128
num_layers = 2
num_heads = 4
d_ff = 256
epochs = 10
batch_size = 16
lr = 5e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------- 数据 ----------
loader = get_dataloader(batch_size=batch_size)
vocab_size = len(loader.dataset.vocab)
print(f"Loaded {len(loader.dataset)} samples | vocab size = {vocab_size}")

# ---------- 模型 ----------
model = TransformerSeq2Seq(vocab_size, d_model, num_layers, num_heads, d_ff).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss(ignore_index=0)

losses = []

# ---------- 训练 ----------
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

        logits, _ = model(src, tgt_in)
        loss = criterion(logits.view(-1, vocab_size), tgt_out.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f}")

# ---------- 保存 ----------
torch.save(model.state_dict(), "../results/model_iwslt_small.pt")

# ---------- 可视化 ----------
plt.plot(losses, marker="o")
plt.title("Training Loss on Small IWSLT2017 Subset")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("../results/loss_iwslt_small.png")
plt.show()
