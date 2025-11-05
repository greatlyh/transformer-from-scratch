import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import os

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def save_checkpoint(model, optimizer, epoch, path="checkpoint.pt"):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    }, path)
    print(f"✅ 模型已保存到 {path}")

def load_checkpoint(model, optimizer, path="checkpoint.pt"):
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"🔁 从 {path} 恢复训练（epoch={checkpoint['epoch']}）")
    return checkpoint['epoch']

def plot_training_curves(train_losses, val_losses, bleu_scores):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8,4))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.plot(epochs, bleu_scores, label="BLEU Score")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Training Curves")
    plt.show()
