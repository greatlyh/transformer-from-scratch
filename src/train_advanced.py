"""
train_ablation_bleu.py

Ablation study for small Transformer on English-French translation (opus_books).
Includes: 
- learning rate scheduling
- gradient clipping
- AdamW optimizer
- model saving/loading
- BLEU evaluation
- loss and BLEU visualization

Author: 刘怡慧
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import sacrebleu

from model import TransformerSeq2Seq
from data_iwslt import get_train_val_loaders_opus, PAD_ID


# -------------------------
# Utility functions
# -------------------------
def compute_loss(logits, targets, pad_id=PAD_ID):
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    return loss_fn(logits, targets)


def evaluate_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt_in, tgt_out in loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits, _ = model(src, tgt_in)
            loss = compute_loss(logits, tgt_out)
            total_loss += loss.item()
    return total_loss / len(loader)


def evaluate_bleu(model, loader, tokenizer, device):
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for src, tgt_in, tgt_out in loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits, _ = model(src, tgt_in)
            pred_ids = logits.argmax(dim=-1).cpu().numpy()
            tgt_out = tgt_out.cpu().numpy()

            for p, t in zip(pred_ids, tgt_out):
                preds.append(tokenizer.decode(p))
                refs.append(tokenizer.decode(t))

    bleu = sacrebleu.corpus_bleu(preds, [refs])
    return bleu.score


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -------------------------
# Single experiment
# -------------------------
def run_experiment(exp_name, config, train_loader, val_loader, tokenizer, device):
    print(f"\n🚀 Running experiment {exp_name}: {config}")

    model = TransformerSeq2Seq(
        vocab_size=len(tokenizer.vocab),
        d_model=128,
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=512,
        max_len=64,
        dropout=config["dropout"]
    ).to(device)

    num_params = count_parameters(model)
    print(f"Model parameters: {num_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    total_steps = len(train_loader) * 10
    warmup_steps = 500

    def lr_lambda(step):
      if step < warmup_steps:
        return step / max(1, warmup_steps)
      if total_steps <= warmup_steps:
        return 1.0
      progress = (step - warmup_steps) / max(1, (total_steps - warmup_steps))
      progress = min(progress, 1.0)
      return 0.5 * (1 + math.cos(progress * math.pi))




    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val = float("inf")
    best_bleu = 0.0
    train_losses, val_losses, bleu_scores = [], [], []

    for epoch in range(1, 11):
        model.train()
        total_loss = 0.0

        for src, tgt_in, tgt_out in tqdm(train_loader, desc=f"{exp_name} Epoch {epoch}/10"):
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            optimizer.zero_grad()
            logits, _ = model(src, tgt_in)
            loss = compute_loss(logits, tgt_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)
        avg_val = evaluate_loss(model, val_loader, device)
        val_bleu = evaluate_bleu(model, val_loader, tokenizer, device)

        train_losses.append(avg_train)
        val_losses.append(avg_val)
        bleu_scores.append(val_bleu)

        print(f"[{exp_name}] Epoch {epoch}: Train={avg_train:.4f}, Val={avg_val:.4f}, BLEU={val_bleu:.2f}")

        if avg_val < best_val:
            best_val = avg_val
            best_bleu = val_bleu
            torch.save(model.state_dict(), f"../results/best_model_{exp_name}.pt")

    # Plot loss & BLEU
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve - {exp_name}")
    plt.grid(True)
    plt.savefig(f"../results/loss_curve_{exp_name}.png")
    plt.close()

    plt.figure()
    plt.plot(bleu_scores, label="BLEU")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("BLEU Score")
    plt.title(f"BLEU Curve - {exp_name}")
    plt.grid(True)
    plt.savefig(f"../results/bleu_curve_{exp_name}.png")
    plt.close()

    print(f"✅ {exp_name} finished. Best Val Loss={best_val:.4f}, Best BLEU={best_bleu:.2f}")
    return {
        "exp": exp_name,
        "params": num_params,
        "best_val_loss": best_val,
        "best_bleu": best_bleu,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "bleu_scores": bleu_scores
    }


# -------------------------
# Main
# -------------------------
def main():
    os.makedirs("../results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, tokenizer = get_train_val_loaders_opus(batch_size=32, max_samples=2000, max_len=64)

    experiments = {
        "A": {"num_layers": 2, "num_heads": 4, "dropout": 0.1},
        "B": {"num_layers": 1, "num_heads": 4, "dropout": 0.1},
        "C": {"num_layers": 2, "num_heads": 8, "dropout": 0.1},
        "D": {"num_layers": 2, "num_heads": 4, "dropout": 0.0},
    }

    results = []
    for name, cfg in experiments.items():
        results.append(run_experiment(name, cfg, train_loader, val_loader, tokenizer, device))

    # Combined plots
    plt.figure(figsize=(8, 6))
    for r in results:
        plt.plot(r["val_losses"], label=f"{r['exp']} (Val Loss)")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss Comparison (Ablation Study)")
    plt.grid(True)
    plt.savefig("../results/loss_comparison.png")

    plt.figure(figsize=(8, 6))
    for r in results:
        plt.plot(r["bleu_scores"], label=f"{r['exp']} (BLEU)")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("BLEU")
    plt.title("BLEU Score Comparison (Ablation Study)")
    plt.grid(True)
    plt.savefig("../results/bleu_comparison.png")
    plt.show()

    # Summary
    print("\n📊 Ablation Summary:")
    for r in results:
        print(f"{r['exp']}: params={r['params']:,}, best_val={r['best_val_loss']:.4f}, BLEU={r['best_bleu']:.2f}")


if __name__ == "__main__":
    main()
