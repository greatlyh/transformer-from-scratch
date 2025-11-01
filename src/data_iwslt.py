"""
data_iwslt.py (改进版)

使用小规模英法翻译数据集 (opus_books en-fr)，并支持 BLEU 评估。
"""

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, random_split
import torch
from collections import Counter
import re

PAD_ID, SOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]


# -----------------------
# 简单分词器（空格分词）
# -----------------------
class SimpleTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.id2word = {i: w for w, i in vocab.items()}

    def encode(self, text, max_len=64):
        tokens = text.lower().strip().split()
        ids = [self.vocab.get(t, UNK_ID) for t in tokens]
        return [SOS_ID] + ids[:max_len - 2] + [EOS_ID]

    def decode(self, ids):
        words = []
        for i in ids:
            if i in (PAD_ID, SOS_ID, EOS_ID):
                continue
            words.append(self.id2word.get(i, "<unk>"))
        return " ".join(words)


# -----------------------
# 构建词表
# -----------------------
def build_vocab(pairs, max_size=8000):
    counter = Counter()
    for src, tgt in pairs:
        counter.update(src.lower().split())
        counter.update(tgt.lower().split())
    vocab = {w: i + len(SPECIAL_TOKENS) for i, (w, _) in enumerate(counter.most_common(max_size))}
    for i, tok in enumerate(SPECIAL_TOKENS):
        vocab[tok] = i
    return vocab


# -----------------------
# 数据集类
# -----------------------
class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len=64):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        src_ids = self.tokenizer.encode(src, self.max_len)
        tgt_ids = self.tokenizer.encode(tgt, self.max_len)
        tgt_in = tgt_ids[:-1]
        tgt_out = tgt_ids[1:]
        return torch.tensor(src_ids), torch.tensor(tgt_in), torch.tensor(tgt_out)


# -----------------------
# 加载数据 + 构建 DataLoader
# -----------------------
def get_train_val_loaders_opus(batch_size=32, max_samples=2000, max_len=64):
    raw = load_dataset("opus_books", "en-fr", split="train[:3000]")

    pairs = [(r["translation"]["en"], r["translation"]["fr"]) for r in raw][:max_samples]
    vocab = build_vocab(pairs)
    tokenizer = SimpleTokenizer(vocab)

    dataset = TranslationDataset(pairs, tokenizer, max_len=max_len)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader, tokenizer


def collate_fn(batch):
    srcs, tgts_in, tgts_out = zip(*batch)
    srcs = torch.nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=PAD_ID)
    tgts_in = torch.nn.utils.rnn.pad_sequence(tgts_in, batch_first=True, padding_value=PAD_ID)
    tgts_out = torch.nn.utils.rnn.pad_sequence(tgts_out, batch_first=True, padding_value=PAD_ID)
    return srcs, tgts_in, tgts_out
