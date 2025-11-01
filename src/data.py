# src/data.py
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import torch

class TranslationDataset(Dataset):
    def __init__(self, split="train", max_len=64):
        raw = load_dataset("iwslt2017", "iwslt2017-en-de", split=split)
        self.pairs = [(ex["translation"]["en"], ex["translation"]["de"]) for ex in raw]
        self.max_len = max_len
        self.vocab = self.build_vocab()  # 临时构建小词表

    def build_vocab(self):
        # 为简单起见，构建一个字符级词表
        chars = list("abcdefghijklmnopqrstuvwxyz .,!?")
        vocab = {c: i + 2 for i, c in enumerate(chars)}
        vocab["<pad>"] = 0
        vocab["<bos>"] = 1
        vocab["<unk>"] = len(vocab)
        return vocab

    def encode(self, text):
        ids = [self.vocab.get(c, self.vocab["<unk>"]) for c in text.lower()]
        return torch.tensor(ids[:self.max_len])

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        src_ids = self.encode(src)
        tgt_ids = self.encode(tgt)
        tgt_in = torch.cat([torch.tensor([self.vocab["<bos>"]]), tgt_ids[:-1]])
        return src_ids, tgt_in, tgt_ids

    def __len__(self):
        return len(self.pairs)

def get_dataloader(batch_size=16, split="train"):
    dataset = TranslationDataset(split=split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
