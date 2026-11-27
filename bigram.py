import csv
import os
import time
import urllib.request
import numpy as np
from tokenizer import BPETokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def load_or_encode_data(tok: BPETokenizer, data_dir: str = "data"):
    os.makedirs(data_dir, exist_ok=True)
    train_cache = os.path.join(data_dir, "train_ids.npy")
    val_cache = os.path.join(data_dir, "val_ids.npy")
    if os.path.exists(train_cache) and os.path.exists(val_cache):
        return np.load(train_cache), np.load(val_cache)
    raw_path = os.path.join(data_dir, "input.txt")
    if not os.path.exists(raw_path):
        urllib.request.urlretrieve(DATA_URL, raw_path)
    with open(raw_path, "r", encoding="utf-8") as f:
        text = f.read()
    split_idx = int(0.9 * len(text))
    train_ids = np.array(tok.encode(text[:split_idx]), dtype=np.int64)
    val_ids = np.array(tok.encode(text[split_idx:]), dtype=np.int64)
    np.save(train_cache, train_ids)
    np.save(val_cache, val_ids)
    return train_ids, val_ids

def evaluate_bigram(log_probs: np.ndarray, ids: np.ndarray) -> float:
    return float(-np.mean(log_probs[ids[:-1], ids[1:]]))