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

def append_run_csv(row: dict, path: str = "runs.csv"):
    cols = [
        "run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr",
        "max_steps", "ablation", "params", "best_val_loss", "final_train_loss",
        "tokens_per_sec", "wall_time_min"
    ]
    rows = []
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("run_id") != row["run_id"]]
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

def main():
    t0 = time.time()
    tok = BPETokenizer.load("tokenizer.json")
    vocab_size = len(tok.vocab)
    train_ids, val_ids = load_or_encode_data(tok)
    counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1.0)
    probs = (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + vocab_size)
    log_probs = np.log(probs)
    train_loss = evaluate_bigram(log_probs, train_ids)
    val_loss = evaluate_bigram(log_probs, val_ids)
    elapsed = time.time() - t0
    print(f"Bigram validation loss: {val_loss:.4f} nats/token (target GPT <= {val_loss * 0.9:.4f})")
    append_run_csv({
        "run_id": "bigram",
        "n_layer": 0,
        "n_head": 0,
        "n_embd": 0,
        "block_size": 0,
        "max_lr": 0.0,
        "max_steps": 0,
        "ablation": "none",
        "params": 0,
        "best_val_loss": round(val_loss, 6),
        "final_train_loss": round(train_loss, 6),
        "tokens_per_sec": round(len(train_ids) / max(elapsed, 1e-6), 2),
        "wall_time_min": round(elapsed / 60.0, 4)
    })

if __name__ == "__main__":
    main()