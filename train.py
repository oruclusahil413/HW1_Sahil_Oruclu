import argparse
import csv
import json
import math
import os
import random
import time
import urllib.request
import numpy as np
import torch
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_data(data_dir: str = "data"):
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train_ids.npy")
    val_path = os.path.join(data_dir, "val_ids.npy")
    if not (os.path.exists(train_path) and os.path.exists(val_path)):
        raw_path = os.path.join(data_dir, "input.txt")
        if not os.path.exists(raw_path):
            urllib.request.urlretrieve(DATA_URL, raw_path)
        with open(raw_path, "r", encoding="utf-8") as f:
            text = f.read()
        tok = BPETokenizer.load("tokenizer.json")
        split_idx = int(0.9 * len(text))
        np.save(train_path, np.array(tok.encode(text[:split_idx]), dtype=np.int64))
        np.save(val_path, np.array(tok.encode(text[split_idx:]), dtype=np.int64))
    train_ids = torch.from_numpy(np.load(train_path)).long()
    val_ids = torch.from_numpy(np.load(val_path)).long()
    return train_ids, val_ids

def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    ix = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix]).to(device)
    return x, y

def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float) -> float:
    min_lr = 0.1 * max_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * (step / warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)

@torch.no_grad()
def estimate_val_loss(model: GPT, val_data: torch.Tensor, batch_size: int, block_size: int, device: torch.device, num_batches: int = 50) -> float:
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_batch(val_data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / len(losses))

def update_runs_csv(row: dict, path: str = "runs.csv"):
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

def train(cfg: dict):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load("tokenizer.json")
    ablation = cfg.get("ablation", "none")
    model_cfg = GPTConfig(
        vocab_size=len(tok.vocab),
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
        use_pos_emb=cfg.get("use_pos_emb", ablation not in ("no_pos", "no_pos_emb")),
        post_ln=cfg.get("post_ln", ablation == "post_ln"),
    )
    model = GPT(model_cfg).to(device)
    train_data, val_data = get_data()

    seen = set()
    decay_params, nodecay_params = [], []
    for p in model.parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    wd = cfg.get("weight_decay", 0.1)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": wd}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=cfg["max_lr"],
        betas=(0.9, 0.95),
    )

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("logs", f"{cfg['run_id']}.csv")
    ckpt_path = os.path.join("checkpoints", f"{cfg['run_id']}.pt")

    best_val_loss = float("inf")
    final_train_loss = float("inf")
    interval_losses = []
    tokens_per_step = cfg["batch_size"] * cfg["block_size"]
    t0 = time.time()

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen"])
        for step in range(1, cfg["max_steps"] + 1):
            lr = get_lr(step, cfg["max_steps"], cfg["warmup_steps"], cfg["max_lr"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = get_batch(train_data, cfg["batch_size"], cfg["block_size"], device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            interval_losses.append(loss.item())

            if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
                train_loss = sum(interval_losses) / len(interval_losses)
                interval_losses = []
                final_train_loss = train_loss
                val_loss = estimate_val_loss(model, val_data, cfg["batch_size"], cfg["block_size"], device)
                tokens_seen = step * tokens_per_step
                writer.writerow([step, round(train_loss, 6), round(val_loss, 6), round(lr, 8), tokens_seen])
                f.flush()
                print(f"[{cfg['run_id']}] step {step}/{cfg['max_steps']} | train {train_loss:.4f} | val {val_loss:.4f} | lr {lr:.6f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({"model": model.state_dict(), "config": model_cfg.__dict__}, ckpt_path)

    elapsed = time.time() - t0
    total_tokens = cfg["max_steps"] * tokens_per_step
    update_runs_csv({
        "run_id": cfg["run_id"],
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_head"],
        "n_embd": cfg["n_embd"],
        "block_size": cfg["block_size"],
        "max_lr": cfg["max_lr"],
        "max_steps": cfg["max_steps"],
        "ablation": ablation,
        "params": model.num_params(),
        "best_val_loss": round(best_val_loss, 6),
        "final_train_loss": round(final_train_loss, 6),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 2),
        "wall_time_min": round(elapsed / 60.0, 4),
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    train(config)