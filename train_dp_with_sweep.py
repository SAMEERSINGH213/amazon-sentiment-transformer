import torch
import os
import json
import csv
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from collections import Counter
from tqdm import tqdm
import math, time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("GPUs visible:", torch.cuda.device_count())

# ---------------- 1. LOAD DATASET ----------------
dataset = load_dataset("amazon_polarity")
train_data = dataset["train"]
test_data = dataset["test"]
num_classes = 2
print("Train size:", len(train_data), "Test size:", len(test_data))

# ---------------- 2. BUILD VOCAB ----------------
def simple_tokenize(text):
    return text.lower().split()

counter = Counter()
for ex in train_data.select(range(100000)):
    counter.update(simple_tokenize(ex["content"]))

vocab_size_target = 30000
most_common = counter.most_common(vocab_size_target - 2)
vocab = {"<pad>": 0, "<unk>": 1}
for word, _ in most_common:
    vocab[word] = len(vocab)

vocab_size = len(vocab)
print("Vocab size:", vocab_size)

checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# Save vocab immediately so the FastAPI backend can tokenize identically at inference time
with open(os.path.join(checkpoint_dir, "vocab.json"), "w") as f:
    json.dump(vocab, f)
print("Vocab saved to checkpoints/vocab.json")

def encode(text, max_len=64):
    tokens = simple_tokenize(text)
    ids = [vocab.get(t, 1) for t in tokens[:max_len]]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    return ids

# ---------------- 3. DATASET CLASS ----------------
class PolarityDataset(Dataset):
    def __init__(self, hf_dataset, max_len=64):
        self.data = hf_dataset
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        input_ids = torch.tensor(encode(ex["content"], self.max_len), dtype=torch.long)
        attention_mask = (input_ids != 0).long()
        label = torch.tensor(ex["label"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "label": label}

max_len = 64

# Full train/test datasets, used for the final full training run
train_ds = PolarityDataset(train_data, max_len)
test_ds = PolarityDataset(test_data, max_len)

# Smaller subset datasets, used only for fast hyperparameter sweep trials
SWEEP_TRAIN_SIZE = 300_000
SWEEP_VAL_SIZE = 30_000
sweep_train_ds = PolarityDataset(train_data.select(range(SWEEP_TRAIN_SIZE)), max_len)
sweep_val_ds = PolarityDataset(test_data.select(range(SWEEP_VAL_SIZE)), max_len)

# ---------------- 4. MODEL: RMSNorm + MLA ----------------

class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm — no mean-centering, no bias (LLaMA/DeepSeek style)."""
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (DeepSeek-V2 style).
    K/V are compressed into a shared low-rank latent vector, then
    up-projected per-head. Q is also low-rank compressed for consistency.
    This reduces the effective KV parameter/compute footprint vs standard MHA.
    """
    def __init__(self, d_model, num_heads, latent_dim=None, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.latent_dim = latent_dim if latent_dim is not None else d_model // 4

        self.q_down = nn.Linear(d_model, self.latent_dim, bias=False)
        self.q_up = nn.Linear(self.latent_dim, d_model, bias=False)

        self.kv_down = nn.Linear(d_model, self.latent_dim, bias=False)
        self.k_up = nn.Linear(self.latent_dim, d_model, bias=False)
        self.v_up = nn.Linear(self.latent_dim, d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, _ = x.shape

        q_latent = self.q_down(x)
        q = self.q_up(q_latent)
        q = q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        kv_latent = self.kv_down(x)
        k = self.k_up(kv_latent)
        v = self.v_up(kv_latent)

        k = k.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, latent_dim=None, dropout=0.1):
        super().__init__()
        self.mla = MultiHeadLatentAttention(d_model, num_heads, latent_dim, dropout)
        self.norm1 = RMSNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.mla(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, num_classes, max_len, latent_dim=None, dropout=0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encode = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, latent_dim, dropout) for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.token_embed(input_ids)
        x = self.pos_encode(x)
        x = self.dropout(x)

        mask = None
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)


# Fixed architecture hyperparameters (not swept — see HYPERPARAMETER_TUNING.md for reasoning)
d_model = 384
num_heads = 8
num_layers = 6
d_ff = 1536
latent_dim = 96     # d_model // 4 — the compressed KV dimension

def build_model(dropout):
    m = TransformerClassifier(vocab_size, d_model, num_heads, num_layers, d_ff,
                               num_classes, max_len, latent_dim, dropout).to(device)
    if torch.cuda.device_count() > 1:
        m = nn.DataParallel(m)
    return m

def get_model_state(m):
    return m.module.state_dict() if isinstance(m, nn.DataParallel) else m.state_dict()

def load_model_state(m, state_dict):
    if isinstance(m, nn.DataParallel):
        m.module.load_state_dict(state_dict)
    else:
        m.load_state_dict(state_dict)

# ---------------- 5. TRAIN / EVAL FUNCTIONS ----------------
def evaluate(model, dl, criterion):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast('cuda'):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    avg_loss = total_loss / len(dl)
    return acc, f1, avg_loss


def train_one_epoch(model, dl, optimizer, criterion, scaler, max_lr_for_stability_check=None):
    model.train()
    total_loss = 0
    num_valid_batches = 0
    nan_batches_skipped = 0

    for batch in tqdm(dl, desc="  training", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        # NaN/Inf guard: if this batch's loss has already diverged, skip the
        # update entirely rather than let corrupted gradients poison the
        # model weights (once weights go NaN, every subsequent batch stays
        # NaN too — there's no recovering without this check).
        if not torch.isfinite(loss):
            nan_batches_skipped += 1
            if nan_batches_skipped > 20:
                raise RuntimeError(
                    "Training diverged: >20 batches produced NaN/Inf loss. "
                    "The current learning rate is very likely too high for "
                    "stable full-length training — lower it and restart "
                    "(see HYPERPARAMETER_TUNING.md note on sweep-selected LR risk)."
                )
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Skip the optimizer step if gradients themselves are non-finite
        # (can happen even when loss was finite, due to fp16 overflow).
        # NOTE: scaler.update() must still be called every iteration after
        # unscale_() was invoked, even when we skip step() — otherwise the
        # scaler's internal "already unscaled" flag isn't reset and the
        # *next* batch's unscale_() call crashes with "unscale_() has
        # already been called since the last update()".
        if not torch.isfinite(grad_norm):
            nan_batches_skipped += 1
            scaler.update()
            continue

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_valid_batches += 1

    if nan_batches_skipped > 0:
        print(f"  [warning] skipped {nan_batches_skipped} batch(es) with non-finite loss/grad this epoch")

    if num_valid_batches == 0:
        return float("nan")
    return total_loss / num_valid_batches


# ---------------- 6. HYPERPARAMETER SWEEP ----------------
# Fast, cheap trials on a data subset (1 epoch each) to pick lr / dropout / batch_size
# before committing to the full 3-epoch run on the full dataset.
# See HYPERPARAMETER_TUNING.md for the reasoning behind this approach.

# NOTE: lr=1e-3 was tried in an earlier version of this sweep and, despite
# winning the short 1-epoch proxy trial, diverged to NaN loss during the
# full 3-epoch run. A config that looks best on a short trial can still be
# unstable over a longer run — short proxy trials are a fast noisy signal,
# not a stability guarantee. lr is capped at 5e-4 here for that reason.
SWEEP_CONFIGS = [
    {"lr": 1e-4, "dropout": 0.1, "batch_size": 128},
    {"lr": 3e-4, "dropout": 0.1, "batch_size": 128},
    {"lr": 5e-4, "dropout": 0.1, "batch_size": 128},
    {"lr": 3e-4, "dropout": 0.0, "batch_size": 128},
    {"lr": 3e-4, "dropout": 0.2, "batch_size": 128},
    {"lr": 3e-4, "dropout": 0.1, "batch_size": 256},
]

RUN_SWEEP = os.environ.get("RUN_SWEEP", "1") == "1"
sweep_results_path = os.path.join(checkpoint_dir, "tuning_results.csv")

def run_sweep():
    print(f"\n{'='*60}\nRunning hyperparameter sweep ({len(SWEEP_CONFIGS)} configs, "
          f"1 epoch each, {SWEEP_TRAIN_SIZE} train / {SWEEP_VAL_SIZE} val examples)\n{'='*60}")

    results = []
    for i, cfg in enumerate(SWEEP_CONFIGS):
        print(f"\n--- Trial {i+1}/{len(SWEEP_CONFIGS)}: lr={cfg['lr']}, "
              f"dropout={cfg['dropout']}, batch_size={cfg['batch_size']} ---")

        sweep_train_dl = DataLoader(sweep_train_ds, batch_size=cfg["batch_size"],
                                     shuffle=True, num_workers=2, pin_memory=True)
        sweep_val_dl = DataLoader(sweep_val_ds, batch_size=cfg["batch_size"],
                                   shuffle=False, num_workers=2, pin_memory=True)

        trial_model = build_model(dropout=cfg["dropout"])
        trial_optimizer = optim.AdamW(trial_model.parameters(), lr=cfg["lr"])
        trial_criterion = nn.CrossEntropyLoss()
        trial_scaler = torch.amp.GradScaler('cuda')

        start = time.time()
        train_loss = train_one_epoch(trial_model, sweep_train_dl, trial_optimizer, trial_criterion, trial_scaler)
        val_acc, val_f1, val_loss = evaluate(trial_model, sweep_val_dl, trial_criterion)
        elapsed = time.time() - start

        print(f"  train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | time={elapsed:.1f}s")

        results.append({**cfg, "train_loss": train_loss, "val_loss": val_loss,
                         "val_acc": val_acc, "val_f1": val_f1, "time_sec": elapsed})

        # free trial model/optimizer memory before next trial
        del trial_model, trial_optimizer, trial_scaler
        torch.cuda.empty_cache()

    # Save results to CSV for the report / interview
    with open(sweep_results_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSweep results saved to {sweep_results_path}")

    best_cfg = max(results, key=lambda r: r["val_acc"])
    print(f"\nBest config from sweep: lr={best_cfg['lr']}, dropout={best_cfg['dropout']}, "
          f"batch_size={best_cfg['batch_size']} (val_acc={best_cfg['val_acc']:.4f})")
    return best_cfg


if RUN_SWEEP:
    best_cfg = run_sweep()
    best_lr = best_cfg["lr"]
    best_dropout = best_cfg["dropout"]
    best_batch_size = best_cfg["batch_size"]
else:
    # Skip sweep, use defaults (set RUN_SWEEP=1 env var to enable sweep)
    best_lr, best_dropout, best_batch_size = 3e-4, 0.1, 128

# Save the chosen final config alongside the model, for the FastAPI backend and the record
model_config = {
    "vocab_size": vocab_size, "d_model": d_model, "num_heads": num_heads,
    "num_layers": num_layers, "d_ff": d_ff, "num_classes": num_classes,
    "max_len": max_len, "latent_dim": latent_dim, "dropout": best_dropout,
    "lr": best_lr, "batch_size": best_batch_size,
}
with open(os.path.join(checkpoint_dir, "model_config.json"), "w") as f:
    json.dump(model_config, f, indent=2)
print(f"\nFinal config saved to checkpoints/model_config.json: {model_config}")


# ---------------- 7. FINAL FULL TRAINING RUN (best config, full dataset) ----------------
train_dl = DataLoader(train_ds, batch_size=best_batch_size, shuffle=True, num_workers=4, pin_memory=True)
test_dl = DataLoader(test_ds, batch_size=best_batch_size, shuffle=False, num_workers=4, pin_memory=True)

batch = next(iter(train_dl))
print("Batch shape:", batch["input_ids"].shape)

model = build_model(dropout=best_dropout)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params:,}")

optimizer = optim.AdamW(model.parameters(), lr=best_lr)
criterion = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler('cuda')

num_epochs = 3
best_val_acc = 0.0
start_epoch = 0

best_ckpt_path = os.path.join(checkpoint_dir, "best.pt")
latest_ckpt_path = os.path.join(checkpoint_dir, "latest.pt")

if os.path.exists(latest_ckpt_path):
    print("Found existing checkpoint — checking validity before resuming...")
    ckpt = torch.load(latest_ckpt_path, map_location=device)

    # Refuse to resume from a checkpoint saved mid-divergence (NaN val_loss).
    # Loading corrupted weights/optimizer state back in guarantees every
    # subsequent batch stays NaN too — starting fresh is the only real fix.
    ckpt_val_loss = ckpt.get("val_loss", float("nan"))
    if not math.isfinite(ckpt_val_loss):
        print("  [WARNING] Existing checkpoint has non-finite val_loss "
              f"({ckpt_val_loss}) — it was saved during a diverged run. "
              "Ignoring it and starting fresh instead of resuming.")
    else:
        load_model_state(model, ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt["best_val_acc"]
        print(f"Resumed from epoch {start_epoch}, best_val_acc so far: {best_val_acc:.4f}")

for epoch in range(start_epoch, num_epochs):
    start_time = time.time()
    avg_train_loss = train_one_epoch(model, train_dl, optimizer, criterion, scaler)
    elapsed = time.time() - start_time

    val_acc, val_f1, val_loss = evaluate(model, test_dl, criterion)
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f} | Time: {elapsed:.1f}s")

    # Guard against saving a diverged (NaN) checkpoint as "best" — a NaN
    # loss with val_acc landing near 0.5 on this binary task means the
    # model collapsed to random guessing, not a genuine improvement.
    if not math.isfinite(val_loss) or not math.isfinite(avg_train_loss):
        print("  [ERROR] Training has diverged (NaN loss detected) — stopping. "
              "Lower the learning rate and restart. Not saving this as best checkpoint.")
        torch.save({
            "epoch": epoch, "model_state_dict": get_model_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_acc": val_acc, "val_f1": val_f1, "val_loss": val_loss,
            "best_val_acc": best_val_acc,
        }, latest_ckpt_path)
        break

    is_best = val_acc > best_val_acc
    if is_best:
        best_val_acc = val_acc

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": get_model_state(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "val_acc": val_acc,
        "val_f1": val_f1,
        "val_loss": val_loss,
        "best_val_acc": best_val_acc,
    }

    torch.save(checkpoint, latest_ckpt_path)

    if is_best:
        torch.save(checkpoint, best_ckpt_path)
        print(f"  -> New best checkpoint saved (val_acc={val_acc:.4f}, val_loss={val_loss:.4f})")

print("Training complete. Best val acc:", best_val_acc)
