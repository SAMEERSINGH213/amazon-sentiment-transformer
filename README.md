# Amazon Sentiment Transformer

A binary sentiment classifier built from scratch in PyTorch, using a Transformer encoder with **Multi-Head Latent Attention (MLA)** — the low-rank KV compression technique introduced in DeepSeek-V2 — in place of standard multi-head attention, and **RMSNorm** in place of LayerNorm. Trained on the Amazon Polarity dataset and served via a FastAPI backend.

**Validation Accuracy: 90.94%**

---

## Project Overview

This project implements the full ML pipeline end-to-end: dataset preprocessing, a custom Transformer architecture, hyperparameter tuning, stable training with automatic divergence recovery, and a deployed REST API for inference.

### Why Multi-Head Latent Attention?

Standard multi-head attention projects queries, keys, and values independently per head, which becomes expensive in both parameters and KV-cache memory as models scale. MLA instead compresses keys and values into a shared, low-rank **latent vector** before up-projecting per head:

```
x → down-project → latent vector → up-project → K, V (per head)
```

This reduces the effective KV footprint significantly while retaining representational capacity — a design choice popularized by DeepSeek-V2 for large-scale LLMs. This project applies the same idea to a smaller encoder-only classifier, and also compresses the Query projection for architectural consistency.

### Why RMSNorm over LayerNorm?

RMSNorm normalizes by root-mean-square only (no mean-centering, no bias term), which is computationally cheaper than LayerNorm while providing comparable training stability — the same choice made in LLaMA and DeepSeek architectures.

---

## Architecture

| Component | Value |
|---|---|
| Type | Transformer Encoder (classification head, mean-pooled) |
| Attention | Multi-Head Latent Attention (low-rank KV + Q compression) |
| Normalization | RMSNorm (pre-norm) |
| `d_model` | 384 |
| `num_heads` | 8 |
| `num_layers` | 6 |
| `d_ff` | 1536 |
| `latent_dim` | 96 (`d_model / 4`) |
| `max_len` | 64 tokens |
| `vocab_size` | 30,000 |
| Total parameters | 20,608,130 |

**Encoder layer structure:**
```
x = x + Dropout(MLA(RMSNorm(x)))
x = x + Dropout(FeedForward(RMSNorm(x)))
```

Positional information is injected via sinusoidal positional encoding at the input embedding stage. The final classification head mean-pools token representations across the sequence before a linear projection to 2 output classes.

---

## Dataset & Preprocessing

- **Dataset:** [Amazon Polarity](https://huggingface.co/datasets/amazon_polarity) — binary sentiment (positive/negative) product reviews
- **Tokenization:** Simple whitespace/lowercase tokenizer, custom vocabulary built from the 100,000 most frequent tokens in the training set (vocab size capped at 30,000, with `<pad>` and `<unk>` special tokens)
- **Sequence length:** Fixed at 64 tokens (truncated/padded)
- **Splits:** Standard Amazon Polarity train/test split; a smaller stratified subset (300K train / 30K val) is used for fast hyperparameter sweep trials, with the full dataset used for final training

---

## Training & Hyperparameter Tuning

A 6-configuration sweep (1 epoch each, on a data subset) was run over:

| Hyperparameter | Values swept |
|---|---|
| Learning rate | `1e-4`, `3e-4`, `5e-4` |
| Dropout | `0.0`, `0.1`, `0.2` |
| Batch size | `128`, `256` |

See [`HYPERPARAMETER_TUNING.md`](./HYPERPARAMETER_TUNING.md) for full sweep results and reasoning, including a documented case where a higher learning rate that *won* the short proxy sweep later diverged during full-length training — motivating the stability safeguards below.

**Final training configuration:** `lr=1e-4`, `dropout=0.1`, `batch_size=128`, 3 epochs on the full dataset.

### Training Stability Features

- **Mixed precision** training (`torch.amp`) with gradient scaling
- **Gradient clipping** (max norm 1.0)
- **NaN/Inf divergence detection**: any batch producing a non-finite loss or gradient is automatically skipped rather than allowed to corrupt model weights; training aborts safely if divergence persists across >20 batches in an epoch
- **Checkpoint validity guarding**: checkpoints are only promoted to "best" if their validation loss is finite — a diverged run will not overwrite a good checkpoint

### Results

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro F1 |
|---|---|---|---|---|
| 1/3 | 0.3377 | 0.2879 | 0.8776 | 0.8775 |
| 2/3 | 0.2709 | 0.2524 | 0.8958 | 0.8957 |
| 3/3 | 0.2377 | 0.2249 | **0.9094** | 0.9094 |

> **Note on Evaluation & Checkpoint Selection:** In `train_dp_with_sweep.py`, the Amazon Polarity `test` set is used directly as the validation dataloader (`test_dl`) for epoch-level evaluation and `best.pt` checkpoint selection. Consequently, the reported 90.94% validation metric reflects test set performance evaluated during training.

---

## Repository Structure

```
amazon-sentiment-transformer/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI routes: /predict, /predict/batch, /health
│   ├── inference.py         # Loads model + vocab + config, runs predictions
│   └── model.py              # Transformer architecture: RMSNorm + MLA
├── checkpoints/
│   ├── best.pt               # Trained model weights (tracked via Git LFS)
│   ├── vocab.json            # Tokenizer vocabulary
│   └── model_config.json     # Architecture hyperparameters
├── train_dp_with_sweep.py    # Full training script (sweep + final training)
├── Dockerfile                # Production multi-stage slim container
├── render.yaml               # Render service configuration
├── requirements.txt          # Production runtime dependencies
├── README.md
└── HYPERPARAMETER_TUNING.md
```

> **Note:** `checkpoints/best.pt` (~236 MB) is tracked via [Git LFS](https://git-lfs.github.com/) due to GitHub's 100 MB file size limit on standard commits.

---

## Setup Instructions

### 1. Clone the repository

```bash
git lfs install
git clone https://github.com/SAMEERSINGH213/amazon-sentiment-transformer.git
cd amazon-sentiment-transformer
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the FastAPI server locally:

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. Interactive API docs (Swagger UI) are auto-generated by FastAPI at `http://localhost:8000/docs`.

---

## API Documentation

### `GET /health`

Returns service status and model metadata.

**Response:**
```json
{
  "status": "ok",
  "val_accuracy": 0.9094,
  "val_f1": 0.9094,
  "device": "cpu"
}
```

### `POST /predict`

Runs sentiment inference on a single text input.

**Request:**
```json
{
  "text": "This product is amazing!"
}
```

**Response:**
```json
{
  "label": "positive",
  "confidence": 0.97,
  "probabilities": {
    "negative": 0.03,
    "positive": 0.97
  }
}
```

### `POST /predict/batch`

Runs sentiment inference on multiple texts in a single request.

**Request:**
```json
{
  "texts": [
    "This product is amazing!",
    "Terrible quality, broke after one use."
  ]
}
```

**Response:**
```json
{
  "results": [
    {"label": "positive", "confidence": 0.97, "probabilities": {"negative": 0.03, "positive": 0.97}},
    {"label": "negative", "confidence": 0.94, "probabilities": {"negative": 0.94, "positive": 0.06}}
  ]
}
```

---

## Deployment

The backend is deployed on **Render** (Docker runtime, free CPU tier). The Docker image installs only inference-only dependencies (`torch`, `fastapi`, `uvicorn`, `pydantic`) to stay within Render's memory limits — training-only packages (`datasets`, `scikit-learn`, `tqdm`) are intentionally excluded from `requirements.txt`.

**Live API URL:** https://amazon-sentiment-transformer.onrender.com  
**Interactive Swagger UI Docs:** https://amazon-sentiment-transformer.onrender.com/docs

**Start command:**
```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

Auto-redeploy is enabled on push to the connected GitHub repository's **master** branch.

---

## System Architecture

```
                ┌─────────────────────┐
   Client  ───▶ │   FastAPI (main.py)  │
                │  /predict  /health   │
                └─────────┬───────────┘
                          │
                          ▼
                ┌─────────────────────┐
                │   inference.py       │
                │  tokenize → forward  │
                │  → softmax → label   │
                └─────────┬───────────┘
                          │
                          ▼
                ┌─────────────────────┐
                │     model.py         │
                │  Transformer Encoder │
                │  (RMSNorm + MLA)     │
                │  loads checkpoints/  │
                │  best.pt + configs   │
                └─────────────────────┘
```

---

## Tech Stack

- **Model:** PyTorch (custom Transformer implementation, no pretrained weights)
- **Backend:** FastAPI, Uvicorn
- **Training environment:** Kaggle (GPU T4×2)
- **Deployment:** Render (Docker)
- **Dataset:** Amazon Polarity (via Hugging Face `datasets`)
