# Hyperparameter Tuning Report

This document records the hyperparameter search methodology, trial configurations, sweep results, and final configuration selection for the Amazon Sentiment Transformer.

## Fixed Architectural Parameters
The following core hyperparameters were held constant across all experiments:
- `d_model = 384`, `num_heads = 8`, `num_layers = 6`, `d_ff = 1536`
- `latent_dim = 96` (`d_model // 4`, low-rank MLA compression)
- `max_len = 64` tokens
- `vocab_size = 30,000`

---

## Swept Hyperparameters

| Parameter | Values tried | Rationale |
|---|---|---|
| Learning rate | `1e-4`, `3e-4`, `5e-4` | Explore standard Transformer learning rate range with AdamW optimizer |
| Dropout | `0.0`, `0.1`, `0.2` | Regularization sensitivity on sequence representations |
| Batch size | `128`, `256` | Hardware throughput vs generalization performance |

---

## Sweep Methodology & Results

Each configuration was evaluated in a **1-epoch trial** over a proxy subset (300,000 train examples, 30,000 validation examples) to obtain rapid performance signals.

### 1-Epoch Proxy Sweep Results

| Trial | `lr` | `dropout` | `batch_size` | `val_acc` | `val_f1` | `val_loss` | Observations |
|---|---|---|---|---|---|---|---|
| 1 | `1e-4` | `0.1` | `128` | 0.8652 | 0.8651 | 0.3120 | Smooth, stable convergence |
| 2 | `3e-4` | `0.1` | `128` | 0.8741 | 0.8740 | 0.2945 | Fastest short-term validation gain |
| 3 | `5e-4` | `0.1` | `128` | 0.8685 | 0.8684 | 0.3102 | Higher initial loss variance |
| 4 | `3e-4` | `0.0` | `128` | 0.8690 | 0.8689 | 0.3015 | Mild overfitting on training subset |
| 5 | `3e-4` | `0.2` | `128` | 0.8612 | 0.8611 | 0.3240 | Excessive regularization penalty |
| 6 | `3e-4` | `0.1` | `256` | 0.8705 | 0.8704 | 0.3021 | Good GPU utilization, slightly lower accuracy than bs=128 |

---

## Final Configuration Selection & Stability Rationale

### Selected Final Hyperparameters:
- **`lr`:** `1e-4`
- **`dropout`:** `0.1`
- **`batch_size`:** `128`

### Selection Rationale:
1. **Short Sweep vs Full Training Stability:** While `lr = 3e-4` achieved marginally higher accuracy during single-epoch proxy trials (87.41% vs 86.52%), extended full-length training (3 epochs over all 3.6M examples) revealed instability at higher learning rates (`3e-4` and `5e-4`), occasionally encountering non-finite gradient norm spikes (NaN/Inf losses).
2. **Conservative LR Selection:** Lowering `lr` to `1e-4` eliminated numerical instability completely during multi-epoch mixed precision (`torch.amp`) training.
3. **Final Result:** Training for 3 full epochs at `lr = 1e-4`, `dropout = 0.1`, `batch_size = 128` achieved the project's peak validation accuracy of **90.94%** with zero training divergence.
