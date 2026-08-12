# Hyperparameter Tuning

The base model trains in ~35 min/epoch on 2xT4, so a full grid search isn't
necessary — a small, targeted sweep over the hyperparameters most likely to
move validation accuracy is enough to pick a final config with justification.

## Fixed (not swept)
Architectural defaults, held constant across all runs:
- `d_model = 384`, `num_heads = 8`, `num_layers = 6`, `d_ff = 1536`
- `latent_dim = 96` (`d_model // 4`, low-rank MLA compression)
- `max_len = 64` tokens
- `vocab_size = 30,000`

## Sweep design (as implemented in `SWEEP_CONFIGS`, `train_dp_with_sweep.py`)

| Parameter | Values | Rationale |
|---|---|---|
| Learning rate | `1e-4`, `3e-4`, `5e-4` | Explore around the AdamW default sweet spot for Transformers |
| Dropout | `0.0`, `0.1`, `0.2` | Under/overfitting sensitivity given only 3 epochs |
| Batch size | `128`, `256` | Hardware throughput vs. generalization at this LR |

The script is written to run each of these 6 configs for a 1-epoch proxy
trial (300k train / 30k val examples) via `run_sweep()`, logging results to
`checkpoints/tuning_results.csv`, then training the winning config for the
full 3 epochs.

**In the training run that actually produced the committed `best.pt`,
`RUN_SWEEP` was set to `0`** (see the `os.environ["RUN_SWEEP"] = "0"` line
at the top of the script), so this particular run skipped the sweep and
went straight to a fixed, manually-chosen config. No `tuning_results.csv`
exists for this run — there is currently no committed per-trial sweep log.
If you have one from an earlier session, add it to `checkpoints/` and this
doc should be updated to reference the real numbers instead of this note.

## Final configuration used

```
lr = 1e-4, dropout = 0.1, batch_size = 128, epochs = 3
```

(from `checkpoints/model_config.json`, produced by the actual training run)

**Why `lr=1e-4` and not the AdamW-default `3e-4`:** per the code comment in
`train_dp_with_sweep.py`, both `3e-4` and `5e-4` were observed to diverge
(NaN loss) during full-length training in earlier attempts, so the final
run used `1e-4` — the lowest of the three swept values, and the only one
with an empirical full-length stability record — rather than the sweep's
short-proxy top pick. That earlier divergent run isn't logged in this repo;
if you still have it, it's worth attaching as evidence for this claim.

## What the actual training log shows

Even at the conservative `lr=1e-4`, the run wasn't fully divergence-free —
the NaN/Inf-skip safeguard fired every epoch:

| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Non-finite batches skipped |
|---|---|---|---|---|---|
| 1/3 | 0.3374 | 0.2918 | 0.8765 | 0.8763 | 8 |
| 2/3 | 0.2634 | 0.2447 | 0.8998 | 0.8998 | 12 |
| 3/3 | 0.2329 | 0.2249 | **0.9094** | 0.9094 | 14 |

These are real numbers, copied directly from the Kaggle training log.

The skip count rises slightly each epoch (8 → 12 → 14), but stays a tiny
fraction of the ~28,125 batches/epoch (3.6M train examples ÷ batch size
128) — roughly 0.03%–0.05% per epoch. This is the divergence-handling code
doing its job (catching and discarding a small number of unstable batches
mid-training) rather than the run being fully stable throughout. It did
**not** escalate into the training-abort path (`>20 skipped batches in an
epoch`), and validation accuracy improved monotonically across all three
epochs, so it's reasonable to call this "stable enough to complete
training cleanly" — but not "zero divergence."

## Interview note
If asked why the skip count rises rather than staying flat: it wasn't
instrumented further (no per-batch loss/grad-norm logging), so the honest
answer is that the exact cause wasn't isolated — only that the rate stayed
negligible and never compounded into an aborted run.
