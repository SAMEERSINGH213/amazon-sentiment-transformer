# Hyperparameter Tuning Plan

The base model already trains in ~30–90 min on 2xT4, so a full grid search isn't
necessary — a small, targeted sweep over the 2–3 hyperparameters most likely to
move validation accuracy is enough to demonstrate the process and pick a final
config with justification.

## Fixed (not swept)
These are architectural and generally robust defaults; changing them meaningfully
increases compute cost without much expected gain on this task:
- `d_model = 384`, `num_heads = 8`, `num_layers = 6`, `d_ff = 1536`
- `latent_dim = 96` (d_model // 4)
- `max_len = 64`

## Swept parameters

| Parameter | Values tried | Reasoning |
|---|---|---|
| Learning rate | `1e-4`, `3e-4`, `1e-3` | 3e-4 is the AdamW default sweet spot for Transformers; test one order of magnitude either side |
| Dropout | `0.0`, `0.1`, `0.2` | Check under/overfitting sensitivity given only 3 epochs (low overfitting risk expected) |
| Batch size | `128`, `256` | 256 uses 2xT4 more efficiently; check if larger batch hurts generalization at this LR |

## Method
Run each config for a **reduced 1-epoch** trial on a data subset (e.g. 300k train
examples) to get a fast signal, using validation accuracy + macro F1 as the
selection metric. The full 3-epoch run is then only done once, on the best config
found in the 1-epoch sweep — this avoids paying full training cost 9 times over.

## Recording results
Log each trial's config + val_acc + val_f1 + val_loss to a simple table
(e.g. `tuning_results.csv`) so the choice is reproducible and explainable in the
interview — e.g.:

| lr | dropout | batch_size | val_acc | val_f1 |
|---|---|---|---|---|
| 3e-4 | 0.1 | 128 | ... | ... |
| ... | ... | ... | ... | ... |

## Final selection
State the winning config and *why* — e.g. "lr=3e-4 gave the best val_acc without
the training loss instability seen at lr=1e-3, and dropout=0.1 slightly
outperformed 0.0, suggesting mild regularization helps despite the low epoch
count."

> Fill in this table with your actual sweep results once trials are run — this
> file is the tuning **plan**; update it into a tuning **report** afterward.
