"""
Inference wrapper around the trained TransformerClassifier.
Loads vocab + model config + checkpoint once at startup, exposes a single
predict() function used by the FastAPI routes.
"""

import json
import os

import torch
import torch.nn.functional as F

from app.model import TransformerClassifier

CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "checkpoints")
VOCAB_PATH = os.path.join(CHECKPOINT_DIR, "vocab.json")
CONFIG_PATH = os.path.join(CHECKPOINT_DIR, "model_config.json")
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best.pt")

LABEL_MAP = {0: "negative", 1: "positive"}


def simple_tokenize(text: str):
    return text.lower().split()


class SentimentPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(VOCAB_PATH, "r") as f:
            self.vocab = json.load(f)

        with open(CONFIG_PATH, "r") as f:
            self.config = json.load(f)

        self.max_len = self.config["max_len"]

        self.model = TransformerClassifier(
            vocab_size=self.config["vocab_size"],
            d_model=self.config["d_model"],
            num_heads=self.config["num_heads"],
            num_layers=self.config["num_layers"],
            d_ff=self.config["d_ff"],
            num_classes=self.config["num_classes"],
            max_len=self.config["max_len"],
            latent_dim=self.config["latent_dim"],
            dropout=self.config["dropout"],
        ).to(self.device)

        ckpt = torch.load(CHECKPOINT_PATH, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.val_acc = ckpt.get("val_acc")
        self.val_f1 = ckpt.get("val_f1")

    def encode(self, text: str):
        tokens = simple_tokenize(text)
        ids = [self.vocab.get(t, 1) for t in tokens[: self.max_len]]
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return ids

    @torch.no_grad()
    def predict(self, text: str):
        input_ids = torch.tensor([self.encode(text)], dtype=torch.long, device=self.device)
        attention_mask = (input_ids != 0).long()

        logits = self.model(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

        pred_idx = int(torch.argmax(logits, dim=-1).item())
        return {
            "label": LABEL_MAP[pred_idx],
            "confidence": round(probs[pred_idx], 4),
            "probabilities": {LABEL_MAP[i]: round(p, 4) for i, p in enumerate(probs)},
        }

    @torch.no_grad()
    def predict_batch(self, texts: list[str]):
        encoded = [self.encode(t) for t in texts]
        input_ids = torch.tensor(encoded, dtype=torch.long, device=self.device)
        attention_mask = (input_ids != 0).long()

        logits = self.model(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1).cpu().tolist()
        preds = torch.argmax(logits, dim=-1).cpu().tolist()

        results = []
        for pred_idx, prob_row in zip(preds, probs):
            results.append({
                "label": LABEL_MAP[pred_idx],
                "confidence": round(prob_row[pred_idx], 4),
                "probabilities": {LABEL_MAP[i]: round(p, 4) for i, p in enumerate(prob_row)},
            })
        return results


# Singleton, loaded once when the module is imported by FastAPI at startup
predictor = SentimentPredictor()
