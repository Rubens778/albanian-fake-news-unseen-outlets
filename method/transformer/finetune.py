# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Fine-tune XLM-RoBERTa-large on each fold, plain or outlet-adversarial (needs a 24 GB GPU).

    python -m transformer.finetune erm splits       one run per split, about 80 s each on an RTX 4090
    python -m transformer.finetune adv loso
    python -m transformer.finetune erm random       control on the old article-level split, outlets shared
    python -m transformer.finetune erm splits --folds split_07
    ... --quick                                     a few steps on a tiny model, to test the code on a CPU

Needs build/transformer/data.json (python -m transformer.experiment_data). Writes one file per fold to
build/transformer/finetune/. Finished folds are skipped. Test scores are not printed.

One fixed recipe, never tuned:
    erm   mean-pooled encoder and a linear layer, cross-entropy ("empirical risk minimisation")
    adv   the same plus a small network that tries to name the outlet. Its gradient reaches the encoder
          with the sign reversed, so the encoder is pushed to hide the outlet.
Every batch has 16 real and 16 fake articles; the outlet is drawn first, then the article, so large
outlets do not dominate. Of the steps 100, 200, 300 and 400, the one with the best validation AUC is
used. Predictions are never flipped.
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

from transformer.experiment_data import WORK, load, load_random_split

MODEL = "FacebookAI/xlm-roberta-large"
REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"
TINY_MODEL = "hf-internal-testing/tiny-xlm-roberta"
OUT = WORK / "finetune"
SEED = 42
MAX_TOKENS = 192
ENCODER_LR, HEAD_LR, WEIGHT_DECAY = 1e-5, 1e-3, 0.01
BATCH, STEPS, EVAL_EVERY = 32, 400, 100
MAX_REVERSAL = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ReverseGradient(torch.autograd.Function):
    """Passes values through unchanged and multiplies the gradient by -strength."""

    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


class Classifier(nn.Module):
    """Encoder, mean pooling, a label head and an outlet head (the outlet head is unused by erm)."""

    def __init__(self, name: str, revision: str | None, n_outlets: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, revision=revision, dtype=torch.float32)
        size = self.encoder.config.hidden_size
        self.label_head = nn.Sequential(nn.Dropout(0.1), nn.Linear(size, 2))
        self.outlet_head = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, n_outlets))

    def forward(self, tokens, attention, reversal=0.0):
        hidden = self.encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
        weight = attention[..., None].to(hidden.dtype)
        mean = (hidden * weight).sum(1) / weight.sum(1)
        return self.label_head(mean).float(), self.outlet_head(ReverseGradient.apply(mean, reversal)).float()


def autocast():
    return torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda")


class Trainer:
    def __init__(self, variant: str, model: str, revision: str | None, batch: int, steps: int, eval_every: int,
                 max_tokens: int = MAX_TOKENS):
        data = load()
        self.label, self.source = data["label"], data["source"]
        self.variant, self.model, self.revision = variant, model, revision
        self.batch, self.steps, self.eval_every = batch, steps, eval_every
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.ids = self.tokenizer(data["text"], truncation=True, max_length=max_tokens)["input_ids"]

    def collate(self, rows):
        length = max(len(self.ids[i]) for i in rows)
        tokens = torch.full((len(rows), length), self.tokenizer.pad_token_id)
        attention = torch.zeros((len(rows), length), dtype=torch.long)
        for k, i in enumerate(rows):
            tokens[k, :len(self.ids[i])] = torch.tensor(self.ids[i])
            attention[k, :len(self.ids[i])] = 1
        return tokens.to(DEVICE, non_blocking=True), attention.to(DEVICE, non_blocking=True)

    def predict(self, model, rows) -> np.ndarray:
        """Probability of the label 'fake' for each row. Longest articles first, to waste little padding."""
        model.eval()
        order = np.argsort([-len(self.ids[i]) for i in rows])
        prob = np.zeros(len(rows))
        with torch.inference_mode(), autocast():
            for s in range(0, len(rows), 256):
                j = order[s:s + 256]
                prob[j] = torch.softmax(model(*self.collate(rows[j]))[0], 1)[:, 1].cpu().numpy()
        model.train()
        return prob

    def run(self, train, val, test, seed: int = SEED) -> dict:
        """Train on one fold. The test rows are only predicted, never scored."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        outlets = sorted(set(self.source[train]))
        rows_of = {s: train[self.source[train] == s] for s in outlets}
        by_label = [[s for s in outlets if self.label[rows_of[s][0]] == c] for c in (0, 1)]
        outlet_id = {s: i for i, s in enumerate(outlets)}

        model = Classifier(self.model, self.revision, len(outlets)).to(DEVICE)
        model.train()
        heads = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": ENCODER_LR},
                                       {"params": heads, "lr": HEAD_LR}],
                                      weight_decay=WEIGHT_DECAY, fused=DEVICE == "cuda")
        # 10% warm-up, then linear decay to 5% of the learning rate
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda t: min(1, (t + 1) / (0.1 * self.steps + 1)) * max(0.05, 1 - t / self.steps))

        best, val_log, loss_log = {"val_auc": -1}, [], []
        for step in range(1, self.steps + 1):
            rows = np.array([rng.choice(rows_of[rng.choice(by_label[c])])
                             for c in (0, 1) for _ in range(self.batch // 2)])
            adversarial = self.variant == "adv"
            reversal = MAX_REVERSAL * (2 / (1 + math.exp(-10 * step / self.steps)) - 1) if adversarial else 0.0
            with autocast():
                label_score, outlet_score = model(*self.collate(rows), reversal)
            loss = nn.functional.cross_entropy(label_score, torch.tensor(self.label[rows]).to(DEVICE))
            loss_log.append(loss.detach())
            if adversarial:
                target = torch.tensor([outlet_id[s] for s in self.source[rows]]).to(DEVICE)
                loss = loss + nn.functional.cross_entropy(outlet_score, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            if step % self.eval_every == 0:
                val_prob = self.predict(model, val)
                both = len(set(self.label[val])) > 1
                val_auc = roc_auc_score(self.label[val], val_prob) if both else 0.5
                val_log.append(round(float(val_auc), 4))
                if val_auc > best["val_auc"]:
                    best = {"val_auc": val_auc, "step": step, "val": val_prob, "test": self.predict(model, test)}
        return {**best, "log": val_log, "train_loss": torch.stack(loss_log).cpu().numpy(),
                "val_rows": val, "test_rows": test}


def folds_of(protocol: str) -> dict:
    if protocol == "random":
        fold, source = load_random_split(), load()["source"]
        shared = set(source[fold["train"]]) & set(source[fold["test"]])
        print(f"CONTROL, not a result: {len(shared)} outlets are in both training and test")
        return {"random_articles": fold}
    prefix = {"splits": "split_", "loso": "loso_"}[protocol]
    return {name: f for name, f in load()["folds"].items() if name.startswith(prefix)}   # checked: no shared outlet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", choices=["erm", "adv"])
    parser.add_argument("protocol", choices=["splits", "loso", "random"])
    parser.add_argument("--folds", nargs="*", help="only these folds, such as split_07")
    parser.add_argument("--quick", action="store_true", help="test the code: tiny model, 4 steps, 24 articles")
    a = parser.parse_args()

    if a.quick:
        trainer = Trainer(a.variant, TINY_MODEL, None, batch=4, steps=4, eval_every=2, max_tokens=60)
    else:
        trainer = Trainer(a.variant, MODEL, REVISION, BATCH, STEPS, EVAL_EVERY)
    folds = folds_of(a.protocol)
    names = a.folds or (list(folds)[:1] if a.quick else list(folds))
    out = OUT / "quick" if a.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        file, fold = out / f"{a.variant}_{name}.npz", folds[name]
        if file.exists() and not a.quick:
            continue
        start = time.time()
        val, test = (fold[p][:24] if a.quick else fold[p] for p in ("val", "test"))
        result = trainer.run(fold["train"], val, test)
        np.savez_compressed(file, **result)
        loss = result["train_loss"]
        print(f"{a.variant} {name}: step {result['step']}, validation AUC {result['log']}, training loss "
              f"{loss[:20].mean():.3f} -> {loss[-20:].mean():.3f}, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
