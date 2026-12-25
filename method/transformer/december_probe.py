# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""The December experiment: a small network on frozen XLM-R-large vectors, tested on unseen outlets.

    python -m transformer.december_probe splits      50 source-disjoint splits (one is the thesis split)
    python -m transformer.december_probe loso        29 folds with one held-out outlet each
    python -m transformer.december_probe random      control: the old article-level split, outlets shared
    ... --folds split_07                             only some folds

Needs the two december_*.npy files (python -m transformer.embeddings december). Writes one file per fold
to build/transformer/december_probe/. About 10 s per fold on an RTX 4090.

The network is the one of the first version: LayerNorm, 1024 -> 256, GELU, dropout, 2 outputs.
Two rows were named in advance as the ones to read:
    thesis design    text "thesis", centring "source", rule "flip"
    corrected        text "plain",  centring "global", rule "noflip"
The other ten combinations are sensitivity checks.

    centring  source   training rows minus the mean of their outlet, unseen rows minus the training mean
              country  the same, but unseen rows minus the training mean of their country
              global   every row minus the training mean, so training and test get the same treatment
    rule      flip     keep the epoch with the best max(AUC, 1 - AUC) on validation and invert all
                       predictions if its validation AUC is below 0.5 (unstable, see results/transformer)
              noflip   keep the epoch with the best validation AUC, never invert

All 30 networks of a fold (6 combinations x 5 seeds) are trained side by
side as one batched model. Their losses are summed and AdamW works element by element, so each network
learns as if it were alone.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from transformer.embeddings import OUT as EMBEDDINGS
from transformer.experiment_data import WORK, hold_out_outlets, load_random_split
from transformer.folds import THESIS_SEED, fold_ids, load_corpus, outer_rows

OUT = WORK / "december_probe"
TEXTS, CENTRINGS, RULES = ("thesis", "plain"), ("source", "country", "global"), ("flip", "noflip")
CONFIGS = [f"{text}|{centring}" for text in TEXTS for centring in CENTRINGS]
SEEDS = (42, 43, 44, 45, 46)
BATCH, LR, WEIGHT_DECAY, HIDDEN, DROPOUT = 512, 1e-3, 1e-3, 256, 0.3
EPOCHS, PATIENCE = 300, 40
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def centre(vectors, train, rows, how, source, country) -> np.ndarray:
    overall = vectors[train].mean(0)
    if how == "global":
        return vectors[rows] - overall
    by_source = {s: vectors[train[source[train] == s]].mean(0) for s in np.unique(source[train])}
    by_country = {}
    if how == "country":
        by_country = {c: vectors[train[country[train] == c]].mean(0) for c in np.unique(country[train])}
    return vectors[rows] - np.stack([by_source.get(source[r], by_country.get(country[r], overall)) for r in rows])


def batched_auc(score: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """AUC of each row of a (networks, articles) matrix; ties count one half."""
    pos, neg = score[:, y == 1].contiguous(), score[:, y == 0].sort(1).values
    below = torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)
    return (below.double().mean(1) / (2 * neg.shape[1])).cpu().numpy()


def forward(p: list, x: torch.Tensor, train: bool = False) -> torch.Tensor:
    """LayerNorm > linear > GELU > dropout > linear, for all networks at once."""
    hidden = F.gelu(torch.baddbmm(p[3], F.layer_norm(x, (x.shape[2],)) * p[0] + p[1], p[2]))
    return torch.baddbmm(p[5], F.dropout(hidden, DROPOUT, train), p[4])


def initial_parameters(size: int, generators: list) -> list[torch.Tensor]:
    n, repeat = len(CONFIGS) * len(generators), len(CONFIGS)
    w1 = torch.stack([torch.randn(size, HIDDEN, generator=g) * 0.02 for g in generators]).repeat(repeat, 1, 1)
    w2 = torch.stack([torch.randn(HIDDEN, 2, generator=g) * 0.02 for g in generators]).repeat(repeat, 1, 1)
    start = (torch.ones(n, 1, size), torch.zeros(n, 1, size), w1, torch.zeros(n, 1, HIDDEN), w2, torch.zeros(n, 1, 2))
    return [t.to(DEVICE).requires_grad_() for t in start]


def train_fold(vectors, label, source, country, train, val, test, seeds, base, epochs=EPOCHS) -> dict:
    """Arrays of shape (rule, config, seed, article) for validation and test, and the choices made on validation."""
    x = {part: torch.tensor(np.stack([centre(vectors[t], train, rows, c, source, country)
                                      for t in TEXTS for c in CENTRINGS]), dtype=torch.float32, device=DEVICE)
         for part, rows in (("train", train), ("val", val), ("test", test))}
    n, n_networks = len(train), len(CONFIGS) * len(seeds)
    config = torch.arange(len(CONFIGS), device=DEVICE).repeat_interleave(len(seeds))    # network -> its input
    y, y_val = torch.tensor(label[train], device=DEVICE), torch.tensor(label[val], device=DEVICE)
    class_weight = torch.tensor(n / (2 * np.bincount(label[train], minlength=2)), dtype=torch.float32, device=DEVICE)
    generators = [torch.Generator().manual_seed(base + s) for s in seeds]
    torch.manual_seed(base + seeds[0])
    p = initial_parameters(x["train"].shape[2], generators)
    optimizer = torch.optim.AdamW(p, lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300, eta_min=1e-5)

    shape = (len(RULES), n_networks)
    best, waited, best_epoch = np.zeros(shape), np.zeros(shape, int), np.zeros(shape, int)
    running = np.ones(shape, bool)
    kept = [[q.detach().clone() for q in p] for _ in RULES]
    for epoch in range(1, epochs + 1):
        order = torch.stack([torch.randperm(n, generator=g) for g in generators]).to(DEVICE).repeat(len(CONFIGS), 1)
        for s in range(0, n, BATCH):
            i = order[:, s:s + BATCH]
            target = y[i]
            score = forward(p, x["train"][config[:, None], i], True)
            weight = class_weight[target]
            loss = F.cross_entropy(score.reshape(-1, 2), target.reshape(-1), reduction="none").view_as(target)
            optimizer.zero_grad(set_to_none=True)
            ((loss * weight).sum(1) / weight.sum(1)).sum().backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            score = forward(p, x["val"][config])
            auc = batched_auc(score[..., 1] - score[..., 0], y_val)
        for r, criterion in enumerate((np.maximum(auc, 1 - auc), auc)):
            better = running[r] & (criterion > best[r])
            best[r][better], best_epoch[r][better] = criterion[better], epoch
            waited[r] = np.where(better, 0, waited[r] + 1)
            chosen = torch.tensor(np.where(better)[0], device=DEVICE)
            if len(chosen):
                for k, q in zip(kept[r], p):
                    k[chosen] = q.detach()[chosen]
            running[r] &= waited[r] < PATIENCE
        if not running.any():
            break

    with torch.no_grad():
        prob = {part: np.stack([torch.softmax(forward(k, x[part][config]).double(), -1)[..., 1].cpu().numpy()
                                for k in kept]) for part in ("val", "test")}
    val_auc = np.stack([batched_auc(torch.tensor(q), y_val.cpu()) for q in prob["val"]])
    flip = np.zeros(shape, bool)
    flip[0] = val_auc[0] < 0.5
    shape = (len(RULES), len(CONFIGS), len(seeds))
    out = {part: np.where(flip[..., None], 1 - q, q).reshape(*shape, -1) for part, q in prob.items()}
    return out | {"val_auc": np.where(flip, 1 - val_auc, val_auc).reshape(shape), "flip": flip.reshape(shape),
                  "best_epoch": best_epoch.reshape(shape)}


def weighted_mean(prob: np.ndarray, val_auc: np.ndarray) -> np.ndarray:
    """Average over seeds with the weights of the thesis: validation AUC - 0.5, at least 0.01."""
    w = np.maximum(0.01, val_auc - 0.5)
    return (prob * w[..., None]).sum(2) / w.sum(2)[..., None]


def best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold with the best F1 for 'fake' on validation, same grid as modeling/train.py."""
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([f1_score(y, prob >= t, zero_division=0) for t in grid]))])


def run_split(name: str, fold: dict, vectors, d, epochs=EPOCHS) -> dict:
    label, source, country = d.label.to_numpy(), d.source.to_numpy(), d.country.to_numpy()
    number = THESIS_SEED if name == "random_articles" else int(name[-2:])
    base = 0 if number == THESIS_SEED else 1000 * (number + 1)
    r = train_fold(vectors, label, source, country, fold["train"], fold["val"], fold["test"], SEEDS, base, epochs)
    val, test = weighted_mean(r["val"], r["val_auc"]), weighted_mean(r["test"], r["val_auc"])
    threshold = np.array([[best_threshold(label[fold["val"]], q) for q in rule] for rule in val])
    return {"test": test, "val": val, "threshold": threshold, "test_seeds": r["test"].astype(np.float32),
            "val_auc": r["val_auc"], "flip": r["flip"], "best_epoch": r["best_epoch"],
            "test_rows": fold["test"], "val_rows": fold["val"], "configs": CONFIGS, "rules": RULES}


def run_loso(name: str, fold: dict, vectors, d, epochs=EPOCHS) -> dict:
    """Every seed holds out four other whole outlets for validation; plain mean over the seeds."""
    label, source, country = d.label.to_numpy(), d.source.to_numpy(), d.country.to_numpy()
    number, results, val_outlets = int(name[-2:]), [], []
    for seed in SEEDS:
        train, val = hold_out_outlets(d, fold["train"], 1000 * number + seed)
        assert not set(source[fold["test"]]) & (set(source[train]) | set(source[val]))
        results.append(train_fold(vectors, label, source, country, train, val, fold["test"], [seed],
                                  100000 + 1000 * number, epochs))
        val_outlets.append(sorted(set(source[val])))
    seeds = np.array([r["test"][:, :, 0] for r in results])
    return {"test": seeds.mean(0), "test_seeds": seeds.astype(np.float32),
            "flip": np.array([r["flip"][:, :, 0] for r in results]),
            "val_auc": np.array([r["val_auc"][:, :, 0] for r in results]),
            "inner_val_sources": np.array(val_outlets), "test_rows": fold["test"], "configs": CONFIGS, "rules": RULES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protocol", choices=["splits", "loso", "random"])
    parser.add_argument("--folds", nargs="*", help="only these folds, such as split_07")
    a = parser.parse_args()
    d = load_corpus()
    vectors = {t: np.load(EMBEDDINGS / f"december_{t}.npy") for t in TEXTS}
    assert all(len(v) == len(d) for v in vectors.values())
    OUT.mkdir(parents=True, exist_ok=True)
    folds = ["random_articles"] if a.protocol == "random" else a.folds or fold_ids(a.protocol)
    for name in folds:
        file = OUT / f"{name}.npz"
        if file.exists():
            continue
        start = time.time()
        fold = load_random_split() if a.protocol == "random" else outer_rows(name)
        result = (run_loso if a.protocol == "loso" else run_split)(name, fold, vectors, d)
        np.savez_compressed(file, **result)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
