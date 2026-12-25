# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Is a mean AUC below 0.5 surprising with so few outlets? The labels of the outlets are reshuffled to find out.

    python scripts/label_reshuffling.py --repeats 200      writes results/limitations/label_reshuffling.json

NEEDS FILES THAT ARE NOT IN THE REPOSITORY: build/transformer/embeddings/december_thesis.npy and december_plain.npy
(49 MB each). "python -m transformer.embeddings december" makes them on a GPU; the numbers then differ very slightly.

One run: the labels of the 31 outlets are reshuffled inside each country, so the number of fake and real
outlets per country stays the same. The 50 splits are built again with the original function, and a linear
model (ridge, every outlet and both labels weighted equally) is trained on the frozen XLM-R-large vectors.
The result is the mean test AUC over the 50 splits. It is compared with the same mean for the true labels.

This is a simple linear model, not the network of the thesis, and it never inverts predictions.
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.split import source_aware_split
from transformer.embeddings import DECEMBER_SHA256, OUT as EMBEDDINGS
from transformer.folds import SPLIT_SEEDS, load_corpus
from transformer.score import auc

OUTPUT = ROOT / "results" / "limitations" / "label_reshuffling.json"
TEXTS = {"thesis_text": "december_thesis", "corrected_text": "december_plain"}
PENALTY = 0.01


class OutletRidge:
    """Ridge regression from one mean and one cross-product matrix per outlet, so that a refit is fast."""

    def __init__(self, vectors: np.ndarray, outlet: np.ndarray):
        x = vectors.astype(np.float64)
        self.x = (x - x.mean(0)) / x.std(0) / np.sqrt(x.shape[1])
        rows = [np.flatnonzero(outlet == o) for o in range(outlet.max() + 1)]
        self.mean = np.stack([self.x[r].mean(0) for r in rows])
        self.product = np.stack([self.x[r].T @ self.x[r] / len(r) for r in rows])

    def scores(self, label: np.ndarray, train: np.ndarray, test_rows: np.ndarray) -> np.ndarray:
        """label: one per outlet. train: outlet numbers. Both labels get half of the weight."""
        weight = np.array([0.5 / (label[train] == label[o]).sum() for o in train])
        target = 2.0 * label[train] - 1
        mean = weight @ self.mean[train]
        a = np.tensordot(weight, self.product[train], 1) - np.outer(mean, mean)
        a[np.diag_indices_from(a)] += PENALTY
        b = (weight * target) @ self.mean[train] - mean * (weight @ target)
        return self.x[test_rows] @ cho_solve(cho_factor(a, overwrite_a=True, check_finite=False), b, check_finite=False)


def splits(corpus, outlet: np.ndarray, label: np.ndarray) -> list[tuple]:
    """(training outlets, test rows) of the 50 splits for these labels."""
    d = corpus.assign(label=label[outlet])
    out = []
    for seed in SPLIT_SEEDS:
        train, _, test = source_aware_split(d, val_size=0.15, test_size=0.20, random_state=seed, country_col="country")
        out.append((np.unique(outlet[train.row]), test.row.to_numpy()))
    return out


def mean_auc(models: dict, corpus, outlet, label) -> dict[str, float]:
    folds = splits(corpus, outlet, label)
    y = label[outlet]
    return {name: float(np.mean([auc(y[test], m.scores(label, train, test)) for train, test in folds]))
            for name, m in models.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=200)
    a = parser.parse_args()
    logging.disable(logging.WARNING)

    files = {t: EMBEDDINGS / f"{name}.npy" for t, name in TEXTS.items()}
    for file in files.values():
        if not file.exists():
            sys.exit(f"{file} is missing. It is not in the repository, see the top of this script.")
    same = all(hashlib.sha256(f.read_bytes()).hexdigest() == DECEMBER_SHA256[f.stem] for f in files.values())

    corpus = load_corpus()[["source", "label", "country"]].assign(row=lambda d: range(len(d)))
    names = sorted(corpus.source.unique())
    outlet = corpus.source.map({s: i for i, s in enumerate(names)}).to_numpy()
    first = corpus.groupby("source").first().loc[names]
    label, country = first.label.to_numpy().astype(int), first.country.to_numpy()
    models = {t: OutletRidge(np.load(f), outlet) for t, f in files.items()}

    true = mean_auc(models, corpus, outlet, label)
    print("true labels", true, flush=True)
    rng, runs, start = np.random.default_rng(7), [], time.time()
    for k in range(a.repeats):
        new = label.copy()
        for c in np.unique(country):
            inside = np.flatnonzero(country == c)
            new[inside] = new[rng.permutation(inside)]
        runs.append(mean_auc(models, corpus, outlet, new))
        if k % 10 == 9:
            print(f"{k + 1} reshuffles, {time.time() - start:.0f} s", flush=True)

    result = {"model": "outlet-balanced ridge regression on frozen XLM-R-large vectors, never inverted",
              "statistic": "mean test AUC over 50 source-disjoint splits, rebuilt for every reshuffle",
              "repeats": a.repeats, "seed": 7, "vectors_identical_to_december": same, "texts": {}}
    for t in models:
        null = np.array([r[t] for r in runs])
        low = int((null <= true[t]).sum())
        result["texts"][t] = {
            "true_labels": true[t], "reshuffled_mean": float(null.mean()), "reshuffled_sd": float(null.std(ddof=1)),
            "reshuffled_2.5_to_97.5_percent": [float(v) for v in np.percentile(null, [2.5, 97.5])],
            "reshuffles_as_low_as_true": low, "one_sided_share": (low + 1) / (a.repeats + 1),
            "all_reshuffles": null.round(5).tolist()}
        print(t, {k: v for k, v in result["texts"][t].items() if k != "all_reshuffles"})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
