# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""New frozen candidates: outlet-balanced logistic regression on the vectors of four encoders.

    python -m transformer.frozen_probe             all 12 vector files, 3 strengths C, 50 splits and 29 LOSO folds

Needs python -m transformer.experiment_data and python -m transformer.embeddings new. Writes one file per
vector file to build/transformer/frozen_probe/, about 90 s each on a GPU. Prints no scores.

Every outlet has the same total weight within its label and both labels weigh the same, so an outlet with
many articles does not dominate. Scaling uses the training rows only. The score is never flipped.
"""
import time

import numpy as np
import torch

from transformer.embeddings import ENCODERS, OUT as EMBEDDINGS
from transformer.experiment_data import WORK, load

OUT = WORK / "frozen_probe"
STRENGTHS = (0.001, 0.01, 0.1)
POOLINGS = ("cls", "mean", "mid")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def outlet_weights(source: np.ndarray, label: np.ndarray) -> np.ndarray:
    """One weight per training article; the weights add up to the number of articles."""
    _, outlet, size = np.unique(source, return_inverse=True, return_counts=True)
    w = 1 / size[outlet]
    for c in (0, 1):
        w[label == c] *= len(label) / 2 / w[label == c].sum()
    return w


def fit(x, sign, weight, strength) -> torch.Tensor:
    """Logistic regression with an L2 penalty, [intercept, coefficients]. sign is -1 (real) or +1 (fake)."""
    b = torch.zeros(x.shape[1] + 1, device=DEVICE, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([b], max_iter=200, history_size=20, line_search_fn="strong_wolfe",
                                  tolerance_change=1e-10)

    def loss():
        optimizer.zero_grad()
        error = (weight * torch.nn.functional.softplus(-(x @ b[1:] + b[0]) * sign)).sum()
        total = strength * error + 0.5 * (b[1:] ** 2).sum()
        total.backward()
        return total
    optimizer.step(loss)
    return b.detach()


def probe(vectors: np.ndarray, label: np.ndarray, source: np.ndarray, folds: dict) -> dict[str, np.ndarray]:
    """'fold|C|part' -> probability of 'fake' for the validation and test rows."""
    e, out = torch.tensor(vectors, device=DEVICE, dtype=torch.float64), {}
    for name, fold in folds.items():
        train = fold["train"]
        weight = torch.tensor(outlet_weights(source[train], label[train]), device=DEVICE)
        sign = torch.tensor(2.0 * label[train] - 1, device=DEVICE)
        x = e[train]
        mean, sd = x.mean(0), x.std(0) + 1e-9
        x = (x - mean) / sd
        for strength in STRENGTHS:
            b = fit(x, sign, weight, strength)
            for part in ("val", "test"):
                score = (e[fold[part]] - mean) / sd @ b[1:] + b[0]
                out[f"{name}|{strength}|{part}"] = torch.sigmoid(score).cpu().numpy().astype(np.float32)
    return out


def main() -> None:
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for encoder in (name.split("/")[1] for name in ENCODERS):
        for pooling in POOLINGS:
            start, name = time.time(), f"{encoder}_{pooling}"
            result = probe(np.load(EMBEDDINGS / f"{name}.npy"), data["label"], data["source"], data["folds"])
            np.savez_compressed(OUT / f"{name}.npz", **result)
            print(f"{name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
