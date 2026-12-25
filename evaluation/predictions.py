"""The saved scores and the AUC computed from them. No article, title or date is needed or included.

Three files in results/predictions/:

splits_50.npz              the 50 splits by outlet
    models, splits         names of the first two axes of 'scores'
    scores                 (model, split, class, 500): class 0 = real, class 1 = fake
    candidates             names of the 38 candidates of the second attempt
    validation_auc         (candidate, split): AUC on the validation outlets, used to choose a candidate
thesis_split.npz           all 2,805 test articles of the thesis split, and the five seeds of the transformer
leave_one_outlet_out.npz   all 11,951 articles, each scored by a model that has not seen its outlet

In the last two files '<model>|real' and '<model>|fake' hold the scores of the two classes, sorted. So no
score can be traced to an article, and the scores of two models cannot be paired.

splits_50.npz does not hold every article. The size of each split together with the list of its outlets
would give the number of articles of every outlet. So each split has 500 scores per class, evenly spaced
over the sorted original scores, and the scores are ranks among these 1,000. Compared with all articles,
the AUC of a single split changes by less than 0.001 and no number in the README or in RESULTS.md changes.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FILES = ("splits_50", "thesis_split", "leave_one_outlet_out")


@lru_cache(maxsize=None)
def load(name: str) -> dict[str, np.ndarray]:
    with np.load(RESULTS / "predictions" / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def splits() -> dict[str, dict]:
    """Split name -> outlet codes in 'train', 'val' and 'test'."""
    return read_json("data/splits.json")


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    """Chance that a random fake article has a higher score than a random real one. Ties count one half."""
    rank = rankdata(np.concatenate([real, fake]))[len(real):]
    return float((rank.sum() - len(fake) * (len(fake) + 1) / 2) / (len(real) * len(fake)))


def models() -> list[str]:
    return load("splits_50")["models"].tolist()


def split_scores(model: str) -> np.ndarray:
    """(split, class, 500) scores of one model."""
    return load("splits_50")["scores"][models().index(model)]


def split_aucs(model: str) -> np.ndarray:
    return np.array([auc(real, fake) for real, fake in split_scores(model)])


def one_auc(file: str, model: str) -> float:
    """AUC from thesis_split or leave_one_outlet_out."""
    z = load(file)
    return auc(z[f"{model}|real"], z[f"{model}|fake"])


def summary(aucs: np.ndarray) -> dict:
    return {"mean_50_splits": float(aucs.mean()), "sd_50_splits": float(aucs.std(ddof=1)),
            "splits_below_half": int((aucs < 0.5).sum())}


def chosen_candidates() -> dict[str, str]:
    """Split -> candidate with the best AUC on the validation outlets of that split. Test scores are not used."""
    z = load("splits_50")
    return dict(zip(z["splits"].tolist(), z["candidates"][z["validation_auc"].argmax(0)].tolist()))
