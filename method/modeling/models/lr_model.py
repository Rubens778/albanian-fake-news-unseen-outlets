# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Logistic Regression baseline with TF-IDF features.
"""
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class LRModel:
    def __init__(
        self,
        C: float = 1.0,
        penalty: str = "l2",
        max_iter: int = 2000,
        class_weight: str = "balanced",
        solver: str = "lbfgs",
        n_jobs: int = -1,
        save_dir: Optional[str] = None,
    ):
        self.C = C
        self.penalty = penalty
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.solver = solver
        self.n_jobs = n_jobs
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/lr")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.model = LogisticRegression(
            C=C,
            penalty=penalty,
            max_iter=max_iter,
            class_weight=class_weight,
            solver=solver,
            n_jobs=n_jobs,
            random_state=42,
        )
        self._tfidf = None
        self._stat = None

    # ── public interface ──────────────────────────────────────────────────────

    def fit(self, X, y) -> "LRModel":
        logger.info("Training LR model on %s features …", X.shape)
        self.model.fit(X, y)
        logger.info("LR training complete")
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def cross_val(self, X, y, cv: int = 5) -> dict:
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        f1 = cross_val_score(self.model, X, y, cv=skf, scoring="f1_weighted", n_jobs=-1)
        auc = cross_val_score(self.model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
        result = {
            "f1_weighted_mean": float(f1.mean()),
            "f1_weighted_std": float(f1.std()),
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std()),
        }
        logger.info("LR CV results: %s", result)
        return result

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "lr_model.pkl"
        with open(out, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("LR model saved → %s", out)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        logger.info("LR model loaded from %s", path)
