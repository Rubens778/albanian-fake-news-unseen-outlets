# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
LinearSVC baseline with TF-IDF features (wrapped in CalibratedClassifierCV for probabilities).
"""
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)


class SVCModel:
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 10000,
        class_weight: str = "balanced",
        save_dir: Optional[str] = None,
    ):
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/svc")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        base = LinearSVC(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=42,
        )
        # cv=5 calibrates probabilities via cross-val; method="isotonic" is better than sigmoid for larger datasets
        self.model = CalibratedClassifierCV(base, cv=5, method="isotonic")

    def fit(self, X, y) -> "SVCModel":
        logger.info("Training LinearSVC (calibrated) on %s features …", X.shape)
        self.model.fit(X, y)
        logger.info("LinearSVC training complete")
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "svc_model.pkl"
        with open(out, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("LinearSVC saved → %s", out)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        logger.info("LinearSVC loaded from %s", path)
