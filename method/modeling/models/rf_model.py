# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Random Forest baseline for Albanian fake-news detection."""
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class RFModel:
    def __init__(
        self,
        n_estimators: int = 500,
        max_features: str = "sqrt",
        min_samples_leaf: int = 1,
        max_depth: Optional[int] = None,
        class_weight: str = "balanced",
        save_dir: Optional[str] = None,
    ):
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/rf")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )

    def fit(self, X, y) -> "RFModel":
        logger.info("Training Random Forest on %s …", X.shape)
        self.model.fit(X, y)
        logger.info("Random Forest training complete")
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "rf_model.pkl"
        with open(out, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("Random Forest saved → %s", out)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        logger.info("Random Forest loaded from %s", path)
