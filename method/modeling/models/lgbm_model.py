# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
LightGBM classifier for Albanian fake-news detection.
"""
import logging
import pickle
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "objective": "binary",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "max_depth": -1,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_child_samples": 50,
    "reg_alpha": 0.3,
    "reg_lambda": 0.3,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


class LGBMModel:
    def __init__(self, params: Optional[dict] = None, save_dir: Optional[str] = None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/lgbm")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model = lgb.LGBMClassifier(**self.params)

    # ── public interface ──────────────────────────────────────────────────────

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "LGBMModel":
        logger.info("Training LightGBM on %s …", getattr(X_train, "shape", "unknown"))
        self.model.fit(X_train, y_train, callbacks=[lgb.log_evaluation(100)])
        logger.info("LightGBM training complete (%d trees)", self.model.n_estimators)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def cross_val(self, X, y, cv: int = 5) -> dict:
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        f1 = cross_val_score(self.model, X, y, cv=skf, scoring="f1_weighted", n_jobs=1)
        auc = cross_val_score(self.model, X, y, cv=skf, scoring="roc_auc", n_jobs=1)
        result = {
            "f1_weighted_mean": float(f1.mean()),
            "f1_weighted_std": float(f1.std()),
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_std": float(auc.std()),
        }
        logger.info("LightGBM CV: %s", result)
        return result

    def feature_importance(self, feature_names: Optional[list] = None) -> dict:
        imp = self.model.feature_importances_
        names = feature_names if feature_names else [f"f{i}" for i in range(len(imp))]
        return dict(sorted(zip(names, imp.tolist()), key=lambda x: x[1], reverse=True))

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "lgbm_model.pkl"
        with open(out, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("LightGBM saved → %s", out)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        logger.info("LightGBM loaded from %s", path)
