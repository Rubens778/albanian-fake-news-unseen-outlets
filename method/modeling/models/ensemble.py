# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Ensemble models:
1. SoftVotingEnsemble  – weighted probability averaging
2. StackingEnsemble    – meta-learner trained on proper OOF predictions
"""
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)


class SoftVotingEnsemble:
    """
    Averages probabilities from multiple base models.
    Weights are optimised on the validation set when fit() is called.
    """

    def __init__(self, weights: Optional[list[float]] = None):
        self.weights = weights
        self.optimised_weights: Optional[np.ndarray] = None

    def fit(self, val_prob_arrays: list[np.ndarray], y_val: np.ndarray) -> "SoftVotingEnsemble":
        """Optimise per-model weights on val set to maximise macro-F1 (Nelder-Mead)."""
        from scipy.optimize import minimize
        from sklearn.metrics import f1_score
        n = len(val_prob_arrays)

        def _neg_f1(w):
            w = np.abs(w)
            s = w.sum()
            w = w / s if s > 0 else np.ones(n) / n
            combined = sum(w[i] * val_prob_arrays[i] for i in range(n))
            preds = combined.argmax(axis=1)
            return -f1_score(y_val, preds, average="macro", zero_division=0)

        result = minimize(
            _neg_f1, np.ones(n) / n, method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6},
        )
        w = np.abs(result.x)
        self.optimised_weights = w / w.sum()
        logger.info(
            "SoftVoting weights: %s  (val macro-F1=%.4f)",
            [round(float(v), 4) for v in self.optimised_weights], -result.fun,
        )
        return self

    def predict_proba(self, prob_arrays: list[np.ndarray]) -> np.ndarray:
        w = self.optimised_weights if self.optimised_weights is not None else (
            np.array(self.weights, dtype=float) / sum(self.weights) if self.weights else None
        )
        if w is not None:
            stacked = np.stack(prob_arrays, axis=0)
            return (stacked * w[:, None, None]).sum(axis=0)
        return np.mean(np.stack(prob_arrays, axis=0), axis=0)

    def predict(self, prob_arrays: list[np.ndarray]) -> np.ndarray:
        return self.predict_proba(prob_arrays).argmax(axis=1)


class StackingEnsemble:
    """
    Two meta-learners: Logistic Regression and a small MLP.
    Meta-features are the P(fake) columns from each base model.
    Training uses proper OOF predictions on the training set.
    """

    def __init__(
        self,
        use_mlp: bool = True,
        meta_learner_C: float = 1.0,
        save_dir: Optional[str] = None,
    ):
        self.use_mlp = use_mlp
        self.save_dir = Path(save_dir) if save_dir else Path("modeling/checkpoints/ensemble")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.lr_meta = LogisticRegression(
            C=meta_learner_C, max_iter=1000, solver="lbfgs",
            random_state=42, class_weight="balanced",
        )
        self.mlp_meta = MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu",
            max_iter=500, random_state=42, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=15,
        ) if use_mlp else None
        self._active = "lr"  # set after fit based on val performance

    def fit_from_probs(self, prob_arrays: list[np.ndarray], y: np.ndarray,
                       val_prob_arrays: Optional[list[np.ndarray]] = None,
                       y_val: Optional[np.ndarray] = None) -> "StackingEnsemble":
        """
        prob_arrays : list of (n_train, n_classes) OOF predictions on TRAIN set.
        y           : training ground truth.
        val_prob_arrays / y_val : if provided, used to select LR vs MLP meta-learner.
                                  Without these, always defaults to LR (safer).
        """
        from sklearn.metrics import f1_score
        meta_X = np.hstack([p[:, 1:] for p in prob_arrays])
        logger.info("Stacking meta-features shape: %s", meta_X.shape)

        self.lr_meta.fit(meta_X, y)

        if self.mlp_meta is not None:
            self.mlp_meta.fit(meta_X, y)
            # Select meta-learner on VAL probabilities to avoid choosing the over-fitter
            if val_prob_arrays is not None and y_val is not None:
                val_meta_X = np.hstack([p[:, 1:] for p in val_prob_arrays])
                lr_val_f1  = f1_score(y_val, (self.lr_meta.predict_proba(val_meta_X)[:, 1] >= 0.5).astype(int),
                                      pos_label=1, zero_division=0)
                mlp_val_f1 = f1_score(y_val, (self.mlp_meta.predict_proba(val_meta_X)[:, 1] >= 0.5).astype(int),
                                      pos_label=1, zero_division=0)
                self._active = "mlp" if mlp_val_f1 > lr_val_f1 else "lr"
                logger.info("Stacking selection on val: LR-F1=%.4f  MLP-F1=%.4f → using %s",
                            lr_val_f1, mlp_val_f1, self._active)
            else:
                self._active = "lr"
                logger.info("No val probs provided — defaulting to LR meta-learner")
        logger.info("Active stacking meta-learner: %s", self._active)
        return self

    def predict_proba(self, prob_arrays: list[np.ndarray]) -> np.ndarray:
        meta_X = np.hstack([p[:, 1:] for p in prob_arrays])
        meta = self.mlp_meta if (self._active == "mlp" and self.mlp_meta is not None) else self.lr_meta
        return meta.predict_proba(meta_X)

    def predict(self, prob_arrays: list[np.ndarray]) -> np.ndarray:
        return self.predict_proba(prob_arrays).argmax(axis=1)

    def save(self, path: Optional[str] = None) -> None:
        out = Path(path) if path else self.save_dir / "stacking_meta.pkl"
        with open(out, "wb") as f:
            pickle.dump({"lr": self.lr_meta, "mlp": self.mlp_meta, "active": self._active}, f)
        logger.info("Stacking ensemble saved → %s", out)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "lr" in data:
            self.lr_meta  = data["lr"]
            self.mlp_meta = data.get("mlp")
            self._active  = data.get("active", "lr")
        else:
            self.lr_meta = data  # backward compat


def build_oof_probs(model, X, y: np.ndarray, cv: int = 5,
                    groups: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Generate out-of-fold probability predictions for stacking.
    model must implement fit(X, y) and predict_proba(X).

    groups : if provided (e.g. source IDs), uses GroupKFold so no source spans
             both fold-train and fold-test — prevents source leakage in meta-features.
    Returns (n_samples, n_classes) array of OOF probs.
    """
    if groups is not None:
        n_unique = len(set(groups))
        k = min(cv, n_unique)
        splitter = GroupKFold(n_splits=k)
        splits = splitter.split(X, y, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        splits = splitter.split(X, y)

    oof_probs = np.zeros((len(y), 2))
    for fold, (tr_idx, vl_idx) in enumerate(splits, 1):
        X_tr = X.tocsr()[tr_idx] if hasattr(X, "tocsr") else X[tr_idx]
        X_vl = X.tocsr()[vl_idx] if hasattr(X, "tocsr") else X[vl_idx]
        model.fit(X_tr, y[tr_idx])
        oof_probs[vl_idx] = model.predict_proba(X_vl)
        logger.debug("OOF fold %d complete", fold)
    return oof_probs
