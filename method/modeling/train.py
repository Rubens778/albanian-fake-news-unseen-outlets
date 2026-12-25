# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Training pipeline using pre-computed feature CSVs from datasets_v4.

Usage:
    python -m modeling.train --data-dir data/datasets_v5
    python -m modeling.train --data-dir data/datasets_v5 --skip-cv
    python -m modeling.train --data-dir data/datasets_v5 --no-tfidf
    python -m modeling.train --data-dir data/datasets_v5 --tfidf-features 50000
"""
import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent.parent))

from modeling.models import (
    LGBMModel, LRModel, RFModel, SVCModel,
    SoftVotingEnsemble, StackingEnsemble, build_oof_probs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"

RANDOM_STATE = 42
TFIDF_FEATURES_DEFAULT = 50000

META_COLS = {"label", "source", "odate", "content", "title", "country", "pub_date"}

# Features dropped from model input:
#   - source fingerprints (η²-source >> η²-class)
#   - statistically non-significant (Mann-Whitney p > 0.05)
#   - zero LGBM importance
#   - highly correlated redundant pairs (keep higher effect-size member)
#   - near-zero variance
DROP_FEATURES = {
    # legacy exclusions
    "src_is_kosovo", "temp_pub_year", "temp_pub_month", "temp_recency",
    "temp_days_since_pub", "temp_has_date", "emo_sentiment_ratio",
    "emo_title_sentiment", "cred_manipulation_score",
    # source fingerprints — η²-source ≈ 1.0 or raw counts dominated by source size
    "cred_sig_has_author",          # η²-source=1.0, encodes source identity not content
    "lex_char_count",               # raw count, 399× more source-variant than class-variant
    "lex_num_sentences",            # raw count, correlated with lex_char_count (r=0.885)
    # correlated pairs — keep higher Cohen-d member
    "read_avg_syllables",           # r=0.882 with lex_long_word_ratio; Cohen-d 0.09 vs 0.17
    "cred_sig_source_attribution",  # r=0.935 with cred_sig_citation_links; both ns
    "cred_sig_citation_links",      # ns p=0.38
    # zero LGBM importance + statistically ns
    "cred_sig_clickbait",
    "cb_title_label",
    "cb_body_cb_density",           # near-zero variance in both classes
    "evt_high_conflict",
    # statistically non-significant (Mann-Whitney p > 0.05)
    "disc_attribution_density",
    "emo_title_body_agree",
    "cb_title_cb_word_count",
    "evt_conflict_score",
    "emo_polarity_score",
    "emo_title_negative",
    "disc_first_sent_len",
    "emo_anxiety_density",
}


# ── source-mean centering ──────────────────────────────────────────────────────

class SourceMeanCenterer:
    """
    Subtract per-source feature mean from each article (training sources).
    Fallback chain for unseen sources: per-country mean → global mean.
    Forces models to learn within-source deviations rather than absolute values.
    """

    def fit(self, X: np.ndarray, sources, countries=None) -> "SourceMeanCenterer":
        self.global_mean_ = np.nanmean(X, axis=0)
        self.source_means_: dict = {}
        self.country_means_: dict = {}
        src_arr = np.array(sources)
        for src in np.unique(src_arr):
            mask = src_arr == src
            self.source_means_[src] = np.nanmean(X[mask], axis=0)
        if countries is not None:
            cty_arr = np.array(countries)
            for cty in np.unique(cty_arr):
                mask = cty_arr == cty
                self.country_means_[cty] = np.nanmean(X[mask], axis=0)
        return self

    def transform(self, X: np.ndarray, sources=None, countries=None) -> np.ndarray:
        X_out = X.astype(np.float64).copy()
        if sources is not None:
            cty_iter = countries if countries is not None else [None] * len(sources)
            for i, (src, cty) in enumerate(zip(sources, cty_iter)):
                if src in self.source_means_:
                    X_out[i] -= self.source_means_[src]
                elif cty is not None and cty in self.country_means_:
                    X_out[i] -= self.country_means_[cty]
                else:
                    X_out[i] -= self.global_mean_
        else:
            X_out -= self.global_mean_
        return X_out.astype(np.float32)

    def fit_transform(self, X: np.ndarray, sources, countries=None) -> np.ndarray:
        return self.fit(X, sources, countries).transform(X, sources, countries)


# ── data loading ───────────────────────────────────────────────────────────────

def load_feature_splits(data_dir: str):
    d = Path(data_dir)
    train_df = pd.read_csv(d / "features_train.csv", encoding="utf-8-sig", low_memory=False)
    val_df   = pd.read_csv(d / "features_val.csv",   encoding="utf-8-sig", low_memory=False)
    test_df  = pd.read_csv(d / "features_test.csv",  encoding="utf-8-sig", low_memory=False)
    for df in (train_df, val_df, test_df):
        df["label"] = df["label"].astype(int)
    return train_df, val_df, test_df


def load_text_splits(data_dir: str):
    d = Path(data_dir)
    def _texts(fname):
        df = pd.read_csv(d / fname, encoding="utf-8-sig", low_memory=False)
        return (df["title"].fillna("") + " " + df["content"].fillna("")).tolist()
    return _texts("transformer_train.csv"), _texts("transformer_val.csv"), _texts("transformer_test.csv")


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and c not in DROP_FEATURES]


# ── calibration ────────────────────────────────────────────────────────────────

def fit_save_calibrator(name: str, val_probs: np.ndarray, y_val: np.ndarray) -> object:
    """
    Fit calibrator: sigmoid (Platt) for n<100 to avoid overfitting,
    isotonic regression for larger val sets.
    """
    from sklearn.linear_model import LogisticRegression as _LR
    n = len(y_val)
    if n < 100:
        # Platt scaling: 1-feature LR on logit(p1) is more stable for small n
        cal = _LR(C=1.0, solver="lbfgs", max_iter=500)
        cal.fit(val_probs[:, 1:], y_val)
    else:
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(val_probs[:, 1], y_val)
    with open(CHECKPOINTS_DIR / f"calibrator_{name}.pkl", "wb") as f:
        pickle.dump(cal, f)
    return cal


def apply_calibration(name: str, probs: np.ndarray) -> np.ndarray:
    """Apply saved calibrator (isotonic or Platt LR) to a [N,2] probability array."""
    from sklearn.linear_model import LogisticRegression as _LR
    cal_path = CHECKPOINTS_DIR / f"calibrator_{name}.pkl"
    if not cal_path.exists():
        return probs
    with open(cal_path, "rb") as f:
        cal = pickle.load(f)
    if isinstance(cal, _LR):
        p1 = cal.predict_proba(probs[:, 1:])[:, 1].clip(0.0, 1.0)
    else:
        p1 = cal.predict(probs[:, 1]).clip(0.0, 1.0)
    return np.column_stack([1.0 - p1, p1]).astype(np.float32)


# ── threshold optimisation ─────────────────────────────────────────────────────

def optimise_thresholds(all_probs: dict, y_val: np.ndarray) -> dict:
    """Optimise decision threshold on raw val probabilities.

    Thresholds are stored and later applied to raw probs in evaluate.py,
    so calibration is intentionally NOT applied here (would create a scale mismatch).
    Calibrators are saved separately and used only for Brier score / ECE reporting.
    """
    from sklearn.metrics import f1_score as _f1
    thresholds = np.arange(0.05, 0.96, 0.01)
    best = {}
    for name, probs in all_probs.items():
        if not isinstance(probs, np.ndarray):
            continue
        best_t, best_f = 0.5, -1.0
        for t in thresholds:
            f = _f1(y_val, (probs[:, 1] >= t).astype(int), pos_label=1, zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        best[name] = {"threshold": float(best_t), "val_f1_fake": float(best_f)}
        logger.info("%-16s  threshold=%.2f  val_F1-fake=%.4f", name, best_t, best_f)
    with open(CHECKPOINTS_DIR / "best_thresholds.json", "w") as f:
        json.dump(best, f, indent=2)
    return best


# ── Optuna hyperparameter search ───────────────────────────────────────────────

def tune_hyperparams(X_tr: np.ndarray, y_tr: np.ndarray, n_trials: int = 30) -> dict:
    """
    Use Optuna to find better LGBM and RF hyperparameters via 5-fold CV.
    Returns dict with 'lgbm' and 'rf' sub-dicts of best params.
    """
    import optuna
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def _lgbm_objective(trial):
        import lightgbm as lgb_lib
        params = {
            "objective": "binary",
            "num_leaves":         trial.suggest_int("num_leaves", 15, 127),
            "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "n_estimators":       trial.suggest_int("n_estimators", 100, 500),
            "min_child_samples":  trial.suggest_int("min_child_samples", 10, 80),
            "subsample":          trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":          trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda":         trial.suggest_float("reg_lambda", 0.0, 1.0),
            "class_weight": "balanced", "random_state": RANDOM_STATE,
            "n_jobs": -1, "verbose": -1,
        }
        model = lgb_lib.LGBMClassifier(**params)
        scores = cross_val_score(model, X_tr, y_tr, cv=skf,
                                 scoring="roc_auc", n_jobs=1)
        return scores.mean()

    def _rf_objective(trial):
        from sklearn.ensemble import RandomForestClassifier as RFC
        params = {
            "n_estimators":       trial.suggest_int("n_estimators", 100, 400),
            "max_depth":          trial.suggest_int("max_depth", 5, 25),
            "min_samples_leaf":   trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features":       trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1,
        }
        model = RFC(**params)
        scores = cross_val_score(model, X_tr, y_tr, cv=skf,
                                 scoring="roc_auc", n_jobs=1)
        return scores.mean()

    logger.info("Optuna: tuning LGBM (%d trials) …", n_trials)
    lgbm_study = optuna.create_study(direction="maximize")
    lgbm_study.optimize(_lgbm_objective, n_trials=n_trials, show_progress_bar=False)
    best_lgbm = lgbm_study.best_params
    logger.info("LGBM best params: %s  (AUC=%.4f)", best_lgbm, lgbm_study.best_value)

    logger.info("Optuna: tuning RF (%d trials) …", n_trials)
    rf_study = optuna.create_study(direction="maximize")
    rf_study.optimize(_rf_objective, n_trials=n_trials, show_progress_bar=False)
    best_rf = rf_study.best_params
    logger.info("RF best params: %s  (AUC=%.4f)", best_rf, rf_study.best_value)

    return {"lgbm": best_lgbm, "rf": best_rf}


# ── main training ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",       default="data/datasets_v5")
    parser.add_argument("--skip-cv",        action="store_true")
    parser.add_argument("--no-tfidf",       action="store_true")
    parser.add_argument("--tfidf-features", type=int, default=TFIDF_FEATURES_DEFAULT)
    parser.add_argument("--tune",           action="store_true",
                        help="Run Optuna hyperparameter search before training")
    parser.add_argument("--tune-trials",    type=int, default=30,
                        help="Number of Optuna trials per model (default: 30)")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading feature splits from %s …", args.data_dir)
    train_df, val_df, test_df = load_feature_splits(args.data_dir)
    feature_cols = get_feature_cols(train_df)
    logger.info("%d train | %d val | %d test | %d features",
                len(train_df), len(val_df), len(test_df), len(feature_cols))

    y_tr = train_df["label"].values
    y_vl = val_df["label"].values
    y_te = test_df["label"].values

    src_tr = train_df["source"].values
    src_vl = val_df["source"].values
    src_te = test_df["source"].values

    cty_tr = train_df["country"].values if "country" in train_df.columns else None
    cty_vl = val_df["country"].values   if "country" in val_df.columns   else None
    cty_te = test_df["country"].values  if "country" in test_df.columns  else None

    X_tr_raw = train_df[feature_cols].values.astype(np.float32)
    X_vl_raw = val_df[feature_cols].values.astype(np.float32)
    X_te_raw = test_df[feature_cols].values.astype(np.float32)

    # Source-mean centering: removes per-source absolute-value bias;
    # unseen sources fall back to per-country mean, then global mean.
    logger.info("Applying source-mean centering …")
    centerer = SourceMeanCenterer()
    X_tr_c = centerer.fit_transform(X_tr_raw, src_tr, cty_tr)
    X_vl_c = centerer.transform(X_vl_raw, src_vl, cty_vl)
    X_te_c = centerer.transform(X_te_raw, src_te, cty_te)
    with open(CHECKPOINTS_DIR / "source_centerer.pkl", "wb") as f:
        pickle.dump(centerer, f)

    # Standard scaling (applied after centering)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_c)
    X_vl = scaler.transform(X_vl_c)
    X_te = scaler.transform(X_te_c)
    with open(CHECKPOINTS_DIR / "feature_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Load text for TF-IDF (SVC) — character n-grams for dialect robustness
    # Also compute 50 LSA components from TF-IDF as dense features for RF/LGBM/LR.
    use_tfidf = not args.no_tfidf
    if use_tfidf:
        logger.info("Loading text splits for TF-IDF (char 3-5grams) …")
        texts_tr, texts_vl, texts_te = load_text_splits(args.data_dir)
        tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            max_features=args.tfidf_features, sublinear_tf=True,
            min_df=3, strip_accents=None,
        )
        X_tr_tfidf = tfidf.fit_transform(texts_tr)
        X_vl_tfidf = tfidf.transform(texts_vl)
        X_te_tfidf = tfidf.transform(texts_te)
        X_tr_svc = hstack([X_tr_tfidf, csr_matrix(X_tr)])
        X_vl_svc = hstack([X_vl_tfidf, csr_matrix(X_vl)])
        X_te_svc = hstack([X_te_tfidf, csr_matrix(X_te)])
        with open(CHECKPOINTS_DIR / "tfidf_vectorizer.pkl", "wb") as f:
            pickle.dump(tfidf, f)
        logger.info("TF-IDF fitted: %d char-ngram features", args.tfidf_features)

        # 50 LSA components → appended to dense feature matrix for RF/LGBM/LR
        # Save handcrafted-only arrays BEFORE LSA so SVC OOF matches main SVC input.
        X_tr_handcrafted = X_tr.copy()
        lsa = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)
        X_tr_lsa = lsa.fit_transform(X_tr_tfidf).astype(np.float32)
        X_vl_lsa = lsa.transform(X_vl_tfidf).astype(np.float32)
        X_te_lsa = lsa.transform(X_te_tfidf).astype(np.float32)
        X_tr = np.hstack([X_tr, X_tr_lsa])
        X_vl = np.hstack([X_vl, X_vl_lsa])
        X_te = np.hstack([X_te, X_te_lsa])
        feature_cols = feature_cols + [f"lsa_{i}" for i in range(50)]
        with open(CHECKPOINTS_DIR / "lsa_model.pkl", "wb") as f:
            pickle.dump(lsa, f)
        logger.info("LSA: 50 text components appended to dense feature matrix (%d total)", len(feature_cols))
    else:
        X_tr_svc, X_vl_svc, X_te_svc = X_tr, X_vl, X_te
        X_tr_handcrafted = X_tr

    # ── Optional Optuna hyperparameter search ────────────────────────────────
    tuned_lgbm_params: dict = {}
    tuned_rf_params:   dict = {}
    if args.tune:
        best = tune_hyperparams(X_tr, y_tr, n_trials=args.tune_trials)
        tuned_lgbm_params = best["lgbm"]
        tuned_rf_params   = best["rf"]
        with open(CHECKPOINTS_DIR / "tuned_params.json", "w") as f:
            json.dump(best, f, indent=2)
        logger.info("Tuned params saved → %s/tuned_params.json", CHECKPOINTS_DIR)

    train_preds, val_preds, test_preds = {}, {}, {}

    # ── Logistic Regression (SelectKBest → LR) ───────────────────────────────
    logger.info("Training LR …")
    k_lr = min(20, len(feature_cols))
    lr_pipeline = Pipeline([
        ("select", SelectKBest(f_classif, k=k_lr)),
        ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                      class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    lr_pipeline.fit(X_tr, y_tr)
    with open(CHECKPOINTS_DIR / "lr_pipeline.pkl", "wb") as f:
        pickle.dump(lr_pipeline, f)
    # Wrap in LRModel-compatible interface for downstream code
    class _LRWrap:
        def predict_proba(self, X): return lr_pipeline.predict_proba(X)
        def predict(self, X): return lr_pipeline.predict(X)
    lr = _LRWrap()
    train_preds["lr"] = lr.predict_proba(X_tr)
    val_preds["lr"]   = lr.predict_proba(X_vl)
    test_preds["lr"]  = lr.predict_proba(X_te)
    fit_save_calibrator("lr", val_preds["lr"], y_vl)

    # ── LinearSVC + char TF-IDF ───────────────────────────────────────────────
    logger.info("Training SVC (TF-IDF=%s, char n-grams) …", use_tfidf)
    svc = SVCModel(C=1.0, save_dir=str(CHECKPOINTS_DIR / "svc"))
    svc.fit(X_tr_svc, y_tr)
    svc.save()
    train_preds["svc"] = svc.predict_proba(X_tr_svc)
    val_preds["svc"]   = svc.predict_proba(X_vl_svc)
    test_preds["svc"]  = svc.predict_proba(X_te_svc)
    fit_save_calibrator("svc", val_preds["svc"], y_vl)

    # ── LightGBM ──────────────────────────────────────────────────────────────
    logger.info("Training LightGBM …")
    lgbm = LGBMModel(params=tuned_lgbm_params or None,
                     save_dir=str(CHECKPOINTS_DIR / "lgbm"))
    lgbm.fit(X_tr, y_tr, X_val=X_vl, y_val=y_vl)
    lgbm.save()
    train_preds["lgbm"] = lgbm.predict_proba(X_tr)
    val_preds["lgbm"]   = lgbm.predict_proba(X_vl)
    test_preds["lgbm"]  = lgbm.predict_proba(X_te)
    fit_save_calibrator("lgbm", val_preds["lgbm"], y_vl)

    # ── Random Forest ─────────────────────────────────────────────────────────
    logger.info("Training Random Forest …")
    _rf_kw = {"n_estimators": 300, "max_depth": 15}
    _valid_rf = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
    _rf_kw.update({k: v for k, v in tuned_rf_params.items() if k in _valid_rf})
    rf = RFModel(**_rf_kw, save_dir=str(CHECKPOINTS_DIR / "rf"))
    rf.fit(X_tr, y_tr)
    rf.save()
    train_preds["rf"] = rf.predict_proba(X_tr)
    val_preds["rf"]   = rf.predict_proba(X_vl)
    test_preds["rf"]  = rf.predict_proba(X_te)
    fit_save_calibrator("rf", val_preds["rf"], y_vl)

    # ── LR + Polynomial Features (SelectKBest first to limit feature explosion) ─
    logger.info("Training LR + Poly …")
    lr_poly = Pipeline([
        ("select", SelectKBest(f_classif, k=min(15, len(feature_cols)))),
        ("poly",   PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                      class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    lr_poly.fit(X_tr, y_tr)
    with open(CHECKPOINTS_DIR / "lr_poly_model.pkl", "wb") as f:
        pickle.dump(lr_poly, f)
    train_preds["lr_poly"] = lr_poly.predict_proba(X_tr)
    val_preds["lr_poly"]   = lr_poly.predict_proba(X_vl)
    test_preds["lr_poly"]  = lr_poly.predict_proba(X_te)
    fit_save_calibrator("lr_poly", val_preds["lr_poly"], y_vl)

    # ── OOF predictions for stacking ─────────────────────────────────────────
    logger.info("Building OOF probs for stacking …")
    # LR OOF uses same SelectKBest(20) pipeline for consistency
    lr_oof_model   = Pipeline([
        ("select", SelectKBest(f_classif, k=min(20, len(feature_cols)))),
        ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                      class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    lgbm_oof_model = lgbm.model
    rf_oof_model   = rf.model

    # Source-aware OOF: GroupKFold by source prevents source leakage in meta-features
    oof_lr   = build_oof_probs(lr_oof_model,   X_tr, y_tr, groups=src_tr)
    oof_lgbm = build_oof_probs(lgbm_oof_model, X_tr, y_tr, groups=src_tr)
    oof_rf   = build_oof_probs(rf_oof_model,   X_tr, y_tr, groups=src_tr)

    # Proper SVC OOF — per-fold TF-IDF refit + source-aware fold splits
    logger.info("Building OOF probs for SVC (per-fold TF-IDF, source-aware splits) …")
    oof_svc = np.zeros((len(X_tr), 2))
    n_src_tr = len(set(src_tr))
    n_svc_folds = min(5, n_src_tr)
    gkf_svc = GroupKFold(n_splits=n_svc_folds)
    for fold_idx, (fold_tr, fold_te) in enumerate(gkf_svc.split(X_tr, y_tr, groups=src_tr), 1):
        logger.info("  SVC OOF fold %d/%d …", fold_idx, n_svc_folds)
        if use_tfidf:
            fold_tfidf = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5),
                max_features=args.tfidf_features, sublinear_tf=True,
                min_df=3, strip_accents=None,
            )
            Xf_tr_tfidf = fold_tfidf.fit_transform([texts_tr[i] for i in fold_tr])
            Xf_te_tfidf = fold_tfidf.transform([texts_tr[i] for i in fold_te])
            # Use handcrafted-only features (not LSA-augmented) to match main SVC
            Xf_tr_svc = hstack([Xf_tr_tfidf, csr_matrix(X_tr_handcrafted[fold_tr])])
            Xf_te_svc = hstack([Xf_te_tfidf, csr_matrix(X_tr_handcrafted[fold_te])])
        else:
            Xf_tr_svc = X_tr_handcrafted[fold_tr]
            Xf_te_svc = X_tr_handcrafted[fold_te]
        fold_svc = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, class_weight="balanced",
                      random_state=RANDOM_STATE),
            cv=3, method="sigmoid",
        )
        fold_svc.fit(Xf_tr_svc, y_tr[fold_tr])
        oof_svc[fold_te] = fold_svc.predict_proba(Xf_te_svc)

    # LR_POLY OOF — also source-aware
    logger.info("Building OOF probs for LR+Poly (source-aware splits) …")
    oof_lr_poly = np.zeros((len(X_tr), 2))
    gkf_poly = GroupKFold(n_splits=min(5, n_src_tr))
    for fold_tr, fold_te in gkf_poly.split(X_tr, y_tr, groups=src_tr):
        fold_pipe = Pipeline([
            ("select", SelectKBest(f_classif, k=min(15, len(feature_cols)))),
            ("poly",   PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                          class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        fold_pipe.fit(X_tr[fold_tr], y_tr[fold_tr])
        oof_lr_poly[fold_te] = fold_pipe.predict_proba(X_tr[fold_te])

    oof_arrays  = [oof_lr, oof_svc, oof_lgbm, oof_rf, oof_lr_poly]
    val_arrays  = [val_preds[k]  for k in ("lr", "svc", "lgbm", "rf", "lr_poly")]
    test_arrays = [test_preds[k] for k in ("lr", "svc", "lgbm", "rf", "lr_poly")]

    # ── Soft Voting ───────────────────────────────────────────────────────────
    logger.info("Training Soft Voting ensemble …")
    soft = SoftVotingEnsemble()
    soft.fit(val_arrays, y_vl)
    val_preds["soft_voting"]  = soft.predict_proba(val_arrays)
    test_preds["soft_voting"] = soft.predict_proba(test_arrays)
    fit_save_calibrator("soft_voting", val_preds["soft_voting"], y_vl)

    # ── Stacking ──────────────────────────────────────────────────────────────
    logger.info("Training Stacking ensemble …")
    stacking = StackingEnsemble(use_mlp=True, save_dir=str(CHECKPOINTS_DIR / "ensemble"))
    stacking.fit_from_probs(oof_arrays, y_tr,
                            val_prob_arrays=val_arrays, y_val=y_vl)
    stacking.save()
    val_preds["stacking"]  = stacking.predict_proba(val_arrays)
    test_preds["stacking"] = stacking.predict_proba(test_arrays)
    fit_save_calibrator("stacking", val_preds["stacking"], y_vl)

    # ── Optimise thresholds ───────────────────────────────────────────────────
    logger.info("Optimising thresholds on val set …")
    optimise_thresholds(val_preds, y_vl)

    # ── Save predictions and labels ───────────────────────────────────────────
    with open(CHECKPOINTS_DIR / "train_predictions.pkl", "wb") as f:
        pickle.dump(train_preds, f)
    with open(CHECKPOINTS_DIR / "val_predictions.pkl", "wb") as f:
        pickle.dump(val_preds, f)
    with open(CHECKPOINTS_DIR / "test_predictions.pkl", "wb") as f:
        pickle.dump(test_preds, f)
    np.save(str(CHECKPOINTS_DIR / "y_train.npy"), y_tr)
    np.save(str(CHECKPOINTS_DIR / "y_val.npy"),   y_vl)
    np.save(str(CHECKPOINTS_DIR / "y_test.npy"),  y_te)

    logger.info("All models trained. Run `python -m modeling.evaluate` for full metrics.")
    print(f"\nCheckpoints saved to: {CHECKPOINTS_DIR}")


if __name__ == "__main__":
    main()
