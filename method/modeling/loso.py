# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Leave-One-Source-Out (LOSO) cross-validation.

Models compared:
  - lr      : Logistic Regression on handcrafted features
  - lgbm    : LightGBM on handcrafted features
  - rf      : Random Forest on handcrafted features
  - lr_poly : LR + SelectKBest(15) + PolynomialFeatures on handcrafted features
  - svc     : CalibratedLinearSVC on char TF-IDF (3-5grams) + handcrafted features

Pools the full corpus (loso_full.csv) and holds out one news source at a time.
Per-source AUC is undefined (every source is one class), so we report pooled
OOF AUC and per-source accuracy.

Usage:
    python -m modeling.loso --data-dir data/datasets_v4
    python -m modeling.loso --data-dir data/datasets_v4 --country albania
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent.parent / "reports"

RANDOM_STATE     = 42
MIN_TEST_SAMPLES = 20
TFIDF_FEATURES   = 50000

META_COLS = {"label", "source", "odate", "content", "title", "country", "pub_date"}
DROP_FEATURES = {
    "src_is_kosovo", "temp_pub_year", "temp_pub_month", "temp_recency",
    "temp_days_since_pub", "temp_has_date", "emo_sentiment_ratio",
    "emo_title_sentiment", "cred_manipulation_score",
    "cred_sig_has_author",
    "lex_char_count", "lex_num_sentences",
    "read_avg_syllables",
    "cred_sig_source_attribution", "cred_sig_citation_links",
    "cred_sig_clickbait", "cb_title_label", "cb_body_cb_density",
    "evt_high_conflict",
    "disc_attribution_density", "emo_title_body_agree", "cb_title_cb_word_count",
    "evt_conflict_score", "emo_polarity_score", "emo_title_negative",
    "disc_first_sent_len", "emo_anxiety_density",
}

ALL_MODEL_NAMES = ["lr", "lgbm", "rf", "lr_poly", "svc"]


# ── model factories ────────────────────────────────────────────────────────────

def _make_lr():
    return LogisticRegression(
        C=0.1, solver="saga", max_iter=3000,
        class_weight="balanced", random_state=RANDOM_STATE,
    )


def _make_lgbm():
    return lgb.LGBMClassifier(
        objective="binary", num_leaves=63, learning_rate=0.05,
        n_estimators=300, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, min_child_samples=50,
        reg_alpha=0.3, reg_lambda=0.3,
        class_weight="balanced", random_state=RANDOM_STATE,
        n_jobs=-1, verbose=-1,
    )


def _make_rf():
    return RandomForestClassifier(
        n_estimators=300, max_depth=15, max_features="sqrt",
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )


def _make_lr_poly(n_features: int):
    k = min(15, n_features)
    return Pipeline([
        ("select", SelectKBest(f_classif, k=k)),
        ("poly",   PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(C=0.1, solver="saga", max_iter=3000,
                                      class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def _make_svc():
    return CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
        cv=3, method="isotonic",
    )


# ── source-mean centering (same logic as train.py) ─────────────────────────────

def _center_by_source(X_tr: np.ndarray, X_te: np.ndarray,
                      src_tr, src_te,
                      cty_tr=None, cty_te=None) -> tuple[np.ndarray, np.ndarray]:
    """Subtract per-source mean (train); fallback: per-country mean → global mean."""
    global_mean = np.nanmean(X_tr, axis=0)
    src_means: dict = {}
    for src in np.unique(src_tr):
        mask = np.array(src_tr) == src
        src_means[src] = np.nanmean(X_tr[mask], axis=0)

    cty_means: dict = {}
    if cty_tr is not None:
        for cty in np.unique(cty_tr):
            mask = np.array(cty_tr) == cty
            cty_means[cty] = np.nanmean(X_tr[mask], axis=0)

    X_tr_c = X_tr.astype(np.float64).copy()
    for i, src in enumerate(src_tr):
        X_tr_c[i] -= src_means.get(src, global_mean)

    X_te_c = X_te.astype(np.float64).copy()
    cty_te_iter = cty_te if cty_te is not None else [None] * len(src_te)
    for i, (src, cty) in enumerate(zip(src_te, cty_te_iter)):
        if src in src_means:
            X_te_c[i] -= src_means[src]
        elif cty is not None and cty in cty_means:
            X_te_c[i] -= cty_means[cty]
        else:
            X_te_c[i] -= global_mean

    return X_tr_c.astype(np.float32), X_te_c.astype(np.float32)


# ── data loading ───────────────────────────────────────────────────────────────

def load_all_features(data_dir: str):
    d = Path(data_dir)
    loso_path = d / "loso_full.csv"
    if loso_path.exists():
        all_df = pd.read_csv(loso_path, encoding="utf-8-sig", low_memory=False)
        all_df["label"] = all_df["label"].astype(int)
    else:
        logger.warning(
            "loso_full.csv not found in %s; falling back to features_*.csv "
            "(train split is undersampled — LOSO results will be approximate).", d,
        )
        parts = []
        for split in ("train", "val", "test"):
            df = pd.read_csv(d / f"features_{split}.csv", encoding="utf-8-sig", low_memory=False)
            df["label"] = df["label"].astype(int)
            parts.append(df)
        all_df = pd.concat(parts, ignore_index=True)

    feature_cols = [c for c in all_df.columns
                    if c not in META_COLS and c not in DROP_FEATURES]
    logger.info("Pooled dataset: %d articles | %d features | %d unique sources",
                len(all_df), len(feature_cols), all_df["source"].nunique())
    return all_df, feature_cols


# ── main LOSO loop ─────────────────────────────────────────────────────────────

def run_loso(data_dir: str, country: str = None, models: list = None,
             min_source_size: int = 20) -> dict:
    active_models = models if models else ALL_MODEL_NAMES
    all_df, feature_cols = load_all_features(data_dir)
    if country:
        all_df = all_df[all_df["country"].str.lower() == country.lower()].reset_index(drop=True)
        logger.info("Filtered to country='%s': %d articles | %d unique sources",
                    country, len(all_df), all_df["source"].nunique())

    # Exclude tiny sources — their single-class holdout is too noisy to inform evaluation
    src_sizes = all_df.groupby("source").size()
    small_sources = set(src_sizes[src_sizes < min_source_size].index)
    if small_sources:
        logger.info("Excluding %d sources with n < %d: %s",
                    len(small_sources), min_source_size, sorted(small_sources))
        all_df = all_df[~all_df["source"].isin(small_sources)].reset_index(drop=True)

    X         = all_df[feature_cols].values.astype(np.float32)
    y         = all_df["label"].values
    sources   = all_df["source"].values
    countries = all_df["country"].values if "country" in all_df.columns else None

    has_text = "content" in all_df.columns and "svc" in active_models
    if has_text:
        texts = (all_df["title"].fillna("") + " " + all_df["content"].fillna("")).tolist()
        logger.info("TF-IDF enabled for SVC: %d char-ngram (3-5) features per fold",
                    TFIDF_FEATURES)

    n         = len(X)
    oof_probs = {m: np.full(n, np.nan) for m in active_models}

    logo           = LeaveOneGroupOut()
    source_results = {}
    total_folds    = all_df["source"].nunique()

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, sources), 1):
        test_source = sources[test_idx[0]]
        n_test      = len(test_idx)
        true_label  = int(y[test_idx[0]])

        logger.info("[%d/%d] Source: %-30s  n=%-4d  label=%s",
                    fold_idx, total_folds, test_source, n_test,
                    "Fake" if true_label == 1 else "Real")

        X_tr_raw, X_te_raw = X[train_idx], X[test_idx]
        y_tr, y_te         = y[train_idx], y[test_idx]
        src_tr             = sources[train_idx]
        src_te             = sources[test_idx]
        cty_tr             = countries[train_idx] if countries is not None else None
        cty_te             = countries[test_idx]  if countries is not None else None

        # Source-mean centering per fold; unseen source → country mean → global mean
        X_tr_c, X_te_c = _center_by_source(X_tr_raw, X_te_raw, src_tr, src_te,
                                            cty_tr, cty_te)

        # StandardScaler per fold
        scaler   = StandardScaler()
        X_tr_s   = scaler.fit_transform(X_tr_c)
        X_te_s   = scaler.transform(X_te_c)

        fold_results = {}

        # ── LR ──────────────────────────────────────────────────────────────
        if "lr" in active_models:
            lr = _make_lr()
            lr.fit(X_tr_s, y_tr)
            p_lr   = lr.predict_proba(X_te_s)[:, 1]
            pd_lr  = (p_lr >= 0.5).astype(int)
            oof_probs["lr"][test_idx] = p_lr
            fold_results["lr"] = {
                "acc": float((pd_lr == y_te).mean()),
                "f1_fake": float(f1_score(y_te, pd_lr, pos_label=1, zero_division=0)),
            }
            logger.info("         LR       acc=%.3f  f1_fake=%.3f",
                        fold_results["lr"]["acc"], fold_results["lr"]["f1_fake"])

        # ── LGBM ────────────────────────────────────────────────────────────
        if "lgbm" in active_models:
            lgbm_m = _make_lgbm()
            lgbm_m.fit(X_tr_s, y_tr)
            p_lgbm  = lgbm_m.predict_proba(X_te_s)[:, 1]
            pd_lgbm = (p_lgbm >= 0.5).astype(int)
            oof_probs["lgbm"][test_idx] = p_lgbm
            fold_results["lgbm"] = {
                "acc": float((pd_lgbm == y_te).mean()),
                "f1_fake": float(f1_score(y_te, pd_lgbm, pos_label=1, zero_division=0)),
            }
            logger.info("         LGBM     acc=%.3f  f1_fake=%.3f",
                        fold_results["lgbm"]["acc"], fold_results["lgbm"]["f1_fake"])

        # ── RF ──────────────────────────────────────────────────────────────
        if "rf" in active_models:
            rf = _make_rf()
            rf.fit(X_tr_s, y_tr)
            p_rf   = rf.predict_proba(X_te_s)[:, 1]
            pd_rf  = (p_rf >= 0.5).astype(int)
            oof_probs["rf"][test_idx] = p_rf
            fold_results["rf"] = {
                "acc": float((pd_rf == y_te).mean()),
                "f1_fake": float(f1_score(y_te, pd_rf, pos_label=1, zero_division=0)),
            }
            logger.info("         RF       acc=%.3f  f1_fake=%.3f",
                        fold_results["rf"]["acc"], fold_results["rf"]["f1_fake"])

        # ── LR_POLY ─────────────────────────────────────────────────────────
        if "lr_poly" in active_models:
            lr_poly = _make_lr_poly(len(feature_cols))
            lr_poly.fit(X_tr_s, y_tr)
            p_poly  = lr_poly.predict_proba(X_te_s)[:, 1]
            pd_poly = (p_poly >= 0.5).astype(int)
            oof_probs["lr_poly"][test_idx] = p_poly
            fold_results["lr_poly"] = {
                "acc": float((pd_poly == y_te).mean()),
                "f1_fake": float(f1_score(y_te, pd_poly, pos_label=1, zero_division=0)),
            }
            logger.info("         LR_POLY  acc=%.3f  f1_fake=%.3f",
                        fold_results["lr_poly"]["acc"], fold_results["lr_poly"]["f1_fake"])

        # ── SVC (char TF-IDF + handcrafted) ─────────────────────────────────
        if "svc" in active_models:
            if has_text:
                tfidf = TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5),
                    max_features=TFIDF_FEATURES, sublinear_tf=True,
                    min_df=3, strip_accents=None,
                )
                tr_texts = [texts[i] for i in train_idx]
                te_texts = [texts[i] for i in test_idx]
                X_tr_tfidf = tfidf.fit_transform(tr_texts)
                X_te_tfidf = tfidf.transform(te_texts)
                X_tr_svc   = hstack([X_tr_tfidf, csr_matrix(X_tr_s)])
                X_te_svc   = hstack([X_te_tfidf, csr_matrix(X_te_s)])
            else:
                X_tr_svc, X_te_svc = X_tr_s, X_te_s

            svc = _make_svc()
            svc.fit(X_tr_svc, y_tr)
            p_svc  = svc.predict_proba(X_te_svc)[:, 1]
            pd_svc = (p_svc >= 0.5).astype(int)
            oof_probs["svc"][test_idx] = p_svc
            fold_results["svc"] = {
                "acc": float((pd_svc == y_te).mean()),
                "f1_fake": float(f1_score(y_te, pd_svc, pos_label=1, zero_division=0)),
            }
            logger.info("         SVC      acc=%.3f  f1_fake=%.3f",
                        fold_results["svc"]["acc"], fold_results["svc"]["f1_fake"])

        if n_test >= MIN_TEST_SAMPLES:
            source_results[test_source] = {
                "n": n_test,
                "true_label": true_label,
                **fold_results,
            }

    # ── Pooled OOF metrics ─────────────────────────────────────────────────────
    pooled = {}
    for name in active_models:
        mask  = ~np.isnan(oof_probs[name])
        auc   = float(roc_auc_score(y[mask], oof_probs[name][mask]))
        preds = (oof_probs[name][mask] >= 0.5).astype(int)
        f1    = float(f1_score(y[mask], preds, pos_label=1, zero_division=0))
        acc   = float(accuracy_score(y[mask], preds))
        pooled[name] = {
            "pooled_auc":      auc,
            "pooled_accuracy": acc,
            "pooled_f1_fake":  f1,
            "n": int(mask.sum()),
        }

    _print_summary(source_results, pooled, active_models)

    output   = {"per_source": source_results, "pooled": pooled}
    fname    = f"loso_results{'_' + country.lower() if country else ''}.json"
    out_path = REPORTS_DIR / fname
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Results saved → %s", out_path)
    return output


def _print_summary(source_results: dict, pooled: dict, active_models: list):
    col_w  = 8
    header = " | ".join(f"{m.upper():>{col_w}}" for m in active_models)
    subhdr = " | ".join(f"{'acc':>{col_w}}" for _ in active_models)
    width  = 42 + len(active_models) * (col_w + 3)
    sep    = "=" * width
    print(f"\n{sep}")
    print(f"LOSO — {' | '.join(m.upper() for m in active_models)}")
    print(sep)
    print(f"{'Source':<28} {'N':>5} {'Class':>5} | {header}")
    print(f"{'':28} {'':5} {'':5} | {subhdr}")
    print("-" * width)

    for label_val, label_str in [(0, "Real"), (1, "Fake")]:
        rows = [(src, res) for src, res in source_results.items()
                if res["true_label"] == label_val]
        rows.sort(key=lambda x: -x[1]["n"])
        for src, res in rows:
            accs = " | ".join(
                f"{res.get(m, {}).get('acc', float('nan')):>{col_w}.3f}"
                for m in active_models
            )
            print(f"{src:<28} {res['n']:>5} {label_str:>5} | {accs}")
        if rows:
            print()

    print("-" * width)
    for name in active_models:
        accs = [res[name]["acc"] for res in source_results.values() if name in res]
        if accs:
            print(f"Mean acc ({name:<8}): {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print()
    print("Pooled OOF metrics:")
    for name in active_models:
        p = pooled[name]
        print(f"  {name:<8}  AUC={p['pooled_auc']:.4f}  "
              f"Acc={p['pooled_accuracy']:.4f}  "
              f"F1-fake={p['pooled_f1_fake']:.4f}  (n={p['n']})")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="LOSO cross-validation")
    parser.add_argument("--data-dir", default="data/datasets_v5")
    parser.add_argument("--country", default=None,
                        help="Filter to a single country (e.g. 'albania')")
    parser.add_argument("--models", nargs="+", default=None,
                        choices=ALL_MODEL_NAMES,
                        help="Models to run (default: all). e.g. --models rf lgbm")
    parser.add_argument("--min-source-size", type=int, default=20,
                        help="Exclude sources with fewer than N articles from LOSO")
    args = parser.parse_args()
    run_loso(args.data_dir, country=args.country, models=args.models,
             min_source_size=args.min_source_size)


if __name__ == "__main__":
    main()
