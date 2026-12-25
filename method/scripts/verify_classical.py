# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Refit the published LightGBM and Random Forest and compare them with reports/metrics.json.

The preprocessing, model classes and settings are imported unchanged from modeling/. The split
is the published source-aware one. Results go to results/classical_check/; nothing
under reports/ or modeling/checkpoints/ is written.

Usage:
    python scripts/verify_classical.py
"""
import json
import platform
import sys
import tempfile
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modeling.evaluate import compute_metrics
from modeling.models import LGBMModel, RFModel
from modeling.train import (
    RANDOM_STATE, TFIDF_FEATURES_DEFAULT, SourceMeanCenterer,
    get_feature_cols, load_feature_splits, load_text_splits,
)
from scripts.prepare_classical_data import prepare

OUTPUT_DIR = ROOT / "results" / "classical_check"
AUC_TOLERANCE = 0.002


def build_features(data_dir: Path):
    """Same steps as modeling/train.py: centre by outlet, scale, then add 50 LSA text features."""
    train, val, test = load_feature_splits(data_dir)
    columns = get_feature_cols(train)

    centerer = SourceMeanCenterer().fit(
        train[columns].values.astype(np.float32), train["source"].values, train["country"].values
    )
    centred = [
        centerer.transform(d[columns].values.astype(np.float32), d["source"].values, d["country"].values)
        for d in (train, val, test)
    ]
    scaler = StandardScaler().fit(centred[0])

    texts = load_text_splits(data_dir)
    tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=TFIDF_FEATURES_DEFAULT,
        sublinear_tf=True, min_df=3, strip_accents=None,
    )
    lsa = TruncatedSVD(n_components=50, random_state=RANDOM_STATE)
    lsa_parts = [lsa.fit_transform(tfidf.fit_transform(texts[0]))]
    lsa_parts += [lsa.transform(tfidf.transform(t)) for t in texts[1:]]

    X = [np.hstack([scaler.transform(c), part.astype(np.float32)]) for c, part in zip(centred, lsa_parts)]
    return X, (train, val, test)


def main() -> int:
    published = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    (X_train, _, X_test), (train, _, test) = build_features(prepare())
    y_train, y_test = train["label"].values, test["label"].values

    shared = set(train["source"]) & set(test["source"])
    if shared:
        raise ValueError(f"Outlets in both train and test: {shared}")

    names = get_feature_cols(train) + [f"lsa_{i}" for i in range(50)]
    results = {}
    probabilities = test[["source", "label"]].copy()
    with tempfile.TemporaryDirectory() as scratch:  # the model classes create a save folder
        models = {
            "lgbm": LGBMModel(save_dir=scratch),
            "rf": RFModel(n_estimators=300, max_depth=15, save_dir=scratch),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            p = model.predict_proba(X_test)
            probabilities[f"p_fake_{name}"] = p[:, 1]
            metrics = compute_metrics(y_test, p.argmax(axis=1), p[:, 1])
            keys = ("roc_auc", "avg_precision", "accuracy", "f1_fake", "f1_macro", "mcc")
            results[name] = {
                k: {"published": published[name][k], "refit": metrics[k],
                    "difference": metrics[k] - published[name][k]}
                for k in keys
            }
            if name == "lgbm":
                booster = model.model.booster_
                importance = pd.DataFrame({
                    "feature": names,
                    "split_count": booster.feature_importance(importance_type="split"),
                    "gain": booster.feature_importance(importance_type="gain"),
                })
            results[name]["auc_within_tolerance"] = (
                abs(results[name]["roc_auc"]["difference"]) <= AUC_TOLERANCE
            )

    output = {
        "split": {"train_rows": len(train), "test_rows": len(test),
                  "test_outlets": sorted(test["source"].unique()), "features": X_train.shape[1]},
        "auc_tolerance": AUC_TOLERANCE,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__},
        "models": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "verify_classical.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    probabilities.to_csv(OUTPUT_DIR / "test_probabilities.csv", index_label="row",
                         float_format="%.6f", encoding="utf-8", lineterminator="\n")
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False,
                      float_format="%.4f", encoding="utf-8", lineterminator="\n")

    for name, r in results.items():
        status = "OK" if r["auc_within_tolerance"] else "DIFFERENT"
        print(f"{name:<5} test AUC published {r['roc_auc']['published']:.4f}, "
              f"refit {r['roc_auc']['refit']:.4f}: {status}")
    return 0 if all(r["auc_within_tolerance"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
