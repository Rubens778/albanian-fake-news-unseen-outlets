# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""LightGBM and Random Forest with the thesis settings on the folds of the transformer, for comparison.

    python -m transformer.reference_models                  50 splits and 29 LOSO folds (CPU, 1 to 2 minutes per fold)
    python -m transformer.reference_models --folds split_07

The published classical code is imported, not changed: model settings, dropped features and centring all
come from modeling/loso.py. Writes one file per fold to build/transformer/reference_models/.

    lgbm_84, rf_84             34 handcrafted + 50 text (LSA) features, the published source-aware setting
    lgbm_34, rf_34             34 handcrafted features, the published LOSO setting
    lgbm_33_without_cluster    lgbm_34 without evt_has_cluster, splits only, used for one hybrid
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from modeling.loso import DROP_FEATURES, META_COLS, _center_by_source, _make_lgbm, _make_rf
from transformer.experiment_data import WORK
from transformer.folds import V5, fold_ids, outer_rows

OUT = WORK / "reference_models"
MODELS = ("lgbm_34", "rf_34", "lgbm_84", "rf_84")


def read_features():
    d = pd.read_csv(V5 / "loso_full.csv", encoding="utf-8-sig", low_memory=False)
    columns = [c for c in d if c not in META_COLS | DROP_FEATURES]
    assert len(columns) == 34
    text = (d.title.fillna("").astype(str) + " " + d.content.fillna("").astype(str)).tolist()
    return d, columns, d[columns].to_numpy().astype(np.float32), text


def scaled(x, train, rows, source, country):
    """Centre on outlet means (country means for unseen outlets) and scale, both fitted on the training rows."""
    train_x, x = _center_by_source(x[train], x[rows], source[train], source[rows], country[train], country[rows])
    scaler = StandardScaler().fit(train_x)
    return scaler.transform(train_x), scaler.transform(x)


def run(name: str, data, threads: int) -> dict:
    d, columns, x, text = data
    label, source, country = d.label.to_numpy().astype(int), d.source.to_numpy(), d.country.to_numpy()
    fold = outer_rows(name)
    parts = [p for p in ("val", "test") if len(fold[p])]

    def texts(rows):
        return [text[i] for i in rows]
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000, sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(50, random_state=42)
    lsa = {"train": svd.fit_transform(tfidf.fit_transform(texts(fold["train"]))).astype(np.float32)}
    lsa |= {p: svd.transform(tfidf.transform(texts(fold[p]))).astype(np.float32) for p in parts}

    hand = {p: scaled(x, fold["train"], fold[p], source, country) for p in parts}
    inputs = {"train": hand["test"][0]} | {p: hand[p][1] for p in parts}
    out = {f"{p}_rows": fold[p] for p in parts} | {"models": list(MODELS)}
    prob = {p: [] for p in parts}
    for with_text in (False, True):
        features = {p: np.hstack([v, lsa[p]]) if with_text else v for p, v in inputs.items()}
        for make in (_make_lgbm, _make_rf):
            model = make().set_params(n_jobs=threads).fit(features["train"], label[fold["train"]])
            for p in parts:
                prob[p].append(model.predict_proba(features[p])[:, 1])
    out |= {p: np.array(v) for p, v in prob.items()}
    if name.startswith("split"):
        out["lgbm_33_without_cluster"] = without_cluster(name, data, threads)
    return out


def without_cluster(name: str, data, threads: int) -> np.ndarray:
    d, columns, x, _ = data
    fold, keep = outer_rows(name), [i for i, c in enumerate(columns) if c != "evt_has_cluster"]
    train_x, test_x = scaled(x[:, keep], fold["train"], fold["test"], d.source.to_numpy(), d.country.to_numpy())
    model = _make_lgbm().set_params(n_jobs=threads).fit(train_x, d.label.to_numpy().astype(int)[fold["train"]])
    return model.predict_proba(test_x)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", nargs="*")
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    warnings.filterwarnings("ignore")
    data = read_features()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.folds or fold_ids("splits") + fold_ids("loso"):
        file = OUT / f"{name}.npz"
        if file.exists():
            continue
        start = time.time()
        np.savez_compressed(file, **run(name, data, a.threads))
        print(f"{name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
