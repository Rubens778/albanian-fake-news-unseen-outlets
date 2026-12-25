# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Two limits of the published classical result, computed on the shared folds.

    python scripts/limitations.py          about 20 seconds, writes results/limitations/limitations.json
    python scripts/limitations.py fit      refits the models of part 1 first (about 100 seconds per split and thread)

1. evt_has_cluster. LightGBM and Random Forest with the published settings, trained again without this one
   feature (83 of 84 features left), on the 50 splits. One of them is the thesis split.
2. Title length. The number of characters in the title is the only input. The direction (longer = fake or
   longer = real) is learned from the training articles of each fold. Three other ways to learn it are saved as
   well, because the direction is close to a coin toss in some folds. The fixed direction "longer = fake" is shown too. It was read from the whole dataset, test outlets included, so it is not a fair test.

It also stores the correlations that modeling/train.py quotes as reasons for dropping three features, on all
articles and on the training articles only.

The published models, code and results are not changed. The saved results are in results/limitations.json.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformer.folds import V5, fold_ids, load_corpus, outer_rows, row_labels, row_sources
from transformer.score import RESULTS, THESIS, auc, summary

OUT = ROOT / "results" / "limitations"
PREDICTIONS = OUT / "models_without_cluster.npz"
WORK = ROOT / "build" / "limitations"
FEATURE = "evt_has_cluster"
NAMES = ("lgbm", "rf")
SPLITS, LOSO = fold_ids("splits"), fold_ids("loso")
QUOTED = (("read_avg_syllables", "lex_long_word_ratio", 0.882), ("lex_num_sentences", "lex_char_count", 0.885),
          ("cred_sig_source_attribution", "cred_sig_citation_links", 0.935))      # comments in modeling/train.py


# ---------- 1. models without evt_has_cluster ----------
def fit_split(name: str, data, threads: int) -> dict[str, np.ndarray]:
    """Test probabilities of both models without the feature. On the thesis split also with it, as a check."""
    from modeling.loso import _make_lgbm, _make_rf
    from transformer.reference_models import scaled
    d, columns, x, text = data
    label, fold = d.label.to_numpy().astype(int), outer_rows(name)
    train, test = fold["train"], fold["test"]

    # Same steps as transformer/reference_models.py.
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000, sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(50, random_state=42)
    train_text = svd.fit_transform(tfidf.fit_transform([text[i] for i in train])).astype(np.float32)
    test_text = svd.transform(tfidf.transform([text[i] for i in test])).astype(np.float32)
    train_x, test_x = scaled(x, train, test, d.source.to_numpy(), d.country.to_numpy())

    def predict(keep):
        a, b = np.hstack([train_x[:, keep], train_text]), np.hstack([test_x[:, keep], test_text])
        return np.array([make().set_params(n_jobs=threads).fit(a, label[train]).predict_proba(b)[:, 1]
                         for make in (_make_lgbm, _make_rf)])
    out = {"without": predict([i for i, c in enumerate(columns) if c != FEATURE])}
    if name == THESIS:
        out["with"] = predict(list(range(len(columns))))
    return out


def fit(folds: list[str], threads: int) -> None:
    from transformer.reference_models import read_features
    warnings.filterwarnings("ignore")
    data = read_features()
    WORK.mkdir(parents=True, exist_ok=True)
    for name in folds:
        file = WORK / f"{name}.npz"
        if not file.exists():
            start = time.time()
            np.savez_compressed(file, **fit_split(name, data, threads))
            print(f"{name}: {time.time() - start:.0f} s", flush=True)


def collect() -> None:
    """Pack the 50 files. Ranks take less space than probabilities and give the same AUC."""
    arrays = {}
    for name in SPLITS:
        with np.load(WORK / f"{name}.npz") as z:
            arrays[f"{name}|test"] = np.stack([np.unique(p, return_inverse=True)[1] for p in z["without"]]).astype(np.uint16)
            if name == THESIS:
                arrays[f"{name}|with_cluster"] = z["with"].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREDICTIONS, names=NAMES, **arrays)


def without_cluster() -> dict:
    published = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))["main"]
    out = {}
    with np.load(PREDICTIONS) as z:
        for i, name in enumerate(z["names"].tolist()):
            y = row_labels()[outer_rows(THESIS)["test"]]
            out[name] = {
                "without": {k: v for k, v in summary({f: z[f"{f}|test"][i] for f in SPLITS}).items() if k != "loso"},
                "published_with": {k: v for k, v in published[f"{name}_84"].items()
                                   if k in ("mean_50_splits", "sd_50_splits", "splits_below_half", "thesis_split")},
                "check_thesis_split_refit_with": float(auc(y, z[f"{THESIS}|with_cluster"][i])),
            }
    return out


# ---------- 2. title length ----------
def learned_direction(length, label, parts: tuple, outlet_means: bool) -> dict:
    """50 splits with the direction learned from these parts, on articles or on one mean per outlet."""
    source, scores, longer = row_sources(), {}, 0
    for f in SPLITS:
        rows = np.concatenate([outer_rows(f)[p] for p in parts])
        x, y = length[rows], label[rows]
        if outlet_means:
            table = pd.DataFrame({"x": x, "y": y}).groupby(source[rows]).mean()
            x, y = table.x.to_numpy(), table.y.to_numpy().astype(int)
        up = auc(y, x) >= 0.5
        longer += int(up)
        scores[f] = length[outer_rows(f)["test"]] * (1 if up else -1)
    return {k: v for k, v in summary(scores).items() if k not in ("loso", "per_split")} | {"splits_longer_is_fake": longer}


def title_length() -> dict:
    length, label = load_corpus().title.str.len().to_numpy().astype(float), row_labels()
    learned, fixed, longer_is_fake = {}, {}, {}
    for f in SPLITS + LOSO:
        rows = outer_rows(f)
        train, test = rows["train"], rows["test"]
        longer_is_fake[f] = bool(auc(label[train], length[train]) >= 0.5)
        # Centred on the training mean, so that scores of different LOSO folds can be pooled if the direction changes.
        learned[f] = (length[test] - length[train].mean()) * (1 if longer_is_fake[f] else -1)
        fixed[f] = length[test]
    others = {name: learned_direction(length, label, *how) for name, how in {
        "training_and_validation_articles": (("train", "val"), False), "training_outlet_means": (("train",), True),
        "training_and_validation_outlet_means": (("train", "val"), True)}.items()}
    thesis_train = outer_rows(THESIS)["train"]
    return {
        "direction_learned_from_training_outlets": summary(learned),
        "thesis_split_auc_on_training_articles": float(auc(label[thesis_train], length[thesis_train])),
        "other_ways_to_learn_the_direction": others,
        "direction_fixed_longer_is_fake": summary(fixed),
        "folds_where_training_says_longer_is_fake": {
            "splits": sum(longer_is_fake[f] for f in SPLITS), "of_splits": len(SPLITS),
            "loso": sum(longer_is_fake[f] for f in LOSO), "of_loso": len(LOSO), "thesis_split": longer_is_fake[THESIS]},
        "auc_all_articles": float(auc(label, length)),
        "mean_length": {"real": float(length[label == 0].mean()), "fake": float(length[label == 1].mean())},
    }


# ---------- which rows were used to drop features? ----------
def dropped_features() -> list[dict]:
    d = pd.read_csv(V5 / "loso_full.csv", encoding="utf-8-sig", usecols=[c for q in QUOTED for c in q[:2]])
    train = d.iloc[outer_rows(THESIS)["train"]]
    return [{"dropped": a, "with": b, "quoted": r, "all_articles": float(d[a].corr(d[b])),
             "training_articles": float(train[a].corr(train[b]))} for a, b, r in QUOTED]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", choices=["score", "fit"], default="score")
    parser.add_argument("--folds", nargs="*", help="fit: only these splits, such as split_07")
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    if a.step == "fit":
        fit(a.folds or SPLITS, a.threads)
        missing = [f for f in SPLITS if not (WORK / f"{f}.npz").exists()]
        if missing:
            print(f"{len(missing)} of {len(SPLITS)} splits are still missing. Run fit again for them.")
            return
        collect()
    result = {"feature_removed": FEATURE, "models_84_features_without_evt_has_cluster": without_cluster(),
              "title_length_only": title_length(), "correlations_quoted_for_dropped_features": dropped_features()}
    (OUT / "limitations.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, r in result["models_84_features_without_evt_has_cluster"].items():
        print(f"{name}: thesis split {r['published_with']['thesis_split']:.3f} -> {r['without']['thesis_split']:.3f}, "
              f"50 splits {r['published_with']['mean_50_splits']:.3f} -> {r['without']['mean_50_splits']:.3f}")
    for name in ("direction_learned_from_training_outlets", "direction_fixed_longer_is_fake"):
        r = result["title_length_only"][name]
        print(f"title length, {name}: thesis split {r['thesis_split']:.3f}, 50 splits {r['mean_50_splits']:.3f} "
              f"({r['sd_50_splits']:.3f}), LOSO {r['loso']:.3f}")


if __name__ == "__main__":
    main()
