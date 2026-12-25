# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Pack the predictions of all experiments into results/transformer/predictions/ (26 MB, no article text).

    python -m transformer.collect      after december_probe, frozen_probe, finetune and reference_models

Each .npz file holds 'names' (the models) and, for every fold:
    <fold>|test, <fold>|val              one row per model, one column per article
    <fold>|test_rows, <fold>|val_rows    row numbers in data/datasets_v5/loso_full.csv
Values are probabilities of 'fake' for the test and validation part of the thesis split and
for the test part of LOSO folds. Everywhere else they are ranks (0 = lowest, equal values share
a rank), which take half the space and give exactly the same AUC. Do not apply a threshold to ranks.
"""
import json

import numpy as np

from transformer.december_probe import CONFIGS, RULES
from transformer.experiment_data import WORK, load
from transformer.finetune import REVISION
from transformer.folds import ROOT, THESIS_SEED
from transformer.frozen_probe import STRENGTHS

RESULTS = ROOT / "results" / "transformer"
OUT = RESULTS / "predictions"
THESIS_FOLD = f"split_{THESIS_SEED}"


def compact(prob: np.ndarray, fold: str, part: str) -> np.ndarray:
    """Probabilities where a threshold or pooling needs them, otherwise ranks."""
    if fold == THESIS_FOLD:
        return prob.astype(np.float64)
    if part == "test" and not fold.startswith("split_"):
        return prob.astype(np.float32)
    return np.stack([np.unique(p, return_inverse=True)[1] for p in prob]).astype(np.uint16)


def save(name: str, models: list[str], arrays: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", names=models, **arrays)
    print(f"{name}: {len(models)} models, {(OUT / f'{name}.npz').stat().st_size / 1e6:.1f} MB", flush=True)


def new_candidates(folds: dict) -> None:
    """The 38 pre-registered candidates: 36 frozen ones and 2 fine-tuned ones."""
    prob = {}
    for file in sorted((WORK / "frozen_probe").glob("*.npz")):
        z = np.load(file)
        for c in STRENGTHS:
            prob[f"frozen {file.stem} C={c}"] = {(f, p): z[f"{f}|{c}|{p}"] for f in folds for p in ("val", "test")}
    log = {}
    for variant in ("adv", "erm"):
        runs = {f: np.load(WORK / "finetune" / f"{variant}_{f}.npz") for f in folds}
        assert all(np.array_equal(z[f"{p}_rows"], folds[f][p]) for f, z in runs.items() for p in ("val", "test"))
        prob[f"fine-tuned xlm-roberta-large {variant}"] = {(f, p): z[p] for f, z in runs.items() for p in ("val", "test")}
        log[variant] = {f: {"chosen_step": int(z["step"]), "validation_auc_at_100_200_300_400": z["log"].tolist()}
                        for f, z in runs.items()}
    names = sorted(prob)
    arrays = {}
    for f, fold in folds.items():
        for p in ("val", "test"):
            arrays[f"{f}|{p}"] = compact(np.stack([prob[n][f, p] for n in names]), f, p)
            arrays[f"{f}|{p}_rows"] = fold[p].astype(np.uint16)
    save("new_candidates", names, arrays)
    text = json.dumps({"model_revision": REVISION, "seed": 42, "runs": log}, indent=1)
    (RESULTS / "finetune_log.json").write_text(text, encoding="utf-8", newline="\n")


def december(folds: dict) -> None:
    """Twelve combinations of text, centring and rule. 'flipped' marks the seeds whose scores were inverted."""
    names, arrays = [f"{c}|{r}" for r in RULES for c in CONFIGS], {}
    for f in [*folds, "random_articles"]:
        z = np.load(WORK / "december_probe" / f"{f}.npz")
        assert list(z["configs"]) == CONFIGS and list(z["rules"]) == list(RULES)
        assert f == "random_articles" or np.array_equal(z["test_rows"], folds[f]["test"])
        arrays[f"{f}|test"] = compact(z["test"].reshape(len(names), -1), f, "test")
        arrays[f"{f}|test_rows"] = z["test_rows"].astype(np.uint16)
        flip = z["flip"] if z["flip"].shape[0] == len(RULES) else z["flip"].transpose(1, 2, 0)    # LOSO: seeds first
        arrays[f"{f}|flipped"] = flip.reshape(len(names), -1)
        if f == THESIS_FOLD:
            arrays[f"{f}|val"] = compact(z["val"].reshape(len(names), -1), f, "val")
            arrays[f"{f}|val_rows"] = z["val_rows"].astype(np.uint16)
    save("december", names, arrays)


def reference_models(folds: dict) -> None:
    arrays, extra = {}, "lgbm_33_without_cluster"
    for f in folds:
        z = np.load(WORK / "reference_models" / f"{f}.npz")
        names = list(z["models"])
        assert np.array_equal(z["test_rows"], folds[f]["test"])
        arrays[f"{f}|test"] = compact(z["test"], f, "test")
        if f.startswith("split_"):
            arrays[f"{f}|test_without_cluster"] = compact(z[extra][None], f, "test")
        arrays[f"{f}|test_rows"] = z["test_rows"].astype(np.uint16)
        if f == THESIS_FOLD:
            arrays[f"{f}|val"], arrays[f"{f}|val_rows"] = compact(z["val"], f, "val"), z["val_rows"].astype(np.uint16)
    save("reference_models", names, arrays)


def main() -> None:
    folds = load()["folds"]
    new_candidates(folds)
    december(folds)
    reference_models(folds)


if __name__ == "__main__":
    main()
