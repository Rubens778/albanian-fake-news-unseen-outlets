# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Compute every number of the transformer results from the saved predictions (about 1 minute, no GPU).

    python -m transformer.score

Reads results/transformer/predictions/ and writes, in results/transformer/:
    results.json              all numbers
    per_split.csv             test AUC of the main models on each of the 50 splits
    loso_per_outlet.csv       share of correct answers for each held-out outlet

Selection, as written in the plan: in every fold separately, the candidate with
the best AUC on that fold's validation outlets is used. Test scores are never used to choose anything.
"""
import csv
import json
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

from transformer.folds import ROOT, THESIS_SEED, fold_ids, load_folds, outer_rows, row_labels, row_sources
from transformer.leakage_checks import near_duplicate_rows

RESULTS = ROOT / "results" / "transformer"
SPLITS, LOSO, THESIS = fold_ids("splits"), fold_ids("loso"), f"split_{THESIS_SEED:02d}"
TWIN_SIMILARITY = 0.70
MODELS = {      # key: (name in the tables, group)
    "thesis_design": ("XLM-R-large frozen, thesis design", "December, transformer"),
    "corrected": ("XLM-R-large frozen, corrected", "December, transformer"),
    "selected": ("Best of 38 candidates, chosen on validation outlets", "New, transformer"),
    "selected_frozen": ("Same, frozen candidates only", "New, transformer"),
    "selected_finetuned": ("Same, fine-tuned candidates only", "New, transformer"),
    "finetuned_plain": ("XLM-R-large fine-tuned, plain", "New, transformer"),
    "finetuned_adversarial": ("XLM-R-large fine-tuned, outlet-adversarial", "New, transformer"),
    "hybrid_lgbm_84": ("HYBRID: selected transformer + LightGBM (84 features)", "Hybrid, not a transformer"),
    "hybrid_lgbm_33": ("HYBRID: selected transformer + LightGBM (33, no evt_has_cluster)", "Hybrid, not a transformer"),
    "lgbm_84": ("LightGBM, 84 features (published)", "Classical, for reference"),
    "rf_84": ("Random Forest, 84 features (published)", "Classical, for reference"),
    "lgbm_34": ("LightGBM, 34 features", "Classical, for reference"),
    "rf_34": ("Random Forest, 34 features", "Classical, for reference"),
    "lgbm_33": ("LightGBM, 33 features (no evt_has_cluster)", "Classical, for reference"),
}
DECEMBER = {"thesis_design": "thesis|source|flip", "corrected": "plain|global|noflip"}
FINETUNED = {"finetuned_plain": "fine-tuned xlm-roberta-large erm", "finetuned_adversarial": "fine-tuned xlm-roberta-large adv"}


# ---------- basic functions ----------
def auc(y: np.ndarray, score: np.ndarray):
    """Area under the ROC curve; ties count one half. score is (articles,) or (models, articles)."""
    rank = rankdata(score, axis=-1)
    pos = (y == 1).sum()
    return (rank[..., y == 1].sum(-1) - pos * (pos + 1) / 2) / (pos * (len(y) - pos))


def at_threshold(y, prob, threshold: float) -> dict:
    q = (prob.astype(float) >= threshold).astype(int)
    return {"threshold": round(float(threshold), 2), "accuracy": accuracy_score(y, q),
            "balanced_accuracy": balanced_accuracy_score(y, q), "f1_fake": f1_score(y, q, zero_division=0),
            "f1_real": f1_score(y, q, pos_label=0, zero_division=0), "mcc": matthews_corrcoef(y, q)}


def best_threshold(y, prob) -> float:
    """Best F1 for 'fake' on validation, same grid as modeling/train.py."""
    grid = np.arange(0.05, 0.96, 0.01)
    return float(grid[int(np.argmax([f1_score(y, prob.astype(float) >= t, zero_division=0) for t in grid]))])


def outlet_interval(y, score, source, repeats: int) -> list[float]:
    """95% bootstrap interval of the AUC. Whole outlets are drawn, because they are the independent units.

    Wins are counted once for every pair of a real and a fake outlet; a draw only changes the weights.
    """
    outlets = {c: [np.flatnonzero(source == s) for s in np.unique(source[y == c])] for c in (0, 1)}
    wins = np.array([[auc(np.repeat([0, 1], [len(r), len(f)]), np.concatenate([score[r], score[f]])) * len(r) * len(f)
                      for f in outlets[1]] for r in outlets[0]])
    size = {c: np.array([len(i) for i in outlets[c]]) for c in (0, 1)}
    rng, values = np.random.default_rng(0), []
    for _ in range(repeats):
        real, fake = (np.bincount(rng.choice(len(size[c]), len(size[c])), minlength=len(size[c])) for c in (0, 1))
        values.append(real @ wins @ fake / ((real @ size[0]) * (fake @ size[1])))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


# ---------- predictions ----------
@lru_cache(maxsize=None)
def saved(name: str) -> dict:
    """All arrays of one predictions file, after checking that the rows are those of the shared folds."""
    file = RESULTS / ("extra_ml/predictions.npz" if name == "extra_ml" else f"predictions/{name}.npz")
    with np.load(file) as z:
        data = {k: z[k] for k in z.files}
    for fold in SPLITS + LOSO:
        assert np.array_equal(data[f"{fold}|test_rows"], outer_rows(fold)["test"]), (name, fold)
    return data


@lru_cache(maxsize=None)
def validation_auc() -> dict[str, np.ndarray]:
    """fold -> validation AUC of the 38 candidates."""
    z, y = saved("new_candidates"), row_labels()
    return {f: auc(y[z[f"{f}|val_rows"]], z[f"{f}|val"]) for f in SPLITS + LOSO}


def choose(candidates: list[int]) -> dict[str, int]:
    """fold -> candidate with the best validation AUC (the first one if equal)."""
    return {f: candidates[int(np.argmax(v[candidates]))] for f, v in validation_auc().items()}


def candidate_names() -> list[str]:
    return saved("new_candidates")["names"].tolist()


def choices() -> dict[str, dict[str, int]]:
    names = candidate_names()
    frozen = [i for i, n in enumerate(names) if n.startswith("frozen")]
    return {"selected": choose(list(range(len(names)))), "selected_frozen": choose(frozen),
            "selected_finetuned": choose([i for i in range(len(names)) if i not in frozen])}


def main_predictions() -> dict[str, dict[str, np.ndarray]]:
    """model -> fold -> scores of the test rows. Hybrids have no LOSO: ranks inside one outlet mean nothing."""
    new, old, ref = saved("new_candidates"), saved("december"), saved("reference_models")
    out = {}
    for model, name in DECEMBER.items():
        i = old["names"].tolist().index(name)
        out[model] = {f: old[f"{f}|test"][i] for f in SPLITS + LOSO}
    for model, chosen in choices().items():
        out[model] = {f: new[f"{f}|test"][i] for f, i in chosen.items()}
    for model, name in FINETUNED.items():
        i = candidate_names().index(name)
        out[model] = {f: new[f"{f}|test"][i] for f in SPLITS + LOSO}
    for i, model in enumerate(ref["names"].tolist()):
        out[model] = {f: ref[f"{f}|test"][i] for f in SPLITS + LOSO}
    out["lgbm_33"] = {f: ref[f"{f}|test_without_cluster"][0] for f in SPLITS}
    for hybrid, classical in (("hybrid_lgbm_84", "lgbm_84"), ("hybrid_lgbm_33", "lgbm_33")):
        out[hybrid] = {f: rankdata(out["selected"][f]) + rankdata(out[classical][f]) for f in SPLITS}
    return {m: out[m] for m in MODELS}


# ---------- summaries ----------
def summary(scores: dict[str, np.ndarray], drop_twins: bool = False) -> dict:
    """AUC on each split and on the pooled LOSO predictions. drop_twins leaves out near-duplicates of training articles."""
    label = row_labels()

    def part(fold):
        rows, score = outer_rows(fold)["test"], scores[fold]
        if drop_twins:
            keep = ~np.isin(rows, near_duplicate_rows(fold, TWIN_SIMILARITY))
            rows, score = rows[keep], score[keep]
        return label[rows], score
    per_split = np.array([auc(*part(f)) for f in SPLITS])
    loso = None
    if LOSO[0] in scores:
        parts = [part(f) for f in LOSO]
        loso = float(auc(np.concatenate([y for y, _ in parts]), np.concatenate([s for _, s in parts])))
    return {"mean_50_splits": float(per_split.mean()), "sd_50_splits": float(per_split.std(ddof=1)),
            "splits_below_half": int((per_split < 0.5).sum()), "thesis_split": float(per_split[SPLITS.index(THESIS)]),
            "loso": loso, "per_split": per_split.round(6).tolist()}


def table_of(file: str) -> dict[str, dict]:
    """Summary of every model in one predictions file."""
    z = saved(file)
    return {n: summary({f: z[f"{f}|test"][i] for f in SPLITS + LOSO}) for i, n in enumerate(z["names"].tolist())}


def thesis_validation() -> dict[str, np.ndarray]:
    """model -> validation probabilities on the thesis split, for the models that have one."""
    new, old, ref = saved("new_candidates"), saved("december"), saved("reference_models")
    out = {m: old[f"{THESIS}|val"][old["names"].tolist().index(n)] for m, n in DECEMBER.items()}
    out |= {m: new[f"{THESIS}|val"][c[THESIS]] for m, c in choices().items()}
    out |= {m: new[f"{THESIS}|val"][candidate_names().index(n)] for m, n in FINETUNED.items()}
    return out | {m: ref[f"{THESIS}|val"][i] for i, m in enumerate(ref["names"].tolist())}


def thresholds_and_intervals(scores: dict) -> dict:
    label, source, val_prob = row_labels(), row_sources(), thesis_validation()
    test, val = outer_rows(THESIS)["test"], outer_rows(THESIS)["val"]
    loso_rows = np.concatenate([outer_rows(f)["test"] for f in LOSO])
    out = {}
    for model, s in scores.items():
        entry = {"thesis_split": {"auc_interval_outlets": outlet_interval(label[test], s[THESIS], source[test], 5000)}}
        if model in val_prob:
            entry["thesis_split"]["at_0.5"] = at_threshold(label[test], s[THESIS], 0.5)
            t = best_threshold(label[val], val_prob[model])
            entry["thesis_split"]["at_validation_threshold"] = at_threshold(label[test], s[THESIS], t)
        if LOSO[0] in s:
            pooled = np.concatenate([s[f] for f in LOSO])
            entry["loso"] = {"auc_interval_outlets": outlet_interval(label[loso_rows], pooled, source[loso_rows], 2000),
                             "at_0.5": at_threshold(label[loso_rows], pooled, 0.5)}
        out[model] = entry
    for part, rows in (("thesis_split", test), ("loso", loso_rows)):
        y = label[rows]
        out.setdefault("always_fake", {})[part] = {"at_0.5": at_threshold(y, np.ones(len(y)), 0.5)}
        out.setdefault("always_real", {})[part] = {"at_0.5": at_threshold(y, np.zeros(len(y)), 0.5)}
    return out


def candidate_thresholds() -> dict:
    z, label = saved("new_candidates"), row_labels()
    y, y_val = label[z[f"{THESIS}|test_rows"]], label[z[f"{THESIS}|val_rows"]]
    return {n: {"at_0.5": at_threshold(y, z[f"{THESIS}|test"][i], 0.5),
                "at_validation_threshold": at_threshold(y, z[f"{THESIS}|test"][i], best_threshold(y_val, z[f"{THESIS}|val"][i]))}
            for i, n in enumerate(z["names"].tolist())}


def flips() -> dict:
    """How often the thesis design inverts seeds, and on how many splits it inverts only some of the five."""
    z = saved("december")
    i = z["names"].tolist().index(DECEMBER["thesis_design"])
    n = np.array([z[f"{f}|flipped"][i].sum() for f in SPLITS])
    return {"splits_with_no_seed_inverted": int((n == 0).sum()), "splits_with_all_inverted": int((n == 5).sum()),
            "splits_with_some_inverted": int(((n > 0) & (n < 5)).sum())}


def controls() -> dict:
    """Scores on the old article-level split, where all outlets are in training AND test. Never a result."""
    label, z = row_labels(), saved("december")
    y = label[z["random_articles|test_rows"]]
    out = {f"december_{m}": float(auc(y, z["random_articles|test"][z["names"].tolist().index(n)])) for m, n in DECEMBER.items()}
    for name in ("random_articles", THESIS):
        file = RESULTS / "control" / f"finetune_plain_{name}.npz"
        if file.exists():
            with np.load(file) as f:
                loss = f["train_loss"]
                out[f"finetuned_plain_{name}"] = {
                    "test_auc": float(auc(label[f["test_rows"]], f["test"])),
                    "validation_auc": float(auc(label[f["val_rows"]], f["val"])), "chosen_step": int(f["step"]),
                    "training_loss_first_20_steps": float(loss[:20].mean()), "training_loss_last_20_steps": float(loss[-20:].mean())}
    return out


# ---------- output ----------
def build() -> dict:
    scores, names = main_predictions(), candidate_names()
    main = {m: {"name": MODELS[m][0], "group": MODELS[m][1], **summary(s)} for m, s in scores.items()}
    for model, entry in thresholds_and_intervals(scores).items():
        main.setdefault(model, {"name": model.replace("_", " "), "group": "Trivial"})["details"] = entry
    twins = {}
    for m, s in scores.items():
        clean = summary(s, drop_twins=True)
        twins[m] = {k: {"without_twins": clean[k], "change": clean[k] - main[m][k]}
                    for k in ("mean_50_splits", "thesis_split", "loso") if clean[k] is not None}
    candidates, val_auc, metrics = table_of("new_candidates"), validation_auc(), candidate_thresholds()
    for i, n in enumerate(names):
        candidates[n]["mean_validation_auc_50_splits"] = float(np.mean([val_auc[f][i] for f in SPLITS]))
        candidates[n]["thesis_split_metrics"] = metrics[n]
    return {
        "paper_headline": "thesis_design", "main": main,
        "chosen_candidate": {m: {f: names[i] for f, i in c.items()} for m, c in choices().items()},
        "candidates": candidates, "december_variants": table_of("december"), "thesis_design_flips": flips(),
        "near_duplicates": {"similarity": TWIN_SIMILARITY, "models": twins,
                            "test_rows_removed": {f: len(near_duplicate_rows(f, TWIN_SIMILARITY)) for f in SPLITS + LOSO}},
        "controls_outlets_shared": controls()}


def write_csv(file: str, header: list[str], rows) -> None:
    with open(RESULTS / file, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def write_tables(r: dict) -> None:
    chosen = r["chosen_candidate"]["selected"]
    outlets = load_folds()["folds"]
    write_csv("per_split.csv", ["split", "test_outlets", "test_articles", *MODELS, "chosen_candidate"], (
        [f, "; ".join(outlets[f]["outlets"]["test"]), len(outer_rows(f)["test"]),
         *(f"{r['main'][m]['per_split'][k]:.4f}" for m in MODELS), chosen[f]] for k, f in enumerate(SPLITS)))
    scores, label = main_predictions(), row_labels()
    models = [m for m in MODELS if LOSO[0] in scores[m]]
    write_csv("loso_per_outlet.csv", ["fold", "outlet", "label", "articles", *models], (
        [f, outlets[f]["held_out"], y := label[outer_rows(f)["test"]][0], len(outer_rows(f)["test"]),
         *(f"{((scores[m][f] >= 0.5) == y).mean():.4f}" for m in models)] for f in LOSO))


def main() -> None:
    r = build()
    (RESULTS / "results.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    write_tables(r)


if __name__ == "__main__":
    main()
