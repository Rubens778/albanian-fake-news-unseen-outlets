"""
Compute the main results again from the saved scores and compare them with the result files.

    python scripts/check_results.py          a few seconds, changes no file

It checks the outlets of the 50 splits, the headline table, the models without evt_has_cluster, the title
rule, the second attempt with transformers and the leave-one-outlet-out test. It stops with exit code 1
if a number differs from results/ at three decimals.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.predictions import (
    chosen_candidates, load, models, one_auc, read_json, split_aucs, split_scores, splits, summary,
)

SINGLE_SPLIT = 0.001       # largest change of one split, because only 500 scores per class are saved
NAMES = {"lgbm_84": "LightGBM", "rf_84": "Random Forest", "thesis_design": "Transformer (XLM-RoBERTa-large)",
         "lgbm_84_without_cluster": "LightGBM without evt_has_cluster", "rf_84_without_cluster": "Random Forest without evt_has_cluster",
         "selected": "Second attempt, best of 38 on validation", "title_longer_is_fake": "Title length, longer = fake",
         "title_direction_learned": "Title length, learned from articles",
         "title_direction_outlet_means": "Title length, learned from outlet means"}
FAILED = []


def check(what: str, new: float, saved: float, tolerance: float | None = None) -> None:
    """Equal at three decimals, or within a tolerance."""
    same = f"{new:.3f}" == f"{saved:.3f}" if tolerance is None else abs(new - saved) <= tolerance
    if not same:
        FAILED.append(f"{what}: {new:.6f} from the scores, {saved:.6f} in the result file")


def saved_results() -> dict[str, dict]:
    """Model name in splits_50.npz -> its saved entry."""
    results, limits = read_json("results/results.json"), read_json("results/limitations.json")
    title = limits["title_length_only"]
    without = limits["models_84_features_without_evt_has_cluster"]
    return ({k: v for k, v in results["main"].items() if "per_split" in v} | results["candidates"]
            | {f"december {k}": v for k, v in results["december_variants"].items()}
            | {f"{k}_84_without_cluster": v["without"] for k, v in without.items()}
            | {"title_longer_is_fake": title["direction_fixed_longer_is_fake"],
               "title_direction_learned": title["direction_learned_from_training_outlets"],
               "title_direction_outlet_means": title["other_ways_to_learn_the_direction"]["training_outlet_means"]})


def check_outlets() -> None:
    labels = dict(line.split(",") for line in (ROOT / "data" / "outlets.csv").read_text(encoding="utf-8").split()[1:])
    for name, split in splits().items():
        train, val, test = (set(split[p]) for p in ("train", "val", "test"))
        if train & val or train & test or val & test or train | val | test != set(labels):
            FAILED.append(f"{name}: outlets are shared or missing")
    print(f"{len(splits())} splits of {len(labels)} outlets: no outlet is in two parts of a split\n")


def main() -> int:
    check_outlets()
    saved, results = saved_results(), read_json("results/results.json")
    thesis, exact = results["splits"].index(results["thesis_split"]), load("thesis_split")
    if set(saved) != set(models()):
        FAILED.append("the models in splits_50.npz are not those of the result files")

    print(f"{'Test AUC':<42}{'mean of 50 splits':>18}{'SD':>8}{'below 0.5':>11}{'thesis split':>14}")
    worst = 0.0
    for name in models():
        aucs, entry = split_aucs(name), saved[name]
        new = summary(aucs)
        for key in ("mean_50_splits", "sd_50_splits"):
            check(f"{name}, {key}", new[key], entry[key])
        check(f"{name}, splits below 0.5", new["splits_below_half"], entry["splits_below_half"], 0)
        if "per_split" in entry:
            difference = np.abs(aucs - entry["per_split"]).max()
            worst = max(worst, difference)
            check(f"{name}, largest difference on one split", difference, 0, SINGLE_SPLIT)
        if f"{name}|real" in exact:
            on_thesis = one_auc("thesis_split", name)
            check(f"{name}, thesis split", on_thesis, entry["thesis_split"])
        else:
            on_thesis = aucs[thesis]
            check(f"{name}, thesis split", on_thesis, entry["thesis_split"], SINGLE_SPLIT)
        if name in NAMES:
            print(f"{NAMES[name]:<42}{new['mean_50_splits']:>18.3f}{new['sd_50_splits']:>8.3f}"
                  f"{new['splits_below_half']:>8} /50{on_thesis:>14.3f}")
    print(f"\n{len(models())} models compared. Largest difference on a single split: {worst:.4f}")

    chosen = chosen_candidates()
    if chosen != results["chosen_candidate"]["selected"]:
        FAILED.append("second attempt: another candidate has the best validation AUC")
    for k, (name, candidate) in enumerate(chosen.items()):
        if not np.array_equal(split_scores("selected")[k], split_scores(candidate)[k]):
            FAILED.append(f"second attempt, {name}: the scores are not those of the chosen candidate")
    print("Second attempt: in every split the candidate with the best validation AUC was used")

    print("\nLeave one outlet out, AUC over all articles")
    for name, label in (("lgbm_34", "LightGBM, hand-made features"), ("rf_34", "Random Forest, hand-made features"),
                        ("thesis_design", "Transformer"), ("december thesis|source|noflip", "Transformer without inversion")):
        print(f"{label:<42}{one_auc('leave_one_outlet_out', name):>18.3f}")
    for key in load("leave_one_outlet_out"):
        name = key.rsplit("|", 1)[0]
        check(f"{name}, leave one outlet out", one_auc("leave_one_outlet_out", name), saved[name]["loso"])

    print("\n" + ("\n".join(["DIFFERENT:", *FAILED]) if FAILED else "OK: all numbers agree with the result files"))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
