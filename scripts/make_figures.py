"""
Draw all figures from the saved results. Nothing is trained and no score is typed here.

    python scripts/make_figures.py          writes results/figures/

Every number comes from results/ and data/. load_results() stops with an error if the saved scores do not
give the AUC values in the result files. No figure shows an outlet or an article.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.predictions import load, read_json, splits

FIGURES = ROOT / "results" / "figures"
TRANSFORMER = "XLM-RoBERTa-large"
CLASSICAL = {"LR": "lr", "LinearSVC": "svc", "LR + Poly": "lr_poly", "LightGBM": "lgbm", "Random Forest": "rf"}
BAR_COLORS = ["#7BAFD4", "#5A9DC0", "#3D8BAF", "#2679A0", "#1A6890", "#E84545"]
RED, BLUE, GREY = "#E84545", "#5A9DC0", "#555555"
LABELS = ("Real", "Fake")


# ---------- results ----------
def load_results() -> dict:
    """Read all result files and check that the saved scores agree with them."""
    transformer, classical = read_json("results/results.json"), read_json("results/classical_metrics.json")
    z = load("thesis_split")

    def both(model: str) -> np.ndarray:
        """Scores of the real articles, then of the fake ones."""
        return np.concatenate([z[f"{model}|real"], z[f"{model}|fake"]]).astype(float)
    y = np.repeat([0, 1], [len(z["lgbm_84|real"]), len(z["lgbm_84|fake"])])
    r = {
        "metrics": classical["thesis_split"], "thresholds": classical["thresholds"],
        "importance": pd.read_csv(ROOT / "results" / "feature_importance.csv", encoding="utf-8"),
        "transformer": transformer, "headline": transformer["main"][transformer["paper_headline"]],
        "totals": read_json("data/totals.json"), "thesis_outlets": splits()[transformer["thesis_split"]], "label": y,
        "prob": {"LightGBM": both("lgbm_84"), "Random Forest": both("rf_84"), TRANSFORMER: both(transformer["paper_headline"])},
        "seeds": {"seeds": z["seeds"], "val_auc": z["seed_validation_auc"], "inverted": z["seed_inverted"],
                  "test": [both(f"seed_{s}") for s in z["seeds"]]},
    }
    assert len(y) == r["totals"]["thesis_split_articles"]["test"]
    assert abs(roc_auc_score(y, r["prob"][TRANSFORMER]) - r["headline"]["thesis_split"]) < 1e-6
    for name in ("LightGBM", "Random Forest"):
        assert abs(roc_auc_score(y, r["prob"][name]) - r["metrics"][CLASSICAL[name]]["roc_auc"]) < 1e-5, name
    return r


def transformer_metrics(r: dict) -> dict:
    """The four compared metrics of the transformer on the thesis split, at threshold 0.5."""
    m = r["headline"]["details"]["thesis_split"]["at_0.5"]
    return {"roc_auc": r["headline"]["thesis_split"], "f1_macro": (m["f1_fake"] + m["f1_real"]) / 2,
            "balanced_accuracy": m["balanced_accuracy"], "mcc": m["mcc"]}


# ---------- drawing helpers ----------
def clean(ax, grid: str = "y") -> None:
    ax.grid(True, axis=grid, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def bar_labels(ax, xs, values, avoid=None, size=9) -> None:
    """Write each value at the end of its bar. Labels that would touch the line at `avoid` go above it."""
    low, high = ax.get_ylim()
    gap, height = 0.012 * (high - low), 0.05 * (high - low)
    for x, v in zip(xs, values):
        y = v + gap if v >= 0 else v - gap
        if avoid is not None and y - gap < avoid < y + height:
            y = avoid + 1.5 * gap
        ax.text(x, y, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=size, fontweight="bold")


def box(ax, x, y, w, h, title, text="", color="#2c3e50", size=9.5) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=color, edgecolor="none", zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.13 if text else 0), title, ha="center", va="center", fontsize=size,
            color="white", fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h / 2 - 0.2, text, ha="center", va="center", fontsize=7.5, color="white", alpha=0.88, zorder=4)


def arrow(ax, start, end, color="#7f8c8d") -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=color, lw=1.6, shrinkA=8, shrinkB=8), zorder=5)


def one_split_note(r: dict) -> str:
    """The thesis split is one split of 50, so its scores never stand alone."""
    m, again = r["transformer"]["main"], r["transformer"]["december_rerun_thesis_split"]["thesis_design"]["auc_rerun"]
    return (f"One split only. Mean AUC over 50 splits: {TRANSFORMER} {m['thesis_design']['mean_50_splits']:.3f} ± "
            f"{m['thesis_design']['sd_50_splits']:.3f}, LightGBM {m['lgbm_84']['mean_50_splits']:.3f} ± "
            f"{m['lgbm_84']['sd_50_splits']:.3f}, Random Forest {m['rf_84']['mean_50_splits']:.3f} ± {m['rf_84']['sd_50_splits']:.3f}.\n"
            f"The {TRANSFORMER} score on one split is approximate: {r['headline']['thesis_split']:.3f} here, "
            f"{again:.3f} when trained again.")


def add_note(fig, r: dict, y: float = -0.01) -> None:
    fig.text(0.5, y, one_split_note(r), ha="center", va="top", fontsize=9, color=GREY)


def split_title(r: dict) -> str:
    return f"Source-aware split, n={len(r['label']):,}"


# ---------- figures ----------
def pipeline(r: dict):
    totals = r["totals"]
    outlets = {p: len(r["thesis_outlets"][p]) for p in ("train", "val", "test")}
    n_text = r["importance"]["feature"].str.startswith("lsa_").sum()
    n_all = len(r["importance"])
    main = r["transformer"]["main"]

    def auc(model: str, one_split: float) -> str:
        return f"AUC {one_split:.3f}\n50 splits: {main[model]['mean_50_splits']:.3f}"

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 5.5); ax.axis("off")
    blue, green, purple, orange, red = "#2980b9", "#27ae60", "#8e44ad", "#e67e22", "#c0392b"
    box(ax, 0.15, 3.5, 1.8, 1.0, "Raw Data", f"{totals['raw_articles']:,} articles\n{totals['raw_outlets']} sources", blue)
    box(ax, 2.7, 3.5, 1.8, 1.0, "Cleaning",
        f"{totals['articles']:,} articles\n{totals['outlets']} sources", blue)
    box(ax, 5.25, 3.5, 1.8, 1.0, "Source-Aware\nSplit",
        f"Train {outlets['train']} / Val {outlets['val']}\nTest {outlets['test']} sources", green)
    box(ax, 7.8, 3.5, 2.0, 1.0, "Feature Eng.", f"{n_all - n_text} features +\n{n_text} LSA = {n_all}-d", purple)
    box(ax, 10.2, 3.5, 1.6, 1.0, "Article Text", "title + content\n(tokens)", purple)
    for x1, x2, text in ((1.95, 2.7, "clean"), (4.5, 5.25, "split"), (7.05, 7.8, ""), (9.8, 10.2, "")):
        arrow(ax, (x1, 4.0), (x2, 4.0))
        ax.text((x1 + x2) / 2, 4.18, text, ha="center", fontsize=7.5, color="#7f8c8d", style="italic")
    box(ax, 6.7, 1.8, 1.4, 1.1, "LightGBM", "\n" + auc("lgbm_84", r["metrics"]["lgbm"]["roc_auc"]), orange, 9)
    box(ax, 8.45, 1.8, 1.4, 1.1, "Random\nForest", "\n" + auc("rf_84", r["metrics"]["rf"]["roc_auc"]), orange, 9)
    box(ax, 10.2, 1.8, 1.6, 1.1, "XLM-RoBERTa\nlarge", "\n" + auc("thesis_design", r["headline"]["thesis_split"]), red, 9)
    ax.text(8.5, 3.17, "Source-mean\ncentring ↓", ha="center", va="center", fontsize=7.5, color=purple, style="italic", zorder=6)
    ax.text(11.75, 3.17, "Frozen encoder +\nMLP probe ↓", ha="center", va="center", fontsize=7.5, color=red, style="italic", zorder=6)
    box(ax, 7.5, 0.35, 3.8, 1.0, "Evaluation", "AUC-ROC · F1-Fake · MCC · Threshold optimisation", size=9)
    for x in (7.85, 9.15, 11.0):
        arrow(ax, (x, 3.5), (x, 2.9))
        arrow(ax, (x, 1.8), (9.4, 1.35))
    ax.set_title("Experimental Pipeline Overview", fontsize=12, fontweight="bold", pad=8, color="#2c3e50")
    fig.tight_layout(pad=0.3)
    return fig


def model_comparison(r: dict):
    names = list(CLASSICAL) + [TRANSFORMER]
    new = transformer_metrics(r)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Model Comparison on Test Set\n(Albanian Fake-News Detection — Source-Aware Split, n={len(r['label']):,})",
                 fontsize=14, fontweight="bold", y=1.01)
    for ax, (key, title, limits) in zip(axes.flat, (
            ("roc_auc", "ROC-AUC", (0, 1)), ("f1_macro", "F1-Macro", (0, 1)),
            ("balanced_accuracy", "Balanced Accuracy", (0, 1)), ("mcc", "MCC", (-0.5, 0.6)))):
        values = [r["metrics"][k][key] for k in CLASSICAL.values()] + [new[key]]
        ax.bar(range(len(names)), values, color=BAR_COLORS, edgecolor="white", linewidth=0.8)
        ax.set_ylim(limits)
        bar_labels(ax, range(len(names)), values, avoid=0.5 if key == "roc_auc" else None, size=8.5)
        if key == "roc_auc":
            ax.axhline(0.5, color=GREY, lw=1, ls=":")
            ax.text(1.5, 0.51, "random guessing (0.5)", ha="center", fontsize=8, color=GREY)
            means = [r["transformer"]["main"][m]["mean_50_splits"] for m in ("lgbm_84", "rf_84", "thesis_design")]
            ax.scatter((3.3, 4.3, 5.3), means, marker="D", s=52, color="white", edgecolors="black", linewidths=1.4, zorder=5,
                       label="mean AUC over 50 splits")
            ax.legend(fontsize=8.5, loc="upper left")
        if key == "mcc":
            ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11, fontweight="bold")
        clean(ax)
    fig.tight_layout()
    add_note(fig, r)
    return fig


CURVES = (("LightGBM", "#3498db", "-"), ("Random Forest", "#2ecc71", "--"), (TRANSFORMER, "#e74c3c", "-"))


def roc_curves(r: dict):
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, color, style in CURVES:
        fpr, tpr, _ = roc_curve(r["label"], r["prob"][name])
        ax.plot(fpr, tpr, color=color, lw=2.2, ls=style,
                label=f"{name}  (AUC = {roc_auc_score(r['label'], r['prob'][name]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random guessing  (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate", fontsize=12); ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves — Core Models\n({split_title(r)})", fontsize=12)
    ax.legend(fontsize=10, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    add_note(fig, r)
    return fig


def pr_curves(r: dict):
    y = r["label"]
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, color, style in CURVES:
        precision, recall, _ = precision_recall_curve(y, r["prob"][name])
        ax.plot(recall, precision, color=color, lw=2.2, ls=style,
                label=f"{name}  (AP = {average_precision_score(y, r['prob'][name]):.3f})")
    ax.axhline(y.mean(), color="black", lw=1, ls=":", alpha=0.5, label=f"Random baseline  (P = {y.mean():.2f})")
    ax.set_xlabel("Recall", fontsize=12); ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curves — Core Models\n({split_title(r)})", fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=10, loc="upper right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    add_note(fig, r)
    return fig


def confusion_matrices(r: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("LightGBM", "Random Forest")):
        key = CLASSICAL[name]
        threshold, published = r["thresholds"][key], r["metrics"][key]
        predicted = (r["prob"][name] >= threshold).astype(int)
        assert abs(f1_score(r["label"], predicted) - published["opt_f1_fake"]) < 1e-6, name
        cm = confusion_matrix(r["label"], predicted)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks((0, 1), LABELS); ax.set_yticks((0, 1), LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{name}\nAUC={published['roc_auc']:.3f}  F1-Fake={published['opt_f1_fake']:.3f}  t={threshold:.2f}")
    fig.suptitle(f"Confusion Matrices — Classical Models ({split_title(r)})", fontsize=13)
    fig.tight_layout()
    return fig


FEATURE_GROUPS = {"lex": ("Lexical", "#3498db"), "disc": ("Discourse", "#9b59b6"), "emo": ("Emotional", "#e74c3c"),
                  "cb": ("Clickbait", "#e67e22"), "read": ("Readability", "#1abc9c"), "evt": ("Event", "#f39c12"),
                  "cred": ("Credibility", "#95a5a6"), "lsa": ("LSA", "#2c3e50")}


def feature_importance(r: dict):
    top = r["importance"].sort_values("gain", ascending=False).head(20).iloc[::-1]
    groups = top["feature"].str.split("_").str[0]
    n_text = r["importance"]["feature"].str.startswith("lsa_").sum()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["gain"], color=[FEATURE_GROUPS[g][1] for g in groups], height=0.7)
    ax.set_xlabel("Split Gain (LightGBM)", fontsize=12)
    ax.set_title(f"Top 20 Feature Importances — LightGBM (Split Gain)\n{len(r['importance'])} features "
                 f"({len(r['importance']) - n_text} hand-crafted + {n_text} LSA)", fontsize=12)
    ax.legend(handles=[Patch(color=c, label=n) for g, (n, c) in FEATURE_GROUPS.items() if g in set(groups)],
              fontsize=9, loc="lower right")
    clean(ax, "x")
    fig.tight_layout()
    return fig


def per_seed(r: dict):
    y, s = r["label"], r["seeds"]
    test_auc = [roc_auc_score(y, p) for p in s["test"]]
    test_f1 = [f1_score(y, p >= 0.5) for p in s["test"]]
    names = [f"Seed {n}{'*' if inverted else ''}" for n, inverted in zip(s["seeds"], s["inverted"])]
    x = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"{TRANSFORMER}  ·  Per-Seed Results (source-aware split)", fontsize=13, fontweight="bold")
    for ax in (left, right):
        ax.set_ylim(0, 1)
        ax.set_xticks(x, names)
        clean(ax)
    left.bar(x - 0.2, s["val_auc"], 0.38, color=BLUE, label="Val AUC")
    left.bar(x + 0.2, test_auc, 0.38, color=RED, label="Test AUC")
    left.axhline(0.5, color=GREY, lw=1, ls=":", label="Random guessing")
    bar_labels(left, x - 0.2, s["val_auc"], avoid=0.5)
    bar_labels(left, x + 0.2, test_auc, avoid=0.5)
    left.text(0.02, 0.95, f"Ensemble test AUC = {r['headline']['thesis_split']:.3f}\n"
              f"Mean seed test AUC = {np.mean(test_auc):.3f} ± {np.std(test_auc, ddof=1):.3f}",
              transform=left.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round", fc="lightyellow"))
    left.set_ylabel("AUC"); left.set_title("Val vs Test AUC per Seed"); left.legend(loc="upper right")
    right.bar(x, test_f1, 0.5, color=RED)
    bar_labels(right, x, test_f1)
    right.set_ylabel("F1-Fake"); right.set_title("Test F1-Fake per Seed (threshold 0.5)")
    fig.text(0.5, -0.01, "* The validation AUC of this seed was below 0.5, so its predictions were inverted.",
             ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    add_note(fig, r, -0.04)
    return fig


def fifty_splits(r: dict):
    m = r["headline"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(m["per_split"], bins=np.arange(0.225, 0.7, 0.025), color=RED, edgecolor="white", linewidth=1.5)
    ax.axvline(0.5, color=GREY, ls=":", lw=1.5, label="Random guessing (0.5)")
    ax.axvline(m["mean_50_splits"], color="black", ls="--", lw=1.5,
               label=f"Mean ({m['mean_50_splits']:.3f} ± {m['sd_50_splits']:.3f})")
    ax.axvline(m["thesis_split"], color="#2679A0", lw=2, label=f"Thesis split ({m['thesis_split']:.3f})")
    ax.set_xlabel("Test AUC"); ax.set_ylabel("Number of splits")
    ax.set_title(f"{TRANSFORMER}  ·  Test AUC over {len(m['per_split'])} Cross-Source Splits", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9.5, loc="upper left")
    clean(ax)
    fig.tight_layout()
    return fig


SPLIT_MODELS = (("thesis_design", "XLM-R frozen, thesis design\n(paper headline)", RED),
                ("corrected", "XLM-R frozen, corrected", RED),
                ("selected", "Best of {n} new candidates,\nchosen on validation outlets", RED),
                ("lgbm_84", "LightGBM (published)", "#2679A0"),
                ("rf_84", "Random Forest (published)", "#1A6890"))


def fifty_splits_by_model(r: dict):
    """One dot per split, so that the spread is visible and not only the mean."""
    main, n = r["transformer"]["main"], len(r["transformer"]["candidates"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    offsets = np.random.default_rng(0).uniform(-0.2, 0.2, len(r["headline"]["per_split"]))
    for i, (key, _, color) in enumerate(SPLIT_MODELS):
        m = main[key]
        ax.scatter(m["per_split"], i + offsets, s=26, color=color, alpha=0.45, linewidths=0)
        ax.plot([m["mean_50_splits"]] * 2, [i - 0.33, i + 0.33], color="black", lw=2.5)
        ax.scatter(m["thesis_split"], i, marker="D", s=62, color="white", edgecolors="black", linewidths=1.6, zorder=4)
        ax.text(1.0, i, f"{m['mean_50_splits']:.3f} ± {m['sd_50_splits']:.3f}", va="center", fontsize=10)
    ax.axvline(0.5, color=GREY, ls=":", lw=1.5)
    ax.text(1.0, -0.62, "mean ± SD", fontsize=9, color=GREY)
    ax.set_yticks(range(len(SPLIT_MODELS)), [name.format(n=n) for _, name, _ in SPLIT_MODELS])
    ax.set_ylim(len(SPLIT_MODELS) - 0.5, -0.85); ax.set_xlim(0.1, 0.98)
    ax.set_xlabel("Test AUC on unseen sources")
    ax.set_title("The Same 50 Cross-Source Splits for Every Model", fontsize=12, fontweight="bold", pad=28)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GREY, alpha=0.6, label="one split"),
               plt.Line2D([], [], color="black", lw=2.5, label="mean"),
               plt.Line2D([], [], marker="D", ls="", mfc="white", mec="black", label="thesis split"),
               plt.Line2D([], [], color=GREY, ls=":", label="random guessing")]
    ax.legend(handles=handles, ncol=4, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    clean(ax, "x")
    fig.tight_layout()
    return fig


def architecture(r: dict):
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.8); ax.axis("off")
    orange, green, grey = "#e67e22", "#27ae60", "#7f8c8d"
    box(ax, 0.2, 2.3, 1.6, 1.2, "Article", "title + body\n(tokenised)", "#2980b9")
    box(ax, 2.2, 1.6, 2.4, 2.6, TRANSFORMER, "24 layers  |  1024-d\n(ALL weights FROZEN)", grey)
    ax.text(3.4, 4.5, "Frozen: no gradient updates", ha="center", fontsize=8, color=grey, style="italic")
    box(ax, 5.0, 2.3, 1.5, 1.2, "[CLS]\nembedding", "\n1024-d", "#8e44ad")
    box(ax, 6.85, 2.3, 2.0, 1.2, "Source-Mean\nCentring", "\nsubtract per-source\nmean (train)", orange)
    ax.text(7.85, 1.75, "Global mean for\nunseen sources", ha="center", fontsize=7.5, color=orange, style="italic")
    box(ax, 9.2, 2.3, 2.4, 1.2, "MLP Probe", "1024→256→2\nLayerNorm·GELU·Drop(0.3)", green)
    box(ax, 9.5, 0.5, 1.8, 0.9, "Output", "Real / Fake + P")
    ax.add_patch(FancyBboxPatch((9.1, 3.85), 2.6, 0.6, boxstyle="round,pad=0.08", facecolor="none", edgecolor=green, lw=1.5, ls="--"))
    ax.text(10.4, 4.15, f"× {len(r['seeds']['seeds'])} seeds  →  weighted ensemble", ha="center", va="center", fontsize=8, color=green, style="italic")
    for start, end in (((1.8, 2.9), (2.2, 2.9)), ((4.6, 2.9), (5.0, 2.9)), ((6.5, 2.9), (6.85, 2.9)),
                       ((8.85, 2.9), (9.2, 2.9)), ((10.4, 2.3), (10.4, 1.4))):
        arrow(ax, start, end)
    ax.set_title(f"{TRANSFORMER}  Frozen Probe Architecture", fontsize=12, fontweight="bold", pad=6, color="#2c3e50")
    fig.tight_layout(pad=0.3)
    return fig


# file name: (function, data shown)
FIGURE_LIST = {
    "pipeline_diagram": (pipeline, "AUC on the thesis split and mean over 50 splits; article, outlet and feature counts"),
    "xlm_architecture": (architecture, "Design of the transformer probe, no scores"),
    "model_comparison": (model_comparison, "Six models on the thesis split, with the mean AUC over 50 splits"),
    "roc_curves": (roc_curves, "Test predictions on the thesis split"),
    "pr_curves": (pr_curves, "Test predictions on the thesis split"),
    "confusion_matrices": (confusion_matrices, "LightGBM and Random Forest at their published thresholds"),
    "feature_importance_top20": (feature_importance, "LightGBM, split gain"),
    "transformer_per_seed": (per_seed, "Five seeds on the thesis split"),
    "transformer_50_splits": (fifty_splits, "Transformer test AUC on 50 splits"),
    "models_50_splits": (fifty_splits_by_model, "Three transformer results and the two published classical models on the same 50 splits"),
}


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = load_results()
    lines = ["# Figures", "", "Generated by `python scripts/make_figures.py` from saved results. Do not edit by hand.",
             "All scores are for outlets that are not in the training data.", "",
             "| File | Content |", "| --- | --- |"]
    for name, (draw, content) in FIGURE_LIST.items():
        fig = draw(results)
        fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        lines.append(f"| `{name}.png` | {content} |")
        print(f"{name}.png")
    (FIGURES / "FIGURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("Written to results/figures/")


if __name__ == "__main__":
    main()
