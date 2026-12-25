# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Evaluation module: loads saved predictions and computes all metrics.

Usage:
    python -m modeling.evaluate
    python -m modeling.evaluate --predictions modeling/checkpoints/test_predictions.pkl
"""
import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"
REPORTS_DIR = Path(__file__).parent.parent / "reports"

LABEL_NAMES = ["Real", "Fake"]
PRIMARY_MODEL = "soft_voting"   # model used for the per-article credibility output
DATA_DIR = Path(__file__).parent.parent / "data"

MODEL_DISPLAY = {
    "lr":           "Logistic Regression",
    "svc":          "LinearSVC",
    "lgbm":         "LightGBM",
    "rf":           "Random Forest",
    "lr_poly":      "LR + Poly Features",
    "roberta":      "XLM-RoBERTa-base (local)",
    "roberta_base": "XLM-RoBERTa-base (Kaggle)",
    "roberta_large":"XLM-RoBERTa-large (Kaggle)",
    "soft_voting":  "Soft Voting Ensemble",
    "stacking":     "Stacking Ensemble",
}


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return float(ece / len(y_true))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy":           float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy":  float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted":        float(f1_score(y_true, y_pred, average="weighted")),
        "f1_macro":           float(f1_score(y_true, y_pred, average="macro")),
        "f1_fake":            float(f1_score(y_true, y_pred, pos_label=1)),
        "f1_real":            float(f1_score(y_true, y_pred, pos_label=0)),
        "precision_fake":     float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_fake":        float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_real":     float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_real":        float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "roc_auc":            float(roc_auc_score(y_true, y_prob)),
        "avg_precision":      float(average_precision_score(y_true, y_prob)),
        "mcc":                float(matthews_corrcoef(y_true, y_pred)),
        "brier_score":        float(brier_score_loss(y_true, y_prob)),
        "ece":                expected_calibration_error(y_true, y_prob),
        "confusion_matrix":   cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=LABEL_NAMES, output_dict=True
        ),
    }


def evaluate_all(
    predictions: dict,
    y_true: np.ndarray,
    best_thresholds: Optional[dict] = None,
) -> dict[str, dict]:
    all_metrics = {}
    for model_name, probs in predictions.items():
        if not isinstance(probs, np.ndarray):
            continue
        # Default threshold
        preds_default = probs.argmax(axis=1)
        metrics_default = compute_metrics(y_true, preds_default, probs[:, 1])

        # Optimised threshold
        opt_t = best_thresholds.get(model_name, {}).get("threshold", 0.5) if best_thresholds else 0.5
        preds_opt = (probs[:, 1] >= opt_t).astype(int)
        metrics_opt = compute_metrics(y_true, preds_opt, probs[:, 1])

        all_metrics[model_name] = {
            **metrics_default,
            "opt_threshold": float(opt_t),
            "opt_f1_fake":   float(metrics_opt["f1_fake"]),
            "opt_f1_macro":  float(metrics_opt["f1_macro"]),
            "opt_accuracy":  float(metrics_opt["accuracy"]),
        }
        _log_metrics(model_name, all_metrics[model_name])
    return all_metrics


def _log_metrics(name: str, m: dict) -> None:
    disp = MODEL_DISPLAY.get(name, name)
    logger.info(
        "%-35s | Acc=%.4f | F1w=%.4f | F1-fake=%.4f (opt=%.4f@t=%.2f) | AUC=%.4f | MCC=%.4f | ECE=%.4f",
        disp, m["accuracy"], m["f1_weighted"], m["f1_fake"],
        m.get("opt_f1_fake", 0), m.get("opt_threshold", 0.5),
        m["roc_auc"], m["mcc"], m["ece"],
    )


def mcnemar_tests(
    predictions: dict,
    y_true: np.ndarray,
    best_thresholds: dict,
    reference: Optional[str] = None,
) -> dict:
    """
    Pairwise McNemar test: reference model vs every other model.
    reference defaults to the model with highest F1-weighted.
    Returns {model_name: {p_value, n01, n10, significant}}.
    """
    from scipy.stats import chi2

    valid = {k: v for k, v in predictions.items() if isinstance(v, np.ndarray)}
    if not valid:
        return {}

    if reference is None or reference not in valid:
        # Pick model with most correct predictions as reference
        reference = max(
            valid,
            key=lambda k: (predictions[k].argmax(axis=1) == y_true).sum(),
        )

    t_ref = best_thresholds.get(reference, {}).get("threshold", 0.5)
    preds_ref = (predictions[reference][:, 1] >= t_ref).astype(int)
    correct_ref = preds_ref == y_true

    results = {}
    for name, probs in valid.items():
        if name == reference:
            continue
        t = best_thresholds.get(name, {}).get("threshold", 0.5)
        preds = (probs[:, 1] >= t).astype(int)
        correct = preds == y_true
        n01 = int(( correct_ref & ~correct).sum())  # ref correct, other wrong
        n10 = int((~correct_ref &  correct).sum())  # ref wrong, other correct
        denom = n01 + n10
        if denom == 0:
            p_val = 1.0
        else:
            # McNemar with continuity correction
            stat = (abs(n01 - n10) - 1.0) ** 2 / denom
            p_val = float(1.0 - chi2.cdf(stat, df=1))
        results[name] = {
            "p_value":     round(p_val, 4),
            "n01":         n01,
            "n10":         n10,
            "significant": p_val < 0.05,
        }
        logger.info(
            "McNemar  %s vs %s | p=%.4f  n01=%d n10=%d  (%s)",
            reference, name, p_val, n01, n10,
            "SIGNIFICANT" if p_val < 0.05 else "ns",
        )
    results["_reference"] = reference
    return results


def load_loso_results() -> Optional[dict]:
    """Load LOSO results JSON produced by modeling/loso.py."""
    for fname in ("loso_results.json", "loso_results_albania.json"):
        path = REPORTS_DIR / fname
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def plot_confusion_matrices(metrics: dict, predictions: dict, y_true: np.ndarray, best_thresholds: dict) -> None:
    n = len(metrics)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten()
    for ax, (name, m) in zip(axes, metrics.items()):
        t = best_thresholds.get(name, {}).get("threshold", 0.5)
        preds = (predictions[name][:, 1] >= t).astype(int)
        cm = confusion_matrix(y_true, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        disp = MODEL_DISPLAY.get(name, name)
        ax.set_title(f"{disp}\nF1-fake={m['opt_f1_fake']:.3f} (t={t:.2f})", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axes[n:]:
        ax.axis("off")
    plt.suptitle("Confusion Matrices (optimised threshold)", fontsize=13, y=1.01)
    plt.tight_layout()
    _save("confusion_matrices.png")


def plot_roc_curves(y_true: np.ndarray, predictions: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10.colors
    for i, (name, probs) in enumerate(predictions.items()):
        if not isinstance(probs, np.ndarray): continue
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        auc = roc_auc_score(y_true, probs[:, 1])
        ax.plot(fpr, tpr, color=colors[i % 10], lw=2, label=f"{MODEL_DISPLAY.get(name, name)} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curves"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); _save("roc_curves.png")


def plot_pr_curves(y_true: np.ndarray, predictions: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.tab10.colors
    for i, (name, probs) in enumerate(predictions.items()):
        if not isinstance(probs, np.ndarray): continue
        prec, rec, _ = precision_recall_curve(y_true, probs[:, 1])
        ap = average_precision_score(y_true, probs[:, 1])
        ax.plot(rec, prec, color=colors[i % 10], lw=2, label=f"{MODEL_DISPLAY.get(name, name)} (AP={ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curves")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); _save("pr_curves.png")


def plot_calibration_curves(y_true: np.ndarray, predictions: dict) -> None:
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10.colors
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for i, (name, probs) in enumerate(predictions.items()):
        if not isinstance(probs, np.ndarray): continue
        frac_pos, mean_pred = calibration_curve(y_true, probs[:, 1], n_bins=10)
        ax.plot(mean_pred, frac_pos, "s-", color=colors[i % 10],
                label=f"{MODEL_DISPLAY.get(name, name)}", lw=1.5, ms=5)
    ax.set(xlabel="Mean Predicted Probability", ylabel="Fraction of Positives",
           title="Calibration Curves (Reliability Diagrams)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); _save("calibration_curves.png")


def plot_threshold_sweep(y_true: np.ndarray, predictions: dict) -> None:
    from sklearn.metrics import f1_score as _f1, precision_score as _prec, recall_score as _rec
    thresholds = np.arange(0.1, 0.91, 0.01)
    n = len([k for k, v in predictions.items() if isinstance(v, np.ndarray)])
    cols = min(3, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4 * rows))
    axes = np.array(axes).flatten()
    idx = 0
    for name, probs in predictions.items():
        if not isinstance(probs, np.ndarray): continue
        ax = axes[idx]; idx += 1
        f1s = [_f1(y_true, (probs[:, 1] >= t).astype(int), pos_label=1, zero_division=0) for t in thresholds]
        precs = [_prec(y_true, (probs[:, 1] >= t).astype(int), pos_label=1, zero_division=0) for t in thresholds]
        recs  = [_rec( y_true, (probs[:, 1] >= t).astype(int), pos_label=1, zero_division=0) for t in thresholds]
        ax.plot(thresholds, f1s,   label="F1-fake",    lw=2)
        ax.plot(thresholds, precs, label="Precision",  lw=1.5, linestyle="--")
        ax.plot(thresholds, recs,  label="Recall",     lw=1.5, linestyle=":")
        best_t = thresholds[int(np.argmax(f1s))]
        ax.axvline(best_t, color="red", lw=1, linestyle="--", alpha=0.6)
        ax.set_title(MODEL_DISPLAY.get(name, name), fontsize=10)
        ax.set_xlabel("Threshold"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    for ax in axes[idx:]:
        ax.axis("off")
    plt.suptitle("Threshold Sweep — Precision / Recall / F1-fake", fontsize=13, y=1.01)
    plt.tight_layout(); _save("threshold_sweep.png")


def plot_metrics_comparison(metrics: dict) -> None:
    metric_keys  = ["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro", "roc_auc", "mcc"]
    display_names = [MODEL_DISPLAY.get(k, k) for k in metrics]
    df = pd.DataFrame(
        {k: [metrics[m][k] for m in metrics] for k in metric_keys},
        index=display_names,
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(display_names)); width = 0.13
    for i, col in enumerate(metric_keys):
        ax.bar(x + i * width, df[col], width, label=col.replace("_", " ").title())
    ax.set_xticks(x + width * (len(metric_keys) - 1) / 2)
    ax.set_xticklabels(display_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_title("Model Comparison – Key Metrics", fontsize=14)
    ax.set_ylabel("Score"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); _save("model_comparison.png")


def _save(filename: str) -> None:
    path = REPORTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved %s", path)


def export_article_predictions(
    predictions: dict,
    y_true: np.ndarray,
    best_thresholds: dict,
    primary_model: str = PRIMARY_MODEL,
) -> Optional[pd.DataFrame]:
    """
    Save a per-article CSV with predicted label and confidence score, then
    print a short sample to stdout.

    confidence = P(predicted class): always reflects the assigned label.
      Fake (72%) → model is 72% confident this article is fake.
      Real (85%) → model is 85% confident this article is real.
    """
    model = primary_model if primary_model in predictions else next(
        (m for m in predictions if isinstance(predictions[m], np.ndarray)), None
    )
    if model is None:
        logger.warning("No valid predictions found for article export")
        return None

    probs      = predictions[model]
    t          = best_thresholds.get(model, {}).get("threshold", 0.5)
    fake_prob  = probs[:, 1]
    pred_label = (fake_prob >= t).astype(int)
    # Confidence = probability of the predicted class, not always P(fake)
    confidence = np.where(pred_label == 1, fake_prob, 1.0 - fake_prob).round(4)
    pred_name  = np.where(pred_label == 1, "Fake", "Real")
    true_name  = np.where(y_true     == 1, "Fake", "Real")

    df_out = pd.DataFrame({
        "prediction":  [f"{lbl} ({c:.0%})" for lbl, c in zip(pred_name, confidence)],
        "true_label":  true_name,
        "correct":     pred_label == y_true,
    })

    out_path = REPORTS_DIR / "article_predictions.csv"
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(
        "Article predictions saved → %s  (model=%s, threshold=%.2f)",
        out_path, MODEL_DISPLAY.get(model, model), t,
    )

    # Print 10-row sample
    print(f"\n{'#':<5}  {'Prediction':<15}  {'True':<5}  OK")
    print("-" * 40)
    for i, row in df_out.head(10).iterrows():
        ok = "✓" if row["correct"] else "✗"
        print(f"{i:<5}  {row['prediction']:<15}  {row['true_label']:<5}  {ok}")
    print(f"\n→ Full results: {out_path}\n")
    return df_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(CHECKPOINTS_DIR / "test_predictions.pkl"))
    parser.add_argument("--labels",      default=str(CHECKPOINTS_DIR / "y_test.npy"))
    parser.add_argument("--thresholds",  default=str(CHECKPOINTS_DIR / "best_thresholds.json"))
    args = parser.parse_args()

    with open(args.predictions, "rb") as f:
        predictions = pickle.load(f)
    y_true = np.load(args.labels)

    best_thresholds = {}
    if Path(args.thresholds).exists():
        with open(args.thresholds) as f:
            best_thresholds = json.load(f)

    metrics = evaluate_all(predictions, y_true, best_thresholds)
    export_article_predictions(predictions, y_true, best_thresholds)

    plot_confusion_matrices(metrics, predictions, y_true, best_thresholds)
    plot_roc_curves(y_true, predictions)
    plot_pr_curves(y_true, predictions)
    plot_calibration_curves(y_true, predictions)
    plot_threshold_sweep(y_true, predictions)
    plot_metrics_comparison(metrics)

    # Merge CV results if available
    cv_path = CHECKPOINTS_DIR / "cv_results.json"
    if cv_path.exists():
        with open(cv_path) as f:
            cv_results = json.load(f)
        for name, cv in cv_results.items():
            if name in metrics:
                metrics[name]["cv_f1_weighted_mean"] = cv.get("f1_weighted_mean")
                metrics[name]["cv_f1_weighted_std"]  = cv.get("f1_weighted_std")
                metrics[name]["cv_roc_auc_mean"]     = cv.get("roc_auc_mean")
                metrics[name]["cv_roc_auc_std"]      = cv.get("roc_auc_std")

    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved → %s", REPORTS_DIR / "metrics.json")

    # McNemar pairwise significance tests
    mcnemar = mcnemar_tests(predictions, y_true, best_thresholds)
    if mcnemar:
        ref = mcnemar.pop("_reference", "?")
        logger.info("McNemar reference model: %s", MODEL_DISPLAY.get(ref, ref))
        with open(REPORTS_DIR / "mcnemar.json", "w") as f:
            json.dump({"reference": ref, "tests": mcnemar}, f, indent=2)

    # LOSO results (if available)
    loso_data = load_loso_results()
    if loso_data is not None:
        pooled = loso_data.get("pooled", {})
        for model_name, p in pooled.items():
            logger.info(
                "LOSO %-8s  AUC=%.4f  eff_AUC=%.4f  F1-fake=%.4f  (n=%d)",
                model_name, p.get("pooled_auc", 0), p.get("pooled_eff_auc", 0),
                p.get("pooled_f1_fake", 0), p.get("n", 0),
            )
    else:
        logger.info("No LOSO results found — run `python -m modeling.loso` to generate them.")

    print(f"\nEvaluation complete. Reports → {REPORTS_DIR}")
    return metrics


if __name__ == "__main__":
    main()
