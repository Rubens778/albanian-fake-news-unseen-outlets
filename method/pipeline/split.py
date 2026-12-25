# METHOD CODE. Runs here on any table with outlets and labels, see tests/. The original call needs the
# article data, which is not in this repository. See method/README.md.
"""
Source-aware train / validation / test split.

WHY THIS IS NECESSARY
─────────────────────
Every source in this dataset is 100% one class (label=0 or label=1).
A naive article-level random split leaks source identity into train AND
test simultaneously — models trivially learn "articles from source X →
label Y" without learning to detect fake news at all.

This module splits at the SOURCE level:
  1. Collect unique sources with their labels.
  2. Stratified-split sources into train / val / test sets.
  3. Map each source's articles to the corresponding split.

Guarantees:
  · No source appears in more than one split.
  · Label proportions are approximately preserved in every split.
  · A split report is logged showing article and source counts per split.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)


def source_aware_split(
    df: pd.DataFrame,
    val_size: float = 0.10,
    test_size: float = 0.15,
    random_state: int = 0,
    source_col: str = "source",
    label_col: str = "label",
    country_col: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split *df* into (train_df, val_df, test_df) at the source level.

    Parameters
    ----------
    val_size    : fraction of the full dataset reserved for validation
    test_size   : fraction reserved for test
    country_col : if provided, stratify on label×country so both val and test
                  contain a mix of countries, preventing geographic confounds
    """
    if source_col not in df.columns:
        raise ValueError(
            f"Column '{source_col}' not found. "
            "Cannot do source-aware split without source information."
        )

    # One row per source — each source has exactly one label
    meta_cols = [source_col, label_col]
    if country_col and country_col in df.columns:
        meta_cols.append(country_col)
    sources = (
        df[meta_cols]
        .drop_duplicates(source_col)
        .reset_index(drop=True)
    )
    X_src = sources[source_col].values
    y_src = sources[label_col].values

    # Combined stratification variable: label × country prevents all-one-country splits
    if country_col and country_col in df.columns:
        y_strat = (sources[label_col].astype(str) + "_" + sources[country_col].astype(str)).values
        logger.info("Stratifying on label×country: %s",
                    dict(zip(*np.unique(y_strat, return_counts=True))))
    else:
        y_strat = y_src

    n_sources = len(X_src)
    if n_sources < 4:
        raise ValueError(
            f"Only {n_sources} unique sources — too few for a 3-way split."
        )
    for cls in np.unique(y_src):
        n_cls = int((y_src == cls).sum())
        if n_cls < 3:
            raise ValueError(
                f"Label {cls} has only {n_cls} sources — need ≥3 to appear in "
                f"train, val, and test simultaneously."
            )

    # ── split off test sources ────────────────────────────────────────────────
    sss_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_val_idx, test_idx = next(sss_test.split(X_src, y_strat))
    test_sources   = set(X_src[test_idx])
    tv_src         = X_src[train_val_idx]
    tv_strat       = y_strat[train_val_idx]

    # ── split train_val into train and val ───────────────────────────────────
    val_frac_of_remaining = val_size / (1.0 - test_size)
    val_frac_of_remaining = min(val_frac_of_remaining, 0.9)  # guard edge cases

    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=val_frac_of_remaining, random_state=random_state
    )
    train_idx_2, val_idx_2 = next(sss_val.split(tv_src, tv_strat))
    train_sources = set(tv_src[train_idx_2])
    val_sources   = set(tv_src[val_idx_2])

    # ── guarantee every label×country stratum appears in test ─────────────────
    # StratifiedShuffleSplit rounds very small strata (e.g. 3 Kosovo-fake sources)
    # down to 0 in test. Post-process: for any strata missing from test that still
    # have ≥ 2 sources in train, move the second-largest source to test (keeps the
    # largest for training coverage while giving test a reasonably-sized sample).
    if country_col and country_col in df.columns:
        src_size = df.groupby(source_col).size().to_dict()
        for strat_val in np.unique(y_strat):
            strat_src = set(X_src[y_strat == strat_val])
            in_test   = strat_src & test_sources
            in_train  = strat_src & train_sources
            if len(in_test) == 0 and len(in_train) >= 2:
                moved = sorted(in_train, key=lambda s: src_size.get(s, 0))[-2]
                train_sources.remove(moved)
                test_sources.add(moved)
                logger.info(
                    "Coverage fix: '%s' (n=%d) moved train→test to cover strat=%s",
                    moved, src_size.get(moved, 0), strat_val,
                )

    # ── guarantee ≥2 sources per label in val ────────────────────────────────
    src_label = dict(zip(X_src, y_src))
    src_n     = df.groupby(source_col).size().to_dict()
    for lbl, lbl_name in [(0, "real"), (1, "fake")]:
        val_count = sum(1 for s in val_sources if src_label.get(s, 0) == lbl)
        if val_count < 2:
            train_lbl = sorted(
                [s for s in train_sources if src_label.get(s, 0) == lbl],
                key=lambda s: src_n.get(s, 0),
            )
            if len(train_lbl) >= 4:
                moved = train_lbl[len(train_lbl) // 2]
                train_sources.remove(moved)
                val_sources.add(moved)
                logger.info(
                    "Val balance: '%s' moved train→val (now ≥2 %s sources in val)",
                    moved, lbl_name,
                )

    # ── assign articles ────────────────────────────────────────────────────────
    def _assign(src: str) -> str:
        if src in train_sources:
            return "train"
        if src in val_sources:
            return "val"
        return "test"

    df = df.copy()
    df["_split"] = df[source_col].map(_assign)

    train_df = df[df["_split"] == "train"].drop(columns="_split").reset_index(drop=True)
    val_df   = df[df["_split"] == "val"  ].drop(columns="_split").reset_index(drop=True)
    test_df  = df[df["_split"] == "test" ].drop(columns="_split").reset_index(drop=True)

    _log_split(train_df, val_df, test_df, label_col, source_col)
    return train_df, val_df, test_df


def _log_split(train_df, val_df, test_df, label_col, source_col):
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n       = len(split_df)
        n_src   = split_df[source_col].nunique() if source_col in split_df.columns else "?"
        n_real  = (split_df[label_col] == 0).sum()
        n_fake  = (split_df[label_col] == 1).sum()
        country_info = ""
        if "country" in split_df.columns:
            per_country = split_df.groupby("country")[label_col].value_counts().to_dict()
            country_info = f" | {per_country}"
        logger.info(
            "Split %-6s | articles=%5d | sources=%2s | Real=%d (%.1f%%) Fake=%d (%.1f%%)%s",
            name, n, n_src,
            n_real, 100 * n_real / max(n, 1),
            n_fake, 100 * n_fake / max(n, 1),
            country_info,
        )


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir,
) -> None:
    """Save each split as a CSV."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(  out_dir / "val.csv",   index=False, encoding="utf-8-sig")
    test_df.to_csv( out_dir / "test.csv",  index=False, encoding="utf-8-sig")
    logger.info("Splits saved to %s", out_dir)
