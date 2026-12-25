# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Write text files that match the source-aware feature files, so modeling/train.py can run.

Why: data/datasets_v5/features_*.csv use a split by news outlet, but the text files next to
them (transformer_*.csv) use a random article split. train.py joins the two by row number and
stops with a dimension error. This script rebuilds the text files from loso_full.csv in the
same rows and order as the feature files. Nothing under data/datasets_v5 is changed.

Usage:
    python scripts/prepare_classical_data.py
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "datasets_v5"
OUTPUT_DIR = ROOT / "build" / "classical" / "data"
SPLITS = ("train", "val", "test")
TEXT_COLUMNS = ["title", "content", "label", "source", "odate"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def aligned_text(full: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Return the articles of `full` in the row order of `features`, or raise if they differ."""
    text = full[full["source"].isin(features["source"].unique())].reset_index(drop=True)
    if len(text) != len(features):
        raise ValueError(f"{len(text)} text rows but {len(features)} feature rows")
    # Every shared column (label, source, date and all features) must match row by row.
    pd.testing.assert_frame_equal(text[features.columns], features, check_exact=False, rtol=1e-9)
    return text


def prepare(source_dir: Path = SOURCE_DIR, output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    full = read_csv(source_dir / "loso_full.csv")
    for split in SPLITS:
        features = read_csv(source_dir / f"features_{split}.csv")
        text = aligned_text(full, features)
        # train.py expects these exact file names in one folder.
        text[TEXT_COLUMNS].to_csv(
            output_dir / f"transformer_{split}.csv", index=False, encoding="utf-8-sig"
        )
        shutil.copyfile(source_dir / f"features_{split}.csv", output_dir / f"features_{split}.csv")
        print(f"{split:<5} {len(text):>5} articles, {text['source'].nunique():>2} outlets: aligned")
    shutil.copyfile(source_dir / "loso_full.csv", output_dir / "loso_full.csv")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(f"Written to {prepare(output_dir=args.output_dir)}")


if __name__ == "__main__":
    main()
