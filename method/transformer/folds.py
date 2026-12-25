# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Frozen source-disjoint folds, shared by the transformer and the classical models.

    python -m transformer.folds        builds data/v2/folds.json

Outer folds (no outlet is in two parts of the same fold):
    thesis               the split of features_{train,val,test}.csv
    split_00 .. split_49 the same function with 50 seeds (one of them equals thesis)
    loso_00 .. loso_28   one held-out outlet each, outlets with at least 20 articles

Every outer fold also has 5 inner folds for choosing settings. They are built only from the
outer training and validation outlets, so a test outlet can never be in them.

Rows are positions (0 to 11960) in data/datasets_v5/loso_full.csv.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "data" / "datasets_v5"
V2 = ROOT / "data" / "v2"
FOLDS_FILE = V2 / "folds.json"

SPLIT_SEEDS = range(50)      # example values: the original seeds are not published
THESIS_SEED = 0              # the same
THESIS_SIZES = {"train": (6966, 19), "val": (2190, 5), "test": (2805, 7)}  # articles, outlets
MIN_ARTICLES = 20
N_INNER = 5
PARTS = ("train", "val", "test")


# ---------- loading ----------
def load_corpus() -> pd.DataFrame:
    """The 11,961 articles in their frozen order. The index is the row number."""
    cols = ["source", "label", "country", "pub_date", "title", "content"]
    d = pd.read_csv(V5 / "loso_full.csv", encoding="utf-8-sig", usecols=cols, low_memory=False)[cols]
    d["title"] = d.title.fillna("").astype(str)
    d["content"] = d.content.fillna("").astype(str)
    return d


def corpus_fingerprint(d: pd.DataFrame) -> str:
    """SHA-256 of the corpus rows. Ignores whitespace, because Git changes line endings."""
    h = hashlib.sha256()
    for row in zip(d.source, d.label, d.title, d.content):
        h.update(" ".join("|".join(map(str, row)).split()).encode("utf-8") + b"\n")
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_folds() -> dict:
    """The whole folds.json file."""
    return json.loads(FOLDS_FILE.read_text(encoding="utf-8"))


def fold_ids(protocol: str) -> list[str]:
    """Fold names for protocol 'thesis' (1), 'splits' (50) or 'loso' (29)."""
    return [k for k, f in load_folds()["folds"].items() if f["protocol"] == protocol]


def outer_rows(fold_id: str) -> dict[str, np.ndarray]:
    """{'train', 'val', 'test'} -> row numbers. 'val' is empty for LOSO folds."""
    return {p: np.array(r, dtype=int) for p, r in load_folds()["folds"][fold_id]["rows"].items()}


def inner_rows(fold_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Five (train_rows, val_rows) pairs for choosing settings. They never contain test outlets."""
    source = row_sources()
    return [tuple(np.flatnonzero(np.isin(source, inner[p])) for p in ("train", "val"))
            for inner in load_folds()["folds"][fold_id]["inner"]]


def row_sources() -> np.ndarray:
    """Outlet name of every row."""
    f = load_folds()
    return np.array(list(f["outlets"]))[f["row_outlet"]]


def row_labels() -> np.ndarray:
    """Label of every row (0 = reliable outlet, 1 = unreliable outlet)."""
    f = load_folds()
    return np.array([o["label"] for o in f["outlets"].values()])[f["row_outlet"]]


# ---------- building ----------
def _source_split(d: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Same function and arguments as pipeline/main.py."""
    from pipeline.split import source_aware_split
    parts = source_aware_split(d.assign(row=d.index), val_size=0.15, test_size=0.20,
                               random_state=seed, country_col="country")
    return {p: part.row.to_numpy() for p, part in zip(PARTS, parts)}


def _inner_folds(outlets: dict, pool: list[str], seed: int) -> list[dict]:
    """Deal the outlets of each label into 5 groups of similar size; each group is validation once."""
    rng = np.random.default_rng(seed)
    groups = [[] for _ in range(N_INNER)]
    for label in (0, 1):
        names = sorted((s for s in pool if outlets[s]["label"] == label),
                       key=lambda s: (-outlets[s]["articles"], s))
        for i in range(0, len(names), N_INNER):
            block = names[i:i + N_INNER]
            for g, s in zip(rng.permutation(N_INNER), block):
                groups[g].append(s)
    return [{"train": sorted(set(pool) - set(g)), "val": sorted(g)} for g in groups]


def _make_fold(d, outlets, protocol, seed, rows) -> dict:
    names = {p: sorted(d.source[r].unique()) for p, r in rows.items()}
    return {"protocol": protocol, "seed": seed, "outlets": names,
            "rows": {p: r.tolist() for p, r in rows.items()},
            "inner": _inner_folds(outlets, sorted(names["train"] + names["val"]), seed)}


def check_fold(d: pd.DataFrame, fold: dict) -> None:
    """Stop with an error if an outlet is shared or a part lacks one of the labels."""
    train, val, test = (set(d.source[fold["rows"][p]]) for p in PARTS)
    assert not (train & val or train & test or val & test), "shared outlet"
    for p in PARTS:
        assert set(fold["outlets"][p]) == set(d.source[fold["rows"][p]])
    if fold["protocol"] != "loso":
        assert all(d.label[fold["rows"][p]].nunique() == 2 for p in PARTS)
    label = d.groupby("source").label.first()
    held = [s for inner in fold["inner"] for s in inner["val"]]
    assert sorted(held) == sorted(train | val), "every training outlet is inner validation once"
    for inner in fold["inner"]:
        a, b = set(inner["train"]), set(inner["val"])
        assert not a & b and a | b == train | val and not (a | b) & test
        assert label[list(a)].nunique() == 2 and label[list(b)].nunique() == 2


def build() -> dict:
    d = load_corpus()
    assert len(d) == 11961 and d.source.nunique() == 31
    assert (d.groupby("source").label.nunique() == 1).all()
    outlets = {s: {"label": int(g.label.iloc[0]), "country": g.country.iloc[0], "articles": len(g)}
               for s, g in d.groupby("source")}

    folds = {}
    rows = _source_split(d, THESIS_SEED)
    for p, (n, m) in THESIS_SIZES.items():
        ref = pd.read_csv(V5 / f"features_{p}.csv", encoding="utf-8-sig", usecols=["source", "label", "odate"])
        same = d.loc[rows[p]].reset_index(drop=True)
        assert (len(same), same.source.nunique()) == (n, m)
        assert ref.source.equals(same.source) and ref.label.equals(same.label)
        assert ref.odate.equals(same.pub_date)
    folds["thesis"] = _make_fold(d, outlets, "thesis", THESIS_SEED, rows)

    for seed in SPLIT_SEEDS:
        folds[f"split_{seed:02d}"] = _make_fold(d, outlets, "splits", seed, _source_split(d, seed))

    big = sorted(s for s, o in outlets.items() if o["articles"] >= MIN_ARTICLES)
    keep = d.source.isin(big)
    for i, s in enumerate(big):
        rows = {"train": np.flatnonzero(keep & (d.source != s)), "val": np.array([], dtype=int),
                "test": np.flatnonzero(d.source == s)}
        folds[f"loso_{i:02d}"] = {"held_out": s, **_make_fold(d, outlets, "loso", 1000 + i, rows)}

    for fold in folds.values():
        check_fold(d, fold)
    return {"corpus": "data/datasets_v5/loso_full.csv", "corpus_fingerprint": corpus_fingerprint(d),
            "outlets": outlets, "row_outlet": d.source.map({s: i for i, s in enumerate(outlets)}).tolist(),
            "folds": folds}


def main() -> None:
    V2.mkdir(parents=True, exist_ok=True)
    f = build()
    data = json.dumps(f, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    FOLDS_FILE.write_bytes(data)
    for p, r in f["folds"]["thesis"]["rows"].items():
        print(f"thesis {p}: {len(r)} articles, {len(f['folds']['thesis']['outlets'][p])} outlets")
    print(f"{len(f['folds'])} folds, no shared outlets. {FOLDS_FILE.name} sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
