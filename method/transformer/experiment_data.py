# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""The exact text and folds used by the transformer experiments.

    python -m transformer.experiment_data      writes build/transformer/data.json (32 MB, not in Git)
                                               and random_split.json; stops if the SHA-256 of
                                               data.json is not that of the original experiments

There are two generations of experiments and three texts:

    thesis_text    December, "thesis design": the article as published, cut at a copyright sign.
    plain_text     December, "corrected": [MEDIA] and each outlet's repeated header and footer removed.
    masked_text    new experiments: plain_text without URLs and without the names of the 31 outlets,
                   title cut at 300 and body at 4,000 characters.

None of them is the text of transformer/data.py, which was written later and has never been used to
train a model. Differences: data.py replaces names with tokens such as [OUTLET], here they are simply
deleted; data.py also covers emails, phone numbers, handles, bylines, credits and media outside the
31 outlets; its footer search tolerates small differences, this one needs identical characters.
As a result 42 of 11,961 articles in this text still contain the name of their own outlet (0 in data.py).

Folds: the thesis split and the 50 splits are those of data/v2/folds.json. LOSO folds have the same
test outlets, but here two real and two fake whole outlets are taken out of training for validation.
No step uses a label, except that these validation outlets are drawn per class.
"""
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from transformer.folds import MIN_ARTICLES, ROOT, V5, fold_ids, load_corpus, outer_rows

WORK = ROOT / "build" / "transformer"          # large files that can be regenerated; ignored by Git
DATA_FILE = WORK / "data.json"
DATA_SHA256 = "56090cb84dcb80030bc9a5a83980f4e81a79e5019d8c8c27648c9c87426d574c"
RANDOM_FILE = WORK / "random_split.json"       # row numbers of the old article-level split, only for controls


# ---------- text ----------
def cut_at_copyright(text: str) -> str:
    """clean_content() of the first version, unchanged."""
    for marker in ("©", "Copyright", "Të drejtat", "Te drejtat"):
        position = text.find(marker)
        if position > 150:
            return text[:position].strip()
    return text.strip()


def thesis_text(d: pd.DataFrame) -> list[str]:
    return d.content.map(cut_at_copyright).tolist()


def _repeated_edge(texts: list[str], end: bool, share=0.1, min_len=20, max_len=1500) -> str | None:
    """Longest ending (or beginning) shared by many articles of one outlet.

    Found at 20 characters, then grown for as long as 97% of the articles that had it still have it.
    """
    def most_common(k):
        edges = Counter(t[-k:] if end else t[:k] for t in texts if len(t) > k)
        return max(edges.items(), key=lambda item: item[1], default=("", 0))

    best, first_count = most_common(min_len)
    if first_count < max(5, share * len(texts)):
        return None
    for k in range(min_len + 1, max_len + 1):
        edge, count = most_common(k)
        if count < 0.97 * first_count:
            break
        best = edge
    return best


def plain_text(d: pd.DataFrame) -> list[str]:
    """Articles without [MEDIA] and without each outlet's repeated header and footer."""
    text = d.content.str.replace("[MEDIA]", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()
    for source in sorted(d.source.unique()):
        rows = (d.source == source).to_numpy()
        current = text[rows].tolist()
        if len(current) < MIN_ARTICLES:
            continue
        for end in (True, False):
            for _ in range(8):
                edge = _repeated_edge(current, end)
                if edge is None:
                    break
                if end:
                    current = [t[:-len(edge)].strip() if t.endswith(edge) else t for t in current]
                else:
                    current = [t[len(edge):].strip() if t.startswith(edge) else t for t in current]
        text[rows] = current
    return text.map(cut_at_copyright).tolist()


def _outlet_pattern(outlets) -> re.Pattern:
    """URLs and the spellings of the outlet names, with or without a domain ending."""
    names = set()
    for outlet in outlets:
        short = re.sub(r" (Albania|Kosovo|Kosova)$", "", outlet)
        names |= {outlet, short, short.replace(" ", ""), short.replace(".net", "")}
    names |= {name.upper() for name in names}
    # The original adds a few special spellings of two outlets here.
    options = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    return re.compile(rf"(?:https?://|www\.)\S+|\b(?:{options})(?:\.(?:al|com|net|info|org|tv))?\b")


def masked_text(d: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(titles, bodies) of the new experiments."""
    pattern = _outlet_pattern(d.source.unique())

    def mask(t):
        return re.sub(r"\s+", " ", pattern.sub(" ", t)).strip()
    return [mask(t)[:300] for t in d.title], [mask(t)[:4000] for t in plain_text(d)]


# ---------- folds ----------
def hold_out_outlets(d: pd.DataFrame, rows: np.ndarray, seed: int, per_class=2, min_articles=100):
    """Take whole outlets, two real and two fake, out of the training rows: (train rows, validation rows)."""
    part = d.iloc[rows]
    outlets = part.groupby("source").label.agg(["first", "size"])
    rng = np.random.default_rng(seed)
    chosen = [s for label in (0, 1) for s in rng.choice(
        sorted(outlets.index[(outlets["first"] == label) & (outlets["size"] >= min_articles)]), per_class, replace=False)]
    is_val = part.source.isin(chosen).to_numpy()
    return rows[~is_val], rows[is_val]


def random_article_split(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rows of the old random split (transformer_{train,val,test}.csv). Outlets are shared between its parts."""
    position = {key: i for i, key in enumerate(d.title + "|" + d.content)}
    rows = {}
    for part in ("train", "val", "test"):
        old = pd.read_csv(V5 / f"transformer_{part}.csv", encoding="utf-8-sig")
        rows[part] = np.array([position[key] for key in old.title.fillna("") + "|" + old.content.fillna("")])
        assert (d.label.to_numpy()[rows[part]] == old.label.to_numpy()).all()
    return rows


# ---------- build and load ----------
def build() -> dict:
    d = load_corpus()
    titles, bodies = masked_text(d)
    splits = {str(int(fold_id[-2:])): {p: r.tolist() for p, r in outer_rows(fold_id).items()}
              for fold_id in fold_ids("splits")}
    loso = []
    for i, fold_id in enumerate(fold_ids("loso")):
        outer = outer_rows(fold_id)
        train, val = hold_out_outlets(d, outer["train"], 1000 + i)
        loso.append({"train": train.tolist(), "val": val.tolist(), "test": outer["test"].tolist()})
    return {"title": titles, "body": bodies, "source": d.source.tolist(), "label": d.label.astype(int).tolist(),
            "splits": splits, "loso": loso}


@lru_cache(maxsize=1)
def load() -> dict:
    """data.json, checked, with two additions: 'text' (title and body joined) and 'folds' (split_00 ... loso_28)."""
    content = DATA_FILE.read_bytes()
    assert hashlib.sha256(content).hexdigest() == DATA_SHA256, "not the text of the experiments"
    data = json.loads(content.decode("utf-8"))
    data["text"] = [f"{title}. {body}" for title, body in zip(data["title"], data["body"])]
    data["label"], data["source"] = np.array(data["label"]), np.array(data["source"])
    named = {f"split_{int(k):02d}": f for k, f in data["splits"].items()}
    named |= {f"loso_{i:02d}": f for i, f in enumerate(data["loso"])}
    data["folds"] = {name: {p: np.array(r) for p, r in f.items()} for name, f in named.items()}
    for name, f in data["folds"].items():
        train, val, test = (set(data["source"][f[p]]) for p in ("train", "val", "test"))
        assert not (train & val or train & test or val & test), f"{name}: shared outlet"
    return data


def load_random_split() -> dict[str, np.ndarray]:
    return {part: np.array(rows) for part, rows in json.loads(RANDOM_FILE.read_text(encoding="utf-8")).items()}


def main() -> None:
    content = json.dumps(build(), ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    assert digest == DATA_SHA256, f"text differs from the text of the experiments: {digest}"
    WORK.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_bytes(content)
    random_split = {part: rows.tolist() for part, rows in random_article_split(load_corpus()).items()}
    RANDOM_FILE.write_text(json.dumps(random_split), encoding="utf-8")
    print(f"{DATA_FILE.relative_to(ROOT)}: {len(content) / 1e6:.1f} MB, SHA-256 as in the experiments")


if __name__ == "__main__":
    main()
