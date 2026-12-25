# METHOD CODE. similar_pairs() runs here on any list of texts, see tests/. The original call needs the
# article data, which is not in this repository. See method/README.md.
"""Measure what can leak between folds or reveal the outlet.

    python -m transformer.leakage_checks     (run transformer.folds and transformer.data first)

Writes data/v2/leakage_report.json and data/v2/near_duplicates.json. Nothing is deleted from
the data. "before" is loso_full.csv, "after" is the cleaned text of transformer/data.py.
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from transformer.data import MASKS, load_text, normalise
from transformer.folds import MIN_ARTICLES, ROOT, V2, V5, load_corpus, load_folds

REPORT_FILE = V2 / "leakage_report.json"
PAIRS_FILE = V2 / "near_duplicates.json"
RAW_FILE = ROOT / "data" / "raw_articles.csv"
THRESHOLDS = (0.85, 0.70, 0.50)    # cosine similarity of word 3-grams

# How each outlet is named in running text. Upper and lower case are treated alike.
OUTLET_NAME: dict[str, str] = {}        # outlet -> pattern; not published, because it names the outlets
# Outlet names that are ordinary words. Any capitalised use is counted separately.
PLAIN_WORD: dict[str, str] = {}         # the same


def near_duplicate_rows(fold_id: str, threshold: float = 0.70) -> np.ndarray:
    """Test rows of a fold that have a near-duplicate in its training or validation part."""
    saved = json.loads(PAIRS_FILE.read_text(encoding="utf-8"))
    return np.array(saved["test_rows_with_twin"][f"{threshold:.2f}"][fold_id], dtype=int)


# ---------- checks ----------
def fold_overlap(source: pd.Series) -> dict:
    """Outlets shared between the parts of each fold, counted from the saved rows."""
    result = {}
    for fold_id, fold in load_folds()["folds"].items():
        s = {p: set(source[r]) for p, r in fold["rows"].items()}
        inner = [set(i["train"]) | set(i["val"]) for i in fold["inner"]]
        result[fold_id] = {
            "train_val": len(s["train"] & s["val"]), "train_test": len(s["train"] & s["test"]),
            "val_test": len(s["val"] & s["test"]),
            "inner_train_val": sum(len(set(i["train"]) & set(i["val"])) for i in fold["inner"]),
            "inner_with_test_outlet": sum(len(x & s["test"]) for x in inner)}
    old = {p: set(pd.read_csv(V5 / f"transformer_{p}.csv", encoding="utf-8-sig", usecols=["source"]).source)
           for p in ("train", "test")}
    return {"max_shared_outlets_any_fold": max(max(r.values()) for r in result.values()),
            "old_random_split_train_test": len(old["train"] & old["test"]), "folds": result}


def similar_pairs(texts: pd.Series, block: int = 1000) -> pd.DataFrame:
    """All row pairs with word 3-gram cosine of at least 0.50. Case and accents are ignored."""
    x = CountVectorizer(ngram_range=(3, 3), binary=True, strip_accents="unicode", dtype=np.float32).fit_transform(texts)
    x = normalize(x)
    x = x[:, np.asarray((x > 0).sum(axis=0)).ravel() > 1]          # sequences in one article cannot match
    found = []
    for start in range(0, x.shape[0], block):
        s = (x[start:start + block] @ x.T).tocoo()
        keep = (s.data >= min(THRESHOLDS)) & (s.row + start < s.col)
        found.append(np.column_stack([s.row[keep] + start, s.col[keep], s.data[keep]]))
    pairs = pd.DataFrame(np.concatenate(found), columns=["a", "b", "cosine"]).astype({"a": int, "b": int})
    return pairs.sort_values(["a", "b"], ignore_index=True)


def pair_counts(pairs: pd.DataFrame, d: pd.DataFrame) -> dict:
    s, y = d.source.to_numpy(), d.label.to_numpy()
    counts = {}
    for t in THRESHOLDS:
        p = pairs[pairs.cosine >= t]
        a, b = p.a.to_numpy(), p.b.to_numpy()
        counts[f"{t:.2f}"] = {"pairs": len(p), "across_outlets": int((s[a] != s[b]).sum()),
                              "opposite_labels": int((y[a] != y[b]).sum()),
                              "articles_involved": len(set(a) | set(b))}
    return counts


def exact_counts(texts: pd.Series, d: pd.DataFrame) -> dict:
    key = texts.map(lambda t: re.sub(r"\W+", " ", t.lower()).strip())
    g = d.assign(key=key)[key != ""].groupby("key")
    g = g.agg(n=("source", "size"), sources=("source", "nunique"), labels=("label", "nunique"))
    g = g[g.n > 1]
    return {"groups": len(g), "articles": int(g.n.sum()), "groups_across_outlets": int((g.sources > 1).sum()),
            "groups_with_both_labels": int((g.labels > 1).sum())}


def twins_per_fold(pairs: pd.DataFrame) -> dict:
    result = {}
    for t in THRESHOLDS:
        p = pairs[pairs.cosine >= t]
        a = np.concatenate([p.a, p.b]).astype(int)
        b = np.concatenate([p.b, p.a]).astype(int)
        result[f"{t:.2f}"] = {}
        for fold_id, fold in load_folds()["folds"].items():
            hit = np.isin(a, fold["rows"]["test"]) & np.isin(b, fold["rows"]["train"] + fold["rows"]["val"])
            result[f"{t:.2f}"][fold_id] = sorted(set(a[hit].tolist()))
    return result


def name_mentions(before: pd.Series, after: pd.Series, source: pd.Series) -> dict:
    result = {}
    for s, idx in source.groupby(source).groups.items():
        name = re.compile(rf"(?<!\w)(?:{OUTLET_NAME[s]})", re.I)
        row = {"articles": len(idx), "before": int(before[idx].str.contains(name).sum()),
               "after": int(after[idx].str.contains(name).sum())}
        if s in PLAIN_WORD:
            word = re.compile(rf"\b{PLAIN_WORD[s]}\b")
            row["word_before"] = int(before[idx].str.contains(word).sum())
            row["word_after"] = int(after[idx].str.contains(word).sum())
        result[s] = row
    total = {k: sum(r.get(k, 0) for r in result.values()) for k in ("articles", "before", "after", "word_before", "word_after")}
    return {"total": total, "outlets": result}


def specific_ngrams(texts: pd.Series, source: pd.Series, top: int = 10) -> dict:
    """Word 1-3-grams that are much more common in one outlet than in the rest."""
    v = CountVectorizer(ngram_range=(1, 3), min_df=15, binary=True, lowercase=False, dtype=np.int32,
                        token_pattern=r"\[[A-Z]+\]|\w+|[^\w\s]")
    x = v.fit_transform(texts)
    names, total = v.get_feature_names_out(), np.asarray(x.sum(axis=0)).ravel()
    result = {}
    for s, idx in source.groupby(source).groups.items():
        if len(idx) < MIN_ARTICLES:
            continue
        n = np.asarray(x[idx.to_numpy()].sum(axis=0)).ravel()
        inside, outside = n / len(idx), (total - n) / (len(source) - len(idx))
        score = inside * np.log((inside + 0.002) / (outside + 0.002))
        result[s] = [{"ngram": names[j], "in_outlet": round(float(inside[j]), 3), "elsewhere": round(float(outside[j]), 3)}
                     for j in np.lexsort((names, -score))[:top]]
    return result


def outlet_recognition(texts: pd.Series, source: pd.Series) -> dict:
    """How often a TF-IDF model names the outlet of an unseen article (5-fold, article level)."""
    big = source.groupby(source).transform("size") >= MIN_ARTICLES
    x, y = texts[big].to_numpy(), source[big].to_numpy()
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
                              LinearSVC(random_state=0))
        pred[te] = model.fit(x[tr], y[tr]).predict(x[te])
    recall = pd.Series(pred == y).groupby(y).mean()
    return {"outlets": len(recall), "articles": len(y), "accuracy": round(accuracy_score(y, pred), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y, pred), 4),
            "largest_outlet_share": round(float(pd.Series(y).value_counts(normalize=True).iloc[0]), 4),
            "recall": recall.round(3).to_dict()}


def dates(d: pd.DataFrame, raw: pd.DataFrame) -> dict:
    day = pd.to_datetime(d.pub_date)
    scraped = raw.assign(day=raw.scraped_at.str[:10]).groupby("source").day.agg(set)
    outlets = {}
    for s, idx in d.groupby("source").groups.items():
        t = day[idx].dropna()
        outlets[s] = {"articles": len(idx), "missing": int(day[idx].isna().sum()),
                      "first": str(t.min().date()) if len(t) else None,
                      "median": str(t.sort_values().iloc[(len(t) - 1) // 2].date()) if len(t) else None,
                      "last": str(t.max().date()) if len(t) else None,
                      "dated_on_scraping_day": int(t.dt.strftime("%Y-%m-%d").isin(scraped[s]).sum())}
    year = day.dt.year.map(lambda y: "missing" if pd.isna(y) else str(int(y)))
    table = pd.crosstab(year, d.label)
    return {"missing": int(day.isna().sum()), "outlets": outlets,
            "articles_per_year": {y: {"real": int(r[0]), "fake": int(r[1])} for y, r in table.iterrows()}}


def origin(raw: pd.DataFrame, d: pd.DataFrame) -> dict:
    """Facts about collection and personal data, for the dataset card. Contact details are only counted."""
    email, phone = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", r"(?<![\w/.,])(?:\+|00)\d[\d ()/-]{7,}\d"
    numeric_date = r"\b\d{1,2}\.\d{1,2}\.20\d\d\b"       # such as 13.05.2025

    def contacts(texts):
        found = {"emails": texts.map(lambda t: re.findall(email, t)), "phones": texts.map(lambda t: re.findall(phone, t))}
        return {k: {"matches": int(v.str.len().sum()), "distinct": len({re.sub(r"[ ()/-]", "", x) for m in v for x in m}),
                    "articles": int((v.str.len() > 0).sum())} for k, v in found.items()}
    raw_n, n = raw.groupby("source").size(), d.groupby("source").size()
    return {"raw_articles": len(raw), "raw_outlets": raw.source.nunique(),
            "scraped_first": raw.scraped_at.min(), "scraped_last": raw.scraped_at.max(),
            "scrape_method": raw.scrape_method.value_counts().to_dict(),
            "raw_and_final_articles": {s: [int(raw_n[s]), int(n.get(s, 0))] for s in raw_n.index},
            "website": raw.groupby("source").url.agg(lambda u: u.str.extract(r"//(?:www\.)?([^/]+)")[0].mode()[0]).to_dict(),
            "evidence_code": raw.groupby("source").evidence.first().to_dict(),
            "articles_with_numeric_date": {"raw": int(raw.body_clean.str.contains(numeric_date, na=False).sum()),
                                           "loso_full": int(d.content.str.contains(numeric_date).sum())},
            "contacts_raw": contacts(raw.body_clean.fillna("")), "contacts_loso_full": contacts(d.content)}


def main() -> None:
    d, clean = load_corpus(), load_text()
    raw = pd.read_csv(RAW_FILE, encoding="utf-8-sig", low_memory=False)
    before = (d.title + " | " + d.content).map(normalise)
    after = clean.title + " | " + clean.body
    pairs_before, pairs = similar_pairs(d.content), similar_pairs(clean.body)
    twins = twins_per_fold(pairs)
    big = clean.body.groupby(clean.source)

    report = {
        "fold_overlap": fold_overlap(d.source),
        "exact_duplicates": {"before": exact_counts(d.content, d), "after": exact_counts(clean.body, d)},
        "near_duplicates": {"before": pair_counts(pairs_before, d), "after": pair_counts(pairs, d),
                            "test_rows_with_twin": {t: {k: len(v) for k, v in f.items()} for t, f in twins.items()}},
        "outlet_name": name_mentions(before, after, d.source),
        "outlet_recognition": {"before": outlet_recognition(before, d.source), "after": outlet_recognition(after, d.source)},
        "outlet_specific_ngrams_after": specific_ngrams(after, d.source),
        "mask_share": {m: big.apply(lambda t: round(float(t.str.contains(m, regex=False).mean()), 3)).to_dict() for m in MASKS},
        "articles_without_e_diaeresis": big.apply(lambda t: round(float((~t.str.contains("[ëË]")).mean()), 3)).to_dict(),
        "body_words_after": {"median": float(clean.body.str.split().str.len().median()),
                             "under_40_rows": clean.row[clean.body.str.split().str.len() < 40].tolist()},
        "dates": dates(d, raw),
        "origin": origin(raw, d),
    }
    saved = {"measure": "cosine of binary word 3-grams on the cleaned body, ignoring case and accents",
             "test_rows_with_twin": twins,
             "pairs": [[int(a), int(b), round(float(c), 3)] for a, b, c in pairs.itertuples(index=False)]}
    REPORT_FILE.write_bytes(json.dumps(report, ensure_ascii=False, indent=1).encode("utf-8"))
    PAIRS_FILE.write_bytes(json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    r = report
    print("shared outlets, worst fold:", r["fold_overlap"]["max_shared_outlets_any_fold"])
    print("near-duplicates after cleaning:", r["near_duplicates"]["after"])
    print("outlet name in article:", r["outlet_name"]["total"])
    for k in ("before", "after"):
        print(f"outlet recognised {k}:", {m: r["outlet_recognition"][k][m] for m in ("accuracy", "balanced_accuracy")})


if __name__ == "__main__":
    main()
