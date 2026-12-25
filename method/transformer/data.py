# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Cleaned text for the transformer, one row per row of data/datasets_v5/loso_full.csv.

    python -m transformer.data         builds data/v2/articles_clean.csv.gz, removed_boilerplate.json
                                       and manifest.json (SHA-256 of these files and folds.json)

Steps, in this order. No step uses a label.
    1. Unicode: one form for quotes, dashes and spaces; invisible characters removed.
    2. Masks for URLs, emails, handles, phone numbers and media names ([URL], [EMAIL], ...).
       The old [MEDIA] marker becomes [OUTLET] like every other media name, because the old
       pipeline masked some outlets and left others readable.
    3. Repeated header and footer of each outlet removed.
    4. Text after a copyright sign, bylines, source credits ("/ AA") and loose masks at the
       start or end removed.

Steps 1, 2 and 4 are fixed rules that read one article at a time. The list of media names
follows the scraper's source list, so a new outlet has to be added to it by hand.
Step 3 compares the articles of one outlet with each other. For a test outlet this means
looking at that outlet's own unlabelled articles. A single article from an unknown outlet
therefore keeps its footer.
The rules were written after reading articles of all outlets, test outlets included, without
using labels or model scores.
"""
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter

import pandas as pd

from transformer.folds import FOLDS_FILE, V2, corpus_fingerprint, load_corpus

TEXT_FILE = V2 / "articles_clean.csv.gz"
REMOVED_FILE = V2 / "removed_boilerplate.json"
MANIFEST_FILE = V2 / "manifest.json"
MASKS = ("[OUTLET]", "[URL]", "[EMAIL]", "[HANDLE]", "[PHONE]")

# ---------- 1. Unicode ----------
_SAME = str.maketrans({**dict.fromkeys("“”„‟«»″", '"'), **dict.fromkeys("‘’‚‛`´′", "'"),
                       **dict.fromkeys("‐‑‒–—―−", "-"), "•": " ", "■": " "})


def normalise(t: str) -> str:
    t = unicodedata.normalize("NFKC", t.translate(_SAME))
    t = "".join(" " if c.isspace() else c for c in t if c.isspace() or unicodedata.category(c)[0] != "C")
    return " ".join(t.replace("''", '"').split())


# ---------- 2. masks ----------
_CONTACT = [
    (re.compile(r"\[email protected\]|[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I), "[EMAIL]"),
    (re.compile(r"\(?(?<!\w)@\w+\)?"), "[HANDLE]"),
    (re.compile(r"(?:https?:/*|www\.)\S+|(?:\bpic\. ?)?\.com/\S+", re.I), "[URL]"),
    (re.compile(r"(?<!\w)(?:[\w-]+\.)+(?:com|net|org|info|news|tv|al|mk|gr|cn|ir|ru|uk|de|eu|it|rs|hr)\b(?:/\S*)?",
                re.I), "[URL]"),
    (re.compile(r"(?<![\w/.,])(?:\+|00)\d[\d ()/-]{7,}\d|(?<![\w/.,])0[346]\d[\d /-]{5,}\d(?![\w/])"), "[PHONE]"),
    (re.compile(r"\[/?(?:i|embed|caption|video| ?link ?)\]|\(?\bLexo (?:këtu|më tej)\b\)?:?", re.I), " "),
]
_END = r"(?:-\w{1,3}|\w{0,3})(?!\w)"                      # Albanian case endings, such as -s and -it
# The original lists name media outlets, among them those of the dataset. They are not published;
# these invented names take their place.
CLEAR_NAMES = [r"example ?news", r"example ?post"]        # names that only mean a media outlet
CLEAR_CASED_NAMES = ["EXN"]                               # abbreviations, upper case only
_AMBIGUOUS = ["Exemplar"]                                 # names that are also ordinary words
_CLEAR = re.compile(r"(?<!\w)(?:\[MEDIA\]|(?:(?:gazeta|televizioni|radio\w?|tv) )?(?:" + "|".join(CLEAR_NAMES) + ")" + _END + ")", re.I)
_CLEAR_CASED = re.compile(r"(?<!\w)(?:" + "|".join(CLEAR_CASED_NAMES) + ")" + _END)
# Names that are also ordinary words. Masked only where the context shows an outlet.
_WORDS = (r"(?:" + "|".join(_AMBIGUOUS + [w.upper() for w in _AMBIGUOUS]) + r")(?:-\w{1,3}|[aeëiuAEËIU]?\w?)(?!\w)")
_CUE = (r"(?i:(?<!\w)(?:gazet(?:a|ën?|ës|en?|es)|revist(?:a|ën?|ës|en?|es)|portal(?:i|in|it)|televizion(?:i|in|it)|tv|sipas|"
        r"raporton|shkruan|transmeton|përcjell|mëson|tha p[ëe]r|than[ëe] p[ëe]r)\s+)")
_CONTEXT = re.compile(rf"(?P<cue>{_CUE})[\"']?{_WORDS}[\"']?|[\"']\s?{_WORDS}\s?[\"'](?!\w)|(?<=/)\s?{_WORDS}(?=\W*$)")
_ATTRIBUTION = re.compile(r",?\s*\b(?:transmeton|raporton|shkruan|përcjell|njofton)\s+\[OUTLET\]")


def mask(t: str) -> str:
    for pattern, token in _CONTACT:
        t = pattern.sub(token, t)
    t = _CLEAR_CASED.sub("[OUTLET]", _CLEAR.sub("[OUTLET]", t))
    t = _CONTEXT.sub(lambda m: (m["cue"] or "") + "[OUTLET]", t)
    return " ".join(_ATTRIBUTION.sub("", t).split())      # ", transmeton [OUTLET]" is a house phrase


# ---------- 3. repeated headers and footers ----------
RUN = 6               # words per repeated sequence
GAP = 3               # differing words allowed inside a footer
MIN_WORDS = 10        # shorter repeats are normal phrases
END_SHARE = 0.02      # share of the outlet's articles that must contain a sequence
START_SHARE = 0.10    # higher, because article starts repeat real content, such as a court's name
FOOTER_SHARE = 0.50   # a sequence this common starts the footer: everything after it is cut
MIN_ARTICLES = 20


def _edge(repeats: list[int], need: float) -> int:
    """Length in words of the repeated passage at the front of an article."""
    cut = i = 0
    while i < len(repeats) and i <= cut + GAP:
        if repeats[i] >= need:
            cut = i + RUN
        i += 1
    return cut if cut >= MIN_WORDS else 0


def strip_repeated(texts: list[str]) -> list[tuple[str, str, str]]:
    """For all articles of one outlet: (removed start, kept text, removed end)."""
    words = [t.split() for t in texts]
    runs = [[tuple(w[i:i + RUN]) for i in range(len(w) - RUN + 1)] for w in words]
    count = Counter(r for article in runs for r in set(article))
    n, out = len(texts), []
    for w, article in zip(words, runs):
        repeats = [count[r] for r in article]
        start = _edge(repeats, max(5, START_SHARE * n))
        end = next((i for i, c in enumerate(repeats) if i >= start and c >= FOOTER_SHARE * n), None)
        if end is None:
            end = max(start, len(w) - _edge(repeats[::-1], max(5, END_SHARE * n)))
        out.append((" ".join(w[:start]), " ".join(w[start:end]), " ".join(w[end:])))
    return out


# ---------- 4. bylines, credits, loose masks ----------
_NAME = r"[A-ZÇË][\w'-]+"
_BYLINE = re.compile(rf"^(?:Nga|NGA|Shkruan|Shkruar nga|Autor|Përgatiti|Përktheu)\s*:?\s+"
                     rf"(?:(?:Avokati|Prof|Dr)\.?\s+)*{_NAME}\s+{_NAME}(?:\s+{_NAME}(?=\s*[:,/*-]))?\s*")
_CREDIT = re.compile(r"\s*(?:(?<=[\s.!?\"')\]])/|(?<=\w)/(?=[A-ZÇË\[]))\s*[^\W\d_\[][^/!?]{1,40}/?\s*$"
                     r"|\s*/\s*\[[A-Z]+\]\s*/?\s*$"
                     r"|\s*\(?\b(?:Marr[eë] nga|Burimi|Përktheu|Përshtati|Përgatiti)\b[^.!?]{0,50}[.)]*$")
_MASK = r"\[(?:OUTLET|URL|EMAIL|HANDLE|PHONE)\]"
_LOOSE_START = re.compile(rf"^(?:{_MASK}|[\s:;,./|*-])+")
_LOOSE_END = re.compile(rf"[\s:;,/|*(-]*(?:{_MASK}[\s:;,./|*()-]*)+$")


def strip_edges(t: str) -> str:
    """Remove byline, credits and masks at the edges. Repeats, because credits can be stacked."""
    if t.find("©") > 150:              # after the copyright sign come teasers for other articles
        t = t[:t.find("©")]
    for _ in range(4):
        before = t
        t = _BYLINE.sub("", _LOOSE_START.sub("", t))
        t = _LOOSE_END.sub("", _CREDIT.sub("", t)).rstrip(" :;,/|*-")
        if t == before:
            break
    return t.strip()


# ---------- build and load ----------
def clean(d: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Returns the cleaned rows (row, source, title, body) and a report of what step 3 removed."""
    title = d.title.map(normalise).map(mask).map(strip_edges).str.rstrip(" .")  # "..." marks one outlet
    body = d.content.map(normalise).map(mask)
    report = []
    for source, idx in d.groupby("source").groups.items():
        if len(idx) < MIN_ARTICLES:
            continue
        starts, kept, ends = zip(*strip_repeated(body[idx].tolist()))
        body[idx] = kept
        for where, removed in (("start", starts), ("end", ends)):
            hits = Counter(r for r in removed if r)
            if hits:
                example, n = max(hits.items(), key=lambda x: (x[1], x[0]))
                report.append({"source": source, "where": where, "articles_changed": sum(hits.values()),
                               "articles": len(idx), "words_removed": sum(len(r.split()) for r in removed),
                               "most_common": example, "most_common_articles": n})
    out = pd.DataFrame({"row": d.index, "source": d.source, "title": title, "body": body.map(strip_edges)})
    return out, report


def load_text() -> pd.DataFrame:
    """Cleaned articles: columns row, source, title, body. The index is the row number."""
    d = pd.read_csv(TEXT_FILE, encoding="utf-8", keep_default_na=False)
    assert (d.row == d.index).all()
    return d


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    d = load_corpus()
    out, report = clean(d)
    V2.mkdir(parents=True, exist_ok=True)
    data = out.to_csv(index=False, lineterminator="\n").encode("utf-8")
    TEXT_FILE.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    REMOVED_FILE.write_bytes(json.dumps(report, ensure_ascii=False, indent=1).encode("utf-8"))
    assert load_text().equals(out), "saved text differs from the text in memory"

    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
             for p in (TEXT_FILE, REMOVED_FILE, FOLDS_FILE) if p.exists()}
    manifest = {"corpus_fingerprint": corpus_fingerprint(d), "rows": len(out),
                "text_sha256_uncompressed": hashlib.sha256(data).hexdigest(), "files": files}
    MANIFEST_FILE.write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    words = out.body.str.split().str.len()
    print(f"{len(out)} rows, {TEXT_FILE.stat().st_size / 1e6:.1f} MB, body words: "
          f"median {words.median():.0f}, minimum {words.min()}, under 40: {(words < 40).sum()}")
    for name, f in files.items():
        print(f["sha256"], name)


if __name__ == "__main__":
    main()
