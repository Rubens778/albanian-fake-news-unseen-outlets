"""The saved results agree with each other and with the README, and nothing private is in the repository."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "method")]

from evaluation import predictions as p  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS, LIMITS, TOTALS = (p.read_json(f) for f in ("results/results.json", "results/limitations.json", "data/totals.json"))
TEXT = {".py", ".md", ".txt", ".json", ".csv", ""}


def files():
    return [f for f in ROOT.rglob("*") if f.is_file() and not {".git", "__pycache__", ".venv", ".pytest_cache"} & set(f.relative_to(ROOT).parts)]


# ---------- results
def test_results_follow_from_the_saved_scores():
    r = subprocess.run([sys.executable, "scripts/check_results.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "OK: all numbers agree" in r.stdout, r.stdout[-800:]


def test_auc():
    assert p.auc(np.array([1, 2, 3]), np.array([4, 5])) == 1 and p.auc(np.array([1, 1]), np.array([1, 1])) == 0.5
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 9, 40), rng.integers(2, 11, 30)
    assert p.auc(a, b) == pytest.approx(np.mean([(y > x) + 0.5 * (y == x) for x in a for y in b]))


@pytest.mark.parametrize("name, model", [("LightGBM", "lgbm_84"), ("Random Forest", "rf_84"),
                                         ("Transformer (XLM-RoBERTa-large)", "thesis_design")])
def test_main_table(name, model):
    s = p.summary(p.split_aucs(model))
    line = f"| {name} | {s['mean_50_splits']:.3f} ({s['sd_50_splits']:.3f}) | {s['splits_below_half']} of 50 | {p.one_auc('thesis_split', model):.3f} |"
    assert line in README


def test_other_numbers_in_the_readme():
    s = p.summary(p.split_aucs("selected"))
    assert "38 candidates" in README and f"The result was {s['mean_50_splits']:.3f} ({s['sd_50_splits']:.3f})" in README
    without = [p.split_aucs(f"{m}_84_without_cluster")[RESULTS["splits"].index(RESULTS["thesis_split"])] for m in ("lgbm", "rf")]
    assert f"0.783 to {without[0]:.3f} and Random Forest from 0.754 to {without[1]:.3f}" in README
    learned = LIMITS["title_length_only"]["direction_learned_from_training_outlets"]
    assert f"has an AUC of {p.one_auc('thesis_split', 'title_longer_is_fake'):.3f} on the thesis split" in README
    assert f"the AUC is {learned['thesis_split']:.3f} there and {learned['mean_50_splits']:.3f} on average" in README
    loso = [p.one_auc("leave_one_outlet_out", m) for m in ("lgbm_34", "rf_34", "thesis_design")]
    assert "is {:.3f} for LightGBM and {:.3f} for Random Forest (hand-made features only), and {:.3f} for the".format(*loso) in README
    page = (ROOT / "results" / "RESULTS.md").read_text(encoding="utf-8")
    assert "| Frozen, thesis design | random articles | 0.834 |" in page and "reaches an AUC of 0.834" in README
    assert "training again gave\n  0.375" in page and "it had 0.375 instead of 0.403" in README


def test_totals():
    card = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    for key, name in (("real", "Labelled real"), ("fake", "Labelled fake"), ("albania", "Albania"), ("kosovo", "Kosovo")):
        assert f"| {name} | {TOTALS[key]['outlets']} | {TOTALS[key]['articles']:,} |" in card
    assert f"{TOTALS['articles']:,} articles in Albanian from {TOTALS['outlets']} outlets" in README
    assert TOTALS["real"]["articles"] + TOTALS["fake"]["articles"] == TOTALS["articles"]
    outlets = pd.read_csv(ROOT / "data" / "outlets.csv")
    assert outlets.label.value_counts().to_dict() == {"real": TOTALS["real"]["outlets"], "fake": TOTALS["fake"]["outlets"]}


def test_results_page_is_up_to_date():
    path = ROOT / "results" / "RESULTS.md"
    before = path.read_text(encoding="utf-8")
    subprocess.run([sys.executable, "scripts/make_results_page.py"], cwd=ROOT, check=True, capture_output=True)
    assert path.read_text(encoding="utf-8") == before


# ---------- method code that runs without articles
def invented_articles(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(31):
        rows += [{"source": f"outlet {i}", "label": int(i >= 18), "country": "A" if i % 3 else "B"}] * int(rng.integers(20, 60))
    return pd.DataFrame(rows)


def test_no_outlet_is_shared():
    from pipeline.split import source_aware_split
    d = invented_articles()
    for seed in range(20):
        parts = source_aware_split(d, val_size=0.15, test_size=0.20, random_state=seed, country_col="country")
        names = [set(x.source) for x in parts]
        assert sum(map(len, names)) == 31 and len(set.union(*names)) == 31 and sum(map(len, parts)) == len(d)
        assert all(x.label.nunique() == 2 for x in parts)


def test_published_splits_share_no_outlet():
    label = pd.read_csv(ROOT / "data" / "outlets.csv").set_index("outlet").label
    assert len(p.splits()) == 50 and sum(s["thesis_split"] for s in p.splits().values()) == 1
    for s in p.splits().values():
        assert [len(s[k]) for k in ("train", "val", "test")] == [19, 5, 7]
        assert len({*s["train"], *s["val"], *s["test"]}) == 31 and label[s["test"]].nunique() == 2


def test_similar_pairs():
    from transformer.leakage_checks import similar_pairs
    a = "one two three four five six seven eight nine ten"
    pairs = similar_pairs(pd.Series([a, "nothing in common with the other texts here at all", a + " eleven", a.upper()]))
    assert set(zip(pairs.a, pairs.b)) == {(0, 2), (0, 3), (2, 3)} and pairs.cosine.max() == pytest.approx(1)


# ---------- nothing private
def problems(text):
    """Contacts, links to other websites, paths of a computer, and long texts in Albanian."""
    found = re.findall(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text) + re.findall(r"[A-Za-z]:[\\/]+Users[\\/]\w+|/root/|/home/\w+", text)
    found += [u for u in re.findall(r"https?://[^\s)\"'`>]+", text) if not u.startswith("https://github.com/Rubens778/")]
    found += re.findall(r"\bwww\.\w+|\b(?!logger\.)[a-z-]+\.(?:al|tv|info)\b", text)
    return found + [line[:60] for line in text.splitlines() if len(re.findall(r"\b(?:që|është|për|në|të|dhe|një|më|nga|me)\b", line)) > 12]


def test_nothing_private_in_text_files():
    bad = {str(f.relative_to(ROOT)): problems(f.read_text(encoding="utf-8")) for f in files()
           if f.suffix in TEXT and f != Path(__file__).resolve()}
    assert not {k: v for k, v in bad.items() if v}


@pytest.mark.parametrize("planted", ["write to a.b@example.org", "see https://example.com/news/1", "C:/Users/someone/data", "example.al",
                                     "Ai tha që është e rëndë për të gjithë në vend dhe në qytet, një ditë më parë, nga e cila dhe për të cilën"])
def test_the_privacy_check_can_fail(planted):
    assert problems(planted)


def test_saved_scores_hold_no_order_of_articles():
    """The scores of a class are sorted, so that no score can be traced to an article."""
    for name in ("thesis_split", "leave_one_outlet_out"):
        for key, values in p.load(name).items():
            if key.endswith(("|real", "|fake")):
                assert (np.diff(values.astype(float)) >= 0).all(), key
    assert (np.diff(p.load("splits_50")["scores"].astype(float), axis=-1) >= 0).all()


def test_only_codes_and_labels_in_the_data():
    assert {f.name for f in (ROOT / "data").iterdir()} == {"README.md", "outlets.csv", "splits.json", "totals.json"}
    outlets = pd.read_csv(ROOT / "data" / "outlets.csv")
    assert list(outlets) == ["outlet", "label"] and outlets.outlet.str.fullmatch(r"O\d\d").all()
    assert set(json.dumps(p.splits()).replace('"', " ").split()) >= set(outlets.outlet)


def test_links():
    for page in (ROOT / "README.md", ROOT / "method" / "README.md", ROOT / "data" / "README.md"):
        text = page.read_text(encoding="utf-8")
        for x in re.findall(r"\]\(([^)#]+)\)", text) + re.findall(r'src="([^"]+)"', text):
            assert x.startswith("http") or (page.parent / x).exists(), x
