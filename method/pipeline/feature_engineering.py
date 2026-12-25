# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""
Feature engineering for Albanian fake-news detection — v3.

Feature groups (52 numeric features after removing source-proxy and
redundant features that were always dropped at model training time):
  LEX  — Lexical structure         (11 features, lex_*)
  CRED — Credibility signals        (5 features, cred_*)
  DISC — Discourse structure        (9 features, disc_*)
  EMO  — Emotional signals         (10 features, emo_*)
  CB   — Clickbait signals          (5 features, cb_*)
  EVT  — Event / entity features    (4 features, evt_*)
  READ — Readability                (8 features, read_*)

Removed vs v2:
  SRC  group removed (src_is_kosovo — geographic proxy for label, not content signal)
  TEMP group removed (all 5 temp_* features — scrape-date proxies, not true pub dates)
  cred_manipulation_score removed (noisy linear composite of already-included signals)

Lexicon matching (v3):
  All lexicon checks now use prefix-based inflection matching (_lex_count) so that
  inflected Albanian forms (luftën, skandalin, deklaruan …) are recognised.
  Attribution verb matching fixed to use punctuation-stripped word tokens.
  Hedging: single-word entries use prefix matching; multi-word phrases use substring.

Statefulness:
  ArticleFeatureExtractor.fit(train_df) must be called on TRAINING data only.
  fit_events(corpus_df) should be called on the FULL corpus (no label leakage —
  clustering is unsupervised) for better topic coverage across all sources.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# ══════════════════════════════════════════════════════════════════════════════
#  Albanian lexicons
# ══════════════════════════════════════════════════════════════════════════════

_LEX_POSITIVE = {
    "mirë", "shkëlqyer", "sukses", "suksesshëm", "pozitiv", "fitoi", "fitore",
    "arritje", "zhvillim", "progres", "shpresë", "gëzim", "lumturi", "lavdi",
    "nder", "triumf", "çlirim", "liri", "paqe", "bashkëpunim", "mbështetje",
    "solidaritet", "prosperitet", "krenari", "shëndet", "barazi", "drejtësi",
    "siguri", "stabilitet", "harmoni", "optimizëm", "besim", "dashuri",
    "respekt", "forcë", "gëzuar", "falënderoj", "mirënjohje", "shpresoj",
    "lavdërohet", "inkurajim", "shpëtim", "forcon", "mbron", "ndriçim",
    "kurajë", "guxim", "fisnikëri", "dinjitet", "begatësi", "bekuar",
    "prosperoj", "çliron", "nderon", "kënaqur", "shëruese", "vendos",
    # expanded — verified Albanian credibility/positive signals
    "verifikoi", "faktoi", "konfirmoi", "raport", "hulumtim", "studim",
    "transparencë", "llogaridhënie", "reforma", "investim", "partneritet",
    "zgjidhje", "marrëveshje", "ndërtim", "renovim", "rritje", "përmirësim",
    "avancim", "suksesshëm", "realizim", "zbatim", "miratim", "aprovim",
}

_LEX_NEGATIVE = {
    "keq", "krizë", "problem", "dështim", "skandal", "krim", "vrasje",
    "arrest", "akuza", "tradhëti", "korrupsion", "varfëri", "papunësi",
    "protestë", "tension", "konflikt", "luftë", "dhunë", "frikë", "ankth",
    "trishtim", "dëm", "shkatërrim", "fatkeqësi", "tërmet", "vdekje",
    "humbje", "rrezik", "katastrofë", "emergjencë", "sulm", "grabitje",
    "falsifikim", "mashtrim", "dezinformim", "propagandë", "censurë",
    "persekutim", "diskriminim", "padrejtësi", "dënim", "burg", "sëmundje",
    "panik", "kaos", "tronditje", "tragjedi", "gjakderdhje", "armë",
    "shpërdorim", "abuzim", "shkelje", "hipokrizi", "gënjeshtar", "akuzë",
    "i keq", "e keqe", "i rremë", "e rreme", "i rrezikshëm", "dëmshëm",
    # expanded — Albanian fake-news / negative signals
    "dezinformatë", "hoaks", "konspiracion", "thashetheme", "spekulim",
    "pretendim", "akuzon", "denoncon", "hidhet", "rrëzon", "gënjeshtër",
    "joserioz", "i pavërtetë", "i diskutueshëm", "i paverifikuar",
    "manipulim", "shtrembërim", "fajëson", "gjobos", "pezullon",
    "tërhiqet", "dorëhiqet", "shkarkon", "dënohet", "procedohet",
    "konfliktohet", "vdes", "plagos", "shpërthen", "rrëzohet",
}

_LEX_ANXIETY = {
    "frikë", "tmerr", "ankth", "panik", "rrezik", "kërcënim", "alarm",
    "shqetësim", "pasiguri", "dyshim", "tronditje", "horror", "tmerrues",
    "kaos", "tragjedi", "katastrofë", "emergjencë", "i frikshëm",
    "tmerruese", "alarmuese", "shqetësuese", "kërcënuese",
    # expanded
    "rreziku", "kërcënohet", "sulmohet", "destabilizim", "nën presion",
    "në rrezik", "i paparashikueshëm", "kaotik", "luftësjellës",
    "fatalitet", "viktimë", "traumë", "trondit", "befason",
}

_LEX_HEDGING = {
    "duket", "ndoshta", "mundësisht", "thuhet", "besohet", "raportohet",
    "pretendon", "dyshohet", "konsiderohet", "supozohet", "pohon",
    "vlerësohet", "eventualisht", "gjasë", "bazuar", "sipas",
    "mund të", "besohet se", "thuhet se",
    # expanded — additional Albanian hedging / epistemic markers
    "pretendohet", "dyshohet", "supozohet", "spekulohet", "mendohet",
    "nënkuptohet", "kuptohet", "lexohet", "dëgjohet", "shfaqet",
    "burimet thonë", "sipas burimeve", "nuk konfirmohet", "ende e paqartë",
    "nuk është zyrtare", "nuk dihet", "mbetet për t'u parë",
}

_LEX_CONJUNCTION = {
    "dhe", "por", "ose", "apo", "megjithatë", "prandaj", "ndaj", "edhe",
    "as", "ndonëse", "meqenëse", "sepse", "ndërkohë", "pasi", "nëse",
    "kur", "sapo", "deri", "gjersa", "teksa", "ndërkaq", "gjithsesi",
    "meqë", "ngaqë", "meqenëse", "ndonëse", "nëse", "kurse",
}

_LEX_FUNCTION_WORDS = {
    "dhe", "në", "të", "që", "një", "i", "e", "me", "për", "nga", "si",
    "po", "jo", "por", "edhe", "se", "ka", "është", "ishte", "do",
    "mund", "duhet", "kjo", "ky", "këtë", "ai", "ajo", "ata", "ato",
    "ne", "ju", "unë", "ti", "sa", "shumë", "pak", "kur", "ku", "çfarë",
    "cili", "cila", "deri", "sipas", "ose", "apo", "sepse", "prandaj",
    "ndaj", "pa", "jam", "je", "jemi", "jeni", "janë", "ishin",
}

_LEX_FORMAL = {
    "megjithatë", "ndërkohë", "prandaj", "bazuar", "referuar", "konfirmoi",
    "deklaron", "sqaroi", "theksoi", "nënvizoi", "zyrtarisht", "institucioni",
    "autoritetet", "burimet", "sipas", "ndërkaq", "gjithsesi", "vlerësohet",
    "konsiderohet", "bashkëpunim", "implementim", "strategji", "iniciativë",
    "qeverisja", "legjislatura", "transparencë", "mekanizëm", "procedurë",
    "rregullore", "dispozitë", "amendim", "ratifikim", "komunikatë",
}

_LEX_INFORMAL = {
    "wow", "omg", "haha", "lol", "çudi", "ore", "bre", "mori", "kaq",
    "ah", "oh", "eh", "tani", "hajde", "yoo", "mja", "ups", "bravo",
}

_SENSATIONAL = {
    "skandal", "bombë", "tronditëse", "tronditës", "ekskluzive", "shpërthim",
    "i fshehur", "e fshehur", "sekret", "zbulohet", "zbuloi", "krim",
    "vrasje", "arrest", "dënohet", "akuza", "akuzon", "denoncim",
    "surreal", "befason", "befasi", "shokues", "shokoi", "befasoi",
    "rrëfim", "rrëfen", "tregon", "zgjidhet", "nxjerr", "nxjerrin",
    "tradhëti", "ndalesë", "kufizim", "urdhër", "thirrje", "alarm",
    "rrezik", "emergjencë", "katastrofë", "godet", "zbardhet", "alarmohet",
    "tensionet", "konflikti", "sulmoi", "grabitje", "shpërthen", "tërmet",
    "shembje", "sulm", "shkatërron", "poshtëron", "humbet", "kaos",
}

_CONFLICT_TERMS = {
    "luftë", "konflikt", "sulm", "dhunë", "tension", "protestë", "krizë",
    "emergjencë", "vrasje", "armë", "bombë", "shpërthim", "betejë",
    "kundërshtim", "grevë", "bllokim", "embargo", "sanksion", "represion",
    "persekutim", "pushtim", "agresion", "luftëtar", "militant", "terrorist",
    "terrorizëm", "gjenocid", "masakër", "kapitullo", "thyer", "luftarak",
}

_ATTR_VERBS = {
    "tha", "thotë", "thanë", "deklaroi", "deklaron", "shtoi", "shton",
    "theksoi", "sqaroi", "konfirmoi", "nënvizoi", "pohoi", "mohoi",
    "bëri", "thekson", "njoftoi", "informoi", "tregoi", "shpjegoi",
}

_ANON_PHRASES = {
    "sipas burimeve", "burime të besueshme", "sipas të dhënave",
    "burime diplomatike", "media raporton", "burime të afërta",
    "sipas mediave", "burime të informuara", "siç raporton",
}

# ══════════════════════════════════════════════════════════════════════════════
#  Inflection-aware lexicon matching helpers
# ══════════════════════════════════════════════════════════════════════════════

def _build_lex_index(lexicon: set, min_prefix: int = 4) -> tuple[frozenset, frozenset]:
    """
    Build (exact_set, prefix_set) for O(1) inflection-aware matching.

    exact_set   — all single-word lexicon entries for exact lookup.
    prefix_set  — 4-char prefixes of single-word entries with len ≥ min_prefix.

    Matching rule: a text word matches if it is in exact_set OR its first
    min_prefix characters are in prefix_set.  This catches most Albanian
    inflected forms (luftën → luft, skandalin → skan …) without a full stemmer.
    Multi-word phrases are excluded (they require substring search).
    """
    exact = frozenset(w for w in lexicon if " " not in w)
    prefix_set = frozenset(
        w[:min_prefix] for w in lexicon
        if " " not in w and len(w) >= min_prefix
    )
    return exact, prefix_set


def _lex_count(words: list[str], exact: frozenset, prefix_set: frozenset,
               min_prefix: int = 4) -> int:
    """Count words matching a lexicon index (exact or inflected via prefix)."""
    n = 0
    for w in words:
        if w in exact or (len(w) >= min_prefix and w[:min_prefix] in prefix_set):
            n += 1
    return n


# Pre-build lexicon indices at import time (microseconds, done once)
_LEX_POS_EXACT,  _LEX_POS_PRE   = _build_lex_index(_LEX_POSITIVE)
_LEX_NEG_EXACT,  _LEX_NEG_PRE   = _build_lex_index(_LEX_NEGATIVE)
_LEX_ANX_EXACT,  _LEX_ANX_PRE   = _build_lex_index(_LEX_ANXIETY)
_SENS_EXACT,     _SENS_PRE       = _build_lex_index(_SENSATIONAL)
_CONF_EXACT,     _CONF_PRE       = _build_lex_index(_CONFLICT_TERMS)
_ATTR_EXACT,     _ATTR_PRE       = _build_lex_index(_ATTR_VERBS)
_FORM_EXACT,     _FORM_PRE       = _build_lex_index(_LEX_FORMAL)
_INFORM_EXACT,   _INFORM_PRE     = _build_lex_index(_LEX_INFORMAL)
_CONJ_EXACT,     _CONJ_PRE       = _build_lex_index(_LEX_CONJUNCTION)
# Hedging: single-word entries use prefix index; multi-word use substring search
_HEDGE_EXACT,    _HEDGE_PRE      = _build_lex_index({h for h in _LEX_HEDGING if " " not in h})
_HEDGE_PHRASES                   = frozenset(h for h in _LEX_HEDGING if " " in h)

# ── Regex patterns ─────────────────────────────────────────────────────────────

# Item 7: require next token to start uppercase — avoids splitting on "3.5 km",
# decimal numbers, and mid-word periods in URLs/codes.
_RE_SENT_SPLIT   = re.compile(r'(?<=[.!?])\s+(?=[A-ZËÇI"«“«])')
_RE_NUMBER       = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_RE_QUOTE_BLOCK  = re.compile(r'["""„"‟«»]([^"""„"‟«»]{3,300})["""„"‟«»]')
_RE_EXCL         = re.compile(r"!")
_RE_QUEST        = re.compile(r"\?")
_RE_PARA_SPLIT   = re.compile(r"\n\s*\n|\n")
_RE_VOWEL        = re.compile(r"[aeiouë]")
# Item 10: named entity — require mid-sentence position by excluding
# all-uppercase tokens (headlines/acronyms) and requiring ≥3 chars.
_RE_NAMED_ENTITY = re.compile(
    r"(?<!\A)(?<!\. )(?<!\n)\b([A-ZËÇI][a-zëçA-ZËÇI]{2,}"
    r"(?:\s+[A-ZËÇI][a-zëçA-ZËÇI]{2,}){0,2})\b"
)


# Item 8: MATTR — Moving Average Type-Token Ratio (window=50 words).
# Unlike plain TTR it is length-independent: short articles no longer
# get artificially high scores.
def _mattr(words: list[str], window: int = 50) -> float:
    n = len(words)
    if n < window:
        return len(set(words)) / max(n, 1)
    ttrs = [len(set(words[i:i + window])) / window for i in range(n - window + 1)]
    return float(np.mean(ttrs))
# Named source + attribution verb; allow optional comma/colon before verb
_RE_NAMED_SOURCE = re.compile(
    r"\b[A-ZËÇI][a-zëçA-ZËÇI]+(?:\s+[A-ZËÇI][a-zëçA-ZËÇI]+)?\s*[,:]?\s+(?:"
    + "|".join(sorted(_ATTR_VERBS, key=len, reverse=True))
    + r")\b"
)
_CLICKBAIT_RES = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bdo t[ëe] besoni\b", r"\bja pse\b", r"\bja si\b", r"\bja çfarë\b",
        r"\bnuk do ta besoni\b", r"\bshikoni si\b",
        r"\b\d+\s+arsye\b", r"\b\d+\s+mënyra\b",
        r"\bky [eë]sht[eë] sekreti\b", r"\bzbuloni\b",
        r"\bfshehtas\b", r"\bkush [eë]sht[eë]\b",
        r"\bpse [eë]sht[eë]\b", r"\bsi t[aë]\b",
    ]
]

# ══════════════════════════════════════════════════════════════════════════════
#  Main feature extractor
# ══════════════════════════════════════════════════════════════════════════════

class ArticleFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    47-feature extractor for Albanian news articles (v3).

    Workflow:
      1. extractor = ArticleFeatureExtractor()
      2. extractor.fit_events(corpus_df)     # event clusters on FULL corpus
      3. extractor.fit(train_df)             # temporal bounds on training split
      4. train_feats = extractor.transform(train_df)
      5. val_feats   = extractor.transform(val_df)
    """

    FEATURE_NAMES: list[str] = [
        # LEX (11)
        "lex_char_count", "lex_title_char_count", "lex_avg_title_word_len",
        "lex_num_sentences", "lex_avg_sent_len",
        "lex_num_numbers", "lex_long_word_ratio",
        "lex_type_token_ratio", "lex_upper_word_ratio",
        "lex_excl_per_sent", "lex_question_per_sent",
        # CRED (5) — cred_manipulation_score removed (noisy composite)
        "cred_sig_source_attribution", "cred_sig_entity_density",
        "cred_sig_citation_links", "cred_sig_clickbait",
        "cred_sig_has_author",
        # DISC (9)
        "disc_num_quotes", "disc_quote_density", "disc_quote_char_ratio",
        "disc_attribution_density", "disc_hedging_density",
        "disc_number_per_sent", "disc_sent_len_std", "disc_first_sent_len",
        "disc_avg_para_len",
        # EMO (10)
        "emo_positive_density", "emo_negative_density",
        "emo_polarity_score", "emo_title_positive", "emo_title_negative",
        "emo_title_polarity", "emo_extremity",
        "emo_title_body_agree", "emo_anxiety_density", "emo_total_density",
        # CB (5)
        "cb_title_cb_word_count", "cb_body_cb_density",
        "cb_title_excl_count", "cb_body_excl_density", "cb_title_label",
        # EVT (4)
        "evt_has_cluster", "evt_conflict_score",
        "evt_high_conflict", "evt_entity_diversity",
        # READ (8)
        "read_lexical_density", "read_function_word_ratio", "read_hapax_ratio",
        "read_avg_syllables", "read_fk_proxy",
        "read_conjunction_density", "read_opener_diversity", "read_formal_register",
    ]

    def __init__(self, n_event_clusters: int = 50):
        self.n_event_clusters = n_event_clusters
        self._min_date: Optional[pd.Timestamp] = None
        self._max_date: Optional[pd.Timestamp] = None
        self._median_year:  Optional[float] = None
        self._median_month: Optional[float] = None
        self._cluster_tfidf:  Optional[TfidfVectorizer] = None
        self._cluster_kmeans: Optional[MiniBatchKMeans]  = None
        self._cluster_multi:  dict[int, bool] = {}
        self._stat_scaler: Optional[StandardScaler] = None

    # ── public API ─────────────────────────────────────────────────────────────

    def fit_events(self, corpus_df: pd.DataFrame) -> "ArticleFeatureExtractor":
        """
        Fit event clusters on corpus_df.

        Call with the FULL corpus (all splits) for best topic coverage.
        Event clustering is unsupervised — no labels are used — so fitting
        on the full corpus does NOT cause label leakage.
        """
        texts = self._prep_texts(corpus_df)
        n = len(texts)
        k = min(self.n_event_clusters, max(10, n // 50))

        self._cluster_tfidf = TfidfVectorizer(
            max_features=5_000, ngram_range=(1, 1),
            min_df=3, sublinear_tf=True, strip_accents=None,
        )
        X = self._cluster_tfidf.fit_transform(texts)

        self._cluster_kmeans = MiniBatchKMeans(
            n_clusters=k, random_state=42, batch_size=1024, n_init=5,
        )
        labels_arr = self._cluster_kmeans.fit_predict(X)

        sources = corpus_df["source"].fillna("unknown").tolist() if "source" in corpus_df.columns else ["unknown"] * n
        cluster_sources: dict[int, set] = {}
        for cid, src in zip(labels_arr.tolist(), sources):
            cluster_sources.setdefault(cid, set()).add(src)
        self._cluster_multi = {cid: len(srcs) >= 2 for cid, srcs in cluster_sources.items()}
        return self

    def fit(self, train_df: pd.DataFrame, y=None) -> "ArticleFeatureExtractor":
        """Fit temporal bounds from training data."""
        self._fit_temporal(train_df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with all FEATURE_NAMES columns."""
        rows = df.apply(self._extract_all, axis=1)
        return pd.DataFrame(list(rows), columns=self.FEATURE_NAMES, index=df.index)

    def get_feature_names_out(self) -> np.ndarray:
        return np.array(self.FEATURE_NAMES)

    # ── internal fitting helpers ───────────────────────────────────────────────

    def _fit_temporal(self, df: pd.DataFrame) -> None:
        if "pub_date" not in df.columns:
            return
        dates = pd.to_datetime(df["pub_date"], errors="coerce").dropna()
        if len(dates) == 0:
            return
        self._min_date    = dates.min()
        self._max_date    = dates.max()
        self._median_year  = float(dates.dt.year.median())
        self._median_month = float(dates.dt.month.median())

    # ── extraction ─────────────────────────────────────────────────────────────

    def _extract_all(self, row) -> list[float]:
        feats = self._extract_stateless(row)
        feats.update(self._evt_features(row, feats))
        return [float(feats.get(name, 0.0)) for name in self.FEATURE_NAMES]

    def _extract_stateless(self, row) -> dict:
        """
        Compute all stateless features (SRC and TEMP groups are no longer extracted).
        Returns a dict keyed by feature name; 'cred_event_conflict' is also included
        as an intermediate value consumed by _evt_features.
        """
        title   = str(row.get("title",   "") or "")
        content = str(row.get("content", "") or "")

        # ── tokenise ──────────────────────────────────────────────────────────
        words      = content.split()
        n_words    = max(len(words), 1)
        n_chars    = max(len(content), 1)
        sentences  = [s for s in _RE_SENT_SPLIT.split(content) if s.strip()]
        n_sents    = max(len(sentences), 1)
        # word_lower already has punctuation stripped — used for all lexicon matching
        word_lower = [w.lower().strip(string.punctuation) for w in words if w.strip(string.punctuation)]
        n_wl       = max(len(word_lower), 1)
        freq       = Counter(word_lower)

        t_words   = title.split()
        n_t_words = max(len(t_words), 1)
        n_t_chars = max(len(title), 1)
        t_lower   = [w.lower().strip(string.punctuation) for w in t_words]

        # ── LEX ───────────────────────────────────────────────────────────────
        num_numbers    = len(_RE_NUMBER.findall(content))
        long_words     = sum(1 for w in word_lower if len(w) > 6)
        avg_t_wlen     = sum(len(w) for w in t_lower) / n_t_words if t_lower else 0.0
        ttr            = _mattr(word_lower)          # item 8: MATTR, length-independent
        upper_ratio    = sum(1 for w in words if len(w) > 1 and w.isupper()) / n_words
        excl_per_sent  = len(_RE_EXCL.findall(content)) / n_sents
        quest_per_sent = len(_RE_QUEST.findall(content)) / n_sents

        lex = {
            "lex_char_count":        float(n_chars),
            "lex_title_char_count":  float(n_t_chars),
            "lex_avg_title_word_len":avg_t_wlen,
            "lex_num_sentences":     float(n_sents),
            "lex_avg_sent_len":      n_words / n_sents,
            "lex_num_numbers":       float(num_numbers),
            "lex_long_word_ratio":   long_words / n_wl,
            "lex_type_token_ratio":  ttr,
            "lex_upper_word_ratio":  upper_ratio,
            "lex_excl_per_sent":     excl_per_sent,
            "lex_question_per_sent": quest_per_sent,
        }

        # ── CRED ──────────────────────────────────────────────────────────────
        named_src_cnt  = len(_RE_NAMED_SOURCE.findall(content))
        anon_src_cnt   = sum(1 for ph in _ANON_PHRASES if ph in content.lower())
        citation_links = named_src_cnt + anon_src_cnt

        # Item 10: exclude sentence-initial words (always capitalised) by
        # scanning mid-sentence tokens only (words[1:] per sentence).
        ne_candidates = []
        for sent in sentences:
            sent_words = sent.split()
            for w in sent_words[1:]:
                wc = w.strip(string.punctuation)
                if (len(wc) >= 3 and wc[0].isupper()
                        and not wc.isupper()         # skip ALL-CAPS acronyms
                        and wc.lower() not in _LEX_FUNCTION_WORDS):
                    ne_candidates.append(wc)
        ne_density    = len(ne_candidates) / n_wl

        # Inflection-aware lexicon counts (v3: prefix matching)
        pos_cnt  = _lex_count(word_lower, _LEX_POS_EXACT, _LEX_POS_PRE)
        neg_cnt  = _lex_count(word_lower, _LEX_NEG_EXACT, _LEX_NEG_PRE)
        anx_cnt  = _lex_count(word_lower, _LEX_ANX_EXACT, _LEX_ANX_PRE)
        sens_cnt = _lex_count(word_lower, _SENS_EXACT,    _SENS_PRE)
        emo_total = pos_cnt + neg_cnt + anx_cnt
        emo_language_signal = emo_total / n_wl

        cb_body_cnt = sum(1 for p in _CLICKBAIT_RES if p.search(content))
        cb_signal   = min(1.0, cb_body_cnt / 3.0)

        has_author = float(str(row.get("author", "") or "").strip().lower() not in ("", "unknown"))

        conflict_cnt   = _lex_count(word_lower, _CONF_EXACT, _CONF_PRE)
        conflict_score = min(1.0, conflict_cnt / max(n_wl * 0.02, 1))

        src_attr_signal = min(1.0, named_src_cnt / max(n_sents * 0.15, 1))

        cred_feats = {
            "cred_sig_source_attribution": src_attr_signal,
            "cred_sig_entity_density":     ne_density,
            "cred_sig_citation_links":     min(1.0, citation_links / max(n_sents * 0.15, 1)),
            "cred_sig_clickbait":          cb_signal,
            "cred_sig_has_author":         has_author,
            "cred_event_conflict":         conflict_score,  # intermediate for _evt_features
        }

        # ── DISC ──────────────────────────────────────────────────────────────
        quote_blocks  = _RE_QUOTE_BLOCK.findall(content)
        n_quotes      = len(quote_blocks)
        quoted_chars  = sum(len(q) for q in quote_blocks)
        # Attribution verbs: use word_lower (punctuation-stripped) with prefix matching
        attr_cnt      = _lex_count(word_lower, _ATTR_EXACT, _ATTR_PRE)
        # Hedging: single-word entries via prefix index; multi-word phrases via substring
        hedge_cnt     = (
            _lex_count(word_lower, _HEDGE_EXACT, _HEDGE_PRE)
            + sum(1 for ph in _HEDGE_PHRASES if ph in content.lower())
        )
        sent_lens     = [len(s.split()) for s in sentences]
        sent_len_std  = float(np.std(sent_lens)) if len(sent_lens) > 1 else 0.0
        first_sent_len = float(sent_lens[0]) if sent_lens else 0.0

        paras        = [p for p in _RE_PARA_SPLIT.split(content) if p.strip()]
        avg_para_len = n_words / max(len(paras), 1)

        disc_feats = {
            "disc_num_quotes":          float(n_quotes),
            "disc_quote_density":       n_quotes / n_sents,
            "disc_quote_char_ratio":    quoted_chars / n_chars,
            "disc_attribution_density": attr_cnt / n_sents,
            "disc_hedging_density":     hedge_cnt / n_wl,
            "disc_number_per_sent":     num_numbers / n_sents,
            "disc_sent_len_std":        sent_len_std,
            "disc_first_sent_len":      first_sent_len,
            "disc_avg_para_len":        avg_para_len,
        }

        # ── EMO ───────────────────────────────────────────────────────────────
        pos_den   = pos_cnt / n_wl
        neg_den   = neg_cnt / n_wl
        sent_sum  = pos_cnt + neg_cnt + 1e-9
        polarity  = (pos_cnt - neg_cnt) / sent_sum
        extremity = abs(polarity)

        t_pos      = _lex_count(t_lower, _LEX_POS_EXACT, _LEX_POS_PRE)
        t_neg      = _lex_count(t_lower, _LEX_NEG_EXACT, _LEX_NEG_PRE)
        t_sum      = t_pos + t_neg + 1e-9
        t_polarity = (t_pos - t_neg) / t_sum
        t_pos_den  = t_pos / max(n_t_words, 1)
        t_neg_den  = t_neg / max(n_t_words, 1)

        agree = 1.0 if (np.sign(polarity) == np.sign(t_polarity) or
                        (abs(polarity) < 0.05 and abs(t_polarity) < 0.05)) else 0.0

        emo_feats = {
            "emo_positive_density":  pos_den,
            "emo_negative_density":  neg_den,
            "emo_polarity_score":    polarity,
            "emo_title_positive":    t_pos_den,
            "emo_title_negative":    t_neg_den,
            "emo_title_polarity":    t_polarity,
            "emo_extremity":         extremity,
            "emo_title_body_agree":  agree,
            "emo_anxiety_density":   anx_cnt / n_wl,
            "emo_total_density":     emo_total / n_wl,
        }

        # ── CB ────────────────────────────────────────────────────────────────
        cb_t_words       = _lex_count(t_lower, _SENS_EXACT, _SENS_PRE)
        cb_t_excl        = len(_RE_EXCL.findall(title))
        cb_body_excl_den = len(_RE_EXCL.findall(content)) / n_wl
        cb_t_score       = min(1.0, (
            cb_t_words * 0.25 +
            cb_t_excl  * 0.25 +
            float(any(p.search(title) for p in _CLICKBAIT_RES)) * 0.50
        ))

        cb_feats = {
            "cb_title_cb_word_count": float(cb_t_words),
            "cb_body_cb_density":     cb_body_cnt / n_wl,
            "cb_title_excl_count":    float(cb_t_excl),
            "cb_body_excl_density":   cb_body_excl_den,
            "cb_title_label":         cb_t_score,
        }

        # ── READ ──────────────────────────────────────────────────────────────
        content_words = [w for w in word_lower if len(w) > 3 and w not in _LEX_FUNCTION_WORDS]
        func_words    = [w for w in word_lower if w in _LEX_FUNCTION_WORDS]
        hapax         = sum(1 for c in freq.values() if c == 1)
        avg_syl       = sum(_syllables(w) for w in word_lower) / n_wl
        # Item 9: replace FK (English-calibrated constants) with mean chars/word —
        # a language-agnostic word-complexity measure that works for Albanian.
        avg_word_len_chars = sum(len(w) for w in word_lower) / max(n_wl, 1)
        fk_proxy      = avg_word_len_chars
        conj_cnt      = _lex_count(word_lower, _CONJ_EXACT, _CONJ_PRE)
        openers       = [s.split()[0].lower() if s.split() else "" for s in sentences]
        opener_div    = len(set(openers)) / n_sents
        formal_cnt    = _lex_count(word_lower, _FORM_EXACT,   _FORM_PRE)
        informal_cnt  = _lex_count(word_lower, _INFORM_EXACT, _INFORM_PRE)
        formal_reg    = (formal_cnt - informal_cnt) / n_wl

        read_feats = {
            "read_lexical_density":     len(content_words) / n_wl,
            "read_function_word_ratio": len(func_words) / n_wl,
            "read_hapax_ratio":         hapax / n_wl,
            "read_avg_syllables":       avg_syl,
            "read_fk_proxy":            fk_proxy,
            "read_conjunction_density": conj_cnt / n_wl,
            "read_opener_diversity":    opener_div,
            "read_formal_register":     formal_reg,
        }

        result = {}
        result.update(lex)
        result.update(cred_feats)
        result.update(disc_feats)
        result.update(emo_feats)
        result.update(cb_feats)
        result.update(read_feats)
        result["_ne_candidates"] = ne_candidates  # intermediate: consumed by _evt_features
        return result

    def _evt_features(self, row, prior_feats: dict) -> dict:
        content = str(row.get("content", "") or "")

        ne_matches = prior_feats.get("_ne_candidates", [])
        n_entities = len(ne_matches)
        ne_uniq    = len(set(ne_matches))
        ne_div     = ne_uniq / max(n_entities, 1)

        conflict_score = prior_feats.get("cred_event_conflict", 0.0)
        high_conflict  = float(conflict_score > 0.3)

        if self._cluster_kmeans is not None and self._cluster_tfidf is not None:
            vec = self._cluster_tfidf.transform([content])
            cid = int(self._cluster_kmeans.predict(vec)[0])
            has_cluster = float(self._cluster_multi.get(cid, False))
        else:
            cid = -1
            has_cluster = 0.0

        return {
            "evt_has_cluster":      has_cluster,
            "evt_conflict_score":   conflict_score,
            "evt_high_conflict":    high_conflict,
            "evt_entity_diversity": ne_div,
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _prep_texts(df: pd.DataFrame) -> list[str]:
        titles   = df["title"].fillna("").astype(str) if "title" in df.columns else pd.Series([""] * len(df))
        contents = df["content"].fillna("").astype(str) if "content" in df.columns else pd.Series([""] * len(df))
        return (titles + " " + contents).tolist()


# ══════════════════════════════════════════════════════════════════════════════
#  TF-IDF extractor (for classical ML models — unchanged API)
# ══════════════════════════════════════════════════════════════════════════════

class TfidfFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Combined word + character TF-IDF on preprocessed text.
    MUST be fit() on training data only to avoid leakage.
    Uses text_full_processed if available, else content.
    """

    def __init__(
        self,
        max_features_word: int = 30_000,
        max_features_char: int = 20_000,
        ngram_word: tuple = (1, 2),
        ngram_char: tuple = (2, 4),
        sublinear_tf: bool = True,
        min_df: int = 3,
    ):
        self.max_features_word = max_features_word
        self.max_features_char = max_features_char
        self.ngram_word        = ngram_word
        self.ngram_char        = ngram_char
        self.sublinear_tf      = sublinear_tf
        self.min_df            = min_df

        self._word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=ngram_word,
            max_features=max_features_word, sublinear_tf=sublinear_tf,
            min_df=min_df, strip_accents=None,
        )
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=ngram_char,
            max_features=max_features_char, sublinear_tf=sublinear_tf,
            min_df=min_df, strip_accents=None,
        )

    def fit(self, X, y=None):
        texts = self._get_texts(X)
        self._word_vec.fit(texts)
        self._char_vec.fit(texts)
        return self

    def transform(self, X):
        texts = self._get_texts(X)
        return hstack([self._word_vec.transform(texts), self._char_vec.transform(texts)])

    def _get_texts(self, X):
        if isinstance(X, pd.DataFrame):
            if "text_full_processed" in X.columns:
                return X["text_full_processed"].fillna("").tolist()
            import logging
            logging.getLogger(__name__).warning(
                "TfidfFeatureExtractor: 'text_full_processed' column not found; "
                "falling back to 'content'."
            )
            if "content" in X.columns:
                return X["content"].fillna("").tolist()
        return list(X)


# ══════════════════════════════════════════════════════════════════════════════
#  Combined feature matrix (for classical ML models)
# ══════════════════════════════════════════════════════════════════════════════

def build_feature_matrix(
    df: pd.DataFrame,
    tfidf_extractor: Optional[TfidfFeatureExtractor] = None,
    feat_extractor: Optional[ArticleFeatureExtractor] = None,
    fit: bool = True,
    corpus_df: Optional[pd.DataFrame] = None,
) -> tuple:
    """
    Build (X_sparse, tfidf_extractor, feat_extractor, stat_arr).

    Call with fit=True on TRAINING data only.
    Call with fit=False (pass fitted extractors) on val/test.
    """
    if feat_extractor is None:
        feat_extractor = ArticleFeatureExtractor()
    if tfidf_extractor is None:
        tfidf_extractor = TfidfFeatureExtractor()

    if fit:
        evt_corpus = corpus_df if corpus_df is not None else df
        feat_extractor.fit_events(evt_corpus)
        stat_feats  = feat_extractor.fit_transform(df)
        tfidf_feats = tfidf_extractor.fit_transform(df)
        stat_arr_raw = (stat_feats.values if hasattr(stat_feats, "values") else np.array(stat_feats)).astype(np.float32)
        stat_arr_raw = np.nan_to_num(stat_arr_raw, nan=0.0)
        scaler = StandardScaler()
        stat_arr = scaler.fit_transform(stat_arr_raw).astype(np.float32)
        feat_extractor._stat_scaler = scaler
    else:
        stat_feats  = feat_extractor.transform(df)
        tfidf_feats = tfidf_extractor.transform(df)
        stat_arr_raw = (stat_feats.values if hasattr(stat_feats, "values") else np.array(stat_feats)).astype(np.float32)
        stat_arr_raw = np.nan_to_num(stat_arr_raw, nan=0.0)
        scaler = getattr(feat_extractor, "_stat_scaler", None)
        stat_arr = scaler.transform(stat_arr_raw).astype(np.float32) if scaler is not None else stat_arr_raw

    X = hstack([tfidf_feats, csr_matrix(stat_arr)])
    return X, tfidf_extractor, feat_extractor, stat_arr


# ══════════════════════════════════════════════════════════════════════════════
#  Dataset builders — produce the three output datasets
# ══════════════════════════════════════════════════════════════════════════════

def build_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    out_dir: str,
    scale: bool = True,
    transformer_train_df: Optional[pd.DataFrame] = None,
    transformer_val_df: Optional[pd.DataFrame] = None,
    transformer_test_df: Optional[pd.DataFrame] = None,
) -> ArticleFeatureExtractor:
    """
    Produce three dataset types in out_dir:
      features_{train,val,test}.csv     — 47 engineered features
      transformer_{train,val,test}.csv  — title, content, label, source, odate
      loso_full.csv                     — full labeled corpus for LOSO evaluation

    Parameters
    ----------
    train_df, val_df, test_df : source-aware splits (train should be balanced)
    corpus_df : FULL pre-balance corpus — used for event clustering (unsupervised,
                no leakage) and LOSO dataset. Must NOT be a post-balance concat.
    out_dir   : output directory path
    scale     : if True, apply StandardScaler to features (fitted on train only)
    """
    import logging
    logger = logging.getLogger(__name__)
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Fit event clusters on the FULL corpus for complete topic coverage.
    #    Clustering is unsupervised — using corpus_df does NOT leak labels.
    logger.info("Fitting event clusters on full corpus (%d articles) …", len(corpus_df))
    extractor = ArticleFeatureExtractor(n_event_clusters=50)
    extractor.fit_events(corpus_df)

    # 2. Fit temporal bounds on training split only
    logger.info("Fitting temporal bounds on training split …")
    extractor.fit(train_df)

    # 3. Extract features for each split
    logger.info("Extracting features for train / val / test …")
    train_feats = extractor.transform(train_df)
    val_feats   = extractor.transform(val_df)
    test_feats  = extractor.transform(test_df)

    # 4. Optionally scale features (fitted on train only)
    if scale:
        scaler = StandardScaler()
        train_arr = scaler.fit_transform(train_feats.values)
        val_arr   = scaler.transform(val_feats.values)
        test_arr  = scaler.transform(test_feats.values)
        train_feats = pd.DataFrame(train_arr, columns=ArticleFeatureExtractor.FEATURE_NAMES, index=train_df.index)
        val_feats   = pd.DataFrame(val_arr,   columns=ArticleFeatureExtractor.FEATURE_NAMES, index=val_df.index)
        test_feats  = pd.DataFrame(test_arr,  columns=ArticleFeatureExtractor.FEATURE_NAMES, index=test_df.index)

    # 5. Save FEATURE datasets
    for split_df, feats, name in [
        (train_df, train_feats, "train"),
        (val_df,   val_feats,   "val"),
        (test_df,  test_feats,  "test"),
    ]:
        out_feat = out / f"features_{name}.csv"
        feat_out = feats.copy()
        feat_out.insert(0, "label",  split_df["label"].values)
        feat_out.insert(1, "source", split_df["source"].values)
        feat_out.insert(2, "odate",  split_df["pub_date"].astype(str).values)
        if "country" in split_df.columns:
            feat_out["country"] = split_df["country"].fillna("unknown").values
        feat_out.to_csv(out_feat, index=False, encoding="utf-8-sig")
        logger.info("Features saved → %s (%d rows, %d features)", out_feat, len(feat_out), feats.shape[1])

    # 6. Save TRANSFORMER datasets (raw title + content, no preprocessing).
    # If caller supplied random-split overrides, use those instead of the
    # source-aware splits so the transformer is evaluated on an i.i.d. held-out set.
    _tr_train = transformer_train_df if transformer_train_df is not None else train_df
    _tr_val   = transformer_val_df   if transformer_val_df   is not None else val_df
    _tr_test  = transformer_test_df  if transformer_test_df  is not None else test_df
    for split_df, name in [(_tr_train, "train"), (_tr_val, "val"), (_tr_test, "test")]:
        out_trans = out / f"transformer_{name}.csv"
        trans_out = pd.DataFrame({
            "title":   split_df["title"].fillna("").astype(str).values,
            "content": split_df["content"].fillna("").astype(str).values,
            "label":   split_df["label"].values,
            "source":  split_df["source"].values,
            "odate":   split_df["pub_date"].astype(str).values,
        })
        trans_out.to_csv(out_trans, index=False, encoding="utf-8-sig")
        logger.info("Transformer dataset → %s (%d rows)", out_trans, len(trans_out))

    # 7. Save LOSO dataset (full corpus, unscaled features)
    logger.info("Building LOSO dataset on full corpus (%d articles) …", len(corpus_df))
    _save_loso_dataset(corpus_df, extractor, out / "loso_full.csv")
    logger.info("LOSO dataset → %s", out / "loso_full.csv")

    return extractor


def _save_loso_dataset(
    corpus_df: pd.DataFrame,
    extractor: ArticleFeatureExtractor,
    out_path,
) -> None:
    """Save the LOSO corpus with pre-computed features (unscaled)."""
    import logging
    logger = logging.getLogger(__name__)

    loso_extractor = ArticleFeatureExtractor(n_event_clusters=extractor.n_event_clusters)
    loso_extractor._cluster_tfidf  = extractor._cluster_tfidf
    loso_extractor._cluster_kmeans = extractor._cluster_kmeans
    loso_extractor._cluster_multi  = extractor._cluster_multi
    loso_extractor.fit(corpus_df)

    feats = loso_extractor.transform(corpus_df)
    out = feats.copy()
    out.insert(0, "label",  corpus_df["label"].values)
    out.insert(1, "source", corpus_df["source"].values)
    out.insert(2, "odate",  corpus_df["pub_date"].astype(str).values)

    if "content" in corpus_df.columns:
        out["content"] = corpus_df["content"].fillna("").values
    if "title" in corpus_df.columns:
        out["title"] = corpus_df["title"].fillna("").values
    if "country" in corpus_df.columns:
        out["country"] = corpus_df["country"].fillna("unknown").values
    if "pub_date" in corpus_df.columns:
        out["pub_date"] = corpus_df["pub_date"].astype(str).values

    from pathlib import Path
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


# ══════════════════════════════════════════════════════════════════════════════
#  Convenience loaders (for modeling code)
# ══════════════════════════════════════════════════════════════════════════════

def load_feature_split(
    split_name: str,
    datasets_dir: str = "data/datasets_v4",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load pre-scaled feature matrix and labels for a split.

    Parameters
    ----------
    split_name   : "train", "val", or "test"
    datasets_dir : path to the datasets directory (default: data/datasets_v4)
    """
    from pathlib import Path
    path = Path(datasets_dir) / f"features_{split_name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {path}\n"
            "Run `python -m pipeline.main` first to generate datasets."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    feat_cols = [c for c in ArticleFeatureExtractor.FEATURE_NAMES if c in df.columns]
    X = df[feat_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    y = df["label"].values.astype(int)
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _syllables(word: str) -> int:
    return max(1, len(_RE_VOWEL.findall(word.lower())))


def _is_nat(val) -> bool:
    try:
        return bool(pd.isna(val))
    except Exception:
        return False
