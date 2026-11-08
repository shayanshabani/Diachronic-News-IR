"""
Part 1.5 - Build the time-split test collection from the rules of Appendix A,
compare it with the official nyt-tc-2026 files, and compute its statistics.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr

Sections
  1. build_test_collection()  : A.2 URL parsing, A.3 collections + docnos,
                                A.4 known-item queries, A.5 topic qrels
  2. write_test_collection()  : write our rebuild in the official file formats
  3. compare_with_official()  : number of differences per file (should be 0)
  4. load_official()          : the official files (used for all experiments)
  5. statistics               : collection sizes, topic distribution, query-length
                                stats, examples, query-term coverage of the target
  6. preprocessing ablation   : effect of the acronym / possessive rules on queries
"""
import hashlib
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import (EXPECTED_COLLECTION_SIZES, MIN_SLUG_CONTENT_TOKENS, MY_TC_DIR,
                    N_KNOWN_ITEM_QUERIES, OFFICIAL_TC_DIR, PATH_TO_TOPIC, PERIODS,
                    TOPICS, URL_REGEX)
from preprocessing import STOP_WORDS, tokenize
from utils import log

PERIOD_IDX = {"P1": 1, "P2": 2}            # P1 -> C1 / KI1, P2 -> C2 / KI2
_ALPHA_RE = re.compile(r"[a-z]+")


# ===========================================================================
# 1. Build
# ===========================================================================
def slug_tokens(slug: str) -> list:
    """A.4: lower-case the slug, split on hyphens, keep purely alphabetic tokens."""
    return [t for t in slug.lower().split("-") if _ALPHA_RE.fullmatch(t)]


def url_hash(web_url: str) -> int:
    """A.4: integer value of the first 12 hex digits of MD5(UTF-8 url)."""
    return int(hashlib.md5(web_url.encode("utf-8")).hexdigest()[:12], 16)


def is_eligible_slug(tokens: list) -> bool:
    """A.4 (ii): >= 3 slug tokens longer than one character and not in
    scikit-learn's ENGLISH_STOP_WORDS (the ORIGINAL list, as prescribed)."""
    n = sum(1 for t in tokens if len(t) > 1 and t not in ENGLISH_STOP_WORDS)
    return n >= MIN_SLUG_CONTENT_TOKENS


def build_test_collection(clean: pd.DataFrame) -> dict:
    """Apply Appendix A to the cleaned articles (must carry `year` and `period`).

    Returns {"P1": {...}, "P2": {...}} where each value holds
      collection : DataFrame[docno, web_url, year, topic]
      queries    : DataFrame[qid, query, docno, year]
      qrels_ki   : DataFrame[qid, iter, docno, rel]
      qrels_topic: DataFrame[tid, iter, docno, rel]
    """
    df = clean[["web_url", "pub_date", "year", "period"]].copy()

    # A.2: URL parsing -> path and slug (NaN for non-matching URLs)
    parts = df["web_url"].str.extract(URL_REGEX)
    df["path"], df["slug"] = parts["path"], parts["slug"]
    log(f"URLs not matching the A.2 pattern: {df['path'].isna().sum():,}")

    # A.4 (i): slug frequency among ALL cleaned articles (both periods)
    slug_count = df["slug"].value_counts()
    df["slug_unique"] = df["slug"].map(slug_count).eq(1)

    out = {}
    for period in PERIODS:
        k = PERIOD_IDX[period]
        # A.3: collection = cleaned articles of the period whose path is in Table 2
        col = df[(df["period"] == period) & df["path"].isin(PATH_TO_TOPIC)].copy()
        col["topic"] = col["path"].map(PATH_TO_TOPIC)
        col = col.sort_values(["pub_date", "web_url"], kind="mergesort").reset_index(drop=True)
        col["docno"] = [f"C{k}-{i:06d}" for i in range(len(col))]
        assert len(col) == EXPECTED_COLLECTION_SIZES[period], \
            f"|C{k}| = {len(col)} != {EXPECTED_COLLECTION_SIZES[period]}"

        # A.4: known-item queries
        col["slug_tokens"] = col["slug"].map(slug_tokens)
        elig = col[col["slug_unique"] & col["slug_tokens"].map(is_eligible_slug)].copy()
        elig["h"] = elig["web_url"].map(url_hash)
        chosen = elig.nsmallest(N_KNOWN_ITEM_QUERIES, "h").sort_values("h", kind="mergesort")
        queries = pd.DataFrame({
            "qid": [f"KI{k}-{i:04d}" for i in range(1, len(chosen) + 1)],
            "query": chosen["slug_tokens"].map(" ".join).values,
            "docno": chosen["docno"].values,
            "year": chosen["year"].values,
        })
        qrels_ki = pd.DataFrame({"qid": queries["qid"], "iter": 0,
                                 "docno": queries["docno"], "rel": 1})

        # A.5: topic qrels = every article of C_k with that topic
        topic_to_tid = {q: tid for tid, (q, _) in TOPICS.items()}
        qrels_topic = pd.DataFrame({"tid": col["topic"].map(topic_to_tid), "iter": 0,
                                    "docno": col["docno"], "rel": 1})

        out[period] = {
            "collection": col[["docno", "web_url", "year", "topic"]],
            "queries": queries,
            "qrels_ki": qrels_ki,
            "qrels_topic": qrels_topic,
            "n_eligible": int(len(elig)),
        }
        log(f"C{k}: {len(col):,} docs, {len(elig):,} eligible known items")
    return out


# ===========================================================================
# 2. Write (same formats as the official files)
# ===========================================================================
def _file_names(period: str) -> dict:
    return {"collection": f"collection_{period}.tsv", "queries": f"queries_ki_{period}.tsv",
            "qrels_ki": f"qrels_ki_{period}.txt", "qrels_topic": f"qrels_topics_{period}.txt"}


def write_test_collection(tc: dict, out_dir=MY_TC_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for period, parts in tc.items():
        names = _file_names(period)
        parts["collection"].to_csv(out_dir / names["collection"], sep="\t", index=False)
        parts["queries"].to_csv(out_dir / names["queries"], sep="\t", index=False)
        for key in ("qrels_ki", "qrels_topic"):   # TREC qrels: "qid 0 docno 1", no header
            parts[key].to_csv(out_dir / names[key], sep=" ", index=False, header=False)
    # multiple paths are space-separated, as in the official topics.tsv
    topics = pd.DataFrame([(tid, q, " ".join(p)) for tid, (q, p) in TOPICS.items()],
                          columns=["tid", "query", "paths"])
    topics.to_csv(out_dir / "topics.tsv", sep="\t", index=False)
    log(f"Wrote our test collection to {out_dir}")


# ===========================================================================
# 3. Compare with the official files
# ===========================================================================
def _read_lines(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def compare_with_official(mine=MY_TC_DIR, official=OFFICIAL_TC_DIR) -> pd.DataFrame:
    """Line-by-line comparison of every file. `differing_lines` is the size of the
    symmetric difference of the two line multisets (a line that differs counts
    twice: once as missing, once as extra); `identical_order` additionally checks
    that the files are byte-for-byte identical line by line."""
    rows = []
    files = ["topics.tsv"] + [f for p in PERIODS for f in _file_names(p).values()]
    for name in files:
        a, b = _read_lines(mine / name), _read_lines(official / name)
        sa, sb = pd.Series(a).value_counts(), pd.Series(b).value_counts()
        diff = sa.sub(sb, fill_value=0).abs().sum()
        rows.append({"file": name, "lines_mine": len(a), "lines_official": len(b),
                     "differing_lines": int(diff), "identical_order": a == b})
    return pd.DataFrame(rows).set_index("file")


# ===========================================================================
# 4. Official files (used for all experiments)
# ===========================================================================
def load_official(period: str, official=OFFICIAL_TC_DIR) -> dict:
    names = _file_names(period)
    return {
        "collection": pd.read_csv(official / names["collection"], sep="\t"),
        "queries": pd.read_csv(official / names["queries"], sep="\t"),
        "qrels_ki": pd.read_csv(official / names["qrels_ki"], sep=" ", header=None,
                                names=["qid", "iter", "docno", "rel"]),
        "qrels_topic": pd.read_csv(official / names["qrels_topic"], sep=" ", header=None,
                                   names=["tid", "iter", "docno", "rel"]),
    }


# ===========================================================================
# 5. Statistics for the report
# ===========================================================================
def collection_sizes(off: dict) -> pd.DataFrame:
    rows = []
    for period, parts in off.items():
        k = PERIOD_IDX[period]
        rows.append({"collection": f"C{k}", "period": period,
                     "documents": len(parts["collection"]),
                     "known_item_queries": len(parts["queries"]),
                     "topic_queries": parts["qrels_topic"]["tid"].nunique(),
                     "topic_qrels": len(parts["qrels_topic"])})
    return pd.DataFrame(rows).set_index("collection")


def topic_distribution(off: dict) -> pd.DataFrame:
    """Number (and share) of documents per topic in C1 and C2."""
    tbl = pd.DataFrame({"tid": list(TOPICS), "topic": [q for q, _ in TOPICS.values()]})
    for period, parts in off.items():
        k = PERIOD_IDX[period]
        counts = parts["collection"]["topic"].value_counts()
        tbl[f"C{k}"] = tbl["topic"].map(counts).fillna(0).astype(int)
        tbl[f"C{k}_%"] = (100 * tbl[f"C{k}"] / tbl[f"C{k}"].sum()).round(2)
    tbl["change_in_share_pp"] = (tbl["C2_%"] - tbl["C1_%"]).round(2)
    tbl = tbl.set_index("tid")
    tbl.loc["Total"] = ["", tbl["C1"].sum(), 100.0, tbl["C2"].sum(), 100.0, 0.0]
    return tbl


def _length_stats(lengths: pd.Series) -> dict:
    return {"mean": round(lengths.mean(), 2), "std": round(lengths.std(), 2),
            "min": int(lengths.min()), "p25": lengths.quantile(.25),
            "median": lengths.median(), "p75": lengths.quantile(.75),
            "max": int(lengths.max())}


def query_length_stats(off: dict) -> pd.DataFrame:
    """Query length in (i) raw slug tokens, (ii) tokens after our pipeline,
    (iii) content tokens after stop-word removal (what BM25 actually sees)."""
    rows = []
    for period, parts in off.items():
        q = parts["queries"]["query"]
        k = PERIOD_IDX[period]
        for view, lengths in [
            ("slug tokens", q.str.split().str.len()),
            ("pipeline tokens", q.map(lambda s: len(tokenize(s)))),
            ("pipeline tokens, no stop words", q.map(lambda s: len(tokenize(s, remove_stopwords=True)))),
        ]:
            rows.append({"queries": f"KI{k}", "length unit": view, **_length_stats(lengths)})
    return pd.DataFrame(rows).set_index(["queries", "length unit"])


def example_queries(off: dict, n: int = 5) -> pd.DataFrame:
    """The first n queries of each period (in qid order = increasing hash, i.e.
    effectively a random sample) with their target URL."""
    rows = []
    for period, parts in off.items():
        q = parts["queries"].merge(parts["collection"][["docno", "web_url", "topic"]], on="docno")
        for _, r in q.head(n).iterrows():
            rows.append({"qid": r["qid"], "query": r["query"], "year": r["year"],
                         "topic": r["topic"], "target url": r["web_url"]})
    return pd.DataFrame(rows).set_index("qid")


def _attach_targets(off: dict, clean: pd.DataFrame) -> dict:
    """Join each known-item query with the raw text of its target article."""
    text_by_url = clean.set_index("web_url")["text"]
    out = {}
    for period, parts in off.items():
        q = parts["queries"].merge(parts["collection"][["docno", "web_url", "topic"]], on="docno")
        q["text"] = q["web_url"].map(text_by_url)
        assert q["text"].notna().all(), "target article missing from cleaned data"
        out[period] = q
    return out


def _coverage(q: pd.DataFrame, remove_stopwords: bool, **tok_kw) -> pd.DataFrame:
    """Per query: #query terms, #terms that occur in the target article."""
    rows = []
    for query, text in zip(q["query"], q["text"]):
        qt = tokenize(query, remove_stopwords=remove_stopwords, **tok_kw)
        dt = set(tokenize(text, **tok_kw))
        rows.append((len(qt), sum(t in dt for t in qt)))
    return pd.DataFrame(rows, columns=["n_terms", "n_found"], index=q.index)


def _summarise_coverage(cov: pd.DataFrame) -> dict:
    cov = cov[cov["n_terms"] > 0]
    frac = cov["n_found"] / cov["n_terms"]
    return {"n_queries": len(cov),
            "micro_fraction": round(cov["n_found"].sum() / cov["n_terms"].sum(), 4),
            "macro_fraction": round(frac.mean(), 4),
            "queries_all_terms_found": round((frac == 1).mean(), 4),
            "queries_no_term_found": round((frac == 0).mean(), 4)}


def query_term_coverage(off: dict, clean: pd.DataFrame):
    """Fraction of (preprocessed) query terms that occur in the target article.

    micro = sum(found) / sum(terms) over all query terms of a period
    macro = mean over queries of found/terms.
    Reported for all terms and for content terms (stop words removed).
    Also returns per-year coverage (to explain the P1/P2 difference) and the
    individual query terms that are most often missing.
    """
    targets = _attach_targets(off, clean)
    summary, by_year, missing = [], [], []
    for period, q in targets.items():
        k = PERIOD_IDX[period]
        for view, rs in [("all terms", False), ("content terms", True)]:
            cov = _coverage(q, remove_stopwords=rs)
            summary.append({"queries": f"KI{k}", "terms": view, **_summarise_coverage(cov)})
            if rs:
                cov["year"] = q["year"]
                g = cov.groupby("year")[["n_terms", "n_found"]].sum()
                for year, r in g.iterrows():
                    by_year.append({"year": year, "queries": f"KI{k}",
                                    "n_queries": int((q["year"] == year).sum()),
                                    "content_terms": int(r["n_terms"]),
                                    "micro_fraction": round(r["n_found"] / r["n_terms"], 4)})
        # which content terms are most often missing from their target?
        miss = pd.Series([t for query, text in zip(q["query"], q["text"])
                          for t in tokenize(query, remove_stopwords=True)
                          if t not in set(tokenize(text))])
        top = miss.value_counts().head(15)
        missing.append(pd.DataFrame({"queries": f"KI{k}", "term": top.index,
                                     "times_missing": top.values}))
    return (pd.DataFrame(summary).set_index(["queries", "terms"]),
            pd.DataFrame(by_year).set_index(["queries", "year"]),
            pd.concat(missing, ignore_index=True))


def slug_style_by_year(clean: pd.DataFrame, off: dict, sample_per_year: int = 300) -> pd.DataFrame:
    """Explains the KI1/KI2 differences: how NYT URL slugs were written each year.

    Per publication year, over the collection articles (C1 u C2):
      eligible_%          share of articles eligible as known items (A.4)
      numeric_slug_%      share of slugs in the 2006-2011 "DDkeyword" style
                          (e.g. "24speakers"), which can never be eligible
      slug_tokens_mean    mean number of alphabetic slug tokens
      slug_is_headline_%  among eligible articles (uniform sample), share whose
                          slug tokens equal the first tokens of the text, i.e. the
                          slug is a copy of the headline rather than a keyword
                          phrase written separately by an editor
      ki_queries          number of official known-item queries from that year
    """
    df = clean[["web_url", "year", "text"]].copy()
    parts = df["web_url"].str.extract(URL_REGEX)
    df["path"], df["slug"] = parts["path"], parts["slug"]
    df = df[df["path"].isin(PATH_TO_TOPIC)].copy()
    df["st"] = df["slug"].map(slug_tokens)
    df["eligible"] = df["st"].map(is_eligible_slug)     # (slug uniqueness ignored here)
    df["numeric"] = df["slug"].str.match(r"^\d")

    def _is_headline(r):
        return r["st"] == tokenize(r["text"])[:len(r["st"])]

    elig = df[df["eligible"]]
    # uniform sample of (at most) `sample_per_year` eligible articles per year
    sample = elig.sample(frac=1.0, random_state=42).groupby("year").head(sample_per_year)
    headline = sample.apply(_is_headline, axis=1).groupby(sample["year"]).mean()

    ki_years = pd.concat([p["queries"]["year"] for p in off.values()]).value_counts()
    out = df.groupby("year").agg(collection_articles=("slug", "size"),
                                 eligible_pct=("eligible", "mean"),
                                 numeric_slug_pct=("numeric", "mean"),
                                 slug_tokens_mean=("st", lambda s: s.str.len().mean()))
    out["slug_is_headline_pct"] = headline
    out[["eligible_pct", "numeric_slug_pct", "slug_is_headline_pct"]] *= 100
    out["ki_queries"] = ki_years.reindex(out.index).fillna(0).astype(int)
    return out.round(1)


def target_text_stats(off: dict, clean: pd.DataFrame) -> pd.DataFrame:
    """Length of the target articles (tokens) and of the queries, per period:
    the denominator against which the coverage must be read."""
    targets = _attach_targets(off, clean)
    rows = []
    for period, q in targets.items():
        k = PERIOD_IDX[period]
        n_tok = q["text"].map(lambda s: len(tokenize(s)))
        rows.append({"queries": f"KI{k}",
                     "target_tokens_mean": round(n_tok.mean(), 1),
                     "target_tokens_median": n_tok.median()})
    return pd.DataFrame(rows).set_index("queries")


# ===========================================================================
# 6. Preprocessing ablation (Part 1.3: "check the effect on a few queries")
# ===========================================================================
ABLATION_VARIANTS = {
    "final (acronyms collapsed, apostrophes deleted)": dict(acronyms=True, possessive="join"),
    "no acronym collapsing": dict(acronyms=False, possessive="join"),
    "possessive 's stripped": dict(acronyms=True, possessive="strip"),
}
ACRONYM_QUERY_TERMS = {"us", "nba", "fbi", "epa", "nfl", "cia", "un", "uk", "nyc", "nhl", "fda"}


def preprocessing_ablation(off: dict, clean: pd.DataFrame):
    """Content-term coverage of the target article under each tokeniser variant,
    on (a) all known-item queries and (b) only the queries that contain an
    acronym term / a possessive-looking slug token. Also returns a few concrete
    example queries with their per-variant coverage."""
    targets = pd.concat(_attach_targets(off, clean).values(), ignore_index=True)
    # Subsets of interest
    qtok = targets["query"].str.split()
    has_acr = qtok.map(lambda ts: any(t in ACRONYM_QUERY_TERMS for t in ts))
    # possessive candidates: target text contains "<word>’s" and the query has "<word>s"
    def _has_possessive(row):
        txt = row["text"].lower().replace("’", "'")
        return any(t.endswith("s") and f"{t[:-1]}'s" in txt for t in row["query"].split())
    has_pos = targets.apply(_has_possessive, axis=1)

    rows = []
    for name, kw in ABLATION_VARIANTS.items():
        cov = _coverage(targets, remove_stopwords=True, **kw)
        for subset, mask in [("all KI1+KI2", slice(None)), ("queries with acronym", has_acr),
                             ("queries with possessive", has_pos)]:
            s = _summarise_coverage(cov[mask] if not isinstance(mask, slice) else cov)
            rows.append({"variant": name, "subset": subset, "queries": s["n_queries"],
                         "micro_fraction": s["micro_fraction"],
                         "queries_all_terms_found": s["queries_all_terms_found"]})
    table = pd.DataFrame(rows).set_index(["subset", "variant"]).sort_index()

    # Concrete examples: 4 acronym queries + 3 possessive queries
    ex_idx = list(targets.index[has_acr][:4]) + list(targets.index[has_pos][:3])
    examples = []
    for i in ex_idx:
        r = targets.loc[i]
        row = {"qid": r["qid"], "query": r["query"]}
        for name, kw in ABLATION_VARIANTS.items():
            qt = tokenize(r["query"], remove_stopwords=True, **kw)
            dt = set(tokenize(r["text"], **kw))
            row[name] = f"{sum(t in dt for t in qt)}/{len(qt)}  missing: " + \
                (", ".join(t for t in qt if t not in dt) or "-")
        examples.append(row)
    return table, pd.DataFrame(examples).set_index("qid")


def stopword_list_info() -> dict:
    """Sanity numbers about the two stop-word lists used."""
    return {"sklearn_ENGLISH_STOP_WORDS": len(ENGLISH_STOP_WORDS),
            "our_lexical_STOP_WORDS": len(STOP_WORDS),
            "removed_from_list": sorted(set(ENGLISH_STOP_WORDS) - set(STOP_WORDS))}
