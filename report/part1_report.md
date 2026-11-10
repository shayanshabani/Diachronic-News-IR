> Earlier working notes from the first experiment run. The final methods, measurements, and interpretation are in [the report](../IRS_HW1_22601496.pdf).

# CS533 Assignment 1: Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News

**Part 1: Data preparation and test collection**

Mohammadshayan Shabani (22601496) · CS533 · m.shabani@bilkent.edu.tr · Assignment No. 1

---

All numbers below are produced by `python src/main.py part1` (about 1.5 minutes on an Apple M1 Pro with 8 cores and 16 GB RAM, Python 3.12). Each table also exists as a `.csv` / `.md` file in `results/part1/`, and the file name is given under each table. The code that produces each item is listed in Section 1.6.

---

## 1.1 Loading and describing the data

The HDF5 file is read once with `pandas.read_hdf(..., key="data")`, which needs `tables` and takes about 80 s. It is then cached as `data/articles.parquet`, which reloads in under 1 s. The index (`_id`) is **not unique**: 10 ids appear twice. We therefore keep it as an ordinary column and use a positional index that preserves the original row order. That order is what "earlier" means in the cleaning rules.

* **Number of articles:** **1,007,004** (raw), published between 2005-01-01 and **2025-05-07**.
* The year of an article is `pub_date.dt.year`, computed on the UTC timestamp exactly as Appendix A.1 prescribes.

**Table 1. Raw article counts, year × category** (`raw_year_x_category.md`; the same table after cleaning is `clean_year_x_category.md`)

| year | Business & Economy | Culture, Arts & Lifestyle | Health & Wellbeing | International News | Lifestyle & Leisure | Other | Politics & Government | Sports & Athletics | Tech, Science & Education | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2005 | 15,841 | 11,800 | 1,418 | 25,981 | 4,048 | 289 | 10,949 | 7,138 | 2,029 | 79,493 |
| 2006 | 26,969 | 16,321 | 1,868 | 32,215 | 4,999 | 854 | 14,688 | 11,946 | 3,602 | **113,462** |
| 2007 | 18,128 | 9,577 | 996 | 15,592 | 4,071 | 1,179 | 11,612 | 9,040 | 3,811 | 74,006 |
| 2008 | 13,245 | 6,510 | 1,054 | 9,707 | 3,332 | 706 | 10,292 | 7,721 | 2,880 | 55,447 |
| 2009 | 1,283 | 1,609 | 270 | 1,556 | 806 | 81 | 694 | 750 | 405 | **7,454** |
| 2010 | 5,333 | 6,060 | 828 | 6,440 | 1,661 | 260 | 3,122 | 3,783 | 1,501 | 28,988 |
| 2011 | 6,382 | 7,285 | 924 | 7,253 | 1,894 | 1,061 | 6,553 | 5,253 | 3,594 | 40,199 |
| 2012 | 11,431 | 12,955 | 1,409 | 14,210 | 3,246 | 2,068 | 12,924 | 10,485 | 7,481 | 76,209 |
| 2013 | 9,539 | 10,675 | 1,176 | 12,013 | 3,096 | 1,924 | 8,697 | 6,802 | 4,736 | 58,658 |
| 2014 | 11,216 | 11,724 | 1,126 | 12,862 | 3,953 | 1,544 | 9,778 | 5,565 | 4,024 | 61,792 |
| 2015 | 7,989 | 11,586 | 1,018 | 11,575 | 3,153 | 813 | 10,007 | 5,183 | 3,604 | 54,928 |
| 2016 | 6,472 | 10,067 | 1,325 | 9,596 | 2,567 | 655 | 8,192 | 4,529 | 3,379 | 46,782 |
| 2017 | 5,567 | 9,920 | 1,391 | 8,521 | 2,268 | 516 | 5,704 | 3,463 | 3,127 | 40,477 |
| 2018 | 4,711 | 9,688 | 1,688 | 7,859 | 2,368 | 572 | 6,180 | 3,082 | 2,730 | 38,878 |
| 2019 | 4,218 | 9,162 | 1,917 | 6,957 | 2,337 | 554 | 7,248 | 2,830 | 2,386 | 37,609 |
| 2020 | 4,840 | 7,672 | 2,366 | 6,573 | 2,179 | 541 | 9,389 | 2,427 | 3,526 | 39,513 |
| 2021 | 4,781 | 6,922 | 2,114 | 7,525 | 1,642 | 693 | 7,819 | 3,129 | 2,712 | 37,337 |
| 2022 | 4,399 | 6,497 | 1,921 | 7,636 | 1,664 | 967 | 6,286 | 2,820 | 2,391 | 34,581 |
| 2023 | 3,865 | 6,597 | 2,080 | 7,058 | 1,216 | 1,315 | 6,378 | 1,449 | 2,214 | 32,172 |
| 2024 | 3,797 | 7,203 | 2,641 | 8,024 | 1,249 | 1,567 | 8,783 | **87** | 2,400 | 35,751 |
| 2025 | 1,525 | 2,476 | 988 | 2,789 | 428 | 523 | 3,567 | **29** | 943 | **13,268** |
| **Total** | 171,531 | 182,306 | 30,518 | 221,942 | 52,177 | 18,682 | 168,862 | 97,511 | 63,475 | **1,007,004** |

**Table 2. Articles per category in each period** (raw: `raw_period_x_category.md`; cleaned: `clean_period_x_category.md`)

| Category | P1 raw | P2 raw | P1 cleaned | P2 cleaned | P1 share (cleaned) | P2 share (cleaned) |
|---|---:|---:|---:|---:|---:|---:|
| Business & Economy | 119,367 | 52,164 | 112,719 | 51,842 | 20.0 % | 12.7 % |
| Culture, Arts & Lifestyle | 94,516 | 87,790 | 91,093 | 86,368 | 16.2 % | 21.2 % |
| Health & Wellbeing | 11,069 | 19,449 | 10,670 | 19,443 | 1.9 % | 4.8 % |
| International News | 137,829 | 84,113 | 126,254 | 84,085 | 22.4 % | 20.7 % |
| Lifestyle & Leisure | 31,106 | 21,071 | 29,067 | 20,747 | 5.2 % | 5.1 % |
| Other | 9,966 | 8,716 | 9,894 | 6,697 | 1.8 % | 1.6 % |
| Politics & Government | 89,309 | 79,553 | 84,715 | 79,464 | 15.0 % | 19.5 % |
| Sports & Athletics | 68,483 | 29,028 | 66,950 | 29,016 | 11.9 % | 7.1 % |
| Tech, Science & Education | 34,063 | 29,412 | 32,374 | 29,322 | 5.7 % | 7.2 % |
| **Total** | **595,708** | **411,296** | **563,736** | **406,984** | 100 % | 100 % |

![Figure 1](../results/part1/clean_monthly_counts.png)

**Figure 1.** Cleaned articles per month: (a) all categories, (b) Sports & Athletics. The dashed line marks the P1/P2 boundary (`results/part1/clean_monthly_counts.png`; monthly numbers in `clean_monthly_counts.csv`).

### Anomalies in the per-year counts

Counting articles per month (Figure 1, `raw_missing_months.json`) explains most of the strange yearly totals. Four anomalies stand out:

1. **2009 is almost empty (7,454 articles, against 55–76 K in the neighbouring years) because of gaps in the data, not because less was published.** There are **24 calendar months with zero articles**: Aug–Nov 2008, **Jan–Oct 2009**, Sep 2010–Jun 2011 (except Feb 2011), and Dec 2013. 2009 is represented only by November and December. The NYT kept publishing during these months, so the gaps come from the way the dataset was collected (for example, failed or skipped archive-API crawls). 2008, 2010 and 2011 are also shortened, for the same reason. Consequences: P1 is not uniform in time, the years around the 2008 financial crisis are under-represented, and any "per-year" analysis (e.g. Part 4.4) must not read the 2009 dip as a real trend.
2. **2025 is a partial year (13,268 articles).** The data end on **2025-05-07**. The monthly rate is normal: 3,113 cleaned articles/month in Jan–Apr 2025 against 2,931/month in 2024. Only the year is truncated, to about 4.2 months, and its last month (May 2025, 686 articles) is itself incomplete.
3. **Sports & Athletics collapses after September 2023 (2024: 87 articles, 2025: 29), while the total volume stays flat.** Sports ran at about 140–230 articles/month from 2022 to mid-2023, fell to 97 in Sep 2023 and 14 in Oct 2023, and stayed in single digits afterwards (Figure 1b; `summary.json → sports_from_2023_by_month`). The other categories do not drop at the same time, so this is not a data gap but an editorial change. In July 2023 the NYT announced that it would disband its sports desk and cover sports through *The Athletic* (bought in 2022). Articles from The Athletic are not in this dataset: no URL contains `nytimes.com/athletic/` (`n_urls_nytimes_athletic = 0`). For us this means the sports topics (baseball, basketball, football, hockey, golf, …) have almost no 2024–25 documents in C2, and Sports' share drops from 11.9 % in P1 to 7.1 % in P2.
4. **2006 is double the size of its neighbours (113,462).** From May to December 2006 the monthly volume jumps from about 5 K to about 10 K and returns to about 6 K in January 2007 (Figure 1a). Every category grows at once, which points to a change in what the source archive includes for those months rather than to real editorial growth.

Other visible trends, which are real and not artefacts:

* the monthly volume falls slowly over time (about 5 K/month in 2005, about 3 K/month in 2017–2025);
* *Business & Economy* shrinks from 20.0 % to 12.7 % of articles, while *Health & Wellbeing* more than doubles its share, with a peak in 2020–21 (COVID-19);
* *Politics & Government* peaks in the US election years 2020 (9,389) and 2024 (8,783);
* there are small Sports peaks at the Tokyo (summer 2021) and Beijing (Feb 2022) Olympics.

These composition shifts matter later: the two periods differ not only in *language* but also in *what is covered*.

---

## 1.2 Cleaning

The three rules are applied **in this order** to the raw data **in its original row order**, keeping the first occurrence each time (`src/part1/cleaning.py`):

**Table 3. Articles removed by each cleaning step** (`cleaning_report.md`)

| Step | Rule | Removed | Remaining |
|---|---|---:|---:|
| – | raw data | – | 1,007,004 |
| (a) | `text` has < 10 whitespace-separated tokens (`str.split()`) | **28,799** | 978,205 |
| (b) | `text` duplicates an earlier article's `text` (exact string match) | **6,914** | 971,291 |
| (c) | `web_url` duplicates an earlier article's `web_url` | **571** | **970,720** |

Final number of articles: **970,720**. This matches the check sum of Appendix A.6, and the code asserts it. In total 36,284 articles (3.6 %) are removed. Most of them are very short texts (headline-only items, briefs, photo captions), which give no useful context to Word2Vec and are poor retrieval units.

---

## 1.3 Preprocessing

### The pipeline

There is **one** tokeniser, `preprocessing.tokenize()` in `src/preprocessing.py`. It is used for the Word2Vec corpora, for every index and for every query. Its steps are:

| # | Step | Decision | Justification |
|---|---|---|---|
| 1 | **Unicode normalisation** | NFKD, then drop combining marks (`café → cafe`, `Pelé → pele`). Map every apostrophe-like character (`’ ‘ ‛ ʼ ´ \` ′`) to `'` and every typographic double quote (`“ ” „ ″`) to `"`. | NYT text uses curly quotes (`Trump’s`) while some older items use `'`. Without this step `trump’s` and `trump's` would be tokenised differently. Folding accents matches the slugs, which are ASCII (`/pele-...`), and avoids two spellings of the same name. |
| 2 | **Lower-casing** | Everything is lower-cased. | Queries (slugs and topic names) are lower-case, so case can never be matched. It also merges sentence-initial and headline capitalisation (`The`/`the`), which roughly halves sparsity for Word2Vec. The price is that proper nouns and common words merge (`Apple`/`apple`, `Trump`/`trump`). This is a real issue for the drift study of Part 2 (e.g. *apple*, *meta*, *delta*), and it will be discussed there, but the queries give us no case information to use. |
| 3 | **Dotted acronyms** | A single letter followed by one or more `.letter` groups (regex `\b[a-z](?:\.[a-z])+\b\.?`) is collapsed: `U.S. → us`, `N.B.A. → nba`, `F.B.I. → fbi`, `E.P.A. → epa`, `N.C.A.A. → ncaa`. A single initial (`J. Smith`) is not touched. | NYT style writes `U.S.`, `F.B.I.`, while the slug queries write `us`, `fbi`, `nba`. Without this step the acronym would be split into letters (`u`, `s`) and could never match the query. See the ablation below. |
| 4 | **Possessives / apostrophes** | Apostrophes are **deleted**, not used as separators: `trump's → trumps`, `don't → dont`, `o'neill → oneill`, `students' → students`. | NYT slugs write possessives and contractions **without** the apostrophe: `chinas-military-…`, `obamas-tax-policy-…`, `donald-trumps-…`, `theyve`, `dont`. Deleting the apostrophe in the text gives exactly the same form. The common alternative (strip `'s`, giving `trump`) makes these query terms impossible to match (ablation below). The cost is that the possessive becomes a separate vocabulary entry (`trumps` ≠ `trump`) and collides with plural/verb forms. For Word2Vec this is mild, because `trumps` occurs in the same contexts as `trump` and gets a similar vector. |
| 5 | **Tokenisation / punctuation** | Simple regex `[a-z0-9]+` on the normalised text. Every other character (punctuation, hyphens, slashes, dashes, non-Latin scripts) is a separator. | Fast (about 15 s for 970 K articles on 8 processes), deterministic, and consistent with the queries: slugs are split on hyphens, so `U.S.-led` → `us led` and `covid-19` → `covid` (+ the number, see 6) on both sides. Library tokenisers (nltk/spacy) would split `don't` into `do n't` and keep hyphenated compounds, which would *not* match the slugs. |
| 6 | **Digits** | Purely numeric tokens (`2016`, `35`, `3`) are dropped. Alphanumeric tokens with at least one letter (`5g`, `g20`, `f35`, `mp3`, `3d`) are kept. | Numbers (years, scores, prices, ages) are very frequent, open-ended (they inflate the vocabulary) and mostly meaningless out of context. By construction a known-item query contains only `[a-z]+` tokens (A.4), and the topic queries contain no digits, so a number can never be matched lexically. Alphanumeric names, however, carry meaning and are useful for embeddings. |
| 7 | **Stop words** | **Kept** in the Word2Vec corpora. **Removed** for lexical retrieval (`tokenize(..., remove_stopwords=True)`): scikit-learn's `ENGLISH_STOP_WORDS` **minus `"us"`**, plus all 1-character tokens. | As the assignment requires, stop words are kept for embeddings: they are part of each word's context window, and gensim's `sample=1e-3` already down-weights them. For lexical retrieval they add cost without discriminating anything. We remove `us` from the stop list because after step 3 `us` mostly means *U.S.*: in a 100 K-article sample, `U.S.`/`US` occurs 5,101 times against 2,513 for the pronoun `us`/`Us`, so about two-thirds of `us` tokens are the country. It also occurs 51 times in the 2,000 known-item queries (`leaders spar over irans aims and us power`). Note: the eligibility rule of A.4 uses the *original* scikit-learn list, as prescribed. That is a separate rule and is not affected. |
| – | **No stemming / lemmatisation** | – | Part 2 measures the drift of *surface forms* that differ only by inflection (`stream` vs `streaming`, Table 1). Stemming would merge them. Word2Vec already places inflections close together, and since slugs use the same surface forms as the text, exact matching works without stemming. |
| – | **No phrase detection** (for now) | – | Left as a possible bonus in Part 2 (gensim `Phrases`). |

The pipeline does not change the known-item queries at all: a slug query is already lower-case, alphabetic and space-separated, so `tokenize(query) == query.split()` (Table 10 shows equal lengths). This is the intended design: the text is brought to the form the slugs are already in.

### Effect of the acronym and possessive rules on the queries

For every known-item query we measure the fraction of its content terms (stop words removed) that occur in its target article, under three tokeniser variants applied to both sides (`preprocessing_ablation.md`):

**Table 4. Ablation of the preprocessing rules: fraction of query terms found in the target article**

| Query subset | # queries | Final pipeline | No acronym collapsing | Possessive `'s` stripped |
|---|---:|---:|---:|---:|
| all KI1 + KI2: terms found (micro) | 2,000 | **0.856** | 0.846 | 0.844 |
| all KI1 + KI2: queries with all terms found | 2,000 | **60.1 %** | 56.7 % | 54.9 % |
| queries containing an acronym (`us, nba, fbi, epa, nfl, cia, un, uk, nyc, …`): terms found | 97 | 0.820 | 0.710 | 0.826 |
| … queries with all terms found | 97 | 54.6 % | **11.3 %** | 57.7 % |
| queries containing a possessive (`<w>s` in the query, `<w>’s` in the text): terms found | 192 | **0.918** | 0.913 | 0.771 |
| … queries with all terms found | 192 | **71.9 %** | 69.3 % | **6.3 %** |

**Table 5. Example queries under each variant** (found/total content terms, and the missing terms; `preprocessing_ablation_examples.md`)

| qid | query | final | no acronym collapsing | `'s` stripped |
|---|---|---|---|---|
| KI1-0009 | leaders spar over irans aims and us power | 6/6 | 5/6 (missing `us`) | 5/6 (missing `irans`) |
| KI1-0131 | us expands drug fight in africa | 4/5 (`fight`) | 3/5 (`us`, `fight`) | 4/5 (`fight`) |
| KI1-0004 | internet customers and advertising sales bolster comcasts profits | 6/7 (`bolster`) | 6/7 | 5/7 (`bolster`, `comcasts`) |
| KI1-0005 | laura osnes star of rodgers hammersteins cinderella | 5/6 (`star`) | 5/6 | 4/6 (`star`, `hammersteins`) |
| KI1-0011 | tomic arrives at us open with game thats still growing | 6/7 (`us`) | 6/7 | 5/7 (`us`, `thats`) |

Interpretation:

* **Acronym collapsing** is what makes acronym queries matchable. Without it only 11 % of these queries have all their terms in the target, against 55 % with it.
* **Deleting apostrophes** (rather than stripping `'s`) is essential for possessive queries: 72 % against 6 % fully matched. Stripping is marginally better on the acronym subset (0.826 vs 0.820). The reason is that `F.B.I.’s` becomes `fbis` under our rule, which then does not match a query term `fbi`. This is the price of matching the slug convention, and on the full query set it is clearly outweighed (0.856 vs 0.844).
* Some terms are missing for reasons no tokeniser can fix: the slug simply uses a word the text does not (`fight`, `bolster`, `star`). That is the vocabulary mismatch that embeddings are supposed to bridge in Part 3.

### Two before/after examples

(`before_after_examples.json`. Chosen automatically as the first article per period that contains a dotted acronym, a curly-apostrophe possessive and a digit.)

**Example 1 (P1, 2005).**

*Before:* `Should the U.S. Get Out of Iraq? Readers respond to David Brooks’s Nov. 20 column, “The Importance of Staying With Iraq.“ Readers respond to David Brooks’s Nov. 20 column, …`

*After (corpus, stop words kept):* `should the us get out of iraq readers respond to david brookss nov column the importance of staying with iraq readers respond to …`

*After (lexical, stop words removed):* `us iraq readers respond david brookss nov column importance staying iraq readers respond …`

This shows `U.S. → us`, the curly possessive `Brooks’s → brookss` (the slug form), the number `20` dropped, and the curly quotes removed. It also shows the downside of rule 4: a name ending in *s* gets `brookss`.

**Example 2 (P2, 2023).**

*Before:* `A Once Lowly Program Gets a Second Shot at the Top San Diego State was poised for a top seed in the 2020 N.C.A.A. tournament before the pandemic led to its cancellation. This year’s team, with three key holdovers, has made a run to the Final Four. SAN DIEGO — What once appeared to be the apex …`

*After (corpus):* `a once lowly program gets a second shot at the top san diego state was poised for a top seed in the ncaa tournament before the pandemic led to its cancellation this years team with three key holdovers has made a run to the final four san diego what once appeared to be the apex …`

*After (lexical):* `lowly program gets second shot san diego state poised seed ncaa tournament pandemic led cancellation years team key holdovers run final san diego appeared apex …`

This shows the four-letter acronym `N.C.A.A. → ncaa`, `2020` dropped, `year’s → years`, the em-dash treated as a separator, and lower-casing of `SAN DIEGO`.

### Tokens per period

**Table 6. Tokens and distinct tokens per period, after preprocessing** (`token_stats_per_period.md`)

| Period | Articles | Tokens (stop words kept) | Distinct tokens | Tokens / article | Distinct tokens with freq ≥ 10 | Tokens (no stop words) | Distinct (no stop words) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 (2005–2014) | 563,736 | 46,599,642 | 240,284 | 82.7 | 67,433 | 26,691,322 | 239,947 |
| P2 (2015–2025) | 406,984 | 29,815,912 | 189,192 | 73.3 | 51,738 | 16,866,378 | 188,856 |
| All | 970,720 | 76,415,554 | 311,700 | 78.7 | 82,107 | 43,557,700 | 311,362 |

* P2 has about 36 % fewer tokens than P1, because it has fewer articles and they are shorter (73 vs 83 tokens per article). The P2 embeddings will therefore be trained on less text.
* "Freq ≥ 10" approximates the Word2Vec vocabulary with `min_count=10` (Part 2): about 67 K words for P1 and about 52 K for P2.
* Removing stop words cuts the number of *tokens* by about 43 % but removes only about 330 *types*.
* Only 117 K of the 312 K distinct tokens are shared by both periods' vocabularies (240 K + 189 K − 312 K). The rest are mostly rare names and typos, but they also include genuinely new words (Part 2.8).

---

## 1.4 Periods and training corpora

* **P1:** 2005 ≤ year ≤ 2014. **P2:** 2015 ≤ year ≤ 2025 (2025 is partial). The two do not overlap.
* `data/corpora/corpus_P1.txt` and `data/corpora/corpus_P2.txt` contain one preprocessed article per line (stop words kept, tokens separated by single spaces), which is the format `Word2Vec(corpus_file=...)` expects.
* **All** cleaned articles are used, with **no down-sampling**. The machine can train on the full corpora, so the 50 % fallback is not needed.

**Table 7. The training corpora** (`corpora.md`; counted by re-reading the written files)

| Corpus | Years | Articles (lines) | Tokens | Size |
|---|---|---:|---:|---:|
| corpus_P1.txt | 2005–2014 | **563,736** | **46,599,642** | 262 MB |
| corpus_P2.txt | 2015–2025 | **406,976** | **29,815,912** | 168 MB |

**8 cleaned P2 articles are not written** to the corpus, because they produce no tokens at all (`empty_after_tokenization.md`). They are Korean-language editions (`/universal/ko/…` and one `/world/asia/south-korean-jehovahs-witnesses.html`) written entirely in Hangul, which our `[a-z0-9]` tokeniser drops. Writing them would create empty lines, which carry no training signal. One of them is in C2, where it will simply be an empty document that no query can retrieve. As the assignment notes, the corpora include the test-collection articles. This is acceptable because Word2Vec is unsupervised and never sees the queries or the relevance judgments.

---

## 1.5 The time-split test collection

### Rebuild and comparison with the official files

`src/part1/test_collection.py` implements Appendix A literally:

* **A.2:** URLs are parsed with the given regex. 210,850 cleaned articles (blogs, `dealbook.nytimes.com`, …) do not match it and get no path or slug.
* **A.3:** C*k* consists of the cleaned articles of period P*k* whose `path` is **exactly** one of the 33 paths of Table 2. Each article's topic is taken from its path (`books` and `books/review` → *books*). The collection is sorted by (`pub_date`, `web_url`) and numbered `C1-000000…`.
* **A.4:** Slug tokens are obtained by lower-casing the slug, splitting on `-` and keeping only `[a-z]+` tokens. An article is eligible if (i) its slug occurs exactly once among the slugs of all cleaned articles of both periods and (ii) at least 3 of its slug tokens are longer than 1 character and not in scikit-learn's `ENGLISH_STOP_WORDS`. We take the 1,000 eligible articles with the smallest `int(md5(url)[:12], 16)`, number them in increasing hash order, and use the slug tokens, joined by spaces, as the query.
* **A.5:** The qrels of topic T*xx* in C*k* are all C*k* articles with that topic.

Our files are written in the official formats to `data/my-tc/` and compared line by line with `nyt-tc-2026/`:

**Table 8a. Comparison with the official files** (`official_comparison.md`)

| File | Lines (ours) | Lines (official) | Differing lines | Identical, incl. order |
|---|---:|---:|---:|:---:|
| topics.tsv | 33 | 33 | 0 | ✓ |
| collection_P1.tsv | 173,604 | 173,604 | 0 | ✓ |
| queries_ki_P1.tsv | 1,001 | 1,001 | 0 | ✓ |
| qrels_ki_P1.txt | 1,000 | 1,000 | 0 | ✓ |
| qrels_topics_P1.txt | 173,603 | 173,603 | 0 | ✓ |
| collection_P2.tsv | 210,665 | 210,665 | 0 | ✓ |
| queries_ki_P2.tsv | 1,001 | 1,001 | 0 | ✓ |
| qrels_ki_P2.txt | 1,000 | 1,000 | 0 | ✓ |
| qrels_topics_P2.txt | 210,664 | 210,664 | 0 | ✓ |

**Number of differences: 0.** Every file is identical to the official one, including line order. (In an earlier version, `topics.tsv` differed only because we had separated the two book paths with a comma; the official file uses a space, and we now do the same.) As required, **the official files are used for all experiments**, and all statistics below are computed on them.

### Collection sizes

**Table 8b. Collection sizes** (`collection_sizes.md`)

| Collection | Period | Documents | Known-item queries | Topic queries | Topic qrels | Eligible known items (before sampling 1,000) |
|---|---|---:|---:|---:|---:|---:|
| C1 | P1 | **173,603** | 1,000 | 32 | 173,603 | 95,306 |
| C2 | P2 | **210,664** | 1,000 | 32 | 210,664 | 183,706 |

Both sizes match A.6. C2 is larger than C1 even though P2 has fewer articles: only 30.8 % of the P1 articles fall under a Table 2 path, against 51.8 % of the P2 articles. Many P1 articles are blog posts or sit under paths outside Table 2, and P1 also has the data gaps described in 1.1. Each document has exactly one topic, so the topic qrels partition the collection.

### Topic distribution of C1 and C2

**Table 9. Documents per topic** (`topic_distribution.md`)

| tid | topic | C1 | C1 % | C2 | C2 % | Δ share (pp) |
|---|---|---:|---:|---:|---:|---:|
| T01 | africa | 3,684 | 2.12 | 2,920 | 1.39 | −0.73 |
| T02 | art | 3,996 | 2.30 | 6,107 | 2.90 | +0.60 |
| T03 | asia | 12,242 | 7.05 | 13,380 | 6.35 | −0.70 |
| T04 | baseball | 12,414 | 7.15 | 5,047 | 2.40 | **−4.75** |
| T05 | basketball | 5,721 | 3.30 | 2,725 | 1.29 | −2.01 |
| T06 | books | 3,060 | 1.76 | 5,998 | 2.85 | +1.09 |
| T07 | dance | 1,255 | 0.72 | 2,124 | 1.01 | +0.29 |
| T08 | economy | 1,170 | 0.67 | 3,123 | 1.48 | +0.81 |
| T09 | europe | 11,193 | 6.45 | 20,357 | 9.66 | +3.21 |
| T10 | fashion | 6,941 | 4.00 | 4,146 | 1.97 | −2.03 |
| T11 | food | 4,454 | 2.57 | 8,210 | 3.90 | +1.33 |
| T12 | football | 7,043 | 4.06 | 2,975 | 1.41 | −2.65 |
| T13 | golf | 2,328 | 1.34 | 1,110 | 0.53 | −0.81 |
| T14 | health | 4,506 | 2.60 | 5,262 | 2.50 | −0.10 |
| T15 | hockey | 2,604 | 1.50 | 1,223 | 0.58 | −0.92 |
| T16 | latin america | 3,447 | 1.99 | 4,159 | 1.97 | −0.02 |
| T17 | media | 9,593 | 5.53 | 5,257 | 2.50 | −3.03 |
| T18 | middle east | 13,301 | 7.66 | 9,560 | 4.54 | −3.12 |
| T19 | movies | 3,025 | 1.74 | 6,282 | 2.98 | +1.24 |
| T20 | music | 4,610 | 2.66 | 8,588 | 4.08 | +1.42 |
| T21 | olympics | 1,476 | 0.85 | 1,782 | 0.85 | 0.00 |
| T22 | personal finance | 994 | 0.57 | 1,694 | 0.80 | +0.23 |
| T23 | politics | 9,639 | 5.55 | 38,673 | **18.36** | **+12.81** |
| T24 | real estate | 5,840 | 3.36 | 7,272 | 3.45 | +0.09 |
| T25 | science | 4,176 | 2.41 | 6,115 | 2.90 | +0.49 |
| T26 | soccer | 2,130 | 1.23 | 2,316 | 1.10 | −0.13 |
| T27 | technology | 7,053 | 4.06 | 7,532 | 3.58 | −0.48 |
| T28 | television | 3,159 | 1.82 | 7,992 | 3.79 | +1.97 |
| T29 | tennis | 2,044 | 1.18 | 2,200 | 1.04 | −0.14 |
| T30 | theater | 2,238 | 1.29 | 4,116 | 1.95 | +0.66 |
| T31 | travel | 6,357 | 3.66 | 5,506 | 2.61 | −1.05 |
| T32 | weddings | 11,910 | 6.86 | 6,913 | 3.28 | −3.58 |
| | **Total** | **173,603** | 100 | **210,664** | 100 | |

The topics are very unbalanced (from 994 to 38,673 relevant documents), and the balance shifts between the periods. *politics* (`us/politics`) jumps from 5.6 % to 18.4 % of C2: the Trump years and three presidential elections, and partly also the NYT filing more political coverage under `us/politics`. The US team sports lose about two-thirds of their share, consistent with the Sports collapse described in 1.1. For the topic queries this means that P@10 will be easy for large topics (every 5th C2 document is *politics*), and that MAP@100 has a denominator of min(R, 100) = 100 for every topic, because each topic has more than 100 relevant documents.

### Known-item query lengths and examples

**Table 10. Known-item query lengths** (`query_length_stats.md`)

| Queries | Length unit | Mean | Std | Min | P25 | Median | P75 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| KI1 | slug tokens (= pipeline tokens) | **7.79** | 2.05 | 3 | 6 | 8 | 9 | 16 |
| KI1 | pipeline tokens, no stop words | 5.52 | 1.38 | 3 | 4 | 5 | 6 | 10 |
| KI2 | slug tokens (= pipeline tokens) | **5.40** | 2.54 | 3 | 4 | 5 | 6 | 20 |
| KI2 | pipeline tokens, no stop words | 4.64 | 1.53 | 3 | 4 | 4 | 5 | 11 |

**Table 11. Five example queries per period** (the first five qids, i.e. the five smallest hashes, which amounts to a random sample; `example_queries.md`)

| qid | query | year | topic |
|---|---|---:|---|
| KI1-0001 | injuries to key players loom over spurs thunder series | 2014 | basketball |
| KI1-0002 | ties cut with iran institute over holocaust | 2006 | middle east |
| KI1-0003 | athletics edge yankees as andy pettitte struggles again | 2013 | baseball |
| KI1-0004 | internet customers and advertising sales bolster comcasts profits | 2011 | media |
| KI1-0005 | laura osnes star of rodgers hammersteins cinderella | 2013 | theater |
| KI2-0001 | brussels suspects photo | 2016 | europe |
| KI2-0002 | israel gaza hostages dead | 2024 | middle east |
| KI2-0003 | it took years to realize theyve always been in the same room | 2018 | weddings |
| KI2-0004 | ennio morricone john zorn | 2020 | music |
| KI2-0005 | anthropic ai claude chatbot | 2023 | technology |

The examples already show the difference between the periods. KI1 queries read like **headlines** (full sentences with function words). Most KI2 queries are **keyword strings** (`brussels suspects photo`, `anthropic ai claude chatbot`). KI2-0003 also shows a consequence of A.4: the number `35` in the slug `it-took-35-years-…` is dropped from the query.

### Fraction of query terms that occur in the target article

For each known-item query, both the query and its target article are run through our pipeline, and we count how many query terms occur in the target. *Micro* = Σ found / Σ terms; *macro* = mean over queries of found/terms (`query_term_coverage.md`).

**Table 12. Query-term coverage of the target article**

| Queries | Terms | Micro | Macro | Queries with **all** terms found | Queries with **no** term found |
|---|---|---:|---:|---:|---:|
| KI1 | all terms | **0.883** | 0.884 | 63.5 % | 0.1 % |
| KI1 | content terms (no stop words) | **0.870** | 0.877 | 65.1 % | 0.2 % |
| KI2 | all terms | **0.854** | 0.835 | 54.5 % | 0.3 % |
| KI2 | content terms (no stop words) | **0.838** | 0.832 | 55.1 % | 0.4 % |

**Table 13. Content-term coverage and slug style by publication year** (`query_term_coverage_by_year.md`, `slug_style_by_year.md`. "Numeric slug" = old `DDkeyword` slugs such as `24speakers`. "Slug = headline" = among eligible articles, the share whose slug tokens equal the first tokens of the text, estimated on a sample of 300 per year.)

| Year | KI queries | Coverage (micro) | Eligible % of C*k* | Numeric slugs % | Mean slug tokens | Slug = headline % |
|---|---:|---:|---:|---:|---:|---:|
| 2005 | 183 | 0.985 | 93.7 | 1.5 | 7.4 | 92.0 |
| 2006 | 176 | 0.977 | 47.4 | 50.2 | 3.8 | 92.3 |
| 2007 | 0 | – | 0.0 | 99.2 | 0.1 | – |
| 2008 | 0 | – | 0.0 | 98.4 | 0.1 | – |
| 2009 | 0 | – | 0.0 | 99.0 | 0.0 | – |
| 2010 | 0 | – | 0.0 | 99.1 | 0.0 | – |
| 2011 | 82 | 0.720 | 70.1 | 29.2 | 5.5 | 13.3 |
| 2012 | 198 | 0.760 | 97.3 | 1.6 | 7.7 | 15.0 |
| 2013 | 155 | 0.847 | 95.2 | 1.3 | 7.6 | 40.0 |
| 2014 | 206 | 0.879 | 94.9 | 1.0 | 7.7 | 50.3 |
| 2015 | 113 | 0.879 | 96.9 | 1.6 | 8.1 | 57.7 |
| 2016 | 122 | 0.882 | 95.8 | 0.9 | 6.7 | 39.3 |
| 2017 | 99 | 0.847 | 96.2 | 0.8 | 5.6 | 20.7 |
| 2018 | 107 | 0.857 | 93.7 | 0.8 | 4.6 | 13.3 |
| 2019 | 79 | 0.817 | 90.1 | 1.2 | 4.3 | 14.3 |
| 2020 | 82 | 0.774 | 89.2 | 1.1 | 4.3 | 8.3 |
| 2021 | 86 | 0.814 | 90.9 | 0.7 | 4.3 | 8.0 |
| 2022 | 92 | 0.836 | 93.6 | 0.5 | 4.5 | 2.7 |
| 2023 | 80 | 0.860 | 94.5 | 0.8 | 4.4 | 5.0 |
| 2024 | 109 | 0.791 | 95.5 | 1.0 | 4.4 | 4.7 |
| 2025 | 31 | 0.701 | 96.1 | 1.1 | 4.5 | 3.7 |

**Table 14. Content terms most often missing from their target** (`most_missing_query_terms.md`)

| KI1 term | × | KI2 term | × |
|---|---:|---|---:|
| weddings | 28 | coronavirus | 9 |
| us | 10 | new | 8 |
| new | 5 | york | 7 |
| playoffs | 3 | election | 6 |
| run, style, takes, reports, debate, plans, push, beat | 3 each | review, trump, ban | 5 each |

### Comparison of the two periods and explanation

Queries in **KI1 are longer** (7.8 vs 5.4 tokens) and **better covered by their target** (87.0 % vs 83.8 % of content terms; 65 % vs 55 % of queries fully covered). Three effects explain the difference, and Table 13 separates them.

1. **Slug style changed over time, and A.4 filters on it.** The query is the URL slug, and how NYT editors wrote slugs changed three times:
   * **2005–early 2006:** the slug is the headline itself (92 % of eligible slugs equal the first words of the text). These queries are almost "copy-paste" queries, with coverage around 0.98.
   * **mid-2006–mid-2011:** the slug has the form `DDkeyword` (`24speakers`, `07giants`, `20notebook`). It has no hyphen-separated words, so **no article from 2007–2010 is eligible**, and KI1 has no queries from those years at all.
   * **2011 onwards:** the slug is a separately written, search-engine-oriented phrase. In 2011–2016 it is long (7–8 tokens), a rephrased headline; from about 2017 it shrinks to a **short keyword string of about 4.4 tokens** that copies the headline less than 15 % of the time (under 5 % since 2022).
2. **Composition, not time, makes KI1 look easier.** 36 % of the KI1 queries (359 of 1,000) come from 2005–06, where the slug *is* the headline, and their coverage is 0.981. Restricted to the comparable 2011–2014 queries, KI1 coverage is only **0.813**, which is *lower* than KI2's 0.838. So the higher KI1 average is not because older text is "easier". It comes from the 2005–06 headline-copy slugs. Within P2, coverage falls from about 0.88 (2015–16) to about 0.79 (2024) and 0.70 (2025) as the slugs become shorter keyword strings.
3. **Keyword slugs use words the text does not.** An editor chooses keywords that readers would search for, and these are often not the words of the article. In P2 the most frequently missing terms are *coronavirus* (the text says "the virus", "the pandemic", "Covid"), *new york* / *nyc*, *election*, *review*, *trump* and *ban*. For example, the target of `salvation army food pantry coronavirus` only says *"seniors worried about the virus"*. In P1 the top miss is *weddings*: wedding announcement slugs append the section name (`andrew-brennan-anthony-house-weddings`), but the announcement itself never uses the word. In addition, P2 target articles are shorter (75 vs 87 tokens), which leaves fewer chances to contain a query term, and P2 queries are short, so each missing term costs more (the macro coverage of KI2, 0.832, is below its micro value).

**Consequences for Parts 3–4.** About 13 % (KI1) and 16 % (KI2) of the content terms of a query cannot be matched exactly, and almost every query has at least one matchable term (fewer than 0.5 % have none). We therefore expect BM25 to be strong on both sets, but **KI2 should be harder for exact matching**: its queries are shorter, more abstract keyword strings with more vocabulary mismatch (*coronavirus* ↔ *virus*/*covid*). This is exactly where embedding-based matching or query expansion could help. Because of the slug-style changes, per-year results on KI1 (Part 4.4) cover only 2005–06 and 2011–14, and the two groups differ systematically in query style, so they should be compared with care.

---

## 1.6 Where each required output is produced

| Requirement | Code | Output in `results/part1/` |
|---|---|---|
| 1.1 number of articles, year × category, category × period, anomalies | `part1/data.py: describe_data` | `raw_year_x_category`, `raw_period_x_category` (also `clean_*`), `*_monthly_counts.{csv,png}`, `*_missing_months.json`, `summary.json` |
| 1.2 removed per step, final count | `part1/cleaning.py: clean` | `cleaning_report` |
| 1.3 pipeline, examples, tokens / distinct per period, acronym check | `preprocessing.py`, `part1/preprocess.py`, `part1/test_collection.py: preprocessing_ablation` | `before_after_examples.json`, `token_stats_per_period`, `preprocessing_ablation(_examples)`, `summary.json → 1.3_us_counts` |
| 1.4 corpora, articles and tokens per corpus | `part1/corpora.py: write_corpora` | `corpora`, `empty_after_tokenization`; files in `data/corpora/` |
| 1.5 rebuild + number of differences | `part1/test_collection.py: build_test_collection, compare_with_official` | `official_comparison`; files in `data/my-tc/` |
| 1.5 sizes, topic distribution, query lengths, examples, coverage | `part1/test_collection.py` (Section 5) | `collection_sizes`, `topic_distribution`, `query_length_stats`, `example_queries`, `query_term_coverage(_by_year)`, `most_missing_query_terms`, `slug_style_by_year`, `target_article_length` |

## Assumptions

* "Earlier" in the cleaning rules means earlier in the **row order of the original HDF5 file**. With this reading the A.6 check sum and the official collection are reproduced exactly.
* "Whitespace-separated tokens" = Python `str.split()` (any run of whitespace).
* The year is `pub_date.dt.year` on the **UTC** timestamp (A.1). A few articles published late on 31 December US time therefore count towards the next year. We keep this because it is the official rule.
* Slug uniqueness (A.4 i) is checked on the **raw** slug string, among all cleaned articles whose URL matches A.2. This reproduces the official queries exactly.
* The 8 Korean-language articles that tokenise to nothing are kept in the cleaned data and in C2, as the official rules require, but are not written to `corpus_P2.txt`.
* The assignment asks for Python 3.10–3.12. The machine's system Python is 3.9, which has no `tables` wheel, so a Python 3.12 virtual environment is used. Exact package versions are in `requirements.txt`.

## AI use

I used AI coding assistants in this assignment: Claude (Anthropic, through Claude Code) and Google Antigravity. I used them to implement the code part by part and to help prepare the write-up, under my supervision: I checked the design choices, ran the scripts, verified the outputs against the data and made changes where needed. The final report is `CS533.tex` (compiled to PDF).
