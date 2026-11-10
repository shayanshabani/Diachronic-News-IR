## Information Retrieval Systems: Assignment 1
Mohammadshayan Shabani (22601496) · CS533 · m.shabani@bilkent.edu.tr

*Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News*

### Setup

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

Place the data under `data/` (it is git-ignored):

```
data/articles_mapped.h5          # 1M-News (Kaggle: pooyagh/one-million-news)
data/nyt-tc-2026/                # official test collection from Moodle (unzipped)
```

### Running

All commands are run from the repository root.

| Command | What it does | Time (Apple M1 Pro, 8 cores, 16 GB) |
|---|---|---|
| `venv/bin/python src/main.py part1` | Part 1: load, describe, clean, tokenise, write corpora, rebuild + check the test collection, all statistics | ~1.5 min (+ ~1.5 min on the very first run to convert the HDF5 file to Parquet) |
| `venv/bin/python src/main.py part2` | Part 2: train M1 / M2 (continued) / M2s, prepare Google News, drift measures, GN comparison, plots, emerging words and temporal analogues | first run ~14 min (training: M1 6.2 min, M2 3.7 min, M2s 3.6 min) + the one-time 1.6 GB GN download; afterwards ~35 s (models are reused) |
| `venv/bin/python src/main.py part2 --retrain` | Same, but retrains the three Word2Vec models | ~14 min |
| `venv/bin/python src/main.py part3` | Part 3: BM25 / TF-IDF / dense (tf-idf and SIF) indexes for C1 and C2, all retrieval runs (lexical, dense, QE grid, linear-fusion α grid, RRF) on KI1, KI2, T-C1, T-C2, OOV statistics, efficiency, correctness checks | ~2.5 min |
| `venv/bin/python src/main.py phrases` | Bonus: learn phrases (gensim `Phrases`), write phrased corpora, train M1p / M2p (skipped if present), phrase-aware retrieval runs | first run ~11 min (M1p 5 min, M2p 3.6 min); afterwards ~1.5 min |
| `venv/bin/python src/main.py part4` | Part 4: metrics (+ check against pytrec_eval), tuning on P1, main tables with randomisation tests, temporal and per-query analyses, query-dependent fusion (bonus), TREC export of every 4.2 run | ~1.5 min |

Part 1 writes:

* `data/articles.parquet`: Parquet copy of the raw data (fast reloads)
* `data/articles_clean.parquet`: the 970,720 cleaned articles plus a `tokens` column (the output of the shared tokeniser), reused by the later parts
* `data/corpora/corpus_P1.txt`, `data/corpora/corpus_P2.txt`: the Word2Vec training corpora (one article per line)
* `data/my-tc/`: our rebuild of the test collection, in the official file formats
* `results/part1/`: every table (`.csv` + `.md`), figure (`.png`) and number (`summary.json`) used in the report

Part 2 (requires Part 1's corpora) writes:

* `data/models/`: `w2v_P1.model` (M1), `w2v_P2_continued.model` (M2), `w2v_P2_scratch.model` (M2s), `gn_1M.kv` (Google News, 1M most frequent entries, fast reload), `procrustes_R_M2s_to_M1.npy`, token counts per corpus, and `training_log.json` (vocabulary sizes, training times and machine, so the report can be regenerated without retraining)
* `results/part2/`: every table (`.csv` + `.md`), the two figures (`drift_pca.png`, `drift_measures_scatter.png`) and `summary.json`

Part 3 (requires Parts 1 and 2) writes:

* `data/runs/<test set>.parquet`: all 82 runs of each test set (top 100 per query), the input of Part 4; `data/runs/expansions.parquet`: the QE terms of every query
* `runs/<test set>/<run>.run`: the untuned runs in TREC format (`qid Q0 docno rank score tag`)
* `results/part3/`: OOV, expansion-term, candidate-set, indexing, latency, throughput and check tables

Run order: `part1` → `part2` → `part3` → `phrases` → `part4` (Part 4 also works without the phrase runs; it then leaves the phrase rows out).

The phrase bonus writes `data/models/{phraser_P1P2.pkl, w2v_P1_phrases.model, w2v_P2_phrases_continued.model}`, `data/corpora/corpus_P{1,2}_phrases.txt`, `data/runs/<test set>_phrases.parquet` and `results/phrases/`.

Part 4 writes `results/part4/` (tables, `alpha_curves.png`, `per_year.png`), `data/eval/` (per-query metrics of every run) and a TREC run file for every run of the 4.2 tables in `runs/<test set>/`.

The Google News model is downloaded by `gensim.downloader` into `~/gensim-data/` on the first run. With `workers > 1`, Word2Vec training is not bit-for-bit reproducible, so a retrain changes the numbers slightly. gensim 4.4 prints harmless `Exception ignored in: ...our_dot_float` lines during training; the vectors are unaffected (see the Part 2 report, 2.1).

### Submission

The ZIP for Moodle contains `src/`, `requirements.txt`, `README.md`, `runs/` (TREC run files of every run in the 4.2 tables) and the report PDF. `data/` (dataset, caches, trained models), `venv/`, `results/`, `__pycache__/` and `.DS_Store` are left out, as the assignment asks.

### Code layout

```
src/
  main.py               entry point (python src/main.py part1 | part2 | part3 | phrases | part4)
  config.py             paths, periods, Table 2 topics, URL regex, check sums, Word2Vec settings, Table 1 words, retrieval settings
  preprocessing.py      the ONE tokeniser used everywhere (corpora, indexes, queries)
  utils.py              logging, timing, table saving, parallel map
  part1/
    data.py             1.1  load (HDF5 -> Parquet cache), describe, monthly counts
    cleaning.py         1.2  the three cleaning rules, in order
    preprocess.py       1.3  tokenise all articles, examples, token statistics
    corpora.py          1.4  write corpus_P1.txt / corpus_P2.txt
    test_collection.py  1.5  build (Appendix A), compare with official, statistics, ablation
    run.py              driver for Part 1
  part2/
    embeddings.py       2.1-2.4  train M1 / M2 / M2s, prepare GN, the GN lookup rule
    space.py            unit-vector spaces, nearest neighbours over explicit candidate sets, corpus counts
    drift.py            2.5  Procrustes, cos_cont / cos_align / NN@10, Spearman, unaligned demo
    gn_view.py          2.6  GN neighbours within M1's vocabulary, overlaps, casing analysis
    visualise.py        2.7  PCA drift plots, measures scatter
    emerging.py         2.8  emerging words, temporal analogues
    run.py              driver for Part 2
  part3/
    data.py             collections (text joined on web_url), queries, the retrieval token stream
    lexical.py          3.1  TF-IDF, vectorised BM25 (Appendix B)
    dense.py            3.2  averaged embeddings (tf-idf and SIF weighting), OOV statistics
    qe.py               3.3  embedding-based query expansion + weighted BM25
    hybrid.py           3.4  linear fusion (min-max) and RRF over the union of candidates
    runs.py             top-k selection, run storage (Parquet), TREC export
    checks.py           correctness checks against loop-based formulas
    run.py              driver for Part 3 (incl. 3.5 timing)
  phrases/              bonus: phrase detection
    train.py            gensim Phrases, phrased corpora, M1p / M2p
    retrieval.py        phrase-aware BM25 / dense / QE runs
    run.py              driver (python src/main.py phrases)
  part4/
    metrics.py          4.1  MRR@10, Success@k, Recall@100, P@k, MAP@100 (Appendix B)
    refcheck.py         4.1  check against pytrec_eval
    significance.py     paired randomisation test (Appendix B), permutation test
    data.py             runs + qrels + cached per-query metrics
    tables.py           4.2  main tables, Holm correction
    tuning.py           4.3  select on P1, oracle on P2, alpha plots
    temporal.py         4.4  period x model tables, paired tests, per-year plot
    analysis.py         4.5  new words, drift, per-topic QE, hybrid examples
    qdep.py             bonus: query-dependent fusion weight
    run.py              driver for Part 4
report/
  part1_report.md       Part 1 write-up (results, explanations and justifications)
  part2_report.md       Part 2 write-up
  part3_report.md       Part 3 write-up
  part4_report.md       Part 4 write-up + all bonus items
runs/                   TREC-format run files
```
