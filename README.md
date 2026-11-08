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

Part 1 writes:

* `data/articles.parquet`: Parquet copy of the raw data (fast reloads)
* `data/articles_clean.parquet`: the 970,720 cleaned articles plus a `tokens` column (the output of the shared tokeniser), reused by the later parts
* `data/corpora/corpus_P1.txt`, `data/corpora/corpus_P2.txt`: the Word2Vec training corpora (one article per line)
* `data/my-tc/`: our rebuild of the test collection, in the official file formats
* `results/part1/`: every table (`.csv` + `.md`), figure (`.png`) and number (`summary.json`) used in the report

### Code layout

```
src/
  main.py               entry point (python src/main.py part1)
  config.py             paths, periods, Table 2 topics, URL regex, check sums
  preprocessing.py      the ONE tokeniser used everywhere (corpora, indexes, queries)
  utils.py              logging, timing, table saving, parallel map
  part1/
    data.py             1.1  load (HDF5 -> Parquet cache), describe, monthly counts
    cleaning.py         1.2  the three cleaning rules, in order
    preprocess.py       1.3  tokenise all articles, examples, token statistics
    corpora.py          1.4  write corpus_P1.txt / corpus_P2.txt
    test_collection.py  1.5  build (Appendix A), compare with official, statistics, ablation
    run.py              driver for Part 1
report/
  part1_report.md       Part 1 write-up (results, explanations and justifications)
```
