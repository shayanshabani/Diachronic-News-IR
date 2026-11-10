# CS533 Assignment 1
**Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News**
Mohammadshayan Shabani (22601496) · m.shabani@bilkent.edu.tr

## Setup

I used Python 3.12 on an Apple M1 Pro with 8 CPU cores and 16 GB RAM. Run these commands from the repository root.

~~~sh
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
~~~

Place the Kaggle 1M-News HDF5 file at **data/articles_mapped.h5** and unpack the official Moodle collection so that **data/nyt-tc-2026/topics.tsv** is present. Part 2 downloads the Google News vectors on its first run (about 1.6 GB) and retains the first million entries. The submission omits the dataset, model checkpoints, and virtual environment.

## Reproduce the experiments

| Command | Work | Approximate time on my machine |
|---|---|---|
| venv/bin/python src/main.py part1 | Clean, tokenise, write both corpora, rebuild and compare the nine official files | 1.5–2 minutes, plus the first HDF5 conversion |
| venv/bin/python src/main.py part2 | Train the three unigram models, align spaces, measure drift and generate figures | 14 minutes plus the initial GN download; under a minute with checkpoints |
| venv/bin/python src/main.py part3 | Index C1 and C2, run lexical and dense models, QE and fusion grids, time retrieval | About 3 minutes |
| venv/bin/python src/main.py phrases | Fit and freeze the P1 phraser, train M1p and M2p, repeat phrase-aware retrieval | About 12 minutes on first run |
| venv/bin/python src/main.py part4 | Evaluate, tune on P1, run significance tests, subgroup analyses and query-dependent fusion, export selected runs | About 2 minutes |
| venv/bin/python src/verify_runs.py | Read the exported files and independently rescore every main-table row with pytrec_eval | Under a minute |

Run the stages in the order shown to include all four bonus experiments. Part 2 and the phrase stage accept **--retrain**. Word2Vec uses eight workers and a fixed seed; new training runs can change neighbours, scores, and selected hyperparameters. The training backend occasionally emitted an ignored exception in its dot-product routine. The report describes the checks on the saved vectors.

## Results and report

- **IRS_HW1_22601496.pdf** is the final report. **CS533.tex** and **report/figures/** are its build inputs. To rebuild the typeset report from the project root, run **tectonic CS533.tex**. Tectonic names the result **CS533.pdf**.
- **runs/** contains the selected rankings. Every official query has 100 distinct documents. The score column is the retrieval score of the run; exactly tied scores are lowered by a tiny step (about 1e-6 of the score) so that an evaluator that sorts by score, such as trec_eval, keeps the tie order of the ranking. When a dense query has no known words, every dense score is zero and the hybrid uses BM25.
- **results/part4/main_*_raw.csv** contains the full-precision main-table values for verification. With these four CSVs, the submitted rankings, and the official Moodle collection, **verify_runs.py** can check the submission without retraining any models.
- **src/part1/** implements cleaning, period splits, and official collection reconstruction. **src/part2/** contains training, alignment, drift, GN lookup and temporal analogues. **src/part3/** contains the rankers and **src/part4/** their evaluation. The phrase models are in **src/phrases/** and the shared tokeniser is in **src/preprocessing.py**.
