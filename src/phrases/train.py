"""
Bonus - Phrase detection with gensim Phrases, and phrase-aware Word2Vec models.

1. Learn ONE phrase model (gensim Phrases, original Mikolov et al. scorer,
   min_count = 10, threshold = 10, ENGLISH_CONNECTOR_WORDS so that "secretary of
   state" can become secretary_of_state) on the two training corpora, which keep
   stop words, and freeze it. A single phraser makes the phrase tokens identical
   for every model, document and query.
2. Rewrite corpus_P1.txt / corpus_P2.txt with phrases joined by "_"
   (data/corpora/corpus_P{1,2}_phrases.txt).
3. Train M1p on the phrased P1 corpus and M2p = M1p continued on the phrased P2
   corpus, with exactly the Word2Vec settings of Part 2 (the M1 -> M2 recipe).

Limitation (stated in the report): the phraser sees P1 and P2 counts, so M1p's
tokenisation (not its vectors) uses some information from after 2014.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import json
import pickle
import time
from multiprocessing import Pool, cpu_count

from gensim.models import Word2Vec
from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phrases
from gensim.models.word2vec import LineSentence

from config import (CORPUS_DIR, M1P_FILE, M2P_FILE, MODEL_DIR, PHRASE_MIN_COUNT,
                    PHRASE_THRESHOLD, PHRASER_FILE, W2V_PARAMS)
from part1.corpora import corpus_path
from utils import log

LOG_FILE = MODEL_DIR / "phrases_log.json"


def phrased_corpus_path(period: str):
    return CORPUS_DIR / f"corpus_{period}_phrases.txt"


# ---------------------------------------------------------------------------
# The phraser (shared with retrieval, see phrases/retrieval.py)
# ---------------------------------------------------------------------------
def learn_phraser():
    log("Learning phrases on corpus_P1 + corpus_P2 ...")
    t0 = time.perf_counter()
    ph = Phrases(min_count=PHRASE_MIN_COUNT, threshold=PHRASE_THRESHOLD,
                 connector_words=ENGLISH_CONNECTOR_WORDS)
    for p in ("P1", "P2"):
        ph.add_vocab(LineSentence(str(corpus_path(p))))
    frozen = ph.freeze()
    secs = time.perf_counter() - t0
    with open(MODEL_DIR / PHRASER_FILE, "wb") as f:
        pickle.dump(frozen, f)
    log(f"{len(frozen.phrasegrams):,} phrases learned in {secs:.0f}s")
    return frozen, secs


def load_phraser():
    with open(MODEL_DIR / PHRASER_FILE, "rb") as f:
        return pickle.load(f)


_PHRASER = None


def _init_worker():
    global _PHRASER
    _PHRASER = load_phraser()


def phrase_line(line: str) -> str:
    return " ".join(_PHRASER[line.split()])


def phrase_tokens(tokens: list) -> list:
    """Apply the phraser to one token list (stop words must still be present:
    the connector words are needed to detect e.g. secretary_of_state)."""
    return _PHRASER[tokens]


def parallel_phrase(items, func, chunksize=2000):
    with Pool(cpu_count(), initializer=_init_worker) as pool:
        return pool.map(func, items, chunksize=chunksize)


def write_phrased_corpora() -> dict:
    stats = {}
    for p in ("P1", "P2"):
        t0 = time.perf_counter()
        with open(corpus_path(p), encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f]
        out = parallel_phrase(lines, phrase_line)
        with open(phrased_corpus_path(p), "w", encoding="utf-8") as f:
            for l in out:
                f.write(l + "\n")
        n_tok = sum(len(l.split()) for l in out)
        n_phr = sum(l.count("_") for l in out)
        stats[p] = {"lines": len(out), "tokens": n_tok, "phrase_tokens": n_phr,
                    "seconds": round(time.perf_counter() - t0, 1)}
        log(f"{phrased_corpus_path(p).name}: {n_tok:,} tokens, {n_phr:,} phrase joins")
    return stats


# ---------------------------------------------------------------------------
# Phrase-aware Word2Vec models (same recipe as M1 / M2)
# ---------------------------------------------------------------------------
def train_phrase_models() -> dict:
    stats = {}
    t0 = time.perf_counter()
    m = Word2Vec(corpus_file=str(phrased_corpus_path("P1")), workers=cpu_count(), **W2V_PARAMS)
    m.save(str(MODEL_DIR / M1P_FILE))
    stats["M1p"] = {"vocab": len(m.wv), "seconds": round(time.perf_counter() - t0, 1),
                    "phrase_entries": sum("_" in w for w in m.wv.index_to_key)}
    log(f"M1p: vocab {len(m.wv):,}")

    t0 = time.perf_counter()
    m = Word2Vec.load(str(MODEL_DIR / M1P_FILE))
    before = len(m.wv)
    corpus = str(phrased_corpus_path("P2"))
    m.build_vocab(corpus_file=corpus, update=True)
    m.train(corpus_file=corpus, total_examples=m.corpus_count,
            total_words=m.corpus_total_words, epochs=m.epochs)
    m.save(str(MODEL_DIR / M2P_FILE))
    stats["M2p"] = {"vocab": len(m.wv), "words_added": len(m.wv) - before,
                    "seconds": round(time.perf_counter() - t0, 1),
                    "phrase_entries": sum("_" in w for w in m.wv.index_to_key)}
    log(f"M2p: vocab {len(m.wv):,}")
    return stats


def train_all(retrain: bool = False) -> dict:
    """Run the steps that are missing; keep a log for the report."""
    data = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else {}
    if retrain or not (MODEL_DIR / PHRASER_FILE).exists():
        frozen, secs = learn_phraser()
        data["phraser"] = {"phrases": len(frozen.phrasegrams), "seconds": round(secs, 1),
                           "min_count": PHRASE_MIN_COUNT, "threshold": PHRASE_THRESHOLD}
        retrain = True
    if retrain or not phrased_corpus_path("P2").exists():
        data["corpora"] = write_phrased_corpora()
        retrain = True
    if retrain or not (MODEL_DIR / M2P_FILE).exists():
        data["models"] = train_phrase_models()
    LOG_FILE.write_text(json.dumps(data, indent=2))
    return data
