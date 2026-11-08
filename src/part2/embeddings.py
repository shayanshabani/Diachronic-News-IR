"""
Parts 2.1-2.4 - Train / load the four embedding models.

  M1  : Word2Vec trained on corpus_P1.txt                        (2.1)
  M2  : M1 continued on corpus_P2.txt (same coordinate system)   (2.2)
  M2s : Word2Vec trained on corpus_P2.txt from scratch           (2.3)
  GN  : pretrained word2vec-google-news-300, 1M most frequent    (2.4)

Training is skipped when a model file already exists (use --retrain to force
it); the statistics of the last training run (vocabulary size, wall time) are
kept in data/models/training_log.json so that the report can always be
regenerated without retraining.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
"""
import json
import os
import platform
import subprocess
import time
from multiprocessing import cpu_count

from gensim.models import KeyedVectors, Word2Vec

from config import (GN_FILE, GN_LIMIT, GN_NAME, M1_FILE, M2_FILE, M2S_FILE,
                    MODEL_DIR, W2V_PARAMS)
from part1.corpora import corpus_path
from utils import log

TRAINING_LOG = MODEL_DIR / "training_log.json"


# ---------------------------------------------------------------------------
# Machine description (2.1: "your machine (CPU, cores, RAM)")
# ---------------------------------------------------------------------------
def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return ""


def machine_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor(), "cores": cpu_count(), "ram_GB": None}
    if platform.system() == "Darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string") or info["cpu"]
        mem = _sysctl("hw.memsize")
        info["ram_GB"] = round(int(mem) / 2**30, 1) if mem else None
        perf = _sysctl("hw.perflevel0.physicalcpu")
        eff = _sysctl("hw.perflevel1.physicalcpu")
        if perf and eff:
            info["cores_detail"] = f"{perf} performance + {eff} efficiency"
    elif hasattr(os, "sysconf"):
        info["ram_GB"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    import gensim
    info["gensim"] = gensim.__version__
    return info


# ---------------------------------------------------------------------------
# Training log helpers
# ---------------------------------------------------------------------------
def _read_log() -> dict:
    if TRAINING_LOG.exists():
        return json.loads(TRAINING_LOG.read_text())
    return {}


def _write_log(key: str, entry: dict) -> None:
    data = _read_log()
    data[key] = entry
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_LOG.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# 2.1 / 2.3: train from scratch
# ---------------------------------------------------------------------------
def _train_scratch(period: str, out_file: str, key: str) -> None:
    corpus = str(corpus_path(period))
    workers = cpu_count()
    log(f"Training {key} on {corpus} with {workers} workers ...")
    t0 = time.perf_counter()
    model = Word2Vec(corpus_file=corpus, workers=workers, **W2V_PARAMS)
    secs = time.perf_counter() - t0
    model.save(str(MODEL_DIR / out_file))
    entry = {"corpus": corpus_path(period).name, "vocab_size": len(model.wv),
             "corpus_articles": model.corpus_count,
             "corpus_tokens": model.corpus_total_words,
             "train_seconds": round(secs, 1), "workers": workers,
             "params": W2V_PARAMS, "machine": machine_info()}
    _write_log(key, entry)
    log(f"{key}: vocab {len(model.wv):,}, {secs:.0f}s")


def train_m1() -> None:
    _train_scratch("P1", M1_FILE, "M1")


def train_m2s() -> None:
    _train_scratch("P2", M2S_FILE, "M2s")


# ---------------------------------------------------------------------------
# 2.2: continue M1 on P2 (the exact recipe of the assignment)
# ---------------------------------------------------------------------------
def train_m2_continued() -> None:
    corpus = str(corpus_path("P2"))
    # M1 is re-loaded from disk, so the saved M1 is never modified in place.
    m = Word2Vec.load(str(MODEL_DIR / M1_FILE))
    m.workers = cpu_count()
    vocab_before = len(m.wv)
    log(f"Continuing M1 on {corpus} ...")
    t0 = time.perf_counter()
    m.build_vocab(corpus_file=corpus, update=True)
    t_vocab = time.perf_counter() - t0
    m.train(corpus_file=corpus, total_examples=m.corpus_count,
            total_words=m.corpus_total_words, epochs=m.epochs)
    secs = time.perf_counter() - t0
    m.save(str(MODEL_DIR / M2_FILE))
    entry = {"corpus": corpus_path("P2").name, "vocab_size": len(m.wv),
             "vocab_before": vocab_before, "words_added": len(m.wv) - vocab_before,
             "corpus_articles": m.corpus_count, "corpus_tokens": m.corpus_total_words,
             "build_vocab_seconds": round(t_vocab, 1),
             "train_seconds": round(secs, 1), "workers": m.workers,
             "params": W2V_PARAMS, "machine": machine_info()}
    _write_log("M2", entry)
    log(f"M2: vocab {vocab_before:,} -> {len(m.wv):,} (+{len(m.wv) - vocab_before:,}), {secs:.0f}s")


def train_all(retrain: bool = False) -> dict:
    """Train whatever is missing (or everything with retrain=True); return the log."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if retrain or not (MODEL_DIR / M1_FILE).exists():
        train_m1()
        retrain = True                      # M2 must be rebuilt from the new M1
    if retrain or not (MODEL_DIR / M2_FILE).exists():
        train_m2_continued()
    if retrain or not (MODEL_DIR / M2S_FILE).exists():
        train_m2s()
    return _read_log()


# ---------------------------------------------------------------------------
# 2.4: Google News
# ---------------------------------------------------------------------------
def prepare_gn() -> None:
    """Download GN (1.6 GB, once) and store its 1M most frequent entries as a
    native gensim KeyedVectors file that reloads in seconds with mmap."""
    if (MODEL_DIR / GN_FILE).exists():
        return
    import gensim.downloader as api
    log(f"Loading {GN_NAME} (limit={GN_LIMIT:,}) ...")
    path = api.load(GN_NAME, return_path=True)
    gn = KeyedVectors.load_word2vec_format(path, binary=True, limit=GN_LIMIT)
    gn.save(str(MODEL_DIR / GN_FILE))
    log(f"Saved {MODEL_DIR / GN_FILE} ({len(gn):,} entries)")


def gn_key(gn: KeyedVectors, word: str):
    """THE lookup rule for our lower-cased tokens in the case-sensitive GN
    vocabulary, used everywhere: try w, then w.capitalize(), then w.upper().
    Returns the GN key, or None if none of the three forms exists."""
    for cand in (word, word.capitalize(), word.upper()):
        if cand in gn.key_to_index:
            return cand
    return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_models() -> dict:
    """Return {'M1', 'M2', 'M2s', 'GN'} -> KeyedVectors (plus the full M2 model's
    counts are available through .get_vecattr(w, 'count'))."""
    models = {}
    for name, f in (("M1", M1_FILE), ("M2", M2_FILE), ("M2s", M2S_FILE)):
        models[name] = Word2Vec.load(str(MODEL_DIR / f)).wv
    models["GN"] = KeyedVectors.load(str(MODEL_DIR / GN_FILE), mmap="r")
    return models
