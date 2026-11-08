"""
Global configuration for the CS533 Assignment 1 project.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr
Assignment 1: Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News

Every path and constant that is shared between the parts of the assignment lives
here, so that the rules of the assignment (periods, topic table, URL regex, ...)
are written down exactly once.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent          # repository root
DATA_DIR = ROOT_DIR / "data"                               # raw + derived data (git-ignored)
RAW_H5 = DATA_DIR / "articles_mapped.h5"                   # original 1M-News HDF5 file
RAW_PARQUET = DATA_DIR / "articles.parquet"                # fast-reload copy of the raw data
CLEAN_PARQUET = DATA_DIR / "articles_clean.parquet"        # cleaned + tokenised articles (1.2/1.3)
CORPUS_DIR = DATA_DIR / "corpora"                          # Word2Vec training corpora (1.4)
OFFICIAL_TC_DIR = DATA_DIR / "nyt-tc-2026"                 # official test collection from Moodle
MY_TC_DIR = DATA_DIR / "my-tc"                             # my own rebuild of the test collection
RESULTS_DIR = ROOT_DIR / "results"                         # tables / figures used in the report
PART1_RESULTS = RESULTS_DIR / "part1"
PART2_RESULTS = RESULTS_DIR / "part2"
MODEL_DIR = DATA_DIR / "models"                            # trained Word2Vec models (Part 2)
PART3_RESULTS = RESULTS_DIR / "part3"
PART4_RESULTS = RESULTS_DIR / "part4"
EVAL_DIR = DATA_DIR / "eval"                               # per-query metrics of every run (Part 4)
ALL_RUNS_DIR = DATA_DIR / "runs"                           # every run of Part 3 (parquet, for Part 4)
TREC_RUNS_DIR = ROOT_DIR / "runs"                          # TREC-format run files (submission)

# ---------------------------------------------------------------------------
# Time periods (Part 1.4). Inclusive year ranges, non-overlapping.
# ---------------------------------------------------------------------------
PERIODS = {
    "P1": (2005, 2014),
    "P2": (2015, 2025),   # 2025 is a partial year (data ends in May 2025)
}

# ---------------------------------------------------------------------------
# Cleaning (Part 1.2 / Appendix A.1)
# ---------------------------------------------------------------------------
MIN_WHITESPACE_TOKENS = 10   # rule (a): drop texts with fewer than 10 whitespace tokens

# ---------------------------------------------------------------------------
# Test collection (Part 1.5 / Appendix A)
# ---------------------------------------------------------------------------
# A.2: URL pattern. Non-matching URLs (blogs, dealbook, ...) have no path/slug.
URL_REGEX = (
    r"^https://www\.nytimes\.com/(\d{4})/(\d{2})/(\d{2})/"
    r"(?P<path>.+)/(?P<slug>[^/]+?)(?:\.html)?$"
)
N_KNOWN_ITEM_QUERIES = 1000      # A.4: queries per period
MIN_SLUG_CONTENT_TOKENS = 3      # A.4 (ii)

# Table 2: topic id -> (query text, list of URL section paths)
TOPICS = {
    "T01": ("africa", ["world/africa"]),
    "T02": ("art", ["arts/design"]),
    "T03": ("asia", ["world/asia"]),
    "T04": ("baseball", ["sports/baseball"]),
    "T05": ("basketball", ["sports/basketball"]),
    "T06": ("books", ["books", "books/review"]),
    "T07": ("dance", ["arts/dance"]),
    "T08": ("economy", ["business/economy"]),
    "T09": ("europe", ["world/europe"]),
    "T10": ("fashion", ["fashion"]),
    "T11": ("food", ["dining"]),
    "T12": ("football", ["sports/football"]),
    "T13": ("golf", ["sports/golf"]),
    "T14": ("health", ["health"]),
    "T15": ("hockey", ["sports/hockey"]),
    "T16": ("latin america", ["world/americas"]),
    "T17": ("media", ["business/media"]),
    "T18": ("middle east", ["world/middleeast"]),
    "T19": ("movies", ["movies"]),
    "T20": ("music", ["arts/music"]),
    "T21": ("olympics", ["sports/olympics"]),
    "T22": ("personal finance", ["your-money"]),
    "T23": ("politics", ["us/politics"]),
    "T24": ("real estate", ["realestate"]),
    "T25": ("science", ["science"]),
    "T26": ("soccer", ["sports/soccer"]),
    "T27": ("technology", ["technology"]),
    "T28": ("television", ["arts/television"]),
    "T29": ("tennis", ["sports/tennis"]),
    "T30": ("theater", ["theater"]),
    "T31": ("travel", ["travel"]),
    "T32": ("weddings", ["fashion/weddings"]),
}

# Reverse map: URL section path -> topic query text (33 paths -> 32 topics)
PATH_TO_TOPIC = {p: q for _, (q, paths) in TOPICS.items() for p in paths}

# Expected check sums (Appendix A.6)
EXPECTED_N_CLEAN = 970_720
EXPECTED_COLLECTION_SIZES = {"P1": 173_603, "P2": 210_664}

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Part 2: word embeddings and semantic drift
# ---------------------------------------------------------------------------
# 2.1 / 2.3: Word2Vec hyper-parameters, exactly as prescribed (workers is set at
# run time to the number of CPU cores).
W2V_PARAMS = dict(vector_size=300, window=5, sg=1, negative=5,
                  min_count=10, sample=1e-3, epochs=5, seed=42)

# Model files (in MODEL_DIR)
M1_FILE = "w2v_P1.model"                 # M1  : trained on P1
M2_FILE = "w2v_P2_continued.model"       # M2  : M1 continued on P2
M2S_FILE = "w2v_P2_scratch.model"        # M2s : trained on P2 from scratch
GN_FILE = "gn_1M.kv"                     # GN  : Google News, 1M most frequent entries
PROCRUSTES_FILE = "procrustes_R_M2s_to_M1.npy"

GN_NAME = "word2vec-google-news-300"
GN_LIMIT = 1_000_000

# 2.5: anchors for orthogonal Procrustes, neighbours for NN@k
N_ANCHORS = 20_000
NN_K = 10

# Table 1 of the assignment
DRIFT_CANDIDATES = [
    "zoom", "delta", "booster", "variant", "lockdown", "distancing", "mask",
    "quarantine", "positive", "spike", "remote", "essential", "trump", "pence",
    "meta", "ai", "chair", "stream", "streaming", "tweet", "platform", "podcast",
    "viral", "vaccine", "tesla", "uber", "apple", "cloud", "corona", "woke",
]
CONTROL_WORDS = ["river", "piano", "mountain", "wine", "coffee", "bread",
                 "doctor", "bridge", "baseball"]
# Our own additions (>= 5 required). Chosen because their dominant sense or
# referent plausibly changed between 2005-2014 and 2015-2025 (see report).
OWN_WORDS = ["tablet", "app", "followers", "unicorn", "surge", "isis",
             "cell", "handle", "feed", "drone"]

# 2.8 (b): words for temporal analogies
ANALOGY_WORDS = ["covid", "zoom", "trump", "biden", "tiktok", "instagram",
                 "netflix", "isis", "pandemic", "brexit"]

# 2.1: sanity-check words (8 nearest neighbours in M1)
SANITY_WORDS = ["obama", "iphone", "recession", "paris", "soccer"]
# 2.5: words for the "unaligned comparisons are meaningless" demonstration
UNALIGNED_DEMO_WORDS = ["river", "coffee", "baseball"]
# 2.7: drifted words to plot (None = the four most-drifted drift candidates).
# Chosen among the most drifted to cover four kinds of change: a product name
# (zoom), an acronym vs. a person (ai), a new collocation (distancing) and a
# person whose role changed (trump).
PLOT_WORDS = ["zoom", "ai", "distancing", "trump"]


# ---------------------------------------------------------------------------
# Part 3: retrieval models
# ---------------------------------------------------------------------------
# Test sets: name -> (period / collection, query type). KI_k is searched on C_k;
# the 32 topic queries are run on both collections.
TEST_SETS = {"KI1": ("P1", "ki"), "KI2": ("P2", "ki"),
             "T-C1": ("P1", "topic"), "T-C2": ("P2", "topic")}
TOP_K = 100                       # documents retrieved per query
BM25_K1, BM25_B = 1.2, 0.75       # 3.1 (b), Appendix B
DENSE_MODELS = ["M1", "M2", "M2s", "GN"]          # 3.2
SIF_A = 1e-3                      # 3.2 bonus: SIF weight a / (a + p(w)), Arora et al. 2017
QE_MODELS = ["M1", "M2", "GN", "M2s"]             # 3.3 (M2s = bonus)
QE_M = [5, 10, 20]
QE_LAMBDA = [0.5, 1.0]
HYBRID_MODELS = ["M1", "M2", "GN", "M2s"]         # 3.4 (M2s = bonus)
HYBRID_ALPHAS = [round(0.1 * i, 1) for i in range(11)]
RRF_K = 60
QUERY_BATCH = 100                 # queries scored per matrix product
# 3.3: topic queries whose expansion terms are shown in the report
QE_SHOW_TOPICS = ["T27", "T14", "T17", "T23", "T18"]   # technology, health, media, politics, middle east
# 3.5: number of queries timed one by one for the latency measurement
LATENCY_SAMPLE = 100


# ---------------------------------------------------------------------------
# Bonus: phrase detection (gensim Phrases)
# ---------------------------------------------------------------------------
PHRASER_FILE = "phraser_P1P2.pkl"
PHRASE_MIN_COUNT = 10          # same as Word2Vec's min_count
PHRASE_THRESHOLD = 10.0        # gensim's default (original Mikolov et al. scorer)
M1P_FILE = "w2v_P1_phrases.model"
M2P_FILE = "w2v_P2_phrases_continued.model"
PHRASE_MODELS = ["M1p", "M2p", "GN"]   # GN contains phrases natively (New_York)


# ---------------------------------------------------------------------------
# Part 4: evaluation
# ---------------------------------------------------------------------------
KI_METRICS = ["MRR@10", "Success@1", "Success@10", "Recall@100"]
TOPIC_METRICS = ["P@10", "P@100", "MAP@100"]
PRIMARY = {"ki": "MRR@10", "topic": "MAP@100"}   # metric used for tuning and the main tests
N_PERMUTATIONS = 10_000                          # paired randomisation test (Appendix B)
SIGNIFICANCE = 0.05
