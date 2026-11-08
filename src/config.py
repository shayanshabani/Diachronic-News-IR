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
