"""
Part 1.3 - The single tokenisation pipeline used EVERYWHERE in the project
(Word2Vec training corpora, lexical/dense indexing, and queries).

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr

Pipeline (applied in this order; justification in report/part1_report.md):

  1. Unicode normalisation  : NFKD + drop combining marks (cafe vs café), map all
                              apostrophe-like characters (’ ‘ ʼ ` ´ ′) to ' and all
                              double quotes (“ ” „ ″) to ".
  2. Lower-casing           : the queries (URL slugs) are lower-case.
  3. Dotted acronyms        : u.s. -> us, n.b.a. -> nba, f.b.i. -> fbi
                              (the slug queries write acronyms without periods).
  4. Apostrophes            : deleted, so trump's -> trumps, don't -> dont,
                              o'neill -> oneill (this is exactly how NYT slugs write
                              them: "chinas", "obamas", "dont").
  5. Tokenisation           : regex [a-z0-9]+ ; every other character (punctuation,
                              hyphens, slashes, ...) is a separator. Hyphens split
                              words, exactly as slugs are split on hyphens.
  6. Digits                 : purely numeric tokens (years, scores, prices) are
                              dropped; alphanumeric names (5g, g20, f35) are kept.
  7. Stop words (optional)  : kept for embedding training; for lexical retrieval
                              `remove_stopwords=True` removes scikit-learn's
                              ENGLISH_STOP_WORDS (minus "us", see STOP_WORDS) and
                              single-character tokens.

The behaviour of steps 3 and 4 can be switched (`acronyms`, `possessive`) only to
run the ablation of Part 1.3; the rest of the project uses the defaults.
"""
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Stop words for LEXICAL retrieval only.
# "us" is removed from the list because, after acronym collapsing, "us" is the
# token for "U.S.".
# ---------------------------------------------------------------------------
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - {"us"}

# ---------------------------------------------------------------------------
# Pre-compiled regular expressions / translation tables
# ---------------------------------------------------------------------------
_QUOTE_TABLE = str.maketrans({
    "’": "'", "‘": "'", "‛": "'", "ʼ": "'",   # ’ ‘ ‛ ʼ
    "`": "'", "´": "'", "′": "'",                       # ` ´ ′
    "“": '"', "”": '"', "„": '"', "″": '"',   # “ ” „ ″
})
# Dotted acronyms: a single letter followed by one or more ".letter" groups and an
# optional final period. Matches u.s. / u.s / n.b.a. / f.b.i. / e.p.a. / a.m.
# Single initials such as "J. Smith" are not affected (need >= 2 letters).
_ACRONYM_RE = re.compile(r"\b[a-z](?:\.[a-z])+\b\.?")
_POSSESSIVE_RE = re.compile(r"'s\b")          # used only by the "strip" ablation
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_unicode(text: str) -> str:
    """Step 1: fold accents (é -> e) and unify quote characters."""
    text = text.translate(_QUOTE_TABLE)
    text = unicodedata.normalize("NFKD", text)
    # drop combining marks produced by NFKD (accents, diacritics)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str,
             remove_stopwords: bool = False,
             acronyms: bool = True,
             possessive: str = "join") -> list:
    """Turn a raw text (article or query) into a list of tokens.

    Args:
        text: raw text.
        remove_stopwords: drop STOP_WORDS and 1-character tokens (lexical retrieval).
        acronyms: collapse dotted acronyms (U.S. -> us). Ablation switch only.
        possessive: "join"  -> delete apostrophes (trump's -> trumps)  [default]
                    "strip" -> remove 's first (trump's -> trump).    Ablation only.
    """
    if not text:
        return []
    # 1. Unicode normalisation (accents, curly quotes)
    text = normalize_unicode(text)
    # 2. Lower-casing
    text = text.lower()
    # 3. Dotted acronyms -> concatenated letters (u.s. -> us)
    if acronyms:
        text = _ACRONYM_RE.sub(lambda m: m.group(0).replace(".", ""), text)
    # 4. Possessives / apostrophes
    if possessive == "strip":
        text = _POSSESSIVE_RE.sub("", text)
    text = text.replace("'", "")
    # 5. Tokenisation: maximal runs of [a-z0-9]; everything else is a separator
    tokens = _TOKEN_RE.findall(text)
    # 6. Drop purely numeric tokens (keep alphanumeric names such as 5g, g20)
    tokens = [t for t in tokens if not t.isdigit()]
    # 7. Optional stop-word removal (lexical retrieval only)
    if remove_stopwords:
        tokens = [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]
    return tokens


def tokenize_to_line(text: str) -> str:
    """Tokens joined by single spaces: one corpus line (stop words kept)."""
    return " ".join(tokenize(text))


def remove_stopwords(tokens) -> list:
    """Apply step 7 to an already tokenised text (e.g. a stored corpus line)."""
    return [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]
