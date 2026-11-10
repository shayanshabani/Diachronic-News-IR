"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Part 1.2: the three cleaning rules, in the order of the assignment:
short texts (< 10 tokens), duplicate texts, duplicate URLs. The first
occurrence in the original row order is kept.
"""
import pandas as pd

from config import EXPECTED_N_CLEAN, MIN_WHITESPACE_TOKENS
from utils import log


def clean(df: pd.DataFrame):
    """Return (cleaned dataframe, report dict with the number removed per step)."""
    report = {"n_raw": int(len(df))}

    # (a) short texts: str.split() splits on any run of whitespace
    n_ws_tokens = df["text"].fillna("").str.split().str.len()
    df_a = df[n_ws_tokens >= MIN_WHITESPACE_TOKENS]
    report["removed_a_short_text"] = int(len(df) - len(df_a))

    # (b) duplicated text (exact string match), keep the first occurrence
    df_b = df_a[~df_a["text"].duplicated(keep="first")]
    report["removed_b_duplicate_text"] = int(len(df_a) - len(df_b))

    # (c) duplicated web_url, keep the first occurrence
    df_c = df_b[~df_b["web_url"].duplicated(keep="first")]
    report["removed_c_duplicate_url"] = int(len(df_b) - len(df_c))

    report["n_clean"] = int(len(df_c))
    report["matches_checksum"] = report["n_clean"] == EXPECTED_N_CLEAN
    log(f"Cleaning: {report}")
    assert report["matches_checksum"], (
        f"Cleaned size {report['n_clean']} != expected {EXPECTED_N_CLEAN}")
    return df_c.reset_index(drop=True), report
