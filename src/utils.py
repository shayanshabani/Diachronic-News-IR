"""
CS533 Assignment 1 - Mohammadshayan Shabani (22601496) - m.shabani@bilkent.edu.tr

Small helpers: logging, a timer, saving tables as csv + md, and a parallel map.
"""
import json
import time
from contextlib import contextmanager
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pandas as pd


def log(msg: str) -> None:
    """Timestamped console log line."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextmanager
def timer(name: str):
    """Context manager that logs how long a block took."""
    t0 = time.perf_counter()
    yield
    log(f"{name} took {time.perf_counter() - t0:.1f}s")


def save_table(df: pd.DataFrame, out_dir: Path, name: str, index: bool = True) -> None:
    """Save a table both as CSV (machine readable) and Markdown (for the report)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=index)
    # For Markdown, format numbers ourselves (tabulate would otherwise turn large
    # integers into 4.65996e+07 when a row mixes ints and floats).
    md = df.copy()
    for col in md.columns:
        if pd.api.types.is_integer_dtype(md[col]):
            # no thousands separator for calendar years (2014, not 2,014)
            fmt = "{}" if "year" in str(col) else "{:,}"
            md[col] = md[col].map(fmt.format)
        elif pd.api.types.is_float_dtype(md[col]):
            md[col] = md[col].map(lambda x: "" if pd.isna(x) else f"{x:,.4g}" if abs(x) < 1e4 else f"{x:,.0f}")
    text = md.to_markdown(index=index, disable_numparse=True, stralign="right")
    (out_dir / f"{name}.md").write_text(text + "\n")


def save_json(obj, out_dir: Path, name: str) -> None:
    """Save a dict of scalar results (counts, statistics) as pretty JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=str)


def parallel_map(func, items, chunksize: int = 2000, processes: int = None) -> list:
    """Order-preserving multiprocessing map (used to tokenise ~1M articles)."""
    with Pool(processes or cpu_count()) as pool:
        return pool.map(func, items, chunksize=chunksize)
