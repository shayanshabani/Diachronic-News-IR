"""
Part 1.1 - Load and describe the 1M-News data.

Author : Mohammadshayan Shabani (22601496) - CS533 - m.shabani@bilkent.edu.tr

* load_raw()        : reads the HDF5 file once (~1 min, needs `tables`) and caches a
                      Parquet copy for fast reloads (~5 s).
* describe_data()   : number of articles, year x category table, articles per
                      category in each period, and monthly counts used to explain
                      the anomalies (2009, 2025, Sports & Athletics after 2023).
"""
import matplotlib
matplotlib.use("Agg")  # headless backend: figures are only written to disk
import matplotlib.pyplot as plt
import pandas as pd

from config import PERIODS, RAW_H5, RAW_PARQUET
from utils import log, save_json, save_table, timer


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """Return the raw dataset in its ORIGINAL row order (the order matters for the
    "keep the first occurrence" rules of the cleaning step)."""
    if RAW_PARQUET.exists():
        with timer("Loading raw Parquet copy"):
            df = pd.read_parquet(RAW_PARQUET)
    else:
        with timer("Loading raw HDF5 (first run only)"):
            df = pd.read_hdf(RAW_H5, key="data")
        df.to_parquet(RAW_PARQUET)
        log(f"Saved Parquet copy to {RAW_PARQUET}")
    # The index (_id) is not unique (10 duplicated ids), so we keep it as a column
    # and use a plain RangeIndex that preserves the original order.
    return df.reset_index()


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """year = pub_date.dt.year (Appendix A.1), month string, and period label."""
    df = df.copy()
    df["year"] = df["pub_date"].dt.year
    df["month"] = df["pub_date"].dt.strftime("%Y-%m")
    df["period"] = None
    for name, (lo, hi) in PERIODS.items():
        df.loc[df["year"].between(lo, hi), "period"] = name
    return df


# ---------------------------------------------------------------------------
# Description (Part 1.1)
# ---------------------------------------------------------------------------
def describe_data(df: pd.DataFrame, out_dir, tag: str = "raw") -> dict:
    """Produce all Part 1.1 tables/figures for a dataframe (raw or cleaned).

    Outputs (in out_dir):
      {tag}_year_x_category.(csv|md)    article counts, year x mapped_section
      {tag}_period_x_category.(csv|md)  article counts per category in P1 / P2
      {tag}_monthly_counts.csv          articles per month (all + Sports)
      {tag}_monthly_counts.png          plot of the monthly counts
      {tag}_missing_months.json         calendar months with zero articles
    """
    df = add_time_columns(df)
    stats = {"n_articles": int(len(df)),
             "first_pub_date": str(df["pub_date"].min()),
             "last_pub_date": str(df["pub_date"].max())}

    # Year x category table (with totals)
    year_cat = pd.crosstab(df["year"], df["mapped_section"], margins=True, margins_name="Total")
    save_table(year_cat, out_dir, f"{tag}_year_x_category")

    # Category x period table (with totals)
    period_cat = pd.crosstab(df["mapped_section"], df["period"], margins=True, margins_name="Total")
    save_table(period_cat, out_dir, f"{tag}_period_x_category")

    # Monthly counts (all categories and Sports & Athletics) -> anomaly analysis
    monthly = df.groupby("month").size().rename("all").to_frame()
    sports = df[df["mapped_section"] == "Sports & Athletics"]
    monthly["sports_athletics"] = sports.groupby("month").size()
    # re-index on the full calendar so that missing months appear as 0
    full = pd.period_range(df["pub_date"].min().strftime("%Y-%m"),
                           df["pub_date"].max().strftime("%Y-%m"), freq="M").strftime("%Y-%m")
    monthly = monthly.reindex(full, fill_value=0).fillna(0).astype(int)
    monthly.index.name = "month"
    monthly.to_csv(out_dir / f"{tag}_monthly_counts.csv")
    missing = monthly.index[monthly["all"] == 0].tolist()
    stats["missing_months"] = missing
    stats["n_missing_months"] = len(missing)
    save_json({"missing_months": missing}, out_dir, f"{tag}_missing_months")
    _plot_monthly(monthly, out_dir / f"{tag}_monthly_counts.png")

    # Sports section names after 2023 (where did Sports go?)
    late_sports = df[(df["year"] >= 2023) & (df["mapped_section"] == "Sports & Athletics")]
    stats["sports_from_2023_by_month"] = late_sports.groupby("month").size().to_dict()
    # Are The Athletic's articles (NYT's sports brand since 2023) in the data at all?
    stats["n_urls_nytimes_athletic"] = int(df["web_url"].str.contains("nytimes.com/athletic/").sum())
    # 2025 is a partial year: average monthly volume, 2024 vs. the complete
    # months of 2025 (the last month, May 2025, is itself incomplete -> excluded)
    per_month = monthly.loc[monthly["all"] > 0, "all"].iloc[:-1]
    stats["mean_articles_per_month_2024"] = round(per_month[per_month.index.str.startswith("2024")].mean(), 1)
    stats["mean_articles_per_month_2025"] = round(per_month[per_month.index.str.startswith("2025")].mean(), 1)
    return stats


def _plot_monthly(monthly: pd.DataFrame, path) -> None:
    """Two-panel figure: all articles per month, Sports & Athletics per month."""
    x = pd.to_datetime(monthly.index)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(x, monthly["all"], lw=1, color="#2a6fbb")
    axes[0].set_ylabel("articles / month")
    axes[0].set_title("Figure 1a. All articles per month")
    axes[1].plot(x, monthly["sports_athletics"], lw=1, color="#c0504d")
    axes[1].set_ylabel("articles / month")
    axes[1].set_title("Figure 1b. Sports & Athletics articles per month")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axvline(pd.Timestamp("2015-01-01"), color="grey", ls="--", lw=0.8)  # P1 | P2 split
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
