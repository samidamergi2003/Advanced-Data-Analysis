"""
data_preparation.py
===================
Data cleaning & preparation for the project:

    "Traditional vs machine-learning models for forecasting the 1-day VaR 99%
     and ES 97.5% of the US value-weighted market portfolio"

TOP-DOWN approach: we model the market (portfolio) return series directly.
No covariance matrix, no stock-level VaR. The stock-level CRSP file is only
used to (i) extract the market-level returns vwretd / ewretd (identical for
every stock on a given date) and (ii) count how many stocks traded each day.

NO LOOK-AHEAD BIAS: every feature dated t uses only data observed up to and
including the close of day t (trailing windows, lags, expanding maxima).
The only forward-looking columns are the TARGETS (L_next, r2_next), which are
explicitly the t+1 quantities the models must forecast.

Outputs (in OUTPUT_DIR):
    clean_data.parquet / clean_data.csv   one row per trading day
    cleaning_log.csv                      what was removed at each step and why
    figures/sanity_checks.png             diagnostic plots
    vwretd_conflicts.csv                  only if vwretd differs within a date

Libraries: pandas, numpy, matplotlib (pyarrow for parquet).
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


# =============================================================================
# CONSTANTS - edit here, nowhere else
# =============================================================================

# --- Paths -------------------------------------------------------------------
DATA_DIR = Path(".")                        # folder holding the raw files
RAW_PATH = DATA_DIR / "DataBaseAI.csv"      # CRSP daily stock file from WRDS
                                            # (called crsp_daily.csv in the brief)
OUTPUT_DIR = Path("output")
FIG_DIR = OUTPUT_DIR / "figures"

# Cache of the expensive raw pass (~10 GB CSV -> ~9k daily rows). Delete the
# files or set REBUILD_CACHE = True to re-read the raw CSV from scratch.
CACHE_DAILY = OUTPUT_DIR / "_cache_market_daily.parquet"
CACHE_META = OUTPUT_DIR / "_cache_meta.json"
REBUILD_CACHE = False

# --- Reading -----------------------------------------------------------------
CHUNKSIZE = 1_000_000
USECOLS = ["PERMNO", "date", "vwretd", "ewretd"]
DATE_FORMAT = "%Y-%m-%d"                    # format used in the WRDS export

# --- Sample ------------------------------------------------------------------
START_DATE = pd.Timestamp("1990-01-02")
END_DATE = pd.Timestamp("2024-12-31")

# --- Cleaning ----------------------------------------------------------------
CRSP_MISSING_CODES = [-66.0, -77.0, -88.0, -99.0]   # CRSP numeric missing codes
EXTREME_THRESHOLD = 0.10        # |simple return| > 10% -> flagged, NOT removed
CONFLICT_TOL = 1e-9             # tolerance for "identical vwretd within a date"
STRICT_CONFLICTS = True         # True: stop if vwretd differs within a date

# --- Sanity-check expectations -------------------------------------------------
EXPECTED_ROWS = 8_817           # approx. NYSE trading days 1990-2024
ROWS_TOL = 50
DAYS_PER_YEAR_RANGE = (240, 260)  # ~252; 2001 (9/11) and 2012 (Sandy) are lower

# --- Features ----------------------------------------------------------------
N_LAGS = 4                      # r_lag1 .. r_lag4
VOL_WINDOWS = [5, 22, 66]       # ~1 week, 1 month, 1 quarter
DOWNVOL_WINDOW = 22
HAR_WEEK, HAR_MONTH = 5, 22     # HAR-RV (Corsi, 2009) aggregation windows

# --- Split (by the date t of the features) -----------------------------------
TRAIN_END = pd.Timestamp("2009-12-31")
VAL_END = pd.Timestamp("2017-12-31")
# test = 2018-01-01 .. END_DATE

# --- Plots -------------------------------------------------------------------
SHOW_PLOTS = True               # False when running headless (e.g. batch job)
C_MAIN = "#257de0"              # series colour
C_REF = "#666666"               # reference / secondary ink (normal pdf, grid)


# =============================================================================
# CLEANING LOG
# =============================================================================

class CleaningLog:
    """Collects one entry per cleaning step: rows before/after and why."""

    def __init__(self):
        self.rows = []

    def add(self, step, before, after, reason):
        before, after = int(before), int(after)
        self.rows.append({"step": step, "rows_before": before,
                          "rows_after": after, "rows_dropped": before - after,
                          "reason": reason})
        print(f"  [log] {step}: {before:,} -> {after:,} "
              f"(dropped {before - after:,}) | {reason}")

    def to_frame(self):
        return pd.DataFrame(self.rows)


def _to_return(s):
    """Convert a raw CRSP return column to float.

    - Letters (e.g. 'B', 'C' in CRSP) and blanks -> NaN (to_numeric coerce).
    - CRSP numeric missing codes -66, -77, -88, -99 -> NaN.
    Values < -1 are handled later (step 2), so they can be counted and logged.
    """
    x = pd.to_numeric(s, errors="coerce")
    return x.mask(x.isin(CRSP_MISSING_CODES))


# =============================================================================
# STEP 1 - read the raw file in chunks, collapse to one row per date
# =============================================================================

def load_market_daily(log):
    """Read the stock-level CRSP file in chunks and collapse it to one row per
    trading date, with the market returns and the number of firms.

    Assumptions
    - vwretd / ewretd are market-level: the same value is repeated on every
      stock row of a date. We keep min, max and first per date to check this.
    - The file is sorted by PERMNO then date, and has one row per stock per
      day, so a (PERMNO, date) pair never spans two chunks: summing the per-
      chunk distinct-PERMNO counts of a date gives the exact daily n_firms.
    - n_firms counts every stock row present in CRSP that day (all exchanges,
      dead and alive firms -> no survivorship filter).
    """
    if CACHE_DAILY.exists() and CACHE_META.exists() and not REBUILD_CACHE:
        print(f"Step 1: loading cached daily table from {CACHE_DAILY}")
        daily = pd.read_parquet(CACHE_DAILY)
        meta = json.loads(CACHE_META.read_text())
        for entry in meta["log"]:
            log.add(entry["step"], entry["rows_before"], entry["rows_after"],
                    entry["reason"])
        return daily, meta

    print(f"Step 1: reading {RAW_PATH} in chunks of {CHUNKSIZE:,} rows "
          "(this takes several minutes)...")
    parts = []
    permnos = set()
    n_raw = n_bad_date = n_in_window = 0
    n_vw_invalid = n_ew_invalid = 0

    reader = pd.read_csv(RAW_PATH, usecols=USECOLS, dtype=str,
                         chunksize=CHUNKSIZE)
    for i, chunk in enumerate(reader, start=1):
        n_raw += len(chunk)

        # Parse dates; anything that does not match the format becomes NaT.
        dates = pd.to_datetime(chunk["date"], format=DATE_FORMAT,
                               errors="coerce")
        bad = dates.isna()
        n_bad_date += int(bad.sum())

        keep = ~bad & dates.between(START_DATE, END_DATE)
        chunk, dates = chunk.loc[keep], dates.loc[keep]
        n_in_window += len(chunk)
        if chunk.empty:
            continue

        vw = _to_return(chunk["vwretd"])
        ew = _to_return(chunk["ewretd"])
        n_vw_invalid += int(vw.isna().sum())
        n_ew_invalid += int(ew.isna().sum())
        permno = pd.to_numeric(chunk["PERMNO"], errors="coerce")
        permnos.update(permno.dropna().astype(np.int64).unique().tolist())

        tmp = pd.DataFrame({"date": dates.values, "vw": vw.values,
                            "ew": ew.values, "permno": permno.values})
        parts.append(tmp.groupby("date").agg(
            vw_min=("vw", "min"), vw_max=("vw", "max"), vw_first=("vw", "first"),
            ew_min=("ew", "min"), ew_max=("ew", "max"), ew_first=("ew", "first"),
            n_firms=("permno", "nunique"),
        ))
        if i % 10 == 0:
            print(f"    chunk {i:>4}: {n_raw:,} rows read, "
                  f"{len(permnos):,} distinct PERMNOs so far")

    # Combine the per-chunk aggregates (a date appears in many chunks).
    daily = (pd.concat(parts).groupby(level=0).agg(
        vw_min=("vw_min", "min"), vw_max=("vw_max", "max"),
        vw_first=("vw_first", "first"),
        ew_min=("ew_min", "min"), ew_max=("ew_max", "max"),
        ew_first=("ew_first", "first"),
        n_firms=("n_firms", "sum"),
    ).sort_index())
    daily.index.name = "date"
    daily = daily.reset_index()

    log.add("1a raw rows -> parseable dates", n_raw, n_raw - n_bad_date,
            "unparseable / missing date")
    log.add("1b keep sample window", n_raw - n_bad_date, n_in_window,
            f"outside {START_DATE.date()}..{END_DATE.date()}")
    log.add("1c collapse stock rows to dates", n_in_window, len(daily),
            "one row per trading day (market-level returns repeated per stock)")
    print(f"    stock rows with invalid vwretd: {n_vw_invalid:,}; "
          f"invalid ewretd: {n_ew_invalid:,}")

    meta = {"n_raw_rows": n_raw, "n_distinct_permnos": len(permnos),
            "log": log.to_frame().to_dict("records")}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(CACHE_DAILY, index=False)
    CACHE_META.write_text(json.dumps(meta, indent=2))
    return daily, meta


def check_market_consistency(daily):
    """Assert that vwretd (and ewretd) are identical across all stocks of a
    date. Conflicting dates are printed and saved before stopping."""
    print("\nStep 1d: checking that vwretd is identical within each date")
    out = []
    for col in ["vw", "ew"]:
        spread = daily[f"{col}_max"] - daily[f"{col}_min"]
        conflicts = daily.loc[spread > CONFLICT_TOL,
                              ["date", f"{col}_min", f"{col}_max"]]
        print(f"    {col}retd: {len(conflicts)} conflicting date(s)")
        if len(conflicts):
            print(conflicts.head(10).to_string(index=False))
            conflicts.to_csv(OUTPUT_DIR / f"{col}retd_conflicts.csv", index=False)
        out.append(len(conflicts))

    if STRICT_CONFLICTS:
        assert out[0] == 0, ("vwretd differs within some dates: see "
                             "vwretd_conflicts.csv")
    # When there are no conflicts min == max == first, so 'first' is THE value.
    daily = daily.rename(columns={"vw_first": "vwretd", "ew_first": "ewretd"})
    return daily[["date", "vwretd", "ewretd", "n_firms"]]


# =============================================================================
# STEP 2 - clean returns (simple returns; log returns kept for reference)
# =============================================================================

def clean_returns(daily, log):
    """Clean the market return series at the daily level.

    Rules
    - Missing codes / letters were already turned into NaN in _to_return.
    - A simple return < -1 (a loss of more than 100%) is impossible -> NaN.
    - |r| > 10% is plausible in crises (e.g. Oct 1987, Mar 2020): FLAGGED, kept.
    - Missing days are DROPPED, never backfilled or interpolated (filling
      would invent prices and bias the volatility features).
    - r = vwretd (SIMPLE return), as in the project explainer (Sec. 2.1):
      the loss L = -r is then the actual percentage loss of the portfolio,
      which is what VaR / ES measure. A log return overstates losses
      (-ln(1-x) > x): e.g. 16 Mar 2020 is a 11.82% loss, not 12.58%.
      r_log = ln(1 + vwretd) is kept for reference only.
    """
    print("\nStep 2: cleaning returns")
    df = daily.copy()
    n0 = len(df)

    for col in ["vwretd", "ewretd"]:
        impossible = df[col] < -1
        print(f"    {col}: {int(impossible.sum())} value(s) < -1 set to NaN")
        df.loc[impossible, col] = np.nan

    # Main series: drop days without a valid vwretd.
    df = df.dropna(subset=["vwretd"]).reset_index(drop=True)
    log.add("2a drop days with missing vwretd", n0, len(df),
            "missing code / non-numeric / < -1 (no backfill, no interpolation)")

    # EW series is robustness only: we keep the day and leave r_ew = NaN.
    n_ew_missing = int(df["ewretd"].isna().sum())
    print(f"    ewretd missing on {n_ew_missing} kept day(s) (left as NaN)")

    df["r"] = df["vwretd"]                    # simple return (main series)
    df["r_log"] = np.log1p(df["vwretd"])      # reference only, not a feature
    df["r_ew"] = df["ewretd"]                 # simple EW return (robustness)

    # Flag on the simple return, as in the brief (|vwretd| > 10%).
    df["flag_extreme"] = (df["vwretd"].abs() > EXTREME_THRESHOLD).astype(int)
    ext = df.loc[df["flag_extreme"] == 1, ["date", "vwretd"]]
    print(f"    {len(ext)} extreme day(s) |vwretd| > {EXTREME_THRESHOLD:.0%} "
          "(kept):")
    if len(ext):
        print(ext.to_string(index=False))

    assert df["date"].is_unique, "duplicate dates after cleaning"
    assert df["date"].is_monotonic_increasing, "dates are not sorted"
    assert (df["vwretd"] >= -1).all()
    return df


# =============================================================================
# STEP 3 - sanity checks and plots
# =============================================================================

def sanity_checks(df, n_distinct_permnos):
    """Counts, summary statistics and diagnostic plots of the clean series."""
    print("\nStep 3: sanity checks")

    # Trading days per year (~252 expected).
    per_year = df.groupby(df["date"].dt.year).size()
    print("    trading days per year:")
    print("    " + ", ".join(f"{y}:{n}" for y, n in per_year.items()))
    lo, hi = DAYS_PER_YEAR_RANGE
    assert per_year.between(lo, hi).all(), \
        f"some years outside {lo}-{hi} days: {per_year[~per_year.between(lo, hi)]}"

    # Total number of trading days.
    print(f"    total trading days: {len(df):,} (expected ~{EXPECTED_ROWS:,})")
    assert abs(len(df) - EXPECTED_ROWS) <= ROWS_TOL, \
        "number of trading days far from expectation: check the raw file"
    print(f"    distinct PERMNOs in sample: {n_distinct_permnos:,}")

    # Summary statistics (kurtosis = EXCESS kurtosis, 0 for a normal).
    rows = {}
    for col in ["r", "r_log", "r_ew"]:
        s = df.set_index("date")[col].dropna()
        rows[col] = {"mean": s.mean(), "std": s.std(),
                     "ann_vol": s.std() * np.sqrt(252), "skew": s.skew(),
                     "ex_kurt": s.kurt(), "min": s.min(),
                     "min_date": s.idxmin().date(), "max": s.max(),
                     "max_date": s.idxmax().date(), "n": len(s)}
    stats = pd.DataFrame(rows).T
    with pd.option_context("display.float_format", "{:.5f}".format,
                           "display.width", 140):
        print(stats.to_string())

    print(f"    n_firms: min {df['n_firms'].min():,}, "
          f"median {int(df['n_firms'].median()):,}, max {df['n_firms'].max():,}")

    _plot_sanity(df)
    return stats


def _plot_sanity(df):
    """2x2 figure: returns, rolling 22-day vol, histogram vs normal, n_firms."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    d, r = df["date"], df["r"]

    ax[0, 0].plot(d, r, lw=0.6, color=C_MAIN)
    ax[0, 0].set_title("Daily return, VW market")
    ax[0, 0].set_ylabel("simple return")

    # Rolling 22-day vol (zero-mean RMS, eq. 11), annualised. Trailing window.
    ax[0, 1].plot(d, np.sqrt((r ** 2).rolling(22).mean()) * np.sqrt(252),
                  lw=1, color=C_MAIN)
    ax[0, 1].set_title("Rolling 22-day volatility (annualised)")
    ax[0, 1].set_ylabel("volatility")

    # Histogram vs a normal with the same mean / std: shows the fat tails.
    mu, sd = r.mean(), r.std()
    ax[1, 0].hist(r, bins=200, density=True, color=C_MAIN, alpha=0.8,
                  label="empirical")
    grid = np.linspace(r.min(), r.max(), 500)
    ax[1, 0].plot(grid, np.exp(-0.5 * ((grid - mu) / sd) ** 2)
                  / (sd * np.sqrt(2 * np.pi)), color=C_REF, lw=1.5,
                  label="normal, same mean/std")
    ax[1, 0].set_xlim(mu - 8 * sd, mu + 8 * sd)
    ax[1, 0].set_title("Distribution of daily returns")
    ax[1, 0].legend(frameon=False)

    ax[1, 1].plot(d, df["n_firms"], lw=1, color=C_MAIN)
    ax[1, 1].set_title("Number of stocks in CRSP per day")
    ax[1, 1].set_ylabel("n_firms")

    for a in ax.flat:
        a.grid(alpha=0.25, color=C_REF, lw=0.5)
        for side in ["top", "right"]:
            a.spines[side].set_visible(False)
    fig.tight_layout()
    path = FIG_DIR / "sanity_checks.png"
    fig.savefig(path, dpi=150)
    print(f"    figure saved: {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# =============================================================================
# STEP 4 - features (trailing information only)
# =============================================================================

def build_features(df):
    """All features at row t use r_t and earlier values only.

    - pandas .shift(k) with k > 0 looks BACKWARD (row t gets row t-k).
    - .rolling(w) is a TRAILING window [t-w+1, t]; min_periods = w so a window
      is never computed on fewer observations than stated.
    - cummax is expanding (running) up to t.
    Including r_t itself is legitimate: the forecast for t+1 is made after the
    close of day t, when r_t is known.
    """
    print("\nStep 4: building features (trailing windows only)")
    df = df.copy()
    r = df["r"]

    for k in range(1, N_LAGS + 1):
        df[f"r_lag{k}"] = r.shift(k)

    # Rolling volatility, eq. (11): zero-mean RMS sqrt( (1/n) sum r^2 ).
    # Not .std(): subtracting a short-window mean hides one-directional moves
    # (five days of -2% give a std of ~0 but a true daily move of 2%), and
    # mu ~ 0 for daily returns. Consistent with downvol and the RV terms:
    # vol_5^2 = rv_w and vol_22^2 = rv_m exactly.
    r2 = r ** 2
    for w in VOL_WINDOWS:
        df[f"vol_{w}"] = np.sqrt(r2.rolling(w, min_periods=w).mean())

    # Downside volatility = downside semi-deviation over 22 days:
    #   sqrt( mean( min(r, 0)^2 ) ).
    # Assumption: we use this rather than the sample std of the negative
    # returns only, because (a) the number of negative days per window varies
    # and can be very small, making that std unstable, and (b) it is centred
    # at 0, consistent with mu ~ 0 for daily returns.
    neg2 = np.minimum(r, 0.0) ** 2
    df[f"downvol_{DOWNVOL_WINDOW}"] = np.sqrt(
        neg2.rolling(DOWNVOL_WINDOW, min_periods=DOWNVOL_WINDOW).mean())

    # Drawdown, eq. (13): DD_t = P_t / max_{s<=t} P_s - 1, with the wealth
    # index P_t = prod_{s<=t} (1 + r_s). A simple percentage (<= 0), e.g.
    # -0.55 = market 55% below its previous peak. The running max starts at
    # 1 (the 1990-01-02 level) and only uses data up to t.
    wealth = (1.0 + r).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    df["drawdown"] = wealth / peak - 1.0

    # HAR-RV terms (Corsi 2009) with squared daily returns as the daily
    # realised-variance proxy (no intraday data).
    rv = r2
    df["rv_d"] = rv
    df["rv_w"] = rv.rolling(HAR_WEEK, min_periods=HAR_WEEK).mean()
    df["rv_m"] = rv.rolling(HAR_MONTH, min_periods=HAR_MONTH).mean()

    # Look-ahead self-test: recompute vol_22 at a random date from data up to
    # that date only and compare with the full-sample rolling value.
    t = len(df) // 2
    assert np.isclose(df["vol_22"].iloc[t],
                      np.sqrt((r.iloc[t - 21:t + 1] ** 2).mean())), \
        "vol_22 is not a trailing window"
    assert np.isclose(df["r_lag1"].iloc[t], r.iloc[t - 1])
    w_t = (1.0 + r.iloc[:t + 1]).prod()
    peak_t = max(1.0, (1.0 + r.iloc[:t + 1]).cumprod().max())
    assert np.isclose(df["drawdown"].iloc[t], w_t / peak_t - 1.0), \
        "drawdown uses data after t"
    assert np.allclose(df["vol_22"] ** 2, df["rv_m"], equal_nan=True)
    assert (df["drawdown"] <= 1e-12).all()
    return df


# =============================================================================
# STEP 5 - targets
# =============================================================================

def build_targets(df, log):
    """Targets for the forecast made at the close of t for day t+1.

    L_next  = -r_{t+1}    loss (positive = loss), r = SIMPLE return, eq. (1):
                          VaR / ES are quantiles / tail means of L_next.
    r2_next =  r_{t+1}^2  variance proxy for the volatility models.
    shift(-1) is the ONLY forward shift in this script, and it is used only
    for targets, never for features.
    """
    print("\nStep 5: building targets and dropping incomplete rows")
    df = df.copy()
    df["target_date"] = df["date"].shift(-1)   # the day t+1 being forecast
    df["L_next"] = -df["r"].shift(-1)
    df["r2_next"] = df["r"].shift(-1) ** 2

    feature_cols = ([f"r_lag{k}" for k in range(1, N_LAGS + 1)]
                    + [f"vol_{w}" for w in VOL_WINDOWS]
                    + [f"downvol_{DOWNVOL_WINDOW}", "drawdown",
                       "rv_d", "rv_w", "rv_m"])

    n0 = len(df)
    df = df.dropna(subset=feature_cols)
    log.add("5a drop warm-up rows", n0, len(df),
            f"rolling windows need up to {max(VOL_WINDOWS)} past days")
    n1 = len(df)
    df = df.dropna(subset=["L_next", "r2_next"])
    log.add("5b drop rows without target", n1, len(df),
            "last day has no t+1 return")
    # r_ew is robustness only: NaN there does not remove a row (see step 2).
    return df.reset_index(drop=True)


# =============================================================================
# STEP 6 - chronological split (no scaling here)
# =============================================================================

def assign_split(df):
    """Chronological split on the feature date t. No shuffling.
    Scaling is NOT done here: scalers must be fitted on train only, inside
    the modelling code, to avoid leaking val/test moments into training.

    Note: the target of the last train day (31 Dec 2009) is the return of the
    first validation day. This is inherent to 1-step-ahead forecasting and
    does not leak information: no validation FEATURE is used in training.
    """
    print("\nStep 6: assigning train / val / test split")
    df = df.copy()
    df["split"] = np.select(
        [df["date"] <= TRAIN_END, df["date"] <= VAL_END],
        ["train", "val"], default="test")
    order = {"train": 0, "val": 1, "test": 2}
    assert df["split"].map(order).is_monotonic_increasing, "split not chronological"
    return df


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT_COLUMNS = (["date", "vwretd", "r", "r_log", "r_ew", "n_firms"]
                  + [f"r_lag{k}" for k in range(1, N_LAGS + 1)]
                  + [f"vol_{w}" for w in VOL_WINDOWS]
                  + [f"downvol_{DOWNVOL_WINDOW}", "drawdown",
                     "rv_d", "rv_w", "rv_m"]
                  + ["flag_extreme", "target_date", "L_next", "r2_next",
                     "split"])


def save_outputs(df, log):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = df[OUTPUT_COLUMNS]
    out.to_parquet(OUTPUT_DIR / "clean_data.parquet", index=False)
    out.to_csv(OUTPUT_DIR / "clean_data.csv", index=False)
    log_df = log.to_frame()
    log_df.to_csv(OUTPUT_DIR / "cleaning_log.csv", index=False)
    print(f"\nSaved {OUTPUT_DIR / 'clean_data.parquet'}, clean_data.csv "
          "and cleaning_log.csv")
    print("\nCLEANING LOG")
    print(log_df.to_string(index=False))
    return out


def print_summary(out, meta):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Date range        : {out['date'].min().date()} -> "
          f"{out['date'].max().date()}")
    print(f"Rows (days)       : {len(out):,}")
    print(f"Distinct firms    : {meta['n_distinct_permnos']:,} PERMNOs "
          f"({START_DATE.year}-{END_DATE.year}, no survivorship filter)")
    print("Rows per split    :")
    for name, g in out.groupby("split", sort=False):
        print(f"   {name:<5} {len(g):>6,}  "
              f"({g['date'].min().date()} -> {g['date'].max().date()})")
    print(f"Extreme days kept : {int(out['flag_extreme'].sum())}")
    print(f"Columns           : {list(out.columns)}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    if not SHOW_PLOTS:
        matplotlib.use("Agg")
    log = CleaningLog()

    daily, meta = load_market_daily(log)              # step 1
    daily = check_market_consistency(daily)           # step 1d
    df = clean_returns(daily, log)                    # step 2
    sanity_checks(df, meta["n_distinct_permnos"])     # step 3
    df = build_features(df)                           # step 4
    df = build_targets(df, log)                       # step 5
    df = assign_split(df)                             # step 6

    out = save_outputs(df, log)
    print_summary(out, meta)
    return out


if __name__ == "__main__":
    clean = main()
