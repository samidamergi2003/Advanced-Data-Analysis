"""
risk_common.py
==============
Shared pieces for every VaR / ES model of the project (traditional and ML):

    - constants (confidence levels, FHS window, dates, refit frequency)
    - loading the clean data produced by data_preparation.ipynb
    - the empirical quantile / ES rule (used by HS and by FHS)
    - the COMMON FHS TAIL STEP (Project explainer, Sec. 4.4): every volatility
      model (GJR, HAR, GBM, LSTM) turns its sigma forecast into VaR / ES with
      exactly the same function, the same window W and on the same days
    - building, checking and saving a forecast table

TIMING CONVENTION (used everywhere)
    Row i of the clean data is the forecast ORIGIN t_i (close of day t_i).
    A model's forecasts on row i (sigma[i], mu[i], VaR, ES) are for the next
    trading day target_date[i] = t_{i+1}, and use data up to t_i only.
    L_next[i] = -r_{t_{i+1}} is the realised loss they are judged against.

    The realised standardized residual of the forecast made at origin i is
        z[i] = (r_{t_{i+1}} - mu[i]) / sigma[i] = (-L_next[i] - mu[i]) / sigma[i]
    and is only KNOWN at t_{i+1}. At origin j the FHS step may therefore use
    z[j-W], ..., z[j-1] (targets up to t_j), never z[j].
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


# =============================================================================
# CONSTANTS
# =============================================================================

CLEAN_PATH = Path("output") / "clean_data.parquet"
FORECAST_DIR = Path("output") / "forecasts"
FIG_DIR = Path("output") / "figures"

ALPHA_VAR = 0.99                 # VaR 99%  (Kupiec, Christoffersen, traffic light)
ALPHA_ES = 0.975                 # ES 97.5% (Acerbi-Szekely, FZ0)
ALPHAS = {"99": 0.99, "975": 0.975}   # VaR and ES are produced at both levels

W_TAIL = 1_000                   # FHS residual window = HS loss window (Sec. 4.1, 4.4)

# Rolling one-step forecasts start on the first validation day, so that the
# FHS window can be filled with W out-of-sample residuals before the test.
VAL_START = pd.Timestamp("2010-01-01")
# The backtest is run on TARGET days >= this date (same days for all models).
EVAL_START = pd.Timestamp("2018-01-02")

REFIT_EVERY = 22                 # econometric models re-estimated every 22 days
ESTIMATION_WINDOW = None         # None = expanding window from 1990; or an int


# =============================================================================
# DATA
# =============================================================================

def load_clean():
    """Clean data from data_preparation.ipynb, sorted by origin date."""
    df = pd.read_parquet(CLEAN_PATH)
    needed = {"date", "target_date", "r", "L_next", "r2_next",
              "rv_d", "rv_w", "rv_m", "split"}
    missing = needed - set(df.columns)
    assert not missing, (f"clean data lacks {missing}: re-run "
                         "data_preparation.ipynb")
    df = df.sort_values("date").reset_index(drop=True)
    assert df["date"].is_unique and df["target_date"].notna().all()
    assert (df["target_date"] > df["date"]).all()
    return df


def first_origin(df):
    """Index of the first forecast origin (first validation day)."""
    return int(np.argmax(df["date"].values >= VAL_START.to_datetime64()))


def refit_points(j0, n, every=REFIT_EVERY):
    """Origins at which a model is re-estimated, and the block of origins
    [j, end) that uses each estimate."""
    starts = list(range(j0, n, every))
    return [(j, min(j + every, n)) for j in starts]


def estimation_start(j):
    """First row of the estimation sample for a refit at origin j."""
    return 0 if ESTIMATION_WINDOW is None else max(0, j + 1 - ESTIMATION_WINDOW)


# =============================================================================
# EMPIRICAL VaR / ES RULE (shared by HS and FHS)
# =============================================================================

def empirical_var_es(samples, alpha):
    """Row-wise empirical VaR and ES of a 2-D array of LOSSES (one row per
    origin, W columns).

    VaR = inf{ l : F_hat(l) >= alpha } (eq. 2 applied to the empirical cdf),
          i.e. numpy's 'inverted_cdf' quantile;
    ES  = mean of the losses >= VaR (eq. 14 / eq. 23).
    """
    samples = np.asarray(samples, dtype=float)
    var = np.quantile(samples, alpha, axis=1, method="inverted_cdf")
    tail = samples >= var[:, None]
    es = np.where(tail, samples, 0.0).sum(axis=1) / tail.sum(axis=1)
    return var, es


def realised_residuals(df, sigma, mu):
    """z[i] = (r_{t+1} - mu[i]) / sigma[i]: standardized out-of-sample residual
    of the forecast made at origin i (known only at t_{i+1})."""
    return (-df["L_next"].values - mu) / sigma


def fhs_var_es(sigma, mu, z, j0, w=W_TAIL):
    """COMMON FHS TAIL STEP (Sec. 4.4, eq. 23), identical for every model.

    sigma, mu : forecasts made at each origin (NaN before j0)
    z         : realised out-of-sample residuals (realised_residuals)
    j0        : first origin with a forecast

    At origin j it uses the last w residuals already realised,
    z[j-w], ..., z[j-1], so VaR / ES exist from origin j0 + w onward:
        VaR_j = -mu_j + sigma_j * Q_alpha(-z),  ES_j = -mu_j + sigma_j * ES_alpha(-z)
    """
    n = len(sigma)
    out = {f"{k}_{tag}": np.full(n, np.nan)
           for tag in ALPHAS for k in ("VaR", "ES")}
    js = np.arange(j0 + w, n)
    if len(js) == 0:
        return out
    windows = sliding_window_view(-z, w)[js - w]       # rows: -z[j-w : j]
    assert np.isfinite(windows).all(), "FHS window contains a missing residual"
    for tag, a in ALPHAS.items():
        q, es = empirical_var_es(windows, a)
        out[f"VaR_{tag}"][js] = -mu[js] + sigma[js] * q
        out[f"ES_{tag}"][js] = -mu[js] + sigma[js] * es
    return out


# =============================================================================
# FORECAST TABLE
# =============================================================================

def forecast_table(df, j0, var_es, sigma=None, mu=None, z=None):
    """One row per origin from j0 on: what was forecast and what happened."""
    n = len(df)
    nan = np.full(n, np.nan)
    tab = pd.DataFrame({
        "date": df["date"], "target_date": df["target_date"],
        "L_next": df["L_next"],
        "sigma": nan if sigma is None else sigma,
        "mu": nan if mu is None else mu,
        "z": nan if z is None else z,
    })
    for k, v in var_es.items():
        tab[k] = v
    tab["eval"] = tab["target_date"] >= EVAL_START
    tab = tab.iloc[j0:].reset_index(drop=True)

    ev = tab[tab["eval"]]
    cols = list(var_es)
    assert ev[cols].notna().all().all(), "missing VaR / ES on a backtest day"
    # ES >= VaR at each level the model produces (direct quantile models do
    # not produce ES_99, which the backtests do not use).
    for tag in ALPHAS:
        if f"ES_{tag}" in tab and f"VaR_{tag}" in tab:
            assert (ev[f"ES_{tag}"] >= ev[f"VaR_{tag}"] - 1e-12).all()
    return tab


def save_forecasts(tab, name):
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(FORECAST_DIR / f"{name}.parquet", index=False)
    tab.to_csv(FORECAST_DIR / f"{name}.csv", index=False)
    print(f"    saved {FORECAST_DIR / name}.parquet / .csv")


def quick_summary(tabs):
    """Breach counts on the backtest days: a SANITY CHECK only. The formal
    tests (Kupiec, Christoffersen, traffic light, Z2, DM, MCS) are in the
    backtesting module."""
    rows = []
    for name, tab in tabs.items():
        ev = tab[tab["eval"]]
        n = len(ev)
        b99 = int((ev["L_next"] > ev["VaR_99"]).sum())
        b975 = int((ev["L_next"] > ev["VaR_975"]).sum())
        rows.append({"model": name, "days": n,
                     "breaches_VaR99": b99, "expected_99": round(0.01 * n, 1),
                     "breaches_VaR975": b975,
                     "expected_975": round(0.025 * n, 1),
                     "mean_VaR99": ev["VaR_99"].mean(),
                     "mean_ES975": ev["ES_975"].mean(),
                     "first_target": ev["target_date"].min().date(),
                     "last_target": ev["target_date"].max().date()})
    return pd.DataFrame(rows)
