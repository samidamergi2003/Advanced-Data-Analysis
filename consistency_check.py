"""
consistency_check.py
====================
Consistency check of the explainer v4, Sec. 3.5 step 4: rebuild the market
return from the stock file and compare it with the CRSP index return.

What the raw file allows
    The WRDS extract (DataBaseAI.csv) has PERMNO, date, RET, SHROUT, BID,
    ASK, vwretd, ewretd, but NO PRC and NO DLRET. Hence:
    - the VALUE-weighted rebuild of eqs. (6)-(7) is not possible: the
      weights need MC_{t-1} = |PRC_{t-1}| x SHROUT_{t-1};
    - delisting returns (eq. 9) cannot be added.
    The EQUAL-weighted return needs no price: r_ew_hat_t = mean_i RET_{i,t}
    over the stocks with a valid return on day t. It is compared with
    ewretd, which the same CRSP file reports. Reported: correlation, mean
    absolute difference, and the largest gaps.

Expected differences (not errors): CRSP builds ewretd on its own index
universe (and includes delisting returns), while the extract may hold other
securities; so the two series should be very close but not identical.

Reads: DataBaseAI.csv (chunks; several minutes), output/clean_data.parquet
Writes: output/consistency_ew.csv (daily series), output/consistency_ew_summary.csv
Run it after data_preparation.py; no other script depends on it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import data_preparation as dp


OUT_DIR = Path("output")
USECOLS = ["PERMNO", "date", "RET", "ewretd"]
N_GAPS = 10


# =============================================================================
# EQUAL-WEIGHTED REBUILD AND COMPARISON
# =============================================================================

def rebuild_ew(path=dp.RAW_PATH):
    """Daily mean of the valid stock returns, and CRSP ewretd, per date."""
    parts = []
    reader = pd.read_csv(path, usecols=USECOLS, dtype=str,
                         chunksize=dp.CHUNKSIZE)
    for i, chunk in enumerate(reader, start=1):
        dates = pd.to_datetime(chunk["date"], format=dp.DATE_FORMAT,
                               errors="coerce")
        keep = dates.between(dp.START_DATE, dp.END_DATE)
        ret = dp._to_return(chunk.loc[keep, "RET"])       # letters, codes -> NaN
        ret = ret.where(ret >= -1)                         # impossible -> NaN
        tmp = pd.DataFrame({"date": dates[keep].values, "ret": ret.values,
                            "ew": dp._to_return(chunk.loc[keep, "ewretd"]).values})
        parts.append(tmp.groupby("date").agg(
            ret_sum=("ret", "sum"), n=("ret", "count"), ew=("ew", "first")))
        if i % 10 == 0:
            print(f"    chunk {i:>4} read")
    daily = pd.concat(parts).groupby(level=0).agg(
        ret_sum=("ret_sum", "sum"), n=("n", "sum"), ewretd=("ew", "first"))
    daily["ew_rebuilt"] = daily["ret_sum"] / daily["n"]
    return daily[["ewretd", "ew_rebuilt", "n"]]


def main():
    print(f"Consistency check: rebuilding the equal-weighted return from "
          f"{dp.RAW_PATH} (this takes several minutes)...")
    daily = rebuild_ew()
    # Same days as the clean sample used by every model.
    clean = pd.read_parquet(OUT_DIR / "clean_data.parquet")
    daily = daily.loc[daily.index.isin(clean["date"])].dropna()
    diff = daily["ew_rebuilt"] - daily["ewretd"]
    daily["diff"] = diff

    summary = pd.DataFrame([{
        "days": len(daily),
        "corr": daily["ew_rebuilt"].corr(daily["ewretd"]),
        "mean_abs_diff": diff.abs().mean(),
        "median_abs_diff": diff.abs().median(),
        "max_abs_diff": diff.abs().max(),
        "share_abs_diff_below_1bp": (diff.abs() < 1e-4).mean(),
        "share_abs_diff_below_10bp": (diff.abs() < 1e-3).mean(),
        "mean_stocks_per_day": daily["n"].mean(),
        "vw_check": "not possible: no PRC (market caps) and no DLRET in the extract",
    }])
    gaps = daily.reindex(diff.abs().sort_values(ascending=False).index[:N_GAPS])

    with pd.option_context("display.width", 160,
                           "display.float_format", "{:.6f}".format):
        print("\nEQUAL-WEIGHTED REBUILD vs ewretd")
        print(summary.T.to_string(header=False))
        print(f"\n{N_GAPS} largest gaps")
        print(gaps.to_string())

    daily.to_csv(OUT_DIR / "consistency_ew.csv")
    summary.to_csv(OUT_DIR / "consistency_ew_summary.csv", index=False)
    print(f"\nSaved {OUT_DIR / 'consistency_ew.csv'} and "
          f"{OUT_DIR / 'consistency_ew_summary.csv'}")
    return summary, gaps


if __name__ == "__main__":
    summary, gaps = main()
