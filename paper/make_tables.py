"""
paper/make_tables.py
====================
Builds every table of the paper, and the numbers quoted in its text, from the
outputs of the pipeline (nothing is typed by hand):

    output/cleaning_log.csv, output/consistency_ew_summary.csv,
    output/forecasts/{GJR_parameters,HAR_coefficients,ML_tuning}.csv,
    output/backtests/{coverage,traffic_light,es_z2,summary,dm_fz0,
                      mcs_fz0,mcs_pinball99,verdict}.*

Writes paper/tables/*.tex and paper/tables/numbers.tex (LaTeX macros).
Run from the project folder:  python paper/make_tables.py
"""

from pathlib import Path

import pandas as pd

OUT = Path("output")
BT = OUT / "backtests"
TAB = Path("paper") / "tables"
MODELS = ["HS", "GJR", "HAR", "GBM", "LSTM", "QGBM"]
LABEL = {"HS": "HS", "GJR": "GJR-FHS", "HAR": "HAR-FHS",
         "GBM": "GBM-FHS", "LSTM": "LSTM-FHS", "QGBM": "QGBM"}


def p(x):
    """p-value with 3 decimals, '<0.001' below."""
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def write(name, body):
    (TAB / name).write_text(body, encoding="utf-8")
    print(f"    {TAB / name}")


def tabular(cols, header, rows, mid=None):
    """booktabs tabular; mid = row indices after which to put a midrule."""
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        lines.append(" & ".join(r) + r" \\")
        if mid and i in mid:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def data_tables(macros):
    log = pd.read_csv(OUT / "cleaning_log.csv")
    rows = [[r.step.split(" ", 1)[0], r.step.split(" ", 1)[1],
             f"{r.rows_before:,}", f"{r.rows_after:,}"] for r in log.itertuples()]
    write("cleaning.tex", tabular("llrr", ["Step", "Operation", "Rows before",
                                           "Rows after"], rows))
    c = pd.read_csv(OUT / "consistency_ew_summary.csv").iloc[0]
    macros.update({
        "RawRows": f"{log.rows_before.iloc[0]:,}",
        "CleanRows": f"{log.rows_after.iloc[-1]:,}",
        "EwCorr": f"{c['corr']:.5f}",
        "EwMedDiff": f"{c['median_abs_diff'] * 1e4:.2f}",
        "EwMeanDiff": f"{c['mean_abs_diff'] * 1e4:.2f}",
        "EwMaxDiff": f"{c['max_abs_diff'] * 1e4:.1f}",
        "EwShareTen": f"{c['share_abs_diff_below_10bp'] * 100:.1f}",
        "EwShareOne": f"{c['share_abs_diff_below_1bp'] * 100:.1f}",
        "EwStocks": f"{c['mean_stocks_per_day']:,.0f}",
    })


def model_tables(macros):
    g = pd.read_csv(OUT / "forecasts" / "GJR_parameters.csv").iloc[-1]
    h = pd.read_csv(OUT / "forecasts" / "HAR_coefficients.csv")
    macros.update({
        "GjrAlpha": f"{g['alpha']:.3f}", "GjrGamma": f"{g['gamma']:.3f}",
        "GjrBeta": f"{g['beta']:.3f}", "GjrNu": f"{g['nu']:.2f}",
        "GjrPers": f"{g['persistence']:.3f}",
        "HarBdFirst": f"{h['b_d'].iloc[0]:.3f}",
        "HarBdLast": f"{h['b_d'].iloc[-1]:.3f}",
        "HarBwLast": f"{h['b_w'].iloc[-1]:.3f}",
        "HarBmLast": f"{h['b_m'].iloc[-1]:.3f}",
    })
    t = pd.read_csv(OUT / "forecasts" / "ML_tuning.csv")
    rows = []
    for m, keys in [("GBM", ["max_depth", "eta"]), ("LSTM", ["hidden"]),
                    ("QGBM", ["max_depth", "min_child_weight"])]:
        s = t[t["model"] == m].reset_index(drop=True)
        best = s["val_loss"].idxmin()
        for i, r in s.iterrows():
            cand = ", ".join(f"{k.replace('_', ' ')} = {r[k]:g}" for k in keys)
            loss = f"{r['val_loss']:.4f}"
            rows.append([LABEL[m] if i == 0 else "", cand,
                         r"\textbf{" + loss + "}" if i == best else loss])
    ends = [i - 1 for i in (6, 9)]
    write("tuning.tex", tabular("llr", ["Model", "Candidate",
                                        "Validation loss 2010--2017"], rows,
                                mid=ends))


def coverage_tables(macros):
    cov = pd.read_csv(BT / "coverage.csv")
    tl = pd.read_csv(BT / "traffic_light.csv").set_index("model")
    rows = []
    for m in MODELS:
        a = cov[(cov.model == m) & (cov.level == "VaR_99")].iloc[0]
        b = cov[(cov.model == m) & (cov.level == "VaR_975")].iloc[0]
        rows.append([LABEL[m], f"{a.breaches:d}", p(a.p_uc), p(a.p_ind),
                     p(a.p_cc), f"{b.breaches:d}", p(b.p_uc), p(b.p_cc),
                     f"{tl.loc[m, 'share_green'] * 100:.0f}",
                     f"{tl.loc[m, 'share_red'] * 100:.0f}",
                     f"{tl.loc[m, 'max_breaches_250d']:d}"])
        macros[f"Br{m}"] = f"{a.breaches:d}"
        macros[f"BrS{m}"] = f"{b.breaches:d}"
    a = cov[cov.level == "VaR_99"].iloc[0]
    b = cov[cov.level == "VaR_975"].iloc[0]
    macros.update({"Tdays": f"{a['T']:,}", "ExpNN": f"{a.expected:.1f}",
                   "ExpSN": f"{b.expected:.1f}"})
    write("coverage.tex", tabular(
        "l rrrr rrr rrr",
        ["", r"$N_{99}$", "$p_{uc}$", "$p_{ind}$", "$p_{cc}$",
         r"$N_{97.5}$", "$p_{uc}$", "$p_{cc}$", r"green \%", r"red \%",
         "max"], rows, mid=[2]))


def es_loss_tables(macros):
    z = pd.read_csv(BT / "es_z2.csv").set_index("model")
    s = pd.read_csv(BT / "summary.csv").set_index("model")
    mf = pd.read_csv(BT / "mcs_fz0.csv").set_index("model")
    mp = pd.read_csv(BT / "mcs_pinball99.csv").set_index("model")
    rows = []
    for m in MODELS:
        rows.append([LABEL[m], f"{z.loc[m, 'Z2']:.3f}",
                     f"{z.loc[m, 'crit_5pct_sim']:.3f}", p(z.loc[m, 'p_value']),
                     f"{z.loc[m, 'mean_loss_on_breach'] * 100:.2f}",
                     f"{z.loc[m, 'mean_ES_on_breach'] * 100:.2f}",
                     f"{mf.loc[m, 'mean_loss']:.4f}", p(mf.loc[m, 'mcs_pvalue']),
                     f"{mp.loc[m, 'mean_loss'] * 1e4:.3f}",
                     p(mp.loc[m, 'mcs_pvalue']),
                     f"{int(s.loc[m, 'tests_passed'])}/3"])
        macros[f"Ztwo{m}"] = f"{z.loc[m, 'Z2']:.3f}"
        macros[f"Fz{m}"] = f"{mf.loc[m, 'mean_loss']:.4f}"
    write("es_losses.tex", tabular(
        "l rrr rr rr rr c",
        ["", "$Z_2$", "5\\% crit.", "$p$", r"$\bar L$ breach", r"$\bar{ES}$ breach",
         "FZ0", "MCS $p$", r"pinball$\times 10^4$", "MCS $p$", "passed"],
        rows, mid=[2]))
    inm = [m for m in MODELS if mf.loc[m, "mcs_pvalue"] >= 0.10]
    macros["McsFz"] = ", ".join(LABEL[m] for m in inm)
    inp = [m for m in MODELS if mp.loc[m, "mcs_pvalue"] >= 0.10]
    macros["McsPin"] = ", ".join(LABEL[m] for m in inp)


def dm_table(macros):
    d = pd.read_csv(BT / "dm_fz0.csv", index_col=0)
    rows = [[LABEL[a]] + ["--" if a == b else f"{d.loc[a, b]:.2f}" for b in MODELS]
            for a in MODELS]
    write("dm_fz0.tex", tabular("l" + "r" * len(MODELS),
                                [""] + [LABEL[m] for m in MODELS], rows))
    # DM statistics quoted in the text (same test as backtesting.dm_test).
    from scipy import stats
    pin = pd.read_csv(BT / "dm_pinball99.csv", index_col=0)
    for name, tab in [("Fz", d), ("Pin", pin)]:
        for a, b in [("GBM", "GJR"), ("GBM", "LSTM"), ("HS", "GJR"),
                     ("GBM", "HS"), ("GBM", "HAR")]:
            s = tab.loc[a, b]
            macros[f"Dm{name}{a}{b}"] = f"{s:.2f}"
            macros[f"DmP{name}{a}{b}"] = p(2 * stats.norm.sf(abs(s)))
    cov = pd.read_csv(BT / "coverage.csv")
    for m in MODELS:
        a = cov[(cov.model == m) & (cov.level == "VaR_99")].iloc[0]
        macros[f"Pind{m}"] = p(a.p_ind)
        macros[f"Pcc{m}"] = p(a.p_cc)
        macros[f"Puc{m}"] = p(a.p_uc)
    tl = pd.read_csv(BT / "traffic_light.csv").set_index("model")
    for m in MODELS:
        macros[f"Red{m}"] = f"{tl.loc[m, 'share_red'] * 100:.0f}"
        macros[f"Green{m}"] = f"{tl.loc[m, 'share_green'] * 100:.0f}"
        macros[f"Max{m}"] = f"{tl.loc[m, 'max_breaches_250d']:d}"
        macros[f"Mult{m}"] = f"{tl.loc[m, 'mean_multiplier']:.2f}"
    z = pd.read_csv(BT / "es_z2.csv").set_index("model")
    for m in MODELS:
        macros[f"Pz{m}"] = p(z.loc[m, "p_value"])
    mf = pd.read_csv(BT / "mcs_fz0.csv").set_index("model")
    macros["McsPHS"] = p(mf.loc["HS", "mcs_pvalue"])


def verdict(macros):
    lines = (BT / "verdict.txt").read_text(encoding="utf-8").strip().splitlines()
    esc = [l.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")
           for l in lines]
    write("verdict.tex", "\\begin{itemize}\n" + "\n".join(
        r"\item " + l for l in esc) + "\n\\end{itemize}\n")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    macros = {}
    data_tables(macros)
    model_tables(macros)
    coverage_tables(macros)
    es_loss_tables(macros)
    dm_table(macros)
    verdict(macros)
    write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n"
                                 for k, v in macros.items()))


if __name__ == "__main__":
    main()
