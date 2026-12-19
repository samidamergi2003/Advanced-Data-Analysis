"""
backtesting.py
==============
Backtests and forecast comparison of the six models of the explainer v4
(Sec. 1.4 and 6): HS, GJR-GARCH-t -> FHS, HAR -> FHS (traditional) against
GBM vol -> FHS, LSTM vol -> FHS, quantile GBM (ML), on the same test days:
target days 2 January 2018 -> 31 December 2024 (T = 1,761).

    6.1 hit sequence           I_{t+1} = 1{L_{t+1} > VaR_{t+1|t}}
    6.2 Kupiec (POF)           right NUMBER of VaR_99 breaches?        chi2(1)
    6.3 Christoffersen         breaches INDEPENDENT? (and LR_cc)       chi2(1), chi2(2)
    6.4 Basel traffic light    zone of the breaches in each 250-day window
    6.5 Acerbi-Szekely Z2      is ES_97.5 large enough? (Monte Carlo p-value)
    6.6 Diebold-Mariano        is model A's loss lower than model B's? (FZ0, pinball)
    6.7 Model Confidence Set   which models form the set of best models? (FZ0)

Losses used to rank models
    - FZ0 (eq. 26) for VaR_97.5 and ES_97.5 jointly: the main ranking loss;
    - pinball (eq. 25) for VaR_99 alone: secondary ranking.

Decision tests (summary table of Sec. 7): Kupiec (LR_uc > 3.84),
Christoffersen (LR_cc > 5.99), Acerbi-Szekely Z2 (one-sided, 5%), traffic
light (green <= 4, red >= 10), DM (|DM| > 1.96), MCS (models surviving at
90%). The verdict follows the rule of Sec. 1.6.

Inputs: output/forecasts/{HS,GJR,HAR,GBM,LSTM,QGBM}.parquet
Outputs (output/backtests/): summary.csv, coverage.csv, traffic_light.csv,
es_z2.csv, losses.csv, dm_fz0.csv, dm_pinball99.csv, mcs_fz0.csv,
mcs_pinball99.csv, verdict.txt, figures traffic_light.png and
cumulative_fz0.png.

Libraries: numpy, pandas, scipy, matplotlib.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.special import xlogy

import risk_common as rc


SHOW_PLOTS = False
SEED = 42
OUT_DIR = Path("output") / "backtests"

MODELS = {"HS": "traditional", "GJR": "traditional", "HAR": "traditional",
          "GBM": "ML", "LSTM": "ML", "QGBM": "ML"}
# How each model's predictive distribution is simulated for the Z2 p-value.
FHS_MODELS = ["GJR", "HAR", "GBM", "LSTM"]
QUANTILE_MODELS = ["QGBM"]

SIG = 0.05                  # size of the coverage / ES tests
MCS_ALPHA = 0.10            # MCS confidence level 1 - alpha = 90% (Sec. 6.7)
N_SIM = 10_000              # Monte Carlo draws for the Z2 p-value
N_BOOT = 10_000             # bootstrap draws for the MCS
BLOCK = 10                  # block length of the MCS moving-block bootstrap
TL_WINDOW = 250             # Basel traffic-light window (days)
A_ES = 1 - rc.ALPHA_ES      # tail probability of ES_97.5 (0.025)

C_MODELS = {"HS": "#9aa5b1", "GJR": "#e0802b", "HAR": "#c0392b",
            "GBM": "#257de0", "LSTM": "#3a9e5f", "QGBM": "#8e44ad"}
C_REF = "#666666"


# =============================================================================
# DATA
# =============================================================================

def load_tables():
    """Full forecast tables (from the first origin) and their test rows.
    Checks that every model is judged on exactly the same days."""
    full = {m: pd.read_parquet(rc.FORECAST_DIR / f"{m}.parquet") for m in MODELS}
    ev = {m: t[t["eval"]].reset_index(drop=True) for m, t in full.items()}
    days = ev["HS"]["target_date"]
    for m, t in ev.items():
        assert t["target_date"].equals(days), f"{m}: different test days"
        assert t[["VaR_99", "VaR_975", "ES_975"]].notna().all().all()
        assert (t["ES_975"] > 0).all(), f"{m}: ES_975 must be > 0 for FZ0"
    print(f"Test days: {days.iloc[0].date()} -> {days.iloc[-1].date()} "
          f"(T = {len(days):,}); models: {', '.join(MODELS)}")
    return full, ev


# =============================================================================
# 6.1 - 6.3 COVERAGE: HIT SEQUENCE, KUPIEC, CHRISTOFFERSEN
# =============================================================================

def hits(ev, tag):
    """Hit sequence of eq. (36): 1 if the loss exceeds the VaR."""
    return (ev["L_next"] > ev[f"VaR_{tag}"]).astype(int).values


def kupiec(I, p):
    """LR_uc of eq. (37): H0 E[I] = p. xlogy gives 0 ln 0 = 0 (N = 0 case)."""
    T, N = len(I), int(I.sum())
    pi = N / T
    ll0 = xlogy(T - N, 1 - p) + xlogy(N, p)
    ll1 = xlogy(T - N, 1 - pi) + xlogy(N, pi)
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1)


def christoffersen(I):
    """LR_ind of eqs. (38)-(39): first-order Markov alternative.
    pi_01 = P(hit today | no hit yesterday), pi_11 = P(hit | hit)."""
    a, b = I[:-1], I[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
           + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = -2 * (ll0 - ll1)
    return lr, stats.chi2.sf(lr, 1), n11, pi01, pi11


def coverage_tests(ev):
    """Kupiec and Christoffersen for VaR_99 (the Basel level) and VaR_97.5."""
    rows = []
    for m, t in ev.items():
        for tag, a in rc.ALPHAS.items():
            I = hits(t, tag)
            p = 1 - a
            lr_uc, p_uc = kupiec(I, p)
            lr_ind, p_ind, n11, pi01, pi11 = christoffersen(I)
            lr_cc = lr_uc + lr_ind
            rows.append({"model": m, "level": f"VaR_{tag}", "T": len(I),
                         "breaches": int(I.sum()), "expected": p * len(I),
                         "rate": I.mean(), "LR_uc": lr_uc, "p_uc": p_uc,
                         "LR_ind": lr_ind, "p_ind": p_ind,
                         "consecutive": n11, "pi01": pi01, "pi11": pi11,
                         "LR_cc": lr_cc, "p_cc": stats.chi2.sf(lr_cc, 2)})
    return pd.DataFrame(rows)


# =============================================================================
# 6.4 BASEL TRAFFIC LIGHT
# =============================================================================

PLUS_FACTOR = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


def zone(n):
    """Green 0-4, yellow 5-9, red >= 10 breaches in 250 days (Sec. 6.4)."""
    return np.where(n <= 4, "green", np.where(n <= 9, "yellow", "red"))


def multiplier(n):
    """Capital multiplier 3 + k, with the plus factor k of the table."""
    k = np.array([0.0 if x <= 4 else PLUS_FACTOR.get(int(x), 1.0) for x in n])
    return 3.0 + k


def rolling_breaches(I, w=TL_WINDOW):
    """Breaches in each window of the last w days (one value per day >= w)."""
    return sliding_window_view(I, w).sum(axis=1)


def traffic_light(ev):
    # The zone boundaries are the Binomial(250, 0.01) cumulative
    # probabilities of the table: P(N <= 4) < 95% <= P(N <= 5), and
    # P(N <= 9) < 99.99% <= P(N <= 10).
    cdf = stats.binom.cdf(np.arange(12), TL_WINDOW, 0.01)
    assert cdf[4] < 0.95 <= cdf[5] and cdf[9] < 0.9999 <= cdf[10]
    rows, counts = [], {}
    for m, t in ev.items():
        n = rolling_breaches(hits(t, "99"))
        counts[m] = n
        z = zone(n)
        rows.append({"model": m, "windows": len(n),
                     "share_green": np.mean(z == "green"),
                     "share_yellow": np.mean(z == "yellow"),
                     "share_red": np.mean(z == "red"),
                     "max_breaches_250d": int(n.max()),
                     "mean_multiplier": multiplier(n).mean(),
                     "zone_last_250d": str(z[-1]),
                     "breaches_last_250d": int(n[-1])})
    return pd.DataFrame(rows), counts


# =============================================================================
# 6.5 ACERBI-SZEKELY Z2 (MONTE CARLO P-VALUE)
# =============================================================================

def z2_stat(L, var975, es975):
    """Z2 of eq. (41): 1 - sum(L I / ES) / (T (1 - alpha)). Works row-wise on
    an (n_sim, T) array of losses as well as on the realised (T,) losses."""
    I = L > var975
    return 1.0 - np.sum(L * I / es975, axis=-1) / (L.shape[-1] * A_ES)


def predictive_sampler(m, full, ev, df):
    """Function rng, n -> (n, T) losses drawn from model m's OWN predictive
    distribution on each test day (H0: the model is correct):
      - HS: the W past losses of its window (L_{t-W+1}, ..., L_t);
      - FHS models: -mu_t + sigma_t * (-z) with -z drawn from the W past
        realised residuals the FHS step used at that origin;
      - quantile models (only quantiles are forecast): a breach of VaR_97.5
        with probability 2.5%, and then a loss VaR_97.5 + Exp(ES - VaR),
        the tail that matches both forecasts exactly."""
    t = ev[m]
    T = len(t)
    if m == "HS":
        loss = -df["r"].values
        pos = df.index[df["date"].isin(t["date"])].values
        assert len(pos) == T
        win = sliding_window_view(loss, rc.W_TAIL)[pos - rc.W_TAIL + 1]
        shift, scale = np.zeros(T), np.ones(T)
    elif m in FHS_MODELS:
        tab = full[m]
        pos = tab.index[tab["eval"]].values
        win = sliding_window_view(-tab["z"].values, rc.W_TAIL)[pos - rc.W_TAIL]
        shift, scale = -t["mu"].values, t["sigma"].values
    else:
        v = t["VaR_975"].values
        excess = t["ES_975"].values - v

        def draw_q(rng, n):
            breach = rng.random((n, T)) < A_ES
            tail = v + rng.exponential(1.0, (n, T)) * excess
            # Non-breach days only need a loss below VaR (they add 0 to Z2).
            return np.where(breach, tail, v - 1.0)
        return draw_q
    assert np.isfinite(win).all()

    def draw(rng, n):
        idx = rng.integers(0, rc.W_TAIL, (n, T))
        return shift + scale * np.take_along_axis(win, idx.T, axis=1).T
    return draw


def es_backtest(full, ev, df, n_sim=N_SIM, chunk=1000):
    """Observed Z2 and its one-sided Monte Carlo p-value P(Z2_sim <= Z2)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for m, t in ev.items():
        L, v, e = t["L_next"].values, t["VaR_975"].values, t["ES_975"].values
        z_obs = float(z2_stat(L, v, e))
        draw = predictive_sampler(m, full, ev, df)
        sims = np.concatenate([z2_stat(draw(rng, chunk), v, e)
                               for _ in range(n_sim // chunk)])
        I = L > v
        rows.append({"model": m, "breaches_975": int(I.sum()),
                     "mean_loss_on_breach": L[I].mean(),
                     "mean_ES_on_breach": e[I].mean(),
                     "Z2": z_obs, "p_value": np.mean(sims <= z_obs),
                     "crit_5pct_sim": np.quantile(sims, 0.05)})
    return pd.DataFrame(rows)


# =============================================================================
# LOSS FUNCTIONS (eq. 25 and eq. 26)
# =============================================================================

def pinball_loss(L, q, alpha=rc.ALPHA_VAR):
    """Pinball loss of eq. (25) of a VaR forecast q, one value per day."""
    return (L - q) * (alpha - (L < q))


def fz0_loss(L, var, es, a=A_ES):
    """FZ0 loss of eq. (26), written in returns: r = -L, v = -VaR, e = -ES
    (both negative). Strictly consistent for the pair (VaR, ES) at level
    1 - a; lower is better."""
    r, v, e = -L, -var, -es
    return -(1.0 / (a * e)) * (r <= v) * (v - r) + v / e + np.log(-e) - 1.0


def loss_table(ev):
    """Per-day losses of every model (rows = test days)."""
    fz0 = pd.DataFrame({m: fz0_loss(t["L_next"].values, t["VaR_975"].values,
                                    t["ES_975"].values) for m, t in ev.items()})
    pin = pd.DataFrame({m: pinball_loss(t["L_next"].values, t["VaR_99"].values)
                        for m, t in ev.items()})
    return fz0, pin


# =============================================================================
# 6.6 DIEBOLD-MARIANO
# =============================================================================

def newey_west_var(d, lags):
    """Long-run variance Omega of eq. (43), Bartlett weights."""
    d = d - d.mean()
    T = len(d)
    omega = d @ d / T
    for k in range(1, lags + 1):
        omega += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / T
    return omega


def nw_lags(T):
    """Rule of thumb K = floor(4 (T/100)^(2/9)) (Newey-West 1994)."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def dm_test(la, lb, lags=None):
    """DM of eq. (42) for d_t = l^A_t - l^B_t. DM < -1.96: A significantly
    better than B (5%, two-sided)."""
    d = np.asarray(la) - np.asarray(lb)
    T = len(d)
    lags = nw_lags(T) if lags is None else lags
    stat = d.mean() / np.sqrt(newey_west_var(d, lags) / T)
    return stat, 2 * stats.norm.sf(abs(stat))


def dm_matrix(losses):
    """DM statistic of row model vs column model (negative = row better)."""
    names = list(losses.columns)
    S = pd.DataFrame(np.nan, index=names, columns=names)
    P = S.copy()
    for a in names:
        for b in names:
            if a != b:
                S.loc[a, b], P.loc[a, b] = dm_test(losses[a].values,
                                                   losses[b].values)
    return S, P


# =============================================================================
# 6.7 MODEL CONFIDENCE SET (Hansen, Lunde & Nason 2011), T_R statistic
# =============================================================================

def block_bootstrap_means(L, n_boot=N_BOOT, block=BLOCK, seed=SEED, chunk=500):
    """Means of each model's loss over moving-block bootstrap samples
    (blocks of consecutive days keep the serial dependence of the losses)."""
    rng = np.random.default_rng(seed)
    T = L.shape[0]
    n_blocks = int(np.ceil(T / block))
    out = []
    for k in range(0, n_boot, chunk):
        b = min(chunk, n_boot - k)
        starts = rng.integers(0, T - block + 1, (b, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)).reshape(b, -1)[:, :T]
        out.append(L[idx].mean(axis=1))
    return np.concatenate(out)


def mcs(losses, alpha=MCS_ALPHA):
    """Sequential elimination with the range statistic T_R of eq. (44).
    Each step: t_ij = dbar_ij / sqrt(Var(dbar_ij)) (bootstrap variance),
    T_R = max |t_ij|, p-value from the bootstrap distribution of
    max |dbar*_ij - dbar_ij| / sqrt(Var). The eliminated model is the one
    with the largest max_j t_ij (worst). The MCS p-value of a model is the
    running maximum of the step p-values (HLN 2011); the 90% MCS keeps the
    models with MCS p-value >= alpha."""
    names = list(losses.columns)
    L = losses.values
    mean = L.mean(axis=0)
    boot = block_bootstrap_means(L)
    alive = list(range(len(names)))
    pvals, order, running = {}, [], 0.0
    while len(alive) > 1:
        d = mean[alive][:, None] - mean[alive][None, :]
        db = boot[:, alive][:, :, None] - boot[:, alive][:, None, :]
        var = np.mean((db - d) ** 2, axis=0)
        np.fill_diagonal(var, 1.0)
        t = d / np.sqrt(var)
        t_r = np.abs(t).max()
        t_boot = (np.abs(db - d) / np.sqrt(var)).reshape(len(boot), -1).max(axis=1)
        running = max(running, float(np.mean(t_boot >= t_r)))
        worst = alive[int(np.argmax(t.max(axis=1)))]
        pvals[names[worst]] = running
        order.append(names[worst])
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    order.append(names[alive[0]])
    res = pd.DataFrame({"model": names, "mean_loss": mean,
                        "mcs_pvalue": [pvals[n] for n in names]})
    res["in_MCS_90"] = res["mcs_pvalue"] >= alpha
    res["elimination_rank"] = [order.index(n) + 1 for n in names]
    return res.sort_values("mean_loss").reset_index(drop=True)


# =============================================================================
# SUMMARY AND VERDICT (Sec. 1.6)
# =============================================================================

def summary_table(cov, tl, z2, fz0, pin, mcs_fz0, mcs_pin):
    c99 = cov[cov["level"] == "VaR_99"].set_index("model")
    s = pd.DataFrame(index=list(MODELS))
    s["family"] = pd.Series(MODELS)
    s["breaches_99"] = c99["breaches"]
    s["kupiec_p"] = c99["p_uc"]
    s["ind_p"] = c99["p_ind"]
    s["cc_p"] = c99["p_cc"]
    s["green_share"] = tl.set_index("model")["share_green"]
    s["red_share"] = tl.set_index("model")["share_red"]
    s["Z2"] = z2.set_index("model")["Z2"]
    s["Z2_p"] = z2.set_index("model")["p_value"]
    s["mean_FZ0"] = fz0.mean()
    s["mean_pinball99"] = pin.mean()
    s["MCS_FZ0_p"] = mcs_fz0.set_index("model")["mcs_pvalue"]
    s["MCS_pin99_p"] = mcs_pin.set_index("model")["mcs_pvalue"]
    s["pass_kupiec"] = s["kupiec_p"] >= SIG
    s["pass_cc"] = s["cc_p"] >= SIG
    s["pass_Z2"] = s["Z2_p"] >= SIG
    s["tests_passed"] = s[["pass_kupiec", "pass_cc", "pass_Z2"]].sum(axis=1)
    s["in_MCS_FZ0"] = s["MCS_FZ0_p"] >= MCS_ALPHA
    return s.reset_index(names="model")


def verdict(s, fz0):
    """Decision rule of Sec. 1.6: ML wins if ML models pass the coverage /
    ES backtests at least as often as the traditional ones AND have a
    significantly lower joint VaR-ES loss (DM on FZ0) or are the only ones
    left in the MCS. Otherwise traditional models win (or it is a tie)."""
    fam = s.groupby("family")
    pass_rate = fam["tests_passed"].mean() / 3
    best = {f: g.loc[g["mean_FZ0"].idxmin(), "model"] for f, g in fam}
    stat, p = dm_test(fz0[best["ML"]].values, fz0[best["traditional"]].values)
    mcs_fams = set(s.loc[s["in_MCS_FZ0"], "family"])
    cond_pass = pass_rate["ML"] >= pass_rate["traditional"]
    cond_dm = stat < 0 and p < SIG
    cond_mcs = mcs_fams == {"ML"}
    lines = [
        f"Share of backtests passed (Kupiec, Christoffersen cc, Z2 at 5%): "
        f"traditional {pass_rate['traditional']:.0%}, ML {pass_rate['ML']:.0%}",
        f"Best model by mean FZ0: traditional = {best['traditional']}, "
        f"ML = {best['ML']}; DM({best['ML']} vs {best['traditional']}) = "
        f"{stat:.2f} (p = {p:.3f})",
        "90% MCS on FZ0: " + ", ".join(s.loc[s["in_MCS_FZ0"], "model"]),
    ]
    if cond_pass and (cond_dm or cond_mcs):
        lines.append("VERDICT (Sec. 1.6): ML WINS.")
    else:
        why = []
        if not cond_pass:
            why.append("ML models pass fewer backtests")
        if not cond_dm:
            why.append("the best ML model's FZ0 loss is not significantly "
                       "lower than the best traditional model's")
        if not cond_mcs:
            why.append("the MCS does not contain ML models only")
        lines.append("VERDICT (Sec. 1.6): ML does NOT win (traditional models "
                     "win or tie): " + "; ".join(why) + ".")
    return "\n".join(lines)


# =============================================================================
# PLOTS
# =============================================================================

def _style(ax):
    ax.grid(alpha=0.25, color=C_REF, lw=0.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_traffic_light(counts, days):
    """Breaches of VaR_99 in the last 250 days, with the Basel zones."""
    fig, ax = plt.subplots(figsize=(13, 5))
    x = days.iloc[TL_WINDOW - 1:].values
    ax.axhspan(-0.5, 4.5, color="#3a9e5f", alpha=0.08)
    ax.axhspan(4.5, 9.5, color="#f1c40f", alpha=0.12)
    top = max(int(max(n.max() for n in counts.values())) + 1, 11)
    ax.axhspan(9.5, top, color="#c0392b", alpha=0.08)
    for m, n in counts.items():
        ax.step(x, n, where="post", lw=1.4, color=C_MODELS[m], label=m)
    ax.set_ylim(-0.5, top)
    ax.set_ylabel("VaR 99% breaches in last 250 days")
    ax.set_title("Basel traffic light: green <= 4, yellow 5-9, red >= 10")
    ax.legend(frameon=False, ncol=6, loc="upper left")
    _style(ax)
    return _save(fig, "traffic_light.png")


def plot_cumulative_fz0(fz0, days, ref="GJR"):
    """Cumulative FZ0 loss difference vs a reference model: a line going
    down means the model does better than the reference over that period."""
    fig, ax = plt.subplots(figsize=(13, 5))
    for m in fz0.columns:
        if m != ref:
            ax.plot(days, np.cumsum(fz0[m] - fz0[ref]), lw=1.4,
                    color=C_MODELS[m], label=m)
    ax.axhline(0, color=C_REF, lw=0.8)
    ax.set_ylabel(f"cumulative FZ0 loss minus {ref}")
    ax.set_title(f"Cumulative FZ0 loss relative to {ref} (below 0 = better "
                 f"than {ref})")
    ax.legend(frameon=False, ncol=6, loc="upper left")
    _style(ax)
    return _save(fig, "cumulative_fz0.png")


def _save(fig, name):
    path = OUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"    figure saved: {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    return path


# =============================================================================
# MAIN
# =============================================================================

def _show(title, frame):
    with pd.option_context("display.width", 200, "display.max_columns", 40,
                           "display.float_format", "{:.4f}".format):
        print(f"\n{title}")
        print(frame.to_string(index=not isinstance(frame.index, pd.RangeIndex)))


def main():
    if not SHOW_PLOTS:
        matplotlib.use("Agg")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = rc.load_clean()
    full, ev = load_tables()
    days = ev["HS"]["target_date"]

    cov = coverage_tests(ev)
    tl, counts = traffic_light(ev)
    z2 = es_backtest(full, ev, df)
    fz0, pin = loss_table(ev)
    dm_fz0, dm_fz0_p = dm_matrix(fz0)
    dm_pin, dm_pin_p = dm_matrix(pin)
    mcs_fz0, mcs_pin = mcs(fz0), mcs(pin)
    s = summary_table(cov, tl, z2, fz0, pin, mcs_fz0, mcs_pin)

    _show("COVERAGE (Kupiec, Christoffersen)", cov)
    _show("BASEL TRAFFIC LIGHT (VaR_99, rolling 250 days)", tl)
    _show("ACERBI-SZEKELY Z2 (ES_97.5; p = P(Z2_sim <= Z2) under the model)", z2)
    _show(f"DIEBOLD-MARIANO on FZ0 (row vs column; < -1.96 = row better), "
          f"Newey-West lags = {nw_lags(len(days))}", dm_fz0)
    _show("DM p-values (FZ0)", dm_fz0_p)
    _show("DIEBOLD-MARIANO on pinball VaR_99", dm_pin)
    _show(f"MODEL CONFIDENCE SET, FZ0 ({1 - MCS_ALPHA:.0%}, block {BLOCK}, "
          f"{N_BOOT:,} bootstraps)", mcs_fz0)
    _show("MODEL CONFIDENCE SET, pinball VaR_99", mcs_pin)
    _show("SUMMARY", s)
    v = verdict(s, fz0)
    print("\n" + v)

    print("\nSaving")
    for name, frame in [("coverage", cov), ("traffic_light", tl),
                        ("es_z2", z2), ("summary", s),
                        ("mcs_fz0", mcs_fz0), ("mcs_pinball99", mcs_pin)]:
        frame.to_csv(OUT_DIR / f"{name}.csv", index=False)
    dm_fz0.to_csv(OUT_DIR / "dm_fz0.csv")
    dm_pin.to_csv(OUT_DIR / "dm_pinball99.csv")
    pd.concat({"FZ0": fz0, "pinball99": pin}, axis=1).assign(
        target_date=days.values).to_csv(OUT_DIR / "losses.csv", index=False)
    (OUT_DIR / "verdict.txt").write_text(v + "\n", encoding="utf-8")
    print(f"    tables saved in {OUT_DIR}")
    plot_traffic_light(counts, days)
    plot_cumulative_fz0(fz0, days)
    return s


if __name__ == "__main__":
    summary = main()
