# Machine learning vs econometrics for VaR and ES

**Sami Damergi** · Advanced Data Analytics, University of Lausanne, 2026

**Question.** Do machine-learning models forecast the 1-day 99% Value-at-Risk and 97.5% Expected Shortfall of the CRSP value-weighted US market better than traditional models, judged by Basel-style backtests?

**Answer.** No. The volatility-filtered models (GJR-GARCH, HAR, gradient boosting, LSTM) all pass the coverage and ES backtests on 2018–2024. Historical simulation and the quantile GBM fail them. The best ML model (gradient boosting) is not significantly better than GJR on the joint VaR–ES loss (Diebold–Mariano p = 0.65), so ML ties at best.

- Paper: [`paper/main.pdf`](paper/main.pdf)
- Slides: [`presentation/VaR_ES_ML_vs_econometrics.pptx`](presentation/VaR_ES_ML_vs_econometrics.pptx)
- Video (about 15 min): *link to be added*

## Data

The data are the CRSP daily stock file from WRDS ("CRSP > Stock / Security Files > Daily Stock File"). They cover 1986-01-01 to 2024-12-31 (the code keeps 1990–2024), all securities, with the variables `PERMNO, date, SICCD, COMNAM, DIVAMT, VOL, RET, BID, ASK, SHROUT, NUMTRD, vwretd, ewretd`. Export them as CSV and save the file as `DataBaseAI.csv` in the repository root. It is about 9.7 GB.

**Licence.** CRSP data are licensed through WRDS (University of Lausanne subscription) and **cannot be redistributed**. The raw file is therefore not in this repository, and neither are the generated files that contain daily returns. All of them are rebuilt by the code. The figures and the summary tables in `output/` are aggregate results.

## How to run

```bash
pip install -r requirements.txt    # Python 3.9, CPU only
```

Run the stages in this order from the repository root, either as scripts (`python <file>.py`) or as the notebooks with the same name (top to bottom, fresh kernel). Never run a script and its notebook at the same time: both write the same files.

| # | Stage | Reads → writes | Time (laptop CPU) |
|---|---|---|---|
| 1 | `data_preparation` | raw CSV → `output/clean_data.parquet`, cleaning log, data figure | ~10 min (first pass over the 9.7 GB file, cached afterwards) |
| 2 | `consistency_check` | raw CSV → equal-weighted rebuild check | ~10 min |
| 3 | `traditional_models` | clean data → HS, GJR, HAR forecasts | ~5 min |
| 4 | `ml_models` | clean data → GBM, LSTM, QGBM forecasts | ~15 min |
| 5 | `backtesting` | forecasts → tests, losses, DM, MCS, verdict in `output/backtests/` | ~3 min |
| 6 | `python paper/make_tables.py` | outputs → LaTeX tables in `paper/tables/` | seconds |

Shared code (dates, empirical VaR/ES, filtered historical simulation, forecast format) is in `risk_common.py`. To build the paper, run `pdflatex main.tex` twice in `paper/`; it uses the SIAM class `siamart171218.cls`, which is included. The code needs about 8 GB of RAM and no GPU, and runs on Nuvolos.

## Repository layout

```
data_preparation.*  consistency_check.*  traditional_models.*  ml_models.*  backtesting.*   pipeline (.py + .ipynb)
risk_common.py      shared functions
output/             figures, backtest tables, model parameters (aggregate results only)
paper/              LaTeX source, generated tables, main.pdf
presentation/       slides
```

The use of AI tools is declared in the appendix of the paper.
