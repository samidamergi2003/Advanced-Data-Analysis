**📄 Report (PDF): [Report_Damergi_VaR_ES.pdf](Report_Damergi_VaR_ES.pdf)**

# Machine learning vs econometrics for VaR and ES

**Sami Damergi** · Advanced Data Analytics, University of Lausanne, 2026

**Question.** Do machine-learning models forecast the 1-day 99% Value-at-Risk and 97.5% Expected Shortfall of the CRSP value-weighted US market better than traditional models, judged by Basel-style backtests?

**Answer.** No. The volatility-filtered models (GJR-GARCH, HAR, gradient boosting, LSTM) all pass the coverage and ES backtests on 2018–2024. Historical simulation and the quantile GBM fail them. The best ML model (gradient boosting) is not significantly better than GJR on the joint VaR–ES loss (Diebold–Mariano p = 0.65), so ML ties at best.

Video (about 11 min): [Video.mp4](Video.mp4)

## Data

The data are the CRSP daily stock file from WRDS ("CRSP > Stock / Security Files > Daily Stock File"). They cover 1986-01-01 to 2024-12-31 (the code keeps 1990–2024), all securities, with the variables `PERMNO, date, SICCD, COMNAM, DIVAMT, VOL, RET, BID, ASK, SHROUT, NUMTRD, vwretd, ewretd`. Export them as CSV and save the file as `DataBaseAI.csv` in the repository root. It is about 9.7 GB.

**Licence.** CRSP data are licensed through WRDS (University of Lausanne subscription) and **cannot be redistributed**. The raw file is therefore not in this repository, and neither are the generated files that contain daily returns. All of them are rebuilt by the code. The figures and the summary tables in `output/` are aggregate results.

## How to run

```bash
pip install -r requirements.txt    # Python 3.9, CPU only
```

Open the notebooks from the repository root and run each one top to bottom in a fresh kernel, in this order:

| # | Notebook | Reads → writes | Time (laptop CPU) |
|---|---|---|---|
| 1 | `data_preparation.ipynb` | raw CSV → `output/clean_data.parquet`, cleaning log, data figure | ~10 min (first pass over the 9.7 GB file, cached afterwards) |
| 2 | `consistency_check.ipynb` | raw CSV → equal-weighted rebuild check | ~10 min |
| 3 | `traditional_models.ipynb` | clean data → HS, GJR, HAR forecasts | ~5 min |
| 4 | `ml_models.ipynb` | clean data → GBM, LSTM, QGBM forecasts | ~15 min |
| 5 | `backtesting.ipynb` | forecasts → tests, losses, DM, MCS, verdict in `output/backtests/` | ~3 min |
| 6 | `python paper/make_tables.py` | outputs → LaTeX tables in `paper/tables/` | seconds |

The functions shared by the notebooks (dates, empirical VaR/ES, filtered historical simulation, forecast format) are in the module `risk_common.py`. To rebuild the report, run `pdflatex main.tex` twice in `paper/`; it uses the SIAM class `siamart171218.cls`, which is included. The code needs about 8 GB of RAM and no GPU, and runs on Nuvolos.

## Repository layout

```
Report_Damergi_VaR_ES.pdf   the report
*.ipynb                     the five pipeline notebooks (run in the order above)
risk_common.py              functions shared by the notebooks
output/                     figures, backtest tables, model parameters (aggregate results only)
paper/                      LaTeX source of the report and its generated tables
```

The use of AI tools is declared in the appendix of the report.
