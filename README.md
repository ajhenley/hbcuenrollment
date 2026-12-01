# HBCU enrollment and demand, 2014–2023

Applications, admit rates, yield and enrollment at Historically Black Colleges and Universities, compared with matched peer institutions, with short-horizon forecasts. Built entirely from public IPEDS data and fully reproducible.

## Findings (fall 2019 → fall 2023, balanced panel)

| | HBCUs (58) | Matched peers (129) | All non-HBCU 4-year (1,351) |
|---|---|---|---|
| Applications | +43% | +6% | +21% |
| First-time enrolled | +17% | −3% | +4% |
| Median institution, applications | +34% | +3.5% | +13% |

- **The application surge comes late.** HBCU applications were up 13% through fall 2022, then rose 27% in fall 2023 alone. Fall 2023 is still provisional in IPEDS.
- **The enrollment gain holds up best.** In a two-way fixed-effects event study, HBCU first-time enrollment in 2023 was 0.15 log points above the matched-peer trend (95% CI 0.05–0.24). It stays between 0.13 and 0.17 with a test-policy control, without the five largest contributors, and without institutions with flagged reporting spikes. Pre-trends for enrollment are flat (p = 0.08).
- **The application gap is less clean.** HBCU applications were 0.25 log points above peers by 2023, but they were already outpacing peers in 2016–2018 (pre-trend p = 0.02).
- **The surge is broad but concentrated.** 39 of 58 HBCUs grew applications. Five institutions account for half of the pooled increase.
- **Yield fell** from 18.2% to 14.8% as applications rose, so the same admitted class produces fewer enrollees per admit.
- **Total headcount is flat**: 251,940 (2019) → 254,447 (2023), down from 281,655 in 2010. Larger entering classes have not worked through yet.

## Layout

```
src/hbcu/
  ingest.py      download + read IPEDS zips (prefers NCES-revised _rv files)
  build.py       institution-year panel; keeps only IPEDS-"reported" values
  analysis.py    balanced panels, pooled funnel, log decomposition, concentration, anomaly flags
  peers.py       nearest-neighbour peer matching + balance table
  eventstudy.py  TWFE event study, clustered SEs, joint pre-trend test
  forecast.py    naive / drift / damped-trend ETS / linear models, rolling-origin backtest
  run.py         end-to-end pipeline -> reports/results.json, data/processed/*.csv
  export.py      report datasets (JSON with the producing code embedded)
  app.py         Streamlit dashboard over the exported datasets
tests/           unit tests (pytest)
reports/
  results.json   every estimate
  data/          datasets behind the published report
  dashboard/     report page source
```

## Reproduce

```bash
pip install -e .[dev]
PYTHONPATH=src python -m hbcu.run      # downloads ~110 MB of IPEDS files to data/raw on first run
PYTHONPATH=src python -m hbcu.export
pytest
```

## Dashboard

An interactive Streamlit dashboard reads the exported report datasets:

```bash
pip install -e .[dashboard]
streamlit run src/hbcu/app.py          # opens at http://localhost:8501
```

## Methods

**Data.** IPEDS ADM (2014–2023), EF A (2010–2023), HD (2010–2023). An institution is an HBCU if HD flags it in any year. A value is used only when its IPEDS flag is `R` (reported). Imputed, not-applicable and reported-elsewhere values are set to missing. Revised files are used where NCES has published them.

**Sample.** Public and private nonprofit 4-year institutions with applications, admits, first-time enrollment and total enrollment in all ten years (balanced). Open-admission schools do not report applications, so the funnel describes selective HBCUs. Total enrollment uses its own 2010–2023 balanced panel.

**Metrics.** Admit rate = admits / applications. Yield = first-time enrolled / admits. Pooled rates are ratios of sums. Decomposition: Δlog(enrolled) = Δlog(apps) + Δlog(admit rate) + Δlog(yield), which holds exactly.

**Peers.** Three nearest non-HBCU neighbours per HBCU, matched with replacement within sector, on standardized 2019 log applications, admit rate, yield, log enrollment, and 2014–19 log application growth. All standardized mean differences after matching are below 0.15.

**Event study.** `y_it = a_i + g_t + Σ_{k≠2019} b_k·HBCU_i·1[t=k] + e_it`, OLS with institution and year fixed effects, SEs clustered by institution. A variant adds a test-optional indicator (ADMCON7 ∈ {3, 5}). The design is descriptive, not causal.

**Forecasts.** Models are fit on log levels. Each series uses the model with the lowest mean 1- and 2-step MAPE in a rolling-origin backtest, a rule fixed before looking at the forecasts. Forecasts run to 2026 with 80% and 95% intervals.

## Limitations

- Fall 2023 is provisional and drives most of the application surge.
- Applications count forms, not people. Joining the Common App and fee waivers inflate counts.
- Institution-level reporting is noisy: 31 HBCU institution-years have reversing swings above 40% (kept in the main results, dropped in a robustness check).
- With 10–14 annual observations, forecast intervals are wide by necessity.
