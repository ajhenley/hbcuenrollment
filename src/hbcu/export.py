"""Write report datasets as JSON {rows, meta} files for the published report.

Each file's meta carries the code that produced it (read from disk, not retyped),
so a reader can check how every number was made.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .ingest import ROOT

SRC = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "data"
IPEDS = "IPEDS complete data files (NCES): ADM2014-ADM2023, EF2010A-EF2023A, HD2010-HD2023. 2023 files are provisional."


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _write(name: str, rows: list[dict], modules: list[str], notes: list[tuple[str, str]]):
    meta = [{"label": "Input", "value": IPEDS}]
    meta += [{"label": k, "value": v} for k, v in notes]
    for m in modules:
        meta.append({"label": m, "value": (SRC / m).read_text(), "type": "code", "lang": "python"})
    rows = [{k: _clean(v) for k, v in r.items()} for r in rows]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False))
    print(f"{name}: {len(rows)} rows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = json.loads((ROOT / "reports" / "results.json").read_text())
    m = r["meta"]
    sample = (f"Balanced panel of public and private nonprofit 4-year institutions reporting applications, "
              f"admissions, first-time enrollment and total enrollment in every year 2014-2023: "
              f"{m['n_hbcu_funnel']} HBCUs, {m['n_peers']} matched peers, {m['n_nonhbcu_funnel']} non-HBCUs.")

    keep = ["group", "year", "apps", "admits", "enrolled", "admit_rate", "yield_rate", "n_inst",
            "apps_idx", "admits_idx", "enrolled_idx", "median_admit_rate", "median_yield_rate"]
    _write("funnel", [{k: x[k] for k in keep} for x in r["pooled"]], ["analysis.py", "run.py"],
           [("Sample", sample), ("Definitions", "admit_rate = admits/applications; yield_rate = first-time enrolled/admits; "
             "pooled rates are ratios of sums. *_idx = value / 2019 value x 100.")])

    _write("enrollment", r["enrollment"], ["run.py"],
           [("Sample", f"Public and private nonprofit 4-year institutions reporting fall total enrollment every year 2010-2023: "
             f"{m['n_hbcu_enroll']} HBCUs, {m['n_nonhbcu_enroll']} non-HBCUs.")])

    es_rows = []
    for outcome, specs in r["event_study"].items():
        for spec, rows in specs.items():
            for x in rows:
                es_rows.append({"outcome": outcome, "spec": spec, **{k: x[k] for k in ["year", "coef", "se", "lo", "hi", "n_inst", "pretrend_p"]}})
    for spec, outs in r["robustness"].items():
        for outcome, rows in outs.items():
            for x in rows:
                es_rows.append({"outcome": outcome, "spec": spec, **{k: x[k] for k in ["year", "coef", "se", "lo", "hi", "n_inst", "pretrend_p"]}})
    _write("event_study", es_rows, ["eventstudy.py", "peers.py"],
           [("Specs", "peers: HBCUs vs 3 nearest-neighbour non-HBCU peers (same sector, matched on 2019 applications, "
             "admit rate, yield, enrollment and 2014-19 application growth). peers_testctrl: adds a test-optional indicator. "
             "all: HBCUs vs all non-HBCU 4-year publics and private nonprofits. drop_anomalies / drop_top5: peers spec "
             "without HBCUs that have flagged reporting spikes, or without the 5 largest contributors to HBCU application growth. "
             "Count outcomes are in log points; rates in proportion points. 95% CI from SEs clustered by institution.")])

    dec = []
    for grp, d in [("HBCU", r["decomp"]), ("Matched peers", r["decomp_peer"])]:
        for period, comp in d.items():
            for k, label in [("apps", "Applications"), ("admit_rate", "Admit rate"), ("yield_rate", "Yield"), ("enrolled", "First-time enrolled")]:
                dec.append({"group": grp, "period": period, "component": label, "log_change": comp[k],
                            "pct_change": math.exp(comp[k]) - 1})
    _write("decomposition", dec, ["analysis.py"],
           [("Identity", "log(enrolled) = log(applications) + log(admit rate) + log(yield), so the three component log changes sum exactly to the change in first-time enrollment.")])

    fc_rows, bt_rows = [], []
    labels = {"apps": "Applications", "admits": "Admits", "enrolled": "First-time enrolled", "enroll_total": "Total fall enrollment"}
    for s, f in r["forecast"].items():
        for h in f["history"]:
            fc_rows.append({"series": s, "label": labels[s], "year": h["year"], "kind": "actual", "value": h["value"]})
        for x in f["forecast"]:
            fc_rows.append({"series": s, "label": labels[s], "year": x["year"], "kind": "forecast", "value": x["mean"],
                            "lo80": x["lo80"], "hi80": x["hi80"], "lo95": x["lo95"], "hi95": x["hi95"], "model": x["model"]})
        for x in f["backtest"]:
            bt_rows.append({"series": s, "label": labels[s], "model": x["model"], "h": x["h"], "mape": x["mape"],
                            "n_forecasts": x["n_forecasts"], "chosen": x["model"] == f["model"]})
    _write("forecast", fc_rows, ["forecast.py", "run.py"],
           [("Series", "HBCU aggregates from the balanced panels (funnel 2014-2023, total enrollment 2010-2023)."),
            ("Model choice", "Per series, the model with the lowest mean of 1- and 2-year-ahead MAPE in a rolling-origin backtest (first origin after 6 years).")])
    _write("backtest", bt_rows, ["forecast.py"], [("Method", "Rolling-origin backtest; MAPE on the level scale.")])

    _write("concentration", [{**x, "rank": i + 1} for i, x in enumerate(r["concentration"]["top"])], ["analysis.py"],
           [("Definition", "Change in applications 2019 to 2023 by HBCU in the balanced panel, largest first, with its share of the pooled change.")])

    summ = [
        {"metric": "Median institution growth in applications, 2019-2023", "group": g, "value": v} for g, v in r["median_growth_apps"].items()
    ] + [
        {"metric": "Median institution growth in first-time enrollment, 2019-2023", "group": g, "value": v} for g, v in r["median_growth_enrolled"].items()
    ] + [
        {"metric": "Share of pooled HBCU application growth from top 5 institutions", "group": "HBCU", "value": r["concentration"]["top5_share"]},
        {"metric": "HBCUs with more applications in 2023 than 2019", "group": "HBCU", "value": r["concentration"]["n_growing"]},
        {"metric": "HBCUs in balanced funnel panel", "group": "HBCU", "value": r["concentration"]["n"]},
        {"metric": "HBCUs flagged in IPEDS directory, 2010-2023", "group": "HBCU", "value": m["n_hbcu_all"]},
        {"metric": "HBCUs flagged, public or private nonprofit 4-year", "group": "HBCU", "value": m["n_hbcu_4yr"]},
    ]
    _write("summary", summ, ["run.py", "analysis.py"], [("Sample", sample)])

    _write("balance", r["balance"], ["peers.py"], [("Reading", "Standardised mean difference (HBCU minus comparison, over pooled SD). |SMD| < 0.25 is a common balance threshold.")])

    inst = [{k: x.get(k) for k in ["unitid", "name", "state", "sector_label", "apps_2019", "apps_2023", "growth_19_23",
                                    "admit_rate", "yield_rate", "enrolled", "enroll_total"]} for x in r["institutions"]]
    _write("institutions", inst, ["run.py", "build.py"],
           [("Columns", "apps_2019, apps_2023: applications. admit_rate, yield_rate, enrolled (first-time), enroll_total: fall 2023.")])

    anom = [{k: x[k] for k in ["unitid", "name", "year", "apps", "dprev", "dnext"]} for x in r["anomalies"]]
    _write("anomalies", anom, ["analysis.py"], [("Rule", "Year-over-year change in applications above 40% (log 0.34) that reverses by more than 40% the next year.")])


if __name__ == "__main__":
    main()
