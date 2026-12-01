"""End-to-end pipeline: panel -> descriptives -> peers -> event study -> forecasts -> results.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from .build import build_panel
from .eventstudy import event_study
from .forecast import backtest, forecast
from .ingest import ADM_YEARS, EF_YEARS, PROCESSED, ROOT, download_all
from .peers import balance_table, match_features, nearest_peers

REPORTS = ROOT / "reports"
FORECAST_H = 3


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.replace({np.nan: None}).to_json(orient="records"))


def pick_model(bt: pd.DataFrame) -> str:
    """Pre-specified rule: lowest mean of h=1 and h=2 MAPE in the rolling-origin backtest."""
    return bt.groupby("model")["mape"].mean().idxmin()


def main() -> dict:
    download_all()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    panel.to_csv(PROCESSED / "panel.csv", index=False)

    four = panel[panel["sector"].isin(A.FOUR_YEAR_NONPROFIT)]
    fun = A.balanced(four, ["apps", "admits", "enrolled", "enroll_total"], ADM_YEARS)

    # peers
    feats = match_features(fun)
    pairs = nearest_peers(feats, k=3)
    bal = balance_table(feats, pairs)
    peer_ids = set(pairs["peer_unitid"])
    fun["group"] = np.where(fun["hbcu"] == True, "HBCU",
                            np.where(fun["unitid"].isin(peer_ids), "Matched peers", "Other 4-year"))
    pairs.merge(feats[["name"]], left_on="hbcu_unitid", right_index=True).merge(
        feats[["name"]], left_on="peer_unitid", right_index=True, suffixes=("_hbcu", "_peer")
    ).to_csv(PROCESSED / "peer_pairs.csv", index=False)

    groups = {"HBCU": fun[fun.group == "HBCU"], "Matched peers": fun[fun.group == "Matched peers"],
              "All non-HBCU 4-year": fun[fun.hbcu != True]}
    pooled = pd.concat([A.pooled_funnel(g, ["year"]).assign(group=k) for k, g in groups.items()])
    medians = pd.concat([A.median_funnel(g, ["year"]).assign(group=k) for k, g in groups.items()])
    pooled = pooled.merge(medians, on=["group", "year"])
    for c in ["apps", "admits", "enrolled"]:
        pooled[f"{c}_idx"] = pooled.groupby("group", group_keys=False).apply(
            lambda g: g[c] / g.loc[g.year == 2019, c].iloc[0] * 100)

    # HBCU by sector
    hb = groups["HBCU"]
    by_sector = A.pooled_funnel(hb, ["sector_label", "year"])

    # test policy: share of institutions not requiring scores
    tp = fun.assign(optional=fun["test_policy"].isin([3, 5]))
    tp["g"] = np.where(tp.hbcu == True, "HBCU", "All non-HBCU 4-year")
    test_share = tp.groupby(["g", "year"])["optional"].mean().reset_index()

    # enrollment (longer series), balanced 2010-2023
    enr = A.balanced(four, ["enroll_total"], EF_YEARS)
    enr["group"] = np.where(enr.hbcu == True, "HBCU", "All non-HBCU 4-year")
    enr_series = enr.groupby(["group", "year"]).agg(
        enroll_total=("enroll_total", "sum"), enroll_ug=("enroll_ug", "sum"), enroll_grad=("enroll_grad", "sum"),
        enroll_ftft=("enroll_ftft", "sum"), n_inst=("unitid", "nunique")).reset_index()
    enr_series["enroll_total_idx"] = enr_series.groupby("group", group_keys=False).apply(
        lambda g: g["enroll_total"] / g.loc[g.year == 2019, "enroll_total"].iloc[0] * 100)

    # decomposition
    hp = pooled[pooled.group == "HBCU"]
    decomp = {f"{s}-{e}": A.decompose(hp, s, e) for s, e in [(2014, 2019), (2019, 2023), (2014, 2023)]}
    pp = pooled[pooled.group == "Matched peers"]
    decomp_peer = {f"{s}-{e}": A.decompose(pp, s, e) for s, e in [(2014, 2019), (2019, 2023)]}

    # event studies vs matched peers (main) and vs all non-HBCU 4-year (robustness)
    es_sample = fun[fun.group.isin(["HBCU", "Matched peers"])]
    es = {}
    for outcome, log in [("apps", True), ("admits", True), ("enrolled", True), ("admit_rate", False), ("yield_rate", False)]:
        es[outcome] = {
            "peers": _records(event_study(es_sample, outcome, log)),
            "peers_testctrl": _records(event_study(es_sample, outcome, log, control_test_policy=True)),
            "all": _records(event_study(fun, outcome, log)),
        }

    # forecasts on HBCU aggregates
    fc = {}
    series_defs = {
        "apps": hp.set_index("year")["apps"],
        "admits": hp.set_index("year")["admits"],
        "enrolled": hp.set_index("year")["enrolled"],
        "enroll_total": enr_series[enr_series.group == "HBCU"].set_index("year")["enroll_total"],
    }
    for k, s in series_defs.items():
        bt = backtest(s, min_train=6, horizon=2)
        chosen = pick_model(bt)
        fc[k] = {"history": [{"year": int(y), "value": float(v)} for y, v in s.items()],
                 "backtest": _records(bt), "model": chosen,
                 "forecast": _records(forecast(s, chosen, FORECAST_H)),
                 "alt_forecasts": {m: _records(forecast(s, m, FORECAST_H)) for m in ["drift", "damped_trend", "naive"]}}

    anom = A.anomalies(groups["HBCU"], "apps")

    # concentration of HBCU application growth 2019-2023, and the typical (median) institution
    conc = A.growth_concentration(groups["HBCU"], "apps", 2019, 2023)
    med_growth = {g: float(np.median(A.inst_growth(d, "apps", 2019, 2023))) for g, d in groups.items()}
    med_growth_enr = {g: float(np.median(A.inst_growth(d, "enrolled", 2019, 2023))) for g, d in groups.items()}

    # robustness: event study dropping (a) institutions with flagged reporting anomalies,
    # (b) the five largest contributors to HBCU application growth
    drop_anom = set(anom["unitid"])
    drop_top5 = set(conc["top"]["unitid"][:5])
    robust = {}
    for label, drop in [("drop_anomalies", drop_anom), ("drop_top5", drop_top5)]:
        s = es_sample[~es_sample.unitid.isin(drop)]
        robust[label] = {o: _records(event_study(s, o, True)) for o in ["apps", "enrolled"]}

    # institution-level table for HBCUs
    inst = hb.pivot_table(index=["unitid", "name", "state", "sector_label"], columns="year", values="apps").reset_index()
    inst["growth_19_23"] = inst[2023] / inst[2019] - 1
    last = hb[hb.year == 2023].set_index("unitid")[["admit_rate", "yield_rate", "enrolled", "enroll_total"]]
    inst = inst.join(last, on="unitid")
    inst = inst.rename(columns={y: f"apps_{y}" for y in ADM_YEARS})

    results = {
        "meta": {
            "adm_years": [min(ADM_YEARS), max(ADM_YEARS)], "ef_years": [min(EF_YEARS), max(EF_YEARS)],
            "n_hbcu_all": int(panel.loc[panel.hbcu == True, "unitid"].nunique()),
            "n_hbcu_4yr": int(four.loc[four.hbcu == True, "unitid"].nunique()),
            "n_hbcu_funnel": int(groups["HBCU"].unitid.nunique()),
            "n_peers": len(peer_ids), "n_nonhbcu_funnel": int(groups["All non-HBCU 4-year"].unitid.nunique()),
            "n_hbcu_enroll": int(enr[enr.group == "HBCU"].unitid.nunique()),
            "n_nonhbcu_enroll": int(enr[enr.group != "HBCU"].unitid.nunique()),
        },
        "pooled": _records(pooled), "by_sector": _records(by_sector), "test_share": _records(test_share),
        "enrollment": _records(enr_series), "decomp": decomp, "decomp_peer": decomp_peer,
        "balance": _records(bal.reset_index().rename(columns={"index": "feature"})),
        "event_study": es, "robustness": robust, "forecast": fc, "anomalies": _records(anom),
        "concentration": {"top": _records(conc["top"]), "total_change": conc["total_change"],
                          "top5_share": conc["top5_share"], "n_growing": conc["n_growing"], "n": conc["n"]},
        "median_growth_apps": med_growth, "median_growth_enrolled": med_growth_enr,
        "provisional_years": [2023],
        "institutions": _records(inst),
    }
    (REPORTS / "results.json").write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    r = main()
    print(json.dumps(r["meta"], indent=1))
