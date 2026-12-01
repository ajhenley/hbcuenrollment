import numpy as np
import pandas as pd
import pytest

from hbcu import analysis as A
from hbcu.build import reported
from hbcu.eventstudy import event_study
from hbcu.forecast import backtest, forecast
from hbcu.peers import nearest_peers


def _panel():
    rows = []
    for uid in [1, 2, 3]:
        for y in [2019, 2020, 2021]:
            rows.append({"unitid": uid, "name": f"U{uid}", "year": y,
                         "apps": 100 * uid * (y - 2018), "admits": 50 * uid * (y - 2018),
                         "enrolled": 10 * uid * (y - 2018)})
    p = pd.DataFrame(rows)
    p.loc[(p.unitid == 3) & (p.year == 2020), "apps"] = np.nan
    return p


def test_reported_keeps_only_R_flag():
    df = pd.DataFrame({"V": [1, 2, 3, 4], "XV": ["R", "P", "A", " R "]})
    out = reported(df, "V", "XV")
    assert out.tolist()[0] == 1 and np.isnan(out[1]) and np.isnan(out[2]) and out[3] == 4


def test_balanced_drops_institutions_with_gaps():
    b = A.balanced(_panel(), ["apps"], range(2019, 2022))
    assert set(b.unitid) == {1, 2}


def test_pooled_ratios_are_ratio_of_sums():
    p = pd.DataFrame({"unitid": [1, 2], "year": [2020, 2020], "apps": [100, 900],
                      "admits": [90, 90], "enrolled": [9, 45]})
    g = A.pooled_funnel(p, ["year"]).iloc[0]
    assert g.admit_rate == pytest.approx(180 / 1000)   # not mean(0.9, 0.1) = 0.5
    assert g.yield_rate == pytest.approx(54 / 180)


def test_decomposition_is_exact():
    p = A.pooled_funnel(A.balanced(_panel(), ["apps"], range(2019, 2022)), ["year"])
    d = A.decompose(p, 2019, 2021)
    assert abs(d["check"]) < 1e-12


def test_anomaly_flags_reversing_spike_only():
    p = pd.DataFrame({"unitid": 1, "name": "U", "year": range(2014, 2020),
                      "apps": [100, 110, 50, 120, 130, 200]})
    flagged = A.anomalies(p, "apps")
    assert flagged["year"].tolist() == [2016]  # 2019 jump does not reverse


def test_growth_concentration_shares_sum_to_one():
    c = A.growth_concentration(_panel().dropna(), "apps", 2019, 2021)
    assert c["top"]["share_of_total"].sum() == pytest.approx(1.0)


def test_nearest_peers_same_sector_and_closest():
    f = pd.DataFrame({
        "log_apps_2019": [5.0, 5.1, 9.0, 5.05], "admit_rate_2019": [.5, .5, .9, .5],
        "yield_rate_2019": [.2, .2, .6, .2], "log_enroll_2019": [7, 7, 9, 7], "apps_growth_14_19": [.1, .1, .5, .1],
        "sector": [1, 1, 1, 2], "hbcu": [True, False, False, False], "name": list("abcd")},
        index=[10, 20, 30, 40])
    pairs = nearest_peers(f, k=1)
    assert pairs["peer_unitid"].tolist() == [20]   # 40 is closer but different sector


def test_event_study_recovers_known_effect():
    rng = np.random.default_rng(0)
    rows = []
    for uid in range(60):
        treat = uid < 20
        a = rng.normal(8, 1)
        for y in range(2014, 2024):
            eff = 0.3 if (treat and y >= 2021) else 0.0
            rows.append({"unitid": uid, "year": y, "hbcu": treat,
                         "apps": np.exp(a + 0.02 * (y - 2014) + eff + rng.normal(0, 0.02)), "test_policy": 1})
    es = event_study(pd.DataFrame(rows), "apps").set_index("year")
    assert es.loc[2023, "coef"] == pytest.approx(0.3, abs=0.03)
    assert abs(es.loc[2016, "coef"]) < 0.03
    assert es.loc[2019, "coef"] == 0


def test_forecast_drift_on_exponential_series_is_exact():
    s = pd.Series(100 * 1.1 ** np.arange(10), index=range(2014, 2024))
    f = forecast(s, "drift", 2)
    assert f["mean"].iloc[0] == pytest.approx(100 * 1.1 ** 10)
    assert (f["lo95"] <= f["lo80"]).all() and (f["hi80"] <= f["hi95"]).all()


def test_backtest_covers_all_models_and_horizons():
    s = pd.Series(np.linspace(100, 200, 10) + np.sin(np.arange(10)), index=range(2014, 2024))
    bt = backtest(s, min_train=6, horizon=2)
    assert set(bt.model) == {"naive", "drift", "damped_trend", "linear_trend"}
    assert set(bt.h) == {1, 2}
    assert bt.loc[bt.h == 1, "n_forecasts"].iloc[0] == 4
