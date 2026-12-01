"""Two-way fixed-effects event study: HBCU vs comparison institutions, base year 2019.

    y_it = a_i + g_t + sum_{k != 2019} b_k * 1[HBCU_i] * 1[t = k] (+ c * test_optional_it) + e_it

b_k is the HBCU-specific deviation from the comparison group's change since 2019,
in log points for count outcomes. Standard errors are clustered by institution.
The design is descriptive: HBCU status is not randomly assigned, and the pre-2019
coefficients are a check on whether the two groups were trending in parallel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE_YEAR = 2019


def event_study(df: pd.DataFrame, outcome: str, log: bool = True, control_test_policy: bool = False) -> pd.DataFrame:
    d = df.copy()
    d["y"] = np.log(d[outcome]) if log else d[outcome]
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    d["treat"] = (d["hbcu"] == True).astype(int)
    years = sorted(d["year"].unique())
    terms = []
    for yr in years:
        if yr == BASE_YEAR:
            continue
        name = f"hb_{yr}"
        d[name] = d["treat"] * (d["year"] == yr)
        terms.append(name)
    rhs = " + ".join(terms) + " + C(unitid) + C(year)"
    if control_test_policy:
        d["test_optional"] = d["test_policy"].isin([3, 5]).astype(int)
        rhs += " + test_optional"
    m = smf.ols(f"y ~ {rhs}", data=d).fit(cov_type="cluster", cov_kwds={"groups": d["unitid"]})
    out = pd.DataFrame({
        "year": [int(t.split("_")[1]) for t in terms],
        "coef": m.params[terms].values,
        "se": m.bse[terms].values,
    })
    out = pd.concat([out, pd.DataFrame({"year": [BASE_YEAR], "coef": [0.0], "se": [0.0]})]).sort_values("year")
    out["lo"] = out["coef"] - 1.96 * out["se"]
    out["hi"] = out["coef"] + 1.96 * out["se"]
    out["n_obs"] = int(m.nobs)
    out["n_inst"] = d["unitid"].nunique()
    if control_test_policy:
        out["test_optional_coef"] = m.params["test_optional"]
    # joint pre-trend test: all pre-2019 interactions = 0
    pre = [t for t in terms if int(t.split("_")[1]) < BASE_YEAR]
    out["pretrend_p"] = float(m.f_test(" = 0, ".join(pre) + " = 0").pvalue) if pre else np.nan
    return out.reset_index(drop=True)
