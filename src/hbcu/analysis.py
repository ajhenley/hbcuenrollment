"""Descriptive analysis: balanced panels, pooled funnel metrics, decomposition, anomalies."""
from __future__ import annotations

import numpy as np
import pandas as pd

FUNNEL = ["apps", "admits", "enrolled"]
FOUR_YEAR_NONPROFIT = [1, 2]  # public and private nonprofit 4-year


def balanced(panel: pd.DataFrame, cols: list[str], years: range) -> pd.DataFrame:
    """Keep institutions with non-missing `cols` in every year of `years`."""
    sub = panel[panel["year"].isin(years)]
    ok = sub.dropna(subset=cols).groupby("unitid")["year"].nunique()
    keep = ok[ok == len(years)].index
    return sub[sub["unitid"].isin(keep)].copy()


def pooled_funnel(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum counts within groups; ratios are ratios of sums (applicant-weighted)."""
    g = df.groupby(by)[FUNNEL].sum(min_count=1)
    g["admit_rate"] = g["admits"] / g["apps"]
    g["yield_rate"] = g["enrolled"] / g["admits"]
    g["n_inst"] = df.groupby(by)["unitid"].nunique()
    return g.reset_index()


def median_funnel(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Institution-level medians: the typical school rather than the applicant-weighted pool."""
    return df.groupby(by)[["admit_rate", "yield_rate"]].median().add_prefix("median_").reset_index()


def index_to(df: pd.DataFrame, col: str, base_year: int, by: str) -> pd.Series:
    base = df[df["year"] == base_year].set_index(by)[col]
    return df[col] / df[by].map(base) * 100


def decompose(pooled: pd.DataFrame, start: int, end: int) -> dict:
    """Exact log decomposition: dlog(enrolled) = dlog(apps) + dlog(admit_rate) + dlog(yield)."""
    a = pooled.set_index("year")
    d = {k: float(np.log(a.loc[end, k] / a.loc[start, k])) for k in ["apps", "admit_rate", "yield_rate", "enrolled"]}
    d["check"] = d["apps"] + d["admit_rate"] + d["yield_rate"] - d["enrolled"]
    return d


def inst_growth(df: pd.DataFrame, col: str, start: int, end: int) -> pd.Series:
    """Per-institution proportional change in `col` between two years."""
    w = df.pivot_table(index="unitid", columns="year", values=col)
    return (w[end] / w[start] - 1).dropna()


def growth_concentration(df: pd.DataFrame, col: str, start: int, end: int) -> dict:
    """How much of the pooled change comes from the largest contributors."""
    w = df.pivot_table(index=["unitid", "name"], columns="year", values=col)
    ch = (w[end] - w[start]).rename("change").reset_index()
    ch["start"] = w[start].values
    ch["end"] = w[end].values
    ch = ch.sort_values("change", ascending=False).reset_index(drop=True)
    total = float(ch["change"].sum())
    ch["share_of_total"] = ch["change"] / total
    return {"top": ch.head(10), "total_change": total,
            "top5_share": float(ch["change"].head(5).sum() / total),
            "n_growing": int((ch["change"] > 0).sum()), "n": int(len(ch))}


def anomalies(df: pd.DataFrame, col: str = "apps", jump: float = np.log(1.4)) -> pd.DataFrame:
    """Flag institution-years whose value jumps by > `jump` (log) and reverses the next year.

    These are usually reporting artifacts (e.g. a one-year drop of a third that fully recovers).
    They are reported for transparency; they are not removed from the main analysis.
    """
    d = df.sort_values(["unitid", "year"]).copy()
    lv = np.log(d[col].where(d[col] > 0))
    d["dprev"] = lv - lv.groupby(d["unitid"]).shift(1)
    d["dnext"] = lv.groupby(d["unitid"]).shift(-1) - lv
    flag = (d["dprev"].abs() > jump) & (d["dnext"].abs() > jump) & (np.sign(d["dprev"]) != np.sign(d["dnext"]))
    return d.loc[flag, ["unitid", "name", "year", col, "dprev", "dnext"]]
