"""Build an institution-year panel of admissions funnel and fall enrollment.

Rules (documented in README "Data"):
  * A value is kept only when its IPEDS imputation flag is 'R' (reported).
    Imputed ('P'), reported-elsewhere ('C'), not-applicable ('A') and
    not-reported ('N') values are set to missing.
  * HBCU status is taken from the HD (directory) file: an institution is an
    HBCU if it is flagged in any year 2010-2023.
  * Institution attributes (name, state, sector) come from the most recent
    HD file in which the institution appears.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ingest import ADM_YEARS, EF_YEARS, PROCESSED, read_ipeds

# EFALEVEL codes in the EF*A files
EF_LEVELS = {1: "enroll_total", 2: "enroll_ug", 4: "enroll_ftft", 12: "enroll_grad"}
SECTOR_LABELS = {1: "Public 4-year", 2: "Private nonprofit 4-year", 3: "Private for-profit 4-year",
                 4: "Public 2-year", 5: "Private nonprofit 2-year", 6: "Private for-profit 2-year"}
TEST_POLICY = {1: "Required", 2: "Recommended", 3: "Neither required nor recommended",
               4: "Do not know", 5: "Considered but not required"}


def reported(df: pd.DataFrame, value: str, flag: str) -> pd.Series:
    """Return `value` where `flag` == 'R', else NaN."""
    v = pd.to_numeric(df[value], errors="coerce").astype(float)
    if flag in df.columns:
        v = v.where(df[flag].astype(str).str.strip() == "R")
    return v


def load_directory() -> pd.DataFrame:
    frames = []
    for y in EF_YEARS:
        hd = read_ipeds(f"HD{y}", ["UNITID", "INSTNM", "STABBR", "SECTOR", "HBCU"])
        hd["year"] = y
        frames.append(hd)
    hd = pd.concat(frames, ignore_index=True)
    ever_hbcu = hd.groupby("UNITID")["HBCU"].apply(lambda s: (s == 1).any()).rename("hbcu")
    latest = hd.sort_values("year").groupby("UNITID").tail(1).set_index("UNITID")
    out = latest[["INSTNM", "STABBR", "SECTOR"]].join(ever_hbcu)
    out.columns = ["name", "state", "sector", "hbcu"]
    out["sector_label"] = out["sector"].map(SECTOR_LABELS)
    return out.reset_index().rename(columns={"UNITID": "unitid"})


def load_admissions() -> pd.DataFrame:
    frames = []
    for y in ADM_YEARS:
        a = read_ipeds(f"ADM{y}")
        frames.append(pd.DataFrame({
            "unitid": a["UNITID"],
            "year": y,
            "apps": reported(a, "APPLCN", "XAPPLCN"),
            "admits": reported(a, "ADMSSN", "XADMSSN"),
            "enrolled": reported(a, "ENRLT", "XENRLT"),
            "test_policy": pd.to_numeric(a["ADMCON7"], errors="coerce"),
        }))
    return pd.concat(frames, ignore_index=True)


def load_enrollment() -> pd.DataFrame:
    frames = []
    for y in EF_YEARS:
        e = read_ipeds(f"EF{y}A")
        e = e[e["EFALEVEL"].isin(EF_LEVELS)]
        tot = reported(e, "EFTOTLT", "XEFTOTLT")
        wide = (pd.DataFrame({"unitid": e["UNITID"], "lvl": e["EFALEVEL"].map(EF_LEVELS), "v": tot})
                .pivot_table(index="unitid", columns="lvl", values="v", aggfunc="first"))
        allrows = e[e["EFALEVEL"] == 1].set_index("UNITID")
        black = reported(allrows, "EFBKAAT", "XEFBKAAT")
        wide["black_share"] = black / wide["enroll_total"].reindex(black.index)
        wide["year"] = y
        frames.append(wide.reset_index())
    return pd.concat(frames, ignore_index=True)


def build_panel() -> pd.DataFrame:
    directory = load_directory()
    enr = load_enrollment()
    adm = load_admissions()
    panel = enr.merge(adm, on=["unitid", "year"], how="outer")
    panel = panel.merge(directory, on="unitid", how="left")
    panel["admit_rate"] = panel["admits"] / panel["apps"]
    panel["yield_rate"] = panel["enrolled"] / panel["admits"]
    # guard against reporting errors that produce impossible ratios
    for col in ["admit_rate", "yield_rate"]:
        panel.loc[(panel[col] <= 0) | (panel[col] > 1), col] = np.nan
    panel["test_policy_label"] = panel["test_policy"].map(TEST_POLICY)
    cols = ["unitid", "year", "name", "state", "sector", "sector_label", "hbcu",
            "apps", "admits", "enrolled", "admit_rate", "yield_rate", "test_policy", "test_policy_label",
            "enroll_total", "enroll_ug", "enroll_grad", "enroll_ftft", "black_share"]
    return panel[cols].sort_values(["unitid", "year"]).reset_index(drop=True)


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p = build_panel()
    p.to_csv(PROCESSED / "panel.csv", index=False)
    print(p.shape, "HBCUs:", p.loc[p.hbcu == True, "unitid"].nunique())
