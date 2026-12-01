"""Nearest-neighbour peer matching on pre-period (2014-2019) characteristics."""
from __future__ import annotations

import numpy as np
import pandas as pd

MATCH_FEATURES = ["log_apps_2019", "admit_rate_2019", "yield_rate_2019", "log_enroll_2019", "apps_growth_14_19"]


def match_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.set_index(["unitid", "year"])
    y19 = p.xs(2019, level="year")
    y14 = p.xs(2014, level="year")
    f = pd.DataFrame({
        "log_apps_2019": np.log(y19["apps"]),
        "admit_rate_2019": y19["admit_rate"],
        "yield_rate_2019": y19["yield_rate"],
        "log_enroll_2019": np.log(y19["enroll_total"]),
        "apps_growth_14_19": np.log(y19["apps"] / y14.reindex(y19.index)["apps"]),
    })
    meta = y19[["sector", "hbcu", "name"]]
    return f.join(meta).dropna()


def nearest_peers(features: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Match each HBCU to its k nearest non-HBCU neighbours within the same sector.

    Distance is Euclidean on features standardised by the pooled SD. Matching is with
    replacement (a peer may serve several HBCUs). Returns one row per (hbcu, peer) pair.
    """
    X = features[MATCH_FEATURES]
    Z = (X - X.mean()) / X.std(ddof=0)
    treated = features[features["hbcu"] == True]
    rows = []
    for uid, t in treated.iterrows():
        pool = features[(features["hbcu"] != True) & (features["sector"] == t["sector"])]
        dist = np.sqrt(((Z.loc[pool.index] - Z.loc[uid]) ** 2).sum(axis=1)).nsmallest(k)
        for rank, (pid, dval) in enumerate(dist.items(), 1):
            rows.append({"hbcu_unitid": uid, "peer_unitid": pid, "rank": rank, "distance": dval})
    return pd.DataFrame(rows)


def balance_table(features: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean differences before and after matching."""
    t = features.loc[features["hbcu"] == True, MATCH_FEATURES]
    allc = features.loc[features["hbcu"] != True, MATCH_FEATURES]
    peers = features.loc[pairs["peer_unitid"], MATCH_FEATURES]  # with replacement => weighted
    sd = np.sqrt((t.var() + allc.var()) / 2)
    return pd.DataFrame({
        "hbcu_mean": t.mean(),
        "all_nonhbcu_mean": allc.mean(),
        "peer_mean": peers.mean(),
        "smd_before": (t.mean() - allc.mean()) / sd,
        "smd_after": (t.mean() - peers.mean()) / sd,
    })
