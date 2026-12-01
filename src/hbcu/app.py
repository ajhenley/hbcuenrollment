"""Streamlit dashboard for the HBCU demand analysis.

Reads the report datasets written by ``hbcu.export`` (reports/data/*.json) and
renders them as an interactive dashboard. Run with:

    streamlit run src/hbcu/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "reports" / "data"

GROUPS = ["HBCU", "Matched peers", "All non-HBCU 4-year"]
COLOR = {"HBCU": "#1D4ED8", "Matched peers": "#EA580C", "All non-HBCU 4-year": "#64748B"}
GRID = "#E2E8F0"
REF = "#94A3B8"

OUTCOME_LABEL = {
    "enrolled": "First-time enrolled (log)", "apps": "Applications (log)",
    "admits": "Admits (log)", "admit_rate": "Admit rate", "yield_rate": "Yield",
}
SPEC_LABEL = {
    "peers": "Matched peers", "peers_testctrl": "Matched peers, test-policy control",
    "all": "All non-HBCU 4-year", "drop_anomalies": "Matched peers, without flagged HBCUs",
    "drop_top5": "Matched peers, without top-5 contributors",
}


@st.cache_data
def load(name: str) -> pd.DataFrame:
    """Load one report dataset as a DataFrame."""
    return pd.DataFrame(json.loads((DATA / f"{name}.json").read_text())["rows"])


# ---- formatting helpers ------------------------------------------------------

def pct(x: float, signed: bool = False, dp: int = 0) -> str:
    return f"{x * 100:+.{dp}f}%" if signed else f"{x * 100:.{dp}f}%"


def layout(fig: go.Figure, height: int = 300, ylab: str = "") -> go.Figure:
    """Apply the shared, Streamlit-friendly chart style."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", size=13, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, tickformat="d",
                     linecolor=GRID, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, title=ylab)
    return fig


def group_lines(df: pd.DataFrame, field: str, groups=GROUPS, pct_axis: bool = False,
                ref: float | None = None, ylab: str = "") -> go.Figure:
    """Line chart with one trace per group over years."""
    fig = go.Figure()
    for g in groups:
        d = df[df["group"] == g].sort_values("year")
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["year"], y=d[field], name="HBCUs" if g == "HBCU" else g,
            mode="lines+markers", line=dict(color=COLOR[g], width=2.5),
            marker=dict(size=5),
            hovertemplate="%{y}<extra></extra>" if not pct_axis else "%{y:.1%}<extra></extra>",
        ))
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color=REF, dash="dot", width=1))
    layout(fig, ylab=ylab)
    if pct_axis:
        fig.update_yaxes(tickformat=".0%")
    return fig


# ---- page --------------------------------------------------------------------

st.set_page_config(page_title="HBCU Demand, 2014–2023", page_icon="🎓", layout="wide")

funnel = load("funnel")
head = funnel[funnel["group"].isin(GROUPS)]


def headline(group: str, year: int, col: str) -> float:
    row = head[(head["group"] == group) & (head["year"] == year)]
    return float(row[col].iloc[0]) if not row.empty else float("nan")


# -- sidebar --
with st.sidebar:
    st.title("HBCU Demand")
    st.caption("Applications, admissions, yield and enrollment at Historically "
               "Black Colleges and Universities, 2014–2023.")
    st.markdown("---")
    st.markdown(
        "**Source.** IPEDS complete data files (NCES): ADM 2014–2023, "
        "EF A 2010–2023, HD 2010–2023.\n\n"
        "**Sample.** Balanced panel of public and private nonprofit 4-year "
        "institutions reporting their full admissions funnel every year: "
        "58 HBCUs, 129 matched peers, 1,351 other 4-year institutions."
    )
    st.warning("Fall 2023 is the latest IPEDS year and NCES still marks it "
               "provisional. It drives most of the application surge.")
    st.caption("Built entirely from public data and fully reproducible.")

# -- header + headline metrics --
st.title("HBCU Demand, 2014–2023")
apps_chg = headline("HBCU", 2023, "apps") / headline("HBCU", 2019, "apps") - 1
enr_chg = headline("HBCU", 2023, "enrolled") / headline("HBCU", 2019, "enrolled") - 1
peer_apps = headline("Matched peers", 2023, "apps") / headline("Matched peers", 2019, "apps") - 1
peer_enr = headline("Matched peers", 2023, "enrolled") / headline("Matched peers", 2019, "enrolled") - 1

st.markdown(
    f"Applications to HBCUs rose **{pct(apps_chg, signed=True)}** from fall 2019 to fall 2023, "
    f"against **{pct(peer_apps, signed=True)}** at matched peers. First-time enrollment rose "
    f"**{pct(enr_chg, signed=True)}** while peers changed by **{pct(peer_enr, signed=True, dp=1)}**."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Applications, 2023", f"{headline('HBCU', 2023, 'apps'):,.0f}",
          f"{pct(apps_chg, signed=True)} vs 2019")
c2.metric("First-time enrolled, 2023", f"{headline('HBCU', 2023, 'enrolled'):,.0f}",
          f"{pct(enr_chg, signed=True)} vs 2019")
ar19, ar23 = headline("HBCU", 2019, "admit_rate"), headline("HBCU", 2023, "admit_rate")
c3.metric("Admit rate, 2023", pct(ar23, dp=1), f"{(ar23 - ar19) * 100:+.1f} pts vs 2019")
yd19, yd23 = headline("HBCU", 2019, "yield_rate"), headline("HBCU", 2023, "yield_rate")
c4.metric("Yield, 2023", pct(yd23, dp=1), f"{(yd23 - yd19) * 100:+.1f} pts vs 2019",
          delta_color="inverse")

st.markdown("<br>", unsafe_allow_html=True)

tabs = st.tabs([
    "Funnel", "Decomposition", "Event study", "Concentration",
    "Enrollment", "Forecast", "Institutions", "Methods",
])

# ---- Funnel ----
with tabs[0]:
    st.subheader("The admissions funnel, 2014–2023")
    st.write("Applications and first-time enrollment are indexed to fall 2019 = 100 so "
             "groups of very different size share an axis. Admit rate and yield are pooled "
             "across institutions (ratio of sums).")
    a, b = st.columns(2)
    with a:
        st.markdown("**Applications (2019 = 100)**")
        st.plotly_chart(group_lines(funnel, "apps_idx", ref=100), width="stretch")
        st.markdown("**Admit rate**")
        st.plotly_chart(group_lines(funnel, "admit_rate", pct_axis=True), width="stretch")
    with b:
        st.markdown("**First-time enrolled (2019 = 100)**")
        st.plotly_chart(group_lines(funnel, "enrolled_idx", ref=100), width="stretch")
        st.markdown("**Yield**")
        st.plotly_chart(group_lines(funnel, "yield_rate", pct_axis=True), width="stretch")
    st.caption("Yield fell in every group as students sent more applications each. HBCU yield "
               "fell from a lower base, so the same admitted class now produces fewer enrollees "
               "per admit.")

# ---- Decomposition ----
with tabs[1]:
    st.subheader("Where the first-time enrollment change came from")
    st.write("First-time enrollment = applications × admit rate × yield, so its log change splits "
             "exactly into those three parts. Bars are in log points (100 × log change).")
    dec = load("decomposition")
    period = st.selectbox("Period", sorted(dec["period"].unique(), reverse=True),
                          format_func=lambda p: p.replace("-", " to "))
    comps = ["Applications", "Admit rate", "Yield", "First-time enrolled"]
    fig = go.Figure()
    for g in ["HBCU", "Matched peers"]:
        d = dec[(dec["period"] == period) & (dec["group"] == g)].set_index("component")
        vals = [d.loc[c, "log_change"] * 100 if c in d.index else None for c in comps]
        fig.add_trace(go.Bar(y=comps, x=vals, name="HBCUs" if g == "HBCU" else g,
                             orientation="h", marker_color=COLOR[g],
                             hovertemplate="%{x:+.1f} log pts<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=REF, width=1))
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(layout(fig, height=360, ylab=""), width="stretch")
    st.caption("From 2019 to 2023 HBCUs converted application growth into enrollment growth, with "
               "yield losses absorbing part of it. Peers grew applications less and offset falling "
               "yield by admitting a larger share.")

# ---- Event study ----
with tabs[2]:
    st.subheader("Relative to matched peers, HBCUs gained first-time students")
    st.write("Each point is the HBCU-specific change since fall 2019 from a two-way fixed-effects "
             "regression (institution and year effects), with a 95% interval clustered by institution.")
    es = load("event_study")
    oc1, oc2 = st.columns(2)
    outcome = oc1.selectbox("Outcome", list(OUTCOME_LABEL), format_func=OUTCOME_LABEL.get)
    specs = [s for s in SPEC_LABEL if s in set(es["spec"])]
    spec = oc2.selectbox("Comparison", specs, format_func=SPEC_LABEL.get)
    d = es[(es["outcome"] == outcome) & (es["spec"] == spec)].sort_values("year")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["year"], y=d["coef"], mode="markers", marker=dict(color=COLOR["HBCU"], size=8),
        error_y=dict(type="data", symmetric=False, array=d["hi"] - d["coef"],
                     arrayminus=d["coef"] - d["lo"], color=COLOR["HBCU"], thickness=1.5),
        name="Estimate", hovertemplate="%{x}: %{y:+.2f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=REF, width=1))
    fig.add_vline(x=2019, line=dict(color=REF, dash="dot", width=1))
    st.plotly_chart(layout(fig, height=360,
                           ylab="log points" if "rate" not in outcome else "proportion points"),
                    width="stretch")
    if not d.empty:
        r = d.iloc[0]
        st.caption(f"{int(r['n_inst'])} institutions; joint test that all pre-2019 estimates are "
                   f"zero: p = {r['pretrend_p']:.3f}.")
    st.markdown("**Fall 2023 estimate across specifications**")
    order = ["peers", "peers_testctrl", "all", "drop_anomalies", "drop_top5"]
    r23 = es[(es["year"] == 2023) & (es["outcome"].isin(["apps", "enrolled"]))].copy()
    r23["Specification"] = r23["spec"].map(SPEC_LABEL)
    r23["Outcome"] = r23["outcome"].map({"apps": "Applications", "enrolled": "First-time enrolled"})
    r23 = r23.sort_values("spec", key=lambda s: s.map({v: i for i, v in enumerate(order)}))
    st.dataframe(
        r23[["Specification", "Outcome", "coef", "lo", "hi", "pretrend_p", "n_inst"]].rename(
            columns={"coef": "Estimate", "lo": "CI low", "hi": "CI high",
                     "pretrend_p": "Pre-trend p", "n_inst": "Institutions"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f")
                       for c in ["Estimate", "CI low", "CI high", "Pre-trend p"]})

# ---- Concentration ----
with tabs[3]:
    st.subheader("The surge is broad, but a few campuses carry the pooled total")
    summ = load("summary")

    def sval(metric_sub, group="HBCU"):
        m = summ[summ["metric"].str.contains(metric_sub) & (summ["group"] == group)]
        return float(m["value"].iloc[0]) if not m.empty else float("nan")

    n_grow = int(sval("more applications in 2023"))
    n_tot = int(sval("HBCUs in balanced funnel"))
    k1, k2, k3 = st.columns(3)
    k1.metric("HBCUs with more apps than 2019", f"{n_grow} of {n_tot}")
    k2.metric("Median HBCU application growth", pct(sval("Median institution growth in applications")))
    k3.metric("Top-5 share of pooled growth", pct(sval("top 5 institutions")))
    conc = load("concentration").sort_values("change", ascending=True)
    fig = go.Figure(go.Bar(
        y=conc["name"], x=conc["change"], orientation="h", marker_color=COLOR["HBCU"],
        hovertemplate="%{y}<br>+%{x:,.0f} applications<extra></extra>"))
    st.plotly_chart(layout(fig, height=max(320, 26 * len(conc))), width="stretch")
    st.caption("Largest contributors to the 2019–2023 increase in HBCU applications.")

# ---- Enrollment ----
with tabs[4]:
    st.subheader("Total fall enrollment has barely moved")
    st.write("The first-time gains have not yet shown up in headcount. Larger entering classes take "
             "four or more years to work through, so headcount lags the funnel.")
    enr = load("enrollment")
    st.plotly_chart(
        group_lines(enr, "enroll_total_idx", groups=["HBCU", "All non-HBCU 4-year"], ref=100),
        width="stretch")
    st.caption("Total fall enrollment indexed to 2019 = 100, 2010–2023.")

# ---- Forecast ----
with tabs[5]:
    st.subheader("Forecast to fall 2026")
    st.write("Each series is forecast on the log scale with the model that did best in a "
             "rolling-origin backtest. With 10–14 annual points, the intervals carry the message.")
    fc = load("forecast")
    series_opts = fc[["series", "label"]].drop_duplicates()
    series = st.selectbox("Series", series_opts["series"],
                          format_func=lambda s: series_opts.set_index("series").loc[s, "label"])
    d = fc[fc["series"] == series].sort_values("year")
    act = d[d["kind"] == "actual"]
    fore = d[d["kind"] == "forecast"]
    # connect the forecast line to the last actual point
    bridge = pd.concat([act.tail(1), fore])
    fig = go.Figure()
    for lo, hi, op in [("lo95", "hi95", 0.12), ("lo80", "hi80", 0.20)]:
        fig.add_trace(go.Scatter(x=list(fore["year"]) + list(fore["year"][::-1]),
                                 y=list(fore[hi]) + list(fore[lo][::-1]), fill="toself",
                                 fillcolor=f"rgba(29,78,216,{op})", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=act["year"], y=act["value"], mode="lines+markers", name="Actual",
                             line=dict(color=COLOR["HBCU"], width=2.5), marker=dict(size=5),
                             hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=bridge["year"], y=bridge["value"], mode="lines", name="Forecast",
                             line=dict(color=COLOR["HBCU"], width=2.5, dash="dash"),
                             hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    st.plotly_chart(layout(fig, height=360), width="stretch")
    if not fore.empty:
        st.caption(f"Model chosen by backtest: **{fore['model'].iloc[0].replace('_', ' ')}**. "
                   "Shaded bands are 80% and 95% intervals.")
    st.markdown("**Backtest: mean absolute percentage error by model**")
    bt = load("backtest")
    bt = bt[bt["series"] == series]
    pv = bt.pivot_table(index=["model", "chosen"], columns="h", values="mape").reset_index()
    pv.columns = ["Model", "chosen"] + [f"MAPE h={h}" for h in pv.columns[2:]]
    pv["Used"] = pv.pop("chosen").map({True: "✓", False: ""})
    st.dataframe(pv, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f%%")
                                for c in pv.columns if c.startswith("MAPE")})

# ---- Institutions ----
with tabs[6]:
    st.subheader("Institutions in the funnel panel")
    inst = load("institutions")
    q = st.text_input("Filter by name or state", "")
    if q:
        m = inst["name"].str.contains(q, case=False) | inst["state"].str.contains(q.upper())
        inst = inst[m]
    show = inst[["name", "state", "sector_label", "apps_2019", "apps_2023",
                 "growth_19_23", "admit_rate", "yield_rate", "enrolled", "enroll_total"]]
    show = show.rename(columns={
        "name": "Institution", "state": "State", "sector_label": "Sector",
        "apps_2019": "Apps 2019", "apps_2023": "Apps 2023", "growth_19_23": "Change",
        "admit_rate": "Admit rate", "yield_rate": "Yield", "enrolled": "First-time",
        "enroll_total": "Total"})
    st.dataframe(
        show.sort_values("Change", ascending=False), hide_index=True, width="stretch",
        height=560,
        column_config={
            "Apps 2019": st.column_config.NumberColumn(format="%d"),
            "Apps 2023": st.column_config.NumberColumn(format="%d"),
            "First-time": st.column_config.NumberColumn(format="%d"),
            "Total": st.column_config.NumberColumn(format="%d"),
            "Change": st.column_config.NumberColumn(format="percent"),
            "Admit rate": st.column_config.NumberColumn(format="percent"),
            "Yield": st.column_config.NumberColumn(format="percent")})
    st.caption("Rates and enrollment are for fall 2023.")

# ---- Methods ----
with tabs[7]:
    st.subheader("Data, methods and limitations")
    st.markdown(
        "**Data.** IPEDS complete data files from NCES: Admissions (ADM, 2014–2023), Fall "
        "Enrollment part A (EF A, 2010–2023) and the Institutional Characteristics directory "
        "(HD, 2010–2023). An institution counts as an HBCU if HD flags it in any year. Only "
        "values IPEDS marks as *reported* are used; imputed and not-applicable values are "
        "treated as missing. Revised files are used where NCES has published them.\n\n"
        "**Peer matching.** Each HBCU is matched, with replacement, to its three nearest "
        "non-HBCU institutions in the same sector by Euclidean distance on standardized 2019 "
        "log applications, admit rate, yield, log enrollment, and 2014–2019 log application "
        "growth. Balance after matching (standardized mean differences) is below 0.15 on all "
        "features.\n\n"
        "**Event study.** `y_it = a_i + g_t + Σ_k b_k·HBCU_i·1[t=k] + e_it`, with fall 2019 "
        "omitted, OLS with institution and year fixed effects, SEs clustered by institution. "
        "A variant adds a test-optional indicator. The design is descriptive, not causal.\n\n"
        "**Forecasts.** Four models on log levels (naive, drift, damped trend, linear). Each "
        "series uses the model with the lowest mean 1- and 2-step MAPE in a rolling-origin "
        "backtest, a rule fixed before looking at the forecasts."
    )
    st.markdown("**Peer balance (standardized mean differences)**")
    bal = load("balance")
    st.dataframe(bal, hide_index=True, width="stretch")
    st.markdown("**Limitations**")
    st.markdown(
        "- Fall 2023 is provisional and supplies most of the application surge.\n"
        "- Applications count forms submitted, not applicants; joining the Common App and fee "
        "waivers inflate counts.\n"
        "- Institution-level reporting is noisy; 31 HBCU institution-years show reversing swings "
        "above 40% (kept in the main results, dropped in a robustness check).\n"
        "- With 10–14 annual observations, forecast intervals are wide by necessity."
    )
    st.markdown("**Reproduce**")
    st.code("pip install -e .[dashboard]\n"
            "PYTHONPATH=src python -m hbcu.run      # download, build panel, estimate\n"
            "PYTHONPATH=src python -m hbcu.export   # write report datasets\n"
            "streamlit run src/hbcu/app.py          # this dashboard", language="bash")
