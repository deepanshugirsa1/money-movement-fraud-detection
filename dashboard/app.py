"""Fraud and customer impact dashboard. Reads the committed results, so it needs no Spark run."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ART = Path(__file__).resolve().parents[1] / "artifacts"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

st.set_page_config(page_title="Money movement fraud", layout="wide")
report = json.loads((ART / "report.json").read_text())
weekly = pd.read_csv(ART / "mart_weekly.csv", parse_dates=["week"])
rule = pd.read_csv(ART / "mart_rule_performance.csv")
types = pd.read_csv(ART / "mart_fraud_type.csv")
cases = json.loads((ART / "cases_sample.json").read_text())
start, tuned = (report["score"]["holdout"][k] for k in ("starting", "tuned"))


def name(s):
    return s.str.replace("_", " ").str.capitalize()


def style(chart, height=260):
    return (chart.properties(height=height).configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor="#c2c2c2", tickColor="#c2c2c2",
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelLimit=220)
            .configure_legend(labelColor=MUTED, title=None, orient="top", labelFontSize=12))


st.title("Money movement fraud")
st.caption(f"Synthetic data, {report['data']['events_total']:,} events. Results are for the last 60 days, "
           "which were not used to choose thresholds.")

a, b, c, d = st.columns(4)
a.metric("Good withdrawals held, per 1,000", f"{tuned['good_held_per_1000']:.1f}",
         f"{tuned['good_held_per_1000'] - start['good_held_per_1000']:.1f} vs starting rules", delta_color="inverse")
b.metric("Fraud dollars stopped", f"{tuned['usd_recall']:.1%}",
         f"{100 * (tuned['usd_recall'] - start['usd_recall']):.1f} points vs starting rules")
c.metric("Holds that were really fraud", f"{tuned['precision']:.1%}",
         f"{100 * (tuned['precision'] - start['precision']):+.1f} points vs starting rules")
d.metric("Net dollars kept", f"${tuned['net_usd'] / 1e6:.2f}M",
         f"+${(tuned['net_usd'] - start['net_usd']) / 1e6:.2f}M vs starting rules")

left, right = st.columns(2)
with left:
    st.subheader("Good withdrawals held each week")
    w = weekly.melt("week", ["good_held_per_1000_start", "good_held_per_1000"], "set", "rate")
    w["set"] = w["set"].map({"good_held_per_1000_start": "Starting rules", "good_held_per_1000": "Tuned rules"})
    st.altair_chart(style(alt.Chart(w).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=45)).encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(format="%b %d", grid=False, tickCount=8)),
        y=alt.Y("rate:Q", title="Held per 1,000 good withdrawals"),
        color=alt.Color("set:N", scale=alt.Scale(domain=["Starting rules", "Tuned rules"], range=[ORANGE, BLUE])),
        tooltip=[alt.Tooltip("week:T", title="Week of"), alt.Tooltip("set:N", title="Rules"),
                 alt.Tooltip("rate:Q", title="Held per 1,000", format=".1f")])), width="stretch")
with right:
    st.subheader("Fraud dollars stopped, by pattern")
    t = types.assign(pattern=name(types.fraud_type))
    base = alt.Chart(t).encode(y=alt.Y("pattern:N", title=None, sort="-x"),
                               x=alt.X("usd_recall:Q", title="Share of fraud dollars stopped",
                                       axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1.08], nice=False)))
    st.altair_chart(style(base.mark_bar(color=BLUE, size=22, cornerRadiusEnd=4).encode(
        tooltip=[alt.Tooltip("pattern:N", title="Pattern"), alt.Tooltip("withdrawals:Q", title="Withdrawals"),
                 alt.Tooltip("usd:Q", title="Fraud dollars", format="$,.0f"),
                 alt.Tooltip("usd_recall:Q", title="Stopped", format=".1%")])
        + base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text=alt.Text("usd_recall:Q", format=".0%"))),
        width="stretch")

st.subheader("What each rule earns")
r = rule[rule.period == "holdout"].assign(Rule=lambda x: name(x.rule))
st.dataframe(r[["Rule", "held", "precision", "recall", "good_held", "fraud_usd_stopped", "fraud_only_this_rule"]].rename(
    columns={"held": "Held", "precision": "Really fraud", "recall": "Share of fraud caught",
             "good_held": "Good withdrawals held",
             "fraud_usd_stopped": "Fraud dollars stopped", "fraud_only_this_rule": "Caught by no other rule"}),
    hide_index=True, width="stretch", column_config={
        "Really fraud": st.column_config.NumberColumn(format="percent"),
        "Share of fraud caught": st.column_config.NumberColumn(format="percent"),
        "Fraud dollars stopped": st.column_config.NumberColumn(format="dollar")})
st.caption("A withdrawal can trip more than one rule, so columns do not add up to the total.")

st.subheader("Cases waiting for a person")
pick = st.selectbox("Case", [f"{x['case_id']}: {x['accounts']} account(s), ${x['total_usd']:,.0f}" for x in cases])
case = next(x for x in cases if x["case_id"] == pick.split(":")[0])
st.markdown(case["summary"].replace("$", "\\$").replace("\n", "  \n"))
with st.expander("Evidence behind the summary"):
    st.json(case["evidence"])
