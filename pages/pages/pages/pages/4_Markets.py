from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_engine import (LOOKBACKS, MARKET_NAMES, fetch_market, market_moves, lookback_start,
                         fetch_headlines, ai_enabled, ai_market_summary)
from ui import chart, table, header

simple = header()
st.title("🌐 Markets")
st.caption("What happened across stocks, sectors, commodities and rates — refreshed through the day.")

with st.spinner("Loading market data…"):
    close = fetch_market()
if close.empty or "^GSPC" not in close.columns:
    st.error("Market data isn't available from Yahoo Finance right now. Please try again in a minute.")
    st.stop()

label = st.segmented_control("Look back over", list(LOOKBACKS), default="1 week", required=True)
mv = market_moves(close, label)
since = lookback_start(close.index, label)
st.caption(f"Changes from {since:%d %b %Y} to {close.index[-1]:%d %b %Y}.")


def pct(t):
    return mv.loc[t, "pct"] if t in mv.index else float("nan")


def mood(vix):
    if vix < 15:
        return "calm"
    if vix < 20:
        return "normal"
    if vix < 30:
        return "nervous"
    return "fearful"


# ── Headline numbers ──────────────────────────────────────────────────────────
k = st.columns(6)
for col, t in zip(k, ["^GSPC", "^IXIC", "^DJI", "GC=F", "CL=F"]):
    if t in mv.index:
        col.metric(MARKET_NAMES[t], f"{mv.loc[t, 'last']:,.2f}", f"{mv.loc[t, 'pct']:+.2%}")
if "^TNX" in mv.index:
    k[5].metric("US 10-yr yield", f"{mv.loc['^TNX', 'last']:.2f}%",
                f"{mv.loc['^TNX', 'points'] * 100:+.0f} bps", delta_color="inverse")

# ── Written recap (from the numbers, always available) ────────────────────────
sp, nq, dj, rut = pct("^GSPC"), pct("^IXIC"), pct("^DJI"), pct("^RUT")
sec = mv[mv["group"] == "Sectors"].sort_values("pct")
com = mv[mv["group"] == "Commodities"].sort_values("pct")
intl = mv[(mv["group"] == "Indices") & ~mv.index.isin(["^GSPC", "^IXIC", "^DJI", "^RUT"])].sort_values("pct")

lines = [f"Over the last **{label}**, the S&P 500 **{'rose' if sp >= 0 else 'fell'} {abs(sp):.1%}**."]
if pd.notna(nq) and pd.notna(dj):
    lead = ("the tech-heavy Nasdaq led" if nq > dj
            else "the Dow, full of older value-type companies, held up better")
    lines.append(f"The Nasdaq moved {nq:+.1%} and the Dow {dj:+.1%}, so {lead}.")
if pd.notna(rut):
    lines.append(f"Smaller companies (Russell 2000) {'outpaced' if rut > sp else 'lagged'} big ones at {rut:+.1%}.")
if len(sec):
    lines.append(f"Best sector: **{sec.iloc[-1]['name']}** ({sec.iloc[-1]['pct']:+.1%}); "
                 f"weakest: **{sec.iloc[0]['name']}** ({sec.iloc[0]['pct']:+.1%}).")
if len(com):
    big_t = com["pct"].abs().idxmax()
    others = [f"{n} {pct(t):+.1%}" for t, n in [("GC=F", "gold"), ("CL=F", "oil")] if t != big_t and t in mv.index]
    lines.append(f"In commodities, **{com.loc[big_t, 'name'].lower()}** moved the most ({com.loc[big_t, 'pct']:+.1%})"
                 + (f"; {', '.join(others)}." if others else "."))
if "^TNX" in mv.index:
    bps = mv.loc["^TNX", "points"] * 100
    lines.append(f"The 10-year Treasury yield {'rose' if bps > 0 else 'fell'} {abs(bps):.0f} basis points to "
                 f"{mv.loc['^TNX', 'last']:.2f}% — {'higher borrowing costs, usually a headwind for growth stocks' if bps > 0 else 'cheaper borrowing, usually a tailwind for stocks'}.")
if "^VIX" in mv.index:
    v = mv.loc["^VIX", "last"]
    lines.append(f"The VIX 'fear gauge' is at {v:.1f}, so investors look **{mood(v)}**.")
if len(intl):
    lines.append(f"Abroad, **{intl.iloc[-1]['name']}** did best ({intl.iloc[-1]['pct']:+.1%}) and "
                 f"**{intl.iloc[0]['name']}** worst ({intl.iloc[0]['pct']:+.1%}).")

d = st.session_state.get("portfolio_data")
if d is not None:
    pr = d["port_ret"].loc[since + pd.Timedelta(days=1):]
    if len(pr):
        p_ret = (1 + pr).prod() - 1
        lines.append(f"**Your portfolio** returned {p_ret:+.1%} over the same period, "
                     f"{'ahead of' if p_ret > sp else 'behind'} the S&P 500.")

headlines = fetch_headlines("SPY", 8)

st.subheader("Recap")
ai_text = None
if ai_enabled():
    facts = "\n".join(f"{r['name']}: {r['pct']:+.2%}" + (f" (level {r['last']:.2f})" if t in ("^TNX", "^VIX") else "")
                      for t, r in mv.iterrows())
    with st.spinner("Writing summary…"):
        ai_text = ai_market_summary(label, facts, tuple(h["title"] for h in headlines), str(date.today()))
if ai_text:
    st.info(ai_text)
    st.caption("✨ Written by AI (Claude) from the numbers and headlines on this page — it can make mistakes.")
    with st.expander("Show the number-by-number recap"):
        st.markdown("  \n".join(lines))
else:
    st.info("  \n".join(lines))

# ── Sectors & everything else ─────────────────────────────────────────────────
a, b = st.columns([3, 2])
with a:
    s = sec.sort_values("pct")
    fig = go.Figure(go.Bar(y=s["name"], x=s["pct"] * 100, orientation="h",
                           marker_color=["#1D9E75" if v >= 0 else "#D85A30" for v in s["pct"]],
                           text=[f"{v:+.1%}" for v in s["pct"]], textposition="outside"))
    fig.update_layout(title=f"Sectors — last {label}", xaxis_ticksuffix="%", showlegend=False)
    chart(fig, height=420)
with b:
    st.markdown("**Latest headlines**")
    if headlines:
        for h in headlines:
            when = f" · {h['time']:%d %b}" if h["time"] is not None and not pd.isna(h["time"]) else ""
            title = f"[{h['title']}]({h['url']})" if h["url"] else h["title"]
            st.markdown(f"- {title}  \n  <span style='opacity:.6;font-size:.85em'>{h['source']}{when}</span>",
                        unsafe_allow_html=True)
    else:
        st.caption("Headlines aren't available right now.")

st.subheader("Everything we track")
grp = st.segmented_control("Group", ["Indices", "Sectors", "Commodities", "Rates & risk"], default="Indices",
                           required=True, label_visibility="collapsed")
tbl = mv[mv["group"] == grp].sort_values("pct", ascending=False)
table(pd.DataFrame({"Name": tbl["name"], "Latest": tbl["last"], f"Change ({label})": tbl["pct"]})
      .style.format({"Latest": "{:,.2f}", f"Change ({label})": "{:+.2%}"}), hide_index=True)

# Trend chart for the S&P 500 (zoomable, follows the 📅 Charts control)
spx = close["^GSPC"].dropna()
fig = go.Figure(go.Scatter(x=spx.index, y=spx, line=dict(color="#7F77DD", width=2)))
fig.add_vrect(x0=since, x1=spx.index[-1], fillcolor="rgba(127,119,221,0.10)", line_width=0)
fig.update_layout(title="S&P 500 — shaded area is the look-back period", showlegend=False)
chart(fig, height=320)
st.caption("Market data from Yahoo Finance; headlines from Yahoo Finance news. Not investment advice.")
