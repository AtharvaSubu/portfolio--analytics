"""Shared header, chart helpers and plain-English scoring used by every page."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st


PERIODS = {"1M": 1, "3M": 3, "6M": 6, "YTD": "ytd", "1Y": 12, "3Y": 36, "All": None, "Custom": "custom"}


def view_from(last_date=None):
    """Start date for charts, from the 📅 control in the header (None = show everything)."""
    p = st.session_state.get("period", "All")
    today = pd.Timestamp(last_date or pd.Timestamp.today()).normalize()
    v = PERIODS.get(p)
    if v is None:
        return None
    if v == "ytd":
        return pd.Timestamp(year=today.year, month=1, day=1)
    if v == "custom":
        return st.session_state.get("custom_from")
    return today - pd.DateOffset(months=v)


def _is_dates(x):
    if x is None or len(x) == 0:
        return False
    arr = np.asarray(x)
    if arr.dtype.kind == "M":
        return True
    return isinstance(arr[0], (pd.Timestamp, datetime, date, np.datetime64))


def _apply_window(fig):
    """Zoom every time-series chart to the chosen period and rescale the y-axis to fit."""
    traces = [t for t in fig.data if _is_dates(getattr(t, "x", None))]
    if not traces:
        return
    last = max(pd.to_datetime(np.asarray(t.x)).max() for t in traces)
    start = view_from(last)
    if start is None:
        return
    fig.update_xaxes(range=[start, last])
    if fig.layout.yaxis.range is not None:
        return
    lo, hi = np.inf, -np.inf
    for t in traces:
        x = pd.to_datetime(np.asarray(t.x))
        y = pd.to_numeric(pd.Series(np.asarray(t.y)), errors="coerce").values
        vis = y[(x >= start) & ~np.isnan(y)]
        if len(vis):
            lo, hi = min(lo, vis.min()), max(hi, vis.max())
        if getattr(t, "fill", None) in ("tozeroy", "tonexty"):
            lo, hi = min(lo, 0), max(hi, 0)
    if np.isfinite(lo) and np.isfinite(hi):
        pad = (hi - lo) * 0.06 or abs(hi) * 0.05 or 1
        fig.update_yaxes(range=[lo - pad, hi + pad])


CHART_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,  # keeps normal page scrolling on laptops
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def chart(fig, height=None, window=True):
    """Full-width Plotly chart with zoom buttons and the header's date period applied
    (window=False for charts of the future, like the Monte Carlo fan)."""
    if height:
        fig.update_layout(height=height)
    fig.update_layout(margin=dict(l=50, r=20, t=40, b=40), dragmode="zoom")
    if window:
        _apply_window(fig)
    try:
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)


def table(df, **kwargs):
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


# ── Header: ticker bar + controls, shown at the top of every page ─────────────
def _fmt_price(sym, p):
    if sym == "^TNX":
        return f"{p:.2f}%"
    return f"{p:,.0f}" if p >= 1000 else f"{p:,.2f}"


def ticker_tape(rows):
    if not rows:
        return
    items = "".join(
        f"<span class='tt-item'><b>{r['name']}</b> {_fmt_price(r['symbol'], r['price'])} "
        f"<span class='{'tt-up' if r['change'] >= 0 else 'tt-down'}'>"
        f"{'▲' if r['change'] >= 0 else '▼'} {abs(r['change']):.2%}</span></span>"
        for r in rows
    )
    st.markdown(f"""
<style>
.tt-wrap {{ overflow:hidden; white-space:nowrap; border-top:1px solid rgba(128,128,128,.25);
           border-bottom:1px solid rgba(128,128,128,.25); padding:6px 0; margin:-1rem 0 .5rem 0;
           font-size:.85rem; }}
.tt-track {{ display:inline-block; animation: tt-scroll {max(30, len(rows) * 4)}s linear infinite; }}
.tt-wrap:hover .tt-track {{ animation-play-state: paused; }}
.tt-item {{ margin-right:2.2rem; }}
.tt-up {{ color:#1D9E75; }} .tt-down {{ color:#D85A30; }}
@keyframes tt-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
@media (prefers-reduced-motion: reduce) {{ .tt-track {{ animation: none; }} }}
</style>
<div class="tt-wrap"><div class="tt-track">{items}{items}</div></div>
""", unsafe_allow_html=True)


def header():
    """Ticker bar, current portfolio, display mode and chart period. Returns simple_mode."""
    from data_engine import fetch_tape  # local import keeps ui.py light
    d = st.session_state.get("portfolio_data")
    extra = tuple(d["tickers"]) if d else ()
    ticker_tape(fetch_tape(extra))

    left, mid, right = st.columns([5, 2, 2], vertical_alignment="center")
    with left:
        if d:
            st.caption("**Portfolio:** " + " · ".join(f"{t} {w:.0%}" for t, w in zip(d["tickers"], d["weights"])))
        else:
            st.caption("No portfolio yet — add one on **Home**.")
    with mid:
        simple_now = st.session_state.get("simple_mode", True)
        choice = st.segmented_control(
            "Display", ["Plain English", "Advanced"], default="Plain English" if simple_now else "Advanced",
            label_visibility="collapsed",
        )
        if choice:
            st.session_state["simple_mode"] = choice == "Plain English"
    with right:
        period = st.session_state.get("period", "All")
        with st.popover(f"📅 Charts: {period}", width="stretch"):
            pick = st.segmented_control("Show charts from", list(PERIODS), default=period)
            if pick:
                st.session_state["period"] = pick
            if st.session_state.get("period") == "Custom":
                today = date.today()
                cur = st.session_state.get("custom_from") or pd.Timestamp(today.year - 1, today.month, 1)
                months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                years = list(range(today.year - 5, today.year + 1))
                c1, c2 = st.columns(2)
                m = c1.selectbox("Month", months, index=cur.month - 1)
                y = c2.selectbox("Year", years, index=years.index(cur.year) if cur.year in years else 0)
                st.session_state["custom_from"] = pd.Timestamp(y, months.index(m) + 1, 1)
            st.caption("Applies to every time chart in the app. You can also drag across any chart "
                       "to zoom in, and double-click to zoom back out.")
    return st.session_state.get("simple_mode", True)


def sidebar():  # kept so older page files still work
    return header()


def need_portfolio():
    d = st.session_state.get("portfolio_data")
    if d is None:
        st.info("Go to **Home** (top menu), enter your holdings and click **Analyze portfolio** first.")
        st.stop()
    return d


# ── Plain-English scores ──────────────────────────────────────────────────────
def sharpe_label(s):
    for cut, lbl, sc in [(2, "Exceptional", 10), (1.5, "Excellent", 9), (1, "Good", 7),
                         (0.5, "Fair", 5), (0, "Poor", 3)]:
        if s > cut:
            return lbl, sc
    return "Very poor", 1


def var_label(v):
    p = abs(v)
    for cut, lbl, sc in [(0.03, "Very low risk", 10), (0.05, "Low risk", 8),
                         (0.08, "Moderate risk", 6), (0.12, "High risk", 4)]:
        if p < cut:
            return lbl, sc
    return "Very high risk", 2


def dd_label(dd):
    p = abs(dd)
    for cut, lbl, sc in [(0.10, "Minimal", 10), (0.20, "Manageable", 8),
                         (0.35, "Significant", 5), (0.50, "Severe", 3)]:
        if p < cut:
            return lbl, sc
    return "Extreme", 1


def beta_label(b):
    if b > 1.2:
        return "Amplifies market moves"
    if b < 0.8:
        return "Defensive vs the market"
    return "Moves with the market"
