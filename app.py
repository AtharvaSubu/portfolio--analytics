import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_engine import load_portfolio_data, search_symbols, COMMODITIES
from ui import chart, header, sharpe_label, var_label, dd_label, table, view_from
from pathlib import Path


EXAMPLES = {
    "🖥️ Big Tech":        {"AAPL": 25, "MSFT": 25, "NVDA": 20, "GOOGL": 15, "AMZN": 15},
    "⚖️ Balanced ETFs":   {"VTI": 40, "VXUS": 20, "BND": 30, "GLD": 10},
    "💰 Dividend payers": {"KO": 20, "PG": 20, "JNJ": 20, "PEP": 20, "VZ": 20},
    "🇮🇳 Indian blue chips": {"RELIANCE.NS": 25, "TCS.NS": 25, "HDFCBANK.NS": 25, "INFY.NS": 25},
}
DEFAULT = {"AAPL": 25, "MSFT": 20, "TSLA": 15, "JPM": 20, "XOM": 20}


def to_df(holdings):
    return pd.DataFrame({"Ticker": list(holdings), "Weight %": [float(w) for w in holdings.values()]})


def encode(portfolio):
    """{'AAPL': 0.25, ...} -> 'AAPL:25,MSFT:20' for the share link."""
    return ",".join(f"{t}:{round(w * 100, 1):g}" for t, w in portfolio.items())


def decode(text):
    out = {}
    for part in str(text).split(","):
        if ":" in part:
            t, w = part.rsplit(":", 1)
            try:
                out[t.strip().upper()] = float(w)
            except ValueError:
                pass
    return out


def clean_holdings(df, normalise=True):
    df = df.copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Weight %"] = pd.to_numeric(df["Weight %"], errors="coerce")
    df = df[~df["Ticker"].isin(["", "NONE", "NAN"])].dropna(subset=["Weight %"])
    df = df[df["Weight %"] > 0].groupby("Ticker", as_index=False, sort=False)["Weight %"].sum()
    if len(df) < 2:
        return None, "Please enter at least 2 holdings with a weight above 0."
    total = df["Weight %"].sum()
    if not normalise and abs(total - 100) > 0.5:
        return None, f"Weights add up to {total:.1f}%. Make them total 100%, or tick 'Scale weights'."
    return dict(zip(df["Ticker"], df["Weight %"] / total)), None


def set_holdings(holdings_df):
    st.session_state["holdings"] = holdings_df.reset_index(drop=True)
    st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1


def add_holding(symbol, amount):
    df = st.session_state["holdings"].copy()
    symbol = symbol.upper()
    if symbol in df["Ticker"].astype(str).str.upper().values:
        df.loc[df["Ticker"].astype(str).str.upper() == symbol, "Weight %"] += amount
    else:
        df = pd.concat([df, pd.DataFrame({"Ticker": [symbol], "Weight %": [float(amount)]})])
    set_holdings(df)
    st.toast(f"Added {symbol} — click Analyze portfolio when you're ready.")


def analyze(portfolio):
    """Fetch data for a portfolio. Returns True on success."""
    with st.spinner("Fetching live market data… (first run takes ~15 seconds)"):
        try:
            st.session_state["portfolio_data"] = load_portfolio_data(tuple(portfolio.items()))
        except Exception as e:
            st.session_state["portfolio_data"] = None
            st.error(f"Couldn't analyze this portfolio: {e}")
            return False
    st.query_params["p"] = encode(portfolio)       # address bar now holds a shareable link
    st.session_state["loaded_link"] = st.query_params["p"]
    return True


def checkup(d):
    """Plain-English health checks. Returns list of (ok, headline, detail)."""
    checks = []
    w = dict(zip(d["tickers"], d["weights"]))
    top_t, top_w = max(w.items(), key=lambda x: x[1])
    sw = d["sector_weights"]
    top_s = max(sw, key=sw.get)
    corr = d["corr_matrix"].values
    n = len(corr)
    avg_corr = corr[np.triu_indices(n, 1)].mean() if n > 1 else 1.0
    cs = d["cum_sp500"]
    sp_dd = (cs / cs.cummax() - 1).min()

    checks.append((d["sharpe"] >= d["sp500_sharpe"],
                   "Reward for the risk taken",
                   f"You earned {d['sharpe']:.2f} units of return per unit of risk vs {d['sp500_sharpe']:.2f} "
                   f"for an S&P 500 index fund."
                   + ("" if d["sharpe"] >= d["sp500_sharpe"] else
                      " A simple index fund would have given a smoother ride for the return.")))
    checks.append((top_w <= 0.35,
                   "No single stock dominates",
                   f"Your largest holding is {top_t} at {top_w:.0%}."
                   + ("" if top_w <= 0.35 else " If it has a bad year, your whole portfolio feels it.")))
    checks.append((sw[top_s] <= 50,
                   "Spread across industries",
                   f"{sw[top_s]:.0f}% is in {top_s} across {len(sw)} sector(s)."
                   + ("" if sw[top_s] <= 50 else " One industry slump would hit most of your money.")))
    checks.append((avg_corr <= 0.6,
                   "Holdings don't all move together",
                   f"Average correlation between your holdings is {avg_corr:.2f} (0 = independent, 1 = identical)."
                   + ("" if avg_corr <= 0.6 else " When one falls, the others tend to fall with it.")))
    checks.append((d["max_dd"] >= sp_dd - 0.05,
                   "Drops no worse than the market",
                   f"Worst fall from a peak: {d['max_dd']:.0%} vs {sp_dd:.0%} for the S&P 500."))
    checks.append((len(w) >= 5,
                   "Enough holdings",
                   f"You hold {len(w)} investment(s)."
                   + ("" if len(w) >= 5 else " Fewer than 5 holdings means each one matters a lot.")))
    return checks, avg_corr


def home():
    simple_mode = header()
    if "holdings" not in st.session_state:
        st.session_state["holdings"] = to_df(DEFAULT)

    st.title("📊 Portfolio Analytics")
    st.caption("See how good your portfolio is — and how it could be better — in plain English. "
               "Free, live data from Yahoo Finance.")

    # ── Opened from a shared link? Analyze it automatically ───────────────────
    link = st.query_params.get("p")
    if link and link != st.session_state.get("loaded_link"):
        shared = decode(link)
        if len(shared) >= 2:
            set_holdings(to_df(shared))
            portfolio, _ = clean_holdings(st.session_state["holdings"])
            if portfolio and analyze(portfolio):
                st.rerun()
        st.session_state["loaded_link"] = link

    d = st.session_state.get("portfolio_data")

    # ── How it works (open for first-time visitors) ───────────────────────────
    with st.expander("👋 New here? How this works", expanded=d is None):
        a, b, c = st.columns(3)
        a.markdown("**1. Enter what you own**  \nType stock or fund symbols and how much of each. "
                   "Use percentages or dollar amounts — it scales automatically.")
        b.markdown("**2. Click Analyze**  \nWe pull 5 years of live prices and compare your portfolio "
                   "with the S&P 500, America's 500 biggest companies.")
        c.markdown("**3. Read your check-up**  \nGreen ticks are strengths, amber flags are things to look at. "
                   "Every number has a plain-English explanation.")
        st.caption("Don't know a symbol? Search the company name on finance.yahoo.com — the symbol is in brackets.")

    # Once results exist, tuck the input away so the check-up is the first thing you see
    box = st.container() if d is None else st.expander("✏️ Change holdings or try an example", expanded=False)
    with box:
        input_section()

    d = st.session_state.get("portfolio_data")
    if d is None:
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.markdown("#### 📉 Risk\nHow bumpy the ride was, worst drops and worst months.")
        c2.markdown("#### 🧬 Factors\nWhat's really driving your returns — size, value, profitability.")
        c3.markdown("#### 💱 FX\nGlobal currency risk today, and how the dollar affects your holdings.")
        st.stop()
    results(d, simple_mode)


def input_section():
    # ── One-click examples ────────────────────────────────────────────────────
    st.markdown("**Try an example portfolio:**")
    cols = st.columns(len(EXAMPLES))
    for col, (name, holdings) in zip(cols, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            set_holdings(to_df(holdings))
            portfolio, _ = clean_holdings(st.session_state["holdings"])
            if analyze(portfolio):
                st.rerun()

    # ── Search by name ────────────────────────────────────────────────────────
    st.markdown("**Add by name** — search any company, fund or commodity:")
    s1, s2, s3 = st.columns([4, 1, 1], vertical_alignment="bottom")
    query = s1.text_input("Search", placeholder="e.g. Apple, Tata Motors, Vanguard S&P 500, gold",
                          label_visibility="collapsed")
    matches = search_symbols(query) if query else []
    if query and not matches:
        s1.caption("No matches — try a shorter name or the company's official name.")
    if matches:
        labels = [f"{m['name']} ({m['symbol']}) · {m['type']} · {m['exchange']}" for m in matches]
        pick = s1.selectbox("Matches", range(len(matches)), format_func=lambda i: labels[i],
                            label_visibility="collapsed")
        amount = s2.number_input("Amount", min_value=0.0, value=10.0, step=1.0)
        if s3.button("➕ Add", width="stretch"):
            add_holding(matches[pick]["symbol"], amount)
            st.rerun()

    with st.expander("🛢️ Add a commodity"):
        st.caption("Added through the main exchange-traded fund for each commodity, "
                   "which is how most people actually invest in them.")
        cc = st.columns(len(COMMODITIES))
        for col, (name, sym) in zip(cc, COMMODITIES.items()):
            if col.button(f"{name}  \n`{sym}`", width="stretch", key=f"com_{sym}"):
                add_holding(sym, 10.0)
                st.rerun()

    # ── Holdings input ────────────────────────────────────────────────────────
    with st.form("portfolio_form"):
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Your holdings** — edit amounts here, or type a symbol in the empty last row. "
                        "Select a row and press Delete to remove it.")
            edited = st.data_editor(
                st.session_state["holdings"], num_rows="dynamic", hide_index=True,
                key=f"holdings_editor_{st.session_state.get('editor_v', 0)}",
                column_config={
                    "Ticker": st.column_config.TextColumn(
                        "Symbol", help="Yahoo Finance symbol, e.g. AAPL, RELIANCE.NS, BP.L, SPY"),
                    "Weight %": st.column_config.NumberColumn(
                        "Amount", min_value=0.0, step=1.0, format="%.1f",
                        help="% of your portfolio, or dollars held — it's scaled to 100% for you"),
                },
            )
        with right:
            st.markdown("**Symbol examples**")
            st.caption("🇺🇸 US: `AAPL`, `NVDA`  \n🇮🇳 India: `RELIANCE.NS`, `TCS.NS`  \n"
                       "🇬🇧 UK: `BP.L`  \n📈 Funds/ETFs: `SPY`, `VTI`, `QQQ`")
            normalise = st.checkbox("Scale amounts to 100% automatically", value=True)
        submitted = st.form_submit_button("🔍 Analyze portfolio", type="primary")

    if submitted:
        set_holdings(edited)
        portfolio, err = clean_holdings(edited, normalise)
        if err:
            st.error(err)
        elif analyze(portfolio):
            st.rerun()



def results(d, simple_mode):
    # ── Results ───────────────────────────────────────────────────────────────
    if d.get("dropped"):
        st.warning(f"Couldn't find price history for {', '.join(d['dropped'])} — check the symbol. "
                   "The rest was analyzed with weights rescaled.")

    st.divider()
    st.subheader("Your portfolio check-up")
    st.caption(f"Based on daily prices from {d['start_date']} to {d['end_date']}, compared with the S&P 500.")

    checks, avg_corr = checkup(d)
    passed = sum(ok for ok, _, _ in checks)
    verdict = ("Looks healthy" if passed >= 5 else "Some things to look at" if passed >= 3
               else "Worth a closer look")
    st.markdown(f"### {'🟢' if passed >= 5 else '🟡' if passed >= 3 else '🟠'} {verdict} — "
                f"{passed} of {len(checks)} checks passed")

    good, flags = [c for c in checks if c[0]], [c for c in checks if not c[0]]
    g, f = st.columns(2)
    with g:
        st.markdown("**✅ Strengths**")
        for _, head, detail in good:
            st.markdown(f"**{head}**  \n<span style='opacity:.75'>{detail}</span>", unsafe_allow_html=True)
        if not good:
            st.caption("None of the checks passed this time.")
    with f:
        st.markdown("**⚠️ Could be improved**")
        for _, head, detail in flags:
            st.markdown(f"**{head}**  \n<span style='opacity:.75'>{detail}</span>", unsafe_allow_html=True)
        if not flags:
            st.caption("Nothing flagged — nicely balanced.")
    st.caption("Educational analysis of past data, not investment advice. Past performance doesn't guarantee future results.")

    st.divider()
    sh_lbl, sh_sc = sharpe_label(d["sharpe"])
    vr_lbl, vr_sc = var_label(d["var_95"])
    dd_lbl, dd_sc = dd_label(d["max_dd"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Yearly return" if simple_mode else "Annual return", f"{d['ann_return']:.1%}",
              f"{d['ann_return'] - d['sp500_ann']:+.1%} vs S&P 500",
              help="Average gain per year over the period.")
    c2.metric("Bumpiness" if simple_mode else "Volatility", f"{d['ann_vol']:.1%}",
              f"{d['ann_vol'] - d['sp500_vol']:+.1%} vs S&P 500", delta_color="inverse",
              help="How much the value swings up and down in a typical year. Lower = smoother ride.")
    c3.metric(f"Quality ({sh_sc}/10)" if simple_mode else "Sharpe ratio", f"{d['sharpe']:.2f}",
              f"{d['sharpe'] - d['sp500_sharpe']:+.2f} vs S&P 500",
              help="Return earned per unit of bumpiness. Above 1 is good.")
    c4.metric(f"Worst drop ({dd_sc}/10)" if simple_mode else "Max drawdown", f"{d['max_dd']:.1%}",
              help="The biggest fall from a high point before recovering.")
    c5.metric(f"Bad month ({vr_sc}/10)" if simple_mode else "VaR 95% (monthly)", f"{d['var_95']:.1%}",
              help="Roughly 1 month in 20 was this bad or worse.")

    cp, cs = d["cum_port"], d["cum_sp500"]
    start = view_from(cp.index[-1])
    if start is not None and len(cp.loc[start:]) > 5:   # restart at $10,000 from the chosen period
        cp = cp.loc[start:] / cp.loc[start:].iloc[0]
        cs = cs.loc[start:] / cs.loc[start:].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cp.index, y=cp * 10000, name=f"Your portfolio ({cp.iloc[-1]-1:+.0%})",
                             line=dict(color="#7F77DD", width=2.5)))
    fig.add_trace(go.Scatter(x=cs.index, y=cs * 10000, name=f"S&P 500 ({cs.iloc[-1]-1:+.0%})",
                             line=dict(color="#888780", width=1.5, dash="dot")))
    fig.update_layout(title="If you had invested $10,000", yaxis_title="Value ($)", hovermode="x unified",
                      legend=dict(orientation="h", y=1.08))
    chart(fig, height=380)
    # "\$" stops Streamlit from reading two dollar signs as a maths formula
    st.caption(f"Since {cp.index[0]:%b %Y}, \\$10,000 would now be about **\\${cp.iloc[-1]*10000:,.0f}** in your "
               f"portfolio vs **\\${cs.iloc[-1]*10000:,.0f}** in the S&P 500.")

    # ── How to read this ──────────────────────────────────────────────────────
    with st.expander("📖 How to read these numbers"):
        st.markdown(f"""
- **Yearly return ({d['ann_return']:.1%})** — the average gain per year. Compare it with the S&P 500's {d['sp500_ann']:.1%}.
- **Bumpiness / volatility ({d['ann_vol']:.1%})** — how much the value typically swings in a year. 15% means a normal year could easily end 15% above or below average.
- **Quality / Sharpe ({d['sharpe']:.2f})** — return earned for each unit of bumpiness. Under 0.5 is weak, around 1 is good, above 1.5 is excellent.
- **Worst drop ({d['max_dd']:.1%})** — the biggest fall from a high point. Ask yourself: would you have held on through that without selling?
- **Bad month ({d['var_95']:.1%})** — about 1 month in 20 was this bad or worse. Use it to picture a rough month in real dollars.
- **Correlation ({avg_corr:.2f})** — how much your holdings move together. Closer to 0 means they cushion each other.

**Where to go next:** *Risk* shows the drops and month-by-month picture, *Factors* shows the kinds of companies driving your returns, and *FX* shows how currency moves affect you.
""")

    # ── Share ─────────────────────────────────────────────────────────────────
    with st.expander("🔗 Share this analysis"):
        try:
            base = (st.context.url or "").split("?")[0]
        except Exception:
            base = ""
        share = f"{base}?p={encode(d['portfolio'])}" if base else f"?p={encode(d['portfolio'])}"
        st.markdown("Anyone who opens this link sees this exact portfolio analyzed — no typing needed:")
        st.code(share, language=None)
        st.caption("Tip: the link in your browser's address bar works too.")

    with st.expander("📋 Holdings detail"):
        rows = []
        for t, w in zip(d["tickers"], d["weights"]):
            f = d["fundamentals"][t]
            rows.append({"Symbol": t, "Company": f["company"], "Sector": f["sector"], "Weight": f"{w:.1%}",
                         "Market cap": f"${f['market_cap']/1e9:,.0f}B" if f["market_cap"] else "—",
                         "P/E": f"{f['pe_ratio']:.1f}" if f["pe_ratio"] else "—"})
        table(pd.DataFrame(rows), hide_index=True)


# ── Navigation ────────────────────────────────────────────────────────────────
# Pages are registered explicitly, so the menu works whether the page files
# are inside a `pages` folder or were uploaded next to app.py.
ROOT = Path(__file__).parent
PAGE_FILES = [("4_Markets.py", "Markets", "🌐"), ("1_Risk.py", "Risk", "📉"), ("2_Factors.py", "Factors", "🧬"),
              ("3_FX.py", "FX", "💱"), ("5_Outlook.py", "Outlook", "🔮")]

st.set_page_config(page_title="Portfolio Analytics", page_icon="📊", layout="wide")

pages = [st.Page(home, title="Home", icon="📊", default=True)]
missing = []
for fname, title, icon in PAGE_FILES:
    found = next((p for p in (ROOT / "pages" / fname, ROOT / fname) if p.exists()), None)
    if found:
        pages.append(st.Page(str(found.relative_to(ROOT)), title=title, icon=icon))
    else:
        missing.append(fname)

nav = st.navigation(pages, position="top")
if missing:
    st.error("These page files aren't in your GitHub repo: "
                     + ", ".join(f"`{m}`" for m in missing) + ". Upload them and reboot the app.")
nav.run()
