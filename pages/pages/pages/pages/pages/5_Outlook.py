import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_engine import monte_carlo
from ui import chart, header, need_portfolio

simple = header()
d = need_portfolio()

st.title("🔮 Outlook")
st.caption(
    "Nobody can predict the market. This page runs a **Monte Carlo simulation**: it replays your "
    "holdings' real past daily moves in thousands of random orders to show the *range* of outcomes "
    "your portfolio could plausibly have — good, bad and in between."
)

c1, c2, c3, c4 = st.columns(4)
choices = ["Whole portfolio"] + list(d["tickers"])
what = c1.selectbox("Simulate", choices)
amount = c2.number_input("Amount invested ($)", min_value=100, value=10_000, step=1_000)
horizon = c3.selectbox("Time horizon", ["3 months", "6 months", "1 year", "3 years", "5 years"], index=2)
method = c4.selectbox("Method", ["Based on real history", "Bell-curve (normal)"],
                      help="Real history keeps crash days and big jumps. The bell curve smooths them out "
                           "and usually understates how bad bad years get.")

days = {"3 months": 63, "6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260}[horizon]
rets = d["port_ret"] if what == "Whole portfolio" else d["returns"][what]
paths = monte_carlo(rets, days, n_sims=2000, method="history" if method.startswith("Based") else "normal")
values = paths * amount
final = values[:, -1]

pcts = np.percentile(values, [5, 25, 50, 75, 95], axis=0)
dates = pd.bdate_range(d["port_ret"].index[-1], periods=days + 1)

p_loss = (final < amount).mean()
p_double = (final >= 2 * amount).mean()
median, bad, good = np.median(final), np.percentile(final, 5), np.percentile(final, 95)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Typical outcome (median)", f"${median:,.0f}", f"{median / amount - 1:+.0%}")
k2.metric("Bad case (1 in 20)", f"${bad:,.0f}", f"{bad / amount - 1:+.0%}")
k3.metric("Good case (1 in 20)", f"${good:,.0f}", f"{good / amount - 1:+.0%}")
k4.metric("Chance of losing money", f"{p_loss:.0%}", delta_color="off")

st.info(
    f"If {'your portfolio' if what == 'Whole portfolio' else what} behaves over the next **{horizon}** the way it "
    f"did over the last {len(rets) / 252:.0f} years, \\${amount:,.0f} would most likely end up around "
    f"**\\${median:,.0f}**. In 9 out of 10 simulations it landed between **\\${bad:,.0f}** and **\\${good:,.0f}**. "
    f"About **{p_loss:.0%}** of simulations lost money"
    + (f", and {p_double:.0%} doubled it." if p_double >= 0.01 else ".")
)

# Fan chart
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=pcts[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=dates, y=pcts[0], fill="tonexty", fillcolor="rgba(127,119,221,0.15)",
                         line=dict(width=0), name="90% of outcomes"))
fig.add_trace(go.Scatter(x=dates, y=pcts[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=dates, y=pcts[1], fill="tonexty", fillcolor="rgba(127,119,221,0.30)",
                         line=dict(width=0), name="Middle 50%"))
for i in np.random.default_rng(1).choice(len(values), 6, replace=False):
    fig.add_trace(go.Scatter(x=dates, y=values[i], line=dict(width=0.8, color="rgba(136,135,128,0.55)"),
                             showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=dates, y=pcts[2], line=dict(color="#534AB7", width=2.5), name="Median"))
fig.add_hline(y=amount, line_dash="dot", line_color="#888780", annotation_text="Starting amount")
fig.update_layout(title="Range of possible paths", yaxis_title="Value ($)", hovermode="x unified",
                  legend=dict(orientation="h", y=1.08))
chart(fig, height=420, window=False)
st.caption("Grey lines are six individual simulated paths — real markets zig-zag like this, "
           "they don't follow the smooth median line.")

# Distribution of final values
fig = go.Figure(go.Histogram(x=final, nbinsx=60, marker_color="#7F77DD", opacity=0.85))
fig.add_vline(x=amount, line_dash="dot", line_color="#888780", annotation_text="Start")
fig.add_vline(x=median, line_color="#534AB7", annotation_text="Median")
fig.update_layout(title=f"Where ${amount:,.0f} ends up after {horizon} (2,000 simulations)",
                  xaxis_title="Ending value ($)", yaxis_title="Simulations", showlegend=False)
chart(fig, height=340)

with st.expander("How does this work, and what are its limits?"):
    st.markdown(f"""
- **How:** each simulation builds a {horizon} future by picking random days from the last
  {len(rets) / 252:.0f} years of real daily returns and chaining them together. Doing this 2,000 times gives
  a spread of possible outcomes.
- **What it's good for:** understanding how *wide* the range of outcomes is, and how likely a loss is,
  over different time horizons. Notice how the chance of losing money usually shrinks as the horizon grows.
- **Limits:** it assumes the future looks like the recent past. A stock that tripled over the last
  five years will look rosier than it probably is. It doesn't know about news, valuations or recessions,
  and real crashes can cluster in ways random resampling misses.
- **Not a forecast and not investment advice.**
""")
