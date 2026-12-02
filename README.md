# Portfolio Analytics

Free portfolio analysis in plain English, built on live Yahoo Finance data.

## Pages (top menu)
- **Home** — search holdings by company name, add commodities, or try an example portfolio. Get a plain-English check-up (strengths and things to improve), a guide to the numbers, and a shareable link.
- **Markets** — recap of stocks, sectors, commodities and rates over 3 days / 1 week / 1 month / 3 months / YTD / 1 year, plus latest headlines. Optional AI-written summary (see below).
- **Risk** — drawdowns, worst-month risk, correlations, sector mix, consistency.
- **Factors** — Fama-French 5-factor exposures for the portfolio and each holding.
- **FX** — global currency risk (works without a portfolio) and your portfolio's dollar sensitivity.
- **Outlook** — Monte Carlo simulation of the range of possible outcomes. Not a forecast.

Every page has the scrolling market ticker bar, a Plain English / Advanced switch, and a **📅 Charts** control that sets the time window for every chart. Charts also support drag-to-zoom (double-click to reset) and PNG download.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Optional: AI-written market summary
The Markets page always shows a recap written from the numbers. To add a short summary written by Claude:
1. Get an API key at console.anthropic.com (pay-as-you-go).
2. On Streamlit Cloud: your app → **Settings → Secrets**, and add:

       ANTHROPIC_API_KEY = "sk-ant-..."

The summary is cached per look-back period per day, so the app makes at most 6 API calls a day however many people visit. Optionally set `ANTHROPIC_MODEL` to choose a different model.

## Files
    app.py            Home page + navigation (top menu)
    data_engine.py    Data fetching (cached) and all calculations
    ui.py             Header, ticker bar, chart helpers, plain-English scores
    pages/            Markets, Risk, Factors, FX, Outlook
