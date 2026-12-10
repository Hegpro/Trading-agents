#!/usr/bin/env python3
"""
Algorithm 4 - Macroeconomic & Global News Event Impact
(TradingAgents project, standalone runnable version; manual pages 9-10)

Input : ticker T, sector S_sec, evaluation date D, FRED macro database M_FRED, global news stream N_global
Output: macroeconomic regime and corporate catalyst impact report R_news (JSON + Markdown + CSV + PNG)

Datasets
  Macro  : FRED (Federal Reserve Bank of St. Louis). Works with NO key (public CSV download).
           Optional FRED_API_KEY gives true point-in-time "vintage" data as it was known on D.
  News   : any of
             Finnhub        (FINNHUB_API_KEY)       company news with a date range, free key
             Alpha Vantage  (ALPHAVANTAGE_API_KEY)  company + topic news with a date range, free key
             yfinance       (no key)                only the most recent news, so useful only for dates near today
             your own CSV   (--news-csv)            columns: datetime, headline, summary (source optional)

Keys can be put in a .env file next to this script (needs: pip install python-dotenv).

Examples
  python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --sector Technology
  python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --news-source finnhub --company "Apple,iPhone"
  python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --news-csv my_news.csv
  # fully offline: a folder holding FEDFUNDS.csv, CPIAUCSL.csv, GDP.csv, UNRATE.csv, DGS10.csv (+ optional GDPC1.csv)
  python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --fred-dir ./fred --news-csv my_news.csv
"""
import argparse
import json
import os
import re
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

try:  # optional: read API keys from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ------------------------------------------------------------------ configuration
FRED_SERIES = ["FEDFUNDS", "CPIAUCSL", "GDP", "UNRATE", "DGS10"]   # the five series named in the manual
EXTRA_SERIES = ["GDPC1"]                                            # real GDP, added so growth can be judged

# Without a FRED key we only have observation dates, not release dates, so we assume a conservative
# publication delay (days after the observation date) to avoid look-ahead.
PUBLICATION_LAG_DAYS = {"FEDFUNDS": 35, "CPIAUCSL": 45, "UNRATE": 38, "GDP": 120, "GDPC1": 120, "DGS10": 1}

# Regime thresholds (rules of thumb, easy to change)
FF_MOVE = 0.25          # percentage points of Fed funds change over 6 months that counts as tightening / easing
CPI_HIGH = 3.0          # CPI year-on-year % considered elevated
SAHM_TRIGGER = 0.5      # Sahm rule: rise in the unemployment rate that signals recession
YIELD_SPIKE = 0.5       # 10-year yield rise (pp) over 3 months that squeezes valuations

BASE_TILT = {"Recessionary / Slowdown": -2.0, "Hawkish (tightening)": -1.0, "Inflationary": -1.0,
             "Dovish (easing)": 1.0, "Neutral / On hold": 0.0}
# how much a sector's valuation reacts to the rate / macro backdrop (1 = fully, small = less)
SECTOR_RATE_FACTOR = {"Technology": 1.0, "Real Estate": 1.2, "Utilities": 1.0, "Healthcare": 0.8,
                      "Consumer": 0.8, "Industrials": 0.7, "Energy": 0.5, "Financials": 0.3}
AV_TOPIC = {"Technology": "technology", "Energy": "energy_transportation", "Financials": "finance",
            "Healthcare": "life_sciences", "Consumer": "retail_wholesale", "Industrials": "manufacturing",
            "Real Estate": "real_estate", "Utilities": "energy_transportation"}

CATALYST_KW = {
    "earnings": ["earnings", "eps", "quarterly results", "revenue", "guidance", "profit", "beats estimates",
                 "misses estimates", "outlook"],
    "m&a": ["acquire", "acquires", "acquisition", "merger", "takeover", "buyout", "stake", "deal"],
    "product": ["launch", "launches", "unveil", "unveils", "introduces", "new product", "release", "debut"],
    "regulatory/legal": ["lawsuit", "sues", "sued", "antitrust", "probe", "investigation", "fine", "fined",
                         "settlement", "regulator", "ruling", "court", "doj", "ftc", "sec "],
    "analyst": ["upgrade", "downgrade", "price target", "rating"],
    "management": ["ceo", "cfo", "resigns", "appoints", "steps down"],
}
SECTOR_SHOCK_KW = {
    "supply-chain": ["supply chain", "shortage", "shipment", "port ", "logistics", "factory", "disruption",
                     "bottleneck"],
    "tariff/trade": ["tariff", "export control", "sanction", "trade war", "duties", "embargo", "trade deal"],
    "regulation": ["regulation", "regulatory", "ban", "legislation", "bill ", "antitrust", "compliance"],
}
SECTOR_TERMS = {
    "Technology": ["semiconductor", "chip", "chips", "software", "cloud", "ai ", "artificial intelligence",
                   "data center", "smartphone", "tech", "silicon", "cybersecurity"],
    "Energy": ["oil", "gas", "crude", "opec", "refinery", "pipeline", "energy"],
    "Financials": ["bank", "banks", "lending", "credit", "loan", "insurance", "capital requirements"],
    "Healthcare": ["drug", "fda", "clinical", "biotech", "pharma", "medicare", "hospital"],
    "Consumer": ["retail", "consumer", "spending", "shoppers", "apparel", "e-commerce"],
    "Industrials": ["manufacturing", "aerospace", "machinery", "freight", "factory", "industrial"],
    "Real Estate": ["housing", "mortgage", "real estate", "reit", "property"],
    "Utilities": ["utility", "utilities", "power grid", "electricity", "renewable"],
}
POS_WORDS = ["beat", "beats", "surge", "surges", "soar", "rally", "record", "growth", "gain", "gains", "upgrade",
             "strong", "raises", "boost", "wins", "approval", "approved", "partnership", "expands", "profit",
             "optimism", "rebound", "easing", "cut rates"]
NEG_WORDS = ["miss", "misses", "plunge", "plunges", "fall", "falls", "drop", "drops", "slump", "lawsuit", "probe",
             "downgrade", "weak", "cuts", "recall", "fine", "fined", "ban", "shortage", "disruption", "tariff",
             "warning", "warns", "layoffs", "decline", "loss", "losses", "investigation", "risk", "fears",
             "slowdown", "recession", "inflation", "hike", "hikes"]


def _rx(words):
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(w.strip()) for w in words) + r")(?![a-z0-9])", re.I)


CAT_RX = {k: _rx(v) for k, v in CATALYST_KW.items()}
SHOCK_RX = {k: _rx(v) for k, v in SECTOR_SHOCK_KW.items()}
POS_RX, NEG_RX = _rx(POS_WORDS), _rx(NEG_WORDS)


# ================================================================== Step 1: FRED (point-in-time)
def _http_get(url, params=None):
    import requests
    r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "tradingagents-student-project"})
    r.raise_for_status()
    return r


def fetch_fred_series(sid, D, api_key=None, fred_dir=None):
    """Return (series, mode) with only values that were public on or before D."""
    Dts = pd.Timestamp(D)
    start = (Dts - pd.DateOffset(years=4)).strftime("%Y-%m-%d")
    if fred_dir:
        p = Path(fred_dir) / f"{sid}.csv"
        if not p.exists():
            return None, "missing"
        raw, mode = pd.read_csv(p), "csv"
    elif api_key:
        j = _http_get("https://api.stlouisfed.org/fred/series/observations",
                      {"series_id": sid, "api_key": api_key, "file_type": "json", "observation_start": start,
                       "realtime_start": D, "realtime_end": D}).json()
        raw, mode = pd.DataFrame(j.get("observations", []), columns=["date", "value"]), "vintage"
    else:
        txt = _http_get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                        {"id": sid, "cosd": start, "coed": D}).text
        raw, mode = pd.read_csv(StringIO(txt)), "csv"
    if raw.empty:
        return None, mode
    dcol, vcol = raw.columns[0], raw.columns[1]
    s = pd.Series(pd.to_numeric(raw[vcol], errors="coerce").values, index=pd.to_datetime(raw[dcol])).dropna()
    s = s.sort_index()
    if mode == "csv":  # assume a publication delay so unreleased data cannot leak in
        s = s[(s.index + pd.Timedelta(days=PUBLICATION_LAG_DAYS.get(sid, 45))) <= Dts]
    s = s[s.index <= Dts]
    assert s.empty or s.index.max() <= Dts, "Look-ahead leakage in FRED data!"
    return (s if len(s) else None), mode


def load_macro(D, api_key, fred_dir):
    macro, modes = {}, {}
    for sid in FRED_SERIES + EXTRA_SERIES:
        try:
            s, mode = fetch_fred_series(sid, D, api_key, fred_dir)
        except Exception as e:  # noqa
            print(f"[fred] {sid} failed: {e}")
            s, mode = None, "error"
        macro[sid], modes[sid] = s, mode
    return macro, modes


# ================================================================== Step 4: classify macro regime
def _back(s, months):
    tgt = s.index[-1] - pd.DateOffset(months=months)
    prior = s[s.index <= tgt]
    return float(prior.iloc[-1]) if len(prior) else np.nan


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def classify_regime(macro):
    m, notes = {}, []
    ff, cpi, ur, dgs, gdp, gdpc = (macro.get(k) for k in ("FEDFUNDS", "CPIAUCSL", "UNRATE", "DGS10", "GDP", "GDPC1"))

    if ff is not None and len(ff) >= 8:
        m["fed_funds"] = float(ff.iloc[-1])
        m["fed_funds_change_6m"] = float(ff.iloc[-1] - _back(ff, 6))
    if cpi is not None and len(cpi) >= 16:
        yoy = (cpi.pct_change(12) * 100).dropna()
        m["cpi_yoy"] = float(yoy.iloc[-1])
        m["cpi_yoy_3m_ago"] = _f(_back(yoy, 3))
    if dgs is not None and len(dgs) >= 70:
        m["dgs10"] = float(dgs.iloc[-1])
        m["dgs10_change_3m"] = _f(float(dgs.iloc[-1]) - _back(dgs, 3))
    if ur is not None and len(ur) >= 15:
        avg3 = ur.rolling(3).mean().dropna()
        m["unemployment"] = float(ur.iloc[-1])
        m["sahm_gap"] = float(max(0.0, avg3.iloc[-1] - avg3.iloc[-13:-1].min()))
    if gdpc is not None and len(gdpc) >= 2:
        m["real_gdp_growth_qoq_annualized"] = float(((gdpc.iloc[-1] / gdpc.iloc[-2]) ** 4 - 1) * 100)
    if gdp is not None and len(gdp) >= 5:
        m["nominal_gdp_growth_yoy"] = float((gdp.iloc[-1] / gdp.iloc[-5] - 1) * 100)
    if "fed_funds" in m and "cpi_yoy" in m:
        m["real_policy_rate"] = m["fed_funds"] - m["cpi_yoy"]

    tightening = m.get("fed_funds_change_6m", 0) >= FF_MOVE
    easing = m.get("fed_funds_change_6m", 0) <= -FF_MOVE
    infl_high = m.get("cpi_yoy", 0) > CPI_HIGH
    recession = (m.get("sahm_gap", 0) >= SAHM_TRIGGER) or (m.get("real_gdp_growth_qoq_annualized", 1) < 0)

    if recession:
        regime = "Recessionary / Slowdown"
    elif tightening:
        regime = "Hawkish (tightening)"
    elif infl_high:
        regime = "Inflationary"
    elif easing:
        regime = "Dovish (easing)"
    else:
        regime = "Neutral / On hold"

    if "fed_funds_change_6m" in m:
        notes.append("Fed policy: " + ("tightening" if tightening else "easing" if easing else "on hold")
                     + f" (Fed funds {m['fed_funds']:.2f}%, 6-month change {m['fed_funds_change_6m']:+.2f} pp)")
    if "cpi_yoy" in m:
        d = ""
        if m.get("cpi_yoy_3m_ago") is not None:
            d = ", rising" if m["cpi_yoy"] > m["cpi_yoy_3m_ago"] + 0.1 else (
                ", falling" if m["cpi_yoy"] < m["cpi_yoy_3m_ago"] - 0.1 else ", flat")
        notes.append(f"Inflation: CPI {m['cpi_yoy']:.1f}% year-on-year ({'elevated' if infl_high else 'moderate'}{d})")
    if "dgs10" in m:
        notes.append(f"10-year Treasury yield {m['dgs10']:.2f}%"
                     + (f", 3-month change {m['dgs10_change_3m']:+.2f} pp" if m.get("dgs10_change_3m") is not None else ""))
    if "unemployment" in m:
        notes.append(f"Unemployment {m['unemployment']:.1f}%, Sahm-rule gap {m['sahm_gap']:.2f} pp "
                     f"({'recession signal' if m['sahm_gap'] >= SAHM_TRIGGER else 'no recession signal'})")
    if "real_gdp_growth_qoq_annualized" in m:
        notes.append(f"Real GDP growth {m['real_gdp_growth_qoq_annualized']:+.1f}% (annualised, latest quarter)")
    if "real_policy_rate" in m:
        notes.append(f"Real policy rate (Fed funds minus CPI) {m['real_policy_rate']:+.2f} pp")
    return regime, tightening, infl_high, m, notes


# ================================================================== Step 2: news
STD_COLS = ["ts", "headline", "summary", "source", "url", "provider", "entity_scoped"]


def _std(rows, provider, entity_scoped):
    df = pd.DataFrame(rows, columns=["ts", "headline", "summary", "source", "url"])
    df["provider"], df["entity_scoped"] = provider, entity_scoped
    return df[STD_COLS]


def news_finnhub(ticker, lo, D, key):
    j = _http_get("https://finnhub.io/api/v1/company-news",
                  {"symbol": ticker, "from": lo.strftime("%Y-%m-%d"), "to": pd.Timestamp(D).strftime("%Y-%m-%d"),
                   "token": key}).json()
    rows = [(pd.to_datetime(a.get("datetime"), unit="s", utc=True).tz_convert(None), a.get("headline", ""),
             a.get("summary", ""), a.get("source", ""), a.get("url", "")) for a in j if a.get("datetime")]
    return _std(rows, "finnhub", True)


def news_alphavantage(ticker, topic, lo, D, key):
    frames = []
    for label, params, scoped in (("company", {"tickers": ticker}, True),
                                  ("sector", {"topics": topic} if topic else None, False)):
        if params is None:
            continue
        p = {"function": "NEWS_SENTIMENT", "time_from": lo.strftime("%Y%m%dT0000"),
             "time_to": pd.Timestamp(D).strftime("%Y%m%dT2359"), "limit": 200, "apikey": key, **params}
        j = _http_get("https://www.alphavantage.co/query", p).json()
        if "feed" not in j:
            print(f"[alphavantage:{label}] {j.get('Note') or j.get('Information') or j}")
            continue
        rows = [(pd.to_datetime(a["time_published"], format="%Y%m%dT%H%M%S"), a.get("title", ""),
                 a.get("summary", ""), a.get("source", ""), a.get("url", "")) for a in j["feed"]]
        frames.append(_std(rows, "alphavantage", scoped))
    return pd.concat(frames, ignore_index=True) if frames else _std([], "alphavantage", False)


def news_yfinance(ticker):
    import yfinance as yf
    rows = []
    for a in (yf.Ticker(ticker).news or []):
        c = a.get("content", a)
        ts = c.get("pubDate") or a.get("providerPublishTime")
        if ts is None:
            continue
        ts = pd.to_datetime(ts, unit="s", utc=True) if isinstance(ts, (int, float)) else pd.to_datetime(ts, utc=True)
        url = (c.get("canonicalUrl") or {}).get("url") or a.get("link", "")
        rows.append((ts.tz_convert(None), c.get("title", ""), c.get("summary", ""),
                     (c.get("provider") or {}).get("displayName", a.get("publisher", "")), url))
    return _std(rows, "yfinance", True)


def news_csv(path):
    raw = pd.read_csv(path)
    low = {c.lower().strip(): c for c in raw.columns}
    pick = lambda *names: next((low[n] for n in names if n in low), None)  # noqa
    dc, hc = pick("datetime", "date", "time", "published", "timestamp"), pick("headline", "title")
    if not dc or not hc:
        sys.exit(f"News CSV needs a date column (datetime/date) and a headline column. Found: {list(raw.columns)}")
    sc, oc, uc = pick("summary", "text", "description"), pick("source"), pick("url", "link")
    ts = pd.to_datetime(raw[dc], utc=True, errors="coerce").dt.tz_convert(None)
    blank = [""] * len(raw)
    col = lambda c: raw[c].fillna("").astype(str).tolist() if c else blank  # noqa
    rows = list(zip(ts, col(hc), col(sc), col(oc), col(uc)))
    return _std(rows, "csv", False)


def load_news(a, sector, lo):
    D = a.date
    if a.news_csv:
        return news_csv(a.news_csv)
    fk, ak = os.environ.get("FINNHUB_API_KEY"), os.environ.get("ALPHAVANTAGE_API_KEY")
    src, frames = a.news_source, []
    try:
        if src in ("auto", "finnhub") and fk:
            frames.append(news_finnhub(a.ticker, lo, D, fk))
        if src in ("auto", "alphavantage") and ak:
            frames.append(news_alphavantage(a.ticker, AV_TOPIC.get(sector), lo, D, ak))
        if not frames and src in ("auto", "yfinance"):
            print("[news] no Finnhub/Alpha Vantage key found - using yfinance (recent news only)")
            frames.append(news_yfinance(a.ticker))
    except Exception as e:  # noqa
        print(f"[news] provider failed: {e}")
    return pd.concat(frames, ignore_index=True) if frames else _std([], "none", False)


# ================================================================== Step 3: partition into catalysts / headwinds
def tone(text):
    p, n = len(POS_RX.findall(text)), len(NEG_RX.findall(text))
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def partition(news, ticker, aliases, sector, D, window):
    Dts = pd.Timestamp(D)
    lo = Dts.normalize() - pd.Timedelta(days=window)
    hi = Dts.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    n0 = len(news)
    news = news.dropna(subset=["ts"]).copy()
    news = news[(news["ts"] >= lo) & (news["ts"] <= hi)]            # point-in-time window [D-7, D]
    assert news.empty or news["ts"].max() <= hi, "Look-ahead leakage in news!"
    news["key"] = news["headline"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    news = news[news["key"] != ""].drop_duplicates("key").sort_values("ts", ascending=False).reset_index(drop=True)

    ent_rx = re.compile(r"(?<![A-Za-z0-9])" + re.escape(ticker) + r"(?![A-Za-z0-9])")
    alias_rx = _rx(aliases) if aliases else None
    terms_rx = _rx(SECTOR_TERMS.get(sector, []))
    rows = []
    for r in news.itertuples():
        text = f"{r.headline}. {r.summary}"
        is_company = bool(r.entity_scoped) or bool(ent_rx.search(text)) or bool(alias_rx and alias_rx.search(text))
        cats = [k for k, rx in CAT_RX.items() if rx.search(text)] if is_company else []
        shocks = [k for k, rx in SHOCK_RX.items() if rx.search(text)]
        is_sector = bool(terms_rx.search(text)) or bool(shocks)
        t = tone(text)
        rows.append({"time": r.ts, "headline": r.headline, "source": r.source, "provider": r.provider,
                     "company_catalyst": is_company, "catalyst_types": ", ".join(cats),
                     "sector_relevant": is_sector, "sector_shocks": ", ".join(shocks), "tone": round(t, 3)})
    df = pd.DataFrame(rows, columns=["time", "headline", "source", "provider", "company_catalyst", "catalyst_types",
                                     "sector_relevant", "sector_shocks", "tone"])
    df = df.astype({"company_catalyst": bool, "sector_relevant": bool, "tone": float})  # safe even when empty
    return df, n0


# ================================================================== Step 5 (rule-based stand-in for the News Analyst LLM)
def synthesize(regime, infl_high, m, art, sector):
    factor = SECTOR_RATE_FACTOR.get(sector, 0.8)
    base = BASE_TILT[regime] + (-0.5 if regime == "Hawkish (tightening)" and infl_high else 0.0)
    macro_tilt = base * factor
    if m.get("dgs10_change_3m") is not None and m["dgs10_change_3m"] >= YIELD_SPIKE:
        macro_tilt -= 0.5 * factor
    macro_tilt = float(np.clip(macro_tilt, -2, 2))

    comp = art[art["company_catalyst"]]
    sect = art[art["sector_relevant"]]
    comp_tone = float(comp["tone"].mean()) if len(comp) else 0.0
    sect_tone = float(sect["tone"].mean()) if len(sect) else 0.0
    headwinds = sect[(sect["tone"] < 0) | (sect["sector_shocks"] != "")]
    tailwinds = sect[(sect["tone"] > 0) & (sect["sector_shocks"] == "")]

    score = 0.4 * (macro_tilt / 2) + 0.4 * comp_tone + 0.2 * sect_tone
    bias = "Positive" if score > 0.2 else "Negative" if score < -0.2 else "Mixed / Neutral"
    detail = {"macro_tilt": round(macro_tilt, 3), "sector_rate_factor": factor, "company_tone": round(comp_tone, 3),
              "sector_tone": round(sect_tone, 3), "company_articles": int(len(comp)),
              "sector_articles": int(len(sect)), "headwind_articles": int(len(headwinds)),
              "tailwind_articles": int(len(tailwinds)), "composite_score": round(score, 3)}
    return bias, detail


def optional_llm(report):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[llm] ANTHROPIC_API_KEY not set - skipping LLM synthesis")
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=900,
            messages=[{"role": "user", "content":
                       "You are a news and macro analyst. Using ONLY the data below, write a concise report: "
                       "macro regime, company catalysts, sector headwinds/tailwinds, and the likely impact on the "
                       "target ticker (valuation multiple and growth outlook). Do not invent facts.\n\n"
                       + json.dumps(report, indent=2, default=str)}])
        return msg.content[0].text
    except Exception as e:  # noqa
        print(f"[llm] failed: {e}")
        return None


def save_chart(macro, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax = ax.ravel()
    ff, cpi, dgs, ur = macro.get("FEDFUNDS"), macro.get("CPIAUCSL"), macro.get("DGS10"), macro.get("UNRATE")
    panels = [(ff, "Fed funds rate (%)"),
              ((cpi.pct_change(12) * 100).dropna() if cpi is not None else None, "CPI inflation, year-on-year (%)"),
              (dgs, "10-year Treasury yield (%)"), (ur, "Unemployment rate (%)")]
    for axis, (s, name) in zip(ax, panels):
        if s is not None and len(s):
            s = s[s.index >= s.index[-1] - pd.DateOffset(years=3)]
            axis.plot(s.index, s.values, lw=1.4)
        axis.set_title(name, fontsize=10)
        axis.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def detect_sector(ticker):
    try:
        import yfinance as yf
        raw = (yf.Ticker(ticker).info or {}).get("sector", "")
    except Exception:  # noqa
        raw = ""
    table = {"Technology": "Technology", "Communication Services": "Technology", "Energy": "Energy",
             "Financial Services": "Financials", "Healthcare": "Healthcare", "Consumer Cyclical": "Consumer",
             "Consumer Defensive": "Consumer", "Industrials": "Industrials", "Real Estate": "Real Estate",
             "Utilities": "Utilities"}
    return table.get(raw, "Technology")


def main():
    ap = argparse.ArgumentParser(description="Algorithm 4: Macroeconomic & Global News Event Impact")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--date", required=True, help="Evaluation date D, YYYY-MM-DD")
    ap.add_argument("--sector", default="auto", help="auto or one of: " + ", ".join(SECTOR_RATE_FACTOR))
    ap.add_argument("--company", default="", help='Extra names to match in news, comma separated, e.g. "Apple,iPhone"')
    ap.add_argument("--window", type=int, default=7, help="News window in days (manual: 7)")
    ap.add_argument("--news-source", default="auto", choices=["auto", "finnhub", "alphavantage", "yfinance"])
    ap.add_argument("--news-csv", help="Use your own news CSV (datetime, headline, summary)")
    ap.add_argument("--fred-dir", help="Offline folder with FEDFUNDS.csv, CPIAUCSL.csv, GDP.csv, UNRATE.csv, DGS10.csv")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--outdir", default="outputs")
    a = ap.parse_args()
    D, T = a.date, a.ticker.upper()
    sector = detect_sector(T) if a.sector == "auto" else a.sector
    if sector not in SECTOR_RATE_FACTOR:
        sys.exit(f"Unknown sector '{sector}'. Choose from: {', '.join(SECTOR_RATE_FACTOR)}")
    aliases = [x.strip() for x in a.company.split(",") if x.strip()]
    lo = pd.Timestamp(D).normalize() - pd.Timedelta(days=a.window)

    # Step 1: FRED macro series, released on or before D
    macro, modes = load_macro(D, os.environ.get("FRED_API_KEY"), a.fred_dir)
    if all(macro[s] is None for s in FRED_SERIES):
        sys.exit("No FRED data could be loaded. Check your internet connection or use --fred-dir.")

    # Step 4: classify regime
    regime, tightening, infl_high, metrics, regime_notes = classify_regime(macro)

    # Steps 2-3: news in [D-7, D], then split into company catalysts and sector headwinds
    news = load_news(a, sector, lo)
    art, raw_count = partition(news, T, aliases, sector, D, a.window)
    if art.empty:
        print("[news] WARNING: no articles inside the window. Tone scores will be neutral (0). "
              "For past dates use a Finnhub/Alpha Vantage key or --news-csv.")

    # Step 5: cross-asset transmission
    bias, detail = synthesize(regime, infl_high, metrics, art, sector)

    latest = {k: (str(v.index[-1].date()) if v is not None else None) for k, v in macro.items()}
    report = {"ticker": T, "sector": sector, "evaluation_date": D, "macro_regime": regime,
              "macro_metrics": {k: _f(v) for k, v in metrics.items()}, "regime_notes": regime_notes,
              "news_window": [str(lo.date()), D], "articles_fetched": int(raw_count), "articles_in_window": int(len(art)),
              "impact": detail, "overall_news_bias": bias, "fred_modes": modes, "fred_latest_observation": latest}
    if a.llm:
        top = art.head(15)[["time", "headline", "catalyst_types", "sector_shocks", "tone"]].astype(str)
        report["llm_narrative"] = optional_llm({**report, "top_articles": top.to_dict("records")})

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{T}_{D}_macro_news"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    art.to_csv(out / f"{stem}_articles.csv", index=False)
    pd.DataFrame([{"metric": k, "value": v} for k, v in report["macro_metrics"].items()]).to_csv(
        out / f"{stem}_macro_metrics.csv", index=False)
    save_chart(macro, out / f"{stem}.png", f"Macro backdrop as known on {D}")

    def short(s, n=95):
        return s if len(s) <= n else s[: n - 3] + "..."

    md = [f"# News Analyst Report - {T} ({sector}), as of {D}", "",
          f"**Macro regime: {regime}**", f"**Overall news and macro bias: {bias}** "
          f"(composite score {detail['composite_score']:+.2f})", "", "## Macroeconomic regime"]
    md += [f"- {n}" for n in regime_notes]
    md += ["", "## Company catalysts (articles about " + T + ")",
           f"- {detail['company_articles']} articles, average tone {detail['company_tone']:+.2f}"]
    for r in art[art["company_catalyst"]].head(6).itertuples():
        md.append(f"  - [{r.catalyst_types or 'general'}] {short(r.headline)} (tone {r.tone:+.2f}, {str(r.time)[:10]})")
    md += ["", "## Sector headwinds and tailwinds (" + sector + ")",
           f"- {detail['sector_articles']} sector articles, average tone {detail['sector_tone']:+.2f}; "
           f"{detail['headwind_articles']} headwind, {detail['tailwind_articles']} tailwind"]
    for r in art[art["sector_relevant"] & ((art["tone"] < 0) | (art["sector_shocks"] != ""))].head(5).itertuples():
        md.append(f"  - [{r.sector_shocks or 'negative tone'}] {short(r.headline)} (tone {r.tone:+.2f})")
    md += ["", "## How the score is built",
           f"- Macro tilt {detail['macro_tilt']:+.2f} (range -2 to +2; sector rate factor {detail['sector_rate_factor']})",
           "- Composite = 0.4 x (macro tilt / 2) + 0.4 x company tone + 0.2 x sector tone",
           "- Positive above +0.2, Negative below -0.2, otherwise Mixed / Neutral",
           "", "## Data used",
           f"- FRED mode per series: " + ", ".join(f"{k}={v}" for k, v in modes.items()),
           "- Latest observation used: " + ", ".join(f"{k}={v}" for k, v in latest.items() if v),
           f"- News window {report['news_window'][0]} to {D}: {report['articles_fetched']} fetched, "
           f"{report['articles_in_window']} kept after the date filter and de-duplication"]
    if report.get("llm_narrative"):
        md += ["", "## LLM narrative", report["llm_narrative"]]
    (out / f"{stem}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nSaved to {out.resolve()}/{stem}.(json|md|png), _articles.csv and _macro_metrics.csv")


if __name__ == "__main__":
    main()
