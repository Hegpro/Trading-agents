# Trading Agents

A collection of eight standalone, point-in-time trading-analysis algorithms inspired by a multi-agent research workflow. The scripts generate JSON, Markdown, CSV, and chart outputs for a selected ticker and evaluation date.

The pipeline is useful for research and education only. It is not investment, legal, or financial advice.

## Pipeline

| Algorithm | Script | Purpose |
|---|---|---|
| 1 | `alg1_technical_analysis.py` | Technical indicators, trend, momentum, volatility, and price patterns |
| 2 | `alg2_fundamental_analysis.py` | SEC/XBRL fundamentals, valuation ratios, and insider trading |
| 3 | `alg3_social_sentiment.py` | Social-post relevance, polarity, engagement, and recency |
| 4 | `alg4_macro_news_analysis.py` | FRED macroeconomic data and company/sector news catalysts |
| 5 | `alg5_parallel_analyst_aggregation.py` | Runs analyst tools in parallel and consolidates their reports |
| 6 | `alg6_adversarial_debate.py` | Bull/bear debate, episodic-memory adjustment, and conviction rating |
| 7 | `alg7_trader_order_sizing.py` | Price grounding and buy/sell/hold order sizing |
| 8 | `alg8_risk_committee_fixed.py` | Multi-persona risk debate and final position-size multiplier |

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib yfinance python-dotenv requests anthropic
```

The core scripts require `numpy` and `pandas`. `matplotlib` enables PNG reports, `yfinance` and `requests` provide market/data access, `python-dotenv` loads `.env` configuration, and `anthropic` is needed only for optional LLM narratives.

Optional API configuration can be stored in a `.env` file:

```dotenv
ANTHROPIC_API_KEY=...
CLAUDE_MODEL=claude-sonnet-4-5

SEC_USER_AGENT=Your Name your.email@example.com

FINNHUB_API_KEY=...
ALPHAVANTAGE_API_KEY=...
FRED_API_KEY=...
```

Use a descriptive `SEC_USER_AGENT`; this is required for compliant SEC EDGAR requests.

## Quick start

Run all stages for AAPL as of June 30, 2025:

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"

python alg1_technical_analysis.py --ticker AAPL --date 2025-06-30
python alg2_fundamental_analysis.py --ticker AAPL --date 2025-06-30
python alg3_social_sentiment.py --ticker AAPL --date 2025-06-30
python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --sector Technology

python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30
python alg6_adversarial_debate.py \
  --ticker AAPL --date 2025-06-30 \
  --input-json outputs/AAPL_2025-06-30_analysts.json
python alg7_trader_order_sizing.py \
  --ticker AAPL --date 2025-06-30 \
  --consensus-json outputs/AAPL_2025-06-30_debate.json \
  --cash 100000 --equity 100000 --holdings 0
python alg8_risk_committee_fixed.py \
  --ticker AAPL --date 2025-06-30 \
  --order-json outputs/AAPL_2025-06-30_trade_proposal.json
```

Not every stage needs external data: Algorithms 6 and 8 can generate deterministic standalone examples when their input JSON files are omitted.

## Algorithm details

### 1. Technical analysis

Calculates SMA20/50/200, EMA12/26, MACD, RSI14, Bollinger Bands, ATR14, support/resistance, and breakouts. It applies a rule-based vote to produce a Bullish, Bearish, or Neutral/Mixed bias.

```bash
python alg1_technical_analysis.py --ticker AAPL --date 2025-06-30 --window 120
python alg1_technical_analysis.py --ticker TCS --date 2025-06-30 --csv prices.csv
```

Output: `*_technical.json`, `.md`, `.png`, and `_technical_indicators.csv`.

### 2. Fundamental analysis

Resolves a ticker to a SEC CIK, reads company-facts XBRL data, filters filings to the evaluation date, and computes P/E, ROE, operating margin, free cash flow, debt-to-equity, current ratio, and net insider purchase flow.

```bash
python alg2_fundamental_analysis.py --ticker AAPL --date 2025-06-30
python alg2_fundamental_analysis.py --ticker TEST --date 2025-06-30 \
  --facts-json companyfacts.json --price 100 --skip-insiders
```

Output: `*_fundamental.json`, `.md`, and `_fundamental_ratios.csv`.

### 3. Social sentiment

Collects or loads social posts, filters spam and irrelevant text, scores ticker polarity, and weights retained posts by engagement and recency.

```bash
python alg3_social_sentiment.py --ticker AAPL --date 2025-06-30
python alg3_social_sentiment.py --ticker NVDA --date 2025-06-30 \
  --window 7 --theta 0.4 --csv posts.csv
```

The custom CSV should contain `timestamp`/`datetime`, `source`, `text`, `upvotes`, `comments`, and optionally `author`.

Output: `*_sentiment.json`, `.md`, `.png`, and `_sentiment_posts.csv`.

### 4. Macro news analysis

Downloads FRED macro series and news from Finnhub, Alpha Vantage, or Yahoo Finance, or uses offline CSV inputs. It classifies the macro regime and scores sector/news catalysts.

```bash
python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 --sector Technology
python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 \
  --news-source finnhub --news-csv news.csv
python alg4_macro_news_analysis.py --ticker AAPL --date 2025-06-30 \
  --fred-dir ./fred --news-csv news.csv
```

Offline FRED files use names such as `FEDFUNDS.csv`, `CPIAUCSL.csv`, `GDP.csv`, `UNRATE.csv`, and `DGS10.csv`.

Output: `*_macro_news.json`, `.md`, `.png`, `_macro_news_articles.csv`, and `_macro_news_macro_metrics.csv`.

### 5. Parallel analyst aggregation

Runs technical, fundamental, sentiment, and macro/news analysts with a deterministic ReAct-style loop, then joins the reports.

```bash
python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30
python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30 \
  --analysts technical,news --news-csv news.csv --skip-insiders
```

Options include `--sequential`, `--social-csv`, `--csv`, `--facts-json`, `--fred-dir`, `--sector`, `--company`, `--sent-days`, and `--llm`.

Output: `*_analysts.json`, `.md`, `.png`, `_react_trace.csv`, and raw tool reports under `outputs/tools/`.

### 6. Adversarial debate

Runs bull/bear rounds over the consolidated analyst bundle, compares arguments against an episodic-memory bank, and produces one of five conviction ratings.

```bash
python alg6_adversarial_debate.py --ticker AAPL --date 2025-06-30
python alg6_adversarial_debate.py --ticker AAPL --date 2025-06-30 \
  --input-json outputs/AAPL_2025-06-30_analysts.json --rounds 4
```

Output: `*_debate.json`, `.md`, `.png`, and `_debate_transcript.csv`.

### 7. Trader order sizing

Grounds the spot price and ATR, loads a consensus rating/thesis, applies portfolio state and optional memory lessons, and returns an order proposal with stop-loss and take-profit levels.

```bash
python alg7_trader_order_sizing.py \
  --ticker AAPL --date 2025-06-30 \
  --cscore Buy --cash 100000 --equity 100000

python alg7_trader_order_sizing.py \
  --ticker AAPL --date 2025-06-30 \
  --consensus-json outputs/AAPL_2025-06-30_debate.json \
  --csv prices.csv --holdings 10
```

Output: `*_trade_proposal.json`, `.md`, `.png`, and `_trade_proposal.csv`.

### 8. Risk committee

Reviews the trade proposal through contrarian, systematic-risk, and portfolio-manager personas, then proposes a consensus position-size scaling factor from `0.0` to `1.0`.

```bash
python alg8_risk_committee_fixed.py --ticker AAPL --date 2025-06-30
python alg8_risk_committee_fixed.py --ticker AAPL --date 2025-06-30 \
  --order-json outputs/AAPL_2025-06-30_trade_proposal.json \
  --rounds 3 --drawdown 0.08 --exposure 28
```

Output: `*_risk_committee.json`, `.md`, `.png`, and `_risk_committee_transcript.csv`.

## Optional LLM synthesis

Every stage supports `--llm`, but LLM output is narrative-only. Set `ANTHROPIC_API_KEY`; scripts then create a concise Anthropic synthesis over the computed metrics.

```bash
export ANTHROPIC_API_KEY="..."
python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30 --llm
```

## Output layout

The default output directory is `outputs/`. For example:

```text
outputs/
  AAPL_2025-06-30_technical.json
  AAPL_2025-06-30_fundamental.json
  AAPL_2025-06-30_sentiment.json
  AAPL_2025-06-30_macro_news.json
  AAPL_2025-06-30_analysts.json
  AAPL_2025-06-30_debate.json
  AAPL_2025-06-30_trade_proposal.json
  AAPL_2025-06-30_risk_committee.json
  tools/
    technical/
    fundamental/
    sentiment/
    news/
```

Use `--outdir <directory>` to select another output location.

## Point-in-time behavior

- Technical price bars are filtered to the evaluation date.
- Fundamental filings are filtered by filing availability and exclude later facts.
- Social posts and news are filtered to the selected lookback window ending on the evaluation date.
- Macro series apply conservative publication delays or FRED vintage data where available.
- Consensus and order stages read from earlier stage artifacts where supplied.

Live providers and lookback windows can differ from a strict historical reconstruction, especially for Yahoo Finance news and data unavailable as of the requested date. Offline CSV and facts inputs are preferable for reproducible backtests.

## Repository notes

- `alg8_risk_committee_fixed.py` is the risk committee implementation currently present in this repository.
- `alg5_run.log` contains an example aggregation run.
- Generated reports are stored in `outputs/`.
