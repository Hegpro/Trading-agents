# Consolidated Analyst Report - AAPL, as of 2025-06-30

**Consensus: Mixed / no clear consensus** (Bullish 1 / Neutral 2 / Bearish 0)

## Analyst summary

| Analyst | Report | Stance | Headline | Score |
|---|---|---|---|---|
| technical | R_tech | Neutral | Neutral / Mixed | 0 |
| fundamental | R_fund | FAILED | - | - |
| sentiment | R_sent | Bullish | P_score +0.28 (Bullish) | 0.2819 |
| news | R_news | Neutral | Mixed / Neutral | 0.2 |

## R_tech - Technical analyst (Algorithm 1)
- trend: Bearish: SMA50 below SMA200
- price_vs_sma50: Above SMA50
- macd: Bullish momentum (histogram > 0)
- rsi: Neutral (RSI 56.8)
- bollinger: Close inside bands

## R_fund - Fundamental analyst (Algorithm 2)
- No report (see ReAct trace for the reason)

## R_sent - Sentiment analyst (Algorithm 3)
- 6 of 12 posts kept after spam / relevance screening
- 3 bullish, 2 bearish, 1 neutral
- WARNING: no live posts were available, so Algorithm 3 used its SYNTHETIC fallback stream. Supply real posts with --social-csv before presenting this as real sentiment.

## R_news - News & macro analyst (Algorithm 4)
- Macro regime: Dovish (easing)
- Company articles: 0 (tone 0.0)
- Sector articles: 0 (tone 0.0)

## ReAct execution
- MAX_REACT_STEPS = 4
- Wall-clock time 14.0s vs 22.0s if the branches had run one after another
- Every tool call used cutoff_date = 2025-06-30 (point-in-time)
- Failed branches: R_fund