#!/usr/bin/env python3
"""
Algorithm 6 - Multi-Round Adversarial Researcher Debate Algorithm (Bull vs. Bear)
(TradingAgents project, 100% standalone runnable version)

Input : Consolidated analyst reports R_analysts (built-in standalone or --input-json from Alg 5),
        debate depth K (--rounds, default 3), episodic memory bank M_mem
Output: Synthesized investment thesis T_consensus and 5-tier conviction rating C_score
        (JSON + Markdown + CSV debate transcript + PNG conviction & round-score chart)

Examples:
  python alg6_adversarial_debate.py --ticker AAPL --date 2025-06-30
  python alg6_adversarial_debate.py --ticker NVDA --date 2025-06-30 --rounds 4
  python alg6_adversarial_debate.py --ticker AAPL --date 2025-06-30 --input-json outputs/AAPL_2025-06-30_aggregated.json
  python alg6_adversarial_debate.py --ticker AAPL --date 2025-06-30 --llm
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RATING_SCALE = ["Strong Sell", "Sell", "Neutral", "Buy", "Strong Buy"]

# Built-in Episodic Memory Bank (simulates past lessons retrieved via similarity search)
DEFAULT_EPISODIC_MEMORIES = [
    {
        "id": "MEM-001",
        "regime": "High P/E + Overbought RSI",
        "lesson": "Avoid chasing Strong Buy when P/E > 32 and RSI > 68 unless earnings momentum is accelerating.",
        "weight_adjustment": -0.15,
    },
    {
        "id": "MEM-002",
        "regime": "Strong ROE + Positive MACD",
        "lesson": "High ROE (>18%) paired with positive MACD histogram historically sustains multi-week trends.",
        "weight_adjustment": +0.15,
    },
    {
        "id": "MEM-003",
        "regime": "Hawkish Macro + Elevated Debt",
        "lesson": "In tight rate regimes, prioritize balance-sheet liquidity (Current Ratio > 1.2) over retail hype.",
        "weight_adjustment": -0.10,
    },
]


# --------------------------------------------------------------------------
# Standalone R_analysts Loader (loads Alg 5 JSON or generates deterministic PIT bundle)
# --------------------------------------------------------------------------
def load_or_generate_analysts(ticker, date, input_json=None):
    t_up = ticker.upper()
    if input_json:
        p = Path(input_json)
        data = json.loads(p.read_text())
        if "R_analysts" in data:
            return data["R_analysts"], f"loaded_from_{p.name}"
        return data, f"loaded_from_{p.name}"

    rng = np.random.default_rng(abs(hash(f"{t_up}_{date}_alg6")) % (2**32))
    r_analysts = {
        "R_tech": {
            "overall_bias": "Bullish" if rng.random() > 0.4 else "Bearish",
            "metrics": {
                "close": round(float(rng.uniform(110, 260)), 2),
                "rsi14": round(float(rng.uniform(35, 74)), 2),
                "macd_hist": round(float(rng.uniform(-1.5, 2.2)), 3),
                "trend": "Above SMA50" if rng.random() > 0.4 else "Below SMA50",
            },
        },
        "R_fund": {
            "overall_bias": "Bullish" if rng.random() > 0.45 else "Bearish",
            "metrics": {
                "pe_ratio": round(float(rng.uniform(16, 40)), 2),
                "roe": round(float(rng.uniform(0.10, 0.34)), 3),
                "operating_margin": round(float(rng.uniform(0.12, 0.31)), 3),
                "debt_to_equity": round(float(rng.uniform(0.25, 1.80)), 2),
            },
        },
        "R_sent": {
            "overall_bias": "Bullish" if rng.random() > 0.5 else "Neutral / Mixed",
            "metrics": {
                "composite_polarity_p_score": round(float(rng.uniform(-0.55, 0.70)), 3),
                "validated_posts": int(rng.integers(25, 70)),
            },
        },
        "R_news": {
            "overall_bias": "Neutral / Mixed" if rng.random() > 0.5 else "Bearish",
            "metrics": {
                "fed_funds_rate_pct": round(float(rng.uniform(3.5, 5.25)), 2),
                "macro_regime": "Hawkish / Tight" if rng.random() > 0.5 else "Accommodative / Stable",
                "catalyst_polarity": round(float(rng.uniform(-0.6, 0.7)), 3),
            },
        },
    }
    return r_analysts, "standalone_pit_bundle"


# --------------------------------------------------------------------------
# Step 1: Retrieve Relevant Episodic Memories
# --------------------------------------------------------------------------
def retrieve_memories(r_analysts):
    tech = r_analysts.get("R_tech", {}).get("metrics", {})
    fund = r_analysts.get("R_fund", {}).get("metrics", {})
    news = r_analysts.get("R_news", {}).get("metrics", {})

    matched = []
    if (fund.get("pe_ratio") or 0) > 30 or (tech.get("rsi14") or 0) > 65:
        matched.append(DEFAULT_EPISODIC_MEMORIES[0])
    if (fund.get("roe") or 0) >= 0.18 or (tech.get("macd_hist") or 0) > 0:
        matched.append(DEFAULT_EPISODIC_MEMORIES[1])
    if "Hawkish" in str(news.get("macro_regime", "")) or (fund.get("debt_to_equity") or 0) > 1.2:
        matched.append(DEFAULT_EPISODIC_MEMORIES[2])
    return matched or [DEFAULT_EPISODIC_MEMORIES[1]]


# --------------------------------------------------------------------------
# Evidence Extraction Helpers
# --------------------------------------------------------------------------
def extract_evidence_scores(r_analysts):
    """Converts raw analyst reports into normalized Bullish and Bearish evidence pools."""
    bull_points, bear_points = [], []
    bull_strength, bear_strength = 0.0, 0.0

    tech = r_analysts.get("R_tech", {})
    tm = tech.get("metrics", {})
    if str(tech.get("overall_bias", "")).lower().startswith("bull") or (tm.get("macd_hist") or 0) > 0:
        bull_points.append(f"Technical momentum supportive (MACD hist={tm.get('macd_hist', 'n/a')}, RSI={tm.get('rsi14', 'n/a')}).")
        bull_strength += 1.2
    else:
        bear_points.append(f"Technical setup weak (MACD hist={tm.get('macd_hist', 'n/a')}, RSI={tm.get('rsi14', 'n/a')}).")
        bear_strength += 1.2

    if (tm.get("rsi14") or 50) > 68:
        bear_points.append(f"Short-term overbought risk with RSI at {tm.get('rsi14')}.")
        bear_strength += 0.6
    elif (tm.get("rsi14") or 50) < 38:
        bull_points.append(f"Oversold mean-reversion setup with RSI at {tm.get('rsi14')}.")
        bull_strength += 0.6

    fund = r_analysts.get("R_fund", {})
    fm = fund.get("metrics", {})
    if (fm.get("roe") or 0) >= 0.15 or str(fund.get("overall_bias", "")).lower().startswith("bull"):
        bull_points.append(f"Strong capital efficiency (ROE={fm.get('roe', 'n/a')}, OpMargin={fm.get('operating_margin', 'n/a')}).")
        bull_strength += 1.3
    if (fm.get("pe_ratio") or 0) > 30:
        bear_points.append(f"Rich valuation multiple (P/E={fm.get('pe_ratio')}) leaves thin margin of safety.")
        bear_strength += 1.0
    elif (fm.get("pe_ratio") or 99) < 22:
        bull_points.append(f"Attractive valuation multiple (P/E={fm.get('pe_ratio')}).")
        bull_strength += 0.9
    if (fm.get("debt_to_equity") or 0) > 1.3:
        bear_points.append(f"Elevated leverage (Debt/Equity={fm.get('debt_to_equity')}) increases refinancing risk.")
        bear_strength += 0.8

    sent = r_analysts.get("R_sent", {})
    sm = sent.get("metrics", {})
    p_score = sm.get("composite_polarity_p_score", 0.0) or 0.0
    if p_score >= 0.15:
        bull_points.append(f"Positive crowd sentiment (P_score={p_score:+.3f}) confirms buying interest.")
        bull_strength += 0.8
    elif p_score <= -0.15:
        bear_points.append(f"Negative retail/news sentiment (P_score={p_score:+.3f}) signals distribution.")
        bear_strength += 0.8

    news = r_analysts.get("R_news", {})
    nm = news.get("metrics", {})
    if "Hawkish" in str(nm.get("macro_regime", "")):
        bear_points.append(f"Macro headwind: {nm.get('macro_regime')} regime (Fed Funds={nm.get('fed_funds_rate_pct')}%).")
        bear_strength += 0.9
    else:
        bull_points.append(f"Supportive macro backdrop: {nm.get('macro_regime', 'Stable')}.")
        bull_strength += 0.7

    if not bull_points:
        bull_points.append("Baseline market liquidity and institutional coverage provide floor support.")
        bull_strength += 0.5
    if not bear_points:
        bear_points.append("General equity volatility and execution risk warrant cautious sizing.")
        bear_strength += 0.5

    return bull_points, bear_points, bull_strength, bear_strength


# --------------------------------------------------------------------------
# Step 2 & 3: Multi-Round Adversarial Debate + Research Manager Adjudication
# --------------------------------------------------------------------------
def run_adversarial_debate(ticker, date, r_analysts, rounds=3):
    t_up = ticker.upper()
    memories = retrieve_memories(r_analysts)
    bull_pts, bear_pts, base_bull, base_bear = extract_evidence_scores(r_analysts)

    debate_history = []
    round_metrics = []
    bull_cum = base_bull
    bear_cum = base_bear

    # Step 2: Iterative Bull vs. Bear Rebuttal Loop (r = 1 .. K)
    for r in range(1, rounds + 1):
        b_pt = bull_pts[(r - 1) % len(bull_pts)]
        br_pt = bear_pts[(r - 1) % len(bear_pts)]
        prev_bear = debate_history[-1]["argument"] if debate_history else "No prior bear claim."

        # Bullish Researcher Turn
        if r == 1:
            bull_arg = f"[Round {r} Opening Bull Case] For {t_up}: {b_pt} Upside catalysts outweigh near-term noise."
            bull_delta = round(0.45 + 0.1 * len(bull_pts), 3)
        else:
            bull_arg = (
                f"[Round {r} Bull Rebuttal] Addressing the Bear's concern ('{prev_bear[:65]}...'): "
                f"{b_pt} Institutional fundamentals and trend structure absorb this risk."
            )
            bull_delta = round(0.35 / r + 0.08 * len(bull_pts), 3)

        bull_cum = round(bull_cum + bull_delta, 3)
        debate_history.append({
            "round": r,
            "speaker": "BullishResearcher",
            "argument": bull_arg,
            "round_score": bull_delta,
            "cumulative_score": bull_cum,
        })

        # Bearish Researcher Turn
        if r == 1:
            bear_arg = (
                f"[Round {r} Bear Counter-Case] Challenging the Bull thesis on {t_up}: {br_pt} "
                f"Downside asymmetry is being underpriced."
            )
            bear_delta = round(0.45 + 0.1 * len(bear_pts), 3)
        else:
            bear_arg = (
                f"[Round {r} Bear Rebuttal] Refuting Bull's Round {r} claim: {br_pt} "
                f"Historical risk premia show drawdowns accelerate when these red flags align."
            )
            bear_delta = round(0.35 / r + 0.08 * len(bear_pts), 3)

        bear_cum = round(bear_cum + bear_delta, 3)
        debate_history.append({
            "round": r,
            "speaker": "BearishResearcher",
            "argument": bear_arg,
            "round_score": bear_delta,
            "cumulative_score": bear_cum,
        })

        round_metrics.append({
            "round": r,
            "bull_score": bull_cum,
            "bear_score": bear_cum,
            "net_advantage": round(bull_cum - bear_cum, 3),
        })

    # Step 3: Research Manager Adjudication
    mem_adj = sum(m["weight_adjustment"] for m in memories)
    final_net_score = round((bull_cum - bear_cum) + mem_adj, 3)

    if final_net_score >= 1.5:
        conviction = "Strong Buy"
    elif final_net_score >= 0.45:
        conviction = "Buy"
    elif final_net_score <= -1.5:
        conviction = "Strong Sell"
    elif final_net_score <= -0.45:
        conviction = "Sell"
    else:
        conviction = "Neutral"

    thesis = (
        f"After {rounds} adversarial debate rounds on {t_up} (as of {date}), the Research Manager "
        f"assigns a '{conviction}' rating (Net Evidence Score: {final_net_score:+.3f}, "
        f"Bull={bull_cum:.2f} vs. Bear={bear_cum:.2f}, Memory Adj={mem_adj:+.2f}). "
        f"Primary upside driver: {bull_pts[0]} Key downside risk: {bear_pts[0]}"
    )

    return {
        "ticker": t_up,
        "evaluation_date": date,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "debate_rounds_K": rounds,
        "conviction_rating": conviction,
        "rating_scale": RATING_SCALE,
        "net_evidence_score": final_net_score,
        "final_bull_score": bull_cum,
        "final_bear_score": bear_cum,
        "memory_adjustment": round(mem_adj, 3),
        "retrieved_memories": memories,
        "synthesized_thesis": thesis,
        "round_progression": round_metrics,
        "debate_transcript": debate_history,
    }


def optional_llm(report):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[llm] ANTHROPIC_API_KEY not set - skipping LLM adjudication")
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-5"),
            max_tokens=900,
            messages=[{
                "role": "user",
                "content": (
                    "You are the Research Manager in TradingAgents. Review this Bull vs. Bear debate "
                    "transcript and write a concise institutional adjudication memo defending the "
                    "final conviction rating. Do not invent numbers.\n\n"
                    + json.dumps(report, indent=2, default=str)
                ),
            }],
        )
        return msg.content[0].text
    except Exception as e:  # noqa
        print(f"[llm] failed: {e}")
        return None


# --------------------------------------------------------------------------
# Visualization: Debate Trajectory + 5-Tier Conviction Scale
# --------------------------------------------------------------------------
def save_chart(report, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prog = pd.DataFrame(report["round_progression"])
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.8), gridspec_kw={"height_ratios": [1.7, 1.0]})

    # Top: Cumulative Bull vs Bear Score across Rounds
    ax[0].plot(prog["round"], prog["bull_score"], marker="o", lw=2, color="#2e7d32", label="Bullish Researcher")
    ax[0].plot(prog["round"], prog["bear_score"], marker="s", lw=2, color="#c62828", label="Bearish Researcher")
    ax[0].fill_between(prog["round"], prog["bull_score"], prog["bear_score"],
                       where=(prog["bull_score"] >= prog["bear_score"]), color="#2e7d32", alpha=0.12)
    ax[0].fill_between(prog["round"], prog["bull_score"], prog["bear_score"],
                       where=(prog["bull_score"] < prog["bear_score"]), color="#c62828", alpha=0.12)
    ax[0].set_xticks(prog["round"])
    ax[0].set_xlabel("Debate Round (r)")
    ax[0].set_ylabel("Cumulative Evidence Score")
    ax[0].set_title(title)
    ax[0].legend(loc="upper left")
    ax[0].grid(True, alpha=0.3)

    # Bottom: 5-Tier Conviction Scale Indicator
    idx = RATING_SCALE.index(report["conviction_rating"])
    colors = ["#b71c1c", "#ef5350", "#9e9e9e", "#66bb6a", "#1b5e20"]
    heights = [1.0 if i == idx else 0.25 for i in range(5)]
    ax[1].bar(RATING_SCALE, heights, color=colors, edgecolor="black", alpha=0.88)
    ax[1].set_ylim(0, 1.25)
    ax[1].set_yticks([])
    ax[1].set_title(
        f"Research Manager Final Conviction: {report['conviction_rating']} "
        f"(Net Score: {report['net_evidence_score']:+.3f})"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Algorithm 6: Multi-Round Adversarial Researcher Debate")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--date", required=True, help="Evaluation date D, YYYY-MM-DD")
    ap.add_argument("--rounds", type=int, default=3, help="Number of Bull vs Bear debate rounds K (default 3)")
    ap.add_argument("--input-json", help="Optional path to Algorithm 5 aggregated JSON")
    ap.add_argument("--llm", action="store_true", help="Add LLM Research Manager memo (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--outdir", default="outputs")
    a = ap.parse_args()

    r_analysts, source_mode = load_or_generate_analysts(a.ticker, a.date, a.input_json)
    report = run_adversarial_debate(a.ticker, a.date, r_analysts, rounds=max(1, a.rounds))
    report["input_source"] = source_mode
    if a.llm:
        report["llm_adjudication"] = optional_llm(report)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.ticker.upper()}_{a.date}_debate"

    (out / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    pd.DataFrame(report["debate_transcript"]).to_csv(out / f"{stem}_transcript.csv", index=False)
    save_chart(report, out / f"{stem}.png", f"{a.ticker.upper()} Adversarial Debate ({a.rounds} Rounds) @ {a.date}")

    md = [
        f"# Adversarial Researcher Debate Report (T_consensus) - {report['ticker']} ({a.date})",
        "",
        f"**Final Conviction Rating (`C_score`): {report['conviction_rating']}** "
        f"(Net Evidence Score: {report['net_evidence_score']:+.3f})",
        f"**Scores:** Bull={report['final_bull_score']:.2f} | Bear={report['final_bear_score']:.2f} "
        f"| Episodic Memory Adj={report['memory_adjustment']:+.2f}",
        "",
        "## Synthesized Investment Thesis",
        report["synthesized_thesis"],
        "",
        "## Retrieved Episodic Memories",
    ]
    for m in report["retrieved_memories"]:
        md.append(f"- **{m['id']} ({m['regime']})**: {m['lesson']} (adj {m['weight_adjustment']:+.2f})")

    md += ["", "## Debate Transcript"]
    for turn in report["debate_transcript"]:
        md.append(f"- **R{turn['round']} | {turn['speaker']}** (+{turn['round_score']:.2f}): {turn['argument']}")

    if report.get("llm_adjudication"):
        md += ["", "## LLM Research Manager Memo", report["llm_adjudication"]]

    (out / f"{stem}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nSaved to {out.resolve()}/{stem}.(json|md|png) and _transcript.csv")


if __name__ == "__main__":
    main()
