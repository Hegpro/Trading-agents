#!/usr/bin/env python3
"""
Algorithm 8 - Multi-Persona Risk Committee Deliberation Algorithm
(TradingAgents project, 100% standalone runnable version)

Input : Trade proposal O_prop (standalone or --order-json from Alg 7),
        portfolio risk state (volatility, drawdown, exposure),
        risk deliberation rounds K_risk (--rounds, default 2)
Output: Risk committee deliberation transcript D_risk and consensus size-scaling
        multiplier gamma in [0.0, 1.0]
        (JSON + Markdown + CSV deliberation log + PNG persona-gamma chart)

Examples:
  python alg8_risk_committee.py --ticker AAPL --date 2025-06-30
  python alg8_risk_committee.py --ticker NVDA --date 2025-06-30 --rounds 3 --drawdown 0.08
  python alg8_risk_committee.py --ticker AAPL --date 2025-06-30 --order-json outputs/AAPL_2025-06-30_trader_order.json
  python alg8_risk_committee.py --ticker AAPL --date 2025-06-30 --llm
"""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Standalone O_prop Loader (loads Alg 7 JSON or generates deterministic proposal)
# --------------------------------------------------------------------------
def load_or_generate_proposal(ticker, date, order_json=None, drawdown_override=None, exposure_override=None):
    t_up = ticker.upper()
    rng = np.random.default_rng(abs(hash(f"{t_up}_{date}_alg8")) % (2**32))

    if order_json:
        p = Path(order_json)
        data = json.loads(p.read_text())
        o_prop = data.get("order_proposal_O_prop", {})
        pg = data.get("price_grounding", {})
        port = data.get("portfolio_state", {})
        proposal = {
            "action": o_prop.get("action", "BUY"),
            "quantity_Q_target": int(o_prop.get("quantity_Q_target", 50)),
            "limit_price": float(o_prop.get("limit_price", 150.0)),
            "order_notional": float(o_prop.get("order_notional", 7500.0)),
            "pct_of_equity": float(o_prop.get("pct_of_equity", 7.5)),
            "atr_pct": float(pg.get("atr_pct", 2.2)),
            "risk_reward_ratio": float(o_prop.get("risk_reward_ratio", 1.75)),
            "total_equity": float(port.get("total_equity", 100000.0)),
        }
        source = f"loaded_from_{p.name}"
    else:
        spot = round(float(rng.uniform(110.0, 260.0)), 2)
        qty = int(rng.integers(30, 120))
        notional = round(spot * qty, 2)
        equity = 100000.0
        proposal = {
            "action": str(rng.choice(["BUY", "SELL"], p=[0.7, 0.3])),
            "quantity_Q_target": qty,
            "limit_price": spot,
            "order_notional": notional,
            "pct_of_equity": round((notional / equity) * 100.0, 2),
            "atr_pct": round(float(rng.uniform(1.2, 4.5)), 2),
            "risk_reward_ratio": 1.75,
            "total_equity": equity,
        }
        source = "standalone_proposal"

    risk_context = {
        "portfolio_drawdown": float(drawdown_override) if drawdown_override is not None else round(float(rng.uniform(0.01, 0.12)), 3),
        "sector_exposure_pct": float(exposure_override) if exposure_override is not None else round(float(rng.uniform(10.0, 38.0)), 1),
        "liquidity_tier": "High (Tier-1 Large Cap)" if proposal["order_notional"] < 50000 else "Moderate",
    }
    return proposal, risk_context, source


# --------------------------------------------------------------------------
# Step 2 & 3: Tri-Partite Risk Committee Deliberation Loop (r = 1 .. K_risk)
# --------------------------------------------------------------------------
def run_risk_deliberation(ticker, date, proposal, risk_ctx, rounds=2):
    t_up = ticker.upper()
    action = proposal["action"]
    q_target = proposal["quantity_Q_target"]
    atr_pct = proposal["atr_pct"]
    pct_eq = proposal["pct_of_equity"]
    dd = risk_ctx["portfolio_drawdown"]
    sec_exp = risk_ctx["sector_exposure_pct"]

    if action == "HOLD" or q_target == 0:
        return {
            "ticker": t_up,
            "evaluation_date": date,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "deliberation_rounds_K_risk": rounds,
            "proposal": proposal,
            "risk_context": risk_ctx,
            "consensus_gamma": 0.0,
            "recommended_quantity": 0,
            "risk_verdict": "NO_EXPOSURE (HOLD)",
            "round_gammas": [],
            "deliberation_transcript": [],
        }

    # Base persona preferences derived from quantitative risk factors
    # Aggressive prefers high gamma (0.85 - 1.00) unless extreme drawdown
    agg_base = float(np.clip(1.00 - max(0.0, dd - 0.10) * 1.5 - max(0.0, atr_pct - 4.0) * 0.05, 0.70, 1.00))

    # Conservative penalizes high volatility (ATR%), drawdown, and sector concentration
    cons_penalty = (
        max(0.0, atr_pct - 2.0) * 0.12
        + max(0.0, dd - 0.04) * 3.0
        + max(0.0, sec_exp - 25.0) * 0.015
        + max(0.0, pct_eq - 12.0) * 0.02
    )
    cons_base = float(np.clip(0.85 - cons_penalty, 0.0, 0.85))

    transcript = []
    round_gammas = []
    curr_agg = agg_base
    curr_cons = cons_base
    curr_neut = 0.5 * (curr_agg + curr_cons)

    for r in range(1, rounds + 1):
        # 1. Aggressive (Risk-Seeking) Analyst
        if r > 1:
            curr_agg = round(float(np.clip(curr_agg - 0.03 * (1.0 - curr_cons), 0.65, 1.0)), 3)
        else:
            curr_agg = round(curr_agg, 3)

        agg_arg = (
            f"[Round {r} Aggressive] {action} {q_target} sh of {t_up} ({pct_eq:.1f}% equity) offers a "
            f"1:{proposal['risk_reward_ratio']} R:R bracket. Under-sizing alpha erodes portfolio Sharpe; "
            f"recommend gamma={curr_agg:.2f}."
        )
        transcript.append({
            "round": r,
            "persona": "AggressiveRiskAnalyst",
            "proposed_gamma": curr_agg,
            "argument": agg_arg,
        })

        # 2. Conservative (Risk-Averse) Analyst
        if r > 1:
            curr_cons = round(float(np.clip(curr_cons + 0.04 * (curr_agg - curr_cons), 0.0, 0.90)), 3)
        else:
            curr_cons = round(curr_cons, 3)

        risk_flags = []
        if atr_pct > 2.5:
            risk_flags.append(f"elevated volatility (ATR={atr_pct:.2f}%)")
        if dd > 0.05:
            risk_flags.append(f"active drawdown ({dd*100:.1f}%)")
        if sec_exp > 25.0:
            risk_flags.append(f"sector concentration ({sec_exp:.1f}%)")
        flag_str = ", ".join(risk_flags) if risk_flags else "baseline tail-risk exposure"

        cons_arg = (
            f"[Round {r} Conservative] Flagging {flag_str}. Full notional (${proposal['order_notional']:,.2f}) "
            f"risks compounding drawdown if stop-loss gaps; cap sizing at gamma={curr_cons:.2f}."
        )
        transcript.append({
            "round": r,
            "persona": "ConservativeRiskAnalyst",
            "proposed_gamma": curr_cons,
            "argument": cons_arg,
        })

        # 3. Neutral (Balanced) Analyst Arbitrator
        # Slight conservative tilt (0.45 Aggressive / 0.55 Conservative) for institutional capital preservation
        curr_neut = round(float(np.clip(0.45 * curr_agg + 0.55 * curr_cons, 0.0, 1.0)), 3)
        neut_arg = (
            f"[Round {r} Neutral] Balancing upside capture (gamma={curr_agg:.2f}) against tail-risk limits "
            f"(gamma={curr_cons:.2f}): optimal Sharpe-adjusted scaling multiplier is gamma={curr_neut:.2f}."
        )
        transcript.append({
            "round": r,
            "persona": "NeutralRiskAnalyst",
            "proposed_gamma": curr_neut,
            "argument": neut_arg,
        })

        round_gammas.append({
            "round": r,
            "aggressive_gamma": curr_agg,
            "conservative_gamma": curr_cons,
            "neutral_consensus_gamma": curr_neut,
        })

    final_gamma = round(curr_neut, 3)
    rec_qty = math.floor(q_target * final_gamma)

    if final_gamma >= 0.80:
        verdict = "APPROVE_FULL_OR_NEAR_FULL"
    elif final_gamma >= 0.35:
        verdict = "APPROVE_SCALED_DOWN"
    else:
        verdict = "RECOMMEND_VETO_OR_MINIMAL"

    return {
        "ticker": t_up,
        "evaluation_date": date,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "deliberation_rounds_K_risk": rounds,
        "proposal": proposal,
        "risk_context": risk_ctx,
        "consensus_gamma": final_gamma,
        "recommended_quantity": int(rec_qty),
        "recommended_notional": round(rec_qty * proposal["limit_price"], 2),
        "risk_verdict": verdict,
        "round_gammas": round_gammas,
        "deliberation_transcript": transcript,
    }


def optional_llm(report):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[llm] ANTHROPIC_API_KEY not set - skipping LLM risk summary")
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-5"),
            max_tokens=750,
            messages=[{
                "role": "user",
                "content": (
                    "You are the Chief Risk Officer summarizing the Risk Committee deliberation for the "
                    "Portfolio Manager. Using ONLY this JSON, write a concise risk memo explaining the "
                    "Aggressive vs. Conservative debate and justifying the consensus gamma multiplier.\n\n"
                    + json.dumps(report, indent=2, default=str)
                ),
            }],
        )
        return msg.content[0].text
    except Exception as e:  # noqa
        print(f"[llm] failed: {e}")
        return None


# --------------------------------------------------------------------------
# Visualization: Persona Gamma Convergence + Proposed vs. Risk-Adjusted Size
# --------------------------------------------------------------------------
def save_chart(report, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    rg = pd.DataFrame(report["round_gammas"])
    if not rg.empty:
        ax[0].plot(rg["round"], rg["aggressive_gamma"], marker="^", lw=2, color="#2e7d32", label="Aggressive")
        ax[0].plot(rg["round"], rg["conservative_gamma"], marker="v", lw=2, color="#c62828", label="Conservative")
        ax[0].plot(rg["round"], rg["neutral_consensus_gamma"], marker="o", lw=2.4, color="#1565c0", ls="--", label="Neutral (Consensus γ)")
        ax[0].set_xticks(rg["round"])
        ax[0].set_ylim(0.0, 1.08)
        ax[0].set_xlabel("Deliberation Round (r)")
        ax[0].set_ylabel("Size Scaling Multiplier (γ)")
        ax[0].set_title(f"Risk Committee Convergence (Final γ = {report['consensus_gamma']:.2f})")
        ax[0].legend(loc="lower left")
        ax[0].grid(True, alpha=0.3)
    else:
        ax[0].text(0.5, 0.5, "HOLD — No Active Risk Deliberation", ha="center", va="center")

    orig_q = report["proposal"]["quantity_Q_target"]
    adj_q = report["recommended_quantity"]
    ax[1].bar(["Trader Q_target", "Risk-Adjusted Q"], [orig_q, adj_q],
              color=["#90a4ae", "#1565c0"], edgecolor="black", alpha=0.88)
    ax[1].set_ylabel("Shares")
    ax[1].set_title(f"Sizing Impact: {orig_q} → {adj_q} sh ({report['risk_verdict']})")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Algorithm 8: Multi-Persona Risk Committee Deliberation")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--date", required=True, help="Evaluation date D, YYYY-MM-DD")
    ap.add_argument("--rounds", type=int, default=2, help="Risk deliberation rounds K_risk (default 2)")
    ap.add_argument("--order-json", help="Optional path to Algorithm 7 trader order JSON")
    ap.add_argument("--drawdown", type=float, help="Override current portfolio drawdown (e.g. 0.06 for 6%%)")
    ap.add_argument("--exposure", type=float, help="Override current sector exposure %% (e.g. 28.0)")
    ap.add_argument("--llm", action="store_true", help="Add LLM Chief Risk Officer memo")
    ap.add_argument("--outdir", default="outputs")
    a = ap.parse_args()

    proposal, risk_ctx, src = load_or_generate_proposal(
        a.ticker, a.date, a.order_json, a.drawdown, a.exposure
    )
    report = run_risk_deliberation(a.ticker, a.date, proposal, risk_ctx, rounds=max(1, a.rounds))
    report["input_source"] = src

    if a.llm:
        report["llm_risk_memo"] = optional_llm(report)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.ticker.upper()}_{a.date}_risk_committee"

    (out / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    pd.DataFrame(report["deliberation_transcript"]).to_csv(out / f"{stem}_transcript.csv", index=False)
    save_chart(report, out / f"{stem}.png", f"{a.ticker.upper()} Risk Committee Deliberation @ {a.date}")

    md = [
        f"# Risk Committee Deliberation Report (D_risk) - {report['ticker']} ({a.date})",
        "",
        f"**Consensus Scaling Factor (`γ`): {report['consensus_gamma']:.3f}** | **Verdict:** `{report['risk_verdict']}`",
        f"**Sizing Recommendation:** {proposal['action']} {proposal['quantity_Q_target']} sh → "
        f"**{report['recommended_quantity']} sh** (${report['recommended_notional']:,.2f})",
        "",
        "## Risk Context",
        f"- Volatility (ATR%): {proposal['atr_pct']:.2f}%",
        f"- Active Portfolio Drawdown: {risk_ctx['portfolio_drawdown']*100:.1f}%",
        f"- Sector Exposure: {risk_ctx['sector_exposure_pct']:.1f}%",
        f"- Liquidity Tier: {risk_ctx['liquidity_tier']}",
        "",
        "## Deliberation Transcript",
    ]
    for turn in report["deliberation_transcript"]:
        md.append(f"- **R{turn['round']} | {turn['persona']}** (γ={turn['proposed_gamma']:.2f}): {turn['argument']}")

    if report.get("llm_risk_memo"):
        md += ["", "## LLM Chief Risk Officer Memo", report["llm_risk_memo"]]

    (out / f"{stem}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nSaved to {out.resolve()}/{stem}.(json|md|png) and _transcript.csv")


if __name__ == "__main__":
    main()
