#!/usr/bin/env python3
"""
Algorithm 7 - Trader Price-Grounding & Order Sizing
(TradingAgents project, standalone runnable version; manual pages 14-15)

Input : consensus thesis T_consensus, conviction C_score (Strong Sell .. Strong Buy), verified spot price P_t on
        date D, portfolio state Pi (cash, total equity, holdings), volatility ATR14
Output: grounded trade proposal O_prop = (Action, Q_target, P_t, StopLoss, TakeProfit, Rationale)  (JSON + MD + CSV + PNG)

Steps (as in the manual)
  1  Price grounding: P_t must exist and be > 0, else PriceGroundingException
  2  Retrieve trader lessons from the episodic memory M_trader (optional --memory-file)
  3  Action and Q_target:
       Buy / Strong Buy   -> BUY,  Q = min(floor(equity x w / P_t), floor(cash / P_t))
       Sell / Strong Sell -> SELL, Q = min(floor(equity x w / P_t), current holdings of T)
       Neutral            -> HOLD, Q = 0
  4  ATR brackets:  BUY  StopLoss = P_t - 2.0 x ATR14, TakeProfit = P_t + 3.5 x ATR14
                    SELL StopLoss = P_t + 2.0 x ATR14, TakeProfit = P_t - 3.5 x ATR14
  5  Return O_prop

Where the inputs come from
  C_score / T_consensus : Algorithm 6 output (pass --consensus-json file) or type them: --cscore Buy --thesis "..."
  P_t and ATR14         : your OHLCV CSV (--csv) or Yahoo Finance; the last bar on or before D is used (no look-ahead).
                          --price overrides P_t, --atr overrides ATR14, --tech-json reads ATR14 from Algorithm 1 output.
  Portfolio Pi          : --cash, --equity, --holdings (e.g. --holdings 10)

Examples
  python alg7_trader_order_sizing.py --ticker AAPL --date 2025-06-30 --cscore Buy --cash 100000 --equity 100000
  python alg7_trader_order_sizing.py --ticker AAPL --date 2025-06-30 --cscore "Strong Sell" --holdings 40 --cash 50000 --equity 120000
  python alg7_trader_order_sizing.py --ticker AAPL --date 2025-06-30 --consensus-json alg6_output.json --csv px.csv
  python alg7_trader_order_sizing.py --ticker AAPL --date 2025-06-30 --cscore Buy --memory-file lessons.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:  # optional: read keys from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

TIERS = ["Strong Sell", "Sell", "Neutral", "Buy", "Strong Buy"]
BASE_WEIGHT = {"Strong Buy": 0.10, "Buy": 0.05, "Strong Sell": 0.10, "Sell": 0.05}   # share of equity per order
MAX_WEIGHT, MIN_WEIGHT = 0.15, 0.01
SL_MULT_DEFAULT, TP_MULT_DEFAULT = 2.0, 3.5                                           # manual, step 4


class PriceGroundingException(Exception):
    pass


# ------------------------------------------------------------------ reading Algorithm 6 output (tolerant)
def _norm(k):
    return "".join(ch for ch in str(k).lower() if ch.isalnum())


def find_key(obj, names):
    """Depth-first search of nested dict/list for the first key whose normalised name is in `names`."""
    names = {_norm(n) for n in names}
    stack = [obj]
    while stack:
        o = stack.pop(0)
        if isinstance(o, dict):
            for k, v in o.items():
                if _norm(k) in names and v not in (None, "", [], {}):
                    return v
            stack += list(o.values())
        elif isinstance(o, list):
            stack += o
    return None


def read_consensus(path):
    """Return (C_score tier, thesis text) from an Algorithm 6 JSON, whatever its exact key names are."""
    j = json.loads(Path(path).read_text())
    raw = find_key(j, ["C_score", "cscore", "conviction", "conviction_rating", "conviction_score", "rating",
                       "final_rating", "final_recommendation", "recommendation", "tier"])
    thesis = find_key(j, ["T_consensus", "tconsensus", "thesis", "consensus_thesis", "investment_thesis",
                          "synthesized_thesis", "consensus"])
    tier = None
    if raw is not None:
        key = _norm(raw if isinstance(raw, str) else json.dumps(raw))
        for t in sorted(TIERS, key=lambda x: -len(x)):          # longest first so "Strong Buy" wins over "Buy"
            if _norm(t) in key:
                tier = t
                break
    return tier, (thesis if isinstance(thesis, str) else json.dumps(thesis) if thesis else "")


# ------------------------------------------------------------------ market data (point-in-time)
def load_bars(ticker, date, csv_path):
    D = pd.Timestamp(date).normalize()
    if csv_path:
        df = pd.read_csv(csv_path)
        dc = next((c for c in df.columns if c.strip().lower() in ("date", "datetime", "timestamp")), df.columns[0])
        df[dc] = pd.to_datetime(df[dc], utc=True, errors="coerce").dt.tz_localize(None)
        df = df.dropna(subset=[dc]).set_index(dc)
        df.columns = [c.strip().title() for c in df.columns]
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("Install yfinance:  pip install yfinance   (or pass --csv / --price and --atr)")
        df = yf.download(ticker, start=(D - pd.Timedelta(days=120)).strftime("%Y-%m-%d"),
                         end=(D + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    need = ["High", "Low", "Close"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"Data is missing columns {miss}. Found: {list(df.columns)}")
    df = df.sort_index()
    df = df[df.index <= D + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]          # nothing after D
    assert df.empty or df.index.max() < D + pd.Timedelta(days=1), "Look-ahead leakage!"
    return df.dropna(subset=need)


def atr14(df):
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()                  # Wilder smoothing


# ------------------------------------------------------------------ memory + conviction mapping
def retrieve_memories(path, thesis, cscore):
    """Return lessons whose keywords overlap the thesis / rating (simple keyword retrieval)."""
    if not path:
        return []
    try:
        mem = json.loads(Path(path).read_text())
    except Exception as e:  # noqa
        print(f"[memory] could not read {path}: {e}")
        return []
    text = f"{thesis} {cscore}".lower()
    hits = []
    for m in mem:
        kws = [k.lower() for k in m.get("keywords", [])]
        if not kws or any(k in text for k in kws):
            hits.append(m)
    return hits


def map_conviction_to_weight(cscore, lessons):
    """Strong ratings get a larger share of equity. Lessons nudge it: effect 'reduce' -x%, 'increase' +x%."""
    w = BASE_WEIGHT[cscore]
    applied = []
    for m in lessons:
        eff, pct = m.get("effect"), float(m.get("pct", 20)) / 100
        if eff == "reduce":
            w *= 1 - pct
        elif eff == "increase":
            w *= 1 + pct
        else:
            continue
        applied.append(f"{eff} {pct * 100:.0f}%: {m.get('lesson', '')}")
    return float(min(max(w, MIN_WEIGHT), MAX_WEIGHT)), applied


# ------------------------------------------------------------------ the algorithm
def trade_proposal(ticker, cscore, thesis, Pt, atr, equity, cash, held, lessons, sl_mult, tp_mult):
    if Pt is None or not np.isfinite(Pt) or Pt <= 0:                                  # Step 1
        raise PriceGroundingException("Invalid market price")
    if cscore not in TIERS:
        raise ValueError(f"C_score must be one of {TIERS}")
    notes = []
    if cscore in ("Buy", "Strong Buy"):                                               # Step 3
        action = "BUY"
        w, applied = map_conviction_to_weight(cscore, lessons)
        want = math.floor(equity * w / Pt)
        afford = math.floor(cash / Pt)
        q = min(want, afford)
        notes += [f"Target allocation {w * 100:.1f}% of equity = {want} shares", f"Cash allows {afford} shares"]
        if afford < want:
            notes.append("Order capped by available cash")
    elif cscore in ("Sell", "Strong Sell"):
        action = "SELL"
        w, applied = map_conviction_to_weight(cscore, lessons)
        want = math.floor(equity * w / Pt)
        q = min(want, int(held))
        notes += [f"Target allocation {w * 100:.1f}% of equity = {want} shares", f"Current holdings {int(held)} shares"]
        if held < want:
            notes.append("Order capped by current holdings (no short selling)")
    else:
        action, w, applied, q = "HOLD", 0.0, [], 0
        notes.append("Neutral conviction: no order")
    if action != "HOLD" and q == 0:
        notes.append("Quantity is 0, so the order is effectively a HOLD")
    stop = take = None
    if action != "HOLD" and atr is not None and np.isfinite(atr) and atr > 0:         # Step 4
        sign = 1 if action == "BUY" else -1
        stop, take = Pt - sign * sl_mult * atr, Pt + sign * tp_mult * atr
    elif action != "HOLD":
        notes.append("ATR14 unavailable: no stop-loss / take-profit computed")
    rationale = f"{cscore} on {ticker}. " + (thesis.strip() + " " if thesis else "") + "; ".join(notes) + "."
    return {"action": action, "q_target": int(q), "price": round(float(Pt), 4),
            "stop_loss": None if stop is None else round(float(stop), 4),
            "take_profit": None if take is None else round(float(take), 4),
            "weight_allocation": round(w, 4), "order_value": round(q * Pt, 2),
            "risk_per_share": None if stop is None else round(abs(Pt - stop), 4),
            "reward_risk": None if stop is None else round(abs(take - Pt) / abs(Pt - stop), 2),
            "rationale": rationale, "lesson_adjustments": applied, "notes": notes}


def optional_llm(report):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[llm] ANTHROPIC_API_KEY not set - skipping LLM rationale")
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=500,
            messages=[{"role": "user", "content":
                       "You are a trader. Write a short rationale for this order proposal using ONLY the numbers given.\n\n"
                       + json.dumps(report, indent=2, default=str)}])
        return msg.content[0].text
    except Exception as e:  # noqa
        print(f"[llm] failed: {e}")
        return None


def save_chart(df, prop, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.tail(60)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(d.index, d["Close"], color="#2B3A28", lw=1.6, label="Close")
    ax.axhline(prop["price"], color="#555", ls=":", lw=1, label=f"Entry {prop['price']:.2f}")
    if prop["stop_loss"] is not None:
        ax.axhline(prop["stop_loss"], color="#C0504D", ls="--", label=f"Stop-loss {prop['stop_loss']:.2f}")
        ax.axhline(prop["take_profit"], color="#4E7A45", ls="--", label=f"Take-profit {prop['take_profit']:.2f}")
        lo, hi = sorted([prop["stop_loss"], prop["take_profit"]])
        ax.axhspan(lo, hi, color="#8DB580", alpha=0.12)
    ax.set_title(f"{title}  |  {prop['action']} {prop['q_target']} shares")
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Algorithm 7: Trader Price-Grounding & Order Sizing"
    )
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--date", required=True, help="Analysis date D, YYYY-MM-DD")
    ap.add_argument("--cscore", help="Conviction: " + ", ".join(TIERS))
    ap.add_argument("--thesis", default="", help="T_consensus text (optional)")
    ap.add_argument("--consensus-json", help="Algorithm 6 output JSON")
    ap.add_argument("--csv", help="Own OHLCV CSV (Date, High, Low, Close ...)")
    ap.add_argument("--price", type=float, help="Verified spot price override P_t")
    ap.add_argument("--atr", type=float, help="ATR14 override")
    ap.add_argument("--tech-json", help="Algorithm 1 JSON; ATR14 is read from it")
    ap.add_argument("--cash", type=float, default=100000.0)
    ap.add_argument("--equity", type=float, default=None)
    ap.add_argument("--holdings", type=float, default=0.0)
    ap.add_argument("--sl-mult", type=float, default=SL_MULT_DEFAULT)
    ap.add_argument("--tp-mult", type=float, default=TP_MULT_DEFAULT)
    ap.add_argument("--memory-file", help="JSON memory lessons file")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--outdir", default="outputs")

    a = ap.parse_args()

    T, D = a.ticker.upper(), a.date

    # --------------------------------------------------
    # STEP 1: Get conviction score and investment thesis
    # --------------------------------------------------

    cscore, thesis = a.cscore, a.thesis

    if a.consensus_json:
        c6, t6 = read_consensus(a.consensus_json)

        if not c6 and not cscore:
            sys.exit(
                f"Could not find a 5-tier rating ({', '.join(TIERS)}) "
                f"in {a.consensus_json}. Pass it using --cscore."
            )

        cscore = cscore or c6
        thesis = thesis or t6

    if not cscore:
        sys.exit(
            "Give the conviction with --cscore or --consensus-json."
        )

    cscore = next(
        (t for t in TIERS if t.lower() == str(cscore).strip().lower()),
        cscore
    )

    if cscore not in TIERS:
        sys.exit(f"C_score must be one of {TIERS}")

    # --------------------------------------------------
    # STEP 2: Price and ATR grounding
    # --------------------------------------------------

    df, Pt, atr_v, src = None, a.price, a.atr, {}

    if a.price is not None:
        src["price"] = "--price override"

    if a.atr is not None:
        src["atr14"] = "--atr override"

    # Read ATR from Algorithm 1 JSON if provided
    if atr_v is None and a.tech_json:
        tech_data = json.loads(Path(a.tech_json).read_text())

        atr_v = (
            tech_data.get("indicators", {}).get("ATR14")
        )

        if atr_v is not None:
            src["atr14"] = "Algorithm 1 JSON"

    # Load historical bars if either price or ATR is missing
    if Pt is None or atr_v is None:

        df = load_bars(T, D, a.csv)

        if df.empty:
            sys.exit("No price bars available on or before D.")

        # Get price
        if Pt is None:
            Pt = float(df["Close"].iloc[-1])

            src["price"] = (
                f"last close on or before D ({df.index[-1].date()})"
            )

        # Calculate ATR if not already available
        if atr_v is None:
            atr_v = float(atr14(df).iloc[-1])

            src["atr14"] = "computed (Wilder, 14 bars)"

    # Validate grounded inputs
    if Pt is None or Pt <= 0:
        sys.exit("Invalid or missing spot price.")

    if atr_v is None or atr_v <= 0:
        sys.exit("Invalid or missing ATR14.")

    # --------------------------------------------------
    # STEP 3: Portfolio and memory inputs
    # --------------------------------------------------

    equity = (
        a.equity
        if a.equity is not None
        else a.cash + a.holdings * Pt
    )

    lessons = retrieve_memories(
        a.memory_file, thesis, cscore
    )

    # --------------------------------------------------
    # STEP 4: Generate trade proposal
    # --------------------------------------------------

    try:
        prop = trade_proposal(
            T,
            cscore,
            thesis,
            Pt,
            atr_v,
            equity,
            a.cash,
            a.holdings,
            lessons,
            a.sl_mult,
            a.tp_mult
        )

    except PriceGroundingException as e:
        sys.exit(f"PriceGroundingException: {e}")

    # --------------------------------------------------
    # STEP 5: Generate main report
    # --------------------------------------------------

    report = {
        "ticker": T,
        "evaluation_date": D,
        "C_score": cscore,
        "T_consensus": thesis,

        "portfolio": {
            "available_cash": a.cash,
            "total_equity": equity,
            "current_holdings": a.holdings
        },

        "atr14": round(float(atr_v), 4),

        "multiples": {
            "stop": a.sl_mult,
            "take": a.tp_mult
        },

        "lessons_retrieved": lessons,
        "data_sources": src,
        "O_prop": prop
    }

    if a.llm:
        report["llm_rationale"] = optional_llm(report)

    # --------------------------------------------------
    # STEP 6: Additional order proposal fields
    # --------------------------------------------------

    report["order_proposal_O_prop"] = {
        "action": prop["action"],
        "quantity_Q_target": prop["q_target"],
        "limit_price": prop["price"],
        "order_notional": prop["order_value"],

        "pct_of_equity": (
            round(prop["order_value"] / equity * 100, 2)
            if equity else 0
        ),

        "risk_reward_ratio": prop["reward_risk"] or 1.75,
        "stop_loss": prop["stop_loss"],
        "take_profit": prop["take_profit"]
    }

    report["price_grounding"] = {
        "spot_price": prop["price"],
        "atr14": report["atr14"],

        "atr_pct": (
            round(report["atr14"] / prop["price"] * 100, 2)
            if prop["price"] else None
        )
    }

    report["portfolio_state"] = {
        "total_equity": equity,
        "available_cash": a.cash,
        "current_holdings": a.holdings
    }

    # --------------------------------------------------
    # STEP 7: Save JSON, CSV and chart
    # --------------------------------------------------

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    stem = f"{T}_{D}_trade_proposal"

    (out / f"{stem}.json").write_text(
        json.dumps(report, indent=2, default=str)
    )

    pd.DataFrame([{
        "ticker": T,
        "date": D,
        "action": prop["action"],
        "quantity": prop["q_target"],
        "price": prop["price"],
        "stop_loss": prop["stop_loss"],
        "take_profit": prop["take_profit"],
        "order_value": prop["order_value"],
        "reward_risk": prop["reward_risk"]
    }]).to_csv(
        out / f"{stem}.csv",
        index=False
    )

    if df is not None:
        save_chart(
            df,
            prop,
            out / f"{stem}.png",
            f"{T} order proposal @ {D}"
        )

    # --------------------------------------------------
    # STEP 8: Generate Markdown report
    # --------------------------------------------------

    md = [
        f"# Trade Proposal O_prop - {T}, as of {D}",
        "",
        f"**{prop['action']} {prop['q_target']} shares @ "
        f"{prop['price']}** (conviction: {cscore})",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Action | {prop['action']} |",
        f"| Q_target | {prop['q_target']} |",
        f"| Price P_t | {prop['price']} |",
        f"| StopLoss | {prop['stop_loss']} |",
        f"| TakeProfit | {prop['take_profit']} |",
        f"| Order value | {prop['order_value']} |",
        f"| Reward : risk | {prop['reward_risk']} |",
        "",
        "## Sizing logic"
    ]

    md += [
        f"- {n}" for n in prop["notes"]
    ]

    md += [
        "",
        "## Inputs",
        f"- Cash {a.cash:,.0f}, equity {equity:,.0f}, "
        f"holdings {a.holdings:g} shares",
        f"- ATR14 {report['atr14']} "
        f"({src.get('atr14', 'n/a')}); "
        f"stop {a.sl_mult}x, take-profit {a.tp_mult}x ATR",
        f"- Price source: {src.get('price', 'n/a')}"
    ]

    if prop["lesson_adjustments"]:
        md += [
            "",
            "## Memory lessons applied"
        ] + [
            f"- {x}" for x in prop["lesson_adjustments"]
        ]

    md += [
        "",
        "## Rationale",
        prop["rationale"]
    ]

    if report.get("llm_rationale"):
        md += [
            "",
            "## LLM rationale",
            report["llm_rationale"]
        ]

    (out / f"{stem}.md").write_text(
        "\n".join(md)
    )

    # --------------------------------------------------
    # STEP 9: Display output
    # --------------------------------------------------

    print("\n".join(md))

    print(
        f"\nSaved to {out.resolve()}/{stem}.(json|md|csv|png)"
    )


if __name__ == "__main__":
    main()