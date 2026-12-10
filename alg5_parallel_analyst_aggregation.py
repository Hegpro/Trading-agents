#!/usr/bin/env python3
"""
Algorithm 5 - Parallel Multi-Modal Analyst Aggregation (ReAct loop + fan-out + join barrier)
(TradingAgents project, standalone runnable version; manual pages 11-12)

Input : ticker T, evaluation date D, analyst team A_team, domain tool registry T_tools
Output: consolidated report bundle R_analysts = {R_tech, R_fund, R_sent, R_news}  (JSON + Markdown + CSV + PNG)

How it maps to the manual
  Step 1  shared dictionary R_analysts = {}
  Step 2  one parallel branch (thread) per analyst, each with its own msg_history and step_count
  Step 3  ReAct loop per analyst:  Thought -> tool call -> observation -> ... -> final structured report,
          stopping at MAX_REACT_STEPS. The vendor tools are YOUR Algorithm 1, 2 and 4 scripts (plus a small
          sentiment tool), always called with cutoff_date = D (point-in-time, no look-ahead).
  Step 4  synchronisation barrier: wait until every branch has finished
  Step 5  return the consolidated bundle R_analysts

No LLM or API key is needed: the reasoning node is a deterministic rule-based policy so results are
repeatable. --llm adds an optional Claude narrative over the final bundle (needs ANTHROPIC_API_KEY).

Put this file in the SAME folder as:
  alg1_technical_analysis.py, alg2_fundamental_analysis.py, alg4_macro_news_analysis.py
(or pass --scripts-dir), plus alg3_social_sentiment.py for the sentiment analyst. Their own .env keys (SEC_USER_AGENT, FINNHUB_API_KEY, ...) are picked up by them.

Examples
  python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30
  python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30 --skip-insiders --news-csv my_news.csv
  python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30 --social-csv posts.csv --company "Apple,iPhone"   # posts.csv: timestamp,source,text,upvotes,comments,author
  python alg5_parallel_analyst_aggregation.py --ticker AAPL --date 2025-06-30 --analysts technical,news
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

try:  # optional: read keys from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MAX_REACT_STEPS_DEFAULT = 4
HERE = Path(__file__).resolve().parent

ROLES = {  # role -> (report key, script file, human label)
    "technical":   ("R_tech", "alg1_technical_analysis.py", "Technical analyst (Algorithm 1)"),
    "fundamental": ("R_fund", "alg2_fundamental_analysis.py", "Fundamental analyst (Algorithm 2)"),
    "sentiment":   ("R_sent", "alg3_social_sentiment.py", "Sentiment analyst (Algorithm 3)"),
    "news":        ("R_news", "alg4_macro_news_analysis.py", "News & macro analyst (Algorithm 4)"),
}

POS = ["surge", "beat", "beats", "growth", "strong", "bullish", "upgrade", "record", "gain", "gains", "rally",
       "profit", "buy", "outperform", "love", "great", "up", "soar", "boost", "positive"]
NEG = ["plunge", "miss", "misses", "weak", "bearish", "downgrade", "loss", "losses", "fall", "falls", "drop",
       "lawsuit", "probe", "sell", "underperform", "fear", "crash", "decline", "cut", "negative", "layoff"]


# ------------------------------------------------------------------ vendor tools (cutoff_date = D enforced)
def run_script(script, args, workdir, timeout):
    """Run one of the algorithm scripts as a subprocess and return (returncode, tail of stdout/stderr)."""
    cmd = [sys.executable, str(script)] + [str(x) for x in args]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=workdir)
    return p.returncode, (p.stdout + "\n" + p.stderr).strip()


def find_json(folder, suffix):
    hits = sorted(Path(folder).glob(f"*_{suffix}.json"))
    return json.loads(hits[0].read_text()) if hits else None


def tool_technical(a, D, outdir, attempt):
    out = outdir / "tools" / "technical"
    args = ["--ticker", a.ticker, "--date", D, "--outdir", out]
    if a.csv:
        args += ["--csv", a.csv]
    rc, log = run_script(a.scripts_dir / ROLES["technical"][1], args, outdir, a.timeout)
    rep = find_json(out, "technical") if rc == 0 else None
    return rep, log


def tool_fundamental(a, D, outdir, attempt):
    out = outdir / "tools" / "fundamental"
    args = ["--ticker", a.ticker, "--date", D, "--outdir", out]
    if a.skip_insiders or attempt > 0:      # retry path: drop the slow Form 4 download
        args.append("--skip-insiders")
    if a.price:
        args += ["--price", a.price]
    if a.facts_json:
        args += ["--facts-json", a.facts_json]
    rc, log = run_script(a.scripts_dir / ROLES["fundamental"][1], args, outdir, a.timeout)
    rep = find_json(out, "fundamental") if rc == 0 else None
    return rep, log


def tool_news(a, D, outdir, attempt):
    out = outdir / "tools" / "news"
    args = ["--ticker", a.ticker, "--date", D, "--outdir", out, "--sector", a.sector]
    if a.company:
        args += ["--company", a.company]
    if a.news_csv:
        args += ["--news-csv", a.news_csv]
    if a.fred_dir:
        args += ["--fred-dir", a.fred_dir]
    rc, log = run_script(a.scripts_dir / ROLES["news"][1], args, outdir, a.timeout)
    rep = find_json(out, "macro_news") if rc == 0 else None
    return rep, log


def tool_sentiment(a, D, outdir, attempt):
    """Run your Algorithm 3 script if it is next to this file; otherwise use the built-in simple scorer."""
    script = a.scripts_dir / ROLES["sentiment"][1]
    if not script.exists():
        print("[sentiment] alg3_social_sentiment.py not found - using the built-in simple scorer")
        return tool_sentiment_builtin(a, D, outdir, attempt)
    out = outdir / "tools" / "sentiment"
    args = ["--ticker", a.ticker, "--date", D, "--window", a.sent_days, "--outdir", out]
    if a.social_csv:
        args += ["--csv", a.social_csv]
    rc, log = run_script(script, args, outdir, a.timeout)
    rep = find_json(out, "sentiment") if rc == 0 else None
    if rep is not None:
        rep["synthetic_stream"] = "synthetic stream" in log      # Algorithm 3 falls back to made-up posts when offline
    return rep, log


def tool_sentiment_builtin(a, D, outdir, attempt):
    """Algorithm-3-style: lexicon polarity, weighted by engagement x recency, strictly posts dated <= D."""
    if not a.social_csv:
        return {"status": "no_data", "posts_used": 0, "p_score": 0.0,
                "note": "No social data supplied (use --social-csv with columns datetime,text[,engagement])."}, ""
    df = pd.read_csv(a.social_csv)
    cols = {c.lower(): c for c in df.columns}
    tcol, xcol = cols.get("datetime") or cols.get("date"), cols.get("text") or cols.get("headline")
    if not tcol or not xcol:
        raise ValueError("social CSV needs columns: datetime, text (optional: engagement)")
    df["t"] = pd.to_datetime(df[tcol], errors="coerce", utc=True).dt.tz_localize(None)
    end = pd.Timestamp(D) + pd.Timedelta(days=1)                       # point-in-time cutoff
    df = df[(df["t"] < end) & (df["t"] >= end - pd.Timedelta(days=a.sent_days))].copy()
    df["eng"] = pd.to_numeric(df[cols["engagement"]], errors="coerce").fillna(1.0) if "engagement" in cols else 1.0
    df = df[df[xcol].astype(str).str.len() > 15]                       # screening: drop one-word / spam posts
    df = df.drop_duplicates(subset=xcol)

    def pol(s):
        w = re.findall(r"[a-z']+", str(s).lower())
        p, n = sum(x in POS for x in w), sum(x in NEG for x in w)
        return 0.0 if p + n == 0 else (p - n) / (p + n)

    df["pol"] = df[xcol].map(pol)
    age_days = (end - df["t"]).dt.total_seconds() / 86400
    df["w"] = (np.log1p(df["eng"].clip(lower=0)) + 1) * (0.5 ** (age_days / 2.0))   # engagement x 2-day half-life
    p = float((df["pol"] * df["w"]).sum() / df["w"].sum()) if len(df) and df["w"].sum() > 0 else 0.0
    return {"status": "ok", "posts_used": int(len(df)), "p_score": round(p, 3),
            "positive_posts": int((df["pol"] > 0).sum()), "negative_posts": int((df["pol"] < 0).sum()),
            "window_days": a.sent_days}, ""


TOOLS = {"technical": tool_technical, "fundamental": tool_fundamental, "news": tool_news, "sentiment": tool_sentiment}
TOOL_NAME = {"technical": "run_technical_tool", "fundamental": "run_fundamental_tool",
             "news": "run_macro_news_tool", "sentiment": "run_sentiment_tool"}


# ------------------------------------------------------------------ report extraction
def label(x):
    x = str(x).lower()
    if any(k in x for k in ["bull", "strong", "positive", "buy"]):
        return "Bullish"
    if any(k in x for k in ["bear", "weak", "risky", "negative", "sell"]):
        return "Bearish"
    return "Neutral"


def extract_report(role, raw):
    """ExtractStructuredReport: turn a raw tool observation into {role, stance, score, key_points}."""
    if role == "technical":
        pts = [f"{k}: {v}" for k, v in (raw.get("signals") or {}).items() if isinstance(v, str)][:6]
        return {"stance": label(raw.get("overall_bias")), "headline": raw.get("overall_bias"),
                "score": raw.get("vote_score"), "key_points": pts,
                "data": {"last_bar_used": raw.get("last_bar_used"), "indicators": raw.get("indicators")}}
    if role == "fundamental":
        return {"stance": label(raw.get("view")), "headline": raw.get("view"), "score": raw.get("score"),
                "key_points": list(raw.get("flags") or [])[:6],
                "data": {"company": raw.get("company"), "ratios": raw.get("ratios"),
                         "net_insider_flow": raw.get("net_insider_flow")}}
    if role == "news":
        d = raw.get("impact") or {}
        pts = [f"Macro regime: {raw.get('macro_regime')}"] + \
              [f"Company articles: {d.get('company_articles')} (tone {d.get('company_tone')})",
               f"Sector articles: {d.get('sector_articles')} (tone {d.get('sector_tone')})"]
        return {"stance": label(raw.get("overall_news_bias")), "headline": raw.get("overall_news_bias"),
                "score": d.get("composite_score"), "key_points": pts,
                "data": {"macro_regime": raw.get("macro_regime"), "macro_metrics": raw.get("macro_metrics")}}
    if "composite_polarity_score" in raw:                    # output of your alg3_social_sentiment.py
        p, m = raw["composite_polarity_score"], raw.get("screening_and_metrics") or {}
        pts = [f"{m.get('validated_posts_count')} of {m.get('raw_posts_count')} posts kept after spam / relevance screening",
               f"{m.get('bullish_posts')} bullish, {m.get('bearish_posts')} bearish, {m.get('neutral_posts')} neutral"]
        if raw.get("synthetic_stream"):
            pts.append("WARNING: no live posts were available, so Algorithm 3 used its SYNTHETIC fallback stream. "
                       "Supply real posts with --social-csv before presenting this as real sentiment.")
        return {"stance": label(raw.get("overall_bias")), "headline": f"P_score {p:+.2f} ({raw.get('overall_bias')})",
                "score": p, "key_points": pts, "data": {"synthetic_stream": raw.get("synthetic_stream", False), **m}}
    p = raw.get("p_score", 0.0)
    st = "Bullish" if p > 0.2 else "Bearish" if p < -0.2 else "Neutral"
    return {"stance": st if raw.get("status") == "ok" else "Neutral",
            "headline": f"P_score {p:+.2f}" if raw.get("status") == "ok" else "No social data",
            "score": p, "key_points": [raw.get("note") or
                                       f"{raw.get('posts_used')} posts used ({raw.get('positive_posts')} positive, "
                                       f"{raw.get('negative_posts')} negative)"], "data": raw}


# ------------------------------------------------------------------ the ReAct agent (one per analyst)
class AnalystAgent:
    """Rule-based stand-in for the quick-thinking LLM. It produces the same message pattern as the manual:
    AIMessage(tool_calls) -> ToolMessage(observation) -> ... -> AIMessage(final report)."""

    def __init__(self, role, args, D, outdir, trace, lock):
        self.role, self.a, self.D, self.outdir, self.trace, self.lock = role, args, D, outdir, trace, lock
        self.msg_history = [{"type": "system", "content": f"You are the {ROLES[role][2]}."},
                            {"type": "task", "content": f"Analyse {args.ticker} as of {D}. Use only data dated <= {D}."}]
        self.step_count, self.attempt, self.observation, self.error = 0, 0, None, None
        self.t0 = self.t1 = None

    def llm_invoke(self):
        """Reasoning node. Decide: call the tool (first time / retry after a failure) or finish."""
        if self.observation is None and self.attempt < 2:
            why = "Need market data first" if self.attempt == 0 else f"Previous call failed ({self.error}); retrying with a lighter query"
            return {"type": "ai", "thought": why,
                    "tool_calls": [{"name": TOOL_NAME[self.role], "args": {"ticker": self.a.ticker, "cutoff_date": self.D}}]}
        if self.observation is None:
            return {"type": "ai", "tool_calls": [], "content": None}   # gave up
        return {"type": "ai", "tool_calls": [], "content": extract_report(self.role, self.observation)}

    def log(self, **kw):
        with self.lock:
            self.trace.append({"analyst": self.role, "step": self.step_count, **kw})

    def run(self, max_steps):
        self.t0 = time.time()
        report = None
        while self.step_count < max_steps:
            resp = self.llm_invoke()
            self.msg_history.append(resp)
            if resp["tool_calls"]:
                for call in resp["tool_calls"]:
                    ts = time.time()
                    try:
                        obs, log = TOOLS[self.role](self.a, self.D, self.outdir, self.attempt)
                        if obs is None:
                            raise RuntimeError("tool returned no report: " + " ".join(log.splitlines()[-2:])[:300])
                        self.observation, status, detail = obs, "ok", ""
                    except Exception as e:  # noqa
                        self.observation, self.error = None, str(e)[:300]
                        status, detail = "error", self.error
                    self.attempt += 1
                    self.msg_history.append({"type": "tool", "name": call["name"], "status": status})
                    self.log(action="tool_call", tool=call["name"], status=status, seconds=round(time.time() - ts, 2),
                             detail=detail or resp.get("thought", ""))
                self.step_count += 1
            else:
                report = resp["content"]
                self.log(action="final_report", tool="", status="ok" if report else "failed",
                         seconds=0.0, detail=(report or {}).get("headline", "no report produced"))
                break
        else:
            self.log(action="max_steps_reached", tool="", status="failed", seconds=0.0,
                     detail=f"MAX_REACT_STEPS={max_steps} exhausted")
        self.t1 = time.time()
        return report


# ------------------------------------------------------------------ consolidation, chart, optional LLM
def consolidate(reports):
    votes = {"Bullish": 0, "Bearish": 0, "Neutral": 0}
    for r in reports.values():
        if r:
            votes[r["stance"]] += 1
    n = sum(votes.values())
    if n == 0:
        return "No analyst report available", votes
    if votes["Bullish"] > votes["Bearish"] and votes["Bullish"] >= n / 2:
        view = "Net bullish"
    elif votes["Bearish"] > votes["Bullish"] and votes["Bearish"] >= n / 2:
        view = "Net bearish"
    else:
        view = "Mixed / no clear consensus"
    return view, votes


def save_chart(timeline, reports, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    names = list(timeline)
    t_zero = min(v[0] for v in timeline.values())
    for i, nm in enumerate(names):
        s, e, ok = timeline[nm]
        ax1.barh(i, e - s, left=s - t_zero, color="#4E7A45" if ok else "#C0504D")
        ax1.text(s - t_zero + (e - s) / 2, i, f"{e - s:.1f}s", ha="center", va="center", color="white", fontsize=9)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels([ROLES[n][0] for n in names])
    ax1.invert_yaxis()
    ax1.set_xlabel("seconds since fan-out (bars overlap = ran in parallel)")
    ax1.set_title("Parallel execution timeline")
    col = {"Bullish": "#4E7A45", "Neutral": "#B8A43A", "Bearish": "#C0504D"}
    rn = [n for n in names if reports.get(n)]
    ax2.barh(range(len(rn)), [1] * len(rn), color=[col[reports[n]["stance"]] for n in rn])
    for i, n in enumerate(rn):
        ax2.text(0.5, i, f"{ROLES[n][0]}: {reports[n]['stance']}", ha="center", va="center", color="white", fontsize=10)
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.invert_yaxis()
    ax2.set_title("Analyst stances")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def optional_llm(bundle):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[llm] ANTHROPIC_API_KEY not set - skipping LLM synthesis")
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=900,
            messages=[{"role": "user", "content":
                       "Merge these four analyst reports into one balanced brief for a research team (where they "
                       "agree, where they conflict, key risks). Use ONLY the data given.\n\n"
                       + json.dumps(bundle, indent=2, default=str)}])
        return msg.content[0].text
    except Exception as e:  # noqa
        print(f"[llm] failed: {e}")
        return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Algorithm 5: Parallel Multi-Modal Analyst Aggregation")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--date", required=True, help="Evaluation date D, YYYY-MM-DD (cutoff for every tool)")
    ap.add_argument("--analysts", default="technical,fundamental,sentiment,news",
                    help="A_team, comma separated subset of: " + ", ".join(ROLES))
    ap.add_argument("--max-steps", type=int, default=MAX_REACT_STEPS_DEFAULT, help="MAX_REACT_STEPS per analyst")
    ap.add_argument("--timeout", type=int, default=240, help="Seconds allowed per tool call")
    ap.add_argument("--scripts-dir", type=Path, default=HERE, help="Folder holding alg1/alg2/alg4 scripts")
    ap.add_argument("--sequential", action="store_true", help="Run analysts one by one (to compare timing)")
    ap.add_argument("--csv", help="Own OHLCV CSV for the technical tool")
    ap.add_argument("--skip-insiders", action="store_true", help="Fundamental tool: skip Form 4 download")
    ap.add_argument("--price", help="Fundamental tool: spot price override")
    ap.add_argument("--facts-json", help="Fundamental tool: offline SEC companyfacts JSON")
    ap.add_argument("--sector", default="auto", help="News tool: sector (auto or name)")
    ap.add_argument("--company", default="", help='News tool: extra names, e.g. "Apple,iPhone"')
    ap.add_argument("--news-csv", help="News tool: own news CSV (datetime, headline, summary)")
    ap.add_argument("--fred-dir", help="News tool: offline FRED folder")
    ap.add_argument("--social-csv", help="Sentiment tool: posts CSV (alg3 format: timestamp,source,text,upvotes,comments,author)")
    ap.add_argument("--sent-days", type=int, default=7, help="Sentiment look-back window in days")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--outdir", default="outputs")
    a = ap.parse_args()
    a.ticker, D = a.ticker.upper(), a.date
    a.scripts_dir = a.scripts_dir.resolve()
    team = [r.strip() for r in a.analysts.split(",") if r.strip()]
    bad = [r for r in team if r not in ROLES]
    if bad:
        sys.exit(f"Unknown analyst(s) {bad}. Choose from: {', '.join(ROLES)}")
    for r in team:   # fail fast if a tool script is missing
        f = ROLES[r][1]
        if f and r != "sentiment" and not (a.scripts_dir / f).exists():
            sys.exit(f"Missing {f} in {a.scripts_dir}. Put the alg1/alg2/alg4 scripts next to this file or use --scripts-dir.")

    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a.csv = str(Path(a.csv).resolve()) if a.csv else None
    for k in ("news_csv", "social_csv", "facts_json", "fred_dir"):
        v = getattr(a, k)
        setattr(a, k, str(Path(v).resolve()) if v else None)

    # Step 1: shared dictionary
    R_analysts, trace, lock, timeline = {}, [], threading.Lock(), {}
    agents = {r: AnalystAgent(r, a, D, out, trace, lock) for r in team}   # Step 2: one branch per analyst
    print(f"[fan-out] {a.ticker} @ {D}: launching {len(team)} analyst branch(es) "
          f"({'sequential' if a.sequential else 'parallel'}), MAX_REACT_STEPS={a.max_steps}")

    t_start = time.time()
    results = {}
    if a.sequential:
        for r in team:
            results[r] = agents[r].run(a.max_steps)
    else:
        with ThreadPoolExecutor(max_workers=len(team)) as ex:             # Step 3 (parallel)
            futs = {r: ex.submit(agents[r].run, a.max_steps) for r in team}
            wait(list(futs.values()))                                      # Step 4: synchronisation barrier
            for r, f in futs.items():
                try:
                    results[r] = f.result()
                except Exception as e:  # noqa
                    print(f"[{r}] branch crashed: {e}")
                    results[r] = None
    wall = time.time() - t_start
    print(f"[barrier] all branches finished in {wall:.1f}s")

    for r in team:                                                         # Step 5: consolidate
        rep = results.get(r)
        R_analysts[ROLES[r][0]] = rep
        timeline[r] = (agents[r].t0, agents[r].t1, rep is not None)
    stance_by_role = {r: results.get(r) for r in team}
    view, votes = consolidate(stance_by_role)
    serial = sum(v[1] - v[0] for v in timeline.values())
    ok = [r for r in team if results.get(r)]
    missing = [r for r in team if not results.get(r)]

    bundle = {"ticker": a.ticker, "evaluation_date": D, "analyst_team": team, "max_react_steps": a.max_steps,
              "R_analysts": R_analysts, "consensus_view": view, "stance_votes": votes,
              "completed": [ROLES[r][0] for r in ok], "failed": [ROLES[r][0] for r in missing],
              "timing": {"wall_clock_seconds": round(wall, 2), "sum_of_branch_seconds": round(serial, 2),
                         "mode": "sequential" if a.sequential else "parallel"}}
    if a.llm:
        bundle["llm_narrative"] = optional_llm(bundle)

    stem = f"{a.ticker}_{D}_analysts"
    (out / f"{stem}.json").write_text(json.dumps(bundle, indent=2, default=str))
    pd.DataFrame(trace).sort_values(["analyst", "step"]).to_csv(out / f"{stem}_react_trace.csv", index=False)
    if timeline:
        save_chart(timeline, stance_by_role, out / f"{stem}.png", f"{a.ticker} analyst aggregation @ {D}")

    md = [f"# Consolidated Analyst Report - {a.ticker}, as of {D}", "",
          f"**Consensus: {view}** (Bullish {votes['Bullish']} / Neutral {votes['Neutral']} / Bearish {votes['Bearish']})", "",
          "## Analyst summary", "", "| Analyst | Report | Stance | Headline | Score |", "|---|---|---|---|---|"]
    for r in team:
        rep = results.get(r)
        md.append(f"| {r} | {ROLES[r][0]} | {rep['stance'] if rep else 'FAILED'} | "
                  f"{rep['headline'] if rep else '-'} | {rep['score'] if rep else '-'} |")
    for r in team:
        rep = results.get(r)
        md += ["", f"## {ROLES[r][0]} - {ROLES[r][2]}"]
        md += ([f"- {p}" for p in rep["key_points"]] if rep else ["- No report (see ReAct trace for the reason)"])
    md += ["", "## ReAct execution", f"- MAX_REACT_STEPS = {a.max_steps}",
           f"- Wall-clock time {wall:.1f}s vs {serial:.1f}s if the branches had run one after another"
           + (" (this run was sequential)" if a.sequential else ""),
           "- Every tool call used cutoff_date = " + D + " (point-in-time)"]
    if missing:
        md.append("- Failed branches: " + ", ".join(ROLES[r][0] for r in missing))
    if bundle.get("llm_narrative"):
        md += ["", "## LLM narrative", bundle["llm_narrative"]]
    (out / f"{stem}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nSaved to {out}/{stem}.(json|md|png) and _react_trace.csv  (raw tool outputs in {out}/tools/)")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()