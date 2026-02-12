#!/usr/bin/env python3
"""Benchmark: Hybrid Pipeline vs Base gpt-oss-120b.

Sends identical prompts through the orchestrator in hybrid mode and bypass mode,
then uses gpt-oss-120b directly as an LLM judge to score anonymized A/B responses.

Usage:
    python3 scripts/benchmark.py [--orchestrator URL] [--judge URL]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Prompts ────────────────────────────────────────────────────────

BENCHMARKS: dict[str, list[str]] = {
    "coverage": [
        (
            "Compare the causes, progression, economic impact, and lasting legacy "
            "of the French Revolution and the American Revolution."
        ),
        (
            "Analyze the environmental, economic, social, and political factors "
            "driving the global transition to renewable energy."
        ),
        (
            "Evaluate the advantages and disadvantages of remote work from the "
            "perspective of employees, employers, urban planning, and mental health."
        ),
        (
            "Discuss how artificial intelligence is transforming healthcare, "
            "education, finance, and creative industries."
        ),
        (
            "Compare Python, Rust, and Go across performance, developer experience, "
            "ecosystem maturity, and ideal use cases."
        ),
    ],
    "reasoning": [
        (
            "A company has $10M to invest. Option A: expand into a new market with "
            "30% growth potential but 40% failure risk. Option B: improve existing "
            "operations with guaranteed 15% efficiency gains. Option C: acquire a "
            "competitor at 2x revenue. Analyze each option and recommend the best strategy."
        ),
        (
            "If all countries simultaneously implemented a 4-day work week, trace "
            "the second and third-order economic effects over 1, 5, and 20 years."
        ),
        (
            "A city must choose between building a new highway or expanding public "
            "transit. The population is growing 3% annually, car ownership is "
            "declining among under-30s, and the city has a carbon-neutral goal by "
            "2040. Build the case for the optimal choice."
        ),
        (
            "Explain why the Monty Hall problem answer is counterintuitive, then "
            "extend the logic to a version with 100 doors where 98 are revealed."
        ),
        (
            "Design an argument for and against universal basic income, then "
            "identify the strongest rebuttal to each side and determine which "
            "position has more robust evidence."
        ),
    ],
    "latency": [
        # Simple
        "What is the capital of France?",
        "Translate 'hello world' to Japanese.",
        "What is 127 × 43?",
        # Medium
        "Explain how HTTPS works.",
        "What are the pros and cons of microservices?",
        "Summarize the plot of Hamlet.",
        # Complex
        (
            "Compare and contrast SQL and NoSQL databases across consistency, "
            "scalability, query flexibility, and operational complexity."
        ),
        (
            "Analyze the economic, environmental, and social trade-offs of "
            "nuclear energy versus solar energy."
        ),
        (
            "Evaluate the impact of social media on democracy, mental health, "
            "journalism, and business marketing."
        ),
        (
            "Compare the philosophical frameworks of utilitarianism, deontology, "
            "and virtue ethics, with examples of how each handles the trolley problem."
        ),
    ],
}

JUDGE_RUBRICS: dict[str, dict[str, str]] = {
    "coverage": {
        "criteria": "Coverage, Depth, Accuracy",
        "description": (
            "- Coverage (1-5): How many distinct aspects/dimensions are addressed?\n"
            "- Depth (1-5): Are the aspects explored substantively or superficially?\n"
            "- Accuracy (1-5): Are claims factually correct?"
        ),
    },
    "reasoning": {
        "criteria": "Logical Flow, Completeness, Nuance",
        "description": (
            "- Logical Flow (1-5): Does the argument follow a clear chain of reasoning?\n"
            "- Completeness (1-5): Are all parts of the question addressed?\n"
            "- Nuance (1-5): Does the response acknowledge trade-offs and edge cases?"
        ),
    },
}


# ── HTTP Helpers ───────────────────────────────────────────────────

def run_query(
    session: requests.Session,
    url: str,
    prompt: str,
    hybrid_reasoning: bool,
    timeout: float = 300,
    retries: int = 3,
) -> dict[str, Any]:
    """Send a chat completion request, return parsed response + wall-clock time."""
    payload = {
        "model": "hybrid",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 4096,
        "hybrid_reasoning": hybrid_reasoning,
        "include_reasoning": True,
    }
    last_err = None
    for attempt in range(retries):
        try:
            t0 = time.monotonic()
            resp = session.post(
                f"{url}/v1/chat/completions",
                json=payload,
                timeout=timeout,
            )
            wall_time = round(time.monotonic() - t0, 3)
            resp.raise_for_status()
            data = resp.json()

            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            reasoning = data.get("hybrid_reasoning", {})
            timing = reasoning.get("timing", {}) if reasoning else {}

            return {
                "content": content,
                "wall_time": wall_time,
                "usage": usage,
                "timing": timing,
                "mode": "hybrid" if hybrid_reasoning else "bypass",
            }
        except (requests.exceptions.HTTPError, requests.exceptions.ConnectionError) as e:
            last_err = e
            logger.warning("Request failed (attempt %d/%d): %s", attempt + 1, retries, e)
            if attempt < retries - 1:
                time.sleep(5)
    raise last_err


def judge(
    session: requests.Session,
    judge_url: str,
    model_name: str,
    prompt: str,
    response_a: str,
    response_b: str,
    rubric: dict[str, str],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """LLM-as-judge: score two anonymized responses on a rubric.

    Returns {"hybrid": {criterion: score}, "bypass": {criterion: score}}.
    """
    system_prompt = (
        "You are an impartial judge evaluating two AI responses to the same prompt. "
        "Score each response on the criteria below. Return ONLY valid JSON with no "
        "other text — no markdown fences, no explanation.\n\n"
        f"Criteria:\n{rubric['description']}\n\n"
        "Return format:\n"
        '{"response_a": {"criterion1": score, ...}, '
        '"response_b": {"criterion1": score, ...}}\n'
        "Scores must be integers 1-5. Use the exact criterion names from the rubric."
    )
    user_prompt = (
        f"## Original prompt\n{prompt}\n\n"
        f"## Response A\n{response_a}\n\n"
        f"## Response B\n{response_b}"
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 512,
    }

    for attempt in range(3):
        try:
            resp = session.post(
                f"{judge_url}/chat/completions",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None:
                logger.warning("Judge returned null content (attempt %d/3)", attempt + 1)
                if attempt < 2:
                    time.sleep(3)
                    continue
                return {"raw": None, "error": "null_content"}
            raw = content.strip()

            # Strip markdown fences if present
            if raw.startswith("```"):
                lines = raw.split("\n")
                lines = [l for l in lines if not l.startswith("```")]
                raw = "\n".join(lines).strip()

            try:
                scores = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Judge returned unparseable response (attempt %d/3): %s",
                               attempt + 1, raw[:200])
                if attempt < 2:
                    time.sleep(3)
                    continue
                return {"raw": raw, "error": "parse_failed"}

            # Un-anonymize: map A/B back to hybrid/bypass
            result = {}
            result[label_a] = scores.get("response_a", {})
            result[label_b] = scores.get("response_b", {})
            return result
        except (requests.exceptions.HTTPError, requests.exceptions.ConnectionError) as e:
            logger.warning("Judge request failed (attempt %d/3): %s", attempt + 1, e)
            if attempt < 2:
                time.sleep(3)
                continue
            return {"raw": str(e), "error": "request_failed"}


# ── Benchmark Runners ──────────────────────────────────────────────

def run_quality_benchmark(
    session: requests.Session,
    orchestrator_url: str,
    judge_url: str,
    model_name: str,
    bench_name: str,
    prompts: list[str],
    rubric: dict[str, str],
) -> list[dict[str, Any]]:
    """Run a quality benchmark: hybrid vs bypass, then judge."""
    results = []
    for i, prompt in enumerate(prompts, 1):
        logger.info("[%s %d/%d] Running hybrid...", bench_name, i, len(prompts))
        hybrid_resp = run_query(session, orchestrator_url, prompt, hybrid_reasoning=True)

        logger.info("[%s %d/%d] Running bypass...", bench_name, i, len(prompts))
        bypass_resp = run_query(session, orchestrator_url, prompt, hybrid_reasoning=False)

        # Randomize A/B order to avoid position bias
        if random.random() < 0.5:
            resp_a, resp_b = hybrid_resp["content"], bypass_resp["content"]
            label_a, label_b = "hybrid", "bypass"
        else:
            resp_a, resp_b = bypass_resp["content"], hybrid_resp["content"]
            label_a, label_b = "bypass", "hybrid"

        logger.info("[%s %d/%d] Judging...", bench_name, i, len(prompts))
        scores = judge(
            session, judge_url, model_name,
            prompt, resp_a, resp_b, rubric, label_a, label_b,
        )

        entry = {
            "prompt": prompt,
            "hybrid": {
                "wall_time": hybrid_resp["wall_time"],
                "usage": hybrid_resp["usage"],
                "timing": hybrid_resp["timing"],
                "scores": scores.get("hybrid", {}),
                "content_length": len(hybrid_resp["content"]),
            },
            "bypass": {
                "wall_time": bypass_resp["wall_time"],
                "usage": bypass_resp["usage"],
                "timing": bypass_resp["timing"],
                "scores": scores.get("bypass", {}),
                "content_length": len(bypass_resp["content"]),
            },
        }
        if "error" in scores:
            entry["judge_error"] = scores["raw"]
        results.append(entry)
        logger.info(
            "[%s %d/%d] Hybrid scores=%s  Bypass scores=%s",
            bench_name, i, len(prompts),
            scores.get("hybrid", "?"), scores.get("bypass", "?"),
        )
    return results


def run_latency_benchmark(
    session: requests.Session,
    orchestrator_url: str,
    prompts: list[str],
    runs: int = 3,
) -> list[dict[str, Any]]:
    """Run latency benchmark: 3 runs per prompt, collect median times."""
    results = []
    for i, prompt in enumerate(prompts, 1):
        hybrid_times: list[float] = []
        bypass_times: list[float] = []
        hybrid_usage: dict = {}
        bypass_usage: dict = {}
        hybrid_timing: dict = {}

        for run_idx in range(runs):
            logger.info(
                "[latency %d/%d run %d/%d] hybrid...",
                i, len(prompts), run_idx + 1, runs,
            )
            h = run_query(session, orchestrator_url, prompt, hybrid_reasoning=True)
            hybrid_times.append(h["wall_time"])
            hybrid_usage = h["usage"]
            hybrid_timing = h["timing"]

            logger.info(
                "[latency %d/%d run %d/%d] bypass...",
                i, len(prompts), run_idx + 1, runs,
            )
            b = run_query(session, orchestrator_url, prompt, hybrid_reasoning=False)
            bypass_times.append(b["wall_time"])
            bypass_usage = b["usage"]

        results.append({
            "prompt": prompt[:80],
            "hybrid_median": round(statistics.median(hybrid_times), 3),
            "bypass_median": round(statistics.median(bypass_times), 3),
            "overhead": round(
                statistics.median(hybrid_times) - statistics.median(bypass_times), 3,
            ),
            "hybrid_times": hybrid_times,
            "bypass_times": bypass_times,
            "hybrid_usage": hybrid_usage,
            "bypass_usage": bypass_usage,
            "hybrid_timing": hybrid_timing,
        })
        logger.info(
            "[latency %d/%d] hybrid=%.1fs bypass=%.1fs overhead=%.1fs",
            i, len(prompts),
            statistics.median(hybrid_times),
            statistics.median(bypass_times),
            statistics.median(hybrid_times) - statistics.median(bypass_times),
        )
    return results


# ── Report Formatting ──────────────────────────────────────────────

def _find_score(scores: dict, criterion: str) -> int | None:
    """Find a score in the judge output, handling case/key variations."""
    if not scores:
        return None
    # Exact match
    if criterion in scores:
        return int(scores[criterion])
    # Case-insensitive, normalize spaces to underscores
    key_lower = criterion.lower().replace(" ", "_")
    for k, v in scores.items():
        if k.lower().replace(" ", "_") == key_lower:
            return int(v)
    # Partial match
    for k, v in scores.items():
        if criterion.lower() in k.lower() or k.lower() in criterion.lower():
            return int(v)
    return None


def format_quality_table(bench_name: str, rubric: dict[str, str], results: list[dict]) -> str:
    """Format quality benchmark results as a markdown table."""
    criteria = [c.strip() for c in rubric["criteria"].split(",")]
    lines = [f"## Benchmark: {bench_name.title()}\n"]

    # Header
    header_parts = ["| # | Prompt"]
    for c in criteria:
        header_parts.append(f"H:{c}")
        header_parts.append(f"B:{c}")
    header_parts.append("H:Time | B:Time |")
    lines.append(" | ".join(header_parts))
    lines.append("|" + "---|" * (2 + len(criteria) * 2 + 2))

    # Rows
    hybrid_totals: dict[str, list[int]] = {c: [] for c in criteria}
    bypass_totals: dict[str, list[int]] = {c: [] for c in criteria}

    for i, r in enumerate(results, 1):
        prompt_short = r["prompt"][:60] + ("..." if len(r["prompt"]) > 60 else "")
        row = [f"| {i}", prompt_short]

        h_scores = r["hybrid"].get("scores", {})
        b_scores = r["bypass"].get("scores", {})

        for c in criteria:
            h_val = _find_score(h_scores, c)
            b_val = _find_score(b_scores, c)
            row.append(str(h_val) if h_val is not None else "?")
            row.append(str(b_val) if b_val is not None else "?")
            if h_val is not None:
                hybrid_totals[c].append(h_val)
            if b_val is not None:
                bypass_totals[c].append(b_val)

        row.append(f"{r['hybrid']['wall_time']:.1f}s")
        row.append(f"{r['bypass']['wall_time']:.1f}s |")
        lines.append(" | ".join(row))

    # Averages
    avg_row = ["| ", "**Average**"]
    for c in criteria:
        h_avg = statistics.mean(hybrid_totals[c]) if hybrid_totals[c] else 0
        b_avg = statistics.mean(bypass_totals[c]) if bypass_totals[c] else 0
        avg_row.append(f"**{h_avg:.1f}**")
        avg_row.append(f"**{b_avg:.1f}**")
    avg_row.append("")
    avg_row.append("|")
    lines.append(" | ".join(avg_row))

    lines.append("")
    return "\n".join(lines)


def format_latency_table(results: list[dict]) -> str:
    """Format latency benchmark results as a markdown table."""
    lines = [
        "## Benchmark: Latency Profile\n",
        "| # | Prompt | Hybrid (s) | Bypass (s) | Overhead (s) | Pipeline Breakdown |",
        "|---|--------|-----------|-----------|-------------|-------------------|",
    ]
    for i, r in enumerate(results, 1):
        breakdown = ""
        t = r.get("hybrid_timing", {})
        if t:
            parts = [f"{k}={v:.1f}s" for k, v in t.items()]
            breakdown = ", ".join(parts)
        lines.append(
            f"| {i} | {r['prompt']} | {r['hybrid_median']:.1f} | "
            f"{r['bypass_median']:.1f} | {r['overhead']:+.1f} | {breakdown} |"
        )

    # Summary stats
    hybrid_times = [r["hybrid_median"] for r in results]
    bypass_times = [r["bypass_median"] for r in results]
    overheads = [r["overhead"] for r in results]
    lines.append(
        f"| | **Median** | **{statistics.median(hybrid_times):.1f}** | "
        f"**{statistics.median(bypass_times):.1f}** | "
        f"**{statistics.median(overheads):+.1f}** | |"
    )

    # Token usage summary
    lines.append("\n### Token Usage\n")
    lines.append("| # | Hybrid Prompt | Hybrid Completion | Bypass Prompt | Bypass Completion |")
    lines.append("|---|--------------|-------------------|--------------|-------------------|")
    for i, r in enumerate(results, 1):
        hu = r.get("hybrid_usage", {})
        bu = r.get("bypass_usage", {})
        lines.append(
            f"| {i} | {hu.get('prompt_tokens', '?')} | {hu.get('completion_tokens', '?')} | "
            f"{bu.get('prompt_tokens', '?')} | {bu.get('completion_tokens', '?')} |"
        )

    lines.append("")
    return "\n".join(lines)


# ── Main ───────────────────────────────────────────────────────────

def _find_existing(results_dir: Path, prefix: str) -> Path | None:
    """Find the most recent existing result file for a benchmark."""
    import glob as globmod
    files = sorted(globmod.glob(str(results_dir / f"{prefix}_*.json")))
    return Path(files[-1]) if files else None


def main(orchestrator_url: str, judge_url: str, model_name: str,
         resume: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    report_parts: list[str] = [
        "# Hybrid Theory Benchmark Results\n",
        f"**Date**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n",
        f"**Orchestrator**: {orchestrator_url}\n",
        f"**Judge**: {judge_url} ({model_name})\n",
        "---\n",
    ]

    session = requests.Session()

    # ── Quality benchmarks ──
    for bench_name in ("coverage", "reasoning"):
        prompts = BENCHMARKS[bench_name]
        rubric = JUDGE_RUBRICS[bench_name]

        # Skip if resume and results exist
        existing = _find_existing(results_dir, bench_name)
        if resume and existing:
            logger.info("Resuming: using existing %s from %s", bench_name, existing)
            with open(existing) as f:
                results = json.load(f)
        else:
            logger.info("Starting %s benchmark (%d prompts)...", bench_name, len(prompts))
            results = run_quality_benchmark(
                session, orchestrator_url, judge_url, model_name,
                bench_name, prompts, rubric,
            )
            raw_path = results_dir / f"{bench_name}_{ts}.json"
            raw_path.write_text(json.dumps(results, indent=2))
            logger.info("Raw data saved to %s", raw_path)

        table = format_quality_table(bench_name, rubric, results)
        report_parts.append(table)
        print(table)

    # ── Latency benchmark ──
    existing = _find_existing(results_dir, "latency")
    if resume and existing:
        logger.info("Resuming: using existing latency from %s", existing)
        with open(existing) as f:
            latency_results = json.load(f)
    else:
        logger.info(
            "Starting latency benchmark (%d prompts, 3 runs each)...",
            len(BENCHMARKS["latency"]),
        )
        latency_results = run_latency_benchmark(
            session, orchestrator_url, BENCHMARKS["latency"],
        )
        raw_path = results_dir / f"latency_{ts}.json"
        raw_path.write_text(json.dumps(latency_results, indent=2))
        logger.info("Raw data saved to %s", raw_path)

    table = format_latency_table(latency_results)
    report_parts.append(table)
    print(table)

    # ── Save full report ──
    report = "\n".join(report_parts)
    report_path = results_dir / f"benchmark_{ts}.md"
    report_path.write_text(report)
    print(f"\nFull report saved to {report_path}")

    session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Theory Benchmark")
    parser.add_argument(
        "--orchestrator", default="http://localhost:8000",
        help="Orchestrator base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--judge", default="http://localhost:8001/v1",
        help="Judge vLLM endpoint (default: http://localhost:8001/v1)",
    )
    parser.add_argument(
        "--model", default="gpt-oss-120b",
        help="Model name for judge requests (default: gpt-oss-120b)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip benchmarks that already have results JSON files",
    )
    args = parser.parse_args()
    main(args.orchestrator, args.judge, args.model, resume=args.resume)
