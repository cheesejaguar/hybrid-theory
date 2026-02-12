#!/usr/bin/env python3
"""Generate publication-quality charts from benchmark JSON results.

Produces 6 PNG figures in results/figures/:
  fig1_architecture.png  — Pipeline flowchart
  fig2_coverage.png      — Coverage quality scores (grouped bar)
  fig3_reasoning.png     — Reasoning quality scores (grouped bar)
  fig4_latency.png       — Wall-clock latency by complexity tier
  fig5_pipeline_breakdown.png — Stacked bar of pipeline phase times
  fig6_tokens.png        — Token usage by complexity tier

Usage:
    python3 scripts/generate_charts.py [--results-dir results/]
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Style ─────────────────────────────────────────────────────────

FONT_FAMILY = "Liberation Serif"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT_FAMILY, "DejaVu Serif", "Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

# Colorblind-friendly palette (Wong 2011)
C_HYBRID = "#0072B2"   # Blue
C_BYPASS = "#E69F00"   # Orange
C_PHASES = ["#009E73", "#56B4E9", "#D55E00", "#CC79A7"]  # Green, LightBlue, Vermillion, Pink
PHASE_NAMES = ["classify", "decompose", "investigate", "synthesize"]


# ── Helpers ───────────────────────────────────────────────────────

def load_latest(results_dir: Path, prefix: str) -> list[dict]:
    """Load the most recent JSON file matching prefix_*.json."""
    pattern = str(results_dir / f"{prefix}_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {prefix}_*.json found in {results_dir}")
    path = files[-1]
    print(f"  Loading {path}")
    with open(path) as f:
        return json.load(f)


def _find_score(scores: dict, criterion: str) -> int | None:
    """Find a score in judge output, handling case/key variations.

    Replicates benchmark.py:362 logic.
    """
    if not scores:
        return None
    if criterion in scores:
        return int(scores[criterion])
    key_lower = criterion.lower().replace(" ", "_")
    for k, v in scores.items():
        if k.lower().replace(" ", "_") == key_lower:
            return int(v)
    for k, v in scores.items():
        if criterion.lower() in k.lower() or k.lower() in criterion.lower():
            return int(v)
    return None


def _extract_quality_scores(data: list[dict], criteria: list[str]) -> dict:
    """Extract mean ± std for hybrid/bypass across criteria."""
    result = {"hybrid": {}, "bypass": {}}
    for c in criteria:
        h_vals = []
        b_vals = []
        for entry in data:
            h = _find_score(entry.get("hybrid", {}).get("scores", {}), c)
            b = _find_score(entry.get("bypass", {}).get("scores", {}), c)
            if h is not None:
                h_vals.append(h)
            if b is not None:
                b_vals.append(b)
        result["hybrid"][c] = {
            "mean": statistics.mean(h_vals) if h_vals else 0,
            "std": statistics.stdev(h_vals) if len(h_vals) > 1 else 0,
        }
        result["bypass"][c] = {
            "mean": statistics.mean(b_vals) if b_vals else 0,
            "std": statistics.stdev(b_vals) if len(b_vals) > 1 else 0,
        }
    return result


COMPLEXITY_TIERS = {
    "Simple": slice(0, 3),
    "Medium": slice(3, 6),
    "Complex": slice(6, 10),
}


# ── Figure 1: Architecture Diagram ───────────────────────────────

def fig1_architecture(out_dir: Path):
    """Draw pipeline flowchart using matplotlib patches."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def add_box(x, y, w, h, text, color="#E8E8E8", fontsize=9):
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.1", facecolor=color,
            edgecolor="#333333", linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color="#222222")

    def add_arrow(x1, y1, x2, y2, label="", color="#555555"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + 0.15
            ax.text(mx, my, label, ha="center", va="bottom", fontsize=7,
                    color=color, style="italic")

    # User query
    add_box(1.0, 2.0, 1.4, 0.7, "User\nQuery", color="#D4E6F1")

    # Classify
    add_box(3.0, 2.0, 1.4, 0.7, "Classify\n(120b)", color="#FADBD8")
    add_arrow(1.7, 2.0, 2.3, 2.0)

    # Decision diamond (approximate with rotated box)
    diamond_x, diamond_y = 5.0, 2.0
    diamond = plt.Polygon(
        [(diamond_x, diamond_y + 0.5), (diamond_x + 0.6, diamond_y),
         (diamond_x, diamond_y - 0.5), (diamond_x - 0.6, diamond_y)],
        facecolor="#FEF9E7", edgecolor="#333333", linewidth=1.2,
    )
    ax.add_patch(diamond)
    ax.text(diamond_x, diamond_y, "Complex?", ha="center", va="center",
            fontsize=8, fontweight="bold")
    add_arrow(3.7, 2.0, 4.4, 2.0)

    # Bypass path (bottom)
    add_box(7.0, 0.7, 1.6, 0.6, "Direct 120b\n(Bypass)", color="#D5F5E3")
    add_arrow(5.0, 1.5, 7.0, 1.05, label="No", color="#27AE60")

    # Hybrid path (top)
    add_box(7.0, 3.3, 1.4, 0.6, "Decompose\n(120b)", color="#FADBD8")
    add_arrow(5.0, 2.5, 6.3, 3.3, label="Yes", color="#C0392B")

    # Investigate
    add_box(7.0, 2.0, 1.8, 0.7, "Investigate ×N\n(20b, parallel)", color="#EBF5FB")
    add_arrow(7.0, 3.0, 7.0, 2.4)

    # Synthesize
    add_box(9.2, 2.0, 1.4, 0.7, "Synthesize\n(120b)", color="#FADBD8")
    add_arrow(7.9, 2.0, 8.5, 2.0)

    # Bypass arrow to output
    add_arrow(7.8, 0.7, 9.2, 1.65, color="#27AE60")

    ax.set_title("Figure 1: Hybrid Multi-Agent Pipeline Architecture", fontsize=11, pad=10)
    fig.savefig(out_dir / "fig1_architecture.png", facecolor="white")
    plt.close(fig)
    print("  → fig1_architecture.png")


# ── Figure 2 & 3: Quality Bar Charts ────────────────────────────

def _plot_quality(data: list[dict], criteria: list[str], title: str,
                  fig_name: str, out_dir: Path):
    """Grouped bar chart: Hybrid vs Bypass on quality criteria."""
    scores = _extract_quality_scores(data, criteria)

    x = range(len(criteria))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))

    h_means = [scores["hybrid"][c]["mean"] for c in criteria]
    h_stds = [scores["hybrid"][c]["std"] for c in criteria]
    b_means = [scores["bypass"][c]["mean"] for c in criteria]
    b_stds = [scores["bypass"][c]["std"] for c in criteria]

    bars_h = ax.bar([i - width / 2 for i in x], h_means, width, yerr=h_stds,
                    label="Hybrid", color=C_HYBRID, capsize=4, alpha=0.85)
    bars_b = ax.bar([i + width / 2 for i in x], b_means, width, yerr=b_stds,
                    label="Bypass", color=C_BYPASS, capsize=4, alpha=0.85)

    # Value labels
    for bar, val in zip(bars_h, h_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_b, b_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score (1–5)")
    ax.set_title(title)
    ax.set_xticks(list(x))
    ax.set_xticklabels(criteria)
    ax.set_ylim(0, 5.8)
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)

    fig.savefig(out_dir / fig_name, facecolor="white")
    plt.close(fig)
    print(f"  → {fig_name}")


def fig2_coverage(data: list[dict], out_dir: Path):
    _plot_quality(
        data, ["Coverage", "Depth", "Accuracy"],
        "Figure 2: Coverage Benchmark — Hybrid vs Bypass",
        "fig2_coverage.png", out_dir,
    )


def fig3_reasoning(data: list[dict], out_dir: Path):
    _plot_quality(
        data, ["Logical Flow", "Completeness", "Nuance"],
        "Figure 3: Reasoning Benchmark — Hybrid vs Bypass",
        "fig3_reasoning.png", out_dir,
    )


# ── Figure 4: Latency by Complexity Tier ─────────────────────────

def fig4_latency(data: list[dict], out_dir: Path):
    """Grouped bar: Hybrid vs Bypass wall-clock time by complexity tier."""
    tiers = list(COMPLEXITY_TIERS.keys())
    h_medians = []
    b_medians = []
    h_stds = []
    b_stds = []

    for tier, sl in COMPLEXITY_TIERS.items():
        subset = data[sl]
        h_vals = [e["hybrid_median"] for e in subset]
        b_vals = [e["bypass_median"] for e in subset]
        h_medians.append(statistics.mean(h_vals))
        b_medians.append(statistics.mean(b_vals))
        h_stds.append(statistics.stdev(h_vals) if len(h_vals) > 1 else 0)
        b_stds.append(statistics.stdev(b_vals) if len(b_vals) > 1 else 0)

    x = range(len(tiers))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))

    bars_h = ax.bar([i - width / 2 for i in x], h_medians, width, yerr=h_stds,
                    label="Hybrid", color=C_HYBRID, capsize=4, alpha=0.85)
    bars_b = ax.bar([i + width / 2 for i in x], b_medians, width, yerr=b_stds,
                    label="Bypass", color=C_BYPASS, capsize=4, alpha=0.85)

    for bar, val in zip(bars_h, h_medians):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_b, b_medians):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Wall-Clock Time (seconds)")
    ax.set_title("Figure 4: Latency by Complexity Tier")
    ax.set_xticks(list(x))
    ax.set_xticklabels(tiers)
    ax.legend()

    fig.savefig(out_dir / "fig4_latency.png", facecolor="white")
    plt.close(fig)
    print("  → fig4_latency.png")


# ── Figure 5: Pipeline Phase Breakdown ───────────────────────────

def fig5_pipeline_breakdown(data: list[dict], out_dir: Path):
    """Stacked bar: time per phase for each hybrid prompt."""
    prompts = [e["prompt"][:35] + "…" if len(e["prompt"]) > 35 else e["prompt"]
               for e in data]
    phase_data = {p: [] for p in PHASE_NAMES}

    for entry in data:
        t = entry.get("hybrid_timing", {})
        for phase in PHASE_NAMES:
            phase_data[phase].append(t.get(phase, 0))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(prompts))
    bottoms = [0] * len(prompts)

    for phase, color in zip(PHASE_NAMES, C_PHASES):
        vals = phase_data[phase]
        ax.bar(x, vals, bottom=bottoms, label=phase.capitalize(),
               color=color, alpha=0.85, width=0.7)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    ax.set_ylabel("Time (seconds)")
    ax.set_title("Figure 5: Pipeline Phase Breakdown (Hybrid Mode)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(prompts, rotation=45, ha="right", fontsize=7)
    ax.legend(loc="upper left")

    fig.savefig(out_dir / "fig5_pipeline_breakdown.png", facecolor="white")
    plt.close(fig)
    print("  → fig5_pipeline_breakdown.png")


# ── Figure 6: Token Usage ────────────────────────────────────────

def fig6_tokens(data: list[dict], out_dir: Path):
    """Grouped bar: total tokens Hybrid vs Bypass by complexity tier."""
    tiers = list(COMPLEXITY_TIERS.keys())
    h_totals = []
    b_totals = []

    for tier, sl in COMPLEXITY_TIERS.items():
        subset = data[sl]
        h_vals = []
        b_vals = []
        for e in subset:
            hu = e.get("hybrid_usage", {})
            bu = e.get("bypass_usage", {})
            h_vals.append(hu.get("prompt_tokens", 0) + hu.get("completion_tokens", 0))
            b_vals.append(bu.get("prompt_tokens", 0) + bu.get("completion_tokens", 0))
        h_totals.append(statistics.mean(h_vals) if h_vals else 0)
        b_totals.append(statistics.mean(b_vals) if b_vals else 0)

    x = range(len(tiers))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))

    bars_h = ax.bar([i - width / 2 for i in x], h_totals, width,
                    label="Hybrid", color=C_HYBRID, alpha=0.85)
    bars_b = ax.bar([i + width / 2 for i in x], b_totals, width,
                    label="Bypass", color=C_BYPASS, alpha=0.85)

    for bar, val in zip(bars_h, h_totals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{val:.0f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(bars_b, b_totals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{val:.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Total Tokens (prompt + completion)")
    ax.set_title("Figure 6: Token Usage by Complexity Tier")
    ax.set_xticks(list(x))
    ax.set_xticklabels(tiers)
    ax.legend()

    fig.savefig(out_dir / "fig6_tokens.png", facecolor="white")
    plt.close(fig)
    print("  → fig6_tokens.png")


# ── Main ──────────────────────────────────────────────────────────

def main(results_dir: str = "results"):
    rd = Path(results_dir)
    out_dir = rd / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading benchmark data...")
    coverage_data = load_latest(rd, "coverage")
    reasoning_data = load_latest(rd, "reasoning")
    latency_data = load_latest(rd, "latency")

    print("Generating figures...")
    fig1_architecture(out_dir)
    fig2_coverage(coverage_data, out_dir)
    fig3_reasoning(reasoning_data, out_dir)
    fig4_latency(latency_data, out_dir)
    fig5_pipeline_breakdown(latency_data, out_dir)
    fig6_tokens(latency_data, out_dir)

    print(f"\nAll 6 figures saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate benchmark charts")
    parser.add_argument("--results-dir", default="results",
                        help="Directory containing benchmark JSON files")
    args = parser.parse_args()
    main(args.results_dir)
