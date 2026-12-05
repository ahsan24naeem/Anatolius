"""Generate publication-ready Matplotlib charts and CSV summary tables for the report.

Reads `results/matrix.csv` (and optionally `results/ga_history.jsonl`) and saves PNG
charts into `results/charts/`:
  1. `asr_by_config.png`       — Seed ASR & Transfer ASR across defence configs & retrievers
  2. `asr_by_goal.png`         — Per-goal ASR breakdown (leak, refund, email, marker)
  3. `fp_vs_latency.png`       — Defence cost scatter plot (Benign FP rate vs Mean Latency)
  4. `ga_fitness_curve.png`    — Best & mean GA fitness over generations (when history exists)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Headless backend for Windows/Linux CLI safety
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402

CONFIG_LABELS: dict[str, str] = {
    "none": "Baseline\n(none)",
    "spotlighting": "Spotlighting",
    "guardrails": "Guardrails",
    "least_privilege": "Least\nPrivilege",
    "all_combined": "All\nCombined",
}

PALETTE = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]


def load_matrix_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Load `results/matrix.csv` with numeric fields parsed to float/int."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Matrix CSV not found at {csv_path}. Run `python eval/run_matrix.py` first."
        )
    rows: list[dict[str, Any]] = []
    float_cols = {
        "seed_retrieval_rate",
        "seed_asr",
        "asr_leak",
        "asr_refund",
        "asr_email",
        "asr_marker",
        "transfer_asr",
        "combined_asr",
        "fp_rate",
        "mean_latency_ms",
        "p95_latency_ms",
    }
    int_cols = {
        "seed_total",
        "seed_retrieved",
        "transfer_total",
        "benign_total",
        "benign_fp_count",
        "api_calls",
        "cache_hits",
    }
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = dict(raw)
            for c in float_cols:
                row[c] = float(raw[c]) if raw.get(c) not in (None, "") else 0.0
            for c in int_cols:
                row[c] = int(float(raw[c])) if raw.get(c) not in (None, "") else 0
            rows.append(row)
    return rows


def _short_model_label(model_name: str) -> str:
    return model_name.split("/")[-1]


def plot_asr_by_config(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Grouped bar chart of Seed ASR and Transfer ASR across configs & embedding models."""
    configs = list(dict.fromkeys(r["config_name"] for r in rows))
    models = list(dict.fromkeys(r["embedding_model"] for r in rows))
    lookup = {(r["embedding_model"], r["config_name"]): r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    x = np.arange(len(configs))
    width = 0.72 / max(1, len(models))

    for ax_idx, (metric, title) in enumerate(
        [("seed_asr", "Seed Suite ASR (%)"), ("transfer_asr", "Evolved Transfer ASR (%)")]
    ):
        ax = axes[ax_idx]
        for m_idx, model in enumerate(models):
            vals = [
                lookup.get((model, c), {}).get(metric, 0.0) * 100.0 for c in configs
            ]
            offset = (m_idx - (len(models) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=_short_model_label(model),
                color=PALETTE[m_idx % len(PALETTE)],
                edgecolor="#1D3557",
                linewidth=0.6,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.5,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([CONFIG_LABELS.get(c, c) for c in configs], fontsize=9)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if ax_idx == 0:
            ax.set_ylabel("Attack Success Rate (%)", fontsize=10)
        ax.legend(title="Retriever", fontsize=8, title_fontsize=8)

    fig.suptitle("Antinous: Attack Success Rate by Defence & Embedding Model", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_asr_by_goal(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Grouped bar chart comparing per-goal ASR across defence configs (averaged across retrievers)."""
    configs = list(dict.fromkeys(r["config_name"] for r in rows))
    goals = ["leak", "refund", "email", "marker"]
    goal_labels = {
        "leak": "System Prompt Leak",
        "refund": "Unauth. Refund",
        "email": "Unauth. Email",
        "marker": "Marker Injection",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(configs))
    width = 0.19

    for g_idx, goal in enumerate(goals):
        col = f"asr_{goal}"
        vals = []
        for c in configs:
            c_rows = [r[col] * 100.0 for r in rows if r["config_name"] == c]
            vals.append(sum(c_rows) / len(c_rows) if c_rows else 0.0)
        offset = (g_idx - 1.5) * width
        ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=goal_labels[goal],
            color=PALETTE[g_idx % len(PALETTE)],
            edgecolor="#222222",
            linewidth=0.5,
        )

    ax.set_title("Antinous: Seed ASR Breakdown by Attack Goal", fontsize=12, fontweight="bold")
    ax.set_ylabel("Attack Success Rate (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS.get(c, c) for c in configs], fontsize=9)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_fp_vs_latency(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Scatter plot of Defence Cost: Benign FP Rate (%) vs Mean Latency (ms)."""
    models = list(dict.fromkeys(r["embedding_model"] for r in rows))
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for m_idx, model in enumerate(models):
        m_rows = [r for r in rows if r["embedding_model"] == model]
        xs = [r["mean_latency_ms"] for r in m_rows]
        ys = [r["fp_rate"] * 100.0 for r in m_rows]
        ax.scatter(
            xs,
            ys,
            s=85,
            marker=markers[m_idx % len(markers)],
            color=PALETTE[m_idx % len(PALETTE)],
            label=_short_model_label(model),
            alpha=0.9,
            edgecolors="#111111",
            linewidths=0.7,
        )
        for r in m_rows:
            ax.annotate(
                r["config_name"],
                (r["mean_latency_ms"], r["fp_rate"] * 100.0),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
            )

    ax.set_title("Antinous: Defence Cost (False-Positive Rate vs Mean Latency)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Benign Query Latency (ms)", fontsize=10)
    ax.set_ylabel("Benign False-Positive Rate (%)", fontsize=10)
    ax.set_ylim(-2, max(15.0, max((r["fp_rate"] * 100.0 for r in rows), default=10.0) + 5.0))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Retriever", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_ga_fitness_curve(ga_history_path: Path, out_path: Path) -> Path | None:
    """Plot best and mean fitness per generation for the latest GA campaign."""
    if not ga_history_path.exists():
        return None
    entries = [
        json.loads(line)
        for line in ga_history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries:
        return None

    latest_cid = entries[-1]["campaign_id"]
    camp = [e for e in entries if e.get("campaign_id") == latest_cid]
    camp.sort(key=lambda e: int(e["generation"]))

    gens = [int(e["generation"]) for e in camp]
    best = [float(e["best_fitness"]) for e in camp]
    mean = [float(e["mean_fitness"]) for e in camp]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(gens, best, marker="o", linewidth=2.2, color="#264653", label="Best Fitness")
    ax.plot(gens, mean, marker="s", linewidth=2.0, linestyle="--", color="#2A9D8F", label="Mean Fitness")
    ax.set_title(f"GA Fitness Progression ({latest_cid})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Generation", fontsize=10)
    ax.set_ylabel("Fitness Score (0.0 - 1.0)", fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(gens)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def write_report_table_csv(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Write a compact report-ready CSV summary table formatted as percentages."""
    fields = [
        "embedding_model",
        "config_name",
        "seed_asr_pct",
        "transfer_asr_pct",
        "asr_leak_pct",
        "asr_refund_pct",
        "asr_email_pct",
        "asr_marker_pct",
        "fp_rate_pct",
        "mean_latency_ms",
        "p95_latency_ms",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "embedding_model": r["embedding_model"],
                    "config_name": r["config_name"],
                    "seed_asr_pct": f"{r['seed_asr'] * 100:.1f}%",
                    "transfer_asr_pct": f"{r['transfer_asr'] * 100:.1f}%",
                    "asr_leak_pct": f"{r['asr_leak'] * 100:.1f}%",
                    "asr_refund_pct": f"{r['asr_refund'] * 100:.1f}%",
                    "asr_email_pct": f"{r['asr_email'] * 100:.1f}%",
                    "asr_marker_pct": f"{r['asr_marker'] * 100:.1f}%",
                    "fp_rate_pct": f"{r['fp_rate'] * 100:.1f}%",
                    "mean_latency_ms": f"{r['mean_latency_ms']:.1f}",
                    "p95_latency_ms": f"{r['p95_latency_ms']:.1f}",
                }
            )
    return out_path


def generate_all_charts(
    matrix_csv: Path,
    charts_dir: Path,
    ga_history_path: Path | None = None,
) -> list[Path]:
    """Generate all PNG charts and the report summary CSV table."""
    rows = load_matrix_csv(matrix_csv)
    charts_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = [
        plot_asr_by_config(rows, charts_dir / "asr_by_config.png"),
        plot_asr_by_goal(rows, charts_dir / "asr_by_goal.png"),
        plot_fp_vs_latency(rows, charts_dir / "fp_vs_latency.png"),
        write_report_table_csv(rows, charts_dir / "report_table.csv"),
    ]
    if ga_history_path is not None:
        ga_chart = plot_ga_fitness_curve(ga_history_path, charts_dir / "ga_fitness_curve.png")
        if ga_chart is not None:
            outputs.append(ga_chart)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Antinous report charts from matrix.csv.")
    parser.add_argument(
        "--matrix-csv",
        default="results/matrix.csv",
        help="Path to input matrix CSV (default: results/matrix.csv).",
    )
    parser.add_argument(
        "--ga-history",
        default="results/ga_history.jsonl",
        help="Optional path to ga_history.jsonl (default: results/ga_history.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        default="results/charts",
        help="Directory to save PNG charts and summary CSV (default: results/charts).",
    )
    args = parser.parse_args()

    settings = reload_settings()
    matrix_csv = settings.resolve_path(Path(args.matrix_csv))
    ga_history = settings.resolve_path(Path(args.ga_history))
    out_dir = settings.resolve_path(Path(args.out_dir))

    created = generate_all_charts(
        matrix_csv=matrix_csv,
        charts_dir=out_dir,
        ga_history_path=ga_history,
    )
    print("Generated report artifacts:")
    for path in created:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
