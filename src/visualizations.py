"""
Publication-quality matplotlib visualizations for Case Study 92:
  1. monthly_cost_comparison.png
  2. accuracy_vs_cost_pareto.png
  3. synthesis_vs_lookup_accuracy.png
  4. pii_exposure_comparison.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pii_guard import compare_data_exposure
from src.pricing_engine import OptionMetrics, PricingConfig, compute_all_options


def generate_all_charts(
    output_dir: Path | str = "reports/charts", cfg: PricingConfig | None = None
) -> List[Path]:
    cfg = cfg or PricingConfig()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    options = compute_all_options(cfg)

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
        }
    )

    saved: List[Path] = []
    saved.append(_plot_monthly_costs(options, out_path / "monthly_cost_comparison.png"))
    saved.append(_plot_accuracy_vs_cost(options, out_path / "accuracy_vs_cost_pareto.png"))
    saved.append(_plot_task_accuracy_breakdown(cfg, out_path / "synthesis_vs_lookup_accuracy.png"))
    saved.append(_plot_pii_exposure(cfg, out_path / "pii_exposure_comparison.png"))
    return saved


def _plot_monthly_costs(options: Dict[str, OptionMetrics], dest: Path) -> Path:
    keys = ["A", "B", "Routed_Proactive", "Routed_Batched", "D", "C"]
    labels = [
        "Option A\n(Full, No Cache)",
        "Option B\n(Full, Cached)",
        "Routed\n(120h Cache)",
        "Routed\n(15h Batched)",
        "Option D\n(RAG Expanded)",
        "Option C\n(RAG Chunks)",
    ]
    costs = [options[k].monthly_cost for k in keys]
    colors = ["#EF4444", "#F59E0B", "#3B82F6", "#10B981", "#6366F1", "#14B8A6"]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(labels, costs, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylabel("Monthly Cost (Rs.) — 1,500 questions")
    ax.set_title("Monthly API Cost Comparison (Options A–D vs Routed Designs)", fontweight="bold", pad=12)
    ax.set_ylim(0, max(costs) * 1.15)

    for bar, cost in zip(bars, costs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(costs) * 0.02,
            f"Rs. {cost:,.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def _plot_accuracy_vs_cost(options: Dict[str, OptionMetrics], dest: Path) -> Path:
    keys = ["A", "B", "C", "D", "Routed_Proactive", "Routed_Batched"]
    labels = {
        "A": "Option A (48s)",
        "B": "Option B (14s)",
        "C": "Option C (3s)",
        "D": "Option D (4s)",
        "Routed_Proactive": "Routed 120h Cache (4s med)",
        "Routed_Batched": "Routed 15h Batched (4s med)",
    }
    colors = {
        "A": "#EF4444",
        "B": "#F59E0B",
        "C": "#14B8A6",
        "D": "#6366F1",
        "Routed_Proactive": "#3B82F6",
        "Routed_Batched": "#10B981",
    }

    offsets = {
        "A": (-2800, 1.3),
        "B": (650, -0.4),
        "C": (650, -0.3),
        "D": (650, -0.3),
        "Routed_Proactive": (750, -0.2),
        "Routed_Batched": (-300, 1.45),
    }

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    for k in keys:
        m = options[k]
        size = max(120, 460 - m.median_latency_s * 7)
        ax.scatter(
            m.monthly_cost,
            m.accuracy_pct,
            s=size,
            color=colors[k],
            alpha=0.90,
            edgecolors="#0F172A",
            linewidth=1.2,
            label=f"{labels[k]}: Rs. {m.monthly_cost:,.0f} | {m.accuracy_pct:.2f}%",
        )
        dx, dy = offsets[k]
        ax.annotate(
            labels[k].split(" (")[0],
            (m.monthly_cost, m.accuracy_pct),
            xytext=(m.monthly_cost + dx, m.accuracy_pct + dy),
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xlabel("Monthly Cost (Rs.) — Lower is Better")
    ax.set_ylabel("Overall Accuracy (%) — Higher is Better")
    ax.set_title("Accuracy vs Monthly Cost Frontier (Bubble Size = Speed)", fontweight="bold", pad=12)
    ax.set_ylim(74, 97)
    ax.set_xlim(-1500, max(options[k].monthly_cost for k in keys) * 1.12)
    ax.legend(loc="center right", fontsize=8.5, frameon=True, markerscale=0.75)

    plt.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def _plot_task_accuracy_breakdown(cfg: PricingConfig, dest: Path) -> Path:
    routed_acc = (
        cfg.synthesis_share * cfg.synth_acc_full_context
        + (1 - cfg.synthesis_share) * cfg.lookup_acc_rag_d
    ) * 100.0

    categories = ["Synthesis Questions\n(15% test / 10% traffic)", "Lookup Questions\n(85% test / 90% traffic)", "Weighted Overall\n(10/90 Traffic)"]
    opt_a = [
        cfg.synth_acc_full_context * 100,
        cfg.lookup_acc_full_context * 100,
        (0.10 * cfg.synth_acc_full_context + 0.90 * cfg.lookup_acc_full_context) * 100,
    ]
    opt_d = [
        cfg.synth_acc_rag_d * 100,
        cfg.lookup_acc_rag_d * 100,
        (0.10 * cfg.synth_acc_rag_d + 0.90 * cfg.lookup_acc_rag_d) * 100,
    ]
    routed = [
        cfg.synth_acc_full_context * 100,
        cfg.lookup_acc_rag_d * 100,
        routed_acc,
    ]

    x = [0, 1, 2]
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar([i - width for i in x], opt_a, width, label="Option A / B (Full Context)", color="#F59E0B")
    b2 = ax.bar(x, opt_d, width, label="Option D (RAG Expanded)", color="#6366F1")
    b3 = ax.bar([i + width for i in x], routed, width, label="Routed Design (B + D)", color="#10B981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Why Routing Wins: Complementary Accuracy by Question Type", fontweight="bold", pad=12)
    ax.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def _plot_pii_exposure(cfg: PricingConfig, dest: Path) -> Path:
    rows = compare_data_exposure(cfg)[:5]
    names = [
        "Option A\n(Full)",
        "Option B\n(Cached Full)",
        "Option C\n(RAG 4k)",
        "Option D\n(RAG 9k)",
        "Routed\n(Avg 73.1k)",
    ]
    monthly_m = [r.monthly_tokens_sent / 1_000_000.0 for r in rows]
    colors = ["#EF4444", "#F97316", "#14B8A6", "#6366F1", "#10B981"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    bars = ax.bar(names, monthly_m, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylabel("Million Tokens Transmitted / Month")
    ax.set_title("Data Minimisation: Monthly Document Tokens Sent to External API", fontweight="bold", pad=12)
    ax.set_ylim(0, max(monthly_m) * 1.15)

    for bar, val, row in zip(bars, monthly_m, rows):
        pct_label = "Baseline" if row.pii_reduction_vs_option_a_pct == 0 else f"-{row.pii_reduction_vs_option_a_pct:.1f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(monthly_m) * 0.02,
            f"{val:,.1f}M\n({pct_label})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest
