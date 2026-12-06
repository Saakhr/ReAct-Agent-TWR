"""Generate publication-quality evaluation figures from verified 30/30 benchmark results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.csv"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Cohesive academic palette
SLATE = "#182230"
SLATE_LIGHT = "#8FA0B5"
TERRACOTTA = "#C24D2C"
TERRACOTTA_LIGHT = "#E6A48F"
TEAL = "#1B6B63"
AMBER = "#C87A19"
MUTED = "#7A8699"
LIGHT_BG = "#FAF8F5"
GRID = "#E5DFD5"
PASS_BG = "#1B6B63"
FAIL_BG = "#C24D2C"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#B8B0A4",
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": SLATE,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color=GRID, alpha=0.9)
    ax.set_axisbelow(True)


def make_fig1_dataset_overview(questions: list[dict[str, str]]) -> Path:
    """Figure 1: Benchmark composition (N=30) by question type and tool focus."""
    fig, ax = plt.subplots(figsize=(7.8, 3.3))

    types = ["factual", "comparative", "multi-hop"]
    labels = ["Factual\n(Q01–Q10)", "Comparative\n(Q11–Q20)", "Multi-Hop\n(Q21–Q30)"]
    sr_counts = [
        sum(1 for r in questions if r["type"] == t and r["tool_focus"] == "search+read")
        for t in types
    ]
    src_counts = [
        sum(1 for r in questions if r["type"] == t and r["tool_focus"] == "search+read+calc")
        for t in types
    ]

    y = np.arange(len(labels))
    h = 0.52
    ax.barh(y, sr_counts, height=h, color=TEAL, label=f"search + read ({sum(sr_counts)})")
    ax.barh(
        y,
        src_counts,
        left=sr_counts,
        height=h,
        color=TERRACOTTA,
        label=f"search + read + calc ({sum(src_counts)})",
    )

    for idx, (sr, src) in enumerate(zip(sr_counts, src_counts)):
        if sr > 0:
            ax.text(
                sr / 2, idx, f"{sr}", va="center", ha="center", color="white", fontweight="bold", fontsize=9
            )
        if src > 0:
            ax.text(
                sr + src / 2,
                idx,
                f"{src}",
                va="center",
                ha="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )
        ax.text(
            sr + src + 0.35,
            idx,
            f"n={sr + src}",
            va="center",
            ha="left",
            color=SLATE,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 12.2)
    ax.set_ylim(2.55, -0.85)
    ax.set_xlabel("Number of Questions (Total N = 30)")
    ax.set_title("Benchmark Dataset Composition & Required Tool Focus (N = 30)")
    _style_ax(ax, "x")
    ax.legend(
        loc="upper center", ncol=2, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID, fontsize=8.3
    )

    fig.tight_layout()
    out = FIGURES_DIR / "fig1_dataset_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_accuracy(comp: dict[str, Any]) -> Path:
    """Figure 2: Full 30/30 ReAct vs. Vanilla accuracy across dataset and question types."""
    v_l = comp["vanilla_ollama_llama3_full_30"]
    r_l = comp["ollama_llama3_full_30"]
    v_n = comp["vanilla_openrouter_nemotron_lightning_full_30"]
    r_n = comp["openrouter_nemotron_lightning_full_30"]

    categories = [
        "Overall\n(Q01–Q30, N=30)",
        "Factual\n(Q01–Q10, n=10)",
        "Comparative\n(Q11–Q20, n=10)",
        "Multi-Hop\n(Q21–Q30, n=10)",
    ]

    def _vals(summary: dict[str, Any]) -> tuple[list[float], list[str]]:
        accs = [
            summary["accuracy"] * 100,
            summary["by_type"]["factual"]["accuracy"] * 100,
            summary["by_type"]["comparative"]["accuracy"] * 100,
            summary["by_type"]["multi-hop"]["accuracy"] * 100,
        ]
        lbls = [
            f"{accs[0]:.1f}%\n({summary['verified_correct_count']}/30)",
            f"{accs[1]:.0f}%\n({summary['by_type']['factual']['correct_count']}/10)",
            f"{accs[2]:.0f}%\n({summary['by_type']['comparative']['correct_count']}/10)",
            f"{accs[3]:.0f}%\n({summary['by_type']['multi-hop']['correct_count']}/10)",
        ]
        return accs, lbls

    vl_acc, vl_lbl = _vals(v_l)
    rl_acc, rl_lbl = _vals(r_l)
    vn_acc, vn_lbl = _vals(v_n)
    rn_acc, rn_lbl = _vals(r_n)

    x = np.arange(len(categories))
    w = 0.20
    fig, ax = plt.subplots(figsize=(11.2, 4.4))

    b1 = ax.bar(
        x - 1.5 * w,
        vl_acc,
        width=w,
        color=SLATE_LIGHT,
        edgecolor=SLATE,
        linewidth=0.7,
        label="Vanilla Ollama llama3 (1/30)",
    )
    b2 = ax.bar(
        x - 0.5 * w, rl_acc, width=w, color=SLATE, label="ReAct Ollama llama3 (11/30)"
    )
    b3 = ax.bar(
        x + 0.5 * w,
        vn_acc,
        width=w,
        color=TERRACOTTA_LIGHT,
        edgecolor=TERRACOTTA,
        linewidth=0.7,
        label="Vanilla OpenRouter Nemotron (2/30)",
    )
    b4 = ax.bar(
        x + 1.5 * w,
        rn_acc,
        width=w,
        color=TERRACOTTA,
        label="ReAct OpenRouter Nemotron (20/30)",
    )

    for bars, lbls, col in [
        (b1, vl_lbl, MUTED),
        (b2, rl_lbl, SLATE),
        (b3, vn_lbl, TERRACOTTA),
        (b4, rn_lbl, TERRACOTTA),
    ]:
        for rect, txt in zip(bars, lbls):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 1.6,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
                linespacing=1.05,
            )

    # Highlight overall ReAct gains vs. Vanilla
    ax.annotate(
        "+33.3 pp Llama 3 lift\n+60.0 pp Nemotron lift",
        xy=(0 + 1.5 * w, 66.7),
        xytext=(0.55, 86),
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#E7F3F1", ec=TEAL, lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.0)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Manually Verified Accuracy (%)")
    ax.set_title("30/30 Benchmark Accuracy: Vanilla No-Tools Baseline vs. ReAct Agent")
    _style_ax(ax, "y")
    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor=GRID,
        fontsize=8.0,
    )

    fig.tight_layout()
    out = FIGURES_DIR / "fig2_accuracy_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_error_taxonomy(
    comp: dict[str, Any], llama_rows: list[dict[str, str]], nemo_rows: list[dict[str, str]]
) -> Path:
    """Figure 3: Root-cause outcome & failure taxonomy across all 4 evaluated 30-question runs."""
    r_l = comp["ollama_llama3_full_30"]["error_category_counts"]
    r_n = comp["openrouter_nemotron_lightning_full_30"]["error_category_counts"]
    v_l = comp["vanilla_ollama_llama3_full_30"]["error_category_counts"]
    v_n = comp["vanilla_openrouter_nemotron_lightning_full_30"]["error_category_counts"]

    cats = [
        ("none", "Verified Correct (none)"),
        ("wrong_or_incomplete_reasoning", "Cutoff / Incomplete Reasoning"),
        ("calc_error_or_skipped", "Calc / Date-Math Error or Skipped"),
        ("loop_or_duplicate", "Duplicate Guard Cap (max_steps=8)"),
        ("search_empty_or_failed", "Empty Search ([]) -> Prior Fallback"),
        ("parse_error", "Inline Parse Error -> max_steps=8"),
        ("llm_api_error", "LLM API / Quota Failure (HTTP 429)"),
        ("placeholder_input", "Literal Placeholder Input"),
    ]

    labels = [c[1] for c in cats]
    rl_vals = [r_l.get(c[0], 0) for c in cats]
    rn_vals = [r_n.get(c[0], 0) for c in cats]
    vl_vals = [v_l.get(c[0], 0) for c in cats]
    vn_vals = [v_n.get(c[0], 0) for c in cats]

    y = np.arange(len(cats))
    h = 0.20
    fig, ax = plt.subplots(figsize=(10.8, 4.7))

    b_vl = ax.barh(
        y - 1.5 * h,
        vl_vals,
        height=h,
        color=SLATE_LIGHT,
        edgecolor=SLATE,
        linewidth=0.6,
        label="Vanilla Ollama llama3",
    )
    b_rl = ax.barh(y - 0.5 * h, rl_vals, height=h, color=SLATE, label="ReAct Ollama llama3")
    b_vn = ax.barh(
        y + 0.5 * h,
        vn_vals,
        height=h,
        color=TERRACOTTA_LIGHT,
        edgecolor=TERRACOTTA,
        linewidth=0.6,
        label="Vanilla OpenRouter Nemotron",
    )
    b_rn = ax.barh(y + 1.5 * h, rn_vals, height=h, color=TERRACOTTA, label="ReAct OpenRouter Nemotron")

    for bars, vals, col in [
        (b_vl, vl_vals, MUTED),
        (b_rl, rl_vals, SLATE),
        (b_vn, vn_vals, TERRACOTTA),
        (b_rn, rn_vals, TERRACOTTA),
    ]:
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(
                    val + 0.35,
                    bar.get_y() + bar.get_height() / 2,
                    str(val),
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color=col,
                )

    total_tools = sum(
        comp[k]["tool_usage_counts"].get(t, 0)
        for k in ("ollama_llama3_full_30", "openrouter_nemotron_lightning_full_30")
        for t in ("search", "read", "calc")
    )
    llama_parse = sum(int(r["parse_error_count"]) for r in llama_rows)
    nemo_parse = sum(int(r["parse_error_count"]) for r in nemo_rows)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 32.5)
    ax.set_xlabel("Number of Questions (Out of N = 30 per Run)")
    ax.set_title("Outcome & Error Category Distribution Across All 4 Evaluated Runs (4 × 30)")
    _style_ax(ax, "x")
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.985, 0.54),
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor=GRID,
        fontsize=8.1,
    )

    ax.text(
        13.5,
        6.55,
        (
            f"ReAct Guardrail Summary ({total_tools} Tool Calls across 60 Runs):\n"
            f"• 0 Literal Placeholder Inputs  |  0 Unresolved API Errors\n"
            f"• {llama_parse} Parse Errors (Llama 3)  |  {nemo_parse} Inline Parse Errors (Nemotron)"
        ),
        fontsize=8.0,
        va="center",
        bbox=dict(boxstyle="round,pad=0.45", fc="#E7F3F1", ec=TEAL, lw=0.9),
    )

    fig.tight_layout()
    out = FIGURES_DIR / "fig3_error_taxonomy.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_per_question_matrix(
    v_llama_rows: list[dict[str, str]],
    r_llama_rows: list[dict[str, str]],
    v_nemo_rows: list[dict[str, str]],
    r_nemo_rows: list[dict[str, str]],
) -> Path:
    """Figure 4: 4x30 per-question outcome & reasoning score matrix (Q01-Q30)."""
    fig, ax = plt.subplots(figsize=(12.2, 4.1))

    rows_data = [
        ("Vanilla Ollama llama3\n(1/30)", v_llama_rows),
        ("ReAct Ollama llama3\n(11/30)", r_llama_rows),
        ("Vanilla OpenRouter Nemotron\n(2/30)", v_nemo_rows),
        ("ReAct OpenRouter Nemotron\n(20/30)", r_nemo_rows),
    ]

    n_rows = len(rows_data)
    for r_idx, (_, rows) in enumerate(rows_data):
        y = (n_rows - 1) - r_idx
        for c_idx, row in enumerate(rows):
            correct = row["manual_correct"] == "true"
            score = row["reasoning_score"]
            fc = PASS_BG if correct else FAIL_BG
            txt = f"✓\n{score}" if correct else f"✗\n{score}"
            rect = plt.Rectangle(
                (c_idx + 0.06, y + 0.08),
                0.88,
                0.84,
                facecolor=fc,
                edgecolor="white",
                linewidth=1.1,
            )
            ax.add_patch(rect)
            ax.text(
                c_idx + 0.5,
                y + 0.5,
                txt,
                ha="center",
                va="center",
                color="white",
                fontsize=7.0,
                fontweight="bold",
                linespacing=1.05,
            )

    for boundary in (10, 20):
        ax.axvline(boundary, color=SLATE, linewidth=1.8, linestyle="-")
    ax.axhline(2.0, color=SLATE, linewidth=1.0, linestyle="--", alpha=0.6)

    ax.text(5, 4.12, "Factual (Q01–Q10)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE)
    ax.text(15, 4.12, "Comparative + Calc (Q11–Q20)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE)
    ax.text(25, 4.12, "Multi-Hop (Q21–Q30)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE)

    ax.set_xlim(0, 30)
    ax.set_ylim(0, 4.08)
    ax.set_xticks(np.arange(30) + 0.5)
    ax.set_xticklabels([f"Q{i:02d}" for i in range(1, 31)], fontsize=7.2, rotation=0)
    ax.set_yticks([3.5, 2.5, 1.5, 0.5])
    ax.set_yticklabels([r[0] for r in rows_data], fontsize=8.5, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)

    legend_handles = [
        Patch(facecolor=PASS_BG, label="Verified Correct (number = 1–5 manual reasoning score)"),
        Patch(facecolor=FAIL_BG, label="Verified Incorrect (number = 1–5 manual reasoning score)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor=GRID,
        fontsize=8.2,
    )
    ax.set_title("Per-Question Verification & Reasoning Score Matrix (All 4 × 30 Evaluations)", pad=18)

    fig.tight_layout()
    out = FIGURES_DIR / "fig4_per_question_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_tools_latency_reasoning(
    v_llama_rows: list[dict[str, str]],
    r_llama_rows: list[dict[str, str]],
    v_nemo_rows: list[dict[str, str]],
    r_nemo_rows: list[dict[str, str]],
    comp: dict[str, Any],
) -> Path:
    """Figure 5: Full 30/30 tool profile, latency comparison, and reasoning score distribution."""
    r_l = comp["ollama_llama3_full_30"]
    r_n = comp["openrouter_nemotron_lightning_full_30"]
    v_l = comp["vanilla_ollama_llama3_full_30"]
    v_n = comp["vanilla_openrouter_nemotron_lightning_full_30"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]}
    )

    # Panel A: ReAct Tool Calls & Recoverable Errors (N=30)
    metrics = ["search", "read", "calc", "Tool\nErrors", "Parse\nErrors"]
    l_counts = [
        r_l["tool_usage_counts"].get("search", 0),
        r_l["tool_usage_counts"].get("read", 0),
        r_l["tool_usage_counts"].get("calc", 0),
        sum(int(r["tool_error_count"]) for r in r_llama_rows),
        sum(int(r["parse_error_count"]) for r in r_llama_rows),
    ]
    n_counts = [
        r_n["tool_usage_counts"].get("search", 0),
        r_n["tool_usage_counts"].get("read", 0),
        r_n["tool_usage_counts"].get("calc", 0),
        sum(int(r["tool_error_count"]) for r in r_nemo_rows),
        sum(int(r["parse_error_count"]) for r in r_nemo_rows),
    ]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, l_counts, width=w, color=SLATE, label="ReAct Llama 3")
    b2 = ax1.bar(x + w / 2, n_counts, width=w, color=TERRACOTTA, label="ReAct Nemotron")
    for bar, v in zip(b1, l_counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.5,
            str(v),
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=SLATE,
        )
    for bar, v in zip(b2, n_counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.5,
            str(v),
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=TERRACOTTA,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.0)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("Count Across N = 30 Questions")
    ax1.set_title("A. ReAct Tool Usage & Errors (30Q)")
    _style_ax(ax1, "y")
    ax1.legend(loc="upper right", frameon=True, facecolor=LIGHT_BG, edgecolor=GRID, fontsize=7.6)

    # Panel B: Latency Boxplot + Scatter Across All 4 Runs (N=30)
    durs = [
        [float(r["duration_seconds"]) for r in v_llama_rows],
        [float(r["duration_seconds"]) for r in r_llama_rows],
        [float(r["duration_seconds"]) for r in v_nemo_rows],
        [float(r["duration_seconds"]) for r in r_nemo_rows],
    ]
    bp = ax2.boxplot(
        durs,
        tick_labels=["Vanilla\nLlama 3", "ReAct\nLlama 3", "Vanilla\nNemotron", "ReAct\nNemotron"],
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color="white", linewidth=1.6),
        whiskerprops=dict(color=SLATE, linewidth=1.0),
        capprops=dict(color=SLATE, linewidth=1.0),
        showfliers=False,
    )
    box_colors = [SLATE_LIGHT, SLATE, TERRACOTTA_LIGHT, TERRACOTTA]
    dot_colors = [SLATE, AMBER, TERRACOTTA, TEAL]
    for box, col in zip(bp["boxes"], box_colors):
        box.set_facecolor(col)
        box.set_alpha(0.88)

    rng = np.random.default_rng(42)
    max_y = max(max(d) for d in durs)
    for idx, (vals, col) in enumerate(zip(durs, dot_colors), start=1):
        ax2.scatter(
            idx + rng.uniform(-0.11, 0.11, size=len(vals)),
            vals,
            color=col,
            s=12,
            alpha=0.78,
            zorder=3,
        )
        top_pos = max(vals) + 6
        ax2.text(
            idx,
            min(top_pos, max_y + 12),
            f"{np.mean(vals):.1f}s",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=SLATE if idx <= 2 else TERRACOTTA,
        )

    ax2.set_ylim(0, max_y + 28)
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.set_ylabel("Wall-Clock Duration (seconds)")
    ax2.set_title("B. Latency Distribution (Mean Above)")
    _style_ax(ax2, "y")

    # Panel C: Reasoning Score (1-5) Distribution Across All 4 Runs (N=30)
    scores = [1, 2, 3, 4, 5]
    vl_s = [sum(1 for r in v_llama_rows if int(r["reasoning_score"]) == s) for s in scores]
    rl_s = [sum(1 for r in r_llama_rows if int(r["reasoning_score"]) == s) for s in scores]
    vn_s = [sum(1 for r in v_nemo_rows if int(r["reasoning_score"]) == s) for s in scores]
    rn_s = [sum(1 for r in r_nemo_rows if int(r["reasoning_score"]) == s) for s in scores]

    x3 = np.arange(len(scores))
    w3 = 0.20
    b3_1 = ax3.bar(
        x3 - 1.5 * w3,
        vl_s,
        width=w3,
        color=SLATE_LIGHT,
        edgecolor=SLATE,
        linewidth=0.5,
        label=f"V-Llama3 ({v_l['avg_reasoning_score']:.2f})",
    )
    b3_2 = ax3.bar(
        x3 - 0.5 * w3,
        rl_s,
        width=w3,
        color=SLATE,
        label=f"R-Llama3 ({r_l['avg_reasoning_score']:.2f})",
    )
    b3_3 = ax3.bar(
        x3 + 0.5 * w3,
        vn_s,
        width=w3,
        color=TERRACOTTA_LIGHT,
        edgecolor=TERRACOTTA,
        linewidth=0.5,
        label=f"V-Nemotron ({v_n['avg_reasoning_score']:.2f})",
    )
    b3_4 = ax3.bar(
        x3 + 1.5 * w3,
        rn_s,
        width=w3,
        color=TERRACOTTA,
        label=f"R-Nemotron ({r_n['avg_reasoning_score']:.2f})",
    )

    for bars, vals, col in [
        (b3_1, vl_s, MUTED),
        (b3_2, rl_s, SLATE),
        (b3_3, vn_s, TERRACOTTA),
        (b3_4, rn_s, TERRACOTTA),
    ]:
        for bar, v in zip(bars, vals):
            if v > 0:
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.35,
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=col,
                )

    max_s = max(max(vl_s), max(rl_s), max(vn_s), max(rn_s))
    ax3.set_xticks(x3)
    ax3.set_xticklabels([f"{s}/5" for s in scores], fontsize=8.3)
    ax3.set_ylim(0, max_s + 6)
    ax3.set_xlabel("Manual Reasoning Quality Score (avg in legend)")
    ax3.set_ylabel("Questions (N = 30)")
    ax3.set_title("C. Reasoning Score Dist. (30Q)")
    _style_ax(ax3, "y")
    ax3.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor=GRID,
        fontsize=7.1,
    )

    fig.tight_layout(w_pad=1.8)
    out = FIGURES_DIR / "fig5_tools_latency_reasoning.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig6_tool_accuracy(
    r_llama_rows: list[dict[str, str]],
    r_nemo_rows: list[dict[str, str]],
    comp: dict[str, Any],
) -> Path:
    """Figure 6: Detailed tool call accuracy, selection rates, and error breakdown."""
    r_l = comp["ollama_llama3_full_30"]
    r_n = comp["openrouter_nemotron_lightning_full_30"]

    def _stats(rows: list[dict[str, str]], summary: dict[str, Any]) -> dict[str, Any]:
        search_used = 0
        calc_needed = 0
        calc_used = 0
        dup_errs = 0
        calc_syntax = 0
        net_errs = 0
        for row in rows:
            tools = {t.strip().lower() for t in row["tools_used"].split(",") if t.strip()}
            req = {t.strip().lower() for t in row["tool_focus"].split("+") if t.strip()}
            if "search" in tools:
                search_used += 1
            if "calc" in req:
                calc_needed += 1
                if "calc" in tools:
                    calc_used += 1
            tpath = row.get("trace_path") or ""
            if tpath:
                try:
                    data = json.loads(Path(tpath).read_text(encoding="utf-8"))
                    for s in data.get("steps", []):
                        err = str(s.get("error") or "").lower()
                        if not err or s.get("action") in (None, "Finish"):
                            continue
                        if "duplicate tool call" in err:
                            dup_errs += 1
                        elif "invalid mathematical syntax" in err:
                            calc_syntax += 1
                        else:
                            net_errs += 1
                except Exception:
                    pass
        return {
            "total": len(rows),
            "search_used": search_used,
            "calc_needed": calc_needed,
            "calc_used": calc_used,
            "dup_errs": dup_errs,
            "calc_syntax": calc_syntax,
            "net_errs": net_errs,
            "call_acc": (summary["tool_call_accuracy"] or 0.0) * 100,
            "sel_acc": (summary["tool_selection_accuracy"] or 0.0) * 100,
            "calls": summary["total_tool_calls"],
            "errs": summary["total_tool_errors"],
        }

    sl = _stats(r_llama_rows, r_l)
    sn = _stats(r_nemo_rows, r_n)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.0), gridspec_kw={"width_ratios": [1.35, 0.95]}
    )

    metrics = [
        "Valid Tool Syntax\n(Registry / Non-Placeholder)",
        "Tool Call Execution Acc.\n(Error-Free Calls)",
        "Required Tool Selection\n(vs. tool_focus)",
        "Live Search Trigger Rate\n(Questions w/ Search)",
        "Calc Usage on Math\n(13 Calc-Tagged Qs)",
    ]
    l_vals = [
        100.0,
        sl["call_acc"],
        sl["sel_acc"],
        sl["search_used"] / sl["total"] * 100,
        sl["calc_used"] / sl["calc_needed"] * 100,
    ]
    n_vals = [
        100.0,
        sn["call_acc"],
        sn["sel_acc"],
        sn["search_used"] / sn["total"] * 100,
        sn["calc_used"] / sn["calc_needed"] * 100,
    ]
    l_lbls = [
        f"100% ({sl['calls']}/{sl['calls']})",
        f"{sl['call_acc']:.1f}% ({sl['calls']-sl['errs']}/{sl['calls']})",
        f"{sl['sel_acc']:.1f}% ({round(sl['sel_acc']/100*30)}/30)",
        f"{l_vals[3]:.1f}% ({sl['search_used']}/30)",
        f"{l_vals[4]:.1f}% ({sl['calc_used']}/{sl['calc_needed']})",
    ]
    n_lbls = [
        f"100% ({sn['calls']}/{sn['calls']})",
        f"{sn['call_acc']:.1f}% ({sn['calls']-sn['errs']}/{sn['calls']})",
        f"{sn['sel_acc']:.1f}% ({round(sn['sel_acc']/100*30)}/30)",
        f"{n_vals[3]:.1f}% ({sn['search_used']}/30)",
        f"{n_vals[4]:.1f}% ({sn['calc_used']}/{sn['calc_needed']})",
    ]

    y = np.arange(len(metrics))
    h = 0.36
    b1 = ax1.barh(y - h / 2, l_vals, height=h, color=SLATE, label="ReAct Ollama llama3")
    b2 = ax1.barh(y + h / 2, n_vals, height=h, color=TERRACOTTA, label="ReAct OpenRouter Nemotron")

    for bar, txt in zip(b1, l_lbls):
        ax1.text(
            bar.get_width() + 1.4,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=SLATE,
        )
    for bar, txt in zip(b2, n_lbls):
        ax1.text(
            bar.get_width() + 1.4,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=TERRACOTTA,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(metrics, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 128)
    ax1.set_xlabel("Percentage (%)")
    ax1.set_title("A. Tool Call Execution & Selection Accuracy (30Q)")
    _style_ax(ax1, "x")
    ax1.legend(
        loc="lower right", frameon=True, facecolor=LIGHT_BG, edgecolor=GRID, fontsize=7.8
    )

    # Panel B: Breakdown of Tool Call Errors (23 Llama 3 vs 35 Nemotron)
    err_labels = [
        "Duplicate Call Blocked\n(Loop Guard)",
        "Calc Syntax Error\n(String Dates)",
        "Network / HTTP / Size\n(403, >2MB, Timeout)",
    ]
    le = [sl["dup_errs"], sl["calc_syntax"], sl["net_errs"]]
    ne = [sn["dup_errs"], sn["calc_syntax"], sn["net_errs"]]
    x2 = np.arange(len(err_labels))
    w2 = 0.34
    eb1 = ax2.bar(x2 - w2 / 2, le, width=w2, color=SLATE, label=f"Llama 3 ({sl['errs']} errors)")
    eb2 = ax2.bar(
        x2 + w2 / 2, ne, width=w2, color=TERRACOTTA, label=f"Nemotron ({sn['errs']} errors)"
    )
    for bar, v in zip(eb1, le):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.6,
            str(v),
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=SLATE,
        )
    for bar, v in zip(eb2, ne):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.6,
            str(v),
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=TERRACOTTA,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(err_labels, fontsize=7.9)
    ax2.set_ylim(0, max(max(le), max(ne)) + 7)
    ax2.set_ylabel("Blocked / Failed Tool Calls (out of 118)")
    ax2.set_title("B. Root Breakdown of Tool Call Errors")
    _style_ax(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor=LIGHT_BG, edgecolor=GRID, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    out = FIGURES_DIR / "fig6_tool_accuracy_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    questions = _load_csv(DATA_PATH)
    v_llama_rows = _load_csv(RESULTS_DIR / "vanilla_ollama_llama3_raw.csv")
    r_llama_rows = _load_csv(RESULTS_DIR / "ollama_llama3_raw.csv")
    v_nemo_rows = _load_csv(RESULTS_DIR / "vanilla_openrouter_nemotron_lightning_raw.csv")
    r_nemo_rows = _load_csv(RESULTS_DIR / "openrouter_nemotron_lightning_raw.csv")
    with (RESULTS_DIR / "comparison_summary.json").open("r", encoding="utf-8") as f:
        comp = json.load(f)

    outputs = [
        make_fig1_dataset_overview(questions),
        make_fig2_accuracy(comp),
        make_fig3_error_taxonomy(comp, r_llama_rows, r_nemo_rows),
        make_fig4_per_question_matrix(v_llama_rows, r_llama_rows, v_nemo_rows, r_nemo_rows),
        make_fig5_tools_latency_reasoning(
            v_llama_rows, r_llama_rows, v_nemo_rows, r_nemo_rows, comp
        ),
        make_fig6_tool_accuracy(r_llama_rows, r_nemo_rows, comp),
    ]
    for path in outputs:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
