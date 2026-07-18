#!/usr/bin/env python3

import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

ROOT = Path("/home/tahiti/RIFT")
DATA = ROOT / "outputs" / "final_analysis"
OUT = ROOT / "PLOTS_WOW"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Global article style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 25,
    "axes.labelsize": 21,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 15,
    "legend.title_fontsize": 16,
    "figure.titlesize": 26,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 350,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DEFAULT_COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

MODEL_DISPLAY = {
    "qwen3_8b": "Qwen3-8B",
    "mistral_7b": "Mistral-7B",
}

DATASET_DISPLAY = {
    "HaluEval": "HaluEval",
    "RAGTruth": "RAGTruth",
    "SelfCheckGPT_WikiBio": "WikiBio",
}

LABEL_DISPLAY = {
    0: "Non-hallucinated",
    1: "Hallucinated",
}

RNG = np.random.default_rng(20260718)


# ============================================================
# Utilities
# ============================================================

def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        print(f"[MISSING] {path}")
        return []

    rows = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except Exception as exc:
                print(f"[BAD JSON] {path.name}:{line_number}: {exc}")

    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    pd.DataFrame(rows).to_csv(path, index=False)


def tokens(text) -> list[str]:
    return re.findall(
        r"\b\w+\b",
        str(text or "").lower(),
        flags=re.UNICODE,
    )


def word_count(text) -> int:
    return len(tokens(text))


def normalized_edit(text_a, text_b) -> float:
    """
    Word-level normalized edit proxy:
    0 = identical, 1 = maximally different.
    """
    a = tokens(text_a)
    b = tokens(text_b)

    if not a and not b:
        return 0.0

    if not a or not b:
        return 1.0

    similarity = SequenceMatcher(
        None,
        a,
        b,
        autojunk=False,
    ).ratio()

    return float(1.0 - similarity)


def lexical_jaccard(text_a, text_b) -> float:
    a = set(tokens(text_a))
    b = set(tokens(text_b))

    if not a and not b:
        return 1.0

    union = a | b

    if not union:
        return 0.0

    return len(a & b) / len(union)


def bootstrap_interval(
    values,
    statistic=np.median,
    repetitions=1000,
):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return np.nan, np.nan, np.nan

    estimate = float(statistic(arr))

    if arr.size == 1:
        return estimate, estimate, estimate

    boot = np.empty(repetitions, dtype=float)

    for i in range(repetitions):
        sample = RNG.choice(
            arr,
            size=arr.size,
            replace=True,
        )
        boot[i] = statistic(sample)

    low, high = np.percentile(
        boot,
        [2.5, 97.5],
    )

    return estimate, float(low), float(high)


def prepare_axis(ax):
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=1.1,
        alpha=0.50,
    )
    ax.set_axisbelow(True)


def save_figure(fig, stem: str):
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"

    fig.savefig(
        png,
        dpi=350,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        pad_inches=0.08,
    )

    plt.close(fig)

    print(f"[SAVED] {png.name}")
    print(f"[SAVED] {pdf.name}")


def annotate_bars(ax, bars, fontsize=15):
    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{int(round(height))}",
            (
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )


def model_name(value):
    return MODEL_DISPLAY.get(value, value)


def clean_label(value):
    try:
        return int(value)
    except Exception:
        return value


# ============================================================
# Load datasets
# ============================================================

one_round = {
    model: read_jsonl(
        DATA / f"{model}_main_one_round.jsonl"
    )
    for model in MODEL_DISPLAY
}

clean_two_round = {
    model: read_jsonl(
        DATA / f"{model}_main_two_round_strict.jsonl"
    )
    for model in MODEL_DISPLAY
}

complete_main = {
    model: read_jsonl(
        DATA / f"{model}_main_two_round_complete.jsonl"
    )
    for model in MODEL_DISPLAY
}

common_main = read_jsonl(
    DATA / "common_main_two_round_complete.jsonl"
)

stochastic = {
    model: read_jsonl(
        DATA / f"{model}_stochastic.jsonl"
    )
    for model in MODEL_DISPLAY
}

no_critique = {
    model: read_jsonl(
        DATA / f"{model}_no_critique.jsonl"
    )
    for model in MODEL_DISPLAY
}

alternative = {
    model: read_jsonl(
        DATA /
        f"{model}_alternative_two_round_complete.jsonl"
    )
    for model in MODEL_DISPLAY
}

third_round = {
    model: read_jsonl(
        DATA / f"{model}_third_round_complete.jsonl"
    )
    for model in MODEL_DISPLAY
}


# ============================================================
# Per-example main trajectory metrics
# ============================================================

main_metric_rows = []

for model, rows in complete_main.items():
    for row in rows:
        y0 = row.get("y0", "")
        y1 = row.get("y1", "")
        y2 = row.get("y2", "")

        d01 = normalized_edit(y0, y1)
        d12 = normalized_edit(y1, y2)
        d02 = normalized_edit(y0, y2)

        path_length = d01 + d12

        main_metric_rows.append({
            "model_key": model,
            "model": model_name(model),
            "example_id": row.get("example_id"),
            "dataset": DATASET_DISPLAY.get(
                row.get("dataset"),
                row.get("dataset"),
            ),
            "task": row.get("task"),
            "split": row.get("split"),
            "label": clean_label(
                row.get("label_hallucination")
            ),
            "y0_words": word_count(y0),
            "y1_words": word_count(y1),
            "y2_words": word_count(y2),
            "d01": d01,
            "d12": d12,
            "d02": d02,
            "trajectory_length": path_length,
            "endpoint_path_ratio": (
                d02 / path_length
                if path_length > 1e-12
                else 0.0
            ),
            "stabilization_ratio": (
                d12 / d01
                if d01 > 1e-12
                else np.nan
            ),
            "jaccard_01": lexical_jaccard(y0, y1),
            "jaccard_12": lexical_jaccard(y1, y2),
            "jaccard_02": lexical_jaccard(y0, y2),
        })

main_df = pd.DataFrame(main_metric_rows)

main_df.to_csv(
    TABLE_DIR / "main_complete_trajectory_metrics.csv",
    index=False,
)


# ============================================================
# Common-set metrics
# ============================================================

common_metric_rows = []

for row in common_main:
    model = row.get("model_key")
    y0 = row.get("y0", "")
    y1 = row.get("y1", "")
    y2 = row.get("y2", "")

    d01 = normalized_edit(y0, y1)
    d12 = normalized_edit(y1, y2)
    d02 = normalized_edit(y0, y2)

    common_metric_rows.append({
        "model_key": model,
        "model": model_name(model),
        "example_id": row.get("example_id"),
        "dataset": DATASET_DISPLAY.get(
            row.get("dataset"),
            row.get("dataset"),
        ),
        "label": clean_label(
            row.get("label_hallucination")
        ),
        "d01": d01,
        "d12": d12,
        "d02": d02,
        "trajectory_length": d01 + d12,
        "endpoint_path_ratio": (
            d02 / (d01 + d12)
            if d01 + d12 > 1e-12
            else 0.0
        ),
    })

common_df = pd.DataFrame(common_metric_rows)

common_df.to_csv(
    TABLE_DIR / "common_complete_trajectory_metrics.csv",
    index=False,
)


# ============================================================
# Figure 1: Data retention funnel
# ============================================================

planned = 2238

stages = [
    "Planned",
    "Usable\nround 1",
    "Clean\n2-round",
    "Complete\n2-round",
]

coverage_values = {}

for model in MODEL_DISPLAY:
    coverage_values[model] = [
        planned,
        len(one_round[model]),
        len(clean_two_round[model]),
        len(complete_main[model]),
    ]

fig, ax = plt.subplots(figsize=(12.0, 7.4))

x = np.arange(len(stages))
width = 0.35

bars_all = []

for i, model in enumerate(MODEL_DISPLAY):
    offset = (i - 0.5) * width

    bars = ax.bar(
        x + offset,
        coverage_values[model],
        width=width,
        label=model_name(model),
        linewidth=1.4,
        edgecolor="black",
        alpha=0.90,
        hatch="" if i == 0 else "//",
    )

    bars_all.extend(bars)
    annotate_bars(ax, bars)

ax.axhline(
    planned,
    linestyle="--",
    linewidth=1.4,
    alpha=0.60,
)

ax.text(
    len(stages) - 0.55,
    planned + 45,
    "Planned corpus",
    ha="right",
    va="bottom",
    fontsize=15,
)

ax.set_xticks(x)
ax.set_xticklabels(stages)
ax.set_ylabel("Number of examples")
ax.set_title("Retention of usable revision trajectories")
ax.set_ylim(0, planned * 1.16)
ax.legend(
    frameon=False,
    loc="upper right",
)
prepare_axis(ax)

ax.text(
    0.02,
    0.04,
    "Common complete intersection: 827 examples per model",
    transform=ax.transAxes,
    fontsize=16,
    fontweight="bold",
)

save_figure(fig, "01_data_retention_funnel")


# ============================================================
# Figure 2: Dataset composition
# ============================================================

composition = (
    main_df.groupby(["model", "dataset"])
    .size()
    .unstack(fill_value=0)
)

composition_pct = composition.div(
    composition.sum(axis=1),
    axis=0,
) * 100

fig, ax = plt.subplots(figsize=(10.5, 7.2))

bottom = np.zeros(len(composition_pct))

for i, dataset in enumerate(composition_pct.columns):
    values = composition_pct[dataset].to_numpy()

    bars = ax.bar(
        composition_pct.index,
        values,
        bottom=bottom,
        label=dataset,
        edgecolor="black",
        linewidth=1.2,
        alpha=0.90,
        hatch=["", "//", ".."][i % 3],
    )

    for j, bar in enumerate(bars):
        if values[j] >= 8:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bottom[j] + values[j] / 2,
                f"{values[j]:.1f}%",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
            )

    bottom += values

ax.set_ylabel("Share of complete trajectories (%)")
ax.set_title("Dataset composition of complete trajectories")
ax.set_ylim(0, 100)
ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
)
prepare_axis(ax)

save_figure(fig, "02_dataset_composition_complete")


# ============================================================
# Figure 3: Label balance
# ============================================================

label_counts = (
    main_df.groupby(["model", "label"])
    .size()
    .unstack(fill_value=0)
)

fig, ax = plt.subplots(figsize=(10.5, 7.2))

x = np.arange(len(label_counts.index))
width = 0.34

for i, label in enumerate([0, 1]):
    values = (
        label_counts[label].to_numpy()
        if label in label_counts.columns
        else np.zeros(len(label_counts))
    )

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width=width,
        label=LABEL_DISPLAY[label],
        edgecolor="black",
        linewidth=1.3,
        alpha=0.90,
        hatch="" if label == 0 else "//",
    )

    annotate_bars(ax, bars)

ax.set_xticks(x)
ax.set_xticklabels(label_counts.index)
ax.set_ylabel("Number of complete trajectories")
ax.set_title("Class balance after strict filtering")
ax.legend(frameon=False)
prepare_axis(ax)

save_figure(fig, "03_label_balance_complete")


# ============================================================
# Figure 4: Response length trajectory
# ============================================================

fig, ax = plt.subplots(figsize=(11.0, 7.5))

steps = ["Original", "Revision 1", "Revision 2"]
fields = ["y0_words", "y1_words", "y2_words"]
x = np.arange(len(steps))

summary_rows = []

for model_index, model in enumerate(MODEL_DISPLAY.values()):
    subset = main_df[main_df["model"] == model]

    medians = []
    low_errors = []
    high_errors = []

    for field in fields:
        values = subset[field].to_numpy(dtype=float)
        median = float(np.median(values))
        q1, q3 = np.percentile(values, [25, 75])

        medians.append(median)
        low_errors.append(median - q1)
        high_errors.append(q3 - median)

        summary_rows.append({
            "figure": "response_length",
            "model": model,
            "step": field,
            "n": len(values),
            "median": median,
            "q1": q1,
            "q3": q3,
        })

    ax.errorbar(
        x,
        medians,
        yerr=np.asarray([low_errors, high_errors]),
        marker="o" if model_index == 0 else "s",
        markersize=10,
        linewidth=3.0,
        capsize=7,
        capthick=2,
        label=model,
    )

    for xi, yi in zip(x, medians):
        ax.annotate(
            f"{yi:.1f}",
            (xi, yi),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=15,
            fontweight="bold",
        )

ax.set_xticks(x)
ax.set_xticklabels(steps)
ax.set_ylabel("Response length (words)")
ax.set_title("Responses become shorter across revision rounds")
ax.legend(frameon=False)
prepare_axis(ax)

save_figure(fig, "04_response_length_trajectory")


# ============================================================
# Figure 5: Revision magnitude by label on common set
# ============================================================

fig, ax = plt.subplots(figsize=(12.5, 7.8))

metric_names = {
    "d01": r"Original $\rightarrow$ Revision 1",
    "d12": r"Revision 1 $\rightarrow$ Revision 2",
    "d02": r"Original $\rightarrow$ Revision 2",
}

metrics = list(metric_names)
x = np.arange(len(metrics))

group_specs = [
    ("Qwen3-8B", 0, "o", "-"),
    ("Qwen3-8B", 1, "^", "--"),
    ("Mistral-7B", 0, "s", "-"),
    ("Mistral-7B", 1, "D", "--"),
]

offsets = [-0.18, -0.06, 0.06, 0.18]

for group_index, (model, label, marker, linestyle) in enumerate(group_specs):
    subset = common_df[
        (common_df["model"] == model)
        & (common_df["label"] == label)
    ]

    estimates = []
    low = []
    high = []

    for metric in metrics:
        estimate, ci_low, ci_high = bootstrap_interval(
            subset[metric].to_numpy(),
            statistic=np.median,
        )

        estimates.append(estimate)
        low.append(estimate - ci_low)
        high.append(ci_high - estimate)

        summary_rows.append({
            "figure": "revision_shift_common",
            "model": model,
            "label": label,
            "metric": metric,
            "n": len(subset),
            "median": estimate,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
        })

    xpos = x + offsets[group_index]

    ax.errorbar(
        xpos,
        estimates,
        yerr=np.asarray([low, high]),
        marker=marker,
        markersize=9,
        linewidth=2.5,
        linestyle=linestyle,
        capsize=6,
        capthick=1.8,
        label=f"{model}, {LABEL_DISPLAY[label]}",
    )

ax.set_xticks(x)
ax.set_xticklabels(
    [metric_names[m] for m in metrics]
)
ax.set_ylabel("Normalized word-level edit distance")
ax.set_title("Revision magnitude on the common complete subset")
ax.set_ylim(bottom=0)
ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=2,
)
prepare_axis(ax)

save_figure(fig, "05_revision_magnitude_by_label")


# ============================================================
# Figures 6-7: Revision trajectory scatter for each model
# ============================================================

for figure_number, model in enumerate(
    ["Qwen3-8B", "Mistral-7B"],
    start=6,
):
    fig, ax = plt.subplots(figsize=(8.8, 8.0))

    subset_model = common_df[
        common_df["model"] == model
    ]

    for label, marker in [(0, "o"), (1, "^")]:
        subset = subset_model[
            subset_model["label"] == label
        ]

        ax.scatter(
            subset["d01"],
            subset["d12"],
            s=58,
            marker=marker,
            alpha=0.56,
            linewidths=0.35,
            edgecolors="black",
            label=(
                f"{LABEL_DISPLAY[label]} "
                f"(n={len(subset)})"
            ),
        )

    limit = max(
        float(subset_model["d01"].max()),
        float(subset_model["d12"].max()),
        0.05,
    )

    ax.plot(
        [0, limit],
        [0, limit],
        linestyle="--",
        linewidth=1.8,
        alpha=0.65,
        label=r"$d_{01}=d_{12}$",
    )

    correlation = np.corrcoef(
        subset_model["d01"],
        subset_model["d12"],
    )[0, 1]

    ax.text(
        0.04,
        0.96,
        f"Pearson r = {correlation:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=17,
        fontweight="bold",
    )

    ax.set_xlabel(
        r"First-round shift $d(y_0,y_1)$"
    )
    ax.set_ylabel(
        r"Second-round shift $d(y_1,y_2)$"
    )
    ax.set_title(f"Revision trajectory geometry — {model}")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    prepare_axis(ax)

    stem_model = (
        "qwen3_8b"
        if model == "Qwen3-8B"
        else "mistral_7b"
    )

    save_figure(
        fig,
        f"{figure_number:02d}_{stem_model}_trajectory_scatter",
    )


# ============================================================
# Figure 8: Stochastic diversity
# ============================================================

stochastic_rows = []

for model, rows in stochastic.items():
    groups = {}

    for row in rows:
        example_id = row.get("example_id")
        groups.setdefault(example_id, []).append(row)

    for example_id, group in groups.items():
        texts = [
            row.get("sample_text", "")
            for row in sorted(
                group,
                key=lambda x: x.get("sample_index", 0),
            )
        ]

        if len(texts) != 3:
            continue

        pairwise = [
            normalized_edit(texts[0], texts[1]),
            normalized_edit(texts[0], texts[2]),
            normalized_edit(texts[1], texts[2]),
        ]

        first = group[0]

        stochastic_rows.append({
            "model": model_name(model),
            "model_key": model,
            "example_id": example_id,
            "dataset": first.get("dataset"),
            "label": clean_label(
                first.get("label_hallucination")
            ),
            "mean_pairwise_edit": float(
                np.mean(pairwise)
            ),
            "max_pairwise_edit": float(
                np.max(pairwise)
            ),
        })

stochastic_df = pd.DataFrame(stochastic_rows)

stochastic_df.to_csv(
    TABLE_DIR / "stochastic_diversity_metrics.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(10.8, 7.4))

groups = [
    ("Qwen3-8B", 0),
    ("Qwen3-8B", 1),
    ("Mistral-7B", 0),
    ("Mistral-7B", 1),
]

x = np.arange(len(groups))
estimates = []
lower = []
upper = []
labels = []

for model, label in groups:
    values = stochastic_df[
        (stochastic_df["model"] == model)
        & (stochastic_df["label"] == label)
    ]["mean_pairwise_edit"].to_numpy()

    estimate, low, high = bootstrap_interval(
        values,
        statistic=np.median,
    )

    estimates.append(estimate)
    lower.append(estimate - low)
    upper.append(high - estimate)
    labels.append(
        f"{model}\n{LABEL_DISPLAY[label]}"
    )

    summary_rows.append({
        "figure": "stochastic_diversity",
        "model": model,
        "label": label,
        "n": len(values),
        "median": estimate,
        "ci95_low": low,
        "ci95_high": high,
    })

ax.errorbar(
    x,
    estimates,
    yerr=np.asarray([lower, upper]),
    fmt="o",
    markersize=11,
    linewidth=0,
    elinewidth=2.8,
    capsize=8,
    capthick=2,
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Median pairwise sample distance")
ax.set_title("Stochastic self-consistency diversity")
ax.set_ylim(bottom=0)
prepare_axis(ax)

save_figure(fig, "08_stochastic_diversity")


# ============================================================
# Figure 9: No-critique ablation
# ============================================================

no_critique_rows = []

for model, rows in no_critique.items():
    main_lookup = {
        row["example_id"]: row
        for row in one_round[model]
    }

    for row in rows:
        example_id = row.get("example_id")
        main_row = main_lookup.get(example_id)

        if main_row is None:
            continue

        y0 = row.get("y0", "")
        rewrite = row.get("rewrite", "")
        critique_revision = main_row.get("y1", "")

        direct_shift = normalized_edit(y0, rewrite)
        critique_shift = normalized_edit(
            y0,
            critique_revision,
        )

        no_critique_rows.append({
            "model": model_name(model),
            "model_key": model,
            "example_id": example_id,
            "dataset": row.get("dataset"),
            "label": clean_label(
                row.get("label_hallucination")
            ),
            "direct_rewrite_shift": direct_shift,
            "critique_revision_shift": critique_shift,
            "delta_direct_minus_critique": (
                direct_shift - critique_shift
            ),
        })

no_critique_df = pd.DataFrame(no_critique_rows)

no_critique_df.to_csv(
    TABLE_DIR / "no_critique_ablation_metrics.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(10.8, 7.4))

x = np.arange(len(groups))
estimates = []
lower = []
upper = []

for model, label in groups:
    values = no_critique_df[
        (no_critique_df["model"] == model)
        & (no_critique_df["label"] == label)
    ]["delta_direct_minus_critique"].to_numpy()

    estimate, low, high = bootstrap_interval(
        values,
        statistic=np.median,
    )

    estimates.append(estimate)
    lower.append(estimate - low)
    upper.append(high - estimate)

    summary_rows.append({
        "figure": "no_critique_ablation",
        "model": model,
        "label": label,
        "n": len(values),
        "median_delta": estimate,
        "ci95_low": low,
        "ci95_high": high,
    })

ax.axhline(
    0,
    linestyle="--",
    linewidth=1.8,
    alpha=0.70,
)

ax.errorbar(
    x,
    estimates,
    yerr=np.asarray([lower, upper]),
    fmt="o",
    markersize=11,
    linewidth=0,
    elinewidth=2.8,
    capsize=8,
    capthick=2,
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel(
    "Direct-rewrite shift − critique-guided shift"
)
ax.set_title("Effect of removing the critique stage")
prepare_axis(ax)

ax.text(
    0.02,
    0.04,
    "Positive values: direct rewriting changes the answer more",
    transform=ax.transAxes,
    fontsize=15,
)

save_figure(fig, "09_no_critique_ablation")


# ============================================================
# Figure 10: Alternative prompt sensitivity
# ============================================================

alternative_rows = []

for model, rows in alternative.items():
    main_lookup = {
        row["example_id"]: row
        for row in complete_main[model]
    }

    for row in rows:
        example_id = row.get("example_id")
        main_row = main_lookup.get(example_id)

        if main_row is None:
            continue

        main_d02 = normalized_edit(
            main_row.get("y0", ""),
            main_row.get("y2", ""),
        )

        alt_d02 = normalized_edit(
            row.get("y0", ""),
            row.get("y2", ""),
        )

        alternative_rows.append({
            "model": model_name(model),
            "model_key": model,
            "example_id": example_id,
            "dataset": row.get("dataset"),
            "label": clean_label(
                row.get("label_hallucination")
            ),
            "main_d02": main_d02,
            "alternative_d02": alt_d02,
            "delta_alternative_minus_main": (
                alt_d02 - main_d02
            ),
        })

alternative_df = pd.DataFrame(alternative_rows)

alternative_df.to_csv(
    TABLE_DIR / "alternative_prompt_metrics.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(10.8, 7.4))

x = np.arange(len(groups))
estimates = []
lower = []
upper = []

for model, label in groups:
    values = alternative_df[
        (alternative_df["model"] == model)
        & (alternative_df["label"] == label)
    ]["delta_alternative_minus_main"].to_numpy()

    estimate, low, high = bootstrap_interval(
        values,
        statistic=np.median,
    )

    estimates.append(estimate)
    lower.append(estimate - low)
    upper.append(high - estimate)

    summary_rows.append({
        "figure": "alternative_prompt",
        "model": model,
        "label": label,
        "n": len(values),
        "median_delta": estimate,
        "ci95_low": low,
        "ci95_high": high,
    })

ax.axhline(
    0,
    linestyle="--",
    linewidth=1.8,
    alpha=0.70,
)

ax.errorbar(
    x,
    estimates,
    yerr=np.asarray([lower, upper]),
    fmt="o",
    markersize=11,
    linewidth=0,
    elinewidth=2.8,
    capsize=8,
    capthick=2,
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel(
    r"Alternative $d(y_0,y_2)$ − main $d(y_0,y_2)$"
)
ax.set_title("Sensitivity to the critique prompt")
prepare_axis(ax)

save_figure(fig, "10_alternative_prompt_sensitivity")


# ============================================================
# Figure 11: Third-round stabilization
# ============================================================

third_metric_rows = []

for model, rows in third_round.items():
    main_lookup = {
        row["example_id"]: row
        for row in complete_main[model]
    }

    for row in rows:
        example_id = row.get("example_id")
        main_row = main_lookup.get(example_id)

        if main_row is None:
            continue

        y0 = main_row.get("y0", "")
        y1 = main_row.get("y1", "")
        y2 = main_row.get("y2", "")
        y3 = row.get("y3", "")

        third_metric_rows.append({
            "model": model_name(model),
            "model_key": model,
            "example_id": example_id,
            "dataset": row.get("dataset"),
            "label": clean_label(
                row.get("label_hallucination")
            ),
            "d01": normalized_edit(y0, y1),
            "d12": normalized_edit(y1, y2),
            "d23": normalized_edit(y2, y3),
        })

third_df = pd.DataFrame(third_metric_rows)

third_df.to_csv(
    TABLE_DIR / "third_round_stabilization_metrics.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(11.0, 7.5))

step_metrics = [
    ("d01", r"$d(y_0,y_1)$"),
    ("d12", r"$d(y_1,y_2)$"),
    ("d23", r"$d(y_2,y_3)$"),
]

x = np.arange(len(step_metrics))

for model_index, model in enumerate(
    ["Qwen3-8B", "Mistral-7B"]
):
    subset = third_df[
        third_df["model"] == model
    ]

    estimates = []
    lower = []
    upper = []

    for metric, _ in step_metrics:
        estimate, low, high = bootstrap_interval(
            subset[metric].to_numpy(),
            statistic=np.median,
        )

        estimates.append(estimate)
        lower.append(estimate - low)
        upper.append(high - estimate)

        summary_rows.append({
            "figure": "third_round_stabilization",
            "model": model,
            "metric": metric,
            "n": len(subset),
            "median": estimate,
            "ci95_low": low,
            "ci95_high": high,
        })

    offset = -0.06 if model_index == 0 else 0.06

    ax.errorbar(
        x + offset,
        estimates,
        yerr=np.asarray([lower, upper]),
        marker="o" if model_index == 0 else "s",
        markersize=10,
        linewidth=3,
        capsize=7,
        capthick=2,
        label=model,
    )

ax.set_xticks(x)
ax.set_xticklabels(
    [label for _, label in step_metrics]
)
ax.set_ylabel("Normalized word-level edit distance")
ax.set_title("Revision stabilization through a third round")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
prepare_axis(ax)

save_figure(fig, "11_third_round_stabilization")


# ============================================================
# Figure 12: Endpoint-path efficiency
# ============================================================

fig, ax = plt.subplots(figsize=(10.8, 7.4))

x = np.arange(len(groups))
estimates = []
lower = []
upper = []

for model, label in groups:
    values = common_df[
        (common_df["model"] == model)
        & (common_df["label"] == label)
    ]["endpoint_path_ratio"].to_numpy()

    estimate, low, high = bootstrap_interval(
        values,
        statistic=np.median,
    )

    estimates.append(estimate)
    lower.append(estimate - low)
    upper.append(high - estimate)

    summary_rows.append({
        "figure": "endpoint_path_efficiency",
        "model": model,
        "label": label,
        "n": len(values),
        "median": estimate,
        "ci95_low": low,
        "ci95_high": high,
    })

ax.errorbar(
    x,
    estimates,
    yerr=np.asarray([lower, upper]),
    fmt="o",
    markersize=11,
    linewidth=0,
    elinewidth=2.8,
    capsize=8,
    capthick=2,
)

ax.axhline(
    1,
    linestyle="--",
    linewidth=1.6,
    alpha=0.55,
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel(
    r"Endpoint distance / trajectory length"
)
ax.set_title("Efficiency of the revision trajectory")
ax.set_ylim(bottom=0)
prepare_axis(ax)

ax.text(
    0.02,
    0.04,
    "Lower values indicate more curved or reversing trajectories",
    transform=ax.transAxes,
    fontsize=15,
)

save_figure(fig, "12_endpoint_path_efficiency")


# ============================================================
# Save summary tables and manifest
# ============================================================

coverage_rows = []

for model in MODEL_DISPLAY:
    coverage_rows.append({
        "model": model_name(model),
        "planned": planned,
        "usable_round_1": len(one_round[model]),
        "clean_two_round": len(clean_two_round[model]),
        "complete_two_round": len(complete_main[model]),
        "complete_retention_rate": (
            len(complete_main[model]) / planned
        ),
    })

write_csv(
    TABLE_DIR / "coverage_summary.csv",
    coverage_rows,
)

write_csv(
    TABLE_DIR / "figure_statistics_summary.csv",
    summary_rows,
)

manifest_lines = [
    "RIFT PLOTS_WOW",
    "",
    "Figures:",
]

for path in sorted(FIG_DIR.glob("*.pdf")):
    manifest_lines.append(f"- {path.name}")

manifest_lines.extend([
    "",
    "Tables:",
])

for path in sorted(TABLE_DIR.glob("*.csv")):
    manifest_lines.append(f"- {path.name}")

manifest_lines.extend([
    "",
    "Core counts:",
    f"- Qwen complete two-round: {len(complete_main['qwen3_8b'])}",
    f"- Mistral complete two-round: {len(complete_main['mistral_7b'])}",
    f"- Common complete examples: {len(common_main) // 2}",
    f"- Qwen stochastic groups: {len(stochastic['qwen3_8b']) // 3}",
    f"- Mistral stochastic groups: {len(stochastic['mistral_7b']) // 3}",
    f"- Qwen third-round complete: {len(third_round['qwen3_8b'])}",
    f"- Mistral third-round complete: {len(third_round['mistral_7b'])}",
])

(OUT / "FIGURE_MANIFEST.txt").write_text(
    "\n".join(manifest_lines) + "\n",
    encoding="utf-8",
)

print()
print("=" * 80)
print("PLOTS_WOW COMPLETE")
print("=" * 80)
print("Figures:", FIG_DIR)
print("Tables: ", TABLE_DIR)
print("Manifest:", OUT / "FIGURE_MANIFEST.txt")
