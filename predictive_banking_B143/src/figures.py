"""Draw every figure from the committed JSON reports.

No number in any figure is typed by hand. If a figure disagrees with the
report, the report is wrong, not the figure.

    python -m src.figures
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.data import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"

# Validated categorical slots 1-3, light surface.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#d8d8d8"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def _tidy(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return ax


# A month with very few contacts gives a rate that swings on a handful of
# customers. Those points are drawn hollow so the line is not read as trend.
THIN_MONTH = 100


def fig_drift(experiments, path):
    """Volume and subscription rate by month. Two panels, never two y-axes."""
    rows = experiments["drift_series"]
    months = sorted({r["month"] for r in rows})
    idx = {m: i for i, m in enumerate(months)}
    colour = {"train": BLUE, "validation": ORANGE, "test": AQUA}

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)

    # Two partitions share the month they split on, so volume is stacked
    # rather than overdrawn.
    base = {m: 0 for m in months}
    for part in ("train", "validation", "test"):
        sub = [r for r in rows if r["partition"] == part]
        if not sub:
            continue
        xs = [idx[r["month"]] for r in sub]
        ys = [r["base_rate_pct"] / 100 for r in sub]
        top.plot(xs, ys, lw=2, color=colour[part], label=part, zorder=2)
        thick = [(x, y) for x, y, r in zip(xs, ys, sub, strict=True)
                 if r["rows"] >= THIN_MONTH]
        thin = [(x, y) for x, y, r in zip(xs, ys, sub, strict=True)
                if r["rows"] < THIN_MONTH]
        if thick:
            top.scatter([p[0] for p in thick], [p[1] for p in thick],
                        s=22, color=colour[part], zorder=3)
        if thin:
            top.scatter([p[0] for p in thin], [p[1] for p in thin],
                        s=26, facecolors="white", zorder=3,
                        edgecolors=colour[part], linewidths=1.4)

        bottom.bar(xs, [r["rows"] for r in sub], width=0.78,
                   bottom=[base[r["month"]] for r in sub],
                   color=colour[part], label=part)
        for r in sub:
            base[r["month"]] += r["rows"]

    _tidy(top).set_ylabel("subscription rate")
    top.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    top.set_title("Subscription rate by month "
                  f"(hollow: fewer than {THIN_MONTH} contacts that month)",
                  loc="left", color=TEXT)
    top.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.02))
    top.set_ylim(0, 0.72)

    _tidy(bottom).set_ylabel("customers contacted")
    bottom.set_title("Contact volume by month (stacked where a month is "
                     "split between partitions)", loc="left", color=TEXT)
    bottom.set_xticks(range(0, len(months), 3))
    bottom.set_xticklabels([months[i] for i in range(0, len(months), 3)],
                           rotation=45, ha="right")
    fig.savefig(path)
    plt.close(fig)


def fig_split_comparison(experiments, path):
    """Lift by model under each split design, against its own base rate."""
    rows = experiments["split_comparison"]
    models = ["heuristic_baseline", "logistic_regression", "random_forest"]
    labels = ["heuristic\nbaseline", "logistic\nregression", "random\nforest"]
    colour = {"random": ORANGE, "time": BLUE}

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    width = 0.36
    for k, split in enumerate(("random", "time")):
        vals = [next(r["lift"] for r in rows
                     if r["split"] == split and r["model"] == m) for m in models]
        base = next(r["base_rate_pct"] for r in rows if r["split"] == split)
        xs = [i + (k - 0.5) * width for i in range(len(models))]
        bars = ax.bar(xs, vals, width=width, color=colour[split],
                      label=f"{split} split (base rate {base}%)")
        ax.bar_label(bars, fmt="%.2fx", padding=2, fontsize=8, color=TEXT)

    ax.axhline(1.0, color=TEXT, lw=1, ls="--")
    ax.annotate("no better than guessing", xy=(0.99, 1.0),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=8,
                color=MUTED)
    _tidy(ax).set_xticks(range(len(models)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("PR-AUC as lift over base rate")
    ax.set_title("Under a time split, no fitted model beats the heuristic",
                 loc="left", color=TEXT)
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def fig_decile_gain(metrics, path):
    """Share of subscribers captured as more deciles are contacted."""
    rows = metrics["test"]["decile_gain"]
    xs = [r["decile"] for r in rows]
    ys = [r["pct_of_all_positives"] / 100 for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.plot(xs, ys, marker="o", ms=5, lw=2, color=BLUE,
            label="model ranking")
    ax.plot(xs, [d / 10 for d in xs], lw=1.5, ls="--", color=MUTED,
            label="contacting at random")
    for x, y in zip(xs[:3], ys[:3], strict=True):
        ax.annotate(f"{y:.0%}", (x, y), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=TEXT)
    _tidy(ax).set_xticks(xs)
    ax.set_xlabel("deciles contacted, highest scoring first")
    ax.set_ylabel("subscribers captured")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_title("Decile gain on the held-out test partition",
                 loc="left", color=TEXT)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_threshold_sweep(metrics, path):
    """Precision, recall and profit across the threshold. Separate panels."""
    rows = metrics["test"]["threshold_sweep"]
    applied = metrics["selection"]["threshold_applied"]
    f1_choice = metrics["selection"]["validation_f1_optimum_not_applied"]["threshold"]
    xs = [r["threshold"] for r in rows]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    left.plot(xs, [r["precision"] for r in rows], lw=2, color=BLUE,
              label="precision")
    left.plot(xs, [r["recall"] for r in rows], lw=2, color=ORANGE,
              label="recall")
    _tidy(left).set_xlabel("threshold")
    left.set_ylabel("score")
    left.legend(loc="center right")
    left.set_title("Precision and recall", loc="left", color=TEXT)

    right.plot(xs, [r["profit"] for r in rows], lw=2, color=AQUA)
    _tidy(right).set_xlabel("threshold")
    right.set_ylabel("campaign profit (currency units)")
    right.set_title("Profit under the stated economics", loc="left", color=TEXT)

    for ax in (left, right):
        ax.axvline(applied, color=TEXT, lw=1)
        ax.axvline(f1_choice, color=MUTED, lw=1, ls=":")
    left.annotate(f"applied {applied}", (applied, 0.02), xytext=(6, 0),
                  textcoords="offset points", fontsize=8, color=TEXT)
    left.annotate(f"validation F1 optimum {f1_choice}\n(not applied)",
                  (f1_choice, 0.75), xytext=(8, 0),
                  textcoords="offset points", fontsize=8, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def fig_slices(experiments, path):
    """Lift by occupation, with group sizes and the reporting floor shown."""
    rows = [r for r in experiments["slices"]["job"] if "lift" in r]
    rows = sorted(rows, key=lambda r: r["lift"])
    ys = range(len(rows))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.barh(list(ys), [r["lift"] for r in rows], height=0.7,
                   color=[BLUE if r["reportable"] else GRID for r in rows])
    ax.bar_label(bars, labels=[f"{r['lift']:.2f}x  n={r['rows']:,}"
                               for r in rows],
                 padding=3, fontsize=8, color=TEXT)
    ax.axvline(1.0, color=TEXT, lw=1, ls="--")
    _tidy(ax).set_yticks(list(ys))
    ax.set_yticklabels([r["group"] for r in rows])
    ax.set_xlabel("lift over that group's own base rate")
    ax.set_xlim(0, max(r["lift"] for r in rows) * 1.35)
    ax.set_title("Performance by occupation (grey: fewer than 50 rows, "
                 "no conclusion drawn)", loc="left", color=TEXT, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def main():
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    experiments = json.loads((REPORTS / "experiments.json").read_text())
    FIGURES.mkdir(parents=True, exist_ok=True)

    built = {
        "fig1_drift.png": lambda p: fig_drift(experiments, p),
        "fig2_split_comparison.png": lambda p: fig_split_comparison(experiments, p),
        "fig3_decile_gain.png": lambda p: fig_decile_gain(metrics, p),
        "fig4_threshold_sweep.png": lambda p: fig_threshold_sweep(metrics, p),
        "fig5_slices_by_job.png": lambda p: fig_slices(experiments, p),
    }
    written = []
    for name, draw in built.items():
        path = FIGURES / name
        draw(path)
        written.append(str(path.relative_to(PROJECT_ROOT)))
    return written


if __name__ == "__main__":
    for p in main():
        print("wrote", p)
