"""Figures of the paper, drawn only from the CSV files in results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TITLE = {"synthetic": "Synthetic", "jf17k": "JF17K", "hotpotqa": "HotpotQA"}
QUERIES = {"synthetic": 400, "jf17k": 1000, "hotpotqa": 1000}
STYLE = {"Exact": ("#222222", "s"), "MOEA-RedBlue": ("#C0392B", "o"), "MOEA-v1": ("#E08E45", "^"),
         "Count-Greedy": ("#2471A3", "D"), "Standard-NSGA-II": ("#6B6B6B", "v")}
LOCK_LABEL = {"Optimal-Lock": "Optimal lock", "MOEA-Blue": "Criticality (MOEA)", "Coverage-Lock": "Coverage",
              "Random-Active-Lock": "Random active", "Hub-Lock": "Hub"}        # names as in the paper
LOCKS = {"Optimal-Lock": ("#222222", "s"), "MOEA-Blue": ("#C0392B", "o"), "Coverage-Lock": ("#2471A3", "D"),
         "Random-Active-Lock": ("#E08E45", "^"), "Hub-Lock": ("#6B6B6B", "v")}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})


def fronts(out: Path):
    df = pd.read_csv(out / "red_fronts.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), layout="constrained")
    for ax, d in zip(axes, TITLE):
        for m, (c, mk) in STYLE.items():
            x = df[(df.dataset == d) & (df.method == m) & (df.seed == 1) & (df.f1_count > 0)].sort_values("f2")
            ax.plot(x.f2, 100 * x.f1_count / QUERIES[d], color=c, marker=mk, ms=6 if m == "Exact" else 3, lw=0.9,
                    mfc="none" if m == "Exact" else c, drawstyle="steps-post", label=m, zorder=5 if m == "Exact" else 3)
        ax.set(title=TITLE[d], xlabel="Stealth cost $f_2$")
        ax.set_ylim(0)
        ax.margins(x=0.05)
    axes[0].set_ylabel("Disrupted queries (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.savefig(out / "fig_fronts.pdf")
    plt.close(fig)


def quality(out: Path):
    df = pd.read_csv(out / "red_runs.csv")
    names = ["MOEA-RedBlue", "MOEA+Greedy", "MOEA-v1", "MOEA-v1-top", "Count-Greedy", "Ratio-Greedy", "Both-Greedy", "Completion-Greedy", "Standard-NSGA-II", "Random-Attack"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True, layout="constrained")
    for ax, d in zip(axes, TITLE):
        for i, m in enumerate(names):
            v = np.sort(100 * df[(df.dataset == d) & (df.method == m)].hv_ratio.to_numpy())
            ax.plot(v, i + np.linspace(-0.25, 0.25, len(v)), "o", ms=2.2, color="#9A9A9A", zorder=2)
            ax.plot([np.median(v)] * 2, [i - 0.36, i + 0.36], color="#C0392B" if i == 0 else "#222222", lw=2, zorder=3)
        ax.axvline(100, color="#222222", lw=0.8, ls=":")
        ax.set(title=TITLE[d], xlabel="Hypervolume, % of exact optimum", xlim=(-4, 104))
        ax.grid(axis="x", lw=0.4, color="#DDDDDD")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.savefig(out / "fig_quality.pdf")
    plt.close(fig)


def defence_means(out: Path) -> pd.DataFrame:
    """blue_summary.csv, with the locks that depend on chance or ties averaged over all their draws."""
    df = pd.read_csv(out / "blue_summary.csv").set_index(["dataset", "budget", "strategy"])
    drawn = pd.read_csv(out / "blue_random.csv").groupby(["dataset", "budget", "strategy"]).residual_exact.mean()
    drawn = drawn[drawn.index.isin(df.index)]           # the random-tie variant of coverage has no row there
    df["residual_exact"] = df.residual_exact.astype(float)      # whole numbers are read as integers
    df.loc[drawn.index, "residual_exact"] = drawn
    if (out / "blue_decomposed.csv").exists():          # exact solutions replace the intervals of the general search
        x = pd.read_csv(out / "blue_decomposed.csv").groupby(["dataset", "budget"])[["lower", "upper"]].mean()
        for (dataset, budget), r in x.iterrows():
            if (dataset, budget, "Optimal-Lock") in df.index:
                key = (dataset, budget, "Optimal-Lock")
                df.loc[key, ["residual_exact", "optimal_upper_bound", "optimal_lower_bound"]] = r.upper, r.upper, r.lower
    return df.reset_index()


def defence(out: Path):
    df = defence_means(out)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), layout="constrained")
    for ax, d in zip(axes, TITLE):
        x = df[df.dataset == d]
        budgets = sorted(x.budget.unique())
        n = QUERIES[d] / 100
        for j, (m, (c, mk)) in enumerate(LOCKS.items()):
            y = x[x.strategy == m].sort_values("budget")
            pos = np.arange(len(budgets)) + (j - 2) * 0.09
            ax.plot(pos, y.residual_exact / n, color=c, marker=mk, ms=4, lw=0.9, label=LOCK_LABEL[m],
                    mfc="none" if m == "Optimal-Lock" else c)
            if m == "Optimal-Lock":
                done = (y.optimal_lower_bound == y.residual_exact).to_numpy()
                ax.plot(pos[done], y.residual_exact[done] / n, color=c, marker=mk, ms=4, ls="none", zorder=5)
                if not done.all():
                    ax.vlines(pos, y.optimal_lower_bound / n, y.residual_exact / n, color=c, lw=2.5, alpha=0.35,
                              label="Gap to proven bound")
        ax.axhline(x.base.mean() / n, color="#222222", lw=0.8, ls=":", label="No defense")
        ax.set(title=TITLE[d], xlabel="Locked facts $B$", xticks=range(len(budgets)), xticklabels=budgets)
        ax.set_ylim(0, x.base.mean() / n * 1.08)
    axes[0].set_ylabel("Disrupted queries under\noptimal attack (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=4)
    fig.savefig(out / "fig_defence.pdf")
    plt.close(fig)


def problems(out: Path) -> list[str]:
    """What keeps the figures and tables from being drawn: files that are absent, incomplete or do not fit together."""
    names = ("red_runs", "red_fronts", "red_summary", "blue_summary", "blue_random")
    found = [f"{n}.csv is missing or lacks a dataset" for n in names
             if not (out / f"{n}.csv").exists() or not set(TITLE) <= set(pd.read_csv(out / f"{n}.csv").dataset)]
    if not found:                                       # defence_means combines these two files
        fixed = pd.read_csv(out / "blue_summary.csv").groupby("dataset").workloads
        drawn = pd.read_csv(out / "blue_random.csv").groupby(["dataset", "budget", "strategy"]).seed.nunique().groupby("dataset")
        found = [f"blue_summary.csv and blue_random.csv cover different numbers of {d} workloads "
                 "(run --part blue and --part blue-random with the same --blue-seeds)"
                 for d in TITLE if {*fixed.unique()[d]} != {*drawn.unique()[d]}]
        if (out / "blue_decomposed.csv").exists():
            exact = pd.read_csv(out / "blue_decomposed.csv").groupby(["dataset", "budget"]).seed.nunique()
            found += [f"blue_decomposed.csv and blue_summary.csv cover different numbers of {d} workloads"
                      for (d, _), n in exact.items() if {n} != {*fixed.unique()[d]}]
    return found


def draw_all(out: Path):
    if found := problems(out):
        print("No figures drawn: " + "; ".join(found))
        return
    fronts(out)
    quality(out)
    defence(out)
