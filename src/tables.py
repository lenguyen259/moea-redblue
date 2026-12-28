#!/usr/bin/env python3
"""Write the LaTeX tables and number macros of paper/main.tex from the CSV files in results/."""
from pathlib import Path

import pandas as pd

from figures import defence_means, problems

ROOT = Path(__file__).resolve().parent.parent
R, OUT = ROOT / "results", ROOT / "paper" / "generated"
NAMES = {"synthetic": "Synthetic", "jf17k": "JF17K", "hotpotqa": "HotpotQA"}


def table(name: str, header: list[str], rows: list[list[str]], align: str, top: str = ""):
    body = " \\\\\n".join(" & ".join(r) if isinstance(r, list) else r for r in rows)
    (OUT / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{top}{' & '.join(header)} \\\\\n\\midrule\n"
                                     f"{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n")


def main():
    found = problems(R) + [f"{n}.csv is missing" for n in ("datasets", "sensitivity", "retriever", "retriever_aware") if not (R / f"{n}.csv").exists()]
    if found:
        raise SystemExit("No tables written: " + "; ".join(found))
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}

    d = pd.read_csv(R / "datasets.csv").set_index("dataset")
    spec = [("Entities", "entities", "{:,.0f}"), ("Hyperedges", "hyperedges", "{:,.0f}"), ("Mean arity", "mean_arity", "{:.2f}"),
            ("Queries", "queries", "{:,.0f}"), ("Paths", "paths", "{:,.0f}"), ("Paths per query", "mean_paths", "{:.2f}"),
            ("Single-path queries (\\%)", "single_path_share", "pct"),
            ("No single point of failure (\\%)", "needs_two_or_more_edges_share", "pct"),
            ("Edges on a path", "active_hyperedges", "{:,.0f}")]
    table("datasets", ["", *NAMES.values()],
          [[t, *[f"{100 * d.loc[k, c]:.1f}" if f == "pct" else f.format(d.loc[k, c]) for k in NAMES]] for t, c, f in spec], "lrrr")

    s = pd.read_csv(R / "red_summary.csv")
    order = ["Exact", "MOEA-RedBlue", "MOEA+Greedy", "MOEA-v1", "MOEA-v1-top", "Count-Greedy", "Ratio-Greedy", "Both-Greedy", "Completion-Greedy", "Standard-NSGA-II", "Random-Attack",
             "Hub-Greedy", None, "no-completion", "no-exchange", "no-aware-init", "no-duplicate-demotion", "no-crossover"]
    label = {"no-completion": "\\quad without completion", "no-exchange": "\\quad without exchange",
             "no-aware-init": "\\quad without aware init.", "no-duplicate-demotion": "\\quad without dup. demotion",
             "no-crossover": "\\quad without crossover"}
    rows = []
    for m in order:
        if m is None:
            rows[-1][-1] += " \\\\\n\\midrule\n\\multicolumn{10}{l}{\\emph{Ablation of MOEA-RedBlue}}"
            continue
        row = [label.get(m, m)]
        for k in NAMES:
            x = s[(s.dataset == k) & (s.method == m)].iloc[0]
            row += [f"{x.max_f1_mean:.1f}", f"{100 * x.hv_ratio_mean:.1f}",
                    f"{x.seconds_mean:.2f}" if x.seconds_mean >= 0.005 else "$<$0.01"]
            key = NAMES[k].replace("17K", "") + "".join(w.capitalize() for w in m.replace("-", " ").replace("+", " ").replace("v1", "Vone").split())
            key = key.replace("Moea", "MOEA").replace("Nsga Ii", "NSGA").replace("NsgaIi", "NSGA")
            macros[key + "Max"], macros[key + "HV"] = f"{x.max_f1_mean:.1f}", f"{100 * x.hv_ratio_mean:.1f}"
            macros[key + "Sec"] = f"{x.seconds_mean:.1f}"
        rows.append(row)
    table("red", ["Method", *["Max", "HV\\%", "s"] * 3], rows, "l" + "rrr" * 3,
          "".join(f" & \\multicolumn{{3}}{{c}}{{{n}}}" for n in NAMES.values())
          + " \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n")

    b = defence_means(R)
    rows = []
    for k in NAMES:
        for B in sorted(b.budget.unique()):
            x = b[(b.dataset == k) & (b.budget == B)].set_index("strategy")
            o = x.loc["Optimal-Lock"]
            gap = f"{o.residual_exact:.1f}" if o.optimal_lower_bound == o.residual_exact else \
                f"{o.optimal_lower_bound:.1f}--{o.residual_exact:.1f}"
            rows.append([NAMES[k] if B == b.budget.min() else "", str(B), f"{o.base:.1f}", gap,
                         *[f"{x.loc[m].residual_exact:.1f}" for m in ("MOEA-Blue", "Exact-front criticality", "Coverage-Lock",
                                                                     "Random-Active-Lock", "Hub-Lock", "Random-Lock")]])
    table("blue", ["Data", "$B$", "None", "Optimal", "Crit.\\ (MOEA)", "Crit.\\ (exact)", "Coverage", "Rand.\\ active", "Hub",
                   "Random"], rows, "lrrrrrrrrr")

    q = pd.read_csv(R / "sensitivity.csv")
    best = q.both_greedy_hv
    q["hv_over_greedy"], q["seeded_over_greedy"] = q.moea_hv / best, q.moea_greedy_hv / best
    g = q.groupby(["setting", "value"], sort=False).agg(n=("exact_count", "mean"), r=("ratio_greedy_count", "mean"), c=("count_greedy_count", "mean"), y=("moea_greedy_count", "mean"),
                                                        m=("moea_count", "mean"), h=("hv_over_greedy", "mean"), i=("seeded_over_greedy", "mean"),
                                                        s=("exact_seconds", "mean"), p=("proven", "all")).reset_index()
    sym = {"p_max": "$p_{\\max}$", "k_max": "$K_{\\max}$", "n_queries": "$|Q|$"}
    table("sensitivity", ["Setting", "Exact", "MOEA", "M+G", "Count", "Ratio", "MOEA", "M+G", "s"],
          [[f"{sym[x.setting]}$={x.value:,}$".replace(",", "{,}"), f"{x.n:.1f}" + ("" if x.p else "$^\\ast$"), f"{x.m:.1f}",
            f"{x.y:.1f}", f"{x.c:.1f}", f"{x.r:.1f}", f"{x.h:.2f}", f"{x.i:.2f}", f"{x.s:.1f}"] for x in g.itertuples()], "lrrrrrrrr",
          " & \\multicolumn{5}{c}{Largest attack} & \\multicolumn{2}{c}{HV ratio} & \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\n")

    t = pd.read_csv(R / "retriever.csv")
    def fmt(v):
        return f"{v + 1e-9:.1f}"                           # 1.95 is stored as 1.9499...

    table("retriever", ["$K_{\\max}$", "Attack", "Pred.", "Lost", "Pred.", "Lost"],
          [[str(x.k_max), x.attack, fmt(x.answer_predicted), fmt(x.answer_lost), fmt(x.path_predicted), fmt(x.path_lost)]
           for x in t.itertuples()], "llrrrr",
          " & & \\multicolumn{2}{c}{Answer} & \\multicolumn{2}{c}{Path} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n")
    a = pd.read_csv(R / "retriever_aware.csv")
    table("aware", ["$K_{\\max}$", "Ranker", "Structural", "Optimal", "Greedy", "Mean", "Range"],
          [[str(x.k_max), x.built_on, fmt(x.structural_lost), str(x.aware_lost) + ("" if x.aware_lost == x.aware_bound else "$^\\ast$"),
            str(x.greedy_lost), f"{x.other_mean:.1f}", f"{x.other_min}--{x.other_max}"] for x in a.itertuples()], "llrrrrr",
          " & & \\multicolumn{3}{c}{Same ranker} & \\multicolumn{2}{c}{Other ranker, optimal} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n")
    for name, col in (("Checked", "checked"), ("AnswerBefore", "answer_before"), ("PathBefore", "path_before"),
                      ("Open", "path_undetermined")):
        macros["Retr" + name] = f"{t[col].iloc[0]:.0f}"
    (OUT / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))


if __name__ == "__main__":
    main()
