#!/usr/bin/env python3
"""Reproduce the CSV files in results/ (blue_long.csv only with --part blue-long). Example: python3 src/experiments.py --dataset jf17k

Workload seed 0 was used while designing the operators; reported runs use seeds 1, 2, ...
HotpotQA is one fixed workload, so there the seeds only change the randomised methods.
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")               # one thread per worker; must precede numpy
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import blue_team as bt
import red_team as rt
from exact import AttackModel
from hypergraph import load_workload
from simulator import RetrievalSimulator

OUT = Path(__file__).resolve().parent.parent / "results"
DATASETS = ("synthetic", "jf17k", "hotpotqa")
STOCHASTIC = {
    "MOEA-RedBlue": lambda sim, s: rt.MOEARedTeam(sim, seed=s).run(),
    "MOEA+Greedy": rt.greedy_seeded,
    "MOEA-v1": rt.paper_operators,
    "MOEA-v1-top": rt.paper_operators_top,
    "Standard-NSGA-II": rt.standard_nsga2,
    "Random-Attack": rt.random_attack,
    "no-completion": lambda sim, s: rt.MOEARedTeam(sim, seed=s, without="complete", name="no-completion").run(),
    "no-exchange": lambda sim, s: rt.MOEARedTeam(sim, seed=s, without="exchange", name="no-exchange").run(),
    "no-aware-init": lambda sim, s: rt.MOEARedTeam(sim, seed=s, aware_init=False, name="no-aware-init").run(),
    "no-duplicate-demotion": lambda sim, s: rt.MOEARedTeam(sim, seed=s, demote=False, name="no-duplicate-demotion").run(),
    "no-crossover": lambda sim, s: rt.MOEARedTeam(sim, seed=s, pc=0.0, name="no-crossover").run(),
}
GREEDY = {"Count-Greedy": rt.count_greedy, "Ratio-Greedy": rt.ratio_greedy, "Both-Greedy": rt.best_of_greedy,
          "Completion-Greedy": rt.completion_greedy, "Hub-Greedy": rt.hub_greedy}


def setup(dataset: str, seed: int, k_max: int = 10, **kw):
    w = load_workload(dataset, seed, **kw)
    return w, RetrievalSimulator(w, k_max), AttackModel(w, k_max)


def red_job(job) -> tuple[list[dict], list[dict], list[dict]]:
    dataset, seed = job
    _, sim, model = setup(dataset, seed)
    t0 = time.perf_counter()
    front, proven = model.pareto_front()
    exact_s = time.perf_counter() - t0
    pts = [(a.count, sim.f2(a.edges)) for a in front]
    hv = sim.hypervolume(pts)
    rows = [{"dataset": dataset, "seed": seed, "method": "Exact", "max_f1_count": pts[-1][0], "hv": hv,
             "hv_ratio": 1.0, "seconds": exact_s, "proven": proven}]
    fronts = [{"dataset": dataset, "seed": seed, "method": "Exact", "f1_count": a, "f2": b} for a, b in pts]
    curves = []
    for name, f in [*STOCHASTIC.items(), *GREEDY.items()]:
        sim.forget()                                        # no method may profit from sets another one evaluated
        r = f(sim) if name in GREEDY else f(sim, seed)
        h = sim.hypervolume(r.points)
        if proven and (h > hv * (1 + 1e-9) or r.max_count > pts[-1][0]):
            raise RuntimeError(f"{name} beats a proven optimum: the model or the simulator is wrong")
        rows.append({"dataset": dataset, "seed": seed, "method": name, "max_f1_count": r.max_count, "hv": h,
                     "hv_ratio": h / hv, "seconds": r.seconds, "proven": False})
        fronts += [{"dataset": dataset, "seed": seed, "method": name, "f1_count": a, "f2": b} for a, b in r.points]
        curves += [{"dataset": dataset, "seed": seed, "method": name, "generation": g, "hv_ratio": c / hv}
                   for g, c in enumerate(r.hv_curve)]
    return rows, fronts, curves


def blue_job(job) -> list[dict]:
    dataset, seed, budget, limit = job
    _, sim, model = setup(dataset, seed)
    base = model.max_f1()
    front = rt.MOEARedTeam(sim, seed=seed).run().sets
    v1_front = rt.paper_operators(sim, seed).sets
    exact_front = [(a.edges, a.count, sim.f2(a.edges)) for a in model.pareto_front()[0]]
    locks = {"MOEA-Blue": bt.criticality_lock(sim, front, budget),
             "MOEA-Blue (v1 front)": bt.criticality_lock(sim, v1_front, budget),
             "Exact-front criticality": bt.criticality_lock(sim, exact_front, budget),
             "Coverage-Lock": bt.coverage_lock(sim, budget),
             "Hub-Lock": bt.hub_lock(sim, budget),
             "Random-Lock": bt.random_lock(sim, budget, seed),
             "Random-Active-Lock": bt.random_active_lock(sim, budget, seed)}
    opt = bt.optimal_lock(sim, model, budget, list(locks.values()), time_limit=limit)
    locks["Optimal-Lock"] = opt.lock
    rows = []
    for name, D in locks.items():
        a = model.max_f1(D)
        # what a study that re-attacks only with the first version's MOEA would have reported
        heuristic = [rt.paper_operators(sim, 1000 * seed + i, D).max_count for i in range(3)]
        if max(heuristic) > a.count or a.count < opt.lower:
            raise RuntimeError("a proven bound is violated")
        rows.append({"dataset": dataset, "seed": seed, "budget": budget, "strategy": name, "base": base.count,
                     "residual_exact": a.count, "reduction_pct": 100 * (1 - a.count / base.count),
                     "residual_v1_reattack": float(np.mean(heuristic)), "optimal_lower_bound": opt.lower,
                     "optimal_upper_bound": opt.upper, "seconds": opt.seconds if name == "Optimal-Lock" else np.nan})
    return rows


def tied_front(sim, model, front, rng) -> list[tuple]:
    """Another optimal front: small random cost changes let the solver pick other sets among ties.

    A set is taken only if its true cost equals the optimum; otherwise the original one is kept.
    """
    noisy = copy.copy(model)
    noisy.cost = model.cost * (1 + 1e-5 * rng.random(len(model.cost)))
    found = {a.count: a.edges for a in noisy.pareto_front()[0]}
    out = []
    for a in front:
        S, best = found.get(a.count, a.edges), sim.f2(a.edges)
        S = S if abs(sim.f2(S) - best) < 1e-9 else a.edges
        out.append((S, a.count, best))
    return out


def random_lock_job(job) -> list[dict]:
    """Locks that depend on chance or on ties, drawn several times; blue_job has one draw of each."""
    dataset, seed, draw = job
    _, sim, model = setup(dataset, seed)
    front, rows, s = rt.MOEARedTeam(sim, seed=1000 * seed + draw).run().sets, [], 1000 * seed + draw
    exact_front = tied_front(sim, model, model.pareto_front()[0], np.random.default_rng(s))
    for b in (5, 10, 20):
        for name, D in (("MOEA-Blue", bt.criticality_lock(sim, front, b)), ("Random-Lock", bt.random_lock(sim, b, s)),
                        ("Coverage, random ties", bt.coverage_lock(sim, b, np.random.default_rng(s))),
                        ("Exact-front criticality", bt.criticality_lock(sim, exact_front, b)),
                        ("Random-Active-Lock", bt.random_active_lock(sim, b, s))):
            rows.append({"dataset": dataset, "seed": seed, "budget": b, "strategy": name, "draw": draw,
                         "residual_exact": model.max_f1(D).count})
    return rows


def reattack_job(job) -> list[dict]:
    """What a study sees that attacks with the first version's operators, with and without a coverage lock."""
    dataset, seed = job
    _, sim, model = setup(dataset, seed)
    rows = []
    for b in (0, 5, 10, 20):
        D = bt.coverage_lock(sim, b)
        rows += [{"dataset": dataset, "seed": seed, "budget": b, "run": i, "exact": model.max_f1(D).count,
                  "seen": rt.paper_operators(sim, 1000 * seed + i, D).max_count,
                  "seen_top": rt.paper_operators_top(sim, 1000 * seed + i, D).max_count} for i in range(10)]
    return rows


def sensitivity_job(job) -> dict:
    """Exact attack on JF17K when one setting changes."""
    label, value, seed = job
    kw, k = {}, 10
    if label == "k_max":
        k = value
    else:
        kw[label] = value
    if label == "p_max" and value == 1:
        kw["min_paths"] = 1
    w, sim, model = setup("jf17k", seed, k, **kw)
    a = model.max_f1(time_limit=120)
    runs = {"moea": rt.MOEARedTeam(sim, seed=seed).run(), "moea_greedy": rt.greedy_seeded(sim, seed),
            "count_greedy": rt.count_greedy(sim), "ratio_greedy": rt.ratio_greedy(sim),
            "both_greedy": rt.best_of_greedy(sim)}
    hv = {m: sim.hypervolume(r.points) for m, r in runs.items()}
    if a.optimal and max(r.max_count for r in runs.values()) > a.count:
        raise RuntimeError("a heuristic beats a proven optimum")
    return {"setting": label, "value": value, "seed": seed, "queries": sim.n_queries, "mean_paths": w.stats()["mean_paths"],
            "exact_count": a.count, "upper_bound": a.bound, "proven": a.optimal, "exact_f1": a.count / sim.n_queries,
            "exact_seconds": a.seconds,
            **{f"{m}_count": r.max_count for m, r in runs.items()}, **{f"{m}_hv": h for m, h in hv.items()}}


def retriever_table(optima: int = 50, draws: int = 200) -> pd.DataFrame:
    """Mean counts per attack. Tied optimal attacks and ties in the hub ranking are sampled."""
    from retriever import RetrieverCheck
    w, check, rows = load_workload("hotpotqa"), None, []
    check = RetrieverCheck(w)
    for k in (10, 20, 50):
        sim, model, rng = RetrievalSimulator(w, k), AttackModel(w, k), np.random.default_rng(k)
        top = model.max_f1().count
        sets = {"Optimal": [model.random_optimum(top, rng).edges for _ in range(optima)], 
                "Hub facts": [frozenset(int(e) for e in np.lexsort((rng.random(sim.m), -w.graph.mean_degree))[:k]) for _ in range(draws)],
                "Random active facts": [frozenset(int(e) for e in rng.choice(sim.active, k, replace=False)) for _ in range(draws)]}
        for name, attacks in sets.items():
            runs = pd.DataFrame([{"model_disrupted": sim.f1_count(S), **check.compare(S, sim.disrupted(S))} for S in attacks])
            if name == "Optimal":
                assert (runs.model_disrupted == top).all()
                typical = runs.answer_lost.mean()
                # unique if locking any one of its facts makes the optimum worse
                unique = len(attacks[0]) == k and all(model.max_f1({e}).count < top for e in attacks[0])
            rows.append({"k_max": k, "attack": name, "draws": len(runs), "distinct": len(set(attacks)), **runs.mean(), "answer_lost_min": runs.answer_lost.min(),
                         "answer_lost_max": runs.answer_lost.max(),
                         "unique_optimum": unique if name == "Optimal" else "",
                         "share_at_least_mean_optimal": float((runs.answer_lost >= typical).mean())})
    return pd.DataFrame(rows)


def floor_table(names=DATASETS) -> pd.DataFrame:
    """Facts that some query cannot do without. An attacker with K facts disrupts at least
    min(K, facts - B) queries under any lock of B facts, one per unlocked fact of this kind."""
    rows = []
    for d, seeds in (("jf17k", range(1, 31)), ("hotpotqa", (1,))):
        for s in seeds if d in names else ():
            w = load_workload(d, s)
            common = [set.intersection(*(set(p) for p in q)) for q in w.queries]
            hinge = {}                                      # one query per fact, one fact per query
            for i, c in enumerate(common):
                if free := sorted(c - set(hinge)):
                    hinge[free[0]] = i
            rows.append({"dataset": d, "seed": s, "queries_with_single_point_of_failure": sum(map(bool, common)),
                         "indispensable_facts_of_distinct_queries": len(hinge)})
    return pd.DataFrame(rows)


def summarise_red(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["dataset", "method"], sort=False)
    out = g.agg(runs=("seed", "size"), max_f1_mean=("max_f1_count", "mean"), max_f1_sd=("max_f1_count", "std"),
                hv_mean=("hv", "mean"), hv_sd=("hv", "std"), hv_ratio_mean=("hv_ratio", "mean"),
                hv_ratio_min=("hv_ratio", "min"), seconds_mean=("seconds", "mean")).reset_index()
    p = []
    for ds, m in zip(out.dataset, out.method):
        a = runs[(runs.dataset == ds) & (runs.method == "MOEA-RedBlue")].sort_values("seed").hv.to_numpy()
        b = runs[(runs.dataset == ds) & (runs.method == m)].sort_values("seed").hv.to_numpy()
        p.append(np.nan if m == "MOEA-RedBlue" or np.allclose(a, b, rtol=1e-12) else wilcoxon(a, b).pvalue)
    out["wilcoxon_p"] = p
    # Holm correction within each dataset
    out["wilcoxon_p_holm"] = np.nan
    for ds in out.dataset.unique():
        s = out.loc[out.dataset == ds, "wilcoxon_p"].dropna().sort_values()
        adj = np.minimum(1, np.maximum.accumulate(s.to_numpy() * np.arange(len(s), 0, -1)))
        out.loc[s.index, "wilcoxon_p_holm"] = adj
    return out


def save(df: pd.DataFrame, name: str, keys: list[str]):
    """Write the rows, replacing earlier rows of the same datasets."""
    path = OUT / name
    if path.exists() and "dataset" in df:
        old = pd.read_csv(path)
        df = pd.concat([old[~old.dataset.isin(df.dataset.unique())], df])
    df.sort_values(keys, kind="stable").to_csv(path, index=False, float_format="%.10g")


def decomposed_job(job) -> dict:
    from decomposed import decomposed_lock
    dataset, seed, budget, limit = job
    _, _, model = setup(dataset, seed)
    r = decomposed_lock(model, budget, time_limit=limit)
    return {"dataset": dataset, "seed": seed, "budget": budget, "lower": r.lower, "upper": r.upper, "seconds": r.seconds}


def aware_table(optima: int = 50) -> pd.DataFrame:
    """Answers lost to attacks built from the retriever's own rankings, on it and on a second ranker."""
    from retriever import BM25, RetrieverCheck, TfidfCosine, answer_attack, answer_greedy
    w, rows = load_workload("hotpotqa"), []
    checks = {"BM25": RetrieverCheck(w, ranker=BM25), "TF-IDF": RetrieverCheck(w, ranker=TfidfCosine)}
    lost = lambda c, S: int((c.before["answer"] & ~c.supported(S)["answer"]).sum())
    for k_max in (10, 20, 50):
        model, rng = AttackModel(w, k_max), np.random.default_rng(k_max)
        top = model.max_f1().count                          # the model's optima tie, so average over some
        structural = [model.random_optimum(top, rng).edges for _ in range(optima)]
        for (name, check), other in zip(checks.items(), reversed(list(checks.values()))):
            rng = np.random.default_rng(k_max)
            sampled = [answer_attack(check, k_max, rng=rng) for _ in range(optima)]
            best, bound = sampled[0][1], max(x[2] for x in sampled)
            assert all(x[1] == best for x in sampled)        # every sample is an optimum
            carried = [lost(other, x[0]) for x in sampled]
            greedy = answer_greedy(check, k_max)[1]
            rows.append({"k_max": k_max, "built_on": name, "answered_before": int(check.before["answer"].sum()),
                         "structural_lost": float(np.mean([lost(check, S_) for S_ in structural])), "aware_lost": best, "aware_bound": bound,
                         "greedy_lost": greedy, "distinct_optima": len({x[0] for x in sampled}),
                         "other_mean": float(np.mean(carried)), "other_min": min(carried), "other_max": max(carried)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    ap.add_argument("--part", default="all",
                    choices=["red", "blue", "blue-random", "reattack", "blue-long", "blue-decomposed", "sensitivity", "floor", "retriever", "retriever-aware", "figures", "all"],
                    help="blue-long repeats the Synthetic B=10 cases with a fixed 1800 s each and is not part of all")
    ap.add_argument("--seeds", type=int, default=30, help="Red-Team runs per dataset")
    ap.add_argument("--blue-seeds", type=int, default=5, help="Blue-Team workloads per dataset")
    ap.add_argument("--time-limit", type=float, default=300, help="seconds per optimal-lock search")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if min(args.seeds, args.blue_seeds, args.workers) < 1:
        ap.error("--seeds, --blue-seeds and --workers must be at least 1")
    needs = {"blue-long": "synthetic", "blue-decomposed": "synthetic hotpotqa", "retriever-aware": "hotpotqa", "sensitivity": "jf17k", "retriever": "hotpotqa",
             "floor": "jf17k hotpotqa"}.get(args.part, args.dataset).split()
    if args.dataset not in ("all", *needs):
        ap.error(f"--part {args.part} only exists for --dataset {' or '.join(needs)}")
    OUT.mkdir(exist_ok=True)
    names = DATASETS if args.dataset == "all" else (args.dataset,)

    def want(part):
        return args.part in (part, "all")

    with Pool(args.workers) as pool:
        if want("red"):
            res = pool.map(red_job, [(d, s) for d in names for s in range(1, args.seeds + 1)], chunksize=1)
            runs, fronts, curves = (pd.DataFrame([x for r in res for x in r[i]]) for i in range(3))
            save(runs, "red_runs.csv", ["dataset", "seed"])
            save(fronts, "red_fronts.csv", ["dataset", "seed"])
            save(curves, "red_curves.csv", ["dataset", "seed"])
            save(summarise_red(runs), "red_summary.csv", ["dataset"])
        if want("blue"):
            jobs = [(d, s, b, args.time_limit) for d in names
                    for s in range(1, (1 if d == "hotpotqa" else args.blue_seeds) + 1) for b in (5, 10, 20)]
            blue = pd.DataFrame([x for r in pool.imap(blue_job, jobs) for x in r])
            save(blue, "blue_runs.csv", ["dataset", "budget", "seed"])
            save(blue.groupby(["dataset", "budget", "strategy"], sort=False).agg(
                workloads=("seed", "size"), base=("base", "mean"), residual_exact=("residual_exact", "mean"),
                reduction_pct=("reduction_pct", "mean"), reduction_sd=("reduction_pct", "std"),
                residual_v1_reattack=("residual_v1_reattack", "mean"), optimal_lower_bound=("optimal_lower_bound", "mean"),
                optimal_upper_bound=("optimal_upper_bound", "mean")).reset_index(), "blue_summary.csv", ["dataset", "budget"])
        if want("blue-random"):
            jobs = [(d, s, i) for d in names for s in range(1, (1 if d == "hotpotqa" else args.blue_seeds) + 1) for i in range(10)]
            save(pd.DataFrame([x for r in pool.imap(random_lock_job, jobs) for x in r]), "blue_random.csv",
                 ["dataset", "budget", "strategy", "seed", "draw"])
        if want("reattack"):
            jobs = [(d, s) for d in names for s in range(1, (1 if d == "hotpotqa" else args.blue_seeds) + 1)]
            save(pd.DataFrame([x for r in pool.imap(reattack_job, jobs) for x in r]), "blue_reattack.csv",
                 ["dataset", "seed", "budget", "run"])
        if args.part == "blue-long":
            jobs = [("synthetic", s, 10, 1800.0) for s in range(1, args.blue_seeds + 1)]
            rows = [x for r in pool.imap(blue_job, jobs) for x in r if x["strategy"] == "Optimal-Lock"]
            pd.DataFrame(rows).to_csv(OUT / "blue_long.csv", index=False, float_format="%.10g")
        if want("blue-decomposed") and names != ("jf17k",):
            jobs = [(d, s, b, args.time_limit) for d in names if d != "jf17k"    # some JF17K workloads have larger groups
                    for s in range(1, (1 if d == "hotpotqa" else args.blue_seeds) + 1) for b in (5, 10, 20)]
            save(pd.DataFrame(pool.map(decomposed_job, jobs, chunksize=1)), "blue_decomposed.csv", ["dataset", "budget", "seed"])
        if want("sensitivity") and "jf17k" in names:
            jobs = [(n, v, s) for n, vs in (("p_max", (1, 2, 3, 5, 10)), ("k_max", (5, 10, 20, 50)),
                                            ("n_queries", (1000, 5000))) for v in vs for s in (1, 2, 3)]
            pd.DataFrame(pool.map(sensitivity_job, jobs, chunksize=1)).to_csv(
                OUT / "sensitivity.csv", index=False, float_format="%.10g")
    if want("red"):
        save(pd.DataFrame([load_workload(d, 1).stats() for d in names]), "datasets.csv", ["dataset"])
    if want("floor") and names != ("synthetic",):
        save(floor_table(names), "floor.csv", ["dataset", "seed"])
    if want("retriever") and "hotpotqa" in names:
        retriever_table().to_csv(OUT / "retriever.csv", index=False)
    if want("retriever-aware") and "hotpotqa" in names:
        aware_table().to_csv(OUT / "retriever_aware.csv", index=False)
    if args.part in ("figures", "all"):
        from figures import draw_all
        draw_all(OUT)


if __name__ == "__main__":
    main()
