"""Checks against brute force on small random instances, plus invariants of every component."""
import itertools
import math

import numpy as np
import pytest

import blue_team as bt
import red_team as rt
from exact import AttackModel
from hypergraph import DATA, Hypergraph, Workload, load_workload, synthetic_hub_trap
from simulator import RetrievalSimulator, dominates, pareto_front


def small(seed, n_edges=9, n_queries=12):
    rng = np.random.default_rng(seed)
    edges = [tuple(sorted(rng.choice(12, int(rng.integers(1, 5)), replace=False).tolist())) for _ in range(n_edges)]
    queries = [[tuple(sorted(rng.choice(n_edges, int(rng.integers(1, 4)), replace=False).tolist()))
                for _ in range(rng.integers(1, 4))] for _ in range(n_queries)]
    return Workload(Hypergraph(edges, 12), queries)


def f1_by_definition(w, S):
    return sum(all(set(p) & set(S) for p in q) for q in w.queries)


def all_attacks(m, k, locked=()):
    free = [e for e in range(m) if e not in locked]
    return [frozenset(c) for r in range(1, k + 1) for c in itertools.combinations(free, r)]


@pytest.mark.parametrize("seed", range(8))
def test_vectorised_objectives_match_definition(seed):
    w = small(seed)
    sim = RetrievalSimulator(w, 3)
    sets = all_attacks(9, 3)
    got = sim.evaluate(sets)
    for S, (a, b) in zip(sets, got):
        assert a == f1_by_definition(w, S) == sim.f1_count(S)
        assert b == pytest.approx(sum(w.graph.cost[e] for e in S))


def test_cost_matches_formula():
    g = Hypergraph([(0, 1), (1, 2, 3), (1,)], 4, alpha=2.0)
    # degrees: entity 0 -> 1, 1 -> 3, 2 -> 1, 3 -> 1
    assert g.cost == pytest.approx([1 + 2 * math.log(1 + 2), 1 + 2 * math.log(1 + 5 / 3), 1 + 2 * math.log(4)])


@pytest.mark.parametrize("seed", range(8))
def test_marginal_gain_is_exact(seed):
    w = small(seed)
    sim, S = RetrievalSimulator(w, 3), frozenset({seed % 9})
    gain, _ = sim.marginal(S)
    for e in set(range(9)) - S:
        assert gain[e] == f1_by_definition(w, S | {e}) - f1_by_definition(w, S)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("locked", [(), (0, 4)])
def test_exact_attack_and_front_match_brute_force(seed, locked):
    w = small(seed)
    sim, model = RetrievalSimulator(w, 3), AttackModel(w, 3)
    F = [(f1_by_definition(w, S), sim.f2(S)) for S in all_attacks(9, 3, locked)]
    a = model.max_f1(locked)
    assert a.optimal and a.count == a.bound == max(x for x, _ in F)
    assert not a.edges & set(locked)
    front, proven = model.pareto_front(locked)
    want = [p for p in pareto_front(F) if p[0] > 0]
    assert proven and [x.count for x in front] == [p[0] for p in want]
    assert [sim.f2(x.edges) for x in front] == pytest.approx([p[1] for p in want])


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("budget", [1, 2, 3])
def test_optimal_lock_matches_brute_force(seed, budget):
    w = small(seed)
    sim, model = RetrievalSimulator(w, 3), AttackModel(w, 3)
    want = min(max(f1_by_definition(w, S) for S in all_attacks(9, 3, D))
               for D in itertools.combinations(range(9), budget))
    got = bt.optimal_lock(sim, model, budget, time_limit=60)
    assert got.certified and got.upper == want and len(got.lock) == budget
    assert model.max_f1(got.lock).count == want


def test_lock_search_reports_valid_bounds_when_out_of_time():
    w = synthetic_hub_trap(1)
    sim, model = RetrievalSimulator(w), AttackModel(w)
    r = bt.optimal_lock(sim, model, 10, time_limit=1.0)
    assert 0 <= r.lower <= r.upper == model.max_f1(r.lock).count


@pytest.mark.parametrize("seed", range(6))
def test_hypervolume_matches_grid_integral(seed):
    w = small(seed)
    sim, rng = RetrievalSimulator(w, 3), np.random.default_rng(seed)
    pts = [(int(rng.integers(0, 13)), float(rng.random() * sim.ref_f2 * 1.2)) for _ in range(15)]
    # for every f1 level, the cheapest point reaching it bounds a unit-height strip
    area = sum(max([sim.ref_f2 - c for a, c in pts if a >= lvl and c < sim.ref_f2], default=0) for lvl in range(1, 13))
    assert sim.hypervolume(pts) == pytest.approx(area / (12 * sim.ref_f2))


def test_dominance_ranks_and_duplicates():
    F = np.array([[3, 1.0], [3, 1.0], [2, 2.0], [4, 3.0], [1, 5.0]])
    rank = rt.fast_ranks(F)
    assert rank.tolist() == [0, 0, 1, 0, 2]
    assert all(any(dominates(F[j], F[i]) for j in range(5)) == (rank[i] > 0) for i in range(5))
    crowd = rt.crowding(F, rank, True)
    assert sorted(crowd[:2]) == [-1.0, np.inf]


@pytest.mark.parametrize("method", [rt.standard_nsga2, rt.paper_operators, lambda s, seed, locked: rt.MOEARedTeam(
    s, seed=seed, locked=locked).run(), rt.random_attack])
def test_search_respects_lock_and_budget_and_is_deterministic(method):
    w = synthetic_hub_trap(3)
    sim, model = RetrievalSimulator(w), AttackModel(w)
    locked = bt.coverage_lock(sim, 10)
    r = method(sim, seed=5, locked=locked)
    assert r.points == method(sim, seed=5, locked=locked).points
    for S, a, b in r.sets:
        assert 1 <= len(S) <= 10 and not S & locked
        assert a == f1_by_definition(w, S) and b == sim.f2(S)
    assert r.max_count <= model.max_f1(locked).count


@pytest.mark.parametrize("method", [rt.count_greedy, rt.ratio_greedy, rt.completion_greedy, rt.hub_greedy])
def test_greedy_respects_lock_and_budget(method):
    sim = RetrievalSimulator(synthetic_hub_trap(3))
    locked = bt.coverage_lock(sim, 10)
    for S, a, _ in method(sim, locked=locked).sets:
        assert 1 <= len(S) <= 10 and not S & locked and a == sim.f1_count(S)


def test_more_locks_never_help_the_attacker():
    w = synthetic_hub_trap(2)
    sim, model = RetrievalSimulator(w), AttackModel(w)
    values = [model.max_f1(bt.coverage_lock(sim, b)).count for b in (0, 5, 10, 20)]
    assert values == sorted(values, reverse=True)


@pytest.mark.skipif(not (DATA / "jf17k" / "test.txt").exists(), reason="run data/download_data.py first")
def test_jf17k_workload():
    w = load_workload("jf17k", 1, n_queries=50)
    g = w.graph
    assert (g.n_entities, g.m) == (29177, 98189)
    for q in w.queries:
        assert 2 <= len(q) <= 3 and len(set(q)) == len(q)
        for a, b in q:
            assert set(g.edges[a]) & set(g.edges[b])
    assert w.queries == load_workload("jf17k", 1, n_queries=50).queries


@pytest.mark.skipif(not (DATA / "hotpotqa" / "hotpotqa.json").exists(), reason="run data/download_data.py first")
def test_hotpotqa_workload():
    w = load_workload("hotpotqa")
    assert len(w.queries) == 1000 and w.stats()["single_path_share"] == pytest.approx(0.867)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_every_attacker_respects_small_budgets(k):
    """The full set of mutations must stay feasible even if a set may hold a single edge."""
    w = synthetic_hub_trap(1)
    sim, top = RetrievalSimulator(w, k), AttackModel(w, k).max_f1()
    lock = bt.coverage_lock(sim, 3)
    for D in ((), lock):
        runs = [rt.MOEARedTeam(sim, seed=s, gens=15, locked=D).run() for s in (1, 2)]
        runs += [rt.paper_operators_top(sim, 1, D, gens=15), rt.paper_operators(sim, 1, D, gens=15), rt.standard_nsga2(sim, 1, D, gens=15), rt.ratio_greedy(sim, D),
                 rt.count_greedy(sim, D), rt.greedy_seeded(sim, 1, D, gens=15),
                 rt.completion_greedy(sim, D), rt.hub_greedy(sim, D), rt.random_attack(sim, 1, D, budget=200)]
        for r in runs:
            assert all(1 <= len(S) <= k and S.isdisjoint(D) for S, _, _ in r.sets), r.method
            assert r.max_count <= top.count, r.method


@pytest.mark.parametrize("seed", range(12))
def test_attackers_and_locks_on_tiny_graphs(seed):
    """Fewer facts than K_max, single-fact graphs, and budgets above the number of facts."""
    w = small(seed, n_edges=1 + seed % 6, n_queries=3) if seed % 6 > 2 else Workload(
        Hypergraph([(0, 1), (1, 2), (2, 3)][:1 + seed % 3], 4), [[(0,)], [(0,), (seed % 3,)]])
    sim, model = RetrievalSimulator(w, 10), AttackModel(w, 10)
    top = max(f1_by_definition(w, S) for S in all_attacks(sim.m, 10))
    runs = [rt.MOEARedTeam(sim, pop=10, gens=5, seed=seed).run(), rt.paper_operators(sim, seed, pop=10, gens=5),
            rt.standard_nsga2(sim, seed, pop=10, gens=5), rt.random_attack(sim, seed, budget=50),
            rt.count_greedy(sim), rt.greedy_seeded(sim, seed, pop=10, gens=5),
            rt.ratio_greedy(sim), rt.completion_greedy(sim), rt.hub_greedy(sim)]
    assert model.max_f1().count == top and all(r.max_count <= top for r in runs)
    everything = frozenset(range(sim.m))
    assert rt.random_attack(sim, seed, everything).sets == []
    for lock in (bt.random_lock, bt.random_active_lock):
        assert lock(sim, 10, seed) <= everything
    assert bt.optimal_lock(sim, model, 10).upper == 0


def test_criticality_formula():
    w = small(3)
    sim = RetrievalSimulator(w, 3)
    front = [(frozenset({0, 1}), 3, 4.0), (frozenset({1, 2}), 6, 8.0)]
    n = sim.n_queries
    weight = {0: 1 + 2 * 3 / n + 3 / n / 4, 2: 1 + 2 * 6 / n + 6 / n / 8}
    weight[1] = weight[0] + weight[2]
    assert bt.criticality_lock(sim, front, 1) == {1}
    assert bt.criticality_lock(sim, front, 2) == {1, max((0, 2), key=weight.get)}


def test_holm_correction():
    import pandas as pd
    from scipy.stats import wilcoxon
    from experiments import summarise_red
    rng, seeds = np.random.default_rng(0), range(12)
    hv = {"MOEA-RedBlue": rng.normal(1, 0.1, 12)} | {m: rng.normal(1 - d, 0.1, 12) for m, d in (("a", 0.3), ("b", 0.05), ("c", 0.12))}
    runs = pd.DataFrame([{"dataset": "x", "seed": s, "method": m, "max_f1_count": 1, "hv": v[s], "hv_ratio": 1, "seconds": 1}
                         for m, v in hv.items() for s in seeds])
    out = summarise_red(runs).set_index("method")
    p = sorted((wilcoxon(hv["MOEA-RedBlue"], hv[m]).pvalue, m) for m in "abc")
    want = 0
    for i, (q, m) in enumerate(p):
        want = max(want, min(1, (3 - i) * q))
        assert out.loc[m, "wilcoxon_p_holm"] == pytest.approx(want)


def test_bm25_matches_the_formula():
    from retriever import BM25
    docs = ["a b a c", "b c", "a d e f g h", "x y"]
    order, avg = BM25(docs).rank("a c"), sum(len(d.split()) for d in docs) / 4

    def score(d):
        t, total = d.split(), 0
        for word in ("a", "c"):
            df = sum(word in x.split() for x in docs)
            tf = t.count(word)
            total += math.log(1 + (4 - df + 0.5) / (df + 0.5)) * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(t) / avg))
        return total
    assert list(order) == sorted(range(4), key=lambda i: (-score(docs[i]), i))


@pytest.mark.skipif(not (DATA / "hotpotqa" / "hotpotqa.json").exists(), reason="run data/download_data.py first")
def test_retriever_criteria():
    from retriever import RetrieverCheck
    w = load_workload("hotpotqa")
    sim, check = RetrievalSimulator(w, 10), RetrieverCheck(w)
    j = next(j for j, ok in enumerate(check.before["path"]) if ok and len(check.paths[j]) == 1)
    S = frozenset(list(check.paths[j][0])[:1])              # break the only path of one question
    assert not check.supported(S)["path"][j]
    r = check.compare(S, sim.disrupted(S))
    assert r["path_predicted"] == r["path_lost_and_predicted"] >= 1
    assert check.compare(frozenset(), sim.disrupted(frozenset()))["answer_lost"] == 0


def test_random_optimum_is_optimal():
    w = small(5)
    model = AttackModel(w, 3)
    top = model.max_f1().count
    for s in range(5):
        a = model.random_optimum(top, np.random.default_rng(s))
        assert f1_by_definition(w, a.edges) == top and len(a.edges) <= 3


def test_floor_of_indispensable_facts():
    """No lock of B facts can beat min(K, indispensable facts - B)."""
    w = Workload(Hypergraph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6), [[(0,)], [(1, 4)], [(2, 4), (2, 3)], [(3,), (4,)]])
    sim, model = RetrievalSimulator(w, 2), AttackModel(w, 2)
    assert [bt.optimal_lock(sim, model, b).upper >= min(2, 3 - b) for b in range(4)] == [True] * 4


def test_fully_locked_paths_do_not_crash():
    sim = RetrievalSimulator(synthetic_hub_trap(1), 5)
    r = rt.MOEARedTeam(sim, seed=1, gens=10, aware_init=False, locked=sim.active).run()
    assert r.max_count == 0 and all(S for S, _, _ in r.sets)


def test_tied_fronts_stay_optimal():
    from experiments import tied_front
    w = small(2)
    w.graph.cost[:] = 1.0                                   # many ties
    sim, model = RetrievalSimulator(w, 4), AttackModel(w, 4)
    front = model.pareto_front()[0]
    seen = set()
    for s in range(8):
        out = tied_front(sim, model, front, np.random.default_rng(s))
        assert [(sim.f1_count(S) >= n, sim.f2(S)) for S, n, _ in out] == [(True, sim.f2(a.edges)) for a in front]
        seen.add(tuple(S for S, _, _ in out))
    assert len(seen) > 1


@pytest.mark.parametrize("seed", range(6))
def test_count_greedy_picks_the_largest_gain_and_seeding_keeps_it(seed):
    sim = RetrievalSimulator(small(seed), 3)
    greedy = rt.count_greedy(sim)
    S = frozenset()
    for T, a, _ in sorted(greedy.sets, key=lambda s: len(s[0])):
        if len(T) == len(S) + 1 and S < T:              # the archive drops dominated steps
            assert a == max(sim.f1_count(S | {e}) for e in range(sim.m) if e not in S)
        S = T
    both = rt.best_of_greedy(sim)
    assert all(sim.hypervolume(both.points) >= sim.hypervolume(r.points) - 1e-12 for r in (greedy, rt.ratio_greedy(sim)))
    seeded = rt.greedy_seeded(sim, seed, pop=20, gens=5)
    assert sim.hypervolume(seeded.points) >= sim.hypervolume(both.points) - 1e-12
    assert seeded.max_count >= greedy.max_count


def test_greedy_seeded_front_covers_greedy_even_with_a_tiny_population():
    sim = RetrievalSimulator(small(3, n_edges=30, n_queries=200), 10)
    points = rt.greedy_seeded(sim, 1, pop=4, gens=3).points
    assert all(any(a >= c and b <= d for a, b in points) for c, d in rt.best_of_greedy(sim).points)


def test_mentions_need_the_titles_capitals_and_skip_sentence_starts():
    from hypergraph import _mentions
    names = {"After": [0], "Life": [1], "Paris": [2], "New York": [3]}
    found = lambda text: _mentions(text, names, 2)  # noqa: E731
    assert found("After that, life went on. Paris slept.") == set()
    assert found("He read Life in Paris.") == {1, 2}
    assert found("New York is big. He left Paris, after all.") == {2, 3}


@pytest.mark.skipif(not (DATA / "hotpotqa" / "hotpotqa.json").exists(), reason="run data/download_data.py first")
def test_hotpotqa_titles_are_decoded():
    from hypergraph import load_hotpotqa_raw
    titles = {t for t, _ in load_hotpotqa_raw()[1]}
    assert "Hall & Oates" in titles and not any("&amp;" in t or "&quot;" in t for t in titles)


def test_defence_means_with_whole_numbers(tmp_path):
    from figures import defence_means
    head = "dataset,budget,strategy,"
    (tmp_path / "blue_summary.csv").write_text(head + "residual_exact\nsynthetic,5,Random-Lock,190\n")
    (tmp_path / "blue_random.csv").write_text(head + "residual_exact\nsynthetic,5,Random-Lock,190\nsynthetic,5,Random-Lock,189\n")
    assert defence_means(tmp_path).residual_exact.tolist() == [189.5]


def test_figures_skip_incomplete_results(tmp_path, capsys):
    from figures import draw_all
    (tmp_path / "red_runs.csv").write_text("dataset,seed\njf17k,1\n")
    draw_all(tmp_path)
    assert "red_runs.csv" in capsys.readouterr().out and not list(tmp_path.glob("*.pdf"))


@pytest.mark.parametrize("off,other", [("complete", "exchange"), ("exchange", "complete")])
def test_ablation_switches_off_one_new_mutation(off, other, monkeypatch):
    sim = RetrievalSimulator(load_workload("synthetic", 0), 4)
    calls = []
    for op in (off, other):
        f = getattr(rt.MOEARedTeam, f"_{op}")
        monkeypatch.setattr(rt.MOEARedTeam, f"_{op}", lambda self, S, f=f, op=op: calls.append(op) or f(self, S))
    rt.MOEARedTeam(sim, pop=20, gens=5, seed=1, without=off).run()
    assert set(calls) == {other}


def test_defence_table_refuses_files_with_different_workloads(tmp_path):
    import shutil
    from pathlib import Path
    import pandas as pd
    from figures import problems
    results = Path(__file__).resolve().parent.parent / "results"
    for f in results.glob("*.csv"):
        shutil.copy(f, tmp_path)
    assert problems(tmp_path) == []
    d = pd.read_csv(tmp_path / "blue_random.csv")
    d[(d.dataset != "synthetic") | (d.seed == 1)].to_csv(tmp_path / "blue_random.csv", index=False)
    assert len(problems(tmp_path)) == 1 and "synthetic" in problems(tmp_path)[0]


@pytest.mark.parametrize("seed", range(12))
def test_decomposed_lock_matches_brute_force(seed):
    from decomposed import components, decomposed_lock
    rng = np.random.default_rng(seed)
    edges, queries, base = [], [], 0
    for _ in range(3):                                   # three groups of facts that share nothing
        n = int(rng.integers(2, 5))
        edges += [(base + i, base + i + 1) for i in range(n)]
        for _ in range(int(rng.integers(1, 5))):
            paths = [tuple(base + int(e) for e in rng.choice(n, rng.integers(1, min(n, 2) + 1), replace=False))
                     for _ in range(rng.integers(1, 3))]
            queries.append(paths)
        base += n
    w = Workload(Hypergraph(edges, base + 1), queries, "toy")
    model = AttackModel(w, k_max=int(rng.integers(1, 4)))
    facts = range(len(edges))
    def best_attack(D):
        free = [e for e in facts if e not in D]
        return max(model.count(S) for r in range(model.k_max + 1) for S in itertools.combinations(free, r))
    for budget in (0, 1, 3):
        truth = min(best_attack(set(D)) for r in range(budget + 1) for D in itertools.combinations(facts, r))
        r = decomposed_lock(model, budget)
        assert r.lower == r.upper == truth and len(r.lock) <= budget
    assert len(components(model)) >= 3


def test_answer_attack_matches_brute_force():
    from retriever import answer_attack, answer_greedy

    class Toy:                                          # RetrieverCheck's fields on random rankings
        def __init__(self, rng):
            self.k = 2
            self.ranked = [rng.permutation(7) for _ in range(6)]
            self.good = [rng.random(7) < 0.35 for _ in range(6)]
            self.before = self.supported()

        def supported(self, S=frozenset()):
            return {"answer": np.array([bool(g[~np.isin(r, sorted(S))][:self.k].any())
                                        for r, g in zip(self.ranked, self.good)])}

    for seed in range(40):
        check = Toy(np.random.default_rng(seed))
        lost = lambda S: int((check.before["answer"] & ~check.supported(frozenset(S))["answer"]).sum())
        truth = max(lost(S) for r in range(4) for S in itertools.combinations(range(7), r))
        S, best, bound = answer_attack(check, 3)
        assert len(S) <= 3 and best == bound == truth == lost(S)
        assert answer_greedy(check, 3)[1] <= truth
        _, sampled, proven = answer_attack(check, 3, rng=np.random.default_rng(seed))
        assert sampled == proven == truth                # random tie-breaks never give up an answer
