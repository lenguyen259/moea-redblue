"""Red-Team search: MOEA-RedTeam (with switches for ablation) and the baselines."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from simulator import RetrievalSimulator, pareto_front


@dataclass
class Result:
    method: str
    points: list[tuple[float, float]]                       # final front, (disrupted queries, cost)
    sets: list[tuple[frozenset, int, float]]                # attack set behind every front point
    hv_curve: list[float] = field(default_factory=list)
    seconds: float = 0.0
    evaluations: int = 0

    @property
    def max_count(self) -> int:
        return int(max((p[0] for p in self.points), default=0))


def _result(name, sim, archive, t0, curve=(), evals=0) -> Result:
    """archive: iterable of (set, f1, f2). Keeps one set per non-dominated point."""
    best = {}
    for S, a, b in archive:
        best.setdefault((float(a), float(b)), S)
    front = pareto_front(best)
    return Result(name, front, [(best[p], int(p[0]), p[1]) for p in front], list(curve),
                  time.perf_counter() - t0, evals)


def fast_ranks(F: np.ndarray) -> np.ndarray:
    """Non-domination rank for (max f1, min f2)."""
    ge = (F[:, None, 0] >= F[None, :, 0]) & (F[:, None, 1] <= F[None, :, 1])
    dom = ge & ~ge.T                                        # dom[i, j]: i dominates j
    count, rank, r = dom.sum(0), np.full(len(F), -1), 0
    while (rank < 0).any():
        front = (count == 0) & (rank < 0)
        rank[front] = r
        count = count - dom[front].sum(0)
        r += 1
    return rank


def crowding(F: np.ndarray, rank: np.ndarray, demote_duplicates: bool) -> np.ndarray:
    d = np.zeros(len(F))
    for r in range(rank.max() + 1):
        idx = np.flatnonzero(rank == r)
        if demote_duplicates:                               # copies keep distance -1, one representative competes
            _, first = np.unique(F[idx], axis=0, return_index=True)
            d[np.delete(idx, first)] = -1.0
            idx = idx[first]
        for k in range(2):
            o = idx[np.argsort(F[idx, k], kind="stable")]
            v = F[o, k]
            d[o[[0, -1]]] = np.inf
            if len(o) > 2 and v[-1] > v[0]:
                d[o[1:-1]] += (v[2:] - v[:-2]) / (v[-1] - v[0])
    return d


class MOEARedTeam:
    """NSGA-II over edge sets with hypergraph-aware initialisation and mutation.

    completion=True adds two mutations that the first version of the paper did not have:
    "complete" picks a random query and, if it is not disrupted yet, adds a cheapest edge set that breaks all of its
    surviving paths (a gain that single-edge moves cannot see); "exchange" may drop an edge (always when the set is full) and adds
    one of the edges with the best exact gain / cost^u, where u is 0 half of the time and uniform in
    [0, 1] otherwise, which covers the whole trade-off between disruption and stealth. If no
    single edge has a gain, exchange falls back to complete. without="complete" or "exchange" switches one of
    the two off for the ablation: its share goes to the three older mutations, the fallback of exchange to add.
    """

    def __init__(self, sim: RetrievalSimulator, pop=100, gens=50, pc=0.85, pm=0.65, locked=(), seed=0,
                 aware_init=True, structural=True, demote=True, completion=True, start=(), add_top=None,
                 without=None, name="MOEA-RedBlue"):
        self.sim, self.pop, self.gens, self.pc, self.pm = sim, pop, gens, pc, pm
        self.rng, self.K, self.name = np.random.default_rng(seed), sim.k_max, name
        self.aware_init, self.structural = aware_init, structural
        self.demote, self.completion, self.add_top, self.without = demote, completion, add_top, without
        self.start = [frozenset(S) for S in start][:pop]    # sets that join the first population
        self.locked = frozenset(int(e) for e in locked)
        self.free = np.setdiff1d(np.arange(sim.m), sorted(self.locked))
        self.active = np.setdiff1d(sim.active, sorted(self.locked))
        if not len(self.free) or (aware_init and not len(self.active)):
            raise ValueError("the lock leaves no edge on any path to attack")
        w = sim.coverage[self.active] / sim.cost[self.active]
        self.active_p = w / w.sum()
        self.H = sim.workload.graph.H
        self.HT = self.H.T.tocsc()
        self.paths = [[frozenset(p) for p in q] for q in sim.workload.queries]

    # -- operators -----------------------------------------------------------
    def _random_set(self, aware: bool) -> frozenset:
        pool, p = (self.active, self.active_p) if aware else (self.free, None)
        k = int(self.rng.integers(1, min(self.K, len(pool)) + 1))
        return frozenset(int(e) for e in self.rng.choice(pool, k, replace=False, p=p))

    def _crossover(self, a: frozenset, b: frozenset) -> frozenset:
        core, diff = a & b, sorted(a ^ b)
        lo, hi = (0 if core else 1), min(self.K - len(core), len(diff))
        if hi < lo:
            return a
        n = int(self.rng.integers(lo, hi + 1))
        return core | {diff[i] for i in self.rng.choice(len(diff), n, replace=False)}

    def _add(self, S: frozenset) -> frozenset:
        """Edge covering many surviving paths; paths that are their query's last one count tenfold.

        The edge is drawn in proportion to its score, or evenly among the add_top best ones.
        """
        sim, broken = self.sim, self.sim.broken_paths(S)
        left = sim.path_counts - np.bincount(sim.path_query[broken], minlength=sim.n_queries)
        w = np.where(broken, 0.0, np.where((left == 1)[sim.path_query], 10.0, 1.0))
        gain = (sim.M_EP @ w)[self.active] / sim.cost[self.active]
        for i, e in enumerate(self.active):
            if e in S:
                gain[i] = 0
        if gain.sum() <= 0:
            return S
        if self.add_top:
            top = np.argsort(-gain, kind="stable")[:self.add_top]
            return S | {int(self.rng.choice(self.active[top[gain[top] > 0]]))}
        return S | {int(self.rng.choice(self.active, p=gain / gain.sum()))}

    def _remove(self, S: frozenset) -> frozenset:
        base = self.sim.f1_count(S)
        redundant = [e for e in sorted(S) if self.sim.f1_count(S - {e}) == base]
        worst = max(redundant or sorted(S), key=lambda e: self.sim.cost[e])
        return S - {worst}

    def _swap(self, S: frozenset) -> frozenset:
        old = int(self.rng.choice(sorted(S)))
        near = set()
        for v in self.H.indices[self.H.indptr[old]:self.H.indptr[old + 1]]:
            near.update(self.HT.indices[self.HT.indptr[v]:self.HT.indptr[v + 1]].tolist())
        options = sorted(e for e in near - S - self.locked if self.sim.cost[e] < self.sim.cost[old])
        return (S - {old}) | {int(self.rng.choice(options))} if options else S

    def _complete(self, S: frozenset) -> frozenset:
        q = self.paths[int(self.rng.integers(len(self.paths)))]
        left = [p - self.locked for p in q if S.isdisjoint(p)]
        if not left or any(not p for p in left):
            return S
        best = min((frozenset(c) for c in itertools.product(*map(sorted, left))),
                   key=lambda c: (self.sim.f2(c), sorted(c)))
        new = S | best
        while len(new) > self.K:                            # drop the least useful old edges
            old = sorted(new - best)
            if not old:
                return S
            new = new - {max(old, key=lambda e: (self.sim.f1_count(new - {e}), self.sim.cost[e]))}
        return new

    def _exchange(self, S: frozenset) -> frozenset:
        old = S
        if len(S) >= self.K or (len(S) > 1 and self.rng.random() < 0.5):
            S = S - {int(self.rng.choice(sorted(S)))}
        if not len(self.active):                            # nothing worth attacking is unlocked
            return old
        gain, _ = self.sim.marginal(S)
        u = self.rng.random() if self.rng.random() < 0.5 else 0.0
        score = gain[self.active] / self.sim.cost[self.active] ** u
        if score.max() <= 0:
            return (self._add(S) if self.without == "complete" else self._complete(S)) or old                 # S is empty here only if K = 1
        top = np.argsort(-score, kind="stable")[:10]
        return S | {int(self.rng.choice(self.active[top], p=score[top] / score[top].sum()))}

    def _mutate(self, S: frozenset) -> frozenset:
        if not self.structural:                             # uniform add / remove / swap
            ops = [o for o, ok in (("add", len(S) < self.K), ("rem", len(S) > 1), ("swap", True)) if ok]
            op, e = self.rng.choice(ops), int(self.rng.choice(self.free))
            if op == "add":
                return S | {e}
            drop = int(self.rng.choice(sorted(S)))
            return S - {drop} if op == "rem" else (S - {drop}) | {e}
        if self.completion and (u := self.rng.random()) < 0.6:
            new = "complete" if u < 0.2 else "exchange"
            if new != self.without:
                return self._complete(S) if new == "complete" else self._exchange(S)
        p = np.array([0.45 * (len(S) < self.K), 0.25 * (len(S) > 1), 0.30])
        return (self._add, self._remove, self._swap)[self.rng.choice(3, p=p / p.sum())](S)

    # -- main loop -----------------------------------------------------------
    def run(self) -> Result:
        t0, sim, rng = time.perf_counter(), self.sim, self.rng
        P = [self._random_set(self.aware_init and i < self.pop // 2) for i in range(self.pop)]
        if self.start:
            P[-len(self.start):] = self.start
        F = sim.evaluate(P)
        curve = [sim.hypervolume(F)]
        rank = fast_ranks(F)
        crowd = crowding(F, rank, self.demote)

        def pick():
            i, j = rng.integers(self.pop, size=2)
            return P[i] if (rank[i], -crowd[i]) <= (rank[j], -crowd[j]) else P[j]

        for _ in range(self.gens):
            kids = []
            while len(kids) < self.pop:
                a, b = pick(), pick()
                c = self._crossover(a, b) if rng.random() < self.pc else a
                kids.append(self._mutate(c) if rng.random() < self.pm else c)
            Q = P + kids
            G = np.vstack([F, sim.evaluate(kids)])
            rank = fast_ranks(G)
            crowd = crowding(G, rank, self.demote)
            keep = np.lexsort((-crowd, rank))[:self.pop]
            P, F, rank, crowd = [Q[i] for i in keep], G[keep], rank[keep], crowd[keep]
            curve.append(sim.hypervolume(F))
        return _result(self.name, sim, [(S, *f) for S, f in zip(P, F)], t0, curve, self.pop * (self.gens + 1))


def standard_nsga2(sim, seed=0, locked=(), **kw) -> Result:
    return MOEARedTeam(sim, seed=seed, locked=locked, aware_init=False, structural=False, demote=False,
                       completion=False, name="Standard-NSGA-II", **kw).run()


def paper_operators_top(sim, seed=0, locked=(), **kw) -> Result:
    """The first version's operators, read so that "add" picks among the ten best edges only."""
    return MOEARedTeam(sim, seed=seed, locked=locked, completion=False, add_top=10, name="MOEA-v1-top", **kw).run()


def paper_operators(sim, seed=0, locked=(), **kw) -> Result:
    """The operator set described in the first version of the paper (no query completion)."""
    return MOEARedTeam(sim, seed=seed, locked=locked, completion=False, name="MOEA-v1", **kw).run()


def greedy_seeded(sim, seed=0, locked=(), **kw) -> Result:
    """MOEA-RedBlue whose first population contains the joint front of count-greedy and ratio-greedy."""
    t0 = time.perf_counter()
    greedy = best_of_greedy(sim, locked).sets
    r = MOEARedTeam(sim, seed=seed, locked=locked, start=[S for S, _, _ in greedy], name="MOEA+Greedy", **kw).run()
    # A front larger than the population is truncated, so the greedy sets are merged in again.
    return _result("MOEA+Greedy", sim, r.sets + greedy, t0, r.hv_curve, r.evaluations)


def best_of_greedy(sim: RetrievalSimulator, locked=()) -> Result:
    """The joint front of count-greedy and ratio-greedy."""
    t0 = time.perf_counter()
    archive = [x for g in (count_greedy, ratio_greedy) for x in g(sim, locked).sets]
    return _result("Both-Greedy", sim, archive, t0)


def count_greedy(sim: RetrievalSimulator, locked=()) -> Result:
    """Each step adds the edge that disrupts most new queries, ties by surviving paths broken / cost."""
    return ratio_greedy(sim, locked, per_cost=False)


def ratio_greedy(sim: RetrievalSimulator, locked=(), per_cost=True) -> Result:
    """Each step adds the edge with the best newly-disrupted-queries / cost, ties by surviving paths broken / cost."""
    t0, S, archive = time.perf_counter(), frozenset(), []
    allowed = np.ones(sim.m, bool)
    allowed[sorted(locked)] = False
    for _ in range(sim.k_max):
        gain, cover = sim.marginal(S)
        ok = allowed & (cover > 0)
        if not ok.any():
            break
        idx = np.flatnonzero(ok)
        S = S | {int(idx[np.lexsort((-cover[idx] / sim.cost[idx], -gain[idx] / (sim.cost[idx] if per_cost else 1)))[0]])}
        archive.append((S, sim.f1_count(S), sim.f2(S)))
    return _result("Ratio-Greedy" if per_cost else "Count-Greedy", sim, archive, t0)


def completion_greedy(sim: RetrievalSimulator, locked=()) -> Result:
    """Each step adds a whole minimal edge set that finishes some query, best gain / cost first."""
    t0, S, archive, lock = time.perf_counter(), frozenset(), [], frozenset(locked)
    queries = [[frozenset(p) for p in q] for q in sim.workload.queries]
    while len(S) < sim.k_max:
        cands = set()
        for q in queries:
            left = [p - lock for p in q if S.isdisjoint(p)]
            if left and all(left):
                cands.update(frozenset(c) for c in itertools.product(*left))
        cands = sorted((c for c in cands if len(S | c) <= sim.k_max), key=sorted)
        if not cands:
            break
        gain = sim.evaluate([S | c for c in cands])
        base = (archive[-1][1], archive[-1][2]) if archive else (0, 0.0)
        ratio = (gain[:, 0] - base[0]) / (gain[:, 1] - base[1])
        S = S | cands[int(np.argmax(ratio))]
        archive.append((S, sim.f1_count(S), sim.f2(S)))
    return _result("Completion-Greedy", sim, archive, t0)


def hub_greedy(sim: RetrievalSimulator, locked=()) -> Result:
    t0, lock = time.perf_counter(), set(locked)
    order = [int(e) for e in np.argsort(-sim.workload.graph.mean_degree, kind="stable") if int(e) not in lock]
    sets = [frozenset(order[:k]) for k in range(1, min(sim.k_max, len(order)) + 1)]
    return _result("Hub-Greedy", sim, [(S, sim.f1_count(S), sim.f2(S)) for S in sets], t0)


def random_attack(sim: RetrievalSimulator, seed=0, locked=(), budget=5100) -> Result:
    t0, rng = time.perf_counter(), np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(sim.m), sorted(locked))
    top = min(sim.k_max, len(pool))
    if not top:
        return _result("Random-Attack", sim, [], t0)
    sets = [frozenset(int(e) for e in rng.choice(pool, int(rng.integers(1, top + 1)), replace=False))
            for _ in range(budget)]
    return _result("Random-Attack", sim, [(S, *f) for S, f in zip(sets, sim.evaluate(sets))], t0, evals=budget)
