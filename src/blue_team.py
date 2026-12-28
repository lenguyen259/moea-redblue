"""Blue-Team hardening: heuristic lock rules and the exact min-max lock.

Key fact (proved in lean/MoeaRedBlueProofs.lean): with lock D the best attack disrupts at most t
queries if and only if D intersects every feasible attack that disrupts more than t queries. So the
best lock is found by implicit hitting set: collect attacks as cuts, solve for a lock that meets
them all, and ask the exact attacker for an attack that the lock misses. Attacks are also added as
residual cuts: whatever part of an attack stays unlocked still disrupts its queries.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from exact import AttackModel
from simulator import RetrievalSimulator


def criticality_lock(sim: RetrievalSimulator, front, budget: int) -> frozenset:
    """The first version's rule (its Eq. 7): sum over front sets containing e of 1 + 2 f1 + f1 / f2, ties by coverage, then cost."""
    w = np.zeros(sim.m)
    for S, count, f2 in front:
        f1 = count / sim.n_queries
        w[sorted(S)] += 1 + 2 * f1 + f1 / max(f2, 1e-9)
    return frozenset(int(e) for e in np.lexsort((sim.cost, -sim.coverage, -w))[:budget])


def hub_lock(sim: RetrievalSimulator, budget: int) -> frozenset:
    return frozenset(int(e) for e in np.argsort(-sim.workload.graph.mean_degree, kind="stable")[:budget])


def coverage_lock(sim: RetrievalSimulator, budget: int, rng=None) -> frozenset:
    """Edges used by the most queries: needs the workload but no attack at all.

    Ties go to edges on more paths, then to cheaper ones, or are random if rng is given.
    """
    if rng is not None:
        return frozenset(int(e) for e in np.lexsort((rng.random(sim.m), -sim.query_coverage))[:budget])
    return frozenset(int(e) for e in np.lexsort((sim.cost, -sim.coverage, -sim.query_coverage))[:budget])


def random_lock(sim: RetrievalSimulator, budget: int, seed: int) -> frozenset:
    return frozenset(int(e) for e in np.random.default_rng(seed).choice(sim.m, min(budget, sim.m), replace=False))


def random_active_lock(sim: RetrievalSimulator, budget: int, seed: int) -> frozenset:
    return frozenset(int(e) for e in np.random.default_rng(seed).choice(sim.active, min(budget, len(sim.active)), replace=False))


@dataclass
class LockResult:
    lock: frozenset
    upper: int          # exact optimal attack against `lock`
    lower: int          # no lock of this budget can go below this
    cuts: int
    solves: int
    seconds: float

    @property
    def certified(self) -> bool:
        return self.lower == self.upper


def _find_lock(model: AttackModel, hits: list[frozenset], strong: list[frozenset], budget: int, target: int,
               prefer: np.ndarray, time_limit: float):
    """A lock of at most `budget` edges that meets every set in `hits` and under which no attack in
    `strong`, reduced to its unlocked edges, still disrupts `target` queries.

    Returns (lock, None) if found, (None, True) if none exists, (None, False) if time ran out.
    Variables: d_e (lock e); per strong attack, w_p <= d_e for its edges e on path p, so w_p = 1 only
    if p is fully restored, and z_q >= 1 - sum of w_p, i.e. q stays disrupted if no path is restored.
    """
    edges = sorted(set().union(*hits, *strong))
    pos = {e: i for i, e in enumerate(edges)}
    n = len(edges)
    rows, cols, vals, lo, hi = [], [], [], [], []

    def row(items, low, high):
        r = len(lo)
        for c, v in items:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        lo.append(low)
        hi.append(high)

    row([(i, 1.0) for i in range(n)], 0, budget)
    for S in hits:
        row([(pos[e], 1.0) for e in sorted(S)], 1, np.inf)
    for S in strong:
        total, w_of = [], {}
        for q, weight in zip(model.queries, model.weight):
            hitters = [tuple(sorted(S.intersection(p))) for p in q]
            if not all(hitters):
                continue
            restored = []
            for h in sorted(set(hitters)):
                if len(h) == 1:
                    restored.append(pos[h[0]])
                    continue
                if h not in w_of:
                    w_of[h] = n
                    n += 1
                    for e in h:
                        row([(w_of[h], 1.0), (pos[e], -1.0)], -np.inf, 0)
                restored.append(w_of[h])
            row([(n, 1.0)] + [(c, 1.0) for c in restored], 1, np.inf)
            total.append((n, weight))
            n += 1
        row(total, 0, target - 1)
    A = sp.csr_matrix((vals, (rows, cols)), (len(lo), n))
    k = len(edges)
    c = np.r_[-prefer[edges], np.zeros(n - k)]
    res = milp(c, integrality=np.r_[np.ones(k), np.zeros(n - k)], bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, lo, hi),
               options={"time_limit": max(time_limit, 0.01), "mip_rel_gap": 0.2})
    if res.status == 2:
        return None, True
    if res.x is None:
        return None, False
    lock = {edges[i] for i in np.flatnonzero(res.x[:k] > 0.5)}
    if (len(lock) > budget or any(lock.isdisjoint(S) for S in hits)
            or any(model.count(S - lock) >= target for S in strong)):
        raise RuntimeError("solver returned a lock that fails the exact re-check")
    return lock, None


def optimal_lock(sim: RetrievalSimulator, model: AttackModel, budget: int, start: list[frozenset] = (),
                 time_limit: float = 600.0, batch: int = 4) -> LockResult:
    """Minimise, over locks of `budget` edges, the exact optimal blast radius.

    Binary search on t: "is there a lock whose residual is below t?". A yes gives a lock whose
    residual is then computed exactly (upper bound); a no is a proof (lower bound). Values of t
    that run out of their share of time are retried once at the end. If the total time runs out, both
    bounds are still valid but may differ.
    """
    t0 = time.perf_counter()
    solves, best, upper = 1, None, None
    for D in [coverage_lock(sim, budget), *start]:
        a = model.max_f1(D)
        solves += 1
        if upper is None or a.count < upper:
            best, upper = frozenset(D), a.count
    prefer = sim.query_coverage / sim.query_coverage.max()
    fill = [int(e) for e in np.argsort(-prefer, kind="stable")]
    cuts: list[tuple[int, frozenset]] = []                  # (queries it disrupts, small attack)
    strong: list[frozenset] = [model.max_f1().edges]        # strongest attacks against tried locks
    lower, unknown, retry = 0, set(), False

    def test(target: int, deadline: float):
        """A lock that no attack on >= target queries survives, or "none", or "timeout"."""
        nonlocal solves
        while True:
            left = deadline - time.perf_counter()
            if left <= 0:
                return "timeout"
            active = [S for n, S in cuts if n >= target]
            lock, infeasible = _find_lock(model, active, strong, budget, target, prefer, left)
            if lock is None:
                return "none" if infeasible else "timeout"
            lock |= set([e for e in fill if e not in lock][:budget - len(lock)])
            worst = model.max_f1(lock, max(deadline - time.perf_counter(), 0.5))
            solves += 1
            if worst.bound < target:
                return frozenset(lock)
            if worst.count >= target:
                strong.append(worst.edges)
            blocked, fresh = set(lock), 0
            while fresh < batch:                            # pairwise disjoint attacks that the lock misses
                a = model.min_size(target, blocked, max(deadline - time.perf_counter(), 0.5))
                solves += 1
                if a.edges is None:
                    if fresh == 0:
                        return frozenset(lock) if a.optimal else "timeout"
                    break
                cuts.append((a.count, a.edges))
                blocked |= a.edges
                fresh += 1

    while True:
        open_t = [t for t in range(lower + 1, upper + 1) if t not in unknown]
        left = time_limit - (time.perf_counter() - t0)
        if left <= 0 or lower == upper:
            break
        if not open_t:                                      # everything left timed out once: try again
            unknown, retry = set(), True
            continue
        below = [t for t in open_t if not unknown or t < min(unknown)]
        pool = below or open_t
        target = pool[len(pool) // 2]
        got = test(target, time.perf_counter() + (left if retry or len(open_t) == 1 else left / 4))
        if got == "none":
            lower = target
        elif got == "timeout":
            unknown.add(target)
        else:
            exact = model.max_f1(got)
            solves += 1
            if exact.count >= target:
                raise RuntimeError("lock misses an attack that the attacker model did not report")
            best, upper = got, exact.count
        unknown = {t for t in unknown if lower < t <= upper}
    return LockResult(best, upper, lower, len(cuts) + len(strong), solves, time.perf_counter() - t0)
