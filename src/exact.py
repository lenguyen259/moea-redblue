"""Exact attacks by mixed-integer programming (HiGHS): maximum f1 and the full Pareto front."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from hypergraph import Workload


@dataclass
class Attack:
    edges: frozenset | None      # None: nothing feasible was found
    count: int                   # disrupted queries, recomputed from the edges
    bound: float                 # proven bound on the optimised quantity
    optimal: bool                # solved to optimality (or proven infeasible)
    seconds: float


class AttackModel:
    """Variables z_q (class q of identical queries disrupted) and x_e (edge e attacked).

    z_q <= sum of x_e over path p, for every inclusion-minimal path p of q. With x binary this
    is exactly "z_q may be 1 only if every path is hit".
    """

    def __init__(self, w: Workload, k_max: int = 10):
        self.k_max, self.w = k_max, w
        classes = Counter(self._reduce(q) for q in w.queries)
        self.queries, self.weight = list(classes), np.array(list(classes.values()), float)
        self.edges = np.array(sorted({e for q in self.queries for p in q for e in p}))
        self.pos = {int(e): i for i, e in enumerate(self.edges)}
        self.nq, self.nx = len(self.queries), len(self.edges)
        rows, cols, vals, r = [], [], [], 0
        for qi, q in enumerate(self.queries):
            for p in q:
                rows += [r] * (len(p) + 1)
                cols += [qi] + [self.nq + self.pos[e] for e in p]
                vals += [1.0] + [-1.0] * len(p)
                r += 1
        self.cover = sp.csr_matrix((vals, (rows, cols)), (r, self.nq + self.nx))
        self.cost = w.graph.cost[self.edges]

    @staticmethod
    def _reduce(q) -> tuple[tuple[int, ...], ...]:
        """Hitting a path also hits its supersets, so only inclusion-minimal paths matter."""
        sets = {frozenset(p) for p in q}
        return tuple(sorted(tuple(sorted(p)) for p in sets if not any(o < p for o in sets)))

    def count(self, S) -> int:
        S = set(S)
        return int(sum(w for q, w in zip(self.queries, self.weight) if all(not S.isdisjoint(p) for p in q)))

    def _solve(self, c, at_least=None, locked=(), time_limit=None) -> Attack:
        cons = [LinearConstraint(self.cover, -np.inf, 0.0),
                LinearConstraint(sp.csr_matrix(np.r_[np.zeros(self.nq), np.ones(self.nx)]), 0, self.k_max)]
        if at_least is not None:
            cons.append(LinearConstraint(sp.csr_matrix(np.r_[self.weight, np.zeros(self.nx)]), at_least, np.inf))
        ub = np.ones(self.nq + self.nx)
        for e in locked:
            if e in self.pos:
                ub[self.nq + self.pos[e]] = 0
        opts = {"mip_rel_gap": 0.0}
        if time_limit is not None:
            opts["time_limit"] = max(float(time_limit), 0.01)
        t0 = time.perf_counter()
        res = milp(c, constraints=cons, bounds=Bounds(0, ub), integrality=np.ones(self.nq + self.nx), options=opts)
        dt = time.perf_counter() - t0
        if res.status == 2:
            return Attack(None, 0, np.inf, True, dt)
        if res.status not in (0, 1):
            raise RuntimeError(f"HiGHS failed: {res.message}")
        bound = -np.inf if res.mip_dual_bound is None else float(res.mip_dual_bound)
        if res.x is None:
            return Attack(None, 0, bound, False, dt)
        S = frozenset(int(e) for e in self.edges[res.x[self.nq:] > 0.5])
        n = self.count(S)
        if len(S) > self.k_max or S & set(locked) or (at_least is not None and n < at_least):
            raise RuntimeError("solver returned a set that fails the exact re-check")
        return Attack(S, n, bound, res.status == 0, dt)

    def max_f1(self, locked=(), time_limit=None) -> Attack:
        a = self._solve(np.r_[-self.weight, np.zeros(self.nx)], locked=locked, time_limit=time_limit)
        a.bound = self.weight.sum() if not np.isfinite(a.bound) else float(np.floor(-a.bound + 1e-6))
        if a.optimal and a.count != a.bound:
            raise RuntimeError(f"claimed optimum {a.count} differs from its bound {a.bound}")
        return a

    def min_cost(self, at_least: int, locked=(), time_limit=None) -> Attack:
        """Cheapest attack that disrupts at least `at_least` queries."""
        return self._solve(np.r_[np.zeros(self.nq), self.cost], at_least, locked, time_limit)

    def min_size(self, at_least: int, locked=(), time_limit=None) -> Attack:
        """Smallest attack that disrupts at least `at_least` queries."""
        return self._solve(np.r_[np.zeros(self.nq), np.ones(self.nx)], at_least, locked, time_limit)

    def random_optimum(self, count: int, rng: np.random.Generator) -> Attack:
        """An attack on `count` queries that is cheapest for random edge costs: samples tied optima."""
        return self._solve(np.r_[np.zeros(self.nq), rng.random(self.nx)], count)

    def pareto_front(self, locked=(), time_limit=None) -> tuple[list[Attack], bool]:
        """All non-dominated values: f1 is an integer, so one min-cost solve per level is enough.

        Returns the attacks by increasing f1 and whether every solve was proven optimal.
        """
        top = self.max_f1(locked, time_limit)
        ok, out, k = top.optimal, [], 1
        while k <= top.count:
            a = self.min_cost(k, locked, time_limit)
            ok &= a.optimal
            if a.edges is None:
                break
            if out and self.stealth(a.edges) <= self.stealth(out[-1].edges):
                out.pop()  # same cost, more queries
            out.append(a)
            k = a.count + 1
        return out, ok

    def stealth(self, S) -> float:
        return math.fsum(self.w.graph.cost[e] for e in S)
