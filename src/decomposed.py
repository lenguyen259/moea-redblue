"""Exact min-max lock when the queries split into small groups that share no fact.

A query only links the facts on its paths. If the facts fall into components, an attack on one
component never affects the queries of another, so (a) the best attack is a knapsack over the
components and (b) a lock only matters through each component's attack curve
f_c(k) = most queries of c disrupted by k unlocked facts. Curves of every lock of a small component
are enumerated, and one integer program picks one lock per component: binary x_{c,o} choose the
option, continuous V_c(k) >= V_{c-1}(k-j) + sum_o f_o(j) x_{c,o} is the attacker's knapsack.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components

from blue_team import LockResult
from exact import AttackModel


def components(model: AttackModel) -> list[tuple[list[int], list[int]]]:
    """(facts, query indices) of every component of the fact-query incidence graph."""
    facts = sorted({e for q in model.queries for p in q for e in p})
    pos = {e: i for i, e in enumerate(facts)}
    n = len(facts)
    rows, cols = zip(*[(pos[e], n + j) for j, q in enumerate(model.queries) for p in q for e in p])
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), (n + len(model.queries),) * 2)
    _, label = connected_components(A, directed=False)
    out: dict[int, tuple[list, list]] = {}
    for i, e in enumerate(facts):
        out.setdefault(int(label[i]), ([], []))[0].append(e)
    for j in range(len(model.queries)):
        out[int(label[n + j])][1].append(j)
    return list(out.values())


def lock_options(model: AttackModel, facts: list[int], queries: list[int], budget: int):
    """Undominated (size, attack curve, lock) triples of one component."""
    s, K = len(facts), model.k_max
    pos = {e: i for i, e in enumerate(facts)}
    masks = np.arange(1 << s)
    value = np.zeros(1 << s)
    for j in queries:
        hit = np.ones(1 << s, bool)
        for p in model.queries[j]:
            hit &= (masks & sum(1 << pos[e] for e in p)) != 0
        value += model.weight[j] * hit
    size = sum((masks >> i) & 1 for i in range(s))
    best = np.zeros((1 << s, K + 1))                        # best[m, k]: attack inside m with <= k facts
    for k in range(K + 1):
        t = np.where(size <= k, value, 0.0)
        for i in range(s):
            with_i = masks[(masks >> i) & 1 == 1]
            t[with_i] = np.maximum(t[with_i], t[with_i ^ (1 << i)])
        best[:, k] = t
    full = (1 << s) - 1
    locks = masks[size <= budget]
    locks = locks[np.argsort(size[locks], kind="stable")]
    kept_b, kept_c, kept_m = [], np.empty((0, K + 1)), []
    seen = set()
    for m in locks:
        c = best[full ^ m]
        key = c.tobytes()
        if key in seen or (len(kept_b) and np.all(kept_c <= c, axis=1).any()):
            continue                                        # an earlier, no larger lock is at least as good
        seen.add(key)
        kept_b.append(int(size[m]))
        kept_c = np.vstack([kept_c, c])
        kept_m.append(frozenset(facts[i] for i in range(s) if m >> i & 1))
    return kept_b, kept_c, kept_m


def decomposed_lock(model: AttackModel, budget: int, time_limit: float = 600, max_facts: int = 20) -> LockResult:
    t0 = time.perf_counter()
    comps = components(model)
    if max(len(f) for f, _ in comps) > max_facts:
        raise ValueError(f"a component has more than {max_facts} facts")
    opts = [lock_options(model, f, q, budget) for f, q in comps]
    K, C = model.k_max, len(comps)
    start = np.cumsum([0] + [len(o[0]) for o in opts])
    nx = int(start[-1])
    nv = nx + C * (K + 1)
    V = lambda c, k: nx + c * (K + 1) + k
    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(entries, a, b):
        for col, v in entries:
            rows.append(len(lo)); cols.append(col); vals.append(v)
        lo.append(a); hi.append(b)

    for c, (sizes, curves, _) in enumerate(opts):
        add([(start[c] + o, 1.0) for o in range(len(sizes))], 1, 1)
        for k in range(K + 1):
            for j in range(k + 1):
                e = [(V(c, k), 1.0)] + [(start[c] + o, -curves[o, j]) for o in range(len(sizes)) if curves[o, j]]
                if c:
                    e.append((V(c - 1, k - j), -1.0))
                add(e, 0, np.inf)
    add([(start[c] + o, float(b)) for c, (sizes, _, _) in enumerate(opts) for o, b in enumerate(sizes) if b], 0, budget)
    obj = np.zeros(nv)
    obj[V(C - 1, K)] = 1
    A = sp.csr_matrix((vals, (rows, cols)), (len(lo), nv))
    res = milp(obj, constraints=LinearConstraint(A, lo, hi), integrality=np.r_[np.ones(nx), np.zeros(nv - nx)],
               bounds=Bounds(0, np.r_[np.ones(nx), np.full(nv - nx, np.inf)]),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.x is None:
        raise RuntimeError(f"HiGHS returned no lock: {res.message}")
    lock = frozenset().union(*[m for c, (_, _, ms) in enumerate(opts) for o, m in enumerate(ms) if res.x[start[c] + o] > 0.5])
    upper = model.max_f1(lock).count                        # independent check with the attack program
    lower = upper if res.status == 0 else int(np.ceil(res.mip_dual_bound - 1e-6))
    if res.status == 0 and upper != round(res.fun):
        raise RuntimeError(f"decomposed value {res.fun} differs from the exact attack {upper}")
    return LockResult(lock, upper, lower, len(lo), 1, time.perf_counter() - t0)
