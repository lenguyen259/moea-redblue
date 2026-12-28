"""Vectorised blast radius f1, stealth cost f2, dominance and exact 2-D hypervolume."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from hypergraph import Workload


class RetrievalSimulator:
    """f1 is kept as an integer number of disrupted queries, so comparisons are exact."""

    def __init__(self, w: Workload, k_max: int = 10):
        if any(not q or any(not p for p in q) for q in w.queries):
            raise ValueError("every query needs a path and every path an edge")
        self.workload, self.k_max = w, k_max
        self.m, self.n_queries, self.cost = w.graph.m, len(w.queries), w.graph.cost
        paths = [p for q in w.queries for p in q]
        self.path_query = np.repeat(np.arange(self.n_queries), [len(q) for q in w.queries])
        self.path_counts = np.bincount(self.path_query, minlength=self.n_queries)
        rows = np.repeat(np.arange(len(paths)), [len(set(p)) for p in paths])
        cols = np.concatenate([np.array(sorted(set(p))) for p in paths])
        self.M_PE = sp.csr_matrix((np.ones(len(rows), np.int32), (rows, cols)), (len(paths), self.m))
        self.M_EP = self.M_PE.T.tocsr()
        self.M_QP = sp.csr_matrix((np.ones(len(paths), np.int32), (self.path_query, np.arange(len(paths)))),
                                  (self.n_queries, len(paths)))
        self.M_PQ = self.M_QP.T.tocsr()
        self.active = np.flatnonzero(np.diff(self.M_EP.indptr))
        self.coverage = np.diff(self.M_EP.indptr)
        touched = (self.M_QP @ self.M_PE).tocsr()
        self.query_coverage = np.bincount(touched.indices, minlength=self.m)   # queries using the edge
        self.ref_f2 = 1.05 * math.fsum(np.sort(self.cost)[-k_max:])
        self._cache: dict[frozenset, tuple[int, float]] = {}
        self.lookups = self.hits = 0

    def forget(self) -> None:
        """Empty the evaluation cache, so that timings of different methods are independent."""
        self._cache.clear()

    def broken_paths(self, S) -> np.ndarray:
        b = np.zeros(len(self.path_query), bool)
        for e in S:
            b[self.M_EP.indices[self.M_EP.indptr[e]:self.M_EP.indptr[e + 1]]] = True
        return b

    def disrupted(self, S) -> np.ndarray:
        """Boolean per query: all of its paths are broken."""
        return np.bincount(self.path_query[self.broken_paths(S)], minlength=self.n_queries) == self.path_counts

    def marginal(self, S) -> tuple[np.ndarray, np.ndarray]:
        """Per edge e: (queries newly disrupted by adding e to S, surviving paths through e)."""
        alive = np.flatnonzero(~self.broken_paths(S))
        left = np.bincount(self.path_query[alive], minlength=self.n_queries)
        M = (self.M_QP[:, alive] @ self.M_PE[alive]).tocsr()
        done = M.data == np.repeat(left, np.diff(M.indptr))
        return (np.bincount(M.indices[done], minlength=self.m),
                np.bincount(M.indices, weights=M.data, minlength=self.m))

    def f1_count(self, S) -> int:
        return int(self.disrupted(S).sum())

    def f2(self, S) -> float:
        return math.fsum(self.cost[e] for e in set(S))  # correctly rounded, so independent of order

    def evaluate(self, population: list[frozenset]) -> np.ndarray:
        """Rows (disrupted queries, stealth cost)."""
        self.lookups += len(population)
        todo = [S for S in dict.fromkeys(population) if S not in self._cache]
        self.hits += len(population) - len(todo)
        if todo:
            rows = np.repeat(np.arange(len(todo)), [len(S) for S in todo])
            cols = np.fromiter((e for S in todo for e in S), int, len(rows))
            X = sp.csr_matrix((np.ones(len(rows), np.int32), (rows, cols)), (len(todo), self.m))
            B = X @ self.M_EP
            B.data[:] = 1
            C = (B @ self.M_PQ).tocsr()
            full = C.data == self.path_counts[C.indices]
            f1 = np.bincount(np.repeat(np.arange(len(todo)), np.diff(C.indptr))[full], minlength=len(todo))
            for S, a in zip(todo, f1):
                self._cache[S] = (int(a), self.f2(S))
        return np.array([self._cache[S] for S in population], float)

    def hypervolume(self, points) -> float:
        """Area dominated above f1 = 0 and left of ref_f2, with f1 in [0,1] and f2 scaled by ref_f2."""
        area, prev = 0.0, 0.0
        for f1, f2 in pareto_front(points):
            if f2 < self.ref_f2:
                area += (f1 - prev) * (self.ref_f2 - f2)
                prev = f1
        return area / (self.n_queries * self.ref_f2)


def dominates(a, b) -> bool:
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def pareto_front(points) -> list[tuple[float, float]]:
    """Unique non-dominated (f1, f2) points, by increasing f2 and therefore increasing f1."""
    out: list[tuple[float, float]] = []
    for f1, f2 in sorted({(float(a), float(b)) for a, b in points}, key=lambda t: (t[1], -t[0])):
        if not out or f1 > out[-1][0]:
            out.append((f1, f2))
    return out
