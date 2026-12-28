"""External check of the structural model on HotpotQA with a real lexical retriever (BM25).

Attacked paragraphs are skipped and the next ones in the ranking move up. RetrieverCheck then asks,
under two criteria, whether the top-k list still supports the question.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from hypergraph import _norm, load_hotpotqa_raw


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.n, tokens = len(docs), [d.split() for d in docs]
        length = np.array([len(t) for t in tokens], float)
        norm = k1 * (1 - b + b * length / length.mean())
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(tokens):
            for word, tf in Counter(t).items():
                self.post.setdefault(word, []).append((i, tf))
        self.norm, self.k1 = norm, k1

    def rank(self, query: str) -> np.ndarray:
        score = np.zeros(self.n)
        for word in set(query.split()):
            if word in self.post:
                idx, tf = (np.array(x) for x in zip(*self.post[word]))
                idf = math.log(1 + (self.n - len(idx) + 0.5) / (len(idx) + 0.5))
                score[idx] += idf * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return np.argsort(-score, kind="stable")


class TfidfCosine:
    """A second lexical ranker, to test whether attacks built against BM25 carry over to another one."""

    def __init__(self, docs: list[str]):
        counts = [Counter(d.split()) for d in docs]
        df = Counter(w for c in counts for w in c)
        self.n, self.idf = len(docs), {w: math.log((1 + len(docs)) / (1 + m)) + 1 for w, m in df.items()}
        self.post: dict[str, list[tuple[int, float]]] = {}
        for i, c in enumerate(counts):
            vec = {w: (1 + math.log(tf)) * self.idf[w] for w, tf in c.items()}
            size = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for w, v in vec.items():
                self.post.setdefault(w, []).append((i, v / size))

    def rank(self, query: str) -> np.ndarray:
        score = np.zeros(self.n)
        for word in set(query.split()):
            for i, v in self.post.get(word, ()):
                score[i] += v * self.idf[word]
        return np.argsort(-score, kind="stable")


def answer_attack(check: "RetrieverCheck", k_max: int, time_limit: float = 300,
                  rng: np.random.Generator | None = None) -> tuple[frozenset, int, float]:
    """Exact attack on the retriever itself: the paragraphs whose removal loses the most answers.

    A question that succeeds before the attack is lost (z = 1) iff every answer paragraph a, at rank
    r_a, is attacked (x_a = 1) or stays outside the top k, i.e. at most r_a - k attacked paragraphs
    are ranked above it. Paragraphs at rank k + k_max or lower can never enter the top k.
    Optimal attacks tie heavily; rng picks among them at random (costs too small to trade an answer).
    Returns (attack, answers lost, proven upper bound).
    """
    k, pos = check.k, {}
    var = lambda d: pos.setdefault(int(d), len(pos))
    items, nq, M = [], 0, k + k_max
    for top, good, ok in zip(check.ranked, check.good, check.before["answer"]):
        if not ok:
            continue
        for r in np.flatnonzero(good[:k + k_max]):
            items.append((nq, var(top[r]), [var(d) for d in top[:r]], int(r)))
        nq += 1
    nx = len(pos)
    rows, cols, vals, hi = [], [], [], []
    for i, (q, a, above, r) in enumerate(items):        # sum_above - M x_a + M z_q <= r - k + M
        entries = [(j, 1.0) for j in above] + [(a, -float(M)), (nx + q, float(M))]
        rows += [i] * len(entries)
        cols += [c for c, _ in entries]
        vals += [v for _, v in entries]
        hi.append(r - k + M)
    budget = len(hi)
    rows += [budget] * nx
    cols += range(nx)
    vals += [1.0] * nx
    hi.append(k_max)
    A = sp.csr_matrix((vals, (rows, cols)), (len(hi), nx + nq))
    cost = np.zeros(nx) if rng is None else rng.random(nx) * 0.5 / (k_max + 1)
    res = milp(np.r_[cost, -np.ones(nq)], constraints=LinearConstraint(A, -np.inf, hi),
               integrality=np.ones(nx + nq), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.x is None:
        raise RuntimeError(f"HiGHS returned no attack: {res.message}")
    docs = np.empty(nx, int)
    for d, i in pos.items():
        docs[i] = d
    S = frozenset(int(d) for d in docs[res.x[:nx] > 0.5])
    lost = int((check.before["answer"] & ~check.supported(S)["answer"]).sum())   # re-check on the retriever
    bound = lost if res.status == 0 else math.floor(-res.mip_dual_bound + 0.5)
    if res.status == 0 and lost != round(-res.fun + cost @ res.x[:nx]):
        raise RuntimeError(f"program says {-res.fun} answers are lost, the retriever says {lost}")
    return S, lost, bound


def answer_greedy(check: "RetrieverCheck", k_max: int) -> tuple[frozenset, int]:
    """Baseline for answer_attack: repeatedly delete the paragraph that is the only answer paragraph
    in the current top k of the most questions."""
    S: set[int] = set()
    for _ in range(k_max):
        alive = check.supported(frozenset(S))["answer"] & check.before["answer"]
        only = Counter()
        for q in np.flatnonzero(alive):
            keep = ~np.isin(check.ranked[q], sorted(S))
            answers = check.ranked[q][keep][:check.k][check.good[q][keep][:check.k]]
            if len(answers) == 1:
                only[int(answers[0])] += 1
        if not only:
            break
        S.add(max(only, key=lambda d: (only[d], -d)))
    lost = int((check.before["answer"] & ~check.supported(frozenset(S))["answer"]).sum())
    return frozenset(S), lost


class RetrieverCheck:
    """Two criteria for "the top-k list still supports the question":

    answer: at least one of its paragraphs contains the answer string;
    path:   it contains every paragraph of at least one indexed path, which is what the model asks for.
    """

    def __init__(self, workload, top_k: int = 10, depth: int = 200, ranker=BM25):
        questions, paras, _ = load_hotpotqa_raw()
        text = [f" {_norm(t)} {_norm(x)} " for t, x in paras]
        bm25, self.k = ranker(text), top_k
        self.ranked, self.good, self.ids = [], [], []
        for i, q in enumerate(questions):
            ans = _norm(q["answer"])
            if not ans or ans in ("yes", "no"):
                continue                                    # string match cannot judge these
            top = bm25.rank(_norm(q["question"]))[:depth]
            self.ids.append(i)
            self.ranked.append(top)
            self.good.append(np.array([f" {ans} " in text[d] for d in top]))
        self.paths = [[frozenset(p) for p in workload.queries[i]] for i in self.ids]
        self.before = self.supported()
        # Skipping paragraphs only moves others up, so a question can fail the path criterion without
        # being predicted only if one of its indexed paths was not fully retrieved to begin with.
        self.open = sum(bool(ok) and any(not p <= set(top[:self.k].tolist()) for p in paths)
                        for ok, top, paths in zip(self.before["path"], self.ranked, self.paths))

    def supported(self, S=frozenset()) -> dict[str, np.ndarray]:
        """Both criteria for every checked question when the attacked paragraphs are skipped."""
        S = np.array(sorted(S), int)
        answer, path = [], []
        for top, good, paths in zip(self.ranked, self.good, self.paths):
            keep = ~np.isin(top, S)
            if keep.sum() < self.k:
                raise ValueError("ranking depth is too small for this attack")
            answer.append(bool(good[keep][:self.k].any()))
            found = set(top[keep][:self.k].tolist())
            path.append(any(p <= found for p in paths))
        return {"answer": np.array(answer), "path": np.array(path)}

    def compare(self, S, disrupted: np.ndarray) -> dict:
        """Model prediction (all indexed paths broken) against the questions really lost."""
        after, pred, out = self.supported(S), disrupted[self.ids], {"checked": len(self.ids), "path_undetermined": self.open}
        for c, before in self.before.items():
            lost = before & ~after[c]
            out |= {f"{c}_before": int(before.sum()), f"{c}_predicted": int((pred & before).sum()),
                    f"{c}_lost": int(lost.sum()), f"{c}_lost_and_predicted": int((pred & lost).sum())}
        return out
