"""External check of the structural model on HotpotQA with a real lexical retriever (BM25).

Attacked paragraphs are skipped and the next ones in the ranking move up. RetrieverCheck then asks,
under two criteria, whether the top-k list still supports the question.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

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


class RetrieverCheck:
    """Two criteria for "the top-k list still supports the question":

    answer: at least one of its paragraphs contains the answer string;
    path:   it contains every paragraph of at least one indexed path, which is what the model asks for.
    """

    def __init__(self, workload, top_k: int = 10, depth: int = 200):
        questions, paras, _ = load_hotpotqa_raw()
        text = [f" {_norm(t)} {_norm(x)} " for t, x in paras]
        bm25, self.k = BM25(text), top_k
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
