"""External check of the structural model on HotpotQA with a real lexical retriever (BM25).

A question counts as answerable if one of its top-k paragraphs contains the answer string. Attacked
paragraphs are lost and the retriever falls back to the next ones in its ranking.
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
    def __init__(self, top_k: int = 10, depth: int = 200):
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

    def answerable(self, S=frozenset()) -> np.ndarray:
        """Per checked question: does the top-k list, without the attacked paragraphs, hold the answer?"""
        S = np.array(sorted(S), int)
        out = []
        for top, good in zip(self.ranked, self.good):
            keep = ~np.isin(top, S)
            if keep.sum() < self.k:
                raise ValueError("ranking depth is too small for this attack")
            out.append(bool(good[keep][:self.k].any()))
        return np.array(out)

    def compare(self, S, disrupted: np.ndarray) -> dict:
        """Model prediction (all fallback paths broken) against the retriever's real failures."""
        before, after = self.answerable(), self.answerable(S)
        lost, pred = before & ~after, disrupted[self.ids]
        return {"checked": len(before), "answerable_before": int(before.sum()), "answerable_after": int(after.sum()),
                "lost": int(lost.sum()), "predicted": int((pred & before).sum()),
                "predicted_and_lost": int((pred & lost).sum())}
