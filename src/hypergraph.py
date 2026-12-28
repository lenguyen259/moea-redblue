"""N-ary knowledge hypergraphs, multi-path query workloads and dataset loaders.

A workload stores, for every query, a list of fallback paths; a path is the tuple of
hyperedge ids it needs. A query fails only when every one of its paths loses an edge.
"""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Hypergraph:
    """Hyperedges as sorted tuples of entity ids, with stealth cost c(e) = 1 + alpha ln(1 + mean degree)."""

    edges: list[tuple[int, ...]]
    n_entities: int
    alpha: float = 1.0
    H: sp.csc_matrix = field(init=False, repr=False)
    cost: np.ndarray = field(init=False, repr=False)
    mean_degree: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        arity = np.array([len(e) for e in self.edges])
        if (arity == 0).any() or any(len(set(e)) != len(e) for e in self.edges):
            raise ValueError("every hyperedge needs at least one entity and no repeats")
        rows = np.concatenate([np.asarray(e) for e in self.edges])
        cols = np.repeat(np.arange(len(self.edges)), arity)
        self.H = sp.csc_matrix((np.ones(len(rows)), (rows, cols)), (self.n_entities, len(self.edges)))
        degree = np.asarray(self.H.sum(axis=1)).ravel()
        self.mean_degree = np.asarray(self.H.T @ degree).ravel() / arity
        self.cost = 1.0 + self.alpha * np.log1p(self.mean_degree)

    @property
    def m(self) -> int:
        return len(self.edges)

    def incident(self) -> list[list[int]]:
        inc: list[list[int]] = [[] for _ in range(self.n_entities)]
        for i, e in enumerate(self.edges):
            for v in e:
                inc[v].append(i)
        return inc


@dataclass
class Workload:
    graph: Hypergraph
    queries: list[list[tuple[int, ...]]]
    name: str = ""

    def stats(self) -> dict:
        g, paths = self.graph, [p for q in self.queries for p in q]
        arity = [len(e) for e in g.edges]
        n_paths = Counter(len(q) for q in self.queries)
        no_common = sum(not set.intersection(*(set(p) for p in q)) for q in self.queries)
        return {
            "dataset": self.name, "entities": g.n_entities, "hyperedges": g.m,
            "incidence_nnz": sum(arity), "mean_arity": float(np.mean(arity)), "max_arity": max(arity),
            "queries": len(self.queries), "paths": len(paths), "mean_paths": len(paths) / len(self.queries),
            "single_path_share": n_paths[1] / len(self.queries),
            "needs_two_or_more_edges_share": no_common / len(self.queries),
            "active_hyperedges": len({e for p in paths for e in p}),
        }


# ---------------------------------------------------------------- JF17K

def load_jf17k(alpha: float = 1.0) -> Hypergraph:
    """Union of the train/valid/test splits; facts with the same entity set are one hyperedge."""
    ids: dict[str, int] = {}
    seen: dict[tuple[int, ...], None] = {}
    for split in ("train", "valid", "test"):
        with open(DATA / "jf17k" / f"{split}.txt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                # test.txt has an extra leading instance id: instance, relation, entities...
                ents = parts[2:] if split == "test" else parts[1:]
                seen[tuple(sorted({ids.setdefault(x, len(ids)) for x in ents}))] = None
    return Hypergraph(list(seen), len(ids), alpha)


def two_hop_workload(g: Hypergraph, n_queries: int = 1000, p_max: int = 3, seed: int = 0,
                     min_paths: int = 2, name: str = "jf17k") -> Workload:
    """Sample (source, target) entity pairs that need two facts, by random walk.

    The fallback paths of a pair are its p_max cheapest two-edge connections (total stealth
    cost, then ids), i.e. the most specific facts first. Pairs that share a fact, or that have
    fewer than min_paths connections, are rejected.
    """
    rng, inc = np.random.default_rng(seed), g.incident()
    sets = [set(e) for e in g.edges]
    queries, used = [], set()
    while len(queries) < n_queries:
        s = int(rng.integers(g.n_entities))
        e1 = inc[s][rng.integers(len(inc[s]))] if inc[s] else None
        if e1 is None or len(sets[e1]) < 2:
            continue
        v = int(rng.choice(sorted(sets[e1] - {s})))
        e2 = inc[v][rng.integers(len(inc[v]))]
        ends = sorted(sets[e2] - sets[e1])
        if not ends:
            continue
        t = int(rng.choice(ends))
        key = (min(s, t), max(s, t))
        if key in used or set(inc[s]) & set(inc[t]):
            continue
        by_entity: dict[int, list[int]] = {}
        for b in inc[t]:
            for x in sets[b]:
                by_entity.setdefault(x, []).append(b)
        pairs = {(a, b) for a in inc[s] for x in sets[a] for b in by_entity.get(x, ())}
        if len(pairs) < min_paths:
            continue
        used.add(key)
        ranked = sorted(pairs, key=lambda ab: (g.cost[ab[0]] + g.cost[ab[1]], ab))
        queries.append([tuple(sorted(p)) for p in ranked[:p_max]])
    return Workload(g, queries, name)


# ---------------------------------------------------------------- HotpotQA

_WORD = re.compile(r"\w+")
_SENTENCE_START = re.compile(r"[.!?]\W*$")


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _plain_title(title: str) -> str:
    return " ".join(_WORD.findall(re.sub(r"\s*\([^)]*\)$", "", title)))


def _mentions(text: str, by_name: dict[str, list[int]], longest: int) -> set[int]:
    """Titles whose words occur in the text with the same capitals.

    Every sentence starts with a capital, so a one-word title does not count there: "After" is
    not a mention of the novel "After...".
    """
    found, words, end = set(), [], 0
    for m in _WORD.finditer(text):
        words.append((m.group(), bool(_SENTENCE_START.search(text[end:m.start()])) if end else True))
        end = m.end()
    for i, (_, first) in enumerate(words):
        for k in range(2 if first else 1, min(longest, len(words) - i) + 1):
            found.update(by_name.get(" ".join(w for w, _ in words[i:i + k]), ()))
    return found


def load_hotpotqa_raw() -> tuple[list[dict], list[tuple[str, str]], dict[tuple[str, str], int]]:
    """Questions, unique paragraphs (title, text) and the paragraph index."""
    questions = json.loads((DATA / "hotpotqa" / "hotpotqa.json").read_text(encoding="utf-8"))
    index: dict[tuple[str, str], int] = {}
    for q in questions:
        # Some titles hold HTML entities ("Hall &amp; Oates") that the texts do not.
        q["context"] = [(html.unescape(t), [html.unescape(s) for s in sents]) for t, sents in q["context"]]
        q["supporting_facts"] = [(html.unescape(t), n) for t, n in q["supporting_facts"]]
        for title, sents in q["context"]:
            index.setdefault((title, "".join(sents)), len(index))
    return questions, list(index), index


def load_hotpotqa(alpha: float = 1.0) -> Workload:
    """One hyperedge per paragraph: its own title plus every other title its text mentions.

    First path of a question: its gold supporting paragraphs. Fallbacks: the same set with an
    answer-bearing gold paragraph replaced by another context paragraph that contains the
    answer and shares an entity with a remaining gold paragraph.
    """
    questions, paras, index = load_hotpotqa_raw()
    titles: dict[str, int] = {}
    for title, _ in paras:
        titles.setdefault(title, len(titles))
    by_name: dict[str, list[int]] = {}
    for title, i in titles.items():
        if len(name := _plain_title(title)) >= 4:
            by_name.setdefault(name, []).append(i)
    longest = max(len(n.split()) for n in by_name)
    norm_text, edges = [], []
    for title, text in paras:
        norm_text.append(f" {_norm(text)} ")
        edges.append(tuple(sorted({titles[title]} | _mentions(text, by_name, longest))))
    g = Hypergraph(edges, len(titles), alpha)
    queries = []
    for q in questions:
        ctx = [(t, index[(t, "".join(s))]) for t, s in q["context"]]
        gold_titles = {t for t, _ in q["supporting_facts"]}
        gold = sorted({i for t, i in ctx if t in gold_titles})
        if not gold:
            raise ValueError(f"no gold paragraph for {q['_id']}")
        paths, ans = [tuple(gold)], f" {_norm(q['answer'])} "
        if ans.strip() and ans.strip() not in ("yes", "no"):
            for old in (i for i in gold if ans in norm_text[i]):
                rest = [i for i in gold if i != old]
                for _, new in ctx:
                    linked = any(set(edges[new]) & set(edges[r]) for r in rest)
                    if new not in gold and ans in norm_text[new] and linked:
                        paths.append(tuple(sorted(rest + [new])))
        queries.append(list(dict.fromkeys(paths))[:3])
    return Workload(g, queries, "hotpotqa")


# ---------------------------------------------------------------- synthetic hub trap

def synthetic_hub_trap(seed: int = 0, n_entities: int = 2000, n_edges: int = 5000,
                       n_queries: int = 400, alpha: float = 1.0) -> Workload:
    """Rare low-degree bottleneck facts carry the queries; high-degree hub facts are decoys.

    A group has one source, 2-3 parallel bottleneck facts and 4 targets. A query asks for
    source -> target and falls back over two of the group's bottlenecks, so no single edge
    disrupts it. Group popularity is Zipf-like.
    """
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, ...]] = []
    groups, nxt = [], 0
    for _ in range(25):
        k = int(rng.integers(2, 4))
        src, mids, targets = nxt, list(range(nxt + 1, nxt + 1 + k)), list(range(nxt + 1 + k, nxt + 5 + k))
        nxt += 5 + k
        necks = []
        for mid in mids:
            neck = len(edges)
            edges.append((src, mid))
            legs = []
            for t in targets:
                legs.append(len(edges))
                edges.append((mid, t))
            necks.append((neck, legs))
        groups.append(necks)
    # decoys only use the remaining entities, with Zipf popularity, so they contain the hubs
    pool = np.arange(nxt, n_entities)
    w = 1.0 / np.arange(1, len(pool) + 1)
    w /= w.sum()
    seen = set(edges)
    while len(edges) < n_edges:
        e = tuple(sorted(int(x) for x in rng.choice(pool, size=int(rng.integers(2, 7)), replace=False, p=w)))
        if e not in seen:
            seen.add(e)
            edges.append(e)
    pop = 1.0 / np.arange(1, len(groups) + 1) ** 0.8
    queries = []
    for gi in rng.choice(len(groups), size=n_queries, p=pop / pop.sum()):
        necks, t = groups[gi], int(rng.integers(4))
        a, b = rng.choice(len(necks), size=2, replace=False)
        queries.append([tuple(sorted((necks[i][0], necks[i][1][t]))) for i in (a, b)])
    return Workload(Hypergraph(edges, n_entities, alpha), queries, "synthetic")


def load_workload(name: str, seed: int = 0, p_max: int = 3, n_queries: int = 1000,
                  min_paths: int = 2) -> Workload:
    if name == "synthetic":
        return synthetic_hub_trap(seed)
    if name == "jf17k":
        return two_hop_workload(load_jf17k(), n_queries, p_max, seed, min_paths)
    if name == "hotpotqa":
        return load_hotpotqa()
    raise ValueError(f"unknown dataset {name!r}")
