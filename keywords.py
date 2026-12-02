"""Keyword extraction two ways: TF-IDF and TextRank (pure python, no deps)."""
from __future__ import annotations
import math, re
from collections import Counter


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def words(text: str, stop: set[str]) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stop and len(w) > 2]


def load_stop() -> set[str]:
    return set("the a an and or but of to in on for with as at by from is are was were be been it its this that these those we you i he she they them his her their our your not no do does did have has had will would can could should about into over under between".split())


def tfidf_keywords(docs: list[str], top: int = 5, stop: set[str] | None = None) -> list[list[tuple[str, float]]]:
    stop = stop if stop is not None else load_stop()
    dws = [words(d, stop) for d in docs]
    df = Counter(w for ws in dws for w in set(ws))
    n = len(docs)
    out = []
    for ws in dws:
        tf = Counter(ws)
        total = max(sum(tf.values()), 1)
        scores = {w: (c / total) * math.log((1 + n) / (1 + df[w])) for w, c in tf.items()}
        out.append(sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top])
    return out


def textrank(text: str, top: int = 5, window: int = 4, iters: int = 30, d: float = 0.85,
             stop: set[str] | None = None) -> list[tuple[str, float]]:
    stop = stop if stop is not None else load_stop()
    seq = words(text, stop)
    if not seq:
        return []
    graph: dict[str, set[str]] = {}
    for i, w in enumerate(seq):
        for j in range(i + 1, min(i + window, len(seq))):
            graph.setdefault(w, set()).add(seq[j])
            graph.setdefault(seq[j], set()).add(w)
    scores = {w: 1.0 for w in graph}
    for _ in range(iters):
        new = {}
        for w, nbrs in graph.items():
            s = sum(scores[v] / len(graph[v]) for v in nbrs if graph[v])
            new[w] = (1 - d) + d * s
        scores = new
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top]
