"""Deterministic spreading activation over a Graphify knowledge graph.

This module is deliberately storage-agnostic. Seed scores may come from Graphify's
lexical scorer today and from Qdrant similarity hits later; edge strengths use the
typed confidence and numeric weight already present in graph.json.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import networkx as nx


_SCORE_NDIGITS = 9
_CONFIDENCE_STRENGTH = {
    "EXTRACTED": 1.0,
    "INFERRED": 0.6,
    "AMBIGUOUS": 0.3,
}


@dataclass(frozen=True)
class ActivationResult:
    """Activation scores plus the strongest deterministic traversal tree."""

    scores: dict[str, float]
    edges: list[tuple[str, str]]
    depths: dict[str, int]


def _finite_unit(value: Any, default: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return min(1.0, max(0.0, number))


def edge_strength(data: Mapping[str, Any]) -> float:
    """Return a bounded propagation strength for one typed graph edge."""

    confidence = str(data.get("confidence") or "EXTRACTED").upper()
    confidence_strength = _CONFIDENCE_STRENGTH.get(confidence, 0.3)
    return round(confidence_strength * _finite_unit(data.get("weight", 1.0)), _SCORE_NDIGITS)


def _parallel_edge_strength(graph: nx.Graph, source: str, target: str) -> float:
    raw = graph[source][target]
    if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
        strengths = [edge_strength(data) for data in raw.values()]
        return max(strengths, default=0.0)
    return edge_strength(raw)


def _overlay_multiplier(entry: Mapping[str, Any] | None) -> float:
    if not entry or entry.get("stale"):
        return 1.0
    score = _finite_unit(abs(entry.get("score", 0.0)), default=0.0)
    status = str(entry.get("status") or "").lower()
    if status == "preferred":
        return 1.0 + 0.25 * score
    if status == "contested" and str(entry.get("verdict") or "").lower() == "dead end":
        return 1.0 - 0.25 * score
    return 1.0


def spread(
    graph: nx.Graph,
    seeds: Mapping[str, float],
    *,
    decay: float,
    threshold: float,
    max_depth: int,
    hub_damping: bool = True,
    overlay: Mapping[str, Mapping[str, Any]] | None = None,
) -> ActivationResult:
    """Spread normalized seed activation through typed edges.

    Each node keeps the strongest path activation (rather than summing paths),
    preventing dense cycles from self-amplifying. Sorted iteration and rounded
    scores make results stable across graph insertion order and platforms.
    """

    decay = float(decay)
    threshold = float(threshold)
    if not math.isfinite(decay) or not 0.0 <= decay <= 1.0:
        raise ValueError("decay must be between 0 and 1")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    max_depth = max(0, int(max_depth))

    valid = {str(node): float(score) for node, score in seeds.items() if node in graph}
    peak = max((score for score in valid.values() if math.isfinite(score) and score > 0), default=0.0)
    if peak <= 0:
        return ActivationResult(scores={}, edges=[], depths={})

    scores = {
        node: round(max(0.0, score) / peak, _SCORE_NDIGITS)
        for node, score in sorted(valid.items())
        if math.isfinite(score) and score > 0
    }
    depths = {node: 0 for node in scores}
    frontier = dict(scores)
    parents: dict[str, str] = {}
    overlay = overlay or {}

    for depth in range(1, max_depth + 1):
        candidates: dict[str, tuple[float, str]] = {}
        for source in sorted(frontier):
            source_score = frontier[source]
            damping = 1.0
            if hub_damping:
                damping = 1.0 + math.log2(max(1, graph.degree(source)))
            for target in sorted(graph.neighbors(source), key=str):
                strength = _parallel_edge_strength(graph, source, target)
                propagated = source_score * decay * strength / damping
                propagated *= _overlay_multiplier(overlay.get(str(target)))
                propagated = round(min(1.0, propagated), _SCORE_NDIGITS)
                if propagated < threshold or propagated <= scores.get(str(target), 0.0):
                    continue
                current = candidates.get(str(target))
                candidate = (propagated, str(source))
                if current is None or candidate[0] > current[0] or (
                    candidate[0] == current[0] and candidate[1] < current[1]
                ):
                    candidates[str(target)] = candidate
        if not candidates:
            break
        frontier = {}
        for target in sorted(candidates):
            score, parent = candidates[target]
            scores[target] = score
            depths[target] = depth
            parents[target] = parent
            frontier[target] = score

    ordered_scores = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    ordered_edges = sorted(
        ((parent, target) for target, parent in parents.items()),
        key=lambda edge: (depths[edge[1]], edge[0], edge[1]),
    )
    ordered_depths = {node: depths[node] for node in ordered_scores}
    return ActivationResult(scores=ordered_scores, edges=ordered_edges, depths=ordered_depths)
