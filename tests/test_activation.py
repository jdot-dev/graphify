from __future__ import annotations

import networkx as nx

from graphify.activation import edge_strength, spread


def test_spread_uses_confidence_weighted_decay_and_threshold() -> None:
    graph = nx.DiGraph()
    graph.add_edge("seed", "strong", confidence="EXTRACTED")
    graph.add_edge("seed", "weak", confidence="AMBIGUOUS")
    graph.add_edge("strong", "out", confidence="EXTRACTED")

    result = spread(
        graph,
        {"seed": 1.0},
        decay=0.5,
        threshold=0.0,
        max_depth=2,
        hub_damping=False,
    )

    assert result.scores == {
        "seed": 1.0,
        "strong": 0.5,
        "weak": 0.15,
        "out": 0.25,
    }

    pruned = spread(
        graph,
        {"seed": 1.0},
        decay=0.5,
        threshold=0.2,
        max_depth=2,
        hub_damping=False,
    )
    assert "weak" not in pruned.scores
    assert pruned.scores["out"] == 0.25


def test_edge_strength_clamps_weight_and_handles_confidence() -> None:
    assert edge_strength({"confidence": "EXTRACTED", "weight": 2}) == 1.0
    assert edge_strength({"confidence": "INFERRED", "weight": 0.5}) == 0.3
    assert edge_strength({"confidence": "AMBIGUOUS"}) == 0.3
    assert edge_strength({"confidence": "unknown"}) == 0.3
    assert edge_strength({"confidence": "EXTRACTED", "weight": "bad"}) == 1.0


def test_spread_is_deterministic_across_insertion_order() -> None:
    edges = [
        ("seed", "b", {"confidence": "INFERRED"}),
        ("seed", "a", {"confidence": "EXTRACTED"}),
        ("a", "out", {"confidence": "EXTRACTED"}),
        ("b", "out", {"confidence": "EXTRACTED"}),
    ]
    first = nx.Graph()
    second = nx.Graph()
    for source, target, data in edges:
        first.add_edge(source, target, **data)
    for source, target, data in reversed(edges):
        second.add_edge(source, target, **data)

    one = spread(first, {"seed": 1.0}, decay=0.5, threshold=0.0, max_depth=2)
    two = spread(second, {"seed": 1.0}, decay=0.5, threshold=0.0, max_depth=2)

    assert one == two


def test_spread_is_monotonic_for_threshold_and_depth() -> None:
    graph = nx.path_graph(["seed", "one", "two", "three"])
    nx.set_edge_attributes(graph, "EXTRACTED", "confidence")

    low = spread(graph, {"seed": 1.0}, decay=0.5, threshold=0.01, max_depth=3)
    high = spread(graph, {"seed": 1.0}, decay=0.5, threshold=0.2, max_depth=3)
    shallow = spread(graph, {"seed": 1.0}, decay=0.5, threshold=0.01, max_depth=1)

    assert set(high.scores) <= set(low.scores)
    assert set(shallow.scores) <= set(low.scores)
    assert "three" in low.scores
    assert "three" not in shallow.scores


def test_hub_damping_reduces_transit_activation() -> None:
    graph = nx.Graph()
    graph.add_edge("seed", "hub", confidence="EXTRACTED")
    for index in range(12):
        graph.add_edge("hub", f"leaf-{index}", confidence="EXTRACTED")

    damped = spread(
        graph, {"seed": 1.0}, decay=0.5, threshold=0.0, max_depth=2, hub_damping=True,
    )
    neutral = spread(
        graph, {"seed": 1.0}, decay=0.5, threshold=0.0, max_depth=2, hub_damping=False,
    )

    assert damped.scores["leaf-0"] < neutral.scores["leaf-0"]


def test_learning_overlay_primes_preferred_and_ignores_stale() -> None:
    graph = nx.Graph()
    graph.add_edge("seed", "preferred", confidence="EXTRACTED")
    graph.add_edge("seed", "plain", confidence="EXTRACTED")

    baseline = spread(
        graph, {"seed": 1.0}, decay=0.5, threshold=0.0,
        max_depth=1, hub_damping=False,
    )
    primed = spread(
        graph,
        {"seed": 1.0},
        decay=0.5,
        threshold=0.0,
        max_depth=1,
        hub_damping=False,
        overlay={"preferred": {"status": "preferred", "score": 1.0, "stale": False}},
    )
    stale = spread(
        graph,
        {"seed": 1.0},
        decay=0.5,
        threshold=0.0,
        max_depth=1,
        hub_damping=False,
        overlay={"preferred": {"status": "preferred", "score": 1.0, "stale": True}},
    )

    assert primed.scores["preferred"] > primed.scores["plain"]
    assert stale == baseline


def test_preferred_cycle_cannot_amplify_above_seed() -> None:
    graph = nx.Graph()
    graph.add_edge("seed", "preferred", confidence="EXTRACTED")

    result = spread(
        graph,
        {"seed": 1.0},
        decay=1.0,
        threshold=0.0,
        max_depth=6,
        hub_damping=False,
        overlay={"preferred": {"status": "preferred", "score": 1.0, "stale": False}},
    )

    assert result.scores["seed"] == 1.0
    assert result.scores["preferred"] == 1.0
