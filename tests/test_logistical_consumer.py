from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from uuid import UUID

import pytest

from graphify.logistical_consumer import (
    ENVELOPE_SCHEMA,
    compute_envelope_id,
    consume_directory,
    consume_manifest,
    graph_bytes,
    ledger_bytes,
    load_graph,
    load_ledger,
    provenance_for_chunks,
    rollback_source,
    state_bytes,
    validate_manifest,
)

_APPLIED = "2026-07-31T13:30:00Z"


def _manifest(
    *,
    source_id: str = "source-a",
    content: str = "artifact-a",
    path: str = "/tmp/source-a/artifact.txt",
    chunks: tuple[str, ...] = ("chunk-a",),
    emitted_at: str = "2026-07-31T13:20:00Z",
    source_locator: str | None = None,
) -> dict:
    digest = hashlib.sha256(content.encode()).hexdigest()
    manifest = {
        "schema": ENVELOPE_SCHEMA,
        "envelope_id": "pending",
        "emitted_at": emitted_at,
        "normalization_version": "vesper-ingest-v1",
        "job": {"id": str(UUID(int=1)), "source_id": source_id},
        "artifact": {
            "path": path,
            "source_locator": source_locator or f"file://{path}",
            "fingerprint": hashlib.sha256(f"{source_id}:{path}".encode()).hexdigest(),
            "content_hash": digest,
            "mime": "text/plain",
            "lane": "text",
        },
        "index": {
            "backend": "qdrant",
            "collection": "canary_logistical_graph_20260731",
            "chunk_ids": list(chunks),
            "chunk_count": len(chunks),
        },
        "provenance": {
            "producer": "@vesper/ingest",
            "producer_revision": "a9082ea",
            "trust": "local-discovered",
            "parent_envelope_ids": [],
        },
    }
    manifest["envelope_id"] = compute_envelope_id(manifest)
    return manifest


def _write(outbox: Path, manifest: dict) -> Path:
    outbox.mkdir(parents=True, exist_ok=True)
    name = manifest["envelope_id"].removeprefix("sha256:") + ".json"
    path = outbox / name
    path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return path


def _edge(graph, source: str, target: str, relation: str) -> dict:
    matches = [attrs for attrs in graph.get_edge_data(source, target).values() if attrs["relation"] == relation]
    assert len(matches) == 1
    return matches[0]


def test_deterministic_envelope_id_ignores_time_and_job_but_tracks_identity():
    first = _manifest()
    replay = deepcopy(first)
    replay["emitted_at"] = "2026-07-31T14:20:00Z"
    replay["job"]["id"] = str(UUID(int=2))
    assert compute_envelope_id(replay) == first["envelope_id"]
    changed = _manifest(content="artifact-b")
    assert compute_envelope_id(changed) != first["envelope_id"]


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda item: item["artifact"].__setitem__("content_hash", ""), "artifact.content_hash"),
        (lambda item: item["index"].__setitem__("chunk_count", 9), "chunk_count"),
        (lambda item: item["index"].__setitem__("chunk_ids", []), "chunk_ids"),
        (lambda item: item.__setitem__("envelope_id", "sha256:" + "0" * 64), "envelope_id mismatch"),
        (lambda item: item["artifact"].__setitem__("body", "must not leak"), "forbidden"),
    ],
)
def test_validation_fails_closed(mutate, error):
    manifest = _manifest()
    mutate(manifest)
    with pytest.raises(ValueError, match=error):
        validate_manifest(manifest)


def test_manifest_materializes_separate_typed_provenance_graph(tmp_path: Path):
    manifest = _manifest(chunks=("chunk-a", "chunk-b"))
    receipt = consume_manifest(_write(tmp_path / "outbox", manifest), tmp_path / "overlay", application_timestamp=_APPLIED)
    assert receipt == {"accepted": 1, "replayed": 0}

    graph = load_graph(tmp_path / "overlay")
    source = "source:source-a"
    artifact = f"artifact:{manifest['artifact']['content_hash']}"
    chunk = "chunk:chunk-a"
    manifest_node = f"manifest:{manifest['envelope_id']}"
    collection = "qdrant:canary_logistical_graph_20260731"
    assert graph.nodes[source]["type"] == "logistical_source"
    assert graph.nodes[artifact]["type"] == "logistical_artifact"
    assert graph.nodes[chunk]["type"] == "logistical_chunk"
    assert graph.nodes[manifest_node]["type"] == "ingest_manifest"
    assert graph.nodes[collection]["type"] == "qdrant_collection"
    for attrs in (
        _edge(graph, source, artifact, "has_artifact"),
        _edge(graph, artifact, chunk, "has_chunk"),
        _edge(graph, manifest_node, artifact, "asserts"),
        _edge(graph, chunk, collection, "indexed_in"),
    ):
        assert attrs["source_id"] == "source-a"
        assert attrs["envelope_id"] == manifest["envelope_id"]
        assert attrs["content_hash"] == manifest["artifact"]["content_hash"]
        assert attrs["source_locator"] == manifest["artifact"]["source_locator"]
        assert attrs["provenance_schema"] == ENVELOPE_SCHEMA


def test_replay_is_byte_identical_for_state_graph_and_ledger(tmp_path: Path):
    path = _write(tmp_path / "outbox", _manifest())
    consume_manifest(path, tmp_path / "overlay", application_timestamp=_APPLIED)
    before = (state_bytes(tmp_path / "overlay"), graph_bytes(tmp_path / "overlay"), ledger_bytes(tmp_path / "overlay"))
    receipt = consume_manifest(path, tmp_path / "overlay", application_timestamp="2026-07-31T15:00:00Z")
    after = (state_bytes(tmp_path / "overlay"), graph_bytes(tmp_path / "overlay"), ledger_bytes(tmp_path / "overlay"))
    assert receipt == {"accepted": 0, "replayed": 1}
    assert after == before


def test_same_id_different_canonical_content_conflicts_without_mutation(tmp_path: Path):
    first = _manifest()
    path = _write(tmp_path / "outbox", first)
    consume_manifest(path, tmp_path / "overlay", application_timestamp=_APPLIED)
    before = state_bytes(tmp_path / "overlay")
    conflicting = deepcopy(first)
    conflicting["emitted_at"] = "2026-07-31T15:00:00Z"  # valid ID; different canonical bytes
    path.write_text(json.dumps(conflicting), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting manifest"):
        consume_manifest(path, tmp_path / "overlay", application_timestamp=_APPLIED)
    assert state_bytes(tmp_path / "overlay") == before


def test_directory_validates_every_manifest_before_any_mutation(tmp_path: Path):
    outbox = tmp_path / "outbox"
    _write(outbox, _manifest())
    malformed = _manifest(source_id="source-b", content="artifact-b", path="/tmp/source-b/b.txt")
    malformed["index"]["chunk_count"] = 99
    _write(outbox, malformed)
    with pytest.raises(ValueError, match="chunk_count"):
        consume_directory(outbox, tmp_path / "overlay", application_timestamp=_APPLIED)
    assert not state_bytes(tmp_path / "overlay")


def test_shared_artifact_survives_source_rollback_and_replay_restores_stable_ids(tmp_path: Path):
    outbox = tmp_path / "outbox"
    shared = "same canonical plan"
    first = _manifest(source_id="source-a", content=shared, path="/tmp/a/plan.md", chunks=("a-1",))
    second = _manifest(source_id="source-b", content=shared, path="/tmp/b/plan.md", chunks=("b-1",))
    _write(outbox, first)
    second_path = _write(outbox, second)
    assert consume_directory(outbox, tmp_path / "overlay", application_timestamp=_APPLIED) == {
        "accepted": 2,
        "replayed": 0,
    }
    graph = load_graph(tmp_path / "overlay")
    artifact = f"artifact:{first['artifact']['content_hash']}"
    assert graph.nodes[artifact]["supporting_source_ids"] == ["source-a", "source-b"]

    rollback = rollback_source(tmp_path / "overlay", "source-b", application_timestamp="2026-07-31T14:00:00Z")
    assert rollback["changed"] is True
    graph = load_graph(tmp_path / "overlay")
    assert "source:source-b" not in graph
    assert artifact in graph
    assert graph.nodes[artifact]["supporting_source_ids"] == ["source-a"]
    assert "chunk:b-1" not in graph
    assert "chunk:a-1" in graph

    restore = consume_manifest(second_path, tmp_path / "overlay", application_timestamp="2026-07-31T15:00:00Z")
    assert restore == {"accepted": 1, "replayed": 0}
    graph = load_graph(tmp_path / "overlay")
    assert "source:source-b" in graph
    assert "chunk:b-1" in graph
    assert f"manifest:{second['envelope_id']}" in graph
    assert graph.nodes[artifact]["supporting_source_ids"] == ["source-a", "source-b"]


def test_persisted_reload_and_vector_seeded_spread_expose_exact_provenance(tmp_path: Path):
    manifest = _manifest(source_id="dispatch-log", content="LYNX-441 goes to H7", chunks=("dispatch:0",))
    _write(tmp_path / "outbox", manifest)
    consume_directory(tmp_path / "outbox", tmp_path / "overlay", application_timestamp=_APPLIED)

    # Reload functions parse persisted bytes each call; no process-local graph is reused.
    result = provenance_for_chunks(tmp_path / "overlay", ["dispatch:0"])
    assert result["seed_nodes"] == ["chunk:dispatch:0"]
    assert result["paths"] == [
        {
            "chunk_id": "dispatch:0",
            "content_hash": manifest["artifact"]["content_hash"],
            "source_id": "dispatch-log",
            "source_locator": manifest["artifact"]["source_locator"],
            "envelope_id": manifest["envelope_id"],
            "path": [
                "source:dispatch-log",
                f"artifact:{manifest['artifact']['content_hash']}",
                "chunk:dispatch:0",
            ],
            "manifest_node": f"manifest:{manifest['envelope_id']}",
        }
    ]
    scores = result["activation"]["scores"]
    assert scores["chunk:dispatch:0"] == 1.0
    assert f"artifact:{manifest['artifact']['content_hash']}" in scores
    assert "source:dispatch-log" in scores
    assert f"manifest:{manifest['envelope_id']}" in scores
    assert not any(node.startswith("qdrant:") for node in scores)
    assert not any(node.startswith("source:") and node != "source:dispatch-log" for node in scores)
    assert len(load_ledger(tmp_path / "overlay")) == 1
