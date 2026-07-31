"""Durable Vesper accepted-manifest consumer for a Graphify logistical overlay.

The overlay is intentionally separate from Graphify's extracted structural graph.  A
single atomically replaced state file contains both the derived NetworkX graph and
its append-only consumer ledger, so a process crash cannot expose a new graph with
an old ledger (or the reverse).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from uuid import UUID

import networkx as nx
from networkx.readwrite import json_graph

from graphify.paths import write_text_atomic

ENVELOPE_SCHEMA = "vesper.accepted_ingest.v1"
NORMALIZATION_VERSION = "vesper-ingest-v1"
OVERLAY_SCHEMA = "graphify.logistical_overlay.v1"
STATE_FILE = "logistical-overlay.json"
PROVENANCE_SCHEMA = ENVELOPE_SCHEMA
_FORBIDDEN_BODY_KEYS = frozenset({"body", "content", "text", "secret", "password", "token", "environment", "env"})


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def _validate_utc_timestamp(value: Any, field: str) -> str:
    text = _nonempty(value, field)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an RFC3339 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{field} must be UTC")
    return text


def _assert_no_bodies(value: Any, prefix: str = "manifest") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in _FORBIDDEN_BODY_KEYS:
                raise ValueError(f"{prefix}.{key} is forbidden in an accepted envelope")
            _assert_no_bodies(child, f"{prefix}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_bodies(child, f"{prefix}[{index}]")


def _identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": manifest["schema"],
        "source_id": manifest["job"]["source_id"],
        "content_hash": manifest["artifact"]["content_hash"],
        "path": manifest["artifact"]["path"],
        "normalization_version": manifest["normalization_version"],
        "chunk_ids": sorted(manifest["index"]["chunk_ids"]),
    }


def compute_envelope_id(manifest: Mapping[str, Any]) -> str:
    """Compute the contract's cross-language deterministic envelope ID."""
    payload = json.dumps(_identity(manifest), ensure_ascii=False, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    return f"sha256:{hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()}"


def validate_manifest(raw: Any) -> dict[str, Any]:
    manifest = _mapping(raw, "manifest")
    _assert_no_bodies(manifest)

    schema = _nonempty(manifest.get("schema"), "schema")
    if schema != ENVELOPE_SCHEMA:
        raise ValueError(f"unsupported schema: {schema}")
    normalization = _nonempty(manifest.get("normalization_version"), "normalization_version")
    if normalization != NORMALIZATION_VERSION:
        raise ValueError(f"unsupported normalization_version: {normalization}")
    _validate_utc_timestamp(manifest.get("emitted_at"), "emitted_at")

    job = _mapping(manifest.get("job"), "job")
    job_id = _nonempty(job.get("id"), "job.id")
    try:
        UUID(job_id)
    except ValueError as exc:
        raise ValueError("job.id must be a UUID") from exc
    _nonempty(job.get("source_id"), "job.source_id")

    artifact = _mapping(manifest.get("artifact"), "artifact")
    for field in ("path", "source_locator", "fingerprint", "content_hash", "mime", "lane"):
        _nonempty(artifact.get(field), f"artifact.{field}")
    content_hash = artifact["content_hash"]
    if len(content_hash) != 64 or any(char not in "0123456789abcdefABCDEF" for char in content_hash):
        raise ValueError("artifact.content_hash must be a 64-character hexadecimal digest")

    index = _mapping(manifest.get("index"), "index")
    if index.get("backend") != "qdrant":
        raise ValueError("index.backend must be qdrant")
    _nonempty(index.get("collection"), "index.collection")
    chunk_ids = _list(index.get("chunk_ids"), "index.chunk_ids")
    if not chunk_ids:
        raise ValueError("index.chunk_ids must be non-empty")
    normalized_chunk_ids = [_nonempty(chunk_id, "index.chunk_ids[]") for chunk_id in chunk_ids]
    if len(set(normalized_chunk_ids)) != len(normalized_chunk_ids):
        raise ValueError("index.chunk_ids must not contain duplicates")
    if not isinstance(index.get("chunk_count"), int) or index["chunk_count"] != len(chunk_ids):
        raise ValueError("index.chunk_count must equal len(index.chunk_ids)")

    provenance = _mapping(manifest.get("provenance"), "provenance")
    for field in ("producer", "producer_revision", "trust"):
        _nonempty(provenance.get(field), f"provenance.{field}")
    parents = _list(provenance.get("parent_envelope_ids"), "provenance.parent_envelope_ids")
    for parent in parents:
        _nonempty(parent, "provenance.parent_envelope_ids[]")

    envelope_id = _nonempty(manifest.get("envelope_id"), "envelope_id")
    expected = compute_envelope_id(manifest)
    if envelope_id != expected:
        raise ValueError(f"envelope_id mismatch: expected {expected}")
    return json.loads(canonical_manifest_bytes(manifest))


def _empty_state() -> dict[str, Any]:
    graph = nx.MultiDiGraph()
    return {
        "schema": OVERLAY_SCHEMA,
        "revision": 1,
        "graph": _graph_data(graph),
        "ledger": [],
    }


def _graph_data(graph: nx.MultiDiGraph) -> dict[str, Any]:
    try:
        return json_graph.node_link_data(graph, edges="links")
    except TypeError:  # networkx < 3.4
        return json_graph.node_link_data(graph)


def _graph_from_data(data: Mapping[str, Any]) -> nx.MultiDiGraph:
    try:
        graph = json_graph.node_link_graph(dict(data), edges="links")
    except TypeError:
        graph = json_graph.node_link_graph(dict(data))
    if not isinstance(graph, nx.MultiDiGraph):
        graph = nx.MultiDiGraph(graph)
    return graph


def state_path(overlay_dir: str | Path) -> Path:
    return Path(overlay_dir) / STATE_FILE


def load_state(overlay_dir: str | Path) -> dict[str, Any]:
    path = state_path(overlay_dir)
    if not path.exists():
        return _empty_state()
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid logistical overlay state: {path}") from exc
    if not isinstance(state, dict) or state.get("schema") != OVERLAY_SCHEMA:
        raise ValueError(f"unsupported logistical overlay state: {path}")
    if not isinstance(state.get("ledger"), list) or not isinstance(state.get("graph"), dict):
        raise ValueError(f"malformed logistical overlay state: {path}")
    return state


def load_graph(overlay_dir: str | Path) -> nx.MultiDiGraph:
    return _graph_from_data(load_state(overlay_dir)["graph"])


def load_ledger(overlay_dir: str | Path) -> list[dict[str, Any]]:
    return list(load_state(overlay_dir)["ledger"])


def graph_bytes(overlay_dir: str | Path) -> bytes:
    graph = load_state(overlay_dir)["graph"]
    return json.dumps(graph, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def ledger_bytes(overlay_dir: str | Path) -> bytes:
    ledger = load_state(overlay_dir)["ledger"]
    return b"".join(canonical_manifest_bytes(event) + b"\n" for event in ledger)


def state_bytes(overlay_dir: str | Path) -> bytes:
    path = state_path(overlay_dir)
    return path.read_bytes() if path.exists() else b""


def _write_state(overlay_dir: str | Path, state: Mapping[str, Any]) -> None:
    directory = Path(overlay_dir)
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    write_text_atomic(state_path(directory), text)


@contextlib.contextmanager
def _locked(overlay_dir: str | Path) -> Iterator[None]:
    directory = Path(overlay_dir)
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".logistical-overlay.lock"
    handle = lock_path.open("a+")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Windows fallback
            pass
        yield
    finally:
        handle.close()


def _active_accepts(ledger: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    active: dict[str, dict[str, Any]] = {}
    for event in ledger:
        operation = event.get("operation")
        if operation == "accepted":
            active[str(event["envelope_id"])] = dict(event)
        elif operation == "rollback_source":
            source_id = event.get("source_id")
            active = {key: value for key, value in active.items() if value.get("source_id") != source_id}
    return active


def _edge_attrs(manifest: Mapping[str, Any], relation: str) -> dict[str, Any]:
    return {
        "relation": relation,
        "source_id": manifest["job"]["source_id"],
        "envelope_id": manifest["envelope_id"],
        "content_hash": manifest["artifact"]["content_hash"],
        "source_locator": manifest["artifact"]["source_locator"],
        "provenance_schema": PROVENANCE_SCHEMA,
        "confidence": "EXTRACTED",
        "weight": 1.0,
    }


def _rebuild_graph(active: Mapping[str, Mapping[str, Any]]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    artifact_support: dict[str, dict[str, set[str]]] = {}
    source_support: dict[str, dict[str, set[str]]] = {}

    for envelope_id in sorted(active):
        manifest = active[envelope_id]["manifest"]
        source_id = manifest["job"]["source_id"]
        artifact = manifest["artifact"]
        content_hash = artifact["content_hash"]
        source_locator = artifact["source_locator"]
        source_node = f"source:{source_id}"
        artifact_node = f"artifact:{content_hash}"
        manifest_node = f"manifest:{envelope_id}"
        collection_node = f"qdrant:{manifest['index']['collection']}"

        source_sets = source_support.setdefault(
            source_node,
            {"envelope_ids": set(), "content_hashes": set(), "source_locators": set()},
        )
        source_sets["envelope_ids"].add(envelope_id)
        source_sets["content_hashes"].add(content_hash)
        source_sets["source_locators"].add(source_locator)

        artifact_sets = artifact_support.setdefault(
            artifact_node,
            {"supporting_source_ids": set(), "envelope_ids": set(), "source_locators": set()},
        )
        artifact_sets["supporting_source_ids"].add(source_id)
        artifact_sets["envelope_ids"].add(envelope_id)
        artifact_sets["source_locators"].add(source_locator)

        graph.add_node(
            manifest_node,
            type="ingest_manifest",
            envelope_id=envelope_id,
            source_id=source_id,
            content_hash=content_hash,
            source_locator=source_locator,
            provenance_schema=PROVENANCE_SCHEMA,
            manifest_digest=active[envelope_id]["manifest_digest"],
        )
        graph.add_node(
            collection_node,
            type="qdrant_collection",
            collection=manifest["index"]["collection"],
            provenance_schema=PROVENANCE_SCHEMA,
        )

        def add_edge(source: str, target: str, relation: str, suffix: str) -> None:
            key = f"{envelope_id}|{suffix}"
            graph.add_edge(source, target, key=key, **_edge_attrs(manifest, relation))

        add_edge(source_node, artifact_node, "has_artifact", "source-artifact")
        add_edge(manifest_node, artifact_node, "asserts", "manifest-artifact")
        for chunk_id in sorted(manifest["index"]["chunk_ids"]):
            chunk_node = f"chunk:{chunk_id}"
            existing = graph.nodes.get(chunk_node, {})
            if existing and (
                existing.get("source_id") != source_id or existing.get("content_hash") != content_hash
            ):
                raise ValueError(f"conflicting ownership for chunk id: {chunk_id}")
            graph.add_node(
                chunk_node,
                type="logistical_chunk",
                chunk_id=chunk_id,
                source_id=source_id,
                envelope_id=envelope_id,
                content_hash=content_hash,
                source_locator=source_locator,
                provenance_schema=PROVENANCE_SCHEMA,
            )
            add_edge(artifact_node, chunk_node, "has_chunk", f"artifact-chunk:{chunk_id}")
            add_edge(chunk_node, collection_node, "indexed_in", f"chunk-collection:{chunk_id}")

    for source_node, support in source_support.items():
        graph.add_node(
            source_node,
            type="logistical_source",
            source_id=source_node.removeprefix("source:"),
            envelope_ids=sorted(support["envelope_ids"]),
            content_hashes=sorted(support["content_hashes"]),
            source_locators=sorted(support["source_locators"]),
            provenance_schema=PROVENANCE_SCHEMA,
        )
    for artifact_node, support in artifact_support.items():
        graph.add_node(
            artifact_node,
            type="logistical_artifact",
            content_hash=artifact_node.removeprefix("artifact:"),
            supporting_source_ids=sorted(support["supporting_source_ids"]),
            envelope_ids=sorted(support["envelope_ids"]),
            source_locators=sorted(support["source_locators"]),
            provenance_schema=PROVENANCE_SCHEMA,
        )
    return graph


def _accept_event(manifest: Mapping[str, Any], application_timestamp: str) -> dict[str, Any]:
    return {
        "operation": "accepted",
        "envelope_id": manifest["envelope_id"],
        "manifest_digest": manifest_digest(manifest),
        "source_id": manifest["job"]["source_id"],
        "application_timestamp": application_timestamp,
        "manifest": dict(manifest),
    }


def _apply_manifests(
    state: dict[str, Any], manifests: Iterable[Mapping[str, Any]], application_timestamp: str
) -> tuple[dict[str, Any], dict[str, int]]:
    ledger = list(state["ledger"])
    active = _active_accepts(ledger)
    known_digests: dict[str, str] = {}
    for event in ledger:
        if event.get("operation") == "accepted":
            envelope_id = str(event["envelope_id"])
            digest = str(event["manifest_digest"])
            previous = known_digests.setdefault(envelope_id, digest)
            if previous != digest:
                raise ValueError(f"ledger contains conflicting digest for envelope: {envelope_id}")

    accepted = replayed = 0
    for manifest in manifests:
        envelope_id = manifest["envelope_id"]
        digest = manifest_digest(manifest)
        if envelope_id in known_digests and known_digests[envelope_id] != digest:
            raise ValueError(f"conflicting manifest for envelope: {envelope_id}")
        if envelope_id in active:
            replayed += 1
            continue
        event = _accept_event(manifest, application_timestamp)
        ledger.append(event)
        active[envelope_id] = event
        known_digests[envelope_id] = digest
        accepted += 1

    if accepted == 0:
        return state, {"accepted": 0, "replayed": replayed}
    graph = _rebuild_graph(active)
    return {
        "schema": OVERLAY_SCHEMA,
        "revision": int(state.get("revision", 0)) + 1,
        "graph": _graph_data(graph),
        "ledger": ledger,
    }, {"accepted": accepted, "replayed": replayed}


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON manifest: {path}") from exc
    manifest = validate_manifest(raw)
    expected_name = f"{manifest['envelope_id'].removeprefix('sha256:')}.json"
    if path.suffix == ".json" and path.name != expected_name:
        raise ValueError(f"manifest filename mismatch: expected {expected_name}")
    return manifest


def consume_manifest(
    manifest_path: str | Path,
    overlay_dir: str | Path,
    *,
    application_timestamp: str | None = None,
) -> dict[str, int]:
    path = Path(manifest_path)
    manifest = _read_manifest(path)
    applied_at = application_timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _validate_utc_timestamp(applied_at, "application_timestamp")
    with _locked(overlay_dir):
        state = load_state(overlay_dir)
        updated, receipt = _apply_manifests(state, [manifest], applied_at)
        if updated is not state:
            _write_state(overlay_dir, updated)
        return receipt


def consume_directory(
    outbox_dir: str | Path,
    overlay_dir: str | Path,
    *,
    application_timestamp: str | None = None,
) -> dict[str, int]:
    outbox = Path(outbox_dir)
    if not outbox.is_dir():
        raise ValueError(f"outbox path must be a directory: {outbox}")
    paths = sorted(outbox.glob("*.json"))
    manifests = [_read_manifest(path) for path in paths]  # validate all before mutation
    applied_at = application_timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _validate_utc_timestamp(applied_at, "application_timestamp")
    with _locked(overlay_dir):
        state = load_state(overlay_dir)
        updated, receipt = _apply_manifests(state, manifests, applied_at)
        if updated is not state:
            _write_state(overlay_dir, updated)
        return receipt


def rollback_source(
    overlay_dir: str | Path,
    source_id: str,
    *,
    application_timestamp: str | None = None,
) -> dict[str, Any]:
    source_id = _nonempty(source_id, "source_id")
    applied_at = application_timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _validate_utc_timestamp(applied_at, "application_timestamp")
    with _locked(overlay_dir):
        state = load_state(overlay_dir)
        ledger = list(state["ledger"])
        active = _active_accepts(ledger)
        removed = sorted(key for key, event in active.items() if event.get("source_id") == source_id)
        if not removed:
            return {"source_id": source_id, "removed_envelope_ids": [], "changed": False}
        ledger.append(
            {
                "operation": "rollback_source",
                "source_id": source_id,
                "removed_envelope_ids": removed,
                "application_timestamp": applied_at,
            }
        )
        active = _active_accepts(ledger)
        graph = _rebuild_graph(active)
        updated = {
            "schema": OVERLAY_SCHEMA,
            "revision": int(state.get("revision", 0)) + 1,
            "graph": _graph_data(graph),
            "ledger": ledger,
        }
        _write_state(overlay_dir, updated)
        return {"source_id": source_id, "removed_envelope_ids": removed, "changed": True}


def provenance_for_chunks(
    overlay_dir: str | Path,
    chunk_ids: Iterable[str],
    *,
    spread: bool = True,
) -> dict[str, Any]:
    """Return source→artifact→chunk provenance paths for persisted vector hits."""
    graph = load_graph(overlay_dir)
    seeds = [f"chunk:{chunk_id}" for chunk_id in chunk_ids if f"chunk:{chunk_id}" in graph]
    paths: list[dict[str, Any]] = []
    for chunk_node in sorted(seeds):
        chunk = graph.nodes[chunk_node]
        for artifact_node in sorted(graph.predecessors(chunk_node)):
            edge_bundle = graph.get_edge_data(artifact_node, chunk_node) or {}
            if not any(edge.get("relation") == "has_chunk" for edge in edge_bundle.values()):
                continue
            for source_node in sorted(graph.predecessors(artifact_node)):
                source_edges = graph.get_edge_data(source_node, artifact_node) or {}
                matching_edges = [edge for edge in source_edges.values() if edge.get("relation") == "has_artifact"]
                for edge in matching_edges:
                    envelope_id = edge["envelope_id"]
                    manifest_node = f"manifest:{envelope_id}"
                    paths.append(
                        {
                            "chunk_id": chunk["chunk_id"],
                            "content_hash": chunk["content_hash"],
                            "source_id": edge["source_id"],
                            "source_locator": edge["source_locator"],
                            "envelope_id": envelope_id,
                            "path": [source_node, artifact_node, chunk_node],
                            "manifest_node": manifest_node,
                        }
                    )

    activation: dict[str, Any] | None = None
    if spread and seeds:
        from graphify.activation import spread as activate

        # The collection node records where each chunk is indexed, but it is not
        # semantic evidence. Propagating through ``indexed_in`` would turn one
        # vector hit into every unrelated chunk in the same collection.
        propagation = nx.Graph()
        propagation.add_nodes_from(graph.nodes(data=True))
        for source, target, _key, attrs in graph.edges(keys=True, data=True):
            if attrs.get("relation") == "indexed_in":
                continue
            propagation.add_edge(source, target, **attrs)
        result = activate(
            propagation,
            {seed: 1.0 for seed in seeds},
            decay=0.85,
            threshold=0.01,
            max_depth=4,
            hub_damping=False,
        )
        activation = {
            "scores": result.scores,
            "edges": [list(edge) for edge in result.edges],
            "depths": result.depths,
        }
    return {"seed_nodes": sorted(seeds), "paths": paths, "activation": activation}
