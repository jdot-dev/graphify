"""Executable receipts for the bounded Vesper → Graphify logistical canary."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping
from urllib.request import Request, urlopen

from graphify.logistical_consumer import (
    consume_directory,
    consume_manifest,
    graph_bytes,
    ledger_bytes,
    load_graph,
    provenance_for_chunks,
    rollback_source,
    state_bytes,
    validate_manifest,
)


ENVELOPE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
QdrantIdentity = tuple[str | None, str | None]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _http_json(url: str, payload: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _http_get_json(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def _qdrant_search(qdrant_url: str, collection: str, vector: list[float], limit: int = 10) -> list[dict]:
    body = _http_json(
        f"{qdrant_url.rstrip('/')}/collections/{collection}/points/search",
        {"vector": vector, "limit": limit, "with_payload": True, "with_vector": False},
    )
    return list(body.get("result", []))


def _fresh_consume_passed(receipt: Mapping[str, Any], *, expected_manifest_count: int) -> bool:
    return dict(receipt) == {"accepted": expected_manifest_count, "replayed": 0}


def _expected_qdrant_identities(manifests: Iterable[Mapping[str, Any]]) -> list[tuple[str, str]]:
    return [
        (str(manifest["job"]["source_id"]), str(chunk_id))
        for manifest in manifests
        for chunk_id in manifest["index"]["chunk_ids"]
    ]


def _scroll_qdrant_point_identities(
    qdrant_url: str,
    collection: str,
    *,
    http_json: Callable[[str, dict], dict] = _http_json,
    limit: int = 1000,
) -> list[QdrantIdentity]:
    scroll_url = f"{qdrant_url.rstrip('/')}/collections/{collection}/points/scroll"
    offset: Any = None
    identities: list[QdrantIdentity] = []
    seen_offsets: list[Any] = []

    while True:
        payload = {"limit": limit, "with_payload": True, "with_vector": False}
        if offset is not None:
            payload["offset"] = offset
        body = http_json(scroll_url, payload)
        result = body.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Qdrant scroll response missing result object")
        points = result.get("points")
        if not isinstance(points, list):
            raise RuntimeError("Qdrant scroll response missing result.points list")
        for point in points:
            point_payload = point.get("payload") if isinstance(point, dict) else None
            if not isinstance(point_payload, dict):
                identities.append((None, None))
                continue
            identities.append((point_payload.get("sourceId"), point_payload.get("chunk_id")))
        next_offset = result.get("next_page_offset")
        if next_offset is None:
            return identities
        if not points:
            raise RuntimeError(f"Qdrant scroll empty progress at offset {offset!r}")
        if next_offset == offset or any(next_offset == seen for seen in seen_offsets):
            raise RuntimeError(f"Qdrant scroll repeated next_page_offset: {next_offset!r}")
        seen_offsets.append(next_offset)
        offset = next_offset


def _select_planned_rollback_manifest(outbox: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    expected = plan.get("expected")
    if not isinstance(expected, Mapping):
        raise RuntimeError("fixture plan missing expected section")
    source_id = expected.get("rollback_source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise RuntimeError("fixture plan expected.rollback_source_id must be a non-empty string")

    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(outbox.glob("*.json")):
        manifest = validate_manifest(json.loads(path.read_text()))
        if manifest["job"]["source_id"] == source_id:
            matches.append((path, manifest))
    if len(matches) != 1:
        raise RuntimeError(
            f"rollback_source_id {source_id!r} found {len(matches)} manifests in {outbox}"
        )

    path, manifest = matches[0]
    envelope_id = manifest["envelope_id"]
    if not ENVELOPE_ID_RE.fullmatch(envelope_id):
        raise RuntimeError(f"unsafe envelope_id for rollback_source_id {source_id!r}: {envelope_id}")
    canonical_path = outbox / (envelope_id.removeprefix("sha256:") + ".json")
    if path != canonical_path:
        raise RuntimeError(
            f"rollback_source_id {source_id!r} resolved non-canonical manifest path: {path.name}"
        )
    return {"source_id": source_id, "manifest": manifest, "path": canonical_path}


def _execute_planned_rollback(
    outbox: Path,
    overlay: Path,
    plan: Mapping[str, Any],
    *,
    rollback_timestamp: str,
    restore_timestamp: str,
) -> dict[str, Any]:
    selection = _select_planned_rollback_manifest(outbox, plan)
    manifest = selection["manifest"]
    artifact_node = f"artifact:{manifest['artifact']['content_hash']}"
    before_graph = load_graph(overlay)
    before_sources = (
        before_graph.nodes[artifact_node]["supporting_source_ids"] if artifact_node in before_graph else []
    )
    rollback = rollback_source(
        overlay,
        selection["source_id"],
        application_timestamp=rollback_timestamp,
    )
    after_graph = load_graph(overlay)
    after_sources = (
        after_graph.nodes[artifact_node]["supporting_source_ids"] if artifact_node in after_graph else []
    )
    restored = consume_manifest(selection["path"], overlay, application_timestamp=restore_timestamp)
    restored_graph = load_graph(overlay)
    restored_sources = (
        restored_graph.nodes[artifact_node]["supporting_source_ids"]
        if artifact_node in restored_graph
        else []
    )
    return {
        "before_supporting_sources": before_sources,
        "rollback": rollback,
        "shared_artifact_survived": artifact_node in after_graph,
        "after_supporting_sources": after_sources,
        "restore": restored,
        "restored_supporting_sources": restored_sources,
        "stable_manifest_id": f"manifest:{manifest['envelope_id']}" in restored_graph,
    }


def _assert_exact_qdrant_identities(
    actual: Iterable[QdrantIdentity],
    expected: Iterable[tuple[str, str]],
) -> None:
    actual_list = list(actual)
    expected_list: list[QdrantIdentity] = list(expected)
    malformed = sorted(
        identity
        for identity in actual_list
        if not isinstance(identity[0], str)
        or not identity[0].strip()
        or not isinstance(identity[1], str)
        or not identity[1].strip()
    )
    actual_counter: Counter[QdrantIdentity] = Counter(
        identity for identity in actual_list if identity not in malformed
    )
    expected_counter: Counter[QdrantIdentity] = Counter(expected_list)
    duplicates = sorted(identity for identity, count in actual_counter.items() if count > 1)
    missing = sorted((expected_counter - actual_counter).elements())
    extra = sorted((actual_counter - expected_counter).elements())
    if malformed or missing or extra or duplicates:
        raise RuntimeError(
            "Qdrant identity mismatch: "
            f"missing={missing}; extra={extra}; duplicates={duplicates}; malformed={malformed}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--collection", required=True)
    parser.add_argument("--query-vector", type=Path, required=True)
    parser.add_argument("--fixture-plan", type=Path, required=True)
    args = parser.parse_args()

    base: Path = args.base
    outbox = base / "outbox"
    overlay = base / "overlay"
    receipt_dir = base / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    applied = "2026-07-31T13:40:00Z"

    plan = json.loads(args.fixture_plan.read_text())
    expected_sources = {item["source_id"]: item for item in plan["sources"]}
    paths = list(outbox.glob("*.json"))
    expected_manifest_count = len(paths)
    valid_manifests = [validate_manifest(json.loads(path.read_text())) for path in paths]
    actual_sources = {item["job"]["source_id"] for item in valid_manifests}
    if expected_manifest_count != plan["expected"]["manifests"]:
        raise RuntimeError(
            f"expected {plan['expected']['manifests']} accepted manifests, found {expected_manifest_count}"
        )
    if actual_sources != set(expected_sources):
        raise RuntimeError(
            f"source identity mismatch: expected {sorted(expected_sources)}, found {sorted(actual_sources)}"
        )
    unique_artifacts = {item["artifact"]["content_hash"] for item in valid_manifests}
    if len(unique_artifacts) != plan["expected"]["unique_artifacts"]:
        raise RuntimeError(
            f"expected {plan['expected']['unique_artifacts']} unique artifacts, found {len(unique_artifacts)}"
        )
    collection_info = _http_get_json(
        f"{args.qdrant_url.rstrip('/')}/collections/{args.collection}"
    )["result"]
    if collection_info.get("points_count") != expected_manifest_count:
        raise RuntimeError(
            f"expected {expected_manifest_count} Qdrant points, found {collection_info.get('points_count')}"
        )
    expected_identities = _expected_qdrant_identities(valid_manifests)
    actual_identities = _scroll_qdrant_point_identities(args.qdrant_url, args.collection)
    _assert_exact_qdrant_identities(actual_identities, expected_identities)
    class_receipt = []
    for manifest in sorted(valid_manifests, key=lambda item: item["job"]["source_id"]):
        source_id = manifest["job"]["source_id"]
        planned = expected_sources[source_id]
        actual_lane = manifest["artifact"]["lane"]
        if actual_lane != planned["expected_lane"]:
            raise RuntimeError(
                f"lane mismatch for {source_id}: expected {planned['expected_lane']}, found {actual_lane}"
            )
        class_receipt.append(
            {
                "source_id": source_id,
                "artifact_class": planned["class"],
                "lane": actual_lane,
                "mime": manifest["artifact"]["mime"],
                "envelope_id": manifest["envelope_id"],
            }
        )
    (receipt_dir / "artifact-classes.json").write_text(json.dumps(class_receipt, indent=2) + "\n")
    consume = consume_directory(outbox, overlay, application_timestamp=applied)
    graph = load_graph(overlay)
    first = {
        "receipt": consume,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "state_sha256": _sha(state_bytes(overlay)),
        "graph_sha256": _sha(graph_bytes(overlay)),
        "ledger_sha256": _sha(ledger_bytes(overlay)),
    }
    (receipt_dir / "graphify-consume.json").write_text(json.dumps(first, indent=2) + "\n")

    replay = consume_directory(outbox, overlay, application_timestamp="2026-07-31T13:41:00Z")
    second = {
        "receipt": replay,
        "state_sha256": _sha(state_bytes(overlay)),
        "graph_sha256": _sha(graph_bytes(overlay)),
        "ledger_sha256": _sha(ledger_bytes(overlay)),
    }
    second["byte_identical"] = all(
        (
            first["state_sha256"] == second["state_sha256"],
            first["graph_sha256"] == second["graph_sha256"],
            first["ledger_sha256"] == second["ledger_sha256"],
        )
    )
    (receipt_dir / "replay.json").write_text(json.dumps(second, indent=2) + "\n")

    vector = json.loads(args.query_vector.read_text())["vector"]
    hits = _qdrant_search(args.qdrant_url, args.collection, vector)
    expected = [hit for hit in hits if hit.get("payload", {}).get("sourceId") == "canary-message-dispatch-v1"]
    if not expected:
        raise RuntimeError("persisted Qdrant retrieval did not return canary-message-dispatch-v1")
    chunk_ids = [hit["payload"]["chunk_id"] for hit in expected]
    provenance = provenance_for_chunks(overlay, chunk_ids)
    retrieval = {
        "query": "Where is pallet LYNX-441 going and what plan controls staging?",
        "qdrant_collection": args.collection,
        "qdrant_hit_ids": chunk_ids,
        "qdrant_sources": [hit["payload"]["sourceId"] for hit in expected],
        "provenance": provenance,
    }
    (receipt_dir / "retrieval-provenance.json").write_text(json.dumps(retrieval, indent=2) + "\n")

    # Re-read all persisted bytes through public load functions as the restart proof.
    restart = {
        "state_sha256": _sha(state_bytes(overlay)),
        "nodes": load_graph(overlay).number_of_nodes(),
        "retrieved_after_reload": bool(provenance_for_chunks(overlay, chunk_ids)["paths"]),
    }
    (receipt_dir / "restart-reload.json").write_text(json.dumps(restart, indent=2) + "\n")

    rollback_receipt = _execute_planned_rollback(
        outbox,
        overlay,
        plan,
        rollback_timestamp="2026-07-31T13:42:00Z",
        restore_timestamp="2026-07-31T13:43:00Z",
    )
    (receipt_dir / "rollback-replay.json").write_text(json.dumps(rollback_receipt, indent=2) + "\n")

    # Prove malformed/conflicting inputs fail closed against a fresh isolated state.
    negative = base / "negative"
    negative_outbox = negative / "outbox"
    negative_overlay = negative / "overlay"
    negative_outbox.mkdir(parents=True, exist_ok=True)
    negative_manifest = valid_manifests[0]
    negative_envelope_id = negative_manifest["envelope_id"]
    if not ENVELOPE_ID_RE.fullmatch(negative_envelope_id):
        raise RuntimeError(f"unsafe envelope_id: {negative_envelope_id}")
    negative_path = negative_outbox / (
        negative_envelope_id.removeprefix("sha256:") + ".json"
    )
    negative_path.write_text(json.dumps(negative_manifest))
    consume_manifest(negative_path, negative_overlay, application_timestamp=applied)
    negative_before = _sha(state_bytes(negative_overlay))
    conflict = deepcopy(negative_manifest)
    conflict["emitted_at"] = "2026-07-31T16:00:00Z"
    negative_path.write_text(json.dumps(conflict))
    conflict_error = ""
    try:
        consume_manifest(negative_path, negative_overlay, application_timestamp=applied)
    except ValueError as exc:
        conflict_error = str(exc)
    negative_after = _sha(state_bytes(negative_overlay))
    malformed = negative_outbox / "malformed.json"
    malformed.write_text("{broken")
    malformed_error = ""
    try:
        consume_manifest(malformed, negative_overlay, application_timestamp=applied)
    except ValueError as exc:
        malformed_error = str(exc)
    negative_receipt = {
        "conflict_error": conflict_error,
        "malformed_error": malformed_error,
        "state_unchanged": negative_before == negative_after == _sha(state_bytes(negative_overlay)),
    }
    (receipt_dir / "negative-paths.json").write_text(json.dumps(negative_receipt, indent=2) + "\n")

    # Compare persisted vector-only lookup, focused provenance traversal, and spread.
    benchmark_rows = []
    for _ in range(25):
        started = perf_counter()
        vector_hits = _qdrant_search(args.qdrant_url, args.collection, vector)
        vector_ms = (perf_counter() - started) * 1000
        selected_ids = [
            hit["payload"]["chunk_id"]
            for hit in vector_hits
            if hit.get("payload", {}).get("sourceId") == "canary-message-dispatch-v1"
        ]
        started = perf_counter()
        focused = provenance_for_chunks(overlay, selected_ids, spread=False)
        focused_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        spread_result = provenance_for_chunks(overlay, selected_ids, spread=True)
        spread_ms = (perf_counter() - started) * 1000
        benchmark_rows.append(
            {
                "vector_ms": vector_ms,
                "focused_ms": focused_ms,
                "spread_ms": spread_ms,
                "vector_found": bool(selected_ids),
                "focused_found": bool(focused["paths"]),
                "spread_found": any(
                    node.startswith("source:") for node in spread_result["activation"]["scores"]
                ),
            }
        )
    benchmark = {
        "iterations": len(benchmark_rows),
        "mean_ms": {
            key: sum(row[key] for row in benchmark_rows) / len(benchmark_rows)
            for key in ("vector_ms", "focused_ms", "spread_ms")
        },
        "all_correct": all(
            row["vector_found"] and row["focused_found"] and row["spread_found"]
            for row in benchmark_rows
        ),
    }
    (receipt_dir / "retrieval-benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n")

    # A separate interpreter proves restart/reload, rather than another in-process read.
    reload_code = (
        "import json,sys; from graphify.logistical_consumer import provenance_for_chunks; "
        "r=provenance_for_chunks(sys.argv[1],[sys.argv[2]]); "
        "print(json.dumps({'paths':len(r['paths']),'sources':[p['source_id'] for p in r['paths']]}))"
    )
    restarted = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", reload_code, str(overlay), chunk_ids[0]],
            text=True,
        )
    )
    restart["separate_process"] = restarted
    (receipt_dir / "restart-reload.json").write_text(json.dumps(restart, indent=2) + "\n")

    checks = {
        "accepted_manifests_fresh": _fresh_consume_passed(
            first["receipt"], expected_manifest_count=expected_manifest_count
        ),
        "replay_byte_identical": second["byte_identical"],
        "qdrant_exact_identities": True,
        "qdrant_retrieval": bool(expected),
        "provenance_paths": bool(provenance["paths"]),
        "spread_reaches_source": any(node.startswith("source:") for node in provenance["activation"]["scores"]),
        "restart_reload": restart["retrieved_after_reload"] and restarted["paths"] > 0,
        "conflict_and_malformed_fail_closed": bool(conflict_error)
        and bool(malformed_error)
        and negative_receipt["state_unchanged"],
        "retrieval_benchmark": benchmark["all_correct"],
        "shared_artifact_survives": rollback_receipt["shared_artifact_survived"],
        "artifact_class_coverage": {row["artifact_class"] for row in class_receipt}
        == {item["class"] for item in plan["sources"]},
        "unique_artifact_count": len(unique_artifacts) == plan["expected"]["unique_artifacts"],
        "qdrant_point_count": collection_info.get("points_count") == expected_manifest_count,
        "rollback_exact": set(rollback_receipt["after_supporting_sources"])
        == {"canary-document-aster-mirror-v1"},
        "restore_stable": rollback_receipt["stable_manifest_id"]
        and set(rollback_receipt["restored_supporting_sources"])
        == {"canary-document-aster-v1", "canary-document-aster-mirror-v1"},
    }
    final = {"checks": checks, "passed": all(checks.values())}
    (receipt_dir / "canary-summary.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, sort_keys=True))
    return 0 if final["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
