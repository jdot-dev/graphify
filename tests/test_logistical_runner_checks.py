from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

import pytest

from graphify.logistical_consumer import ENVELOPE_SCHEMA, compute_envelope_id, validate_manifest
from graphify.logistical_consumer import consume_directory, load_graph
from scripts import run_logistical_canary as runner


def _manifest(
    *,
    source_id: str,
    content: str,
    path: str,
    chunks: tuple[str, ...],
    emitted_at: str = "2026-07-31T13:20:00Z",
) -> dict:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    manifest = {
        "schema": ENVELOPE_SCHEMA,
        "envelope_id": "pending",
        "emitted_at": emitted_at,
        "normalization_version": "vesper-ingest-v1",
        "job": {"id": str(UUID(int=1)), "source_id": source_id},
        "artifact": {
            "path": path,
            "source_locator": f"file://{path}",
            "fingerprint": hashlib.sha256(f"{source_id}:{path}".encode("utf-8")).hexdigest(),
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
    return validate_manifest(manifest)


def _write_manifest(outbox: Path, manifest: dict) -> Path:
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{manifest['envelope_id'].removeprefix('sha256:')}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def _scroll_page(points: list[dict], next_offset: str | None) -> dict:
    return {
        "result": {
            "points": points,
            "next_page_offset": next_offset,
        }
    }


def test_fresh_consume_gate_rejects_replay_only_receipt() -> None:
    assert runner._fresh_consume_passed({"accepted": 2, "replayed": 0}, expected_manifest_count=2) is True
    assert runner._fresh_consume_passed({"accepted": 0, "replayed": 2}, expected_manifest_count=2) is False
    assert runner._fresh_consume_passed({"accepted": 1, "replayed": 1}, expected_manifest_count=2) is False


def test_expected_qdrant_identities_preserve_multiset_duplicates() -> None:
    manifests = [
        _manifest(source_id="source-a", content="artifact-a", path="/tmp/a.txt", chunks=("a-1", "a-2")),
        _manifest(source_id="source-b", content="artifact-b", path="/tmp/b.txt", chunks=("b-1",)),
    ]
    identities = runner._expected_qdrant_identities(manifests)
    assert identities == [
        ("source-a", "a-1"),
        ("source-a", "a-2"),
        ("source-b", "b-1"),
    ]


def test_scroll_points_follows_qdrant_pagination_shape_and_clears_stale_offset() -> None:
    calls: list[dict] = []
    pages = iter(
        [
            _scroll_page(
                [
                    {"payload": {"sourceId": "source-a", "chunk_id": "a-1"}},
                    {"payload": {"sourceId": "source-a", "chunk_id": "a-2"}},
                ],
                "offset-2",
            ),
            _scroll_page(
                [
                    {"payload": {"sourceId": "source-b", "chunk_id": "b-1"}},
                ],
                None,
            ),
        ]
    )

    def fake_http_json(url: str, payload: dict) -> dict:
        calls.append({"url": url, "payload": dict(payload)})
        return next(pages)

    identities = runner._scroll_qdrant_point_identities(
        "http://127.0.0.1:6333",
        "isolated_collection",
        http_json=fake_http_json,
        limit=2,
    )

    assert identities == [
        ("source-a", "a-1"),
        ("source-a", "a-2"),
        ("source-b", "b-1"),
    ]
    assert calls == [
        {
            "url": "http://127.0.0.1:6333/collections/isolated_collection/points/scroll",
            "payload": {"limit": 2, "with_payload": True, "with_vector": False},
        },
        {
            "url": "http://127.0.0.1:6333/collections/isolated_collection/points/scroll",
            "payload": {
                "limit": 2,
                "with_payload": True,
                "with_vector": False,
                "offset": "offset-2",
            },
        },
    ]


def test_scroll_points_fails_closed_on_repeated_next_page_offset() -> None:
    pages = iter(
        [
            _scroll_page(
                [
                    {"payload": {"sourceId": "source-a", "chunk_id": "a-1"}},
                ],
                "offset-1",
            ),
            _scroll_page(
                [
                    {"payload": {"sourceId": "source-b", "chunk_id": "b-1"}},
                ],
                "offset-1",
            ),
        ]
    )

    def fake_http_json(url: str, payload: dict) -> dict:
        return next(pages)

    with pytest.raises(RuntimeError, match="repeated next_page_offset"):
        runner._scroll_qdrant_point_identities(
            "http://127.0.0.1:6333",
            "isolated_collection",
            http_json=fake_http_json,
            limit=1,
        )


def test_scroll_points_fails_closed_on_empty_progress_page() -> None:
    pages = iter(
        [
            _scroll_page(
                [
                    {"payload": {"sourceId": "source-a", "chunk_id": "a-1"}},
                ],
                "offset-1",
            ),
            _scroll_page([], "offset-2"),
        ]
    )

    def fake_http_json(url: str, payload: dict) -> dict:
        return next(pages)

    with pytest.raises(RuntimeError, match="empty progress"):
        runner._scroll_qdrant_point_identities(
            "http://127.0.0.1:6333",
            "isolated_collection",
            http_json=fake_http_json,
            limit=1,
        )


@pytest.mark.parametrize(
    ("actual", "expected", "error"),
    [
        (
            [("source-a", "a-1")],
            [("source-a", "a-1"), ("source-a", "a-2")],
            "missing=[('source-a', 'a-2')]",
        ),
        (
            [("source-a", "a-1"), ("source-a", "a-2"), ("source-z", "z-9")],
            [("source-a", "a-1"), ("source-a", "a-2")],
            "extra=[('source-z', 'z-9')]",
        ),
        (
            [("source-a", "a-1"), ("source-a", "a-1")],
            [("source-a", "a-1")],
            "duplicates=[('source-a', 'a-1')]",
        ),
        (
            [("source-a", "wrong-1")],
            [("source-a", "a-1")],
            "missing=[('source-a', 'a-1')]",
        ),
        (
            [(None, "a-1")],
            [("source-a", "a-1")],
            "malformed=[(None, 'a-1')]",
        ),
    ],
)
def test_exact_identity_check_rejects_bad_qdrant_multisets(
    actual: list[tuple[str | None, str | None]],
    expected: list[tuple[str, str]],
    error: str,
) -> None:
    with pytest.raises(RuntimeError) as excinfo:
        runner._assert_exact_qdrant_identities(actual, expected)
    assert error in str(excinfo.value)


def test_exact_identity_check_accepts_exact_multiset() -> None:
    expected = [
        ("source-a", "a-1"),
        ("source-a", "a-2"),
        ("source-b", "b-1"),
    ]
    runner._assert_exact_qdrant_identities(list(expected), expected)


def test_select_planned_rollback_manifest_uses_fixture_plan_source(tmp_path: Path) -> None:
    planned = _manifest(
        source_id="canary-document-aster-v1",
        content="shared-plan",
        path="/tmp/document/plan.md",
        chunks=("doc-1",),
    )
    mirror = _manifest(
        source_id="canary-document-aster-mirror-v1",
        content="shared-plan",
        path="/tmp/document-mirror/plan.md",
        chunks=("mirror-1",),
    )
    _write_manifest(tmp_path, planned)
    _write_manifest(tmp_path, mirror)

    selection = runner._select_planned_rollback_manifest(
        tmp_path,
        {"expected": {"rollback_source_id": "canary-document-aster-v1"}},
    )

    assert selection["source_id"] == "canary-document-aster-v1"
    assert selection["manifest"]["envelope_id"] == planned["envelope_id"]
    assert selection["path"].name == f"{planned['envelope_id'].removeprefix('sha256:')}.json"


def test_select_planned_rollback_manifest_rejects_missing_source(tmp_path: Path) -> None:
    mirror = _manifest(
        source_id="canary-document-aster-mirror-v1",
        content="shared-plan",
        path="/tmp/document-mirror/plan.md",
        chunks=("mirror-1",),
    )
    _write_manifest(tmp_path, mirror)

    with pytest.raises(RuntimeError, match="rollback_source_id .* found 0 manifests"):
        runner._select_planned_rollback_manifest(
            tmp_path,
            {"expected": {"rollback_source_id": "canary-document-aster-v1"}},
        )


def test_select_planned_rollback_manifest_rejects_duplicate_source(tmp_path: Path) -> None:
    first = _manifest(
        source_id="canary-document-aster-v1",
        content="shared-plan-a",
        path="/tmp/document/plan-a.md",
        chunks=("doc-1",),
    )
    second = _manifest(
        source_id="canary-document-aster-v1",
        content="shared-plan-b",
        path="/tmp/document/plan-b.md",
        chunks=("doc-2",),
    )
    _write_manifest(tmp_path, first)
    _write_manifest(tmp_path, second)

    with pytest.raises(RuntimeError, match="rollback_source_id .* found 2 manifests"):
        runner._select_planned_rollback_manifest(
            tmp_path,
            {"expected": {"rollback_source_id": "canary-document-aster-v1"}},
        )


def test_execute_planned_rollback_receipt_uses_planned_source_id(tmp_path: Path) -> None:
    outbox = tmp_path / "outbox"
    overlay = tmp_path / "overlay"
    planned = _manifest(
        source_id="canary-document-aster-v1",
        content="shared-plan",
        path="/tmp/document/plan.md",
        chunks=("doc-1",),
    )
    mirror = _manifest(
        source_id="canary-document-aster-mirror-v1",
        content="shared-plan",
        path="/tmp/document-mirror/plan.md",
        chunks=("mirror-1",),
    )
    _write_manifest(outbox, planned)
    _write_manifest(outbox, mirror)
    consume_directory(outbox, overlay, application_timestamp="2026-07-31T13:30:00Z")

    receipt = runner._execute_planned_rollback(
        outbox,
        overlay,
        {"expected": {"rollback_source_id": "canary-document-aster-v1"}},
        rollback_timestamp="2026-07-31T13:42:00Z",
        restore_timestamp="2026-07-31T13:43:00Z",
    )

    artifact_node = f"artifact:{planned['artifact']['content_hash']}"
    assert receipt["rollback"]["source_id"] == "canary-document-aster-v1"
    assert receipt["restore"] == {"accepted": 1, "replayed": 0}
    assert receipt["after_supporting_sources"] == ["canary-document-aster-mirror-v1"]
    assert receipt["restored_supporting_sources"] == [
        "canary-document-aster-mirror-v1",
        "canary-document-aster-v1",
    ]
    assert f"manifest:{planned['envelope_id']}" in load_graph(overlay)
    assert load_graph(overlay).nodes[artifact_node]["supporting_source_ids"] == [
        "canary-document-aster-mirror-v1",
        "canary-document-aster-v1",
    ]
