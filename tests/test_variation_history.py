import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Event

import pytest
from history_generations import finalize_generation

from conductor_core import list_variation_history, storage


def _metadata(batch_id="batch-one"):
    return {
        "batch_id": batch_id,
        "model": "model",
        "provider": "provider",
        "prompt_version": "variation_gen_v1",
        "requested_count": 2,
        "received_count": 2,
        "messages": [{"role": "user", "content": "Unicode: café 🎵"}],
        "usage": {"input_tokens": 12, "output_tokens": None},
        "cost": None,
    }


def _write_raw_manifest(directory: Path, filename_id: str, **overrides: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"batch_{filename_id}.json"
    payload = {
        **_metadata(filename_id),
        "schema_version": 1,
        "created_at": "2026-09-27T12:00:00+00:00",
        "generation_ids": ["missing-a", "missing-b"],
        **overrides,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("listing", [True, False])
def test_history_survives_brief_manifest_lock(tmp_path, monkeypatch, listing):
    store = storage.FilesystemArtifactStore(tmp_path)
    _write_raw_manifest(tmp_path / "variations", "busy")
    locked = True

    def open_manifest(*args, **kwargs):
        nonlocal locked
        if locked:
            locked = False
            raise PermissionError("replacement in progress")
        return open(*args, **kwargs)

    monkeypatch.setattr(storage, "open", open_manifest, raising=False)
    if listing:
        (record,) = store.list_variation_history().records
    else:
        record = store.get_variation_history("busy").record
    assert record is not None
    assert record.manifest.batch_id == "busy"


def test_concurrent_delete_cannot_be_undone_by_outcome_update(tmp_path, monkeypatch):
    writer = storage.FilesystemArtifactStore(tmp_path)
    reader = storage.FilesystemArtifactStore(tmp_path)
    manifest = writer.save_variation_history(_metadata(), ["one", "two"]).manifest
    replacing = Event()
    deleting = Event()
    deleted = Event()
    replace = os.replace

    def pause_before_replace(source, destination):
        replacing.set()
        assert deleting.wait(timeout=5)
        # Give an unguarded delete time to finish before publishing the update.
        deleted.wait(timeout=0.1)
        replace(source, destination)

    monkeypatch.setattr(os, "replace", pause_before_replace)
    with ThreadPoolExecutor(max_workers=1) as executor:
        update = executor.submit(
            writer._update_variation_outcomes, manifest, {"one": "saved"}
        )
        assert replacing.wait(timeout=5)
        deleting.set()
        assert reader.delete_variation_history(manifest.batch_id)
        deleted.set()
        update.result()

    assert (
        reader.get_variation_history(manifest.batch_id).diagnostics[0].code
        == "manifest_missing"
    )


def test_history_without_recorded_outcomes_reports_unknown(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path)
    _write_raw_manifest(tmp_path / "variations", "old")
    record = store.get_variation_history("old").record
    assert record is not None
    assert record.save_outcomes == {"missing-a": "unknown", "missing-b": "unknown"}


def test_save_manifest_is_versioned_atomic_and_contains_only_batch_index(
    tmp_path, monkeypatch
):
    generation_root = tmp_path / "core" / "generations"
    store = storage.FilesystemArtifactStore(generation_root, max_generations=None)
    first = finalize_generation(store, "one", monkeypatch)
    second = finalize_generation(store, "two", monkeypatch)

    record = store.save_variation_history(_metadata(), [first.id, second.id])

    manifest_path = generation_root / "variations" / "batch_batch-one.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert datetime.fromisoformat(payload["created_at"]).utcoffset() == timedelta(0)
    assert payload["generation_ids"] == ["one", "two"]
    assert payload["messages"] == _metadata()["messages"]
    assert payload["usage"] == {
        "input_tokens": 12,
        "output_tokens": None,
        "total_tokens": None,
    }
    assert payload["cost"] is None
    assert "loop" not in payload
    assert "midi_path" not in payload
    assert not list(manifest_path.parent.glob(".variation-*.tmp"))
    assert [item.id for item in record.generations] == ["one", "two"]
    assert record.save_outcomes == {"one": "unknown", "two": "unknown"}
    assert record.missing_generation_ids == ()
    assert record.invalid_generation_ids == ()


@pytest.mark.parametrize(
    "replay", [False, True], ids=["different-content", "identical"]
)
def test_save_rejects_existing_batch_without_changing_history(
    tmp_path, monkeypatch, replay
):
    store = storage.FilesystemArtifactStore(tmp_path, max_generations=None)
    for gen_id in ("one", "two", "three", "four"):
        finalize_generation(store, gen_id, monkeypatch)
    original = store.save_variation_history(_metadata(), ["one", "two"])
    manifest_path = tmp_path / "variations" / "batch_batch-one.json"
    original_bytes = manifest_path.read_bytes()
    original_mtime = manifest_path.stat().st_mtime_ns

    with pytest.raises(FileExistsError):
        store.save_variation_history(
            _metadata(), ["one", "two"] if replay else ["three", "four"]
        )

    assert manifest_path.read_bytes() == original_bytes
    assert manifest_path.stat().st_mtime_ns == original_mtime
    assert store.get_variation_history("batch-one").record == original
    assert not list(manifest_path.parent.glob(".variation-*.tmp"))


def test_concurrent_batch_creation_publishes_only_one_complete_manifest(
    tmp_path, monkeypatch
):
    store = storage.FilesystemArtifactStore(tmp_path, max_generations=None)
    barrier = Barrier(2)
    original_link = os.link

    def competing_link(source, destination):
        barrier.wait(timeout=10)
        original_link(source, destination)
        # Read before unlinking the temporary name, while the file has two links.
        lookup = store.get_variation_history("batch-one")
        assert lookup.record is not None
        assert lookup.record.manifest.generation_ids in (
            ("one", "two"),
            ("three", "four"),
        )
        assert store.list_variation_history().records == (lookup.record,)

    monkeypatch.setattr(storage.os, "link", competing_link)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(store.save_variation_history, _metadata(), ids)
            for ids in (["one", "two"], ["three", "four"])
        ]
    winners = [future.result() for future in futures if future.exception() is None]
    collisions = [
        future.exception()
        for future in futures
        if isinstance(future.exception(), FileExistsError)
    ]

    assert len(winners) == len(collisions) == 1
    assert store.get_variation_history("batch-one").record == winners[0]
    assert not list((tmp_path / "variations").glob(".variation-*.tmp"))


def test_manifest_remains_readable_when_publication_cleanup_fails(
    tmp_path, monkeypatch, caplog
):
    store = storage.FilesystemArtifactStore(tmp_path, max_generations=None)
    original_unlink = os.unlink

    def fail_cleanup(path):
        if Path(path).name.startswith(".variation-"):
            raise PermissionError("temporary-file cleanup failed")
        original_unlink(path)

    with monkeypatch.context() as cleanup_patch:
        cleanup_patch.setattr(storage.os, "unlink", fail_cleanup)
        with caplog.at_level("WARNING", logger="conductor_core.storage"):
            saved = store.save_variation_history(_metadata(), ["one", "two"])

    manifest_path = tmp_path / "variations" / "batch_batch-one.json"
    assert len(list(manifest_path.parent.glob(".variation-*.tmp"))) == 1
    assert saved.manifest.generation_ids == ("one", "two")
    assert store.get_variation_history("batch-one").record == saved
    assert any(
        entry.levelname == "WARNING"
        and "Failed to remove temporary variation manifest" in entry.message
        for entry in caplog.records
    )


def test_duplicate_batch_error_survives_cleanup_failure(tmp_path, monkeypatch, caplog):
    store = storage.FilesystemArtifactStore(tmp_path, max_generations=None)
    store.save_variation_history(_metadata(), ["one", "two"])
    manifest_path = tmp_path / "variations" / "batch_batch-one.json"
    original_bytes = manifest_path.read_bytes()
    original_unlink = os.unlink

    def fail_cleanup(path):
        if Path(path).name.startswith(".variation-"):
            raise PermissionError("temporary-file cleanup failed")
        original_unlink(path)

    with monkeypatch.context() as cleanup_patch:
        cleanup_patch.setattr(storage.os, "unlink", fail_cleanup)
        with (
            caplog.at_level("WARNING", logger="conductor_core.storage"),
            pytest.raises(FileExistsError),
        ):
            store.save_variation_history(_metadata(), ["three", "four"])

    assert manifest_path.read_bytes() == original_bytes
    assert any(
        entry.levelname == "WARNING"
        and "Failed to remove temporary variation manifest" in entry.message
        for entry in caplog.records
    )


def test_manifest_accepts_an_arbitrary_external_hard_link(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    record = store.save_variation_history(_metadata(), ["one", "two"])
    manifest_path = tmp_path / "generations" / "variations" / "batch_batch-one.json"
    os.link(manifest_path, tmp_path / "external.json")

    assert store.get_variation_history("batch-one").record == record


@pytest.mark.parametrize(
    "filename", ["metadata.json", "loop.mid", "loop.mp3", "messages.json"]
)
def test_generation_artifacts_still_reject_hard_links(tmp_path, monkeypatch, filename):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    generation = finalize_generation(store, "one", monkeypatch)
    artifact_path = tmp_path / "generations" / "gen_one" / filename
    if not artifact_path.exists():
        artifact_path.write_bytes(b"artifact")
    if filename == "loop.mp3":
        # Audio is only validated when metadata references it.
        metadata_path = artifact_path.parent / "metadata.json"
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        record["audio_path"] = filename
        metadata_path.write_text(json.dumps(record), encoding="utf-8")
    os.link(artifact_path, tmp_path / "external")

    assert store.get_generation(generation.id) is None


def test_variation_history_returns_legacy_generation_in_utc_without_rewriting(
    tmp_path, monkeypatch
):
    root = tmp_path / "generations"
    store = storage.FilesystemArtifactStore(root, max_generations=None)
    first = finalize_generation(store, "one", monkeypatch)
    second = finalize_generation(store, "two", monkeypatch)
    # Deliberately naive: older Core versions wrote local time without an offset.
    legacy_time = datetime(2026, 1, 1, 12)  # noqa: DTZ001
    metadata_path = root / "gen_one" / "metadata.json"
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["timestamp"] = legacy_time.isoformat()
    metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    original_bytes = metadata_path.read_bytes()

    saved = store.save_variation_history(_metadata(), [first.id, second.id])
    looked_up = store.get_variation_history("batch-one").record
    listed = store.list_variation_history().records[0]

    assert looked_up == listed == saved
    assert saved.generations[0].timestamp == legacy_time.astimezone(UTC)
    assert all(item.timestamp.utcoffset() == timedelta(0) for item in saved.generations)
    assert metadata_path.read_bytes() == original_bytes


def test_loading_preserves_order_and_explicitly_reports_deleted_generations(
    tmp_path, monkeypatch
):
    store = storage.FilesystemArtifactStore(
        tmp_path / "generations", max_generations=None
    )
    first = finalize_generation(store, "one", monkeypatch)
    second = finalize_generation(store, "two", monkeypatch)
    store.save_variation_history(_metadata(), [first.id, second.id])

    assert store.delete_generation(first.id) is True
    lookup = store.get_variation_history("batch-one")
    record = lookup.record

    assert record is not None
    assert record.manifest.generation_ids == ("one", "two")
    assert [item.id for item in record.generations] == ["two"]
    assert record.missing_generation_ids == ("one",)
    assert [(item.code, item.generation_id) for item in lookup.diagnostics] == [
        ("generation_missing", "one")
    ]
    listing = store.list_variation_history()
    assert listing.records == (record,)
    assert listing.diagnostics == lookup.diagnostics


def test_generation_retention_does_not_mutate_manifest(tmp_path, monkeypatch):
    store = storage.FilesystemArtifactStore(tmp_path / "generations", max_generations=2)
    first = finalize_generation(store, "one", monkeypatch)
    second = finalize_generation(store, "two", monkeypatch)
    store.save_variation_history(_metadata(), [first.id, second.id])
    manifest_path = tmp_path / "generations" / "variations" / "batch_batch-one.json"
    original = manifest_path.read_bytes()

    finalize_generation(store, "three", monkeypatch)

    assert manifest_path.read_bytes() == original
    record = store.get_variation_history("batch-one").record
    assert record is not None
    assert record.manifest.generation_ids == ("one", "two")
    assert record.missing_generation_ids == ("one",)


def test_manifest_lifecycle_never_deletes_generation_artifacts(tmp_path, monkeypatch):
    store = storage.FilesystemArtifactStore(
        tmp_path / "generations", max_generations=None
    )
    generations = [
        finalize_generation(store, value, monkeypatch) for value in ("one", "two")
    ]
    store.save_variation_history(_metadata("older"), [item.id for item in generations])
    store.save_variation_history(_metadata("newer"), [item.id for item in generations])
    older_path = tmp_path / "generations" / "variations" / "batch_older.json"
    newer_path = tmp_path / "generations" / "variations" / "batch_newer.json"
    older_payload = json.loads(older_path.read_text(encoding="utf-8"))
    newer_payload = json.loads(newer_path.read_text(encoding="utf-8"))
    older_payload["created_at"] = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    newer_payload["created_at"] = datetime.now(UTC).isoformat()
    older_path.write_text(json.dumps(older_payload), encoding="utf-8")
    newer_path.write_text(json.dumps(newer_payload), encoding="utf-8")

    assert [r.manifest.batch_id for r in store.list_variation_history().records] == [
        "newer",
        "older",
    ]
    assert store.delete_variation_history("newer") is True
    assert store.delete_variation_history("newer") is False
    assert store.clear_variation_history() == 1
    assert store.list_variation_history().records == ()
    assert [item.id for item in store.load_history()] == ["two", "one"]


def test_save_preserves_missing_ids_and_rejects_duplicate_wrong_count_and_unsafe_ids(
    tmp_path, monkeypatch
):
    store = storage.FilesystemArtifactStore(
        tmp_path / "generations", max_generations=None
    )
    first = finalize_generation(store, "one", monkeypatch)
    second = finalize_generation(store, "two", monkeypatch)

    record = store.save_variation_history(_metadata(), [first.id, "missing"])
    assert record.manifest.generation_ids == (first.id, "missing")
    assert record.missing_generation_ids == ("missing",)
    assert store.delete_variation_history("batch-one") is True
    with pytest.raises(ValueError, match="unique"):
        store.save_variation_history(_metadata(), [first.id, first.id])
    with pytest.raises(ValueError, match="count must match"):
        store.save_variation_history(
            {**_metadata(), "received_count": 1}, [first.id, second.id]
        )
    with pytest.raises(ValueError, match="count must match"):
        store.save_variation_history({**_metadata(), "received_count": 0}, [])
    with pytest.raises(ValueError, match="path component"):
        store.get_variation_history("../escape")

    assert list((tmp_path / "generations" / "variations").glob("*.json")) == []


@pytest.mark.parametrize(
    "invalid_field",
    [
        pytest.param({"schema_version": 2}, id="unknown-version"),
        pytest.param({"unexpected": True}, id="extra-field"),
        pytest.param({"batch_id": "other"}, id="filename-mismatch"),
        pytest.param({"generation_ids": ["same", "same"]}, id="duplicate-ids"),
        pytest.param({"received_count": 0, "generation_ids": []}, id="empty-ids"),
    ],
)
def test_strict_manifest_loader_rejects_invalid_manifest(
    tmp_path, caplog, invalid_field
):
    root = tmp_path / "generations"
    _write_raw_manifest(root / "variations", "bad", **invalid_field)
    store = storage.FilesystemArtifactStore(root)

    with caplog.at_level("ERROR", logger="conductor_core.storage"):
        lookup = store.get_variation_history("bad")
        listing = store.list_variation_history()

    assert lookup.record is None
    assert [(item.code, item.batch_id) for item in lookup.diagnostics] == [
        ("manifest_invalid", "bad")
    ]
    assert listing.records == ()
    assert [(item.code, item.batch_id) for item in listing.diagnostics] == [
        ("manifest_invalid", "bad")
    ]

    assert any(
        "Failed to load variation batch bad" in item.message for item in caplog.records
    )


def test_partial_manifest_loads_with_only_one_generation_id(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path)
    metadata = {**_metadata(), "received_count": 1}
    saved = store.save_variation_history(metadata, ["missing"])

    assert saved.manifest.requested_count == 2
    assert saved.manifest.received_count == 1
    assert saved.manifest.generation_ids == ("missing",)
    assert store.get_variation_history("batch-one").record == saved
    assert store.list_variation_history().records == (saved,)


def test_module_level_variation_helpers_use_default_artifact_root(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CONDUCTOR_CORE_DATA_DIR", str(tmp_path))
    generated = [
        finalize_generation(storage.FilesystemArtifactStore(), value, monkeypatch)
        for value in ("one", "two")
    ]

    storage.save_variation_history(_metadata(), [item.id for item in generated])

    assert storage.get_variation_history("batch-one").record is not None
    assert len(storage.list_variation_history().records) == 1
    assert storage.delete_variation_history("batch-one") is True
    assert storage.clear_variation_history() == 0


def test_neighboring_stores_isolate_batches_and_generation_references(
    tmp_path, monkeypatch
):
    first = storage.FilesystemArtifactStore(tmp_path / "a", max_generations=None)
    second = storage.FilesystemArtifactStore(tmp_path / "b", max_generations=None)
    first_generations = [
        finalize_generation(first, value, monkeypatch) for value in ("one", "two")
    ]
    original = first.save_variation_history(_metadata(), ["one", "two"])
    first_path = tmp_path / "a" / "variations" / "batch_batch-one.json"
    first_bytes = first_path.read_bytes()

    # An empty neighboring store must neither see nor remove the first batch.
    assert second.list_variation_history().records == ()
    assert second.get_variation_history("batch-one").record is None
    assert second.delete_variation_history("batch-one") is False
    assert second.clear_variation_history() == 0
    assert not (tmp_path / "b").exists()
    assert first.get_variation_history("batch-one").record == original

    second_generations = [
        finalize_generation(second, value, monkeypatch) for value in ("one", "two")
    ]
    second.save_variation_history(
        {**_metadata(), "messages": [{"role": "user", "content": "second store"}]},
        ["one", "two"],
    )
    assert first_path.read_bytes() == first_bytes
    first_record = first.get_variation_history("batch-one").record
    second_record = second.get_variation_history("batch-one").record
    assert first_record is not None
    assert second_record is not None
    assert first_record.generations == tuple(first_generations)
    assert second_record.generations == tuple(second_generations)
    assert first.list_variation_history().records == (original,)
    assert second.list_variation_history().records[0].manifest.messages != (
        original.manifest.messages
    )

    assert second.delete_variation_history("batch-one") is True
    assert first_path.read_bytes() == first_bytes
    second.save_variation_history(_metadata(), ["one", "two"])
    assert second.clear_variation_history() == 1
    assert first_path.read_bytes() == first_bytes
    assert first.clear_variation_history() == 1
    assert first.load_history() == list(reversed(first_generations))
    assert second.load_history() == list(reversed(second_generations))


def test_legacy_sibling_history_is_untouched_until_manually_moved(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CONDUCTOR_CORE_DATA_DIR", str(tmp_path))
    store = storage.FilesystemArtifactStore()
    legacy_dir = tmp_path / "variations"
    legacy = _write_raw_manifest(legacy_dir, "batch-one", generation_ids=["one", "two"])
    before = (legacy.read_bytes(), legacy.stat().st_mtime_ns)

    assert store.list_variation_history().records == ()
    assert storage.list_variation_history().records == ()
    assert store.get_variation_history("batch-one").record is None
    assert store.delete_variation_history("batch-one") is False
    assert store.clear_variation_history() == 0
    assert (legacy.read_bytes(), legacy.stat().st_mtime_ns) == before
    assert not (tmp_path / "generations").exists()

    destination = tmp_path / "generations" / "variations" / legacy.name
    destination.parent.mkdir(parents=True)
    legacy.rename(destination)
    record = store.get_variation_history("batch-one").record
    assert record is not None
    assert record.missing_generation_ids == ("one", "two")
    assert storage.list_variation_history().records == (record,)
    assert destination.read_bytes() == before[0]


def test_lookup_distinguishes_absent_and_malformed_manifests_without_writes(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    absent = store.get_variation_history("absent")
    empty = store.list_variation_history()

    assert absent.record is None
    assert [item.code for item in absent.diagnostics] == ["manifest_missing"]
    assert empty.records == empty.diagnostics == ()
    assert not (tmp_path / "generations" / "variations").exists()
    assert not (tmp_path / "generations").exists()

    variations = tmp_path / "generations" / "variations"
    variations.mkdir(parents=True)
    malformed = variations / "batch_bad.json"
    malformed.write_text("{broken", encoding="utf-8")
    before = malformed.read_bytes()

    lookup = store.get_variation_history("bad")
    assert lookup.record is None
    assert [(item.code, item.batch_id) for item in lookup.diagnostics] == [
        ("manifest_invalid", "bad")
    ]
    assert malformed.read_bytes() == before
    assert [item.code for item in store.list_variation_history().diagnostics] == [
        "manifest_invalid"
    ]
    assert malformed.read_bytes() == before


def test_listing_keeps_valid_neighbors_and_reports_invalid_references(
    tmp_path, monkeypatch
):
    store = storage.FilesystemArtifactStore(
        tmp_path / "generations", max_generations=None
    )
    first = finalize_generation(store, "invalid", monkeypatch)
    second = finalize_generation(store, "missing", monkeypatch)
    store.save_variation_history(_metadata("good"), [first.id, second.id])
    metadata_path = tmp_path / "generations" / "gen_invalid" / "metadata.json"
    metadata_path.write_text("{}", encoding="utf-8")
    assert store.delete_generation("missing")
    bad_path = tmp_path / "generations" / "variations" / "batch_bad.json"
    bad_path.write_text('{"schema_version": 2}', encoding="utf-8")
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    lookup = store.get_variation_history("good")
    listing = store.list_variation_history()

    assert lookup.record is not None
    assert lookup.record.generations == ()
    assert lookup.record.missing_generation_ids == ("missing",)
    assert lookup.record.invalid_generation_ids == ("invalid",)
    assert {(item.code, item.generation_id) for item in lookup.diagnostics} == {
        ("generation_missing", "missing"),
        ("generation_invalid", "invalid"),
    }
    assert listing.records == (lookup.record,)
    assert {(item.code, item.batch_id) for item in listing.diagnostics} == {
        ("manifest_invalid", "bad"),
        ("generation_missing", "good"),
        ("generation_invalid", "good"),
    }
    assert before == {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }


def test_listing_returns_all_batches_and_diagnostics_in_deterministic_order(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CONDUCTOR_CORE_DATA_DIR", str(tmp_path))
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    variations = tmp_path / "generations" / "variations"
    for index in range(101):
        _write_raw_manifest(variations, f"batch-{index:03d}")

    listing = store.list_variation_history()
    assert len(listing.records) == 101
    assert len(listing.diagnostics) == 202
    assert list_variation_history() == listing
    assert [item.manifest.batch_id for item in listing.records] == [
        f"batch-{index:03d}" for index in range(101)
    ]
    assert [
        (item.code, item.batch_id, item.generation_id) for item in listing.diagnostics
    ] == [
        ("generation_missing", f"batch-{index:03d}", generation_id)
        for index in range(101)
        for generation_id in ("missing-a", "missing-b")
    ]
    # Both public listing APIs deliberately reject caller-supplied caps.
    with pytest.raises(TypeError):
        store.list_variation_history(limit=1)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        list_variation_history(limit=1)  # ty: ignore[unknown-argument]

    assert store.clear_variation_history() == 101
    cleared = store.list_variation_history()
    assert cleared.records == ()
    assert cleared.diagnostics == ()


def test_listing_orders_extreme_and_timezone_aware_dates(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    variations = tmp_path / "generations" / "variations"
    dates = {
        "oldest": "0001-01-01T00:00:00+00:00",
        "middle": "2026-09-27T12:00:00+02:00",
        "newest": "9999-12-31T23:59:59+00:00",
    }
    for batch_id, created_at in dates.items():
        _write_raw_manifest(variations, batch_id, created_at=created_at)

    assert [
        record.manifest.batch_id for record in store.list_variation_history().records
    ] == [
        "newest",
        "middle",
        "oldest",
    ]


def test_listing_uses_file_time_for_legacy_naive_manifest(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    variations = tmp_path / "generations" / "variations"
    legacy = _write_raw_manifest(variations, "legacy", created_at="2026-09-27T12:00:00")
    legacy_written_at = datetime(2026, 9, 27, 10, tzinfo=UTC).timestamp()
    os.utime(legacy, (legacy_written_at, legacy_written_at))
    _write_raw_manifest(variations, "aware", created_at="2026-09-27T11:00:00+00:00")

    assert [
        record.manifest.batch_id for record in store.list_variation_history().records
    ] == ["aware", "legacy"]
    assert legacy.stat().st_mtime_ns // 1_000_000_000 == int(legacy_written_at)


def test_listing_returns_all_malformed_and_reference_diagnostics(tmp_path):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    variations = tmp_path / "generations" / "variations"
    _write_raw_manifest(variations, "good")
    for index in range(102):
        (variations / f"batch_bad-{index:03d}.json").write_text(
            "{broken", encoding="utf-8"
        )

    listing = store.list_variation_history()

    assert [record.manifest.batch_id for record in listing.records] == ["good"]
    assert len(listing.diagnostics) == 104
    assert [
        (item.code, item.batch_id, item.generation_id)
        for item in listing.diagnostics[:2]
    ] == [
        ("generation_missing", "good", "missing-a"),
        ("generation_missing", "good", "missing-b"),
    ]
    assert [item.batch_id for item in listing.diagnostics[2:]] == [
        f"bad-{index:03d}" for index in range(102)
    ]


def test_listing_skips_unreadable_neighbor_and_is_read_only(tmp_path, monkeypatch):
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    variations = tmp_path / "generations" / "variations"
    for batch_id in ("good", "blocked"):
        _write_raw_manifest(variations, batch_id, generation_ids=["missing"])
    before = {
        path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    original = storage._load_variation_manifest

    def fail_one(artifact_root, batch_id):
        if batch_id == "blocked":
            raise PermissionError("test unreadable manifest")
        return original(artifact_root, batch_id)

    monkeypatch.setattr(storage, "_load_variation_manifest", fail_one)
    listing = store.list_variation_history()

    assert [record.manifest.batch_id for record in listing.records] == ["good"]
    assert [(item.code, item.batch_id) for item in listing.diagnostics] == [
        ("generation_missing", "good"),
        ("manifest_invalid", "blocked"),
    ]
    after = {
        path.relative_to(tmp_path): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_listing_refreshes_and_matches_top_level_helper(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDUCTOR_CORE_DATA_DIR", str(tmp_path))
    variations = tmp_path / "generations" / "variations"
    _write_raw_manifest(variations, "first", generation_ids=["missing"])
    store = storage.FilesystemArtifactStore(tmp_path / "generations")
    first = store.list_variation_history()
    assert [record.manifest.batch_id for record in first.records] == ["first"]

    _write_raw_manifest(
        variations,
        "second",
        created_at="2026-09-27T13:00:00+00:00",
        generation_ids=["missing"],
    )
    refreshed = store.list_variation_history()
    top_level = list_variation_history()
    assert [record.manifest.batch_id for record in refreshed.records] == [
        "second",
        "first",
    ]
    assert top_level == refreshed
