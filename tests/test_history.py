import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event, current_thread

import pytest
from history_generations import finalize_generation

from conductor_core import storage as history


@pytest.fixture
def isolated_history_dir(monkeypatch, tmp_path):
    generations_dir = tmp_path / "generations"
    monkeypatch.delenv("CONDUCTOR_HOME", raising=False)
    monkeypatch.setenv("CONDUCTOR_CORE_DATA_DIR", str(tmp_path))
    return generations_dir


def _write_binary_file(path: Path, content: bytes = b"test-data"):
    path.write_bytes(content)
    return path


def _generation_fields(*, prompt: str = "prompt", key: str = "C", scale: str = "major"):
    return {
        "prompt": prompt,
        "key": key,
        "scale": scale,
        "model": "model",
        "provider": "OpenAI",
        "temperature": 0.0,
    }


def _write_generation_metadata(
    base_dir: Path,
    *,
    gen_id: str,
    timestamp: datetime,
    prompt: str = "prompt",
    key: str = "C",
    scale: str = "major",
    model: str = "model",
    provider: str = "OpenAI",
    temperature: float = 0.0,
    cost: float | None = None,
    soundfont: str | None = None,
    omit_fields: set[str] | None = None,
):
    gen_dir = base_dir / f"gen_{gen_id}"
    gen_dir.mkdir(parents=True, exist_ok=True)

    metadata = history.GenerationMetadata(
        id=gen_id,
        timestamp=timestamp,
        prompt=prompt,
        key=key,
        scale=scale,
        model=model,
        provider=provider,
        temperature=temperature,
        cost=cost,
        midi_path=str(gen_dir / "loop.mid"),
        audio_path=str(gen_dir / "loop.mp3"),
        soundfont=soundfont,
    )
    (gen_dir / "loop.mid").write_bytes(b"midi")
    (gen_dir / "loop.mp3").write_bytes(b"audio")
    (gen_dir / "metadata.json").write_text(
        metadata.model_dump_json(indent=2, exclude=omit_fields), encoding="utf-8"
    )
    return gen_dir


def test_create_generation_workspace_allocates_canonical_paths(
    isolated_history_dir, monkeypatch
):
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")

    workspace = history.create_generation_workspace()

    gen_dir = isolated_history_dir / "gen_fixed_id"
    assert workspace.id == "fixed_id"
    assert workspace.directory == str(gen_dir)
    assert workspace.midi_path == str(gen_dir / "loop.mid")
    assert workspace.audio_path == str(gen_dir / "loop.mp3")
    assert workspace.messages_path == str(gen_dir / "messages.json")
    assert workspace.metadata_path == str(gen_dir / "metadata.json")
    assert gen_dir.exists()


def test_concurrent_first_use_allocates_distinct_workspaces(tmp_path, monkeypatch):
    root = tmp_path / "generations"
    store = history.FilesystemArtifactStore(root)
    root_creation = Barrier(2, timeout=5)
    real_makedirs = os.makedirs

    def synchronized_makedirs(name, mode=0o777, exist_ok=False):
        # Both callers reach root creation before either creates it on disk.
        if Path(name) == root:
            root_creation.wait()
        return real_makedirs(name, mode=mode, exist_ok=exist_ok)

    monkeypatch.setattr(history.os, "makedirs", synchronized_makedirs)
    monkeypatch.setattr(history, "_generate_id", lambda: current_thread().name)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.create_generation_workspace) for _ in range(2)]
        workspaces = [future.result(timeout=10) for future in futures]

    assert workspaces[0].id != workspaces[1].id
    assert workspaces[0].directory != workspaces[1].directory
    assert all(Path(workspace.directory).is_dir() for workspace in workspaces)


def test_create_generation_workspace_retries_child_collision(tmp_path, monkeypatch):
    root = tmp_path / "generations"
    existing = root / "gen_existing"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("existing generation", encoding="utf-8")
    ids = iter(["existing", "new"])
    monkeypatch.setattr(history, "_generate_id", lambda: next(ids))

    workspace = history.FilesystemArtifactStore(root).create_generation_workspace()

    assert workspace.directory == str(root / "gen_new")
    assert Path(workspace.directory).is_dir()
    assert marker.read_text(encoding="utf-8") == "existing generation"


def test_create_generation_workspace_rejects_file_at_root(tmp_path):
    root = tmp_path / "generations"
    root.write_text("not a directory", encoding="utf-8")

    with pytest.raises(FileExistsError):
        history.FilesystemArtifactStore(root).create_generation_workspace()

    assert root.read_text(encoding="utf-8") == "not a directory"


def test_create_generation_workspace_propagates_root_permission_error(
    tmp_path, monkeypatch
):
    root = tmp_path / "generations"
    real_makedirs = os.makedirs

    def denied_makedirs(name, mode=0o777, exist_ok=False):
        if Path(name) == root:
            raise PermissionError("root creation denied")
        return real_makedirs(name, mode=mode, exist_ok=exist_ok)

    monkeypatch.setattr(history.os, "makedirs", denied_makedirs)

    with pytest.raises(PermissionError, match="root creation denied"):
        history.FilesystemArtifactStore(root).create_generation_workspace()

    assert not root.exists()


def test_generation_metadata_distinguishes_unrecorded_and_explicit_reasoning_settings():
    common_fields = {
        "id": "fixed_id",
        "timestamp": datetime.now(UTC),
        "prompt": "warm rhodes loop",
        "key": "D",
        "scale": "minor",
        "model": "gpt-4o-mini",
        "provider": "OpenAI",
        "temperature": 0.3,
        "midi_path": "loop.mid",
    }

    unrecorded = history.GenerationMetadata.model_validate(common_fields)
    explicit = history.GenerationMetadata.model_validate(
        {**common_fields, "use_thinking": False, "effort": "low"}
    )

    assert unrecorded.use_thinking is None
    assert unrecorded.effort is None
    assert explicit.use_thinking is False
    assert explicit.effort == "low"


def test_finalize_generation_persists_metadata_for_direct_written_artifacts(
    isolated_history_dir, monkeypatch
):
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")

    workspace = history.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    _write_binary_file(Path(workspace.audio_path), b"audio")
    Path(workspace.messages_path).write_text("[]", encoding="utf-8")

    metadata = history.finalize_generation(
        workspace=workspace,
        prompt="warm rhodes loop",
        key="D",
        scale="minor",
        model="gpt-4o-mini",
        provider="OpenAI",
        temperature=0.3,
        use_thinking=False,
        effort="medium",
        cost=1.5,
        soundfont="FM-Piano1-20190916.sf2",
    )

    gen_dir = isolated_history_dir / "gen_fixed_id"
    loaded_metadata = history.get_generation("fixed_id")

    assert gen_dir.exists()
    assert (gen_dir / "loop.mid").read_bytes() == b"midi"
    assert (gen_dir / "loop.mp3").read_bytes() == b"audio"
    assert (gen_dir / "messages.json").read_text(encoding="utf-8") == "[]"
    assert metadata.id == "fixed_id"
    assert metadata.prompt == "warm rhodes loop"
    assert metadata.key == "D"
    assert metadata.scale == "minor"
    assert metadata.model == "gpt-4o-mini"
    assert metadata.provider == "OpenAI"
    assert metadata.temperature == 0.3
    assert metadata.use_thinking is False
    assert metadata.effort == "medium"
    assert metadata.cost == 1.5
    assert metadata.midi_path == str(gen_dir / "loop.mid")
    assert metadata.audio_path == str(gen_dir / "loop.mp3")
    assert metadata.audio_status == "present"
    assert metadata.messages_path == str(gen_dir / "messages.json")
    assert metadata.soundfont == "FM-Piano1-20190916.sf2"
    assert loaded_metadata == metadata
    assert metadata.timestamp.utcoffset() == timedelta(0)
    persisted_timestamp = json.loads(
        Path(workspace.metadata_path).read_text(encoding="utf-8")
    )["timestamp"]
    assert datetime.fromisoformat(persisted_timestamp).utcoffset() == timedelta(0)


def test_generation_ids_use_utc(monkeypatch):
    utc_time = datetime(2026, 10, 8, 3, 4, 5, 123456, tzinfo=UTC)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return utc_time

    monkeypatch.setattr(history, "datetime", FixedDatetime)
    assert history._generate_id() == "20261008_030405_123456"


@pytest.mark.parametrize("module_helpers", [False, True])
def test_mixed_history_returns_utc_and_retains_by_instant_without_rewriting(
    isolated_history_dir, module_helpers
):
    legacy_instant = datetime(2026, 1, 1, tzinfo=UTC)
    timestamps = {
        "legacy": legacy_instant.astimezone().replace(tzinfo=None),
        "utc": legacy_instant + timedelta(hours=1),
        "offset": (legacy_instant - timedelta(hours=1)).astimezone(
            timezone(timedelta(hours=5))
        ),
    }
    metadata_paths = {
        gen_id: _write_generation_metadata(
            isolated_history_dir, gen_id=gen_id, timestamp=timestamp
        )
        / "metadata.json"
        for gen_id, timestamp in timestamps.items()
    }
    original_bytes = {
        gen_id: path.read_bytes() for gen_id, path in metadata_paths.items()
    }
    store = history.FilesystemArtifactStore(isolated_history_dir, max_generations=2)
    load_history = history.load_history if module_helpers else store.load_history
    get_generation = history.get_generation if module_helpers else store.get_generation

    loaded = load_history()
    assert [item.id for item in loaded] == ["utc", "legacy", "offset"]
    for item in loaded:
        expected = timestamps[item.id].astimezone(UTC)
        assert item.timestamp == expected
        assert item.timestamp.utcoffset() == timedelta(0)
        assert get_generation(item.id) == item
        assert metadata_paths[item.id].read_bytes() == original_bytes[item.id]

    history._enforce_limit(isolated_history_dir, max_generations=2)

    assert [item.id for item in load_history()] == ["utc", "legacy"]
    assert not metadata_paths["offset"].parent.exists()
    for gen_id in ("utc", "legacy"):
        assert metadata_paths[gen_id].read_bytes() == original_bytes[gen_id]


def test_failed_render_omits_audio_without_unlinking_shared_file(
    isolated_history_dir, monkeypatch
):
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = history.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    _write_binary_file(Path(workspace.audio_path), b"partial")

    metadata = history.finalize_generation(
        workspace,
        soundfont="custom.sf2",
        audio_render_succeeded=False,
        **_generation_fields(),
    )

    assert metadata.audio_path is None
    assert metadata.audio_status == "not_rendered"
    assert history.get_generation(workspace.id) == metadata
    assert history.load_history() == [metadata]
    assert metadata.soundfont is None
    assert Path(workspace.audio_path).read_bytes() == b"partial"


def test_finalize_generation_requires_direct_written_midi(
    isolated_history_dir, monkeypatch
):
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = history.create_generation_workspace()

    with pytest.raises(FileNotFoundError):
        history.finalize_generation(workspace, **_generation_fields())

    assert not (isolated_history_dir / "gen_fixed_id" / "metadata.json").exists()


@pytest.mark.parametrize("include_current", [False, True])
def test_finalize_generation_rejects_protection_exceeding_capacity(
    tmp_path, include_current
):
    store = history.FilesystemArtifactStore(tmp_path / "generations", max_generations=1)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")

    with pytest.raises(ValueError, match="protected generation count exceeds"):
        store.finalize_generation(
            workspace,
            protected_generation_ids=(workspace.id, "other")
            if include_current
            else ("other",),
            **_generation_fields(),
        )

    assert not Path(workspace.metadata_path).exists()
    assert Path(workspace.midi_path).is_file()


def test_finalize_generation_merges_and_deduplicates_protection(tmp_path):
    root = tmp_path / "generations"
    store = history.FilesystemArtifactStore(root, max_generations=3)
    prior_directories = {
        gen_id: _write_generation_metadata(
            root, gen_id=gen_id, timestamp=datetime(year, 1, 1, tzinfo=UTC)
        )
        for gen_id, year in [("protected", 2000), ("older", 2098), ("newer", 2099)]
    }
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")

    metadata = store.finalize_generation(
        workspace,
        protected_generation_ids=("protected", "protected", workspace.id, workspace.id),
        **_generation_fields(),
    )

    assert store.get_generation(workspace.id) == metadata
    assert Path(workspace.midi_path).is_file()
    assert Path(workspace.metadata_path).is_file()
    assert prior_directories["protected"].is_dir()
    assert prior_directories["newer"].is_dir()
    assert not prior_directories["older"].exists()


@pytest.mark.parametrize("with_audio", [False, True])
def test_failed_metadata_replacement_preserves_saved_generation(
    tmp_path, monkeypatch, with_audio
):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"original midi")
    if with_audio:
        Path(workspace.audio_path).write_bytes(b"original audio")
    saved = store.finalize_generation(workspace, **_generation_fields())
    directory = Path(workspace.directory)
    original = {path.name: path.read_bytes() for path in directory.iterdir()}
    real_replace = os.replace

    def deny_metadata_replace(source, destination):
        if Path(destination) == Path(workspace.metadata_path):
            raise PermissionError("metadata locked")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", deny_metadata_replace)
    with pytest.raises(PermissionError, match="metadata locked"):
        store.finalize_generation(
            workspace,
            audio_render_succeeded=False if with_audio else None,
            **_generation_fields(prompt="changed"),
        )

    assert store.cleanup_generation_workspace(workspace) is False
    assert store.get_generation(workspace.id) == saved
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == original


def test_failed_render_does_not_delete_preview_published_by_retry(
    tmp_path, monkeypatch
):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    audio = Path(workspace.audio_path)
    audio.write_bytes(b"partial")
    write_metadata = history._write_metadata_file

    def publish_then_retry(path, metadata):
        write_metadata(path, metadata)
        if metadata.audio_path is None:
            audio.write_bytes(b"retry")
            store.finalize_generation(
                workspace, audio_render_succeeded=True, **_generation_fields()
            )

    monkeypatch.setattr(history, "_write_metadata_file", publish_then_retry)
    store.finalize_generation(
        workspace, audio_render_succeeded=False, **_generation_fields()
    )
    saved = store.get_generation(workspace.id)
    assert saved is not None
    assert saved.audio_status == "present"
    assert audio.read_bytes() == b"retry"


@pytest.mark.parametrize("success", [True, False])
def test_metadata_edit_serializes_with_direct_render(tmp_path, monkeypatch, success):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    preview = Path(workspace.audio_path)
    if not success:
        preview.write_bytes(b"original")
    store.finalize_generation(workspace, **_generation_fields())
    read = history._read_workspace_metadata
    editing = Event()
    resume = Event()
    publishing = Event()

    def pause_after_read(workspace):
        previous = read(workspace)
        editing.set()
        assert resume.wait(timeout=5)
        return previous

    def publish():
        preview.write_bytes(b"complete" if success else b"partial")
        publishing.set()
        return history.finalize_generation(
            workspace, audio_render_succeeded=success, **_generation_fields()
        )

    monkeypatch.setattr(history, "_read_workspace_metadata", pause_after_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        edit = pool.submit(store.finalize_generation, workspace, **_generation_fields())
        try:
            assert editing.wait(timeout=5)
            retry = pool.submit(publish)
            assert publishing.wait(timeout=5)
            with pytest.raises(TimeoutError):
                retry.result(timeout=0.2)
        finally:
            resume.set()
        edit.result()
        saved = retry.result()

    assert store.get_generation(workspace.id) == saved
    assert saved.audio_status == ("present" if success else "not_rendered")


@pytest.mark.parametrize(
    "edit_first", [True, False], ids=["edit-first", "commit-first"]
)
def test_metadata_edit_and_staged_commit_preserve_both_updates(
    tmp_path, monkeypatch, edit_first
):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    Path(workspace.audio_path).write_bytes(b"old")
    store.finalize_generation(workspace, **_generation_fields())
    read = history._read_workspace_metadata
    first_read = Event()
    resume = Event()
    second_started = Event()

    def pause_first_read(workspace):
        metadata = read(workspace)
        if not first_read.is_set():
            first_read.set()
            assert resume.wait(timeout=5)
        return metadata

    with store.stage_generation_audio(workspace.id) as stage:
        Path(stage.path).write_bytes(b"new")
        monkeypatch.setattr(history, "_read_workspace_metadata", pause_first_read)

        def update(edit):
            if edit != edit_first:
                second_started.set()
            if edit:
                return store.finalize_generation(
                    workspace, **_generation_fields(prompt="edited")
                )
            return stage.commit(soundfont="new.sf2")

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(update, edit_first)
            try:
                assert first_read.wait(timeout=5)
                second = pool.submit(update, not edit_first)
                assert second_started.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    second.result(timeout=0.2)
            finally:
                resume.set()
            first.result()
            second.result()

    saved = store.get_generation(workspace.id)
    assert saved is not None
    assert saved.prompt == "edited"
    assert saved.audio_status == "present"
    assert saved.soundfont == "new.sf2"
    assert saved.audio_path is not None
    assert Path(saved.audio_path).read_bytes() == b"new"


def test_metadata_retry_cannot_publish_a_failed_render(tmp_path):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    store.finalize_generation(workspace, **_generation_fields())
    audio = Path(workspace.audio_path)
    audio.write_bytes(b"partial")
    store.finalize_generation(
        workspace, audio_render_succeeded=False, **_generation_fields()
    )
    updated = store.finalize_generation(workspace, **_generation_fields(prompt="new"))
    assert updated.audio_path is None
    assert store.get_generation(workspace.id) == updated

    audio.write_bytes(b"complete")
    store.finalize_generation(
        workspace,
        audio_render_succeeded=True,
        soundfont="piano.sf2",
        **_generation_fields(),
    )
    saved = store.finalize_generation(workspace, **_generation_fields(prompt="edited"))
    assert saved.audio_path == workspace.audio_path
    assert saved.soundfont == "piano.sf2"


def _lock_metadata(monkeypatch, function, *, failures, error=PermissionError):
    """Fail the first metadata reads or replacements and record the retry waits."""
    module, name = (os, "replace") if function == "replace" else (history, "open")
    real = os.replace if function == "replace" else open
    waits = []
    calls = []

    def locked(*args, **kwargs):
        path = args[1] if function == "replace" else args[0]
        if Path(path).name == "metadata.json":
            calls.append(path)
            if len(calls) <= failures:
                raise error("metadata locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(history.time, "sleep", waits.append)
    monkeypatch.setattr(module, name, locked, raising=False)
    return calls, waits


def test_metadata_edit_aborts_when_existing_record_stays_locked(tmp_path, monkeypatch):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    Path(workspace.audio_path).write_bytes(b"preview")
    store.finalize_generation(workspace, **_generation_fields())
    original = Path(workspace.metadata_path).read_bytes()
    _lock_metadata(monkeypatch, "open", failures=99)

    with pytest.raises(PermissionError, match="metadata locked"):
        store.finalize_generation(workspace, **_generation_fields(prompt="edit"))
    assert Path(workspace.metadata_path).read_bytes() == original


def test_metadata_edit_preserves_temporarily_missing_staged_preview(tmp_path):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    store.finalize_generation(workspace, **_generation_fields())
    with store.stage_generation_audio(workspace.id) as stage:
        Path(stage.path).write_bytes(b"preview")
        saved = stage.commit(soundfont="piano.sf2")
    assert saved.audio_path is not None
    preview = Path(saved.audio_path)
    moved = preview.rename(tmp_path / "offline.mp3")
    edited = store.finalize_generation(workspace, **_generation_fields(prompt="edited"))
    assert edited.audio_status == "missing"
    assert edited.audio_path is None
    assert store.get_generation(workspace.id) == edited

    moved.rename(preview)
    restored = store.get_generation(workspace.id)
    assert restored is not None
    assert restored.prompt == "edited"
    assert restored.audio_path == str(preview)
    assert restored.soundfont == "piano.sf2"


def test_metadata_read_recovers_from_brief_lock(tmp_path, monkeypatch, caplog):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    saved = store.finalize_generation(workspace, **_generation_fields())

    _, waits = _lock_metadata(monkeypatch, "open", failures=4)

    assert store.load_history() == [saved]
    assert waits == [0.001, 0.002, 0.004, 0.008]
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("error", "expected_calls"), [(PermissionError, 5), (FileNotFoundError, 1)]
)
def test_unreadable_metadata_stops_retrying(
    tmp_path, monkeypatch, error, expected_calls
):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    store.finalize_generation(workspace, **_generation_fields())

    calls, _ = _lock_metadata(monkeypatch, "open", failures=99, error=error)

    assert store.load_history() == []
    assert len(calls) == expected_calls


def test_retention_counts_briefly_locked_generation(isolated_history_dir, monkeypatch):
    for gen_id, day in (("older", 1), ("newer", 2)):
        _write_generation_metadata(
            isolated_history_dir,
            gen_id=gen_id,
            timestamp=datetime(2026, 1, day, tzinfo=UTC),
        )
    _lock_metadata(monkeypatch, "open", failures=4)

    history._enforce_limit(isolated_history_dir, max_generations=1)

    assert [path.name for path in isolated_history_dir.iterdir()] == ["gen_newer"]


def test_finalize_recovers_from_brief_metadata_lock(tmp_path, monkeypatch):
    store = history.FilesystemArtifactStore(tmp_path)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    calls, _ = _lock_metadata(monkeypatch, "replace", failures=4)

    saved = store.finalize_generation(workspace, **_generation_fields())

    assert len(calls) == 5
    assert store.get_generation(workspace.id) == saved


def test_finalize_generation_replaces_hard_linked_metadata_without_overwriting_target(
    tmp_path, monkeypatch
):
    store = history.FilesystemArtifactStore(tmp_path / "generations")
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = store.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    os.link(victim, workspace.metadata_path)

    metadata = store.finalize_generation(workspace, **_generation_fields())

    assert victim.read_text(encoding="utf-8") == "keep"
    assert not os.path.samefile(victim, workspace.metadata_path)
    assert store.get_generation(metadata.id) == metadata


def test_finalize_generation_rejects_hard_linked_midi(tmp_path, monkeypatch):
    store = history.FilesystemArtifactStore(tmp_path / "generations")
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = store.create_generation_workspace()
    source = tmp_path / "outside.mid"
    source.write_bytes(b"midi")
    os.link(source, workspace.midi_path)

    with pytest.raises(ValueError, match="must not be hard linked"):
        store.finalize_generation(workspace, **_generation_fields())

    assert source.read_bytes() == b"midi"
    assert not Path(workspace.metadata_path).exists()


def test_cleanup_generation_workspace_removes_only_unfinalized_directories(
    isolated_history_dir, monkeypatch
):
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = history.create_generation_workspace()

    assert history.cleanup_generation_workspace(workspace) is True
    assert not (isolated_history_dir / "gen_fixed_id").exists()

    workspace = history.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    history.finalize_generation(workspace, **_generation_fields())

    assert history.cleanup_generation_workspace(workspace) is False
    assert (isolated_history_dir / "gen_fixed_id").exists()


def test_store_rejects_workspace_from_another_artifact_root(tmp_path, monkeypatch):
    first_store = history.FilesystemArtifactStore(tmp_path / "first")
    second_store = history.FilesystemArtifactStore(tmp_path / "second")
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = first_store.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")

    with pytest.raises(ValueError, match="does not match generation"):
        second_store.finalize_generation(workspace, **_generation_fields())

    with pytest.raises(ValueError, match="does not match generation"):
        second_store.cleanup_generation_workspace(workspace)

    assert Path(workspace.directory).exists()


def test_store_rejects_workspace_with_mixed_canonical_paths(tmp_path, monkeypatch):
    store = history.FilesystemArtifactStore(tmp_path / "generations")
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = store.create_generation_workspace()
    victim = tmp_path / "victim"
    victim.mkdir()
    mixed_workspace = workspace.model_copy(
        update={"metadata_path": str(victim / "metadata.json")}
    )

    with pytest.raises(ValueError, match="metadata_path does not match generation"):
        store.cleanup_generation_workspace(mixed_workspace)

    assert Path(workspace.directory).exists()
    assert victim.exists()


@pytest.mark.parametrize(
    "soundfont_fields", [set(), {"soundfont"}], ids=["null", "omitted"]
)
def test_load_history_sorts_newest_first_and_accepts_missing_legacy_fields(
    isolated_history_dir,
    soundfont_fields,
):
    now = datetime.now(UTC)
    _write_generation_metadata(
        isolated_history_dir,
        gen_id="older",
        timestamp=now - timedelta(days=1),
        omit_fields={"use_thinking", "effort"} | soundfont_fields,
    )
    _write_generation_metadata(
        isolated_history_dir,
        gen_id="newer",
        timestamp=now,
        soundfont="FM-Piano1-20190916.sf2",
    )

    loaded = history.load_history()

    assert [entry.id for entry in loaded] == ["newer", "older"]
    assert loaded[0].soundfont == "FM-Piano1-20190916.sf2"
    assert loaded[1].soundfont is None
    assert loaded[1].use_thinking is None
    assert loaded[1].effort is None


def test_load_history_skips_missing_and_malformed_metadata(isolated_history_dir):
    valid_dir = _write_generation_metadata(
        isolated_history_dir,
        gen_id="valid",
        timestamp=datetime.now(UTC),
    )
    missing_dir = isolated_history_dir / "gen_missing"
    missing_dir.mkdir(parents=True)
    bad_dir = isolated_history_dir / "gen_bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metadata.json").write_text("{not-json}", encoding="utf-8")

    loaded = history.load_history()

    assert [entry.id for entry in loaded] == ["valid"]
    assert valid_dir.exists()
    assert missing_dir.exists()
    assert bad_dir.exists()


def test_load_history_skips_missing_midi_and_preserves_valid_neighbors(
    isolated_history_dir, caplog
):
    now = datetime.now(UTC)
    _write_generation_metadata(
        isolated_history_dir,
        gen_id="older",
        timestamp=now - timedelta(days=2),
    )
    corrupt_dir = _write_generation_metadata(
        isolated_history_dir,
        gen_id="corrupt",
        timestamp=now - timedelta(days=1),
    )
    _write_generation_metadata(
        isolated_history_dir,
        gen_id="newer",
        timestamp=now,
    )
    (corrupt_dir / "loop.mid").unlink()
    remaining_files = {
        path.name: path.read_bytes() for path in corrupt_dir.iterdir() if path.is_file()
    }

    with caplog.at_level("WARNING", logger="conductor_core.storage"):
        loaded = history.load_history()

    assert [entry.id for entry in loaded] == ["newer", "older"]
    assert any(
        "Missing required artifact for generation gen_corrupt" in record.message
        and "loop.mid" in record.message
        for record in caplog.records
    )
    assert corrupt_dir.exists()
    assert {
        path.name: path.read_bytes() for path in corrupt_dir.iterdir() if path.is_file()
    } == remaining_files


def test_load_history_allows_missing_optional_artifacts(tmp_path):
    store = history.FilesystemArtifactStore(tmp_path / "generations")
    workspace = store.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    _write_binary_file(Path(workspace.audio_path), b"audio")
    Path(workspace.messages_path).write_text("[]", encoding="utf-8")
    store.finalize_generation(
        workspace,
        soundfont="soundfont.sf2",
        **_generation_fields(),
    )
    Path(workspace.audio_path).unlink()
    Path(workspace.messages_path).unlink()

    loaded = store.load_history()

    assert len(loaded) == 1
    assert loaded[0].midi_path == workspace.midi_path
    assert loaded[0].audio_path is None
    assert loaded[0].messages_path is None
    assert loaded[0].audio_status == "missing"
    serialized = loaded[0].model_dump_json()
    assert history.GenerationMetadata.model_validate_json(serialized) == loaded[0]
    assert loaded[0].soundfont == "soundfont.sf2"
    assert store.get_generation(workspace.id) == loaded[0]

    with store.stage_generation_audio(workspace.id) as stage:
        Path(stage.path).write_bytes(b"restored")
        restored = stage.commit(soundfont=loaded[0].soundfont)
    assert restored.audio_status == "present"
    assert store.get_generation(workspace.id) == restored
    assert "audio_status" not in json.loads(Path(workspace.metadata_path).read_text())


def test_retention_skips_mismatched_metadata_id_without_deleting_other_generation(
    tmp_path,
):
    root = tmp_path / "generations"
    attacker_dir = _write_generation_metadata(
        root,
        gen_id="attacker",
        timestamp=datetime.now(UTC) - timedelta(days=1),
    )
    victim_dir = _write_generation_metadata(
        root,
        gen_id="victim",
        timestamp=datetime.now(UTC),
    )
    attacker_metadata_path = attacker_dir / "metadata.json"
    attacker_metadata = json.loads(attacker_metadata_path.read_text(encoding="utf-8"))
    attacker_metadata["id"] = "victim"
    attacker_metadata_path.write_text(json.dumps(attacker_metadata), encoding="utf-8")
    store = history.FilesystemArtifactStore(root, max_generations=1)

    assert [entry.id for entry in store.load_history()] == ["victim"]

    history._enforce_limit(root, max_generations=1)

    assert attacker_dir.exists()
    assert victim_dir.exists()


def test_copied_history_reconstructs_artifact_paths_under_new_root(
    tmp_path, monkeypatch
):
    source_root = tmp_path / "source"
    source_store = history.FilesystemArtifactStore(source_root, max_generations=None)
    monkeypatch.setattr(history, "_generate_id", lambda: "fixed_id")
    workspace = source_store.create_generation_workspace()
    _write_binary_file(Path(workspace.midi_path), b"midi")
    _write_binary_file(Path(workspace.audio_path), b"audio")
    Path(workspace.messages_path).write_text("[]", encoding="utf-8")
    source_store.finalize_generation(
        workspace,
        soundfont=str(tmp_path / "fonts" / "soundfont.sf2"),
        **_generation_fields(),
    )
    stored_text = (source_root / "gen_fixed_id" / "metadata.json").read_text(
        encoding="utf-8"
    )
    assert json.dumps(str(source_root))[1:-1] not in stored_text
    stored = json.loads(stored_text)
    assert stored["midi_path"] == "loop.mid"
    assert stored["audio_path"] == "loop.mp3"
    assert "audio_status" not in stored
    assert stored["messages_path"] == "messages.json"

    destination_root = tmp_path / "destination"
    shutil.copytree(source_root, destination_root)
    shutil.rmtree(source_root)
    destination_store = history.FilesystemArtifactStore(destination_root)

    loaded = destination_store.load_history()[0]
    generation_dir = destination_root / "gen_fixed_id"

    assert loaded.midi_path == str(generation_dir / "loop.mid")
    assert loaded.audio_path == str(generation_dir / "loop.mp3")
    assert loaded.audio_status == "present"
    assert loaded.messages_path == str(generation_dir / "messages.json")
    assert loaded.soundfont == "soundfont.sf2"
    assert destination_store.get_generation("fixed_id") == loaded


def test_get_generation_returns_none_for_missing_or_invalid_metadata(
    isolated_history_dir,
):
    missing_result = history.get_generation("missing")

    bad_dir = isolated_history_dir / "gen_broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metadata.json").write_text(
        json.dumps({"id": "broken"}), encoding="utf-8"
    )

    broken_result = history.get_generation("broken")

    assert missing_result is None
    assert broken_result is None


def test_get_generation_warns_for_missing_midi_without_mutating_record(
    tmp_path, caplog
):
    root = tmp_path / "generations"
    store = history.FilesystemArtifactStore(root)
    corrupt_dir = _write_generation_metadata(
        root,
        gen_id="corrupt",
        timestamp=datetime.now(UTC),
    )
    (corrupt_dir / "loop.mid").unlink()
    remaining_files = {
        path.name: path.read_bytes() for path in corrupt_dir.iterdir() if path.is_file()
    }

    with caplog.at_level("WARNING", logger="conductor_core.storage"):
        loaded = store.get_generation("corrupt")

    assert loaded is None
    assert any(
        "Missing required artifact for generation corrupt" in record.message
        and "loop.mid" in record.message
        for record in caplog.records
    )
    assert corrupt_dir.exists()
    assert {
        path.name: path.read_bytes() for path in corrupt_dir.iterdir() if path.is_file()
    } == remaining_files


def test_get_generation_is_silent_for_absent_generation(tmp_path, caplog):
    store = history.FilesystemArtifactStore(tmp_path / "generations")

    with caplog.at_level("WARNING", logger="conductor_core.storage"):
        loaded = store.get_generation("absent")

    assert loaded is None
    assert not caplog.records


def test_delete_generation_removes_directory_and_handles_missing_id(
    isolated_history_dir,
):
    _write_generation_metadata(
        isolated_history_dir, gen_id="delete_me", timestamp=datetime.now(UTC)
    )

    assert history.delete_generation("delete_me") is True
    assert not (isolated_history_dir / "gen_delete_me").exists()
    assert history.delete_generation("delete_me") is False


@pytest.mark.parametrize(
    "gen_id",
    [
        ".",
        "..",
        "anchor/../../victim",
        "anchor\\..\\..\\victim",
    ],
)
def test_store_rejects_generation_ids_with_path_components(tmp_path, gen_id):
    store = history.FilesystemArtifactStore(tmp_path / "generations")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty path component"):
        store.get_generation(gen_id)

    with pytest.raises(ValueError, match="non-empty path component"):
        store.delete_generation(gen_id)

    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_store_rejects_generation_symlink_that_escapes_root(tmp_path):
    root = tmp_path / "generations"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep", encoding="utf-8")

    try:
        (root / "gen_escape").symlink_to(victim, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    store = history.FilesystemArtifactStore(root)
    with pytest.raises(ValueError, match="direct child"):
        store.delete_generation("escape")

    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_self_pointing_generation_link_does_not_break_save_or_history(
    tmp_path, monkeypatch
):
    root = tmp_path / "generations"
    root.mkdir()
    link = root / "gen_loop"
    if os.name == "nt":
        # Unlike directory symlinks, junctions need no Windows privilege.
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(link)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(link, target_is_directory=True)
    store = history.FilesystemArtifactStore(root, max_generations=1)

    finalize_generation(store, "older", monkeypatch)
    finalize_generation(store, "newer", monkeypatch)

    assert [entry.id for entry in store.load_history()] == ["newer"]
    assert {path.name for path in root.iterdir()} == {"gen_loop", "gen_newer"}


def test_default_store_keeps_every_generation(tmp_path, monkeypatch):
    root = tmp_path / "generations"
    now = datetime.now(UTC)
    for index in range(25):
        _write_generation_metadata(
            root, gen_id=f"old_{index:02}", timestamp=now - timedelta(days=index + 1)
        )
    store = history.FilesystemArtifactStore(root)
    finalize_generation(store, "new", monkeypatch)

    assert len(store.load_history()) == 26


@pytest.mark.parametrize("missing_midi_id", ["older", "newer"])
def test_enforce_limit_counts_generation_missing_midi(
    isolated_history_dir, missing_midi_id
):
    now = datetime.now(UTC)
    for gen_id, timestamp in [("older", now - timedelta(days=1)), ("newer", now)]:
        directory = _write_generation_metadata(
            isolated_history_dir, gen_id=gen_id, timestamp=timestamp
        )
        if gen_id == missing_midi_id:
            (directory / "loop.mid").unlink()

    history._enforce_limit(isolated_history_dir, max_generations=1)

    assert {path.name for path in isolated_history_dir.iterdir()} == {"gen_newer"}


@pytest.mark.parametrize("locked_step", ["rename", "rmtree"])
def test_delete_recovers_from_brief_lock(tmp_path, monkeypatch, locked_step):
    store = history.FilesystemArtifactStore(tmp_path)
    finalize_generation(store, "busy", monkeypatch)
    module = os if locked_step == "rename" else shutil
    real = getattr(module, locked_step)
    failures = iter([PermissionError("reader active")] * 4)

    def lock(*args, **kwargs):
        for failure in failures:
            raise failure
        return real(*args, **kwargs)

    monkeypatch.setattr(history.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(module, locked_step, lock)

    assert store.delete_generation("busy") is True
    assert next(failures, None) is None
    assert list(tmp_path.iterdir()) == []


def test_delete_keeps_locked_generation_complete(tmp_path, monkeypatch):
    store = history.FilesystemArtifactStore(tmp_path)
    saved = finalize_generation(store, "locked", monkeypatch)
    directory = Path(saved.midi_path).parent
    original = {path.name: path.read_bytes() for path in directory.iterdir()}

    def deny(source, destination):
        raise PermissionError("generation locked")

    monkeypatch.setattr(history.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(os, "rename", deny)

    assert store.delete_generation("locked") is False
    assert store.load_history() == [saved]
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == original


def test_delete_reports_files_it_could_not_remove(tmp_path, monkeypatch, caplog):
    store = history.FilesystemArtifactStore(tmp_path)
    finalize_generation(store, "leftover", monkeypatch)

    def deny(path, **kwargs):
        raise PermissionError("file locked")

    monkeypatch.setattr(history.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(shutil, "rmtree", deny)

    assert store.delete_generation("leftover") is True
    assert store.load_history() == []
    (leftover,) = tmp_path.iterdir()
    assert str(leftover) in caplog.text


@pytest.mark.parametrize("cleanup", ["delete", "retention", "clear"])
def test_later_cleanup_clears_files_left_by_earlier_delete(
    isolated_history_dir, monkeypatch, cleanup
):
    store = history.FilesystemArtifactStore(isolated_history_dir)
    for gen_id in ("first", "second", "third"):
        finalize_generation(store, gen_id, monkeypatch)
    unrelated = isolated_history_dir / ".deleting-notes"
    unrelated.mkdir()

    def deny(path, **kwargs):
        raise PermissionError("file locked")

    with monkeypatch.context() as locked:
        locked.setattr(history.time, "sleep", lambda seconds: None)
        locked.setattr(shutil, "rmtree", deny)
        store.delete_generation("first")
    assert len(list(isolated_history_dir.glob(".deleting-*"))) == 2

    if cleanup == "delete":
        store.delete_generation("second")
    elif cleanup == "retention":
        history._enforce_limit(isolated_history_dir, max_generations=1)
    else:
        history.clear_history()

    assert list(isolated_history_dir.glob(".deleting-*")) == [unrelated]


@pytest.mark.parametrize("metadata_locked", [False, True])
def test_overlapping_delete_warns_only_about_remaining_files(
    tmp_path, monkeypatch, caplog, metadata_locked
):
    store = history.FilesystemArtifactStore(tmp_path)
    finalize_generation(store, "shared", monkeypatch)
    real_unlink = os.unlink

    def lose_race(path, **kwargs):
        if metadata_locked and Path(path).name == "metadata.json":
            raise PermissionError("metadata locked")
        real_unlink(path, **kwargs)
        raise FileNotFoundError(path)

    monkeypatch.setattr(history.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(os, "unlink", lose_race)

    assert store.delete_generation("shared") is True
    assert ("could not remove" in caplog.text) is metadata_locked
    assert bool(list(tmp_path.iterdir())) is metadata_locked


def test_retention_delete_failure_preserves_new_and_locked_generations(
    tmp_path, monkeypatch, caplog
):
    store = history.FilesystemArtifactStore(tmp_path, max_generations=1)
    locked = finalize_generation(store, "locked", monkeypatch)
    real_rename = os.rename

    def deny_locked(source, destination):
        if Path(source) == Path(locked.midi_path).parent:
            raise PermissionError("generation locked")
        return real_rename(source, destination)

    monkeypatch.setattr(os, "rename", deny_locked)
    new = finalize_generation(store, "new", monkeypatch)

    assert "generation locked" in caplog.text
    assert store.get_generation("locked") == locked
    assert store.get_generation("new") == new


def test_save_succeeds_when_parallel_save_removes_same_old_generation(
    tmp_path, monkeypatch, caplog
):
    store = history.FilesystemArtifactStore(tmp_path, max_generations=1)
    old = finalize_generation(store, "old", monkeypatch)
    old_directory = Path(old.midi_path).parent
    load_candidates = history._load_retention_candidates
    real_realpath = os.path.realpath

    def load_then_lose_race(root):
        candidates = load_candidates(root)
        # Windows can resolve a directory to the name a parallel delete gave it.
        monkeypatch.setattr(
            os.path,
            "realpath",
            lambda path, **kwargs: (
                str(tmp_path / ".deleting-other")
                if Path(path) == old_directory
                else real_realpath(path, **kwargs)
            ),
        )
        return candidates

    monkeypatch.setattr(history, "_load_retention_candidates", load_then_lose_race)

    new = finalize_generation(store, "new", monkeypatch)

    assert store.get_generation("new") == new
    assert "Could not remove old generation old" in caplog.text


def test_enforce_limit_does_not_delete_active_workspace(tmp_path, monkeypatch):
    root = tmp_path / "generations"
    store = history.FilesystemArtifactStore(root, max_generations=1)
    monkeypatch.setattr(history, "_generate_id", lambda: "active")
    active_workspace = store.create_generation_workspace()
    _write_binary_file(Path(active_workspace.midi_path), b"active-midi")
    finalize_generation(store, "completed", monkeypatch, midi=b"completed-midi")

    assert Path(active_workspace.midi_path).read_bytes() == b"active-midi"
    assert {path.name for path in root.iterdir()} == {"gen_active", "gen_completed"}

    store.finalize_generation(
        active_workspace,
        **_generation_fields(prompt="active prompt", key="D", scale="minor"),
    )

    assert {path.name for path in root.iterdir()} == {"gen_active"}


@pytest.mark.parametrize(
    ("limit", "expected_directories"),
    [
        pytest.param(1, {"gen_03"}, id="keep-one"),
        pytest.param(2, {"gen_02", "gen_03"}, id="keep-two"),
        pytest.param(None, {"gen_01", "gen_02", "gen_03"}, id="unlimited"),
    ],
)
def test_filesystem_artifact_store_retains_expected_generations(
    tmp_path, monkeypatch, limit, expected_directories
):
    root = tmp_path / "generations"
    store = history.FilesystemArtifactStore(root, max_generations=limit)
    for gen_id in ("01", "02", "03"):
        metadata = finalize_generation(store, gen_id, monkeypatch, midi=gen_id.encode())

    assert store.max_generations == limit
    assert {path.name for path in root.iterdir()} == expected_directories
    assert Path(metadata.midi_path).read_bytes() == b"03"


@pytest.mark.parametrize("max_generations", [0, -1])
def test_filesystem_artifact_store_rejects_non_positive_limit(
    tmp_path, max_generations
):
    with pytest.raises(
        ValueError, match="max_generations must be None or a positive integer"
    ):
        history.FilesystemArtifactStore(
            tmp_path / "generations",
            max_generations=max_generations,
        )


def test_history_count_and_clear_history_reflect_saved_generations(
    isolated_history_dir,
):
    _write_generation_metadata(
        isolated_history_dir,
        gen_id="one",
        timestamp=datetime.now(UTC) - timedelta(minutes=1),
    )
    _write_generation_metadata(
        isolated_history_dir, gen_id="two", timestamp=datetime.now(UTC)
    )

    assert history.get_history_count() == 2
    assert history.clear_history() == 2
    assert history.get_history_count() == 0


def test_filesystem_artifact_store_uses_instance_root(tmp_path, monkeypatch):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_store = history.FilesystemArtifactStore(first_root)
    second_store = history.FilesystemArtifactStore(second_root)
    ids = iter(["one", "two"])
    monkeypatch.setattr(history, "_generate_id", lambda: next(ids))

    first_workspace = first_store.create_generation_workspace()
    second_workspace = second_store.create_generation_workspace()
    _write_binary_file(Path(first_workspace.midi_path), b"first-midi")
    _write_binary_file(Path(second_workspace.midi_path), b"second-midi")

    first_metadata = first_store.finalize_generation(
        workspace=first_workspace,
        prompt="first prompt",
        key="C",
        scale="major",
        model="model-a",
        provider="OpenAI",
        temperature=0.0,
    )
    second_metadata = second_store.finalize_generation(
        workspace=second_workspace,
        prompt="second prompt",
        key="D",
        scale="minor",
        model="model-b",
        provider="Google",
        temperature=0.1,
    )

    assert first_metadata.id == "one"
    assert second_metadata.id == "two"
    assert [entry.id for entry in first_store.load_history()] == ["one"]
    assert [entry.id for entry in second_store.load_history()] == ["two"]
