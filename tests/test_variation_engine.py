import json
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from conductor_core import (
    EngineConfig,
    LoopGenerationEngine,
    VariationGenerationRequest,
    VariationUsage,
    storage,
)
from conductor_core import engine as engine_module


def request(*, count=2, **options):
    return VariationGenerationRequest(
        key="C",
        scale="Major",
        description="warm keys",
        model="gpt-4o-mini",
        provider="OpenAI",
        count=count,
        **options,
    )


def provider_result(variations, **overrides):
    values = {
        "variations": tuple(variations),
        "provider": "OpenAI",
        "messages": [{"role": "user", "content": "shared"}],
        "usage": VariationUsage(input_tokens=10, output_tokens=20, total_tokens=30),
        "cost": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(("count", "limit"), [(2, 1), (4, 2)])
@pytest.mark.parametrize("inject_store", [False, True])
def test_oversized_batch_is_rejected_before_provider_or_storage(
    monkeypatch, tmp_path, count, limit, inject_store
):
    events = []
    root = tmp_path / "generations"
    engine = LoopGenerationEngine(
        EngineConfig(artifact_root=root, max_generations=20 if inject_store else limit),
        store=storage.FilesystemArtifactStore(root, max_generations=limit)
        if inject_store
        else None,
    )
    provider = Mock()
    allocate = Mock()
    save_manifest = Mock()
    monkeypatch.setattr(engine_module.routing, "generate_variations", provider)
    monkeypatch.setattr(engine.store, "create_generation_workspace", allocate)
    monkeypatch.setattr(engine.store, "save_variation_history", save_manifest)

    with pytest.raises(ValueError, match=f"Requested {count} variations") as error:
        engine.generate_variations(
            request(count=count), progress_callback=events.append
        )

    assert str(error.value) == (
        f"Requested {count} variations, but this store retains at most {limit} "
        f"generations. Set max_generations >= {count} or None."
    )
    provider.assert_not_called()
    allocate.assert_not_called()
    save_manifest.assert_not_called()
    assert not root.exists()
    assert not (tmp_path / "generations" / "variations").exists()
    assert [event.status for event in events] == ["started", "failed"]
    assert events[0].batch_id is not None
    assert events[0].batch_id == events[1].batch_id
    assert all(event.variation_index is None for event in events)


@pytest.mark.parametrize(
    ("limit", "clock_order"),
    [(limit, order) for limit in (2, 3) for order in ("forward", "backward", "same")]
    + [(None, "forward")],
)
def test_allowed_batch_survives_retention_of_older_generations(
    monkeypatch, tmp_path, sample_loop, limit, clock_order
):
    # With fixed IDs, each batch uses two finalization times and one manifest time.
    # Keep older IDs higher for ties so timestamp and ID sorting favor old history.
    first = datetime(2026, 1, 2, tzinfo=UTC)
    delta = timedelta(days=1 if clock_order == "forward" else -1)
    second = first if clock_order == "same" else first + delta
    timestamps = iter(
        [first + timedelta(seconds=index) for index in range(3)]
        + [second + timedelta(seconds=index) for index in range(3)]
    )
    generation_ids = iter(("old-a", "old-b", "new-a", "new-b"))
    monkeypatch.setattr(storage, "_generate_id", lambda: next(generation_ids))

    class SteppingDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            timestamp = next(timestamps)
            return timestamp.astimezone(tz) if tz is not None else timestamp

    monkeypatch.setattr(storage, "datetime", SteppingDatetime)
    provider = Mock(return_value=provider_result((sample_loop, sample_loop)))
    monkeypatch.setattr(engine_module.routing, "generate_variations", provider)
    store = storage.FilesystemArtifactStore(
        tmp_path / "generations", max_generations=limit
    )
    engine = LoopGenerationEngine(
        EngineConfig(artifact_root=tmp_path / "unused-config-root", max_generations=1),
        store=store,
    )
    older = engine.generate_variations(request())

    result = engine.generate_variations(request())

    assert provider.call_count == 2
    assert result.status == "complete"
    assert len(result.items) == 2
    assert all(Path(item.generation.midi_path).is_file() for item in result.items)
    lookup = store.get_variation_history(result.metadata.batch_id)
    assert lookup.record is not None
    assert lookup.diagnostics == ()
    assert lookup.record.manifest.generation_ids == tuple(
        item.generation.id for item in result.items
    )
    assert lookup.record.missing_generation_ids == ()
    assert lookup.record.invalid_generation_ids == ()

    expected_older = 2 if limit is None else limit - 2
    assert [Path(item.generation.midi_path).exists() for item in older.items] == (
        [False] * (2 - expected_older) + [True] * expected_older
    )
    assert len(store.load_history()) == 2 + expected_older
    assert not (tmp_path / "unused-config-root").exists()

    # Protection ends with this batch. An ordinary later finalization can prune
    # the batch according to timestamps without changing its saved manifest.
    monkeypatch.setattr(storage, "_generate_id", lambda: "later")
    timestamps = iter([datetime(2026, 1, 4, tzinfo=UTC)])
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(b"midi")
    store.finalize_generation(
        workspace, "later", "C", "Major", "test-model", "OpenAI", 0.5
    )
    assert len(store.load_history()) == (5 if limit is None else limit)
    assert store.get_variation_history(result.metadata.batch_id).record is not None
    if limit == 2:
        assert any(
            not Path(item.generation.midi_path).exists() for item in result.items
        )


def test_generate_variations_persists_ordered_children_and_one_manifest(
    monkeypatch, tmp_path, sample_loop
):
    captured = {}
    events = []

    def fake_generate_variations(**kwargs):
        captured.update(kwargs)
        return provider_result((sample_loop, sample_loop))

    monkeypatch.setattr(
        engine_module.routing, "generate_variations", fake_generate_variations
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations",
            prompt_override="shared override",
            request_timeout=3.0,
        )
    )

    result = engine.generate_variations(request(), progress_callback=events.append)

    assert result.status == "complete"
    assert [item.index for item in result.items] == [0, 1]
    assert all(item.generation.cost is None for item in result.items)
    assert captured["provider"] == "OpenAI"
    assert captured["count"] == 2
    assert captured["prompt"] == (
        "Key: C Major\n"
        "Scale notes: C, D, E, F, G, A, B\n"
        "Chords: I = C major, ii = D minor, iii = E minor, IV = F major, "
        "V = G major, vi = A minor, vii = B dim\n\n"
        "warm keys."
    )
    assert captured["system_prompt"] == "shared override"
    assert captured["request_timeout"] == 3.0
    assert result.metadata.prompt_version == "override"
    assert result.metadata.cost == 0.5
    assert result.metadata.usage is not None
    assert result.metadata.usage.total_tokens == 30
    assert [event.status for event in events] == [
        "started",
        "persisting",
        "complete",
        "persisting",
        "complete",
        "complete",
    ]
    assert all(event.batch_id == result.metadata.batch_id for event in events)
    assert [event.variation_index for event in events] == [None, 0, 0, 1, 1, None]

    generation_dirs = sorted((tmp_path / "generations").glob("gen_*"))
    assert len(generation_dirs) == 2
    assert all(
        not (directory / "messages.json").exists() for directory in generation_dirs
    )
    assert len(list((tmp_path / "generations" / "variations").glob("*.json"))) == 1

    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record is not None
    assert list(record.manifest.messages) == result.metadata.messages
    assert record.manifest.generation_ids == tuple(
        item.generation.id for item in result.items
    )


@pytest.mark.parametrize(
    ("config_override", "request_override", "expected_prompt", "expected_version"),
    [
        ("config prompt", "request prompt", "request prompt", "override"),
        (None, None, "packaged", "variation_gen_v3"),
    ],
    ids=["request-overrides-config", "packaged-default"],
)
def test_variation_prompt_selection_and_recorded_version(
    monkeypatch,
    tmp_path,
    sample_loop,
    config_override,
    request_override,
    expected_prompt,
    expected_version,
):
    captured = {}
    monkeypatch.setattr(engine_module.music, "get_variation_prompt", lambda: "packaged")
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: (
            captured.update(kwargs) or provider_result((sample_loop, sample_loop))
        ),
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations", prompt_override=config_override
        )
    )
    result = engine.generate_variations(request(prompt_override=request_override))
    assert captured["system_prompt"] == expected_prompt
    assert result.metadata.prompt_version == expected_version


def test_missing_variation_prompt_reports_failed_batch(monkeypatch, tmp_path):
    prompt = Mock(side_effect=FileNotFoundError("missing variation prompt"))
    provider = Mock()
    monkeypatch.setattr(engine_module.music, "get_variation_prompt", prompt)
    monkeypatch.setattr(engine_module.routing, "generate_variations", provider)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )
    events = []

    with pytest.raises(FileNotFoundError, match="missing variation prompt"):
        engine.generate_variations(request(), progress_callback=events.append)

    provider.assert_not_called()
    assert [event.status for event in events] == ["started", "failed"]
    assert events[0].batch_id == events[1].batch_id


def test_empty_response_returns_failure_without_artifacts_or_manifest(
    monkeypatch, tmp_path, sample_loop
):
    events = []
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 0)
    result = engine.generate_variations(request(), progress_callback=events.append)
    assert result.status == "failed"
    assert [diagnostic.code for diagnostic in result.diagnostics] == ["wrong_count"]
    assert result.items == ()
    assert [event.status for event in events] == ["started", "failed"]
    assert not (tmp_path / "generations").exists()


@pytest.mark.parametrize(
    ("received", "status", "message"),
    [
        (3, "partial", "Provider returned 3 variations; expected 4."),
        (
            5,
            "complete",
            "Provider returned 5 variations; expected 4. Kept the first 4.",
        ),
    ],
)
def test_wrong_count_saves_returned_variations_up_to_requested_count(
    monkeypatch, tmp_path, loop_factory, note_factory, received, status, message
):
    loops = [
        loop_factory(bars=[[note_factory(octave=octave)], [], [], []])
        for octave in range(1, received + 1)
    ]
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result(loops),
    )
    engine = LoopGenerationEngine(EngineConfig(artifact_root=tmp_path / "generations"))
    events = []

    result = engine.generate_variations(
        request(count=4), progress_callback=events.append
    )

    kept = min(received, 4)
    assert result.status == status
    assert [item.index for item in result.items] == list(range(kept))
    assert [item.loop for item in result.items] == loops[:kept]
    assert result.failures == ()
    assert [(d.code, d.message) for d in result.diagnostics] == [
        ("wrong_count", message)
    ]
    assert events[-1].status == status
    assert events[-2].message == f"Completed variation {kept} of {kept}."

    assert len(engine.store.load_history()) == kept
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record is not None
    manifest = record.manifest
    assert (manifest.requested_count, manifest.received_count) == (4, received)
    assert manifest.messages == ({"role": "user", "content": "shared"},)
    assert manifest.usage is not None
    assert manifest.usage.total_tokens == 30
    assert manifest.cost == 0.5
    saved_ids = tuple(item.generation.id for item in result.items)
    assert manifest.generation_ids == saved_ids
    assert record.save_outcomes == dict.fromkeys(saved_ids, "saved")


def test_short_batch_reports_missing_unconverted_and_unsaved_variations(
    monkeypatch, tmp_path, sample_loop
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)
    monkeypatch.setattr(
        engine_module,
        "loop_to_midi",
        fail_calls(engine_module.loop_to_midi, {1}, ValueError("bad loop")),
    )
    # The unconverted loop never reaches finalization, so this is the second loop.
    monkeypatch.setattr(
        engine.store,
        "finalize_generation",
        fail_calls(engine.store.finalize_generation, {1}, OSError("disk full")),
    )
    events = []

    result = engine.generate_variations(
        request(count=4), progress_callback=events.append
    )

    assert result.status == "partial"
    assert [item.index for item in result.items] == [2]
    assert [(f.index, f.code, f.message) for f in result.failures] == [
        (0, "midi_failed", "ValueError: bad loop"),
        (1, "save_failed", "OSError: disk full"),
    ]
    assert [(d.code, d.message) for d in result.diagnostics] == [
        ("wrong_count", "Provider returned 3 variations; expected 4."),
        ("midi_failed", "1 of 3 variations could not be converted to MIDI."),
        ("save_failed", "1 of 3 variations could not be saved."),
    ]
    assert events[-1].status == "partial"
    assert all(d.message in events[-1].message for d in result.diagnostics)


def test_collection_validation_error_creates_no_artifacts(monkeypatch, tmp_path):
    events = []

    def fail_validation(**kwargs):
        raise ValidationError.from_exception_data("VariationCollection", [])

    monkeypatch.setattr(engine_module.routing, "generate_variations", fail_validation)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )
    with pytest.raises(ValidationError):
        engine.generate_variations(request(), progress_callback=events.append)
    assert [event.status for event in events] == ["started", "failed"]
    assert not (tmp_path / "generations").exists()


@pytest.fixture
def ordered_generation_ids(monkeypatch):
    # Audio commits also draw IDs for their timestamped MP3 filenames.
    generate_id = storage._generate_id
    generation_ids = iter(("first", "second"))
    monkeypatch.setattr(
        storage, "_generate_id", lambda: next(generation_ids, None) or generate_id()
    )


@pytest.mark.usefixtures("ordered_generation_ids")
@pytest.mark.parametrize("failure", ["render", "commit"])
def test_variation_audio_failure_warns_only_affected_item(
    monkeypatch, tmp_path, sample_loop, failure
):
    def render(midi_path, output_path, soundfont_name):
        if "gen_first" in midi_path:
            if failure == "render":
                raise engine_module.AudioRenderingError("FluidSynth is unavailable")
            Path(output_path).touch()  # Commit must reject an empty MP3.
        else:
            Path(output_path).write_bytes(b"audio")
        return output_path

    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop, sample_loop)),
    )
    monkeypatch.setattr(
        engine_module.playback, "resolve_soundfont", lambda name: "custom.sf2"
    )
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", render)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )

    result = engine.generate_variations(request(render_audio=True))

    assert result.status == "complete"
    first, second = result.items
    (warning,) = first.warnings
    assert warning.startswith("Audio rendering was skipped or failed.")
    assert ("FluidSynth is unavailable" if failure == "render" else "empty") in warning
    assert first.generation.audio_path is None
    assert first.generation.soundfont is None
    assert second.warnings == ()
    assert second.generation.audio_path is not None
    assert Path(second.generation.audio_path).read_bytes() == b"audio"
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record is not None
    assert [g.audio_status for g in record.generations] == ["not_rendered", "present"]
    assert all(Path(g.midi_path).is_file() for g in record.generations)


def test_variation_audio_renders_with_config_default_soundfont(
    monkeypatch, tmp_path, sample_loop
):
    rendered = []

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        Path(output_path).write_bytes(b"audio")
        rendered.append(soundfont_name)
        return output_path

    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop, sample_loop)),
    )
    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        lambda name: str(tmp_path / "soundfonts" / name),
    )
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations",
            default_soundfont_path="house.sf2",
        )
    )

    result = engine.generate_variations(request(render_audio=True))

    assert result.status == "complete"
    assert rendered == [str(tmp_path / "soundfonts" / "house.sf2")] * 2
    for item in result.items:
        assert item.warnings == ()
        assert item.generation.audio_path is not None
        assert Path(item.generation.audio_path).read_bytes() == b"audio"
        assert item.generation.soundfont == "house.sf2"


@pytest.mark.usefixtures("ordered_generation_ids")
def test_variation_history_precedes_parallel_renders_in_provider_order(
    monkeypatch, tmp_path, sample_loop
):
    second_rendered = threading.Event()
    events = []

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        (record,) = engine.store.list_variation_history().records
        assert [g.id for g in record.generations] == ["first", "second"]
        assert all(Path(g.midi_path).is_file() for g in record.generations)
        # The first variation finishes rendering only after the second, so a
        # sequential engine would time out here and record an audio warning.
        if "gen_first" in midi_path and not second_rendered.wait(timeout=5):
            raise engine_module.AudioRenderingError("renders did not overlap")
        Path(output_path).write_bytes(b"audio")
        if "gen_second" in midi_path:
            second_rendered.set()
        return output_path

    monkeypatch.setattr(engine_module.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop, sample_loop)),
    )
    monkeypatch.setattr(
        engine_module.playback, "resolve_soundfont", lambda name: "piano.sf2"
    )
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )

    result = engine.generate_variations(
        request(render_audio=True), progress_callback=events.append
    )

    assert result.status == "complete"
    assert [item.generation.id for item in result.items] == ["first", "second"]
    assert [item.warnings for item in result.items] == [(), ()]
    for item in result.items:
        assert item.generation.audio_path is not None
        assert Path(item.generation.audio_path).read_bytes() == b"audio"
    assert [(event.variation_index, event.status) for event in events] == [
        (None, "started"),
        (0, "persisting"),
        (0, "complete"),
        (1, "persisting"),
        (1, "complete"),
        (None, "complete"),
    ]
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record is not None
    assert record.manifest.generation_ids == ("first", "second")


@pytest.mark.parametrize(
    ("count", "cpus", "expected"),
    [(8, 8, 4), (4, None, 1)],
)
def test_variation_audio_worker_count_is_capped(
    monkeypatch, tmp_path, sample_loop, count, cpus, expected
):
    workers = []
    real_executor = engine_module.ThreadPoolExecutor

    def recording_executor(*, max_workers, **kwargs):
        workers.append(max_workers)
        return real_executor(max_workers=max_workers, **kwargs)

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        Path(output_path).write_bytes(b"audio")
        return output_path

    monkeypatch.setattr(engine_module.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(engine_module, "ThreadPoolExecutor", recording_executor)
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop,) * count),
    )
    monkeypatch.setattr(
        engine_module.playback, "resolve_soundfont", lambda name: "piano.sf2"
    )
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )

    engine.generate_variations(request(count=count, render_audio=True))

    assert workers == [expected]


@pytest.mark.parametrize(("failed_start", "rendered_count"), [(1, 0), (2, 2)])
def test_worker_start_failure_preserves_saved_variations(
    monkeypatch, tmp_path, sample_loop, failed_start, rendered_count
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)
    worker_start_failed = threading.Event()
    start_count = 0
    real_start = threading.Thread.start

    def start(thread):
        nonlocal start_count
        if thread.name.startswith("conductor-audio"):
            start_count += 1
            if start_count == failed_start:
                worker_start_failed.set()
                raise RuntimeError("can't start new thread")
        return real_start(thread)

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        # Keep the first worker busy until the second tries to start.
        assert worker_start_failed.wait(timeout=5)
        Path(output_path).write_bytes(b"audio")
        return output_path

    monkeypatch.setattr(engine_module.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(
        engine_module.playback, "resolve_soundfont", lambda name: "piano.sf2"
    )
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    events = []

    result = engine.generate_variations(
        request(count=3, render_audio=True), progress_callback=events.append
    )

    assert start_count == failed_start
    assert result.status == events[-1].status == "complete"
    assert result.failures == ()
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record is not None
    assert [item.generation.id for item in result.items] == list(
        record.manifest.generation_ids
    )
    assert len(result.items) == 3
    for index, item in enumerate(result.items):
        assert Path(item.generation.midi_path).is_file()
        if index < rendered_count:
            assert item.generation.audio_path is not None
            assert Path(item.generation.audio_path).read_bytes() == b"audio"
            assert item.warnings == ()
        else:
            assert item.generation.audio_path is None
            assert item.warnings == (
                "Audio rendering was skipped or failed. can't start new thread",
            )


def test_executor_creation_failure_preserves_saved_variations(
    monkeypatch, tmp_path, sample_loop
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    monkeypatch.setattr(
        engine_module,
        "ThreadPoolExecutor",
        Mock(side_effect=RuntimeError("can't create audio executor")),
    )

    result = engine.generate_variations(request(render_audio=True))

    assert result.status == "complete"
    assert len(result.items) == 2
    for item in result.items:
        assert Path(item.generation.midi_path).is_file()
        assert item.generation.audio_path is None
        assert item.warnings == (
            "Audio rendering was skipped or failed. can't create audio executor",
        )


def test_unexpected_audio_task_error_propagates(monkeypatch, tmp_path, sample_loop):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    monkeypatch.setattr(
        engine,
        "_render_optional_audio",
        Mock(side_effect=RuntimeError("unexpected audio task error")),
    )

    with pytest.raises(RuntimeError, match="unexpected audio task error"):
        engine.generate_variations(request(render_audio=True))


def variation_engine(monkeypatch, tmp_path, loop, count):
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((loop,) * count),
    )
    return LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )


def fail_calls(function, failing, error):
    """Wrap a function so the given one-based calls raise instead of running."""
    calls = 0

    def wrapper(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls in failing:
            raise error
        return function(*args, **kwargs)

    return wrapper


@pytest.mark.parametrize(
    ("step", "code"),
    [("convert", "midi_failed"), ("write", "save_failed"), ("finalize", "save_failed")],
)
def test_one_unsaved_variation_returns_partial_batch_with_shared_history(
    monkeypatch, tmp_path, sample_loop, step, code
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)
    error = OSError("file locked")
    if step == "write":
        monkeypatch.setattr(
            engine_module.MidiFile,
            "save",
            fail_calls(engine_module.MidiFile.save, {2}, error),
        )
    elif step == "convert":
        monkeypatch.setattr(
            engine_module,
            "loop_to_midi",
            fail_calls(engine_module.loop_to_midi, {2}, error),
        )
    else:
        monkeypatch.setattr(
            engine.store,
            "finalize_generation",
            fail_calls(engine.store.finalize_generation, {2}, error),
        )
    render = Mock(side_effect=RuntimeError("no renderer"))
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", render)
    events = []

    result = engine.generate_variations(
        request(count=3, render_audio=True), progress_callback=events.append
    )

    assert result.status == "partial"
    assert [item.index for item in result.items] == [0, 2]
    (failure,) = result.failures
    assert (failure.index, failure.loop) == (1, sample_loop)
    assert failure.message == "OSError: file locked"
    assert failure.code == code
    assert [diagnostic.code for diagnostic in result.diagnostics] == [code]
    assert render.call_count == 2
    assert [(event.variation_index, event.status) for event in events] == [
        (None, "started"),
        (0, "persisting"),
        (0, "complete"),
        (1, "persisting"),
        (1, "failed"),
        (2, "persisting"),
        (2, "complete"),
        (None, "partial"),
    ]

    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record.manifest.messages == ({"role": "user", "content": "shared"},)
    assert record.manifest.usage.total_tokens == 30
    assert record.manifest.cost == 0.5
    saved_ids = [item.generation.id for item in result.items]
    assert [generation.id for generation in record.generations] == saved_ids
    assert record.missing_generation_ids == (record.manifest.generation_ids[1],)
    assert all(generation.cost is None for generation in record.generations)
    first, failed, last = record.manifest.generation_ids
    assert record.save_outcomes == {first: "saved", failed: "failed", last: "saved"}

    assert engine.store.delete_generation(first)
    history = engine.store.get_variation_history(result.metadata.batch_id)
    assert history.record.save_outcomes == record.save_outcomes
    assert history.record.missing_generation_ids == (first, failed)
    assert [(d.code, d.generation_id) for d in history.diagnostics] == [
        ("generation_missing", first),
        ("generation_missing", failed),
    ]


def test_deleting_batch_during_save_keeps_history_deleted(
    monkeypatch, tmp_path, sample_loop
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)

    def delete_after_first(event):
        if event.status == "complete" and event.variation_index == 0:
            engine.store.delete_variation_history(event.batch_id)

    result = engine.generate_variations(
        request(count=3), progress_callback=delete_after_first
    )

    assert len(result.items) == 3
    history = engine.store.get_variation_history(result.metadata.batch_id)
    assert history.diagnostics[0].code == "manifest_missing"


def test_brief_read_lock_does_not_lose_final_outcome(
    monkeypatch, tmp_path, sample_loop
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    replace = os.replace
    replace_manifest = fail_calls(replace, {2}, PermissionError("reader active"))

    def replace_file(source, destination):
        if Path(destination).parent.name == "variations":
            return replace_manifest(source, destination)
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", replace_file)
    result = engine.generate_variations(request(count=2))
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record.save_outcomes == {
        item.generation.id: "saved" for item in result.items
    }


@pytest.mark.parametrize("failed_write", [2, 3])
def test_manifest_write_failure_preserves_results_and_recovers_on_next_write(
    monkeypatch, tmp_path, sample_loop, caplog, failed_write
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)
    monkeypatch.setattr(
        engine.store,
        "finalize_generation",
        fail_calls(engine.store.finalize_generation, {2}, OSError("save failed")),
    )
    replace = os.replace
    previous = []

    def replace_manifest(source, destination):
        path = Path(destination)
        if path.parent.name == "variations" and path.match("batch_*.json"):
            previous.append(json.loads(path.read_text(encoding="utf-8")))
            if len(previous) == failed_write:
                raise OSError("manifest locked")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", replace_manifest)
    result = engine.generate_variations(request(count=3))

    assert result.status == "partial"
    assert [item.index for item in result.items] == [0, 2]
    assert [failure.index for failure in result.failures] == [1]
    assert any(
        log.levelname == "WARNING" and "manifest locked" in log.getMessage()
        for log in caplog.records
    )
    assert len(previous) == 3
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    first, failed, last = record.manifest.generation_ids
    assert record.save_outcomes == {
        first: "saved",
        failed: "failed",
        last: "unknown" if failed_write == 3 else "saved",
    }
    assert [g.id for g in record.generations] == [first, last]
    initial = previous[0]
    initial.pop("save_outcomes", None)
    assert record.manifest.model_dump(mode="json", exclude={"save_outcomes"}) == initial


def test_no_saved_variation_returns_failed_batch_with_unsaved_loops(
    monkeypatch, tmp_path, sample_loop
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    monkeypatch.setattr(
        engine.store, "finalize_generation", Mock(side_effect=OSError("disk full"))
    )

    result = engine.generate_variations(request(render_audio=True))

    assert (result.status, result.items) == ("failed", ())
    assert [failure.loop for failure in result.failures] == [sample_loop] * 2
    assert list((tmp_path / "generations").glob("gen_*")) == []
    record = engine.store.get_variation_history(result.metadata.batch_id).record
    assert record.manifest.cost == 0.5


@pytest.mark.parametrize(
    ("operation", "failing"),
    [("create_generation_workspace", 2), ("save_variation_history", 1)],
)
def test_batch_setup_failure_returns_unsaved_loops_and_writes_nothing(
    monkeypatch, tmp_path, sample_loop, operation, failing
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    monkeypatch.setattr(
        engine.store,
        operation,
        fail_calls(getattr(engine.store, operation), {failing}, OSError("disk full")),
    )
    events = []

    result = engine.generate_variations(
        request(render_audio=True), progress_callback=events.append
    )

    assert (result.status, result.items) == ("failed", ())
    assert [failure.loop for failure in result.failures] == [sample_loop] * 2
    assert all("disk full" in failure.message for failure in result.failures)
    assert result.metadata.messages == [{"role": "user", "content": "shared"}]
    assert result.metadata.usage.total_tokens == 30
    assert result.metadata.cost == 0.5
    assert list((tmp_path / "generations").glob("gen_*")) == []
    assert engine.store.list_variation_history().records == ()
    assert [event.status for event in events] == ["started", "failed"]


@pytest.mark.parametrize(
    ("prefix", "attempts", "receipt_saved"),
    [(".variation-", 1, False), (".metadata-", 2, True)],
)
def test_denied_write_returns_unsaved_loops_without_retrying(
    monkeypatch, tmp_path, sample_loop, prefix, attempts, receipt_saved
):
    denied = []
    real_open = storage.os.open

    def deny(path, *args, **kwargs):
        if not Path(path).name.startswith(prefix):
            return real_open(path, *args, **kwargs)
        denied.append(path)
        # Windows tempfile retries a denial almost without limit; fail instead.
        if len(denied) > attempts:
            pytest.fail("a denied write must not be retried")
        raise PermissionError("access denied")

    monkeypatch.setattr(storage.os, "open", deny)
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop, sample_loop)),
    )
    engine = LoopGenerationEngine(EngineConfig(artifact_root=tmp_path))

    result = engine.generate_variations(request())

    assert len(denied) == attempts
    assert result.status == "failed"
    assert [failure.loop for failure in result.failures] == [sample_loop] * 2
    assert all("access denied" in failure.message for failure in result.failures)
    lookup = engine.store.get_variation_history(result.metadata.batch_id)
    assert (lookup.record is not None) is receipt_saved


def test_cleanup_failure_does_not_hide_partial_batch(
    monkeypatch, tmp_path, sample_loop, caplog
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 2)
    monkeypatch.setattr(
        engine.store,
        "finalize_generation",
        fail_calls(engine.store.finalize_generation, {2}, OSError("file locked")),
    )
    monkeypatch.setattr(
        engine.store,
        "cleanup_generation_workspace",
        Mock(side_effect=PermissionError("still locked")),
    )

    result = engine.generate_variations(request())

    assert result.status == "partial"
    assert "Failed to remove unsaved generation" in caplog.text


@pytest.mark.parametrize("failing_saves", [set(), {2}])
def test_raising_progress_callback_does_not_change_batch_outcome(
    monkeypatch, tmp_path, sample_loop, caplog, failing_saves
):
    engine = variation_engine(monkeypatch, tmp_path, sample_loop, 3)
    monkeypatch.setattr(
        engine.store,
        "finalize_generation",
        fail_calls(
            engine.store.finalize_generation, failing_saves, OSError("file locked")
        ),
    )
    callback = Mock(side_effect=RuntimeError("window closed"))

    result = engine.generate_variations(request(count=3), progress_callback=callback)

    assert result.status == ("partial" if failing_saves else "complete")
    assert len(result.items) == 3 - len(failing_saves)
    assert callback.call_count == 8
    assert "window closed" in caplog.text
