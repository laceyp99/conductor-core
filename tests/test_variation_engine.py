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
        (None, None, "packaged", "variation_gen_v2"),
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


def test_wrong_count_returns_failure_without_artifacts_or_manifest(
    monkeypatch, tmp_path, sample_loop
):
    events = []
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop,)),
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )
    result = engine.generate_variations(request(), progress_callback=events.append)
    assert result.status == "failed"
    assert result.diagnostic is not None
    assert result.diagnostic.code == "wrong_count"
    assert result.items == ()
    assert [event.status for event in events] == ["started", "failed"]
    assert not (tmp_path / "generations").exists()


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


def test_finalize_failure_cleans_unfinished_variations_before_any_render(
    monkeypatch, tmp_path, sample_loop
):
    generation_ids = iter(("first", "second", "third"))
    monkeypatch.setattr(storage, "_generate_id", lambda: next(generation_ids))
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop,) * 3),
    )
    render = Mock()
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", render)
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )
    finalize = engine.store.finalize_generation
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        return finalize(*args, **kwargs)

    monkeypatch.setattr(engine.store, "finalize_generation", fail_second)

    with pytest.raises(OSError, match="disk full"):
        engine.generate_variations(request(count=3, render_audio=True))

    render.assert_not_called()
    generation_dirs = list((tmp_path / "generations").glob("gen_*"))
    assert [directory.name for directory in generation_dirs] == ["gen_first"]
    assert (generation_dirs[0] / "metadata.json").exists()
    assert not (tmp_path / "generations" / "variations").exists()


def test_midi_failure_finalizes_no_variation(monkeypatch, tmp_path, sample_loop):
    convert = engine_module.loop_to_midi
    calls = 0

    def fail_second(midi, loop):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("bad loop")
        return convert(midi, loop)

    monkeypatch.setattr(engine_module, "loop_to_midi", fail_second)
    monkeypatch.setattr(
        engine_module.routing,
        "generate_variations",
        lambda **kwargs: provider_result((sample_loop,) * 3),
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )

    with pytest.raises(ValueError, match="bad loop"):
        engine.generate_variations(request(count=3))

    assert list((tmp_path / "generations").glob("gen_*")) == []
    assert not (tmp_path / "generations" / "variations").exists()
