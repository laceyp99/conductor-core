import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from conductor_core import (
    AudioRenderingError,
    AudioUpdateInProgressError,
    EngineConfig,
    GenerationFailure,
    GenerationRequest,
    GenerationResult,
    LoopGenerationEngine,
    ProviderCredentials,
    VariationGenerationRequest,
)
from conductor_core import engine as engine_module
from conductor_core.midi import midi_to_loop
from conductor_core.provider_types import ProviderMessage
from conductor_core.routing import LoopProviderResult, VariationProviderResult


def generate_saved(engine, request, **kwargs) -> GenerationResult:
    result = engine.generate(request, **kwargs)
    assert result.status == "complete"
    return result


@pytest.mark.parametrize("variations", [False, True])
def test_retrigger_export_preserves_original_loop_in_message_history(
    monkeypatch, tmp_path, loop_factory, note_factory, variations
):
    loop = loop_factory(
        bars=[
            [
                note_factory(velocity=80, start_beat=1, duration=8),
                note_factory(velocity=100, start_beat=3, duration=2),
            ],
            [],
            [],
            [],
        ]
    )
    original = loop.model_dump(mode="json")
    content = {"variations": [original, original]} if variations else original
    messages: list[ProviderMessage] = [
        {"role": "assistant", "content": json.dumps(content)}
    ]
    if variations:
        provider = VariationProviderResult(
            variations=(loop, loop),
            provider="OpenAI",
            messages=messages,
            usage=None,
            cost=0.25,
        )
        method = "generate_variations"
    else:
        provider = LoopProviderResult(
            loop=loop, messages=messages, cost=0.25, provider="OpenAI"
        )
        method = "generate_midi"
    monkeypatch.setattr(engine_module.routing, method, lambda **kwargs: provider)
    root = tmp_path / "generations"
    engine = LoopGenerationEngine(EngineConfig(artifact_root=root))
    request_values = ("C", "Major", "repeated keys", "gpt-4o-mini")
    if variations:
        batch = engine.generate_variations(
            VariationGenerationRequest(*request_values, provider="OpenAI", count=2)
        )
        assert batch.status == "complete"
        history_path = root / "variations" / f"batch_{batch.metadata.batch_id}.json"
        saved_messages = json.loads(history_path.read_text(encoding="utf-8"))[
            "messages"
        ]
        results = batch.items
    else:
        result = generate_saved(
            engine, GenerationRequest(*request_values, provider="OpenAI")
        )
        history_path = Path(result.midi_path).with_name("messages.json")
        saved_messages = json.loads(history_path.read_text(encoding="utf-8"))
        results = [result]

    assert saved_messages == messages
    assert json.loads(saved_messages[0]["content"]) == content
    assert loop.model_dump(mode="json") == original
    for item in results:
        assert item.loop.model_dump(mode="json") == original
        assert len(item.warnings) == 1
        assert "Shortened 1" in item.warnings[0]
        path = (
            item.midi_path
            if isinstance(item, GenerationResult)
            else item.generation.midi_path
        )
        imported = midi_to_loop(path)
        assert [
            (note.velocity, note.time.start_beat, note.time.duration)
            for note in imported.Bar_1.notes
        ] == [(80, 1, 2), (100, 3, 2)]


def test_engine_generates_persisted_artifacts_with_mocked_provider(
    monkeypatch,
    tmp_path,
    sample_loop,
):
    captured = {}
    progress_events = []

    def fake_generate_midi(**kwargs):
        captured.update(kwargs)
        return LoopProviderResult(
            loop=sample_loop,
            messages=[{"role": "user", "content": "prompt"}],
            cost=0.25,
            provider="OpenAI",
        )

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        (saved,) = engine.store.load_history()
        assert saved.midi_path == midi_path
        assert Path(midi_path).is_file()
        assert saved.audio_status == "not_rendered"
        assert saved.messages_path is not None
        assert json.loads(Path(saved.messages_path).read_text(encoding="utf-8")) == [
            {"role": "user", "content": "prompt"}
        ]
        Path(output_path).write_bytes(b"audio")
        captured["audio"] = {
            "midi_path": midi_path,
            "output_path": output_path,
            "soundfont_name": soundfont_name,
        }
        return output_path

    soundfont_path = tmp_path / "custom.sf2"
    monkeypatch.setattr(engine_module.routing, "generate_midi", fake_generate_midi)
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        lambda soundfont_name: str(soundfont_path),
    )
    monkeypatch.setattr(
        engine_module.music, "get_loop_prompt", lambda: "default prompt"
    )

    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations",
            provider_credentials=ProviderCredentials(openai_api_key="openai-key"),
            prompt_override="config prompt",
            request_timeout=2.5,
        )
    )
    result = generate_saved(
        engine,
        GenerationRequest(
            key="C",
            scale="Major",
            description="warm rhodes loop",
            provider="OpenAI",
            model="gpt-4o-mini",
            temperature=0.3,
            use_thinking=False,
            effort="medium",
            render_audio=True,
            soundfont_path="custom.sf2",
        ),
        progress_callback=progress_events.append,
    )

    generation_dir = tmp_path / "generations" / f"gen_{result.generation_id}"
    metadata_json = json.loads(
        (generation_dir / "metadata.json").read_text(encoding="utf-8")
    )
    loaded_metadata = engine.store.get_generation(result.generation_id)

    assert result.midi_path == str(generation_dir / "loop.mid")
    assert loaded_metadata is not None
    assert result.audio_path is not None
    assert result.audio_path == loaded_metadata.audio_path
    assert Path(result.audio_path).parent == generation_dir
    assert result.metadata.audio_status == "present"
    assert result.metadata.soundfont == "custom.sf2"
    assert result.metadata.use_thinking is False
    assert result.metadata.effort == "medium"
    assert metadata_json["use_thinking"] is False
    assert metadata_json["effort"] == "medium"
    assert loaded_metadata.use_thinking is False
    assert loaded_metadata.effort == "medium"
    assert Path(result.midi_path).exists()
    assert Path(result.audio_path).read_bytes() == b"audio"
    assert json.loads(
        (generation_dir / "messages.json").read_text(encoding="utf-8")
    ) == [{"role": "user", "content": "prompt"}]
    assert captured["provider"] == "OpenAI"
    assert captured["model_choice"] == "gpt-4o-mini"
    assert captured["prompt"] == (
        "Key: C Major\n"
        "Scale notes: C, D, E, F, G, A, B\n"
        "Chords: I = C major, ii = D minor, iii = E minor, IV = F major, "
        "V = G major, vi = A minor, vii = B dim\n\n"
        "warm rhodes loop."
    )
    assert captured["provider_credentials"].openai_api_key == "openai-key"
    assert captured["request_timeout"] == 2.5
    assert captured["system_prompt"] == "config prompt"
    assert captured["use_thinking"] is False
    assert captured["effort"] == "medium"
    assert "_return_provider" not in captured
    assert captured["audio"]["soundfont_name"] == str(soundfont_path)
    assert [event.stage for event in progress_events] == [
        "provider_call",
        "midi",
        "audio",
    ]


def test_engine_retains_current_generation_when_prior_timestamp_is_in_future(
    monkeypatch, tmp_path, sample_loop
):
    monkeypatch.setattr(
        engine_module.routing,
        "generate_midi",
        lambda **kwargs: LoopProviderResult(
            loop=sample_loop,
            messages=[{"role": "user", "content": "prompt"}],
            cost=0.25,
            provider="OpenAI",
        ),
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations", max_generations=1
        )
    )
    request = GenerationRequest(
        key="C",
        scale="Major",
        description="warm rhodes loop",
        provider="OpenAI",
        model="gpt-4o-mini",
        render_audio=False,
    )
    prior = generate_saved(engine, request)
    prior_directory = Path(prior.midi_path).parent
    prior_metadata_path = prior_directory / "metadata.json"
    prior_metadata = json.loads(prior_metadata_path.read_text(encoding="utf-8"))
    prior_metadata["timestamp"] = "2099-01-01T00:00:00"
    prior_metadata_path.write_text(json.dumps(prior_metadata), encoding="utf-8")

    current = generate_saved(engine, request)

    assert current.generation_id != prior.generation_id
    assert Path(current.midi_path).is_file()
    assert current.metadata.messages_path is not None
    assert Path(current.metadata.messages_path).is_file()
    assert (Path(current.midi_path).parent / "metadata.json").is_file()
    assert engine.store.get_generation(current.generation_id) == current.metadata
    assert not prior_directory.exists()


# A folder that cannot be checked is skipped, so retention still prunes the others.
# A root that cannot be listed skips retention, so nothing is pruned.
@pytest.mark.parametrize(
    ("failing_call", "readable_kept"), [("lstat", False), ("listdir", True)]
)
def test_engine_returns_saved_generation_when_retention_cannot_read(
    monkeypatch, tmp_path, sample_loop, caplog, failing_call, readable_kept
):
    monkeypatch.setattr(
        engine_module.routing,
        "generate_midi",
        lambda **kwargs: LoopProviderResult(
            loop=sample_loop, messages=[], cost=0.25, provider="OpenAI"
        ),
    )
    root = tmp_path / "generations"
    request = GenerationRequest(
        key="C",
        scale="Major",
        description="warm rhodes loop",
        provider="OpenAI",
        model="gpt-4o-mini",
    )
    unlimited = LoopGenerationEngine(EngineConfig(artifact_root=root))
    unreadable_prior = generate_saved(unlimited, request)
    readable_prior = generate_saved(unlimited, request)
    unreadable = (
        Path(unreadable_prior.midi_path).parent if failing_call == "lstat" else root
    )
    real_call = getattr(os, failing_call)

    def deny_unreadable(path, *args, **kwargs):
        if path == str(unreadable):
            raise PermissionError(13, "Permission denied", path)
        return real_call(path, *args, **kwargs)

    engine = LoopGenerationEngine(EngineConfig(artifact_root=root, max_generations=1))
    monkeypatch.setattr(os, failing_call, deny_unreadable)
    result = generate_saved(engine, request)

    assert engine.store.get_generation(result.generation_id) == result.metadata
    assert Path(unreadable_prior.midi_path).is_file()
    assert Path(readable_prior.midi_path).is_file() == readable_kept
    assert unreadable.name in caplog.text


@pytest.fixture
def generate_audio(monkeypatch, tmp_path, sample_loop):
    monkeypatch.setattr(
        engine_module.routing,
        "generate_midi",
        lambda **kwargs: LoopProviderResult(
            loop=sample_loop, messages=[], cost=0.25, provider="OpenAI"
        ),
    )
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )

    def generate(*, render_audio=True, progress_callback=None, **request_options):
        return generate_saved(
            engine,
            GenerationRequest(
                key="C",
                scale="Major",
                description="warm rhodes loop",
                provider="OpenAI",
                model="gpt-4o-mini",
                render_audio=render_audio,
                **request_options,
            ),
            progress_callback=progress_callback,
        )

    return generate


@pytest.fixture
def render_engine(monkeypatch, tmp_path):
    def render(midi_path, output_path, soundfont_name):
        Path(output_path).write_text(soundfont_name, encoding="utf-8")
        return output_path

    monkeypatch.setattr(engine_module.playback, "resolve_soundfont", lambda name: name)
    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", render)
    return LoopGenerationEngine(
        EngineConfig(
            artifact_root=tmp_path / "generations",
            default_soundfont_path="house.sf2",
        )
    )


def test_render_saved_midi_then_use_current_default(generate_audio, render_engine):
    result = generate_audio(render_audio=False)
    first = render_engine.render_audio(result.generation_id, Path("custom.sf2"))
    assert first.audio_status == "present"
    assert first.soundfont == "custom.sf2"
    assert Path(first.audio_path).read_text(encoding="utf-8") == "custom.sf2"

    updated = render_engine.render_audio(result.generation_id)
    assert updated == render_engine.store.get_generation(result.generation_id)
    assert updated.midi_path == result.midi_path
    assert updated.soundfont == "house.sf2"
    assert Path(updated.audio_path).read_text(encoding="utf-8") == "house.sf2"
    assert result.metadata.audio_status == "not_rendered"


def test_raising_progress_callback_does_not_stop_generation(
    generate_audio, render_engine, caplog
):
    def broken(event):
        raise RuntimeError(f"broken at {event.stage}")

    result = generate_audio(soundfont_path="house.sf2", progress_callback=broken)

    assert Path(result.midi_path).is_file()
    assert result.audio_path is not None
    assert result.warnings == []
    for stage in ("provider_call", "midi", "audio"):
        assert f"broken at {stage}" in caplog.text


def test_render_missing_generation_wraps_lookup_error(render_engine):
    with pytest.raises(AudioRenderingError) as error:
        render_engine.render_audio("absent")
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_render_rejects_overlapping_request(monkeypatch, generate_audio, render_engine):
    result = generate_audio(render_audio=False)
    render = engine_module.playback.midi_to_mp3

    def overlap(*args, **kwargs):
        with pytest.raises(AudioRenderingError) as error:
            render_engine.render_audio(result.generation_id)
        assert isinstance(error.value.__cause__, AudioUpdateInProgressError)
        return render(*args, **kwargs)

    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", overlap)
    updated = render_engine.render_audio(result.generation_id)
    assert updated.audio_status == "present"


@pytest.mark.parametrize("prior_audio", [False, True])
def test_render_failure_preserves_history(
    monkeypatch, generate_audio, render_engine, prior_audio
):
    result = generate_audio(render_audio=prior_audio, soundfont_path="first.sf2")
    metadata = Path(result.midi_path).with_name("metadata.json")
    original = metadata.read_bytes()
    failure = OSError("encoder failed")

    def fail_render(midi_path, output_path, soundfont_name):
        Path(output_path).write_bytes(b"partial")
        raise failure

    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fail_render)
    with pytest.raises(AudioRenderingError, match="encoder failed") as error:
        render_engine.render_audio(result.generation_id)

    assert error.value.__cause__ is failure
    assert metadata.read_bytes() == original
    assert Path(result.midi_path).is_file()
    saved = render_engine.store.get_generation(result.generation_id)
    assert saved.audio_status == ("present" if prior_audio else "not_rendered")
    if prior_audio:
        assert Path(saved.audio_path).read_text(encoding="utf-8") == "first.sf2"
    else:
        assert saved.audio_path is None


def test_engine_records_resolved_default_soundfont(
    monkeypatch,
    tmp_path,
    generate_audio,
):
    captured = {}
    default_soundfont = tmp_path / "FM-Piano1-20190916.sf2"

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        Path(output_path).write_bytes(b"audio")
        captured["soundfont_name"] = soundfont_name
        return output_path

    def fake_resolve_soundfont(soundfont_name):
        captured["requested_soundfont"] = soundfont_name
        return str(default_soundfont) if soundfont_name is None else None

    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)
    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        fake_resolve_soundfont,
    )

    result = generate_audio()

    assert captured["requested_soundfont"] is None
    assert captured["soundfont_name"] == str(default_soundfont)
    assert result.metadata.soundfont == default_soundfont.name


class TextPathLike(os.PathLike):
    def __init__(self, value):
        self.value = value

    def __fspath__(self):
        return self.value


def test_engine_normalizes_text_pathlike_at_audio_boundary(
    monkeypatch,
    tmp_path,
    generate_audio,
):
    captured = {}
    soundfont_path = str(tmp_path / "custom.sf2")

    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        lambda soundfont_name: captured.setdefault("resolved", soundfont_name),
    )

    def fake_midi_to_mp3(midi_path, output_path, soundfont_name=None):
        Path(output_path).write_bytes(b"audio")
        captured["rendered"] = soundfont_name
        return output_path

    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", fake_midi_to_mp3)

    result = generate_audio(soundfont_path=TextPathLike(soundfont_path))

    assert captured == {"resolved": soundfont_path, "rendered": soundfont_path}
    assert result.audio_path is not None


@pytest.mark.parametrize(
    ("path_value", "warning_fragment"),
    [
        (
            b"custom.sf2",
            "soundfont_path must resolve to a text path, not bytes",
        ),
        (
            123,
            "expected TextPathLike.__fspath__() to return str or bytes, not int",
        ),
    ],
)
def test_engine_preserves_midi_when_pathlike_cannot_produce_text(
    monkeypatch,
    generate_audio,
    path_value,
    warning_fragment,
):
    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        lambda soundfont_name: pytest.fail("Invalid paths must not reach playback"),
    )

    result = generate_audio(soundfont_path=TextPathLike(path_value))

    assert warning_fragment in result.warnings[0]
    assert Path(result.midi_path).exists()
    assert result.audio_path is None
    assert result.metadata.soundfont is None


def test_engine_discards_partial_audio_when_renderer_reports_failure(
    monkeypatch,
    tmp_path,
    generate_audio,
):
    def failed_render(midi_path, output_path, soundfont_name=None):
        Path(output_path).write_bytes(b"partial")
        raise AudioRenderingError("FluidSynth exited without producing audio")

    monkeypatch.setattr(engine_module.playback, "midi_to_mp3", failed_render)
    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        lambda soundfont_name: str(tmp_path / "custom.sf2"),
    )

    result = generate_audio()

    generation_dir = tmp_path / "generations" / f"gen_{result.generation_id}"
    assert result.warnings == [
        "Audio rendering was skipped or failed. FluidSynth exited without producing audio"
    ]
    assert result.audio_path is None
    assert result.metadata.audio_path is None
    assert result.metadata.soundfont is None
    assert not list(generation_dir.rglob("*.mp3"))


def test_engine_preserves_midi_when_soundfont_resolution_raises(
    monkeypatch,
    generate_audio,
):
    def fail_resolution(soundfont_name):
        raise OSError("resource extraction failed")

    monkeypatch.setattr(
        engine_module.playback,
        "resolve_soundfont",
        fail_resolution,
    )
    monkeypatch.setattr(
        engine_module.playback,
        "midi_to_mp3",
        lambda *args, **kwargs: pytest.fail(
            "Rendering should not start without a SoundFont"
        ),
    )

    result = generate_audio()

    assert result.warnings == [
        "Audio rendering was skipped or failed. OSError: resource extraction failed"
    ]
    assert Path(result.midi_path).exists()
    assert result.audio_path is None
    assert result.metadata.soundfont is None


def test_engine_surfaces_warning_for_defensively_dropped_pitch(
    monkeypatch,
    tmp_path,
    sample_loop,
):
    invalid_note = sample_loop.Bar_1.notes[0].model_copy(update={"octave": 12})
    invalid_bar = sample_loop.Bar_1.model_copy(update={"notes": [invalid_note]})
    unvalidated_loop = sample_loop.model_copy(update={"Bar_1": invalid_bar})
    monkeypatch.setattr(
        engine_module.routing,
        "generate_midi",
        lambda **kwargs: LoopProviderResult(
            loop=unvalidated_loop, messages=[], cost=0.25, provider="OpenAI"
        ),
    )

    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(artifact_root=tmp_path / "generations")
    )
    result = generate_saved(
        engine,
        GenerationRequest(
            key="C",
            scale="Major",
            description="loop with a hallucinated pitch",
            provider="OpenAI",
            model="gpt-4o-mini",
        ),
    )

    assert result.warnings == [
        "Dropped out-of-range MIDI note C12 (156); valid range is 0-127 (bar 1, step 1)."
    ]


@pytest.mark.parametrize("max_generations", [None, 1])
def test_engine_config_passes_storage_limit_to_default_store(tmp_path, max_generations):
    engine = LoopGenerationEngine(
        EngineConfig.from_defaults(
            artifact_root=tmp_path / "generations",
            max_generations=max_generations,
        )
    )

    assert engine.store.max_generations == max_generations


def test_engine_configs_default_to_unlimited_retention(tmp_path):
    root = tmp_path / "generations"
    for config in (EngineConfig(artifact_root=root), EngineConfig.from_defaults(root)):
        assert LoopGenerationEngine(config).store.max_generations is None


@pytest.mark.parametrize("max_generations", [0, -1])
def test_engine_config_rejects_non_positive_storage_limit(max_generations):
    with pytest.raises(
        ValueError, match="max_generations must be None or a positive integer"
    ):
        EngineConfig.from_defaults(max_generations=max_generations)


@pytest.fixture
def paid_engine(monkeypatch, tmp_path, sample_loop):
    monkeypatch.setattr(
        engine_module.routing,
        "generate_midi",
        lambda **kwargs: LoopProviderResult(
            loop=sample_loop,
            messages=[{"role": "assistant", "content": "paid response"}],
            cost=0.25,
            provider="OpenAI",
        ),
    )
    return LoopGenerationEngine(EngineConfig(artifact_root=tmp_path / "generations"))


SAVE_REQUEST = GenerationRequest(
    "C", "Major", "paid loop", "gpt-4o-mini", provider="OpenAI"
)


def break_step(monkeypatch, engine, step, error):
    target, name = {
        "convert": (engine_module, "loop_to_midi"),
        "folder": (engine.store, "create_generation_workspace"),
        "midi file": (engine_module.MidiFile, "save"),
        "messages": (engine_module.json, "dump"),
        "finalize": (engine.store, "finalize_generation"),
    }[step]
    monkeypatch.setattr(target, name, Mock(side_effect=error))


@pytest.mark.parametrize(
    ("step", "code"),
    [
        ("convert", "midi_failed"),
        ("folder", "save_failed"),
        ("midi file", "save_failed"),
        ("messages", "save_failed"),
        ("finalize", "save_failed"),
    ],
)
def test_unsaved_generation_returns_paid_response(
    monkeypatch, tmp_path, paid_engine, sample_loop, step, code
):
    error = OSError("disk full")
    break_step(monkeypatch, paid_engine, step, error)

    result = paid_engine.generate(SAVE_REQUEST)

    assert result == GenerationFailure(
        code=code,
        error=error,
        loop=sample_loop,
        messages=[{"role": "assistant", "content": "paid response"}],
        cost=0.25,
    )
    assert result.status == "failed"
    assert paid_engine.store.load_history() == []
    assert list(tmp_path.glob("generations/gen_*")) == []


def test_cleanup_failure_does_not_hide_unsaved_generation(
    monkeypatch, paid_engine, caplog
):
    error = OSError("disk full")
    break_step(monkeypatch, paid_engine, "finalize", error)
    monkeypatch.setattr(
        paid_engine.store,
        "cleanup_generation_workspace",
        Mock(side_effect=PermissionError("folder locked")),
    )

    result = paid_engine.generate(SAVE_REQUEST)

    assert isinstance(result, GenerationFailure)
    assert result.error is error
    assert "folder locked" in caplog.text
    assert paid_engine.store.load_history() == []


def test_interrupted_save_still_raises_and_cleans_up(
    monkeypatch, tmp_path, paid_engine
):
    break_step(monkeypatch, paid_engine, "finalize", KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        paid_engine.generate(SAVE_REQUEST)

    assert list(tmp_path.glob("generations/gen_*")) == []
