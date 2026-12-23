import importlib.util
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

from conductor_core import LoopGenerationEngine, ProgressEvent, VariationFailure
from conductor_core.models import Loop

SCRIPTS_ROOT = Path(__file__).parents[1] / "scripts"


def load_script(name):
    script_path = SCRIPTS_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"example_{name}", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    ["generate_midi", "generate_midi_efforts", "generate_variations"],
)
def test_importing_generation_example_never_starts_generation(name, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    unexpected_generation = Mock(
        side_effect=AssertionError(f"{name} generated on import")
    )
    monkeypatch.setattr(LoopGenerationEngine, "generate", unexpected_generation)
    monkeypatch.setattr(
        LoopGenerationEngine, "generate_variations", unexpected_generation
    )

    load_script(name)
    unexpected_generation.assert_not_called()


@pytest.fixture
def midi_result():
    return SimpleNamespace(
        generation_id="example-id",
        midi_path="loop.mid",
        audio_path=None,
        cost=None,
        warnings=(),
    )


@pytest.fixture
def batch_result():
    return SimpleNamespace(
        status="complete",
        metadata=SimpleNamespace(batch_id="batch-id", cost=None),
        diagnostic=None,
        items=(),
        failures=(),
    )


@pytest.fixture
def engine():
    return create_autospec(LoopGenerationEngine, instance=True)


def test_generate_midi_reports_progress_and_returns_result(engine, midi_result, capsys):
    script = load_script("generate_midi")
    engine.generate.return_value = midi_result
    assert script.main(engine=engine) is midi_result
    assert midi_result.midi_path in capsys.readouterr().out

    [call] = engine.generate.call_args_list
    [request] = call.args
    assert request.provider == "Google"
    assert request.model == script.MODEL
    assert request.description == script.DESCRIPTION
    assert request.effort == "low"
    assert not request.render_audio

    call.kwargs["progress_callback"](ProgressEvent("provider_call", "Request started"))
    assert "Request started" in capsys.readouterr().out


def test_generate_variations_reports_batch_and_progress(engine, batch_result, capsys):
    script = load_script("generate_variations")
    engine.generate_variations.return_value = batch_result
    assert script.main(engine=engine) is batch_result
    assert batch_result.metadata.batch_id in capsys.readouterr().out

    [call] = engine.generate_variations.call_args_list
    [request] = call.args
    assert request.count == 4
    assert (request.effort, request.use_thinking) == ("low", True)
    assert request.provider == "Google"
    assert request.model == script.MODEL
    assert not request.render_audio

    call.kwargs["progress_callback"](
        ProgressEvent(
            "variations", "Saving MIDI", variation_index=0, status="persisting"
        )
    )
    output = capsys.readouterr().out
    assert "variation=1" in output
    assert "persisting" in output


def test_generate_variations_prints_recoverable_unsaved_loop(
    engine, batch_result, capsys, sample_loop
):
    script = load_script("generate_variations")
    batch_result.failures = (
        VariationFailure(index=1, loop=sample_loop, message="OSError: disk full"),
    )
    engine.generate_variations.return_value = batch_result

    script.main(engine=engine)

    last_line = capsys.readouterr().out.splitlines()[-1]
    assert Loop.model_validate_json(last_line) == sample_loop


@pytest.mark.parametrize("name", ["generate_midi", "generate_variations"])
@pytest.mark.parametrize(
    ("effort", "audio_flag", "expected_effort", "thinking", "render_audio"),
    [("off", "false", None, False, False), ("none", "true", "none", True, True)],
)
def test_paid_example_cli_passes_request_options(
    name,
    effort,
    audio_flag,
    expected_effort,
    thinking,
    render_audio,
    engine,
    monkeypatch,
    midi_result,
    batch_result,
):
    script = SCRIPTS_ROOT / f"{name}.py"
    argv = [
        str(script),
        "gpt-6-sol",
        "--provider",
        "OpenAI",
        "--effort",
        effort,
        "--render-audio",
        audio_flag,
    ]
    generate = engine.generate
    generate.return_value = midi_result
    if name == "generate_variations":
        argv.extend(["--count", "3"])
        generate = engine.generate_variations
        generate.return_value = batch_result

    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    monkeypatch.setattr("conductor_core.LoopGenerationEngine", lambda config: engine)
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")

    generate.assert_called_once()
    [request] = generate.call_args.args
    assert request.provider == "OpenAI"
    assert request.model == "gpt-6-sol"
    assert (request.effort, request.use_thinking) == (expected_effort, thinking)
    assert request.render_audio is render_audio
    if name == "generate_variations":
        assert request.count == 3


@pytest.mark.parametrize(
    ("second_cost", "summary"),
    [
        (0.002, "Total estimated provider cost: $0.003000"),
        (None, "Known subtotal: $0.001000"),
    ],
)
def test_effort_sweep_reports_costs_once_per_level(
    monkeypatch, capsys, engine, midi_result, second_cost, summary
):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    model = {"effort_options": ["low", "high", "low"]}
    monkeypatch.setattr(
        script, "get_model_info", lambda: {"models": {"OpenAI": {"gpt-6-sol": model}}}
    )
    midi_result.cost = 0.001
    midi_result.audio_path = "low.mp3"
    engine.generate.side_effect = [
        midi_result,
        SimpleNamespace(
            midi_path="high.mid", audio_path="high.mp3", cost=second_cost, warnings=()
        ),
    ]
    script.main(
        [
            "gpt-6-sol",
            "--provider",
            "OpenAI",
            "--workers",
            "1",
            "--render-audio",
            "true",
        ],
        engine=engine,
    )
    assert engine.generate.call_count == 2
    output = capsys.readouterr().out
    assert "[low] Estimated provider cost: $0.001000" in output
    assert "[high] Audio: high.mp3" in output
    assert summary in output


@pytest.mark.parametrize("provider", ["OpenAI", "OpenRouter", "Anthropic", "Google"])
def test_effort_sweep_disables_sdk_retries(provider, monkeypatch, engine, midi_result):
    from conductor_core.providers import anthropic, google, openai, openrouter

    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    factory = Mock()
    if provider == "Google":
        pytest.importorskip("google.genai")
        monkeypatch.setattr(google.genai, "Client", factory)
        initialize = google.initialize_gemini_client
    elif provider == "Anthropic":
        pytest.importorskip("anthropic")
        monkeypatch.setattr(anthropic, "Anthropic", factory)
        initialize = anthropic.initialize_anthropic_client
    else:
        pytest.importorskip("openai")
        monkeypatch.setattr(openai, "OpenAI", factory)
        initialize = (
            openai.initialize_openai_client
            if provider == "OpenAI"
            else openrouter.initialize_openrouter_client
        )

    def generate(request):
        initialize(api_key="offline")
        return midi_result

    engine.generate.side_effect = generate
    model = next(
        name
        for name, info in script.get_model_info()["models"][provider].items()
        if info.get("effort_options")
    )
    script.main([model, "--provider", provider], engine=engine)
    assert factory.call_count > 0
    for call in factory.call_args_list:
        if provider == "Google":
            assert call.kwargs["http_options"].retry_options.attempts == 1
        else:
            assert call.kwargs["max_retries"] == 0


def test_effort_sweep_attempts_every_advertised_effort_after_failure(
    monkeypatch, capsys, engine, midi_result
):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    efforts = ["none", "low", "high"]
    metadata = {"models": {"OpenAI": {"gpt-6-sol": {"effort_options": efforts}}}}
    monkeypatch.setattr(script, "get_model_info", lambda: metadata)
    engine.generate.side_effect = [
        RuntimeError("provider failure"),
        midi_result,
        midi_result,
    ]

    with pytest.raises(SystemExit) as error:
        script.main(
            [
                "gpt-6-sol",
                "--provider",
                "OpenAI",
                "--workers",
                "1",
                "--render-audio",
                "true",
            ],
            engine=engine,
        )

    assert error.value.code == 1
    requests = [call.args[0] for call in engine.generate.call_args_list]
    assert sorted(request.effort for request in requests) == sorted(efforts)
    assert all(
        request.provider == "OpenAI"
        and request.model == "gpt-6-sol"
        and request.use_thinking
        and request.render_audio
        for request in requests
    )
    output = capsys.readouterr().out
    assert "provider failure" in output
    assert "Total estimated provider cost: unavailable" in output
    assert midi_result.midi_path in output


def test_midi_roundtrip_uses_sixteenth_note_integer_timing(
    tmp_path,
    sample_loop,
    midi_builder,
):
    script = load_script("midi_loop_roundtrip")
    input_path = midi_builder(sample_loop, filename="source.mid")
    output_path = tmp_path / "nested" / "roundtrip.mid"

    restored = script.roundtrip_midi(input_path, output_path)

    assert output_path.is_file()
    bars = [restored.Bar_1, restored.Bar_2, restored.Bar_3, restored.Bar_4]
    assert [bar.notes[0].pitch for bar in bars] == ["C", "E", "G", "B"]
    assert all(bar.notes[0].time.start_beat == 1 for bar in bars)
    assert all(bar.notes[0].time.duration == 16 for bar in bars)


def test_midi_roundtrip_refuses_to_overwrite_input(tmp_path):
    script = load_script("midi_loop_roundtrip")
    midi_path = tmp_path / "loop.mid"

    with pytest.raises(ValueError, match="must be different"):
        script.roundtrip_midi(midi_path, midi_path)


@pytest.mark.parametrize("audio_name", ["loop.mp3", "loop-20261219_153012_123456.mp3"])
def test_check_copied_history_reports_reconstructed_paths(tmp_path, capsys, audio_name):
    script = load_script("check_copied_history")
    root = tmp_path / "copied"
    generation_dir = root / "gen_fixed_id"
    generation_dir.mkdir(parents=True)
    (generation_dir / "loop.mid").write_bytes(b"midi")
    (generation_dir / audio_name).write_bytes(b"audio")
    (generation_dir / "messages.json").write_text("[]", encoding="utf-8")
    metadata = {
        "id": "fixed_id",
        "timestamp": datetime.now(UTC).isoformat(),
        "prompt": "prompt",
        "key": "C",
        "scale": "major",
        "model": "model",
        "provider": "OpenAI",
        "temperature": 0.0,
        "midi_path": "C:/old-root/gen_fixed_id/loop.mid",
        "audio_path": f"C:/old-root/gen_fixed_id/{audio_name}",
        "messages_path": "C:/old-root/gen_fixed_id/messages.json",
    }
    (generation_dir / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    assert script.check_history(root) is True

    output = capsys.readouterr().out
    assert "C:/old-root/gen_fixed_id/loop.mid" in output
    assert repr(str(generation_dir / "loop.mid")) in output
    assert output.count("[PASS]") == 3


def test_model_discovery_formats_packaged_metadata_without_provider_calls(capsys):
    script = load_script("inspect_models")
    model_info = {
        "models": {
            "Example Provider": {
                "example-model": {
                    "extended_thinking": True,
                    "effort_options": ["low", "medium"],
                    "cost": {"input": 1.0},
                }
            }
        }
    }
    script.get_model_info = lambda: model_info

    assert script.main() is model_info

    output = capsys.readouterr().out
    assert "Example Provider" in output
    assert "example-model" in output
    assert "extended thinking: True" in output
    assert "effort options: low, medium" in output
    assert "cost" not in output


def test_check_wheel_typing_defaults_to_current_version_wheel(tmp_path, monkeypatch):
    script = load_script("check_wheel_typing")
    monkeypatch.setattr(script.importlib.metadata, "version", lambda name: "9.8.7")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "conductor_core-9.8.6-py3-none-any.whl").touch()
    wheel = dist / "conductor_core-9.8.7-py3-none-any.whl"
    wheel.touch()

    assert script.default_wheel(tmp_path) == wheel


def test_check_wheel_typing_reports_missing_current_version_wheel(
    tmp_path, monkeypatch
):
    script = load_script("check_wheel_typing")
    monkeypatch.setattr(script.importlib.metadata, "version", lambda name: "9.8.7")

    with pytest.raises(SystemExit, match="run uv build or pass a wheel path"):
        script.default_wheel(tmp_path)
