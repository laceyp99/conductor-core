import importlib.util
import io
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

from conductor_core import (
    GenerationFailure,
    LoopGenerationEngine,
    ProgressEvent,
    VariationFailure,
)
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
        status="complete",
        generation_id="example-id",
        midi_path="loop.mid",
        audio_path=None,
        cost=None,
        warnings=(),
    )


@pytest.fixture
def unsaved_result(loop_factory, note_factory):
    loop = loop_factory(bars=[[note_factory(pitch="F♯")], [], [], []])
    return GenerationFailure(
        code="save_failed",
        error=OSError("disk full"),
        loop=loop,
        messages=[],
        cost=0.25,
    )


@pytest.fixture
def batch_result():
    return SimpleNamespace(
        status="complete",
        metadata=SimpleNamespace(batch_id="batch-id", cost=None),
        diagnostics=(),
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


def test_generate_midi_prints_recoverable_unsaved_loop(engine, unsaved_result, capsys):
    script = load_script("generate_midi")
    engine.generate.return_value = unsaved_result

    with pytest.raises(SystemExit, match="disk full"):
        script.main(engine=engine)

    output = capsys.readouterr().out
    assert "$0.250000" in output
    assert Loop.model_validate_json(output.splitlines()[-1]) == unsaved_result.loop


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
    engine, batch_result, capsys, unsaved_result
):
    script = load_script("generate_variations")
    loop = unsaved_result.loop
    batch_result.status = "failed"
    batch_result.failures = (
        VariationFailure(
            index=0, code="save_failed", loop=loop, message="OSError: disk full"
        ),
    )
    engine.generate_variations.return_value = batch_result

    assert script.main(engine=engine) is batch_result

    output = capsys.readouterr().out
    assert Loop.model_validate_json(output.splitlines()[-1]) == loop


def test_generate_variations_cli_exits_nonzero_after_printing_unsaved_loop(
    engine, batch_result, unsaved_result, capsys, monkeypatch
):
    loop = unsaved_result.loop
    batch_result.status = "failed"
    batch_result.failures = (
        VariationFailure(index=0, code="save_failed", loop=loop, message="disk full"),
    )
    engine.generate_variations.return_value = batch_result
    script = str(SCRIPTS_ROOT / "generate_variations.py")
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    monkeypatch.setattr("conductor_core.LoopGenerationEngine", lambda: engine)
    monkeypatch.setattr(sys, "argv", [script])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(script, run_name="__main__")

    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "Variation batch failed" in output
    assert Loop.model_validate_json(output.splitlines()[-1]) == loop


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
    monkeypatch.setattr("conductor_core.LoopGenerationEngine", lambda: engine)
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
    "name", ["generate_midi", "generate_midi_efforts", "generate_variations"]
)
def test_example_cli_prints_unicode_warnings_to_legacy_encoding(
    name, engine, monkeypatch, midi_result, batch_result, unsaved_result
):
    warning = "Adjusted the F♯ chord."
    midi_result.warnings = (warning,)
    batch_result.status = "partial"
    batch_result.items = (
        SimpleNamespace(
            index=0,
            generation=SimpleNamespace(id="one", midi_path="one.mid", audio_path=None),
            warnings=(warning,),
        ),
    )
    loop = unsaved_result.loop
    batch_result.failures = (
        VariationFailure(index=1, code="save_failed", loop=loop, message="disk full"),
    )
    engine.generate.return_value = midi_result
    engine.generate_variations.return_value = batch_result
    output = io.BytesIO()
    script = str(SCRIPTS_ROOT / f"{name}.py")
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    monkeypatch.setattr(
        "conductor_core.LoopGenerationEngine", lambda config=None: engine
    )
    monkeypatch.setattr(sys, "argv", [script, "gpt-6-sol", "--provider", "OpenAI"])
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="cp1252"))

    runpy.run_path(script, run_name="__main__")

    sys.stdout.flush()
    printed = output.getvalue().decode("ascii")
    assert "Adjusted the F\\u266f chord." in printed
    if name == "generate_variations":
        assert Loop.model_validate_json(printed.splitlines()[-1]) == loop


def test_effort_sweep_attempts_every_advertised_effort_after_failure(
    monkeypatch, capsys, engine, midi_result, unsaved_result
):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    efforts = ["none", "low", "high"]
    metadata = {"models": {"OpenAI": {"gpt-6-sol": {"effort_options": efforts}}}}
    monkeypatch.setattr(script, "get_model_info", lambda: metadata)
    engine.generate.side_effect = [
        RuntimeError("provider failure"),
        unsaved_result,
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
    output, error_output = capsys.readouterr()
    assert "2 of 3 generations failed" in error_output
    assert "provider failure" in output
    assert "disk full" in output
    [loop_line] = [line for line in output.splitlines() if "Loop: " in line]
    assert Loop.model_validate_json(loop_line.split("Loop: ")[1]) == unsaved_result.loop
    assert midi_result.midi_path in output


def test_effort_sweep_rejects_duplicate_efforts_before_generation(
    monkeypatch, capsys, engine
):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    metadata = {"models": {"OpenAI": {"example": {"effort_options": ["low", "low"]}}}}
    monkeypatch.setattr(script, "get_model_info", lambda: metadata)

    with pytest.raises(SystemExit) as error:
        script.main(["example", "--provider", "OpenAI"], engine=engine)

    assert error.value.code == 2
    assert "duplicate effort levels" in capsys.readouterr().err
    engine.generate.assert_not_called()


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


@pytest.mark.parametrize(
    ("audio_name", "tracked_audio"),
    [
        ("loop.mp3", "loop.mp3"),
        ("loop-20261219_153012_123456.mp3", "loop-20261219_153012_123456.mp3"),
        ("loop.mp3", None),
        ("stray.mp3", "stray.mp3"),
    ],
)
def test_check_copied_history_reports_reconstructed_paths(
    tmp_path, capsys, audio_name, tracked_audio
):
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
        "audio_path": f"C:/old-root/gen_fixed_id/{tracked_audio}"
        if tracked_audio is not None
        else None,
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


@pytest.mark.parametrize(
    ("directory", "metadata", "diagnostic"),
    [
        ("gen_", b"{}", "invalid generation ID ''"),
        ("gen_id", b"[]", "expected a JSON object"),
        ("gen_id", b"\xff", "cannot read metadata.json"),
    ],
)
def test_check_copied_history_reports_invalid_entries(
    tmp_path, capsys, directory, metadata, diagnostic
):
    script = load_script("check_copied_history")
    generation_dir = tmp_path / directory
    generation_dir.mkdir()
    (generation_dir / "metadata.json").write_bytes(metadata)

    assert script.check_history(tmp_path) is False
    assert "FAIL" in (output := capsys.readouterr().out)
    assert diagnostic in output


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
