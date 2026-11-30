import importlib.util
import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conductor_core import LoopGenerationEngine

SCRIPTS_ROOT = Path(__file__).parents[1] / "scripts"


def load_script(name):
    script_path = SCRIPTS_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"example_{name}", script_path)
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


def test_generate_midi_builds_expected_paid_request(capsys):
    script = load_script("generate_midi")
    captured = {}
    result = SimpleNamespace(
        generation_id="example-id",
        midi_path="generations/example/loop.mid",
        audio_path="generations/example/loop.mp3",
        cost=0.42,
        warnings=[],
    )

    class FakeEngine:
        def generate(self, request, progress_callback=None):
            captured["request"] = request
            progress_callback(
                SimpleNamespace(
                    stage="provider_call", message="Generating MIDI...", detail=None
                )
            )
            return result

    assert script.main(engine=FakeEngine()) is result

    request = captured["request"]
    assert request.model == "gemini-4-hydrogen"
    assert request.description == (
        "warm neo-soul electric piano chords with syncopated upper extensions "
        "and a simple bass movement"
    )
    assert request.effort == "low"
    assert request.prompt_override is None
    assert request.render_audio is False
    assert request.soundfont_path is None
    output = capsys.readouterr().out
    assert "[provider_call] Generating MIDI..." in output
    assert "generations/example/loop.mp3" in output


@pytest.mark.parametrize(
    ("effort", "thinking", "request_effort"),
    [
        ("none", True, "none"),
        ("off", False, None),
    ],
)
def test_generate_midi_distinguishes_none_from_off(effort, thinking, request_effort):
    script = load_script("generate_midi")

    class FakeEngine:
        def generate(self, request, progress_callback=None):
            assert request.model == "gpt-6-sol"
            assert request.use_thinking is thinking
            assert request.effort == request_effort
            return SimpleNamespace(
                generation_id="test",
                midi_path="loop.mid",
                audio_path=None,
                cost=None,
                warnings=[],
            )

    script.main(engine=FakeEngine(), model="gpt-6-sol", effort=effort)


def test_generate_midi_efforts_runs_every_effort_and_reports_results(
    monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    script = load_script("generate_midi_efforts")
    requests = []

    class FakeEngine:
        def generate(self, request):
            requests.append(request)
            if request.effort == "high":
                raise RuntimeError("provider failure")
            return SimpleNamespace(
                midi_path="loop.mid",
                audio_path="loop.mp3",
                cost=0.42,
                warnings=["example warning"],
            )

    with pytest.raises(SystemExit) as error:
        script.main(["gpt-6-sol", "--render-audio", "true"], engine=FakeEngine())

    assert error.value.code == 1
    assert sorted(request.effort for request in requests) == [
        "high",
        "low",
        "max",
        "medium",
        "none",
        "xhigh",
    ]
    assert {request.description for request in requests} == {script.DESCRIPTION}
    assert all(request.use_thinking and request.render_audio for request in requests)
    output = capsys.readouterr().out
    assert "[high] Failed: provider failure" in output
    for effort in ("none", "low", "medium", "xhigh", "max"):
        assert f"[{effort}] MIDI: loop.mid" in output
        assert f"[{effort}] Audio: loop.mp3" in output
        assert f"[{effort}] Estimated provider cost: $0.420000" in output
        assert f"[{effort}] Warning: example warning" in output


def test_generate_variations_builds_expected_paid_batch_request(capsys):
    script = load_script("generate_variations")
    captured = {}
    result = SimpleNamespace(
        status="complete",
        metadata=SimpleNamespace(batch_id="batch-id", cost=0.84),
        diagnostic=None,
        items=(
            SimpleNamespace(
                index=0,
                generation=SimpleNamespace(
                    id="first-id",
                    midi_path="generations/first/loop.mid",
                    audio_path="generations/first/loop.mp3",
                ),
                warnings=(),
            ),
            SimpleNamespace(
                index=1,
                generation=SimpleNamespace(
                    id="second-id",
                    midi_path="generations/second/loop.mid",
                    audio_path=None,
                ),
                warnings=("Audio rendering was skipped.",),
            ),
        ),
    )

    class FakeEngine:
        def generate_variations(self, request, progress_callback=None):
            captured["request"] = request
            progress_callback(
                SimpleNamespace(
                    stage="variations",
                    message="Persisting variation 1 of 4...",
                    detail=None,
                    variation_index=0,
                    status="persisting",
                )
            )
            return result

    assert script.main(engine=FakeEngine()) is result

    request = captured["request"]
    assert request.model == "gemini-4-hydrogen"
    assert request.count == 4
    assert request.description == (
        "warm neo-soul electric piano chords with syncopated upper extensions "
        "and a simple bass movement"
    )
    assert request.effort == "low"
    assert request.prompt_override is None
    assert request.render_audio is False
    assert request.soundfont_path is None
    output = capsys.readouterr().out
    assert "variation=1 status=persisting" in output
    assert "Batch ID: batch-id" in output
    assert "generations/first/loop.mp3" in output
    assert "Audio rendering was skipped." in output


@pytest.mark.parametrize(
    ("effort", "audio_flag", "expected_effort", "thinking", "render_audio"),
    [
        ("off", "false", None, False, False),
        ("none", "true", "none", True, True),
    ],
)
def test_generate_variations_cli_passes_request_options(
    monkeypatch, effort, audio_flag, expected_effort, thinking, render_audio
):
    requests = []

    class FakeEngine:
        def __init__(self, config):
            pass

        def generate_variations(self, request, progress_callback=None):
            requests.append(request)
            return SimpleNamespace(
                status="complete",
                metadata=SimpleNamespace(batch_id="test", cost=None),
                diagnostic=None,
                items=(),
            )

    script = SCRIPTS_ROOT / "generate_variations.py"
    monkeypatch.syspath_prepend(str(SCRIPTS_ROOT))
    monkeypatch.setattr("conductor_core.LoopGenerationEngine", FakeEngine)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "gpt-6-sol",
            "--effort",
            effort,
            "--count",
            "3",
            "--render-audio",
            audio_flag,
        ],
    )
    runpy.run_path(str(script), run_name="__main__")

    [request] = requests
    assert (request.model, request.count) == ("gpt-6-sol", 3)
    assert (request.effort, request.use_thinking) == (expected_effort, thinking)
    assert request.render_audio is render_audio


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


def test_check_copied_history_reports_reconstructed_paths(tmp_path, capsys):
    script = load_script("check_copied_history")
    root = tmp_path / "copied"
    generation_dir = root / "gen_fixed_id"
    generation_dir.mkdir(parents=True)
    (generation_dir / "loop.mid").write_bytes(b"midi")
    (generation_dir / "loop.mp3").write_bytes(b"audio")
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
        "audio_path": "C:/old-root/gen_fixed_id/loop.mp3",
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
