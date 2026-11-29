"""Offline checks that thinking temperature metadata matches adapter requests."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from thinking_requests import THINKING_MODELS, capture_thinking_request

from conductor_core import music

REQUESTED_TEMPERATURE = 0.4


def _sent_temperature(provider, request):
    if provider == "Anthropic":
        return request.get("extra_body", {}).get("temperature")
    if provider == "Google":
        return request["config"].get("temperature")
    return request.get("temperature")


@pytest.mark.parametrize("generation", ["loop", "variations"])
@pytest.mark.parametrize(("provider", "model"), THINKING_MODELS)
def test_thinking_fixed_temperature_matches_adapter_request(
    monkeypatch, provider, model, generation
):
    model_config = music.get_model_info()["models"][provider][model]
    fixed_temperature = model_config.get("thinking_fixed_temperature")

    effort_options = model_config.get("effort_options") or []
    request = capture_thinking_request(
        provider,
        model,
        generation,
        monkeypatch,
        temp=REQUESTED_TEMPERATURE,
        use_thinking=True,
        effort=effort_options[-1] if effort_options else None,
    )
    sent = _sent_temperature(provider, request)

    if not model_config.get("temperature_supported", True):
        assert sent is None
    elif fixed_temperature is not None:
        assert sent == fixed_temperature
    else:
        assert sent == REQUESTED_TEMPERATURE


def test_openai_reasoning_models_reject_temperature():
    for model, model_config in music.get_model_info()["models"]["OpenAI"].items():
        if model_config["extended_thinking"]:
            assert model_config["temperature_supported"] is False, model


def test_only_anthropic_models_report_fixed_temperature():
    for provider, models in music.get_model_info()["models"].items():
        if provider == "Anthropic":
            continue
        for model, model_config in models.items():
            assert model_config.get("thinking_fixed_temperature") is None, (
                f"{provider}/{model}"
            )


@pytest.mark.parametrize(
    "fields",
    [
        {"thinking_fixed_temperature": True},
        {"thinking_fixed_temperature": "1.0"},
        {"thinking_fixed_temperature": -0.5},
        {"thinking_fixed_temperature": 1.0, "temperature_supported": False},
        {"temperature_supported": "no"},
    ],
)
def test_model_metadata_rejects_invalid_temperature_fields(fields):
    model_info = {
        "models": {
            "Anthropic": {
                "model": {
                    **fields,
                    "rate_limits": {"RPM": 1, "TPM": None, "RPD": None},
                }
            }
        }
    }

    with pytest.raises(ValueError, match="temperature"):
        music._validate_model_info(model_info)


def _loop_payload():
    bar = {
        "num": 1,
        "notes": [
            {
                "pitch": "C",
                "octave": 4,
                "velocity": 100,
                "time": {"start_beat": 1, "duration": 1},
            }
        ],
    }
    return {f"Bar_{number}": {**bar, "num": number} for number in range(1, 5)}


@pytest.mark.parametrize("generation", ["loop", "variations"])
def test_ollama_thinking_fixed_temperature_matches_adapter_request(
    monkeypatch, generation
):
    pytest.importorskip("ollama")
    from conductor_core.providers import ollama

    calls = []
    content = (
        json.dumps(_loop_payload())
        if generation == "loop"
        else json.dumps({"variations": [_loop_payload()]})
    )
    completion = SimpleNamespace(message=SimpleNamespace(content=content))
    client = SimpleNamespace(
        close=Mock(),
        list=lambda: SimpleNamespace(models=[SimpleNamespace(model="local-model")]),
        show=lambda name: SimpleNamespace(capabilities=["completion", "thinking"]),
        chat=lambda **kwargs: calls.append(kwargs) or completion,
    )
    monkeypatch.setattr(ollama, "initialize_ollama_client", lambda **kwargs: client)
    capabilities = ollama.get_ollama_status().models[0].capabilities

    function = ollama.loop_gen if generation == "loop" else ollama.variations_gen
    function(
        "prompt",
        "local-model",
        temp=REQUESTED_TEMPERATURE,
        use_thinking=True,
        model_capabilities=capabilities,
    )

    assert capabilities["thinking_fixed_temperature"] is None
    assert calls[0]["think"] is True
    assert calls[0]["options"]["temperature"] == REQUESTED_TEMPERATURE
