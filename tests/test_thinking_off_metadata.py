"""Offline checks that thinking_off metadata matches thinking-off requests."""

import pytest
from thinking_requests import THINKING_MODELS, capture_thinking_request

from conductor_core import model_registry, music


def _reasoning_disabled(provider, model_config, request):
    """Return whether a request uses the provider's official no-reasoning mode."""
    if provider == "OpenAI":
        return request["reasoning"]["effort"] == "none"
    if provider == "OpenRouter":
        reasoning = request["extra_body"]["reasoning"]
        return reasoning.get("effort") == "none" or reasoning == {"enabled": False}
    if provider == "Anthropic":
        thinking = request.get("thinking", {"type": "disabled"})
        # Claude Sonnet 5.5 rejects "disabled"; "between_tools" is its off switch.
        if thinking == {"type": "between_tools"}:
            return model_config.get("thinking_off_type") == "between_tools"
        return thinking == {"type": "disabled"} and "output_config" not in request
    thinking_config = request["config"]["thinking_config"]
    return thinking_config.thinking_budget == 0


def _lowest_effort(provider, model_config, request):
    """Return whether a request uses the model's lowest reasoning setting."""
    effort_options = model_config.get("effort_options") or []
    if provider == "OpenAI":
        return request["reasoning"]["effort"] == effort_options[0]
    if provider == "OpenRouter":
        return request["extra_body"]["reasoning"]["effort"] == effort_options[0]
    if provider == "Anthropic":
        return request["output_config"] == {"effort": effort_options[0]}
    thinking_config = request["config"]["thinking_config"]
    if effort_options:
        return thinking_config.thinking_level.value == effort_options[0].upper()
    return thinking_config.thinking_budget == model_config["min_thinking_budget"]


@pytest.mark.parametrize("generation", ["loop", "variations"])
@pytest.mark.parametrize(("provider", "model"), THINKING_MODELS)
def test_thinking_off_metadata_matches_adapter_request(
    monkeypatch, provider, model, generation
):
    model_config = music.get_model_info()["models"][provider][model]

    request = capture_thinking_request(
        provider, model, generation, monkeypatch, use_thinking=False
    )

    disabled = _reasoning_disabled(provider, model_config, request)
    if model_config["thinking_off"] == "disabled":
        assert disabled
    else:
        assert not disabled
        assert _lowest_effort(provider, model_config, request)


def test_non_thinking_models_do_not_report_thinking_off():
    for provider, models in music.get_model_info()["models"].items():
        for model, model_config in models.items():
            if not model_config.get("extended_thinking"):
                assert "thinking_off" not in model_config, f"{provider}/{model}"


@pytest.mark.parametrize(
    "fields",
    [
        {"extended_thinking": True},
        {"extended_thinking": True, "thinking_off": "none"},
        {"extended_thinking": False, "thinking_off": "disabled"},
    ],
)
def test_model_metadata_rejects_invalid_thinking_off(fields):
    model_info = {
        "models": {
            "OpenAI": {
                "model": {
                    **fields,
                    "rate_limits": {"RPM": 1, "TPM": None, "RPD": None},
                }
            }
        }
    }

    with pytest.raises(ValueError, match="thinking_off"):
        model_registry._validate_model_info(model_info)
