from unittest.mock import Mock, create_autospec

import pytest

from conductor_core import ProviderCredentials
from conductor_core import routing as runs


@pytest.mark.parametrize(
    ("provider", "adapter_name"),
    [
        ("OpenAI", "openai_api"),
        ("Google", "gemini_api"),
        ("Anthropic", "claude_api"),
    ],
)
def test_generate_midi_rejects_unsupported_effort_before_provider_call(
    monkeypatch, provider, adapter_name
):
    model_choice = f"{provider.lower()}-model"
    model_info = {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}}
    model_info["models"][provider][model_choice] = {"effort_options": ["low", "medium"]}
    monkeypatch.setattr(runs, "get_model_info", lambda: model_info)

    loop_gen = Mock()
    monkeypatch.setattr(getattr(runs, adapter_name), "loop_gen", loop_gen)

    with pytest.raises(
        ValueError,
        match=(
            rf"Invalid effort 'high' for {model_choice}\. "
            r"Expected one of: low, medium"
        ),
    ):
        runs.generate_midi(
            model_choice,
            "write a loop",
            use_thinking=True,
            effort="high",
        )

    loop_gen.assert_not_called()


@pytest.mark.parametrize(
    ("effort_options", "expected"),
    [
        (["none", "low", "medium"], "none"),
        (["minimal", "low", "medium"], "minimal"),
        (["low", "medium", "high"], "low"),
    ],
)
def test_resolve_reasoning_effort_uses_lowest_option_when_thinking_is_disabled(
    effort_options, expected
):
    assert (
        runs._resolve_reasoning_effort(
            "reasoning-model",
            {"extended_thinking": True, "effort_options": effort_options},
            use_thinking=False,
            effort="medium",
        )
        == expected
    )


def test_resolve_reasoning_effort_uses_lowest_option_before_validating_none():
    assert (
        runs._resolve_reasoning_effort(
            "reasoning-model",
            {
                "extended_thinking": True,
                "effort_options": ["minimal", "low", "medium"],
            },
            use_thinking=False,
            effort=None,
        )
        == "minimal"
    )


def test_resolve_reasoning_effort_preserves_supported_effort_when_enabled():
    assert (
        runs._resolve_reasoning_effort(
            "reasoning-model",
            {
                "extended_thinking": True,
                "effort_options": ["low", "medium", "high"],
            },
            use_thinking=True,
            effort="high",
        )
        == "high"
    )


def test_resolve_reasoning_effort_rejects_none_when_thinking_is_enabled():
    with pytest.raises(
        ValueError,
        match=(
            r"Invalid effort None for reasoning-model\. "
            r"Expected one of: low, medium, high"
        ),
    ):
        runs._resolve_reasoning_effort(
            "reasoning-model",
            {
                "extended_thinking": True,
                "effort_options": ["low", "medium", "high"],
            },
            use_thinking=True,
            effort=None,
        )


def test_resolve_reasoning_effort_warns_when_unsupported(caplog):
    with caplog.at_level("WARNING", logger="conductor_core.routing"):
        result = runs._resolve_reasoning_effort(
            "non-reasoning-model",
            {"extended_thinking": False},
            use_thinking=True,
            effort="high",
        )

    assert result == "high"
    assert caplog.messages == [
        (
            "Effort 'high' was requested for non-reasoning-model, but this model "
            "does not support configurable effort; the setting will be ignored."
        ),
        (
            "Thinking was requested for non-reasoning-model, but this model does "
            "not support extended thinking; the setting will be ignored."
        ),
    ]


def test_resolve_reasoning_effort_does_not_warn_for_defaults(caplog):
    with caplog.at_level("WARNING", logger="conductor_core.routing"):
        result = runs._resolve_reasoning_effort(
            "non-reasoning-model",
            {"extended_thinking": False},
            use_thinking=False,
            effort="low",
        )

    assert result == "low"
    assert caplog.messages == []


def test_generate_midi_routes_to_ollama_and_forwards_temperature(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}},
    )
    monkeypatch.setattr(
        runs.ollama_api,
        "get_model_status",
        lambda model_name, **kwargs: (
            runs.ollama_api.OllamaModelInspection(model_name, {}, None)
            if model_name == "llama3"
            else None
        ),
    )

    def fake_loop_gen(
        prompt,
        model,
        temp=0.0,
        host_address=None,
        system_prompt=None,
        use_thinking=False,
        effort="low",
        model_capabilities=None,
        request_timeout=None,
        num_ctx=None,
    ):
        captured.update(
            {
                "prompt": prompt,
                "model": model,
                "temp": temp,
                "host_address": host_address,
                "system_prompt": system_prompt,
                "use_thinking": use_thinking,
                "effort": effort,
                "model_capabilities": model_capabilities,
            }
        )
        return "loop", ["message"], 0

    monkeypatch.setattr(runs.ollama_api, "loop_gen", fake_loop_gen)

    result = runs.generate_midi(
        "llama3",
        "write a loop",
        temp=0.7,
        provider_credentials=ProviderCredentials(ollama_host="http://ollama.test"),
        system_prompt="system",
    )

    assert result == runs.LoopProviderResult(
        loop="loop", messages=["message"], cost=0, provider="Ollama"
    )
    assert captured == {
        "prompt": "write a loop",
        "model": "llama3",
        "temp": 0.7,
        "host_address": "http://ollama.test",
        "system_prompt": "system",
        "use_thinking": False,
        "effort": "low",
        "model_capabilities": {},
    }


@pytest.mark.parametrize(
    ("provider", "model", "adapter", "expected_key"),
    [
        pytest.param(
            "OpenAI", "openai-model", runs.openai_api, "openai-key", id="openai"
        ),
        pytest.param(
            "Google", "google-model", runs.gemini_api, "google-key", id="google"
        ),
        pytest.param(
            "Anthropic",
            "anthropic-model",
            runs.claude_api,
            "anthropic-key",
            id="anthropic",
        ),
    ],
)
def test_generate_midi_routes_cloud_models(
    monkeypatch, sample_loop, provider, model, adapter, expected_key
):
    capabilities = {"extended_thinking": True, "effort_options": ["low", "high"]}
    catalog = {
        "models": {
            "OpenAI": {"openai-model": capabilities},
            "Google": {"google-model": capabilities},
            "Anthropic": {"anthropic-model": capabilities},
        }
    }
    monkeypatch.setattr(runs, "get_model_info", lambda: catalog)
    messages = [{"role": "assistant", "content": "response"}]
    generate = create_autospec(
        adapter.loop_gen, return_value=(sample_loop, messages, 1.25)
    )
    monkeypatch.setattr(adapter, "loop_gen", generate)
    local_status = Mock()
    monkeypatch.setattr(runs.ollama_api, "get_model_status", local_status)

    result = runs.generate_midi(
        model,
        "write a loop",
        temp=0.4,
        use_thinking=True,
        effort="high",
        provider_credentials=ProviderCredentials(
            openai_api_key="openai-key",
            google_api_key="google-key",
            anthropic_api_key="anthropic-key",
        ),
        system_prompt="system",
        request_timeout=3.0,
    )

    generate.assert_called_once_with(
        prompt="write a loop",
        model=model,
        temp=0.4,
        use_thinking=True,
        effort="high",
        api_key=expected_key,
        system_prompt="system",
        request_timeout=3.0,
    )
    assert result == runs.LoopProviderResult(
        loop=sample_loop, messages=messages, cost=1.25, provider=provider
    )
    local_status.assert_not_called()


def test_generate_midi_rejects_unknown_models_when_ollama_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}},
    )
    monkeypatch.setattr(
        runs.ollama_api,
        "get_model_status",
        lambda model_name, **kwargs: (_ for _ in ()).throw(
            runs.ollama_api.ProviderConnectionError(
                "Ollama", "unavailable", operation="model listing"
            )
        ),
    )

    with pytest.raises(
        runs.ollama_api.ProviderConnectionError,
        match="unavailable",
    ):
        runs.generate_midi("unknown-model", "write a loop")


def test_generate_midi_rejects_unknown_models_when_ollama_is_available(monkeypatch):
    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}},
    )
    monkeypatch.setattr(
        runs.ollama_api,
        "get_model_status",
        lambda model_name, **kwargs: None,
    )

    with pytest.raises(ValueError, match="Invalid Model Selected"):
        runs.generate_midi("unknown-model", "write a loop")
