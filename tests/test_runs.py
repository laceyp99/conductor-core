from unittest.mock import Mock, create_autospec

import pytest

from conductor_core import ProviderCredentials
from conductor_core import routing as runs
from conductor_core.models import Loop
from conductor_core.provider_types import ProviderMessage
from conductor_core.providers import anthropic as claude_api
from conductor_core.providers import google as gemini_api
from conductor_core.providers import ollama as ollama_api
from conductor_core.providers import openai as openai_api


def block_other_providers(monkeypatch, selected=None):
    unexpected = Mock(side_effect=AssertionError("Unexpected provider call"))
    if selected is not ollama_api:
        monkeypatch.setattr(ollama_api, "get_model_status", unexpected)
    for adapter in (openai_api, gemini_api, claude_api):
        if adapter is selected:
            continue
        monkeypatch.setattr(adapter, "loop_gen", unexpected)
        monkeypatch.setattr(adapter, "variations_gen", unexpected)


@pytest.mark.parametrize(
    ("provider", "adapter"),
    [
        ("OpenAI", openai_api),
        ("Google", gemini_api),
        ("Anthropic", claude_api),
    ],
)
def test_generate_midi_rejects_unsupported_effort_before_provider_call(
    monkeypatch, provider, adapter
):
    model_choice = f"{provider.lower()}-model"
    model_info = {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}}
    model_info["models"][provider][model_choice] = {"effort_options": ["low", "medium"]}
    monkeypatch.setattr(runs, "get_model_info", lambda: model_info)

    loop_gen = Mock()
    monkeypatch.setattr(adapter, "loop_gen", loop_gen)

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
            provider=provider,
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


@pytest.mark.parametrize(
    ("generate", "args"), [(runs.generate_midi, ()), (runs.generate_variations, (2,))]
)
@pytest.mark.parametrize(
    ("provider", "message"),
    [("Google", r"openai-model.*Google"), ("unknown", "Invalid provider")],
)
def test_invalid_route_fails_before_contacting_providers(
    monkeypatch, generate, args, provider, message
):
    block_other_providers(monkeypatch)
    catalog = {
        "models": {"OpenAI": {"openai-model": {}}, "Google": {}, "Anthropic": {}}
    }
    monkeypatch.setattr(runs, "get_model_info", lambda: catalog)

    with pytest.raises(ValueError, match=message):
        generate("openai-model", "write a loop", *args, provider=provider)


def test_generate_midi_routes_to_ollama_even_for_hosted_name(monkeypatch, sample_loop):
    block_other_providers(monkeypatch, ollama_api)
    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {"llama3": {}}, "Google": {}, "Anthropic": {}}},
    )
    inspect = create_autospec(
        ollama_api.get_model_status,
        return_value=ollama_api.OllamaModelInspection("llama3", {}, None),
    )
    generate = create_autospec(ollama_api.loop_gen, return_value=(sample_loop, [], 0))
    monkeypatch.setattr(ollama_api, "get_model_status", inspect)
    monkeypatch.setattr(ollama_api, "loop_gen", generate)

    result = runs.generate_midi(
        "llama3",
        "write a loop",
        provider="Ollama",
        temp=0.7,
        provider_credentials=ProviderCredentials(ollama_host="http://ollama.test"),
        system_prompt="system",
        request_timeout=2.5,
    )

    inspect.assert_called_once_with(
        "llama3", host_address="http://ollama.test", request_timeout=2.5
    )
    generate.assert_called_once_with(
        prompt="write a loop",
        model="llama3",
        temp=0.7,
        host_address="http://ollama.test",
        system_prompt="system",
        use_thinking=False,
        effort="low",
        model_capabilities={},
        request_timeout=2.5,
        num_ctx=None,
        loop_type=Loop,
    )
    assert result == runs.LoopProviderResult(
        loop=sample_loop, messages=[], cost=0, provider="Ollama"
    )


@pytest.mark.parametrize(
    ("provider", "model", "adapter", "expected_key"),
    [
        pytest.param("OpenAI", "openai-model", openai_api, "openai-key", id="openai"),
        pytest.param("Google", "google-model", gemini_api, "google-key", id="google"),
        pytest.param(
            "Anthropic",
            "anthropic-model",
            claude_api,
            "anthropic-key",
            id="anthropic",
        ),
    ],
)
def test_generate_midi_routes_shared_cloud_model_to_selected_provider(
    monkeypatch, sample_loop, provider, model, adapter, expected_key
):
    block_other_providers(monkeypatch, adapter)
    capabilities = {"extended_thinking": True, "effort_options": ["low", "high"]}
    catalog = {
        "models": {
            "OpenAI": {model: {}},
            "Google": {model: {}},
            "Anthropic": {model: {}},
        }
    }
    catalog["models"][provider][model] = capabilities
    monkeypatch.setattr(runs, "get_model_info", lambda: catalog)
    messages: list[ProviderMessage] = [{"role": "assistant", "content": "response"}]
    generate = create_autospec(
        adapter.loop_gen, return_value=(sample_loop, messages, 1.25)
    )
    monkeypatch.setattr(adapter, "loop_gen", generate)

    result = runs.generate_midi(
        model,
        "write a loop",
        provider=provider,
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
        loop_type=Loop,
    )
    assert result == runs.LoopProviderResult(
        loop=sample_loop, messages=messages, cost=1.25, provider=provider
    )


def test_generate_midi_rejects_unknown_models_when_ollama_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}},
    )
    monkeypatch.setattr(
        ollama_api,
        "get_model_status",
        lambda model_name, **kwargs: (_ for _ in ()).throw(
            ollama_api.ProviderConnectionError(
                "Ollama", "unavailable", operation="model listing"
            )
        ),
    )

    with pytest.raises(
        ollama_api.ProviderConnectionError,
        match="unavailable",
    ):
        runs.generate_midi("unknown-model", "write a loop", provider="Ollama")


def test_generate_midi_rejects_unknown_models_when_ollama_is_available(monkeypatch):
    monkeypatch.setattr(
        runs,
        "get_model_info",
        lambda: {"models": {"OpenAI": {}, "Google": {}, "Anthropic": {}}},
    )
    monkeypatch.setattr(
        ollama_api,
        "get_model_status",
        lambda model_name, **kwargs: None,
    )

    with pytest.raises(
        ValueError, match="Model 'unknown-model' is not installed on Ollama"
    ):
        runs.generate_midi("unknown-model", "write a loop", provider="Ollama")
