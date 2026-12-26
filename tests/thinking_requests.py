"""Offline request capture for the catalog-backed thinking model checks."""

from unittest.mock import Mock

import pytest

from conductor_core import music

THINKING_MODELS = [
    (provider, model)
    for provider, models in music.get_model_info()["models"].items()
    for model, model_config in models.items()
    if model_config.get("extended_thinking")
]


class _RequestCaptured(Exception):
    """Stop the adapter at the SDK request boundary."""


def capture_thinking_request(provider, model, generation, monkeypatch, **options):
    client = Mock()
    if provider == "Anthropic":
        pytest.importorskip("anthropic")
        from conductor_core.providers import anthropic as adapter

        initialize = "initialize_anthropic_client"
        send = client.messages.create
    elif provider == "Google":
        pytest.importorskip("google.genai")
        from conductor_core.providers import google as adapter

        initialize = "initialize_gemini_client"
        send = client.models.generate_content
    elif provider == "OpenAI":
        pytest.importorskip("openai")
        from conductor_core.providers import openai as adapter

        initialize = "initialize_openai_client"
        send = client.responses.with_raw_response.parse
    elif provider == "OpenRouter":
        pytest.importorskip("openai")
        from conductor_core.providers import openrouter as adapter

        initialize = "initialize_openrouter_client"
        send = client.responses.with_raw_response.parse
        options.setdefault("api_key", "router-key")
    else:
        raise ValueError(f"Unknown thinking model provider {provider!r}")

    send.side_effect = _RequestCaptured
    monkeypatch.setattr(adapter, initialize, lambda **kwargs: client)
    generate = adapter.loop_gen if generation == "loop" else adapter.variations_gen
    with pytest.raises(_RequestCaptured):
        generate("prompt", model, **options)
    return send.call_args.kwargs
