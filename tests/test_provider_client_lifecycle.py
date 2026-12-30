"""Check owned SDK client lifetimes for single-loop and batch generation."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
from openai_fakes import raw_reply

from conductor_core.errors import ProviderTimeoutError
from conductor_core.providers import anthropic, google, openai
from conductor_core.providers._variations import VariationCollection


def _anthropic_stream(payload):
    tool = (
        "build_MIDI_variations"
        if isinstance(payload, VariationCollection)
        else "build_MIDI_loop"
    )
    yield SimpleNamespace(
        type="content_block_start",
        index=0,
        content_block=SimpleNamespace(type="tool_use", name=tool),
    )
    yield SimpleNamespace(
        type="content_block_delta",
        index=0,
        delta=SimpleNamespace(partial_json=payload.model_dump_json()),
    )
    yield SimpleNamespace(type="message_stop")


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize("outcome", ["success", "timeout"])
@pytest.mark.parametrize("sdk_name", ["openai", "google.genai", "anthropic"])
def test_generation_closes_owned_client(
    monkeypatch, sample_loop, generation, outcome, sdk_name
):
    sdk = pytest.importorskip(sdk_name)
    # Each selected SDK depends on httpx2; real requests keep SDK errors realistic.
    import httpx2

    request = httpx2.Request("POST", "https://provider.test")
    payload = (
        sample_loop
        if generation == "loop_gen"
        else VariationCollection(variations=[sample_loop])
    )
    if sdk_name == "openai":
        adapter, initialize, model = openai, "initialize_openai_client", "gpt-4.1"
        client = sdk.OpenAI(api_key="unused")
        resource, method = client.responses.with_raw_response, "parse"
        response = raw_reply(
            SimpleNamespace(output_parsed=payload, output=[], usage=None)
        )
        timeout = sdk.APITimeoutError(request=request)
    elif sdk_name == "google.genai":
        adapter, initialize, model = (
            google,
            "initialize_gemini_client",
            "gemini-3.5-flash-lite",
        )
        client = sdk.Client(api_key="unused")
        resource, method = client.models, "generate_content"
        part = SimpleNamespace(text=payload.model_dump_json())
        candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        response = SimpleNamespace(candidates=[candidate], usage_metadata=None)
        timeout = httpx2.ReadTimeout("timeout")
    else:
        adapter, initialize, model = (
            anthropic,
            "initialize_anthropic_client",
            "claude-sonnet-4-6",
        )
        client = sdk.Anthropic(api_key="unused")
        resource, method = client.messages, "create"
        response = _anthropic_stream(payload)
        timeout = sdk.APITimeoutError(request=request)

    close = Mock(wraps=client.close)
    monkeypatch.setattr(client, "close", close)
    monkeypatch.setattr(adapter, initialize, lambda **kwargs: client)
    monkeypatch.setattr(
        resource,
        method,
        create_autospec(
            getattr(resource, method),
            return_value=response,
            side_effect=timeout if outcome == "timeout" else None,
        ),
    )
    try:
        generate = getattr(adapter, generation)
        if outcome == "timeout":
            with pytest.raises(ProviderTimeoutError) as raised:
                generate("write music", model)
            assert raised.value.operation == "request"
            assert raised.value.__cause__ is timeout
        else:
            assert generate("write music", model)[0] == payload
        close.assert_called_once_with()
        if sdk_name in {"openai", "anthropic"}:
            assert client.is_closed()
    finally:
        if not close.called:
            client.close()
