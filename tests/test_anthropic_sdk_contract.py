"""Check Core's Anthropic requests against the installed SDK without network calls."""

import json

import pytest

pytest.importorskip("anthropic")

import httpx2
from anthropic import Anthropic

from conductor_core import music
from conductor_core.errors import (
    ProviderConnectionError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from conductor_core.providers import anthropic


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize("stream_end", ["complete", "before_usage", "before_stop"])
def test_anthropic_generation_requires_completion_and_closes_sdk_resources(
    monkeypatch, sample_loop, generation, stream_end
):
    tool_name = (
        "build_MIDI_loop" if generation == "loop_gen" else "build_MIDI_variations"
    )
    payload = sample_loop.model_dump()
    if generation == "variations_gen":
        payload = {"variations": [payload]}
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 7},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "tool-1",
                "name": tool_name,
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(payload)},
        },
        {"type": "content_block_stop", "index": 0},
    ]
    if stream_end != "before_usage":
        events.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 1007},
            }
        )
    if stream_end == "complete":
        events.append({"type": "message_stop"})

    class ResponseBody(httpx2.SyncByteStream):
        def __iter__(self):
            # An event without a type must not discard a complete reply.
            yield b"event: extra\ndata: {}\n\n"
            for event in events:
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()

    # A synthetic streaming body exercises the installed SDK without a request.
    response = httpx2.Response(200, stream=ResponseBody())
    client = Anthropic(
        api_key="unused",
        http_client=httpx2.Client(transport=httpx2.MockTransport(lambda _: response)),
    )
    monkeypatch.setattr(anthropic, "initialize_anthropic_client", lambda **_: client)

    try:
        generate = getattr(anthropic, generation)
        if stream_end == "complete":
            result = generate("write music", "claude-sonnet-4-6")
            loop = result[0] if generation == "loop_gen" else result[0].variations[0]
            assert loop == sample_loop
            assert result[2] == pytest.approx(0.018105)
            if generation == "variations_gen":
                assert result[3].input_tokens == 1000
                assert result[3].output_tokens == 1007
                assert result[3].total_tokens == 2007
        else:
            with pytest.raises(ProviderConnectionError, match="message_stop") as raised:
                generate("write music", "claude-sonnet-4-6")
            assert raised.value.provider == "Anthropic"
            assert raised.value.operation == "stream"
        assert response.is_closed
        assert client.is_closed()
    finally:
        client.close()


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize("operation", ["request", "stream"])
@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (httpx2.RemoteProtocolError("connection closed"), ProviderConnectionError),
        (httpx2.ReadError("connection reset"), ProviderConnectionError),
        (httpx2.ReadTimeout("stalled"), ProviderTimeoutError),
    ],
)
def test_anthropic_normalizes_transport_failures(
    monkeypatch, generation, operation, original, expected
):
    class FailingBody(httpx2.SyncByteStream):
        def __iter__(self):
            yield b'event: ping\ndata: {"type": "ping"}\n\n'
            raise original

    def respond(_):
        if operation == "request":
            raise original
        return httpx2.Response(200, stream=FailingBody())

    client = Anthropic(
        api_key="unused",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )
    monkeypatch.setattr(anthropic, "initialize_anthropic_client", lambda **_: client)

    with pytest.raises(expected) as raised:
        getattr(anthropic, generation)("write music", "claude-sonnet-4-6")

    assert type(raised.value) is expected
    assert raised.value.operation == operation
    # The SDK wraps the transport error, and Core wraps the SDK error.
    sdk_error = raised.value.__cause__
    assert sdk_error is not None
    assert sdk_error.__cause__ is original
    assert client.is_closed()


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("data", "message", "cause"),
    [
        (b"{broken", "not readable JSON", json.JSONDecodeError),
        (b'{"type": "\xff"}', "not readable JSON", UnicodeDecodeError),
        (b"null", "not a JSON object", type(None)),
        (b"[]", "not a JSON object", type(None)),
    ],
)
def test_anthropic_reports_unusable_stream_event(
    monkeypatch, generation, data, message, cause
):
    response = httpx2.Response(
        200,
        content=b'event: ping\ndata: {"type": "ping"}\n\n'
        b"event: content_block_delta\ndata: " + data + b"\n\n",
    )
    client = Anthropic(
        api_key="unused",
        http_client=httpx2.Client(transport=httpx2.MockTransport(lambda _: response)),
    )
    monkeypatch.setattr(anthropic, "initialize_anthropic_client", lambda **_: client)

    with pytest.raises(ProviderResponseError, match=message) as raised:
        getattr(anthropic, generation)("write music", "claude-sonnet-4-6")

    assert isinstance(raised.value.__cause__, cause)
    assert client.is_closed()


def test_anthropic_rejects_unknown_reasoning_effort():
    with pytest.raises(ValueError, match="Unsupported Anthropic reasoning effort"):
        anthropic._validated_effort("extreme")


@pytest.mark.parametrize("use_thinking", [False, True])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_haiku_5_5_thinking_controls(use_thinking, effort):
    config = music.get_model_info()["models"]["Anthropic"]["claude-haiku-5-5"]
    request: anthropic._AnthropicRequest = {
        "model": "claude-haiku-5-5",
        "max_tokens": 1024,
        "system": [],
        "messages": [],
        "tools": [],
        "stream": True,
        "tool_choice": {"type": "tool", "name": "build_MIDI_loop"},
    }

    anthropic._apply_thinking_params(request, config, use_thinking, effort)

    if use_thinking:
        assert request["thinking"] == {"type": "adaptive"}
        assert request["output_config"] == {"effort": effort}
        assert request["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }
    else:
        assert request["thinking"] == {"type": "disabled"}
        # Omit effort so disabled thinking uses the API's valid medium default.
        assert "output_config" not in request
        assert request["tool_choice"]["type"] == "tool"


# The SDK announces model retirements before the API stops accepting them.
@pytest.mark.filterwarnings("ignore:The model .* is deprecated:DeprecationWarning")
@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize("use_thinking", [False, True])
@pytest.mark.parametrize("model", music.get_model_info()["models"]["Anthropic"])
def test_anthropic_request_is_valid_for_the_sdk_api_version(
    monkeypatch, model, use_thinking, generation
):
    requests = []

    def reject(request):
        requests.append(request)
        return httpx2.Response(400, json={"error": {"message": "captured"}})

    client = Anthropic(
        api_key="unused",
        http_client=httpx2.Client(transport=httpx2.MockTransport(reject)),
    )
    monkeypatch.setattr(anthropic, "initialize_anthropic_client", lambda **_: client)
    model_config = music.get_model_info()["models"]["Anthropic"][model]
    effort_options = model_config.get("effort_options") or []

    with pytest.raises(ProviderRequestError, match="captured"):
        getattr(anthropic, generation)(
            "write a loop",
            model,
            temp=0.4,
            use_thinking=use_thinking,
            effort=effort_options[-1] if effort_options else None,
        )

    assert client.is_closed()
    (request,) = requests
    # A new default API version can remove parameters. Check Core's requests
    # against its changes before updating it here.
    assert request.headers["anthropic-version"] == "2026-10-21"
    body = json.loads(request.content)
    assert body["tool_choice"]["disable_parallel_tool_use"] is True
    # Version 2026-10-21 rejects these on every model.
    assert not {"temperature", "top_p", "top_k"} & body.keys()
