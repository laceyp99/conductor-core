import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("openai")

import httpx2
from openai import OpenAI
from openai.types.responses import Response, ResponseReasoningItem

from conductor_core import ProviderAuthenticationError, ProviderRateLimitError
from conductor_core import models as objects
from conductor_core.providers import openai as openai_api
from conductor_core.providers._variations import VariationCollection


def test_openai_extract_reasoning_ignores_missing_summary():
    response = Response.model_construct(
        output=[ResponseReasoningItem.model_construct(type="reasoning")]
    )

    assert openai_api.extract_reasoning(response) == ""


@pytest.mark.parametrize("model", ["gpt-5.6-sol", "gpt-6-sol", "gpt-6-luna"])
@pytest.mark.parametrize("use_thinking", [False, True])
def test_openai_thinking_selects_supported_effort(
    monkeypatch, model, use_thinking, sample_loop
):
    captured = {}
    response = SimpleNamespace(
        output=[],
        output_parsed=sample_loop,
        usage=SimpleNamespace(
            input_tokens=0,
            output_tokens=0,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )

    def fake_parse(**kwargs):
        captured.update(kwargs)
        return response

    fake_client = SimpleNamespace(
        close=Mock(), responses=SimpleNamespace(parse=fake_parse)
    )
    monkeypatch.setattr(
        openai_api, "initialize_openai_client", lambda api_key: fake_client
    )
    monkeypatch.setattr(
        openai_api.utils, "get_loop_prompt", lambda _bars: "system prompt"
    )

    openai_api.loop_gen(
        "write a loop",
        model,
        use_thinking=use_thinking,
        effort="max",
    )

    assert captured["model"] == model
    assert captured["reasoning"] == {
        "effort": "max" if use_thinking else "none",
        "summary": "auto",
    }
    assert "temperature" not in captured


def test_openai_loop_gen_does_not_write_message_log(monkeypatch, sample_loop):
    response = SimpleNamespace(
        output=[],
        output_parsed=sample_loop,
        usage=SimpleNamespace(
            input_tokens=0,
            output_tokens=0,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )
    fake_client = SimpleNamespace(
        close=Mock(), responses=SimpleNamespace(parse=lambda **kwargs: response)
    )

    monkeypatch.setattr(
        openai_api, "initialize_openai_client", lambda api_key: fake_client
    )
    monkeypatch.setattr(
        openai_api.utils, "get_loop_prompt", lambda _bars: "system prompt"
    )
    save_messages = Mock()
    monkeypatch.setattr(openai_api.utils, "save_messages_to_json", save_messages)

    midi_loop, messages, cost = openai_api.loop_gen("write a loop", "gpt-4o-mini")

    assert isinstance(midi_loop, objects.Loop)
    assert objects.Loop.model_validate_json(messages[-1]["content"]) == midi_loop
    save_messages.assert_not_called()
    assert cost == 0


def test_openai_loop_gen_returns_null_cost_without_usage(monkeypatch, sample_loop):
    response = SimpleNamespace(output=[], output_parsed=sample_loop, usage=None)
    fake_client = SimpleNamespace(
        close=Mock(), responses=SimpleNamespace(parse=lambda **kwargs: response)
    )
    monkeypatch.setattr(
        openai_api, "initialize_openai_client", lambda api_key: fake_client
    )

    midi_loop, messages, cost = openai_api.loop_gen("write a loop", "gpt-4o-mini")

    assert midi_loop == sample_loop
    assert objects.Loop.model_validate_json(messages[-1]["content"]) == sample_loop
    assert cost is None


def test_openai_requests_one_typed_collection(monkeypatch, sample_loop):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "resp",
                "object": "response",
                "created_at": 0,
                "model": "gpt-6-sol",
                "output": [
                    {
                        "id": "rs",
                        "type": "reasoning",
                        "summary": [
                            {"type": "summary_text", "text": "Keep the beat."},
                            {"type": "summary_text", "text": "Change the melody."},
                        ],
                    },
                    {
                        "id": "msg",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "annotations": [],
                                "text": json.dumps(
                                    {"variations": [sample_loop.model_dump()]}
                                ),
                            }
                        ],
                    },
                ],
            },
        )

    client = OpenAI(
        api_key="unused",
        http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    )
    monkeypatch.setattr(openai_api, "initialize_openai_client", lambda **kwargs: client)

    collection, messages, cost, usage = openai_api.variations_gen(
        "brief", "gpt-6-sol", use_thinking=True, effort="high"
    )

    assert len(requests) == 1
    assert requests[0]["text"]["format"]["name"] == VariationCollection.__name__
    assert list(collection.variations) == [sample_loop]
    assert messages[-2:] == [
        {"role": "assistant", "content": "Keep the beat.\nChange the melody.\n"},
        {"role": "assistant", "content": collection.model_dump_json()},
    ]
    assert cost is None
    assert usage is None


def test_openai_client_initialization_normalizes_authentication_error(monkeypatch):
    class OpenAIAuthenticationError(Exception):
        pass

    original = OpenAIAuthenticationError("bad key")

    def fail_client(**kwargs):
        raise original

    monkeypatch.setattr(openai_api, "AuthenticationError", OpenAIAuthenticationError)
    monkeypatch.setattr(openai_api, "OpenAI", fail_client)

    with pytest.raises(ProviderAuthenticationError) as raised:
        openai_api.initialize_openai_client(api_key="test-key")

    assert raised.value.provider == "OpenAI"
    assert raised.value.operation == "client initialization"
    assert raised.value.__cause__ is original


def test_openai_request_normalizes_rate_limit_error(monkeypatch):
    class OpenAIRateLimitError(Exception):
        pass

    original = OpenAIRateLimitError("slow down")
    client = SimpleNamespace(
        close=Mock(),
        responses=SimpleNamespace(
            parse=lambda **kwargs: (_ for _ in ()).throw(original)
        ),
    )
    monkeypatch.setattr(openai_api, "RateLimitError", OpenAIRateLimitError)
    monkeypatch.setattr(openai_api, "initialize_openai_client", lambda **kwargs: client)

    with pytest.raises(ProviderRateLimitError) as raised:
        openai_api.loop_gen("write a loop", "gpt-4o-mini")

    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original
