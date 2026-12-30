"""Check OpenRouter requests and errors through the real OpenAI SDK."""

import json
import traceback

import pytest

pytest.importorskip("openai")

import httpx2
import openai

from conductor_core import ProviderCredentials, routing
from conductor_core.errors import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
)
from conductor_core.providers import openai as openai_api

# Packaged models covering each reasoning style.
EFFORTS = "qwen/qwen4-35b-a3b"  # none, low, high, xhigh
ALWAYS_ON = "z-ai/glm-5.3-flash"  # low, high, max
TOGGLE = "nvidia/nemotron-3.5-lightning"  # on/off only
MODEL = EFFORTS
CREDENTIALS = ProviderCredentials(openrouter_api_key="router-key")


@pytest.fixture
def server(monkeypatch, sample_loop):
    """Answer SDK requests locally and record them."""

    class Server:
        output = sample_loop.model_dump_json()
        generation_status = 200
        incomplete = False

        def __init__(self):
            self.requests = []
            self.error_body = {"error": {"message": "try later"}}

        @property
        def body(self):
            return json.loads(self.requests[-1].content)

        def __call__(self, request):
            self.requests.append(request)
            if self.generation_status != 200:
                return httpx2.Response(self.generation_status, json=self.error_body)
            message = {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": self.output, "annotations": []}
                ],
            }
            thought = {
                "id": "rs",
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "thinking aloud"}],
            }
            if self.incomplete:
                return httpx2.Response(
                    200,
                    json={
                        "id": "resp",
                        "object": "response",
                        "created_at": 0,
                        "model": MODEL,
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "output": [thought],
                    },
                )
            return httpx2.Response(
                200,
                json={
                    "id": "resp",
                    "object": "response",
                    "created_at": 0,
                    "model": MODEL,
                    "output": [thought, message],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 20,
                        "total_tokens": 30,
                        "cost": 0.0125,
                    },
                },
            )

    server = Server()
    monkeypatch.setattr(
        openai_api,
        "OpenAI",
        lambda **kwargs: openai.OpenAI(
            **kwargs,
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
        ),
    )
    return server


def generate(model=MODEL, **options):
    options.setdefault("provider_credentials", CREDENTIALS)
    return routing.generate_midi(
        model, "write a loop", provider="OpenRouter", **options
    )


@pytest.mark.parametrize(
    ("model", "use_thinking", "effort", "expected"),
    [
        (EFFORTS, False, "high", {"effort": "none", "summary": "auto"}),
        (EFFORTS, True, "high", {"effort": "high", "summary": "auto"}),
        (ALWAYS_ON, True, "max", {"effort": "max", "summary": "auto"}),
        (TOGGLE, True, None, {"enabled": True, "summary": "auto"}),
    ],
)
def test_request_carries_reasoning_and_requires_parameter_support(
    server, monkeypatch, model, use_thinking, effort, expected
):
    monkeypatch.setenv("OPENAI_ORG_ID", "openai-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "openai-project")

    result = generate(model, temp=0.4, use_thinking=use_thinking, effort=effort)

    request = server.requests[-1]
    assert result.provider == "OpenRouter"
    assert str(request.url) == "https://openrouter.ai/api/v1/responses"
    assert request.headers["authorization"] == "Bearer router-key"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
    assert server.body["model"] == model
    assert server.body["provider"] == {"require_parameters": True}
    assert server.body["text"]["format"]["type"] == "json_schema"
    assert server.body.get("reasoning") == expected
    assert server.body["temperature"] == 0.4


def test_result_uses_openrouter_cost_and_reasoning_text(server, sample_loop):
    result = generate()

    assert result.loop == sample_loop
    assert result.cost == 0.0125
    assert [message["role"] for message in result.messages] == [
        "system",
        "user",
        "assistant",
        "assistant",
    ]
    assert result.messages[2]["content"] == "thinking aloud"


def test_variations_return_usage_and_cost(server, sample_loop):
    server.output = json.dumps({"variations": [sample_loop.model_dump()] * 2})

    result = routing.generate_variations(
        MODEL,
        "write loops",
        2,
        provider_credentials=CREDENTIALS,
        provider="OpenRouter",
    )

    assert result.variations == (sample_loop, sample_loop)
    assert result.usage is not None
    assert (result.usage.total_tokens, result.cost) == (30, 0.0125)


@pytest.mark.parametrize("effort", ["hgih", None])
def test_unlisted_effort_fails_before_any_request(server, effort):
    with pytest.raises(ValueError, match="Expected one of: none, low, high, xhigh"):
        generate(use_thinking=True, effort=effort)

    assert server.requests == []


def test_missing_key_fails_before_any_request(server, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ProviderAuthenticationError, match="OPENROUTER_API_KEY"):
        generate(provider_credentials=ProviderCredentials())

    assert server.requests == []


@pytest.mark.parametrize(
    ("error", "message"),
    [({"message": "try later"}, "try later"), ("unexpected shape", "HTTP 400")],
)
def test_errors_hide_the_account_user_id(server, error, message):
    server.generation_status = 400
    server.error_body = {"error": error, "user_id": "user_private"}

    with pytest.raises(ProviderRequestError) as raised:
        generate()

    assert str(raised.value) == f"OpenRouter request failed: {message}"
    printed = "".join(traceback.format_exception(raised.value))
    assert "user_private" not in printed


def test_generation_failures_name_openrouter(server):
    server.generation_status = 429
    with pytest.raises(ProviderRateLimitError) as raised:
        generate()
    assert raised.value.provider == "OpenRouter"

    server.generation_status = 200
    server.output = "```json\nnot a loop\n```"
    with pytest.raises(ProviderResponseError) as raised:
        generate()
    assert raised.value.provider == "OpenRouter"


def test_token_limit_error_says_why(server):
    server.incomplete = True

    with pytest.raises(ProviderResponseError, match="output token limit"):
        generate()


@pytest.mark.parametrize("bars", [8, 16])
def test_longer_loops_are_requested_and_parsed(server, bars):
    payload = {f"Bar_{n}": {"num": n, "notes": []} for n in range(1, bars + 1)}
    server.output = json.dumps(payload)

    result = routing.generate_midi(
        MODEL,
        "write a loop",
        provider="OpenRouter",
        provider_credentials=CREDENTIALS,
        bars=bars,
    )

    assert result.loop.bar_count == bars
    assert f"Bar_{bars}" in server.body["text"]["format"]["schema"]["required"]
    assert f"by the end of bar {bars}." in server.body["instructions"]

    server.output = json.dumps({"variations": [payload, payload]})
    batch = routing.generate_variations(
        MODEL,
        "write loops",
        2,
        provider="OpenRouter",
        provider_credentials=CREDENTIALS,
        bars=bars,
    )

    assert [loop.bar_count for loop in batch.variations] == [bars, bars]
    schema = server.body["text"]["format"]["schema"]
    assert f"Bar_{bars}" in schema["$defs"][f"Loop{bars}"]["required"]
    assert f"beyond the end of bar {bars}." in server.body["instructions"]
