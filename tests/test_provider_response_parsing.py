import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai_fakes import fake_responses
from pydantic import ValidationError
from thinking_requests import capture_thinking_request

pytest.importorskip("anthropic")
pytest.importorskip("google.genai")
pytest.importorskip("ollama")
pytest.importorskip("openai")

from google.genai.types import Candidate, Content, GenerateContentResponse

from conductor_core import models as objects
from conductor_core import music, routing
from conductor_core.errors import ProviderResponseError
from conductor_core.providers import anthropic as claude_api
from conductor_core.providers import google as gemini_api
from conductor_core.providers import ollama as ollama_api
from conductor_core.providers import openai as openai_api


class _RequestCaptured(Exception):
    """Stop an adapter after it has built its provider request."""


@pytest.mark.parametrize("generate_name", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("provider", "initialize", "provider_name"),
    [
        (openai_api, "initialize_openai_client", "OpenAI"),
        (gemini_api, "initialize_gemini_client", "Google"),
        (claude_api, "initialize_anthropic_client", "Anthropic"),
    ],
)
# 'high' is valid in the SDK vocabulary, but not for this selected model.
@pytest.mark.parametrize("effort_kwargs", [{}, {"effort": "high"}])
def test_direct_cloud_adapter_rejects_effort_not_supported_by_model(
    monkeypatch, provider, initialize, provider_name, generate_name, effort_kwargs
):
    initialize_client = Mock()
    monkeypatch.setattr(provider, initialize, initialize_client)
    monkeypatch.setattr(
        music,
        "get_model_info",
        lambda: {
            "models": {
                provider_name: {
                    "test-model": {
                        "extended_thinking": True,
                        "effort_options": ["low", "medium"],
                        "max_tokens": 1024,
                    }
                }
            }
        },
    )
    with pytest.raises(ValueError, match="Invalid effort") as error:
        getattr(provider, generate_name)(
            prompt="melody", model="test-model", use_thinking=True, **effort_kwargs
        )
    assert str(error.value) == (
        f"Invalid effort {effort_kwargs.get('effort')!r} for test-model. "
        "Expected one of: low, medium"
    )
    initialize_client.assert_not_called()


def _fail_save_messages(*args, **kwargs):
    raise AssertionError("provider adapters should not write message logs")


class _AnthropicStream:
    def __init__(self, events):
        self.events = events
        self.closed = False

    def __iter__(self):
        return iter(self.events)

    def close(self):
        self.closed = True


def _anthropic_completion(payload):
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=50,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    return _AnthropicStream(
        [
            SimpleNamespace(type="message_start", message=SimpleNamespace(usage=usage)),
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="tool_use", name="build_MIDI_loop"),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(partial_json=payload),
            ),
            SimpleNamespace(type="content_block_stop", index=0),
            SimpleNamespace(type="message_stop"),
        ]
    )


def _anthropic_tool_block(index, name, payload):
    midpoint = len(payload) // 2
    return [
        SimpleNamespace(
            type="content_block_start",
            index=index,
            content_block=SimpleNamespace(type="tool_use", name=name, input={}),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=index,
            delta=SimpleNamespace(partial_json=payload[:midpoint]),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=index,
            delta=SimpleNamespace(partial_json=payload[midpoint:]),
        ),
        SimpleNamespace(type="content_block_stop", index=index),
    ]


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
def test_claude_generation_rejects_multiple_tool_calls(
    monkeypatch, generation, sample_loop
):
    tool_name = (
        "build_MIDI_loop" if generation == "loop_gen" else "build_MIDI_variations"
    )
    payload = sample_loop.model_dump()
    if generation == "variations_gen":
        payload = {"variations": [payload]}
    payload_json = json.dumps(payload)
    completion = _AnthropicStream(
        [
            *_anthropic_tool_block(1, tool_name, payload_json),
            *_anthropic_tool_block(3, tool_name, payload_json),
        ]
    )
    client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=lambda **kwargs: completion)
    )
    monkeypatch.setattr(
        claude_api, "initialize_anthropic_client", lambda **kwargs: client
    )

    with pytest.raises(ProviderResponseError, match="multiple tool calls") as raised:
        getattr(claude_api, generation)("write music", "claude-sonnet-4-6")

    assert f"{tool_name} (block index 1)" in str(raised.value)
    assert f"{tool_name} (block index 3)" in str(raised.value)
    assert completion.closed
    client.close.assert_called_once_with()


def test_claude_streaming_preserves_fragmented_tool_json_and_other_blocks(sample_loop):
    tool_name = "build_MIDI_loop"
    payload_json = sample_loop.model_dump_json()
    completion = [
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="thinking"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            index=0,
            delta=SimpleNamespace(thinking="reason"),
        ),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(
            type="content_block_start",
            index=1,
            content_block=SimpleNamespace(type="text"),
        ),
        SimpleNamespace(
            type="content_block_delta", index=1, delta=SimpleNamespace(text="music")
        ),
        SimpleNamespace(type="content_block_stop", index=1),
        *_anthropic_tool_block(2, tool_name, payload_json),
        SimpleNamespace(type="message_stop"),
    ]

    output = claude_api.process_streaming_response(completion, tool_name)

    assert output["loop"] == payload_json
    assert output["thinking_content"] == "reason"
    assert output["text"] == "music"


def test_claude_streaming_rejects_unexpected_tool_name(sample_loop):
    completion = _anthropic_tool_block(4, "other_tool", sample_loop.model_dump_json())

    with pytest.raises(
        ProviderResponseError,
        match=r"unexpected tool other_tool \(block index 4\); expected build_MIDI_loop",
    ):
        claude_api.process_streaming_response(completion, "build_MIDI_loop")


@pytest.mark.parametrize("state", ["not_started", "wrong_index", "stopped"])
def test_claude_streaming_rejects_json_outside_active_tool_block(state):
    block = _anthropic_tool_block(2, "build_MIDI_loop", "{}")
    completion = [] if state == "not_started" else [block[0]]
    if state == "stopped":
        completion.append(block[-1])
    completion.append(
        SimpleNamespace(
            type="content_block_delta",
            index=3 if state == "wrong_index" else 2,
            delta=SimpleNamespace(partial_json="{}"),
        )
    )

    with pytest.raises(
        ProviderResponseError, match="does not belong to an active tool call"
    ):
        claude_api.process_streaming_response(completion, "build_MIDI_loop")


_SONNET_46 = "claude-sonnet-4-6"


def _usage(input_tokens, output_tokens, cache_creation, cache_read, ttl=None):
    counts = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation": cache_creation,
        "cache_read": cache_read,
    }
    if ttl is not None:
        counts["cache_creation_5m"], counts["cache_creation_1h"] = ttl
    return counts


@pytest.mark.parametrize(
    ("model", "usage", "expected_microdollars"),
    [
        pytest.param(
            _SONNET_46, _usage(1000, 200, 300, 400), 7245, id="sonnet-4-6-cache"
        ),
        pytest.param(
            "claude-sonnet-5-5",
            _usage(1000, 200, 300, 400),
            4790,
            id="sonnet-5-5-cache",
        ),
        pytest.param(
            _SONNET_46,
            _usage(1000, 200, 500, 400, ttl=(300, 200)),
            8445,
            id="ttl-specific-rates",
        ),
        pytest.param(_SONNET_46, _usage(0, 0, 500, 0), 1875, id="omitted-ttl-counts"),
        pytest.param(
            _SONNET_46,
            _usage(0, 0, 500, 0, ttl=(100, 200)),
            2325,
            id="ttl-below-aggregate",
        ),
        pytest.param(
            _SONNET_46,
            _usage(0, 0, 500, 0, ttl=(400, 300)),
            2550,
            id="ttl-above-aggregate",
        ),
        pytest.param(
            _SONNET_46,
            _usage(0, 0, 500, 0, ttl=(-100, -200)),
            1875,
            id="negative-ttl-counts",
        ),
        pytest.param(
            _SONNET_46,
            _usage(0, 0, 500, 0, ttl=(None, None)),
            1875,
            id="null-ttl-counts",
        ),
        pytest.param(
            _SONNET_46,
            _usage(-100, -100, -100, -100, ttl=(50, 50)),
            0,
            id="negative-usage",
        ),
    ],
)
def test_claude_calc_price(model, usage, expected_microdollars):
    price = claude_api.calc_price(model, usage)
    assert price == pytest.approx(expected_microdollars / 1_000_000, rel=1e-6, abs=0)


def test_claude_calc_price_returns_none_for_unknown_model():
    assert claude_api.calc_price("not-a-model", _usage(1, 1, 0, 0)) is None


def test_claude_calc_price_tolerates_missing_cache_rates(monkeypatch):
    cost = {"input": 3.00, "output": 15.00}
    monkeypatch.setattr(
        claude_api.utils,
        "get_model_info",
        lambda: {"models": {"Anthropic": {"test-model": {"cost": cost}}}},
    )
    price = claude_api.calc_price("test-model", _usage(1000, 200, 300, 400))
    assert price == pytest.approx((1000 * 3 + 200 * 15) / 1_000_000)


def test_claude_streaming_usage_preserves_cache_creation_ttl_breakdown():
    message_usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=0,
        cache_creation_input_tokens=70,
        cache_read_input_tokens=30,
        cache_creation=SimpleNamespace(
            ephemeral_5m_input_tokens=40,
            ephemeral_1h_input_tokens=30,
        ),
    )
    delta_usage = SimpleNamespace(
        output_tokens=20,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
        cache_creation=None,
    )
    completion = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=message_usage),
        ),
        SimpleNamespace(type="message_delta", usage=delta_usage),
        SimpleNamespace(type="message_stop"),
    ]

    output = claude_api.process_streaming_response(completion)

    assert output["input_tokens"] == 100
    assert output["output_tokens"] == 20
    assert output["cache_creation"] == 70
    assert output["cache_creation_5m"] == 40
    assert output["cache_creation_1h"] == 30
    assert output["cache_read"] == 30


def test_claude_streaming_usage_replaces_cumulative_message_delta_totals():
    anthropic_types = pytest.importorskip("anthropic.types")
    start_usage = anthropic_types.Usage(
        input_tokens=25,
        output_tokens=1,
        cache_creation_input_tokens=1000,
        cache_read_input_tokens=2000,
        cache_creation=anthropic_types.CacheCreation(
            ephemeral_5m_input_tokens=600,
            ephemeral_1h_input_tokens=400,
        ),
    )
    delta_usage = anthropic_types.MessageDeltaUsage(
        input_tokens=25,
        output_tokens=150,
        cache_creation_input_tokens=1000,
        cache_read_input_tokens=2000,
    )
    completion = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=start_usage),
        ),
        SimpleNamespace(type="message_delta", usage=delta_usage),
        SimpleNamespace(type="message_stop"),
    ]

    output = claude_api.process_streaming_response(completion)

    assert output["input_tokens"] == 25
    assert output["output_tokens"] == 150
    assert output["cache_creation"] == 1000
    assert output["cache_creation_5m"] == 600
    assert output["cache_creation_1h"] == 400
    assert output["cache_read"] == 2000


def test_claude_streaming_usage_keeps_baseline_when_delta_omits_fields():
    start_usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=1,
        cache_creation_input_tokens=70,
        cache_read_input_tokens=30,
        cache_creation=None,
    )
    delta_usage = SimpleNamespace(output_tokens=20)
    completion = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=start_usage),
        ),
        SimpleNamespace(type="message_delta", usage=delta_usage),
        SimpleNamespace(type="message_stop"),
    ]

    output = claude_api.process_streaming_response(completion)

    assert output["input_tokens"] == 100
    assert output["output_tokens"] == 20
    assert output["cache_creation"] == 70
    assert output["cache_read"] == 30


def test_gemini_process_output_rejects_empty_candidates():
    response = GenerateContentResponse(candidates=[])

    with pytest.raises(ProviderResponseError, match="did not include any candidates"):
        gemini_api.process_output(response)


def test_gemini_process_output_rejects_missing_parts():
    response = GenerateContentResponse(
        candidates=[Candidate(content=Content(parts=[]))]
    )

    with pytest.raises(
        ProviderResponseError, match="did not include generated content parts"
    ):
        gemini_api.process_output(response)


def test_claude_loop_gen_omits_cache_control_for_short_system_prompt(
    monkeypatch, sample_loop
):
    captured = {}
    payload = sample_loop.model_dump_json()

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _anthropic_completion(payload)

    fake_client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=fake_create)
    )
    monkeypatch.setattr(
        claude_api, "initialize_anthropic_client", lambda api_key: fake_client
    )
    monkeypatch.setattr(
        claude_api.utils, "get_loop_prompt", lambda _bars: "short system prompt"
    )
    monkeypatch.setattr(claude_api.utils, "save_messages_to_json", _fail_save_messages)

    midi_loop, messages, cost = claude_api.loop_gen(
        "write a loop",
        "claude-sonnet-4-6",
    )

    assert isinstance(midi_loop, objects.Loop)
    assert "cache_control" not in captured["system"][0]
    assert messages[0] == {"role": "system", "content": "short system prompt"}
    assert cost is not None
    assert cost > 0


def test_claude_loop_gen_adds_cache_control_for_large_system_prompt(
    monkeypatch, sample_loop
):
    captured = {}
    payload = sample_loop.model_dump_json()

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _anthropic_completion(payload)

    fake_client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=fake_create)
    )
    long_prompt = "x" * claude_api.ANTHROPIC_CACHE_CONTROL_MIN_CHARS
    monkeypatch.setattr(
        claude_api, "initialize_anthropic_client", lambda api_key: fake_client
    )
    monkeypatch.setattr(claude_api.utils, "get_loop_prompt", lambda _bars: long_prompt)
    monkeypatch.setattr(claude_api.utils, "save_messages_to_json", _fail_save_messages)

    claude_api.loop_gen("write a loop", "claude-sonnet-4-6")

    assert captured["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_claude_opus_5_uses_adaptive_thinking_and_effort(monkeypatch):
    request = capture_thinking_request(
        "Anthropic",
        "claude-opus-5",
        "loop",
        monkeypatch,
        use_thinking=True,
        effort="max",
    )
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "max"}
    assert "temperature" not in request
    assert request["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }


_ANTHROPIC_ALWAYS_ON_MODELS = [
    model
    for model, model_config in music.get_model_info()["models"]["Anthropic"].items()
    if model_config.get("always_on_adaptive_thinking")
]


@pytest.mark.parametrize("generation", ["loop", "variations"])
@pytest.mark.parametrize("model", music.get_model_info()["models"]["Anthropic"])
def test_claude_output_tool_uses_a_supported_strict_schema(
    monkeypatch, model, generation
):
    request = capture_thinking_request("Anthropic", model, generation, monkeypatch)
    (tool,) = request["tools"]
    assert tool["strict"] is True

    # The API rejects strict schemas with numeric ranges or open objects.
    schemas = [tool["input_schema"], *tool["input_schema"]["$defs"].values()]
    for schema in schemas:
        # Newer SDKs omit "type" from enum-only definitions.
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
        for field in [schema, *schema.get("properties", {}).values()]:
            assert not {"minimum", "maximum"} & field.keys()


@pytest.mark.parametrize("use_thinking", [False, True])
def test_claude_variations_ask_for_the_tool_only_when_it_is_not_forced(
    monkeypatch, use_thinking
):
    request = capture_thinking_request(
        "Anthropic",
        "claude-opus-5",
        "variations",
        monkeypatch,
        use_thinking=use_thinking,
        effort="low",
    )
    system_text = " ".join(block["text"] for block in request["system"])
    assert ("build_MIDI_variations" in system_text) is use_thinking


@pytest.mark.parametrize("started_tool_call", [False, True])
def test_claude_streaming_rejects_output_that_never_matched_the_schema(
    started_tool_call,
):
    # The API can omit the tool call or leave its block open and cut short.
    completion = [
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="schema_enforcement_failed"),
            usage=SimpleNamespace(output_tokens=20),
        ),
        SimpleNamespace(type="message_stop"),
    ]
    if started_tool_call:
        completion = [
            *_anthropic_tool_block(0, "build_MIDI_loop", '{"Bar_1": {')[:-1],
            *completion,
        ]

    with pytest.raises(ProviderResponseError, match="schema_enforcement_failed"):
        claude_api.process_streaming_response(completion, "build_MIDI_loop")


@pytest.mark.parametrize("generation", ["loop", "variations"])
@pytest.mark.parametrize("use_thinking", [False, True])
@pytest.mark.parametrize("model", _ANTHROPIC_ALWAYS_ON_MODELS)
def test_claude_always_on_thinking_never_forces_the_output_tool(
    monkeypatch, model, use_thinking, generation
):
    request = capture_thinking_request(
        "Anthropic",
        model,
        generation,
        monkeypatch,
        use_thinking=use_thinking,
        effort="max",
    )
    assert request["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }
    if use_thinking:
        assert request["output_config"] == {"effort": "max"}


def test_claude_sonnet_5_5_thinking_off_uses_between_tools(monkeypatch):
    request = capture_thinking_request(
        "Anthropic",
        "claude-sonnet-5-5",
        "loop",
        monkeypatch,
        use_thinking=False,
        effort="max",
    )
    assert request["thinking"] == {"type": "between_tools"}
    assert request["output_config"] == {"effort": "low"}
    assert request["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }
    assert "extra_body" not in request


_ANTHROPIC_THINKING_OPTIONAL_MODELS = [
    model
    for model, model_config in music.get_model_info()["models"]["Anthropic"].items()
    if not model_config.get("always_on_adaptive_thinking")
]


@pytest.mark.parametrize("generation", ["loop", "variations"])
@pytest.mark.parametrize("model", _ANTHROPIC_THINKING_OPTIONAL_MODELS)
def test_claude_thinking_off_always_forces_the_output_tool(
    monkeypatch, model, generation
):
    request = capture_thinking_request(
        "Anthropic", model, generation, monkeypatch, use_thinking=False
    )
    assert request["tool_choice"] == {
        "type": "tool",
        "name": request["tools"][0]["name"],
        "disable_parallel_tool_use": True,
    }
    assert request.get("thinking", {"type": "disabled"}) == {"type": "disabled"}


def test_gemini_disabled_thinking_uses_lowest_effort(monkeypatch):
    request = capture_thinking_request(
        "Google",
        "gemini-3.8-flash",
        "loop",
        monkeypatch,
        use_thinking=False,
        effort="high",
    )
    assert request["config"]["thinking_config"].thinking_level.value == "LOW"
    assert "response_schema" not in request["config"]
    assert request["config"]["response_json_schema"] == (
        objects.Loop.model_json_schema()
    )


@pytest.mark.parametrize(
    ("use_thinking", "expected_budget"),
    [(False, 0), (True, -1)],
)
def test_gemini_budget_thinking_uses_metadata_bounds(
    monkeypatch, use_thinking, expected_budget
):
    # No catalog Gemini model uses budget thinking now, so this one is made up.
    model_info = {
        "models": {
            "Google": {
                "gemini-budget-test": {
                    "extended_thinking": True,
                    "thinking_off": "disabled",
                    "min_thinking_budget": 0,
                    "max_thinking_budget": -1,
                    "max_tokens": 65536,
                }
            }
        }
    }
    monkeypatch.setattr(gemini_api.utils, "get_model_info", lambda: model_info)
    request = capture_thinking_request(
        "Google",
        "gemini-budget-test",
        "loop",
        monkeypatch,
        use_thinking=use_thinking,
    )
    assert request["config"]["thinking_config"].thinking_budget == expected_budget


@pytest.mark.parametrize("use_thinking", [False, True, None])
def test_claude_budget_thinking_respects_toggle(monkeypatch, use_thinking):
    request = capture_thinking_request(
        "Anthropic", "claude-haiku-4-5", "loop", monkeypatch, use_thinking=use_thinking
    )
    if use_thinking:
        assert request["thinking"] == {
            "type": "enabled",
            "budget_tokens": 59000,
        }
    else:
        assert "thinking" not in request


@pytest.mark.parametrize("generate_name", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("adapter", "initializer", "model"),
    [
        (openai_api, "initialize_openai_client", "gpt-6-astra"),
        (gemini_api, "initialize_gemini_client", "gemini-3.8-flash"),
        (claude_api, "initialize_anthropic_client", "claude-sonnet-5-5"),
    ],
)
@pytest.mark.parametrize("use_thinking", [False, None])
def test_direct_disabled_thinking_ignores_invalid_effort(
    monkeypatch, generate_name, adapter, initializer, model, use_thinking
):
    captured = {}

    def capture_request(**kwargs):
        captured.update(kwargs)
        raise _RequestCaptured

    client = SimpleNamespace(
        close=Mock(),
        responses=fake_responses(capture_request),
        models=SimpleNamespace(generate_content=capture_request),
        messages=SimpleNamespace(create=capture_request),
    )
    monkeypatch.setattr(adapter, initializer, lambda **kwargs: client)

    with pytest.raises(_RequestCaptured):
        getattr(adapter, generate_name)(
            "prompt", model, use_thinking=use_thinking, effort="unsupported"
        )

    if adapter is openai_api:
        assert captured["reasoning"]["effort"] == "low"
    elif adapter is gemini_api:
        assert captured["config"]["thinking_config"].thinking_level.value == "LOW"
    else:
        assert captured["output_config"] == {"effort": "low"}


def test_ollama_loop_gen_accepts_missing_thinking(monkeypatch, sample_loop):
    payload = sample_loop.model_dump_json()
    completion = SimpleNamespace(message=SimpleNamespace(content=payload))
    fake_client = SimpleNamespace(close=Mock(), chat=lambda **kwargs: completion)

    monkeypatch.setattr(
        ollama_api, "initialize_ollama_client", lambda host_address=None: fake_client
    )
    monkeypatch.setattr(
        ollama_api.utils, "get_loop_prompt", lambda _bars: "system prompt"
    )
    monkeypatch.setattr(ollama_api.utils, "save_messages_to_json", _fail_save_messages)

    midi_loop, messages, cost = ollama_api.loop_gen(
        "write a loop", "llama3", model_capabilities={"extended_thinking": False}
    )

    assert isinstance(midi_loop, objects.Loop)
    assert objects.Loop.model_validate_json(messages[-1]["content"]) == midi_loop
    assert cost == 0


@pytest.mark.parametrize("bars", [8, 16])
def test_ollama_loop_gen_requests_and_parses_longer_loops(monkeypatch, bars):
    payload = {f"Bar_{n}": {"num": n, "notes": []} for n in range(1, bars + 1)}
    message = SimpleNamespace(content=json.dumps(payload))
    chat = Mock(return_value=SimpleNamespace(message=message))
    monkeypatch.setattr(
        ollama_api,
        "initialize_ollama_client",
        lambda host_address=None: SimpleNamespace(close=Mock(), chat=chat),
    )

    loop, _, _ = ollama_api.loop_gen(
        "write a loop",
        "llama3",
        model_capabilities={"extended_thinking": False},
        loop_type=objects.LOOP_TYPES[bars],
    )

    request = chat.call_args.kwargs
    assert loop.bar_count == bars
    assert f"Bar_{bars}" in request["format"]["required"]
    assert f"by the end of bar {bars}." in request["messages"][0]["content"]

    message.content = json.dumps({"variations": [payload, payload]})
    collection, *_ = ollama_api.variations_gen(
        "write loops",
        "llama3",
        model_capabilities={"extended_thinking": False},
        loop_type=objects.LOOP_TYPES[bars],
    )

    request = chat.call_args.kwargs
    assert [loop.bar_count for loop in collection.variations] == [bars, bars]
    assert f"Bar_{bars}" in request["format"]["$defs"][f"Loop{bars}"]["required"]
    assert f"beyond the end of bar {bars}." in request["messages"][0]["content"]


def test_gemini_loop_gen_omits_unsupported_temperature(monkeypatch):
    request = capture_thinking_request(
        "Google",
        "gemini-3.8-flash",
        "loop",
        monkeypatch,
        temp=0.7,
        use_thinking=True,
        effort="medium",
    )
    assert "temperature" not in request["config"]
    assert request["config"]["thinking_config"].thinking_level.value == "MEDIUM"


@pytest.mark.parametrize(
    ("provider", "initializer", "model"),
    [
        (openai_api, "initialize_openai_client", "gpt-4o-mini"),
        (gemini_api, "initialize_gemini_client", "gemini-3.8-flash"),
        (claude_api, "initialize_anthropic_client", "claude-sonnet-4-6"),
    ],
)
def test_provider_loop_gen_propagates_client_initialization_type_errors(
    monkeypatch, provider, initializer, model
):
    def raise_type_error(*, api_key):
        assert api_key == "injected-key"
        raise TypeError("client initialization failed")

    monkeypatch.setattr(provider, initializer, raise_type_error)

    with pytest.raises(TypeError, match="client initialization failed"):
        provider.loop_gen("write a loop", model, api_key="injected-key")


def test_ollama_loop_gen_rejects_missing_content(monkeypatch):
    completion = SimpleNamespace(message=SimpleNamespace())
    fake_client = SimpleNamespace(close=Mock(), chat=lambda **kwargs: completion)

    monkeypatch.setattr(
        ollama_api, "initialize_ollama_client", lambda host_address=None: fake_client
    )
    monkeypatch.setattr(
        ollama_api.utils, "get_loop_prompt", lambda _bars: "system prompt"
    )

    with pytest.raises(
        ProviderResponseError, match="did not include generated content"
    ):
        ollama_api.loop_gen(
            "write a loop", "llama3", model_capabilities={"extended_thinking": False}
        )


def test_claude_unsupported_thinking_warns_once(monkeypatch, caplog):
    model_info = {
        "models": {
            "OpenAI": {},
            "Google": {},
            "Anthropic": {
                "claude-test": {
                    "extended_thinking": False,
                    "max_tokens": 1024,
                    "rate_limits": {"RPM": 1, "TPM": None, "RPD": None},
                }
            },
        }
    }
    monkeypatch.setattr(routing, "get_model_info", lambda: model_info)
    monkeypatch.setattr(claude_api.utils, "get_model_info", lambda: model_info)
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        raise _RequestCaptured

    fake_client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=fake_create)
    )
    monkeypatch.setattr(
        claude_api, "initialize_anthropic_client", lambda **kwargs: fake_client
    )

    with caplog.at_level(logging.WARNING), pytest.raises(_RequestCaptured):
        routing.generate_midi(
            "claude-test", "prompt", provider="Anthropic", use_thinking=True
        )

    warnings = [r for r in caplog.records if "extended thinking" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].name == "conductor_core.routing"
    assert "thinking" not in calls[0]


def test_gemini_loop_gen_returns_null_cost_without_usage(monkeypatch, sample_loop):
    payload = sample_loop.model_dump_json()
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text=payload, thought=False)]
                )
            )
        ],
        usage_metadata=None,
    )
    fake_client = SimpleNamespace(
        close=Mock(), models=SimpleNamespace(generate_content=lambda **kwargs: response)
    )
    monkeypatch.setattr(
        gemini_api, "initialize_gemini_client", lambda api_key: fake_client
    )

    midi_loop, messages, cost = gemini_api.loop_gen(
        "write a loop", "gemini-3.8-flash", use_thinking=False, effort="high"
    )

    assert isinstance(midi_loop, objects.Loop)
    assert messages[-1] == {"role": "assistant", "content": payload}
    assert cost is None


def test_claude_loop_gen_returns_null_cost_without_usage(monkeypatch, sample_loop):
    payload = sample_loop.model_dump_json()
    completion = _anthropic_completion(payload)
    completion.events = [
        event for event in completion.events if event.type != "message_start"
    ]
    fake_client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=lambda **kwargs: completion)
    )
    monkeypatch.setattr(
        claude_api, "initialize_anthropic_client", lambda api_key: fake_client
    )

    midi_loop, messages, cost = claude_api.loop_gen("write a loop", "claude-sonnet-4-6")

    assert isinstance(midi_loop, objects.Loop)
    assert messages[-1] == {"role": "assistant", "content": payload}
    assert cost is None


def _invalid_loop_json(loop):
    data = loop.model_dump()
    bar = next(name for name in data if name.startswith("Bar_"))
    data[bar]["notes"][0]["pitch"] = "Bm"
    return json.dumps(data)


def _fake_openai(payload):
    def parse(**kwargs):
        # The SDK validates the JSON against text_format inside parse().
        return objects.Loop.model_validate_json(payload)

    return SimpleNamespace(close=Mock(), responses=fake_responses(parse))


def _fake_gemini(payload):
    part = SimpleNamespace(text=payload, thought=False)
    response = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        usage_metadata=None,
    )
    return SimpleNamespace(
        close=Mock(), models=SimpleNamespace(generate_content=lambda **kwargs: response)
    )


def _fake_claude(payload):
    completion = _anthropic_completion(payload)
    return SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=lambda **kwargs: completion)
    )


def _fake_ollama(payload):
    completion = SimpleNamespace(message=SimpleNamespace(content=payload))
    return SimpleNamespace(close=Mock(), chat=lambda **kwargs: completion)


@pytest.mark.parametrize(
    ("adapter", "initializer", "fake_client", "kwargs"),
    [
        (openai_api, "initialize_openai_client", _fake_openai, {"model": "gpt-5.5"}),
        (
            gemini_api,
            "initialize_gemini_client",
            _fake_gemini,
            {"model": "gemini-3.8-flash", "use_thinking": False, "effort": "high"},
        ),
        (
            claude_api,
            "initialize_anthropic_client",
            _fake_claude,
            {"model": "claude-sonnet-4-6"},
        ),
        (
            ollama_api,
            "initialize_ollama_client",
            _fake_ollama,
            {"model": "llama3", "model_capabilities": {"extended_thinking": False}},
        ),
    ],
    ids=["openai", "google", "anthropic", "ollama"],
)
def test_invalid_model_music_raises_response_error(
    monkeypatch, sample_loop, adapter, initializer, fake_client, kwargs
):
    client = fake_client(_invalid_loop_json(sample_loop))
    monkeypatch.setattr(adapter, initializer, lambda **_: client)

    with pytest.raises(ProviderResponseError, match="not a valid Loop") as raised:
        adapter.loop_gen("write a loop", **kwargs)

    assert raised.value.operation == "response"
    assert isinstance(raised.value.__cause__, ValidationError)
