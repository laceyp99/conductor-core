"""Loop lengths sent through the real provider SDKs and exported to MIDI."""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from mido import MidiFile

from conductor_core import (
    EngineConfig,
    GenerationRequest,
    LoopGenerationEngine,
    VariationBatchResult,
    VariationGenerationRequest,
    music,
    routing,
)
from conductor_core.errors import ProviderResponseError
from conductor_core.models import LOOP_TYPES, Loop

MODELS = {
    "OpenAI": "gpt-6.1-terra",
    "Google": "gemini-3.8-flash",
    "Anthropic": "claude-sonnet-5-6",
}

WORDS = {4: "four", 8: "eight", 16: "sixteen"}


def _payload(bars, last_duration=16):
    def note(number):
        return {
            "pitch": "C",
            "octave": 4,
            "velocity": 90,
            "time": {
                "start_beat": 1,
                "duration": last_duration if number == bars else 16,
            },
        }

    return json.dumps(
        {
            f"Bar_{n}": {"num": n, "chords": [], "notes": [note(n)]}
            for n in range(1, bars + 1)
        }
    )


def _gemini_loop(loop):
    """Return a 16-bar loop as the bar list Gemini is asked for."""
    return {"bars": list(loop.values())} if len(loop) > 8 else loop


def _reply(provider, payload, tool="build_MIDI_loop"):
    """Return the HTTP reply each provider sends for this model output."""
    if provider == "OpenAI":
        return {
            "id": "r",
            "object": "response",
            "created_at": 0,
            "model": "m",
            "status": "completed",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": payload, "annotations": []}
                    ],
                }
            ],
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 1000,
                "total_tokens": 2000,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
    if provider == "Google":
        data = json.loads(payload)
        if "variations" in data:
            data["variations"] = [_gemini_loop(loop) for loop in data["variations"]]
        payload = json.dumps(_gemini_loop(data))
        return {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": payload}]}}
            ],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 1000,
                "totalTokenCount": 2000,
            },
        }
    usage = {"input_tokens": 1000, "output_tokens": 1000}
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": usage,
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "t",
                "name": tool,
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": payload},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": usage,
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


@pytest.fixture
def generate(monkeypatch, tmp_path):
    """Run one engine generation against a fake network and record the request."""
    httpx2 = pytest.importorskip("httpx2")
    openai = pytest.importorskip("openai")
    anthropic = pytest.importorskip("anthropic")
    genai = pytest.importorskip("google.genai")
    from conductor_core.providers import anthropic as claude_api
    from conductor_core.providers import google as gemini_api
    from conductor_core.providers import openai as openai_api

    def run(provider, bars, payload, *, direct=False, count=None, **options):
        sent = {}
        tool = "build_MIDI_variations" if count else "build_MIDI_loop"

        def handler(request):
            sent["body"] = request.content.decode()
            reply = _reply(provider, payload, tool)
            if isinstance(reply, str):
                return httpx2.Response(
                    200, text=reply, headers={"content-type": "text/event-stream"}
                )
            return httpx2.Response(200, json=reply)

        http = httpx2.Client(transport=httpx2.MockTransport(handler))
        monkeypatch.setattr(
            openai_api,
            "initialize_openai_client",
            lambda **_: openai.OpenAI(api_key="x", http_client=http),
        )
        monkeypatch.setattr(
            claude_api,
            "initialize_anthropic_client",
            lambda **_: anthropic.Anthropic(api_key="x", http_client=http),
        )
        monkeypatch.setattr(
            gemini_api,
            "initialize_gemini_client",
            lambda **_: genai.Client(
                api_key="x", http_options=genai.types.HttpOptions(httpx_client=http)
            ),
        )
        if direct:
            args = {"provider": provider, "bars": bars}
            if count:
                result = routing.generate_variations(
                    MODELS[provider], "test", count, **args
                )
            else:
                result = routing.generate_midi(MODELS[provider], "test", **args)
            return SimpleNamespace(result=result, error=None, **sent)
        engine = LoopGenerationEngine(EngineConfig.from_defaults(tmp_path))
        request_type: Any = GenerationRequest
        send: Any = engine.generate
        if count:
            request_type = VariationGenerationRequest
            send = engine.generate_variations
            options["count"] = count
        request = request_type(
            key="C",
            scale="major",
            description="test",
            provider=provider,
            model=MODELS[provider],
            use_thinking=True,
            effort="low",
            bars=bars,
            **options,
        )
        try:
            return SimpleNamespace(result=send(request), error=None, **sent)
        except ProviderResponseError as exc:
            return SimpleNamespace(result=None, error=exc, body=sent["body"])

    return run


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("bars", LOOP_TYPES)
def test_requested_length_survives_request_and_midi_export(generate, provider, bars):
    run = generate(provider, bars, _payload(bars))

    if (provider, bars) == ("Google", 16):
        assert "Exactly 16 bars" in run.body
    else:
        assert f"Bar_{bars}" in run.body
    assert f"Bar_{bars + 1}" not in run.body
    if bars > 4:
        lowered = run.body.lower()
        assert not any(
            text in lowered
            for text in ("four bar loop", "four-bar loop", "e.g. 1-4)", "bar 4")
        )
    midi = MidiFile(run.result.midi_path)
    assert sum(message.time for message in midi.tracks[0]) == (
        bars * 4 * midi.ticks_per_beat
    )
    notes = [m for m in midi.tracks[0] if m.type == "note_on" and m.velocity]
    assert len(notes) == bars
    assert run.result.warnings == []


@pytest.mark.parametrize("provider", MODELS)
def test_note_past_the_end_of_a_long_loop_is_rejected(generate, provider):
    run = generate(provider, 16, _payload(16, last_duration=17))

    assert "sixteen-bar loop boundary" in str(run.error)


@pytest.mark.parametrize("bars", [8, 16])
def test_long_loop_with_a_silent_second_half_warns(generate, bars):
    payload = json.loads(_payload(bars))
    for number in range(bars // 2 + 1, bars + 1):
        payload[f"Bar_{number}"]["notes"] = []

    run = generate("OpenAI", bars, json.dumps(payload))

    [warning] = run.result.warnings
    assert f"No notes start in bars {bars // 2 + 1}-{bars}." in warning


@pytest.mark.parametrize("count", [None, 2])
def test_length_is_stated_only_in_the_packaged_system_prompt(generate, count):
    payload = _batch(_payload(16), _payload(16)) if count else _payload(16)
    packaged = json.loads(generate("OpenAI", 16, payload, count=count).body)
    custom = json.loads(
        generate(
            "OpenAI", 16, payload, count=count, prompt_override="Write a melody."
        ).body
    )

    assert "set the loop length to 16 bars" in packaged["instructions"]
    assert "16" not in packaged["input"]
    assert custom["instructions"] == "Write a melody."
    assert custom["input"] == packaged["input"]


@pytest.mark.parametrize("bars", LOOP_TYPES)
@pytest.mark.parametrize("load", [music.get_loop_prompt, music.get_variation_prompt])
def test_packaged_prompts_fill_every_placeholder(load, bars):
    prompt = load(bars)

    assert "{bar" not in prompt
    assert "{long" not in prompt
    assert ("set the loop length" in prompt) is (bars != 4)


@pytest.mark.parametrize("returned", [15, 17])
def test_gemini_bar_list_must_be_complete(generate, returned):
    run = generate("Google", 16, _payload(returned))

    assert f"returned {returned} bars; expected 16" in str(run.error)


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("bars", [8, 16])
def test_direct_routing_defaults_to_a_prompt_for_the_length(generate, provider, bars):
    run = generate(provider, bars, _payload(bars), direct=True)

    assert run.result.loop.bar_count == bars
    assert f"consists of {WORDS[bars]} bars (Loop)" in run.body
    assert f"by the end of bar {bars}." in run.body


def test_default_request_is_four_bars():
    assert GenerationRequest("C", "major", "x", "gpt-4.1", provider="OpenAI").bars == 4
    assert LOOP_TYPES[4] is Loop
    assert "consists of four bars (Loop)" in music.get_loop_prompt()


@pytest.mark.parametrize(
    ("bars", "error"),
    [(0, ValueError), (12, ValueError), (True, TypeError), ("8", TypeError)],
)
def test_unsupported_length_is_rejected_before_any_provider_call(bars, error):
    with pytest.raises(error, match="Invalid bars"):
        GenerationRequest("C", "major", "x", "gpt-4.1", provider="OpenAI", bars=bars)
    with pytest.raises(error, match="Invalid bars"):
        routing.generate_midi("gpt-4.1", "x", provider="OpenAI", bars=bars)


def _batch(*loops):
    return json.dumps({"variations": [json.loads(loop) for loop in loops]})


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("bars", LOOP_TYPES)
def test_every_variation_keeps_the_requested_length(generate, provider, bars):
    run = generate(provider, bars, _batch(_payload(bars), _payload(bars)), count=2)

    if (provider, bars) == ("Google", 16):
        assert "Exactly 16 bars" in run.body
    else:
        assert f"Bar_{bars}" in run.body
    assert f"Bar_{bars + 1}" not in run.body
    if bars > 4:
        assert f"set the loop length to {bars} bars" in run.body
        lowered = run.body.lower()
        assert not any(
            text in lowered
            for text in ("four bar loop", "four-bar loop", "e.g. 1-4)", "bar 4")
        )
    assert run.result.status == "complete"
    for item in run.result.items:
        assert item.loop.bar_count == bars
        assert item.warnings == ()
        midi = MidiFile(item.generation.midi_path)
        assert sum(message.time for message in midi.tracks[0]) == (
            bars * 4 * midi.ticks_per_beat
        )
    restored = VariationBatchResult.model_validate_json(run.result.model_dump_json())
    assert [item.loop for item in restored.items] == [
        item.loop for item in run.result.items
    ]


def test_only_the_variation_with_a_silent_second_half_warns(generate):
    silent = json.loads(_payload(8))
    for number in range(5, 9):
        silent[f"Bar_{number}"]["notes"] = []

    run = generate("OpenAI", 8, _batch(_payload(8), json.dumps(silent)), count=2)

    complete, half_silent = run.result.items
    assert complete.warnings == ()
    [warning] = half_silent.warnings
    assert "No notes start in bars 5-8." in warning


def test_gemini_rejects_a_batch_with_an_incomplete_variation(generate):
    run = generate("Google", 16, _batch(_payload(16), _payload(15)), count=2)

    assert "returned 15 bars; expected 16" in str(run.error)


@pytest.mark.parametrize("provider", MODELS)
@pytest.mark.parametrize("bars", [8, 16])
def test_direct_variation_routing_defaults_to_a_prompt_for_the_length(
    generate, provider, bars
):
    run = generate(provider, bars, _batch(_payload(bars)), count=2, direct=True)

    assert [loop.bar_count for loop in run.result.variations] == [bars]
    assert f"exactly {WORDS[bars]} bars named Bar_1 through Bar_{bars}" in run.body


@pytest.mark.parametrize(("bars", "error"), [(12, ValueError), ("8", TypeError)])
def test_unsupported_variation_length_is_rejected(bars, error):
    with pytest.raises(error, match="Invalid bars"):
        VariationGenerationRequest(
            "C", "major", "x", "gpt-4.1", provider="OpenAI", bars=bars
        )
    with pytest.raises(error, match="Invalid bars"):
        routing.generate_variations("gpt-4.1", "x", 2, provider="OpenAI", bars=bars)
