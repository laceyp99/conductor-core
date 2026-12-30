"""Google Gemini provider adapter for Conductor Core."""

from __future__ import annotations

import json
import os
from contextlib import closing
from json import JSONDecodeError
from typing import TYPE_CHECKING, NoReturn, cast

if TYPE_CHECKING:
    from google.genai import Client as GeminiClient
    from google.genai.types import (
        GenerateContentConfigDict,
        GenerateContentResponse,
        GenerateContentResponseUsageMetadata,
        ThinkingConfigDict,
    )

from conductor_core import models as objects
from conductor_core import music as utils
from conductor_core.errors import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderResponseError,
    ProviderTimeoutError,
    error_for_status,
)
from conductor_core.provider_types import ProviderMessage
from conductor_core.providers._output import unreadable_reply_error, validate_output
from conductor_core.providers._reasoning import _resolve_discrete_effort
from conductor_core.providers._variations import VARIATION_TYPES, VariationCollection
from conductor_core.variations import VariationUsage

try:
    import httpx2
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types

    # The Google SDK passes these through instead of wrapping them.
    _CONNECTION_ERRORS = (
        httpx2.NetworkError,
        httpx2.RemoteProtocolError,
        httpx2.ProxyError,
        httpx2.DecodingError,
        httpx2.TooManyRedirects,
    )
except ImportError:  # pragma: no cover - exercised only in minimal installs
    _CONNECTION_ERRORS = ()
    genai = None
    genai_errors = None
    httpx2 = None
    types = None


def _google_error_reasons(exc: Exception) -> set[str]:
    """Return the ``ErrorInfo`` reasons in a Google API error body."""
    body = getattr(exc, "details", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    items = error.get("details") if isinstance(error, dict) else None
    if not isinstance(items, list):
        return set()
    return {
        item["reason"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("reason"), str)
    }


def _raise_google_error(exc: Exception, operation: str) -> NoReturn:
    assert httpx2 is not None
    if isinstance(exc, httpx2.TimeoutException):
        error = ProviderTimeoutError("Google", str(exc), operation=operation)
    elif isinstance(exc, _CONNECTION_ERRORS):
        error = ProviderConnectionError("Google", str(exc), operation=operation)
    elif "API_KEY_INVALID" in _google_error_reasons(exc):
        # Google answers a bad or expired key with 400, not 401.
        error = ProviderAuthenticationError("Google", str(exc), operation=operation)
    else:
        error = error_for_status(
            "Google",
            str(exc),
            getattr(exc, "code", None),
            operation=operation,
        )
    raise error from exc


def initialize_gemini_client(
    api_key: str | None = None, timeout: float | None = None
) -> GeminiClient:
    """Initialize and return a Gemini client."""
    if genai is None:
        raise ImportError("Install conductor-core[google] to use Google models.")
    assert types is not None
    assert genai_errors is not None
    assert httpx2 is not None

    resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_api_key or not resolved_api_key.strip():
        raise ProviderAuthenticationError(
            "Google",
            "GEMINI_API_KEY is not set and no usable api_key was provided",
            operation="client initialization",
        )

    try:
        if timeout is None:
            return genai.Client(api_key=resolved_api_key)
        return genai.Client(
            api_key=resolved_api_key,
            http_options=types.HttpOptions(timeout=max(1, round(timeout * 1000))),
        )
    except (
        genai_errors.APIError,
        httpx2.TimeoutException,
        *_CONNECTION_ERRORS,
    ) as exc:
        _raise_google_error(exc, "client initialization")


def calc_cost(model: str, usage: GenerateContentResponseUsageMetadata) -> float:
    """Calculate the cost for a Gemini completion based on token usage."""
    model_info = utils.get_model_info()
    model_cost = model_info["models"]["Google"][model]["cost"]
    prompt_tokens = usage.prompt_token_count or 0
    output_tokens = (usage.candidates_token_count or 0) + (
        usage.thoughts_token_count or 0
    )
    cached = usage.cached_content_token_count or 0

    input_cost = model_cost["input"] / 1000000
    output_cost = model_cost["output"] / 1000000
    cache_cost = model_cost["cache"]["text"] / 1000000 if "cache" in model_cost else 0

    new_input_tokens, cached = utils.split_reported_cache_tokens(
        prompt_tokens,
        cached,
    )
    return (
        new_input_tokens * input_cost
        + output_tokens * output_cost
        + cached * cache_cost
    )


def process_output(response: GenerateContentResponse) -> tuple[str, str]:
    final_result = ""
    thinking_content = ""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        raise ProviderResponseError("Google", "did not include any candidates.")

    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    if not parts:
        raise ProviderResponseError(
            "Google", "did not include generated content parts."
        )

    for part in parts:
        text = getattr(part, "text", None)
        if not text:
            continue
        if getattr(part, "thought", False):
            thinking_content += text
        else:
            final_result += text
    if not final_result:
        raise ProviderResponseError("Google", "did not include final loop content.")
    return final_result, thinking_content


def _bar_list_schema(loop_type: type[objects.Loop]) -> dict[str, object]:
    """Describe the loop as an open-ended list of bars.

    Gemini rejects 16 named bars, or a fixed-length list of them, as having too
    many states. An open-ended list works, so Core checks the count afterwards.
    """
    return {
        "$defs": loop_type.model_json_schema()["$defs"],
        "type": "object",
        "required": ["bars"],
        "properties": {
            "bars": {
                "type": "array",
                "description": f"Exactly {loop_type.bar_count} bars, in order",
                "items": {"$ref": "#/$defs/Bar"},
            }
        },
    }


def _name_bars(content: str, loop_type: type[objects.Loop]) -> str:
    """Convert a complete bar list to the loop's named bars."""
    try:
        bars = json.loads(content)["bars"]
        count = len(bars)
    except (ValueError, KeyError, TypeError):
        return content  # Loop validation reports the malformed output.
    if count != loop_type.bar_count:
        raise ProviderResponseError(
            "Google", f"returned {count} bars; expected {loop_type.bar_count}"
        )
    return json.dumps({f"Bar_{number}": bar for number, bar in enumerate(bars, 1)})


def _variation_list_schema(loop_type: type[objects.Loop]) -> dict[str, object]:
    """Describe a batch whose loops each hold an open-ended list of bars."""
    loop_schema = _bar_list_schema(loop_type)
    return {
        "$defs": loop_schema.pop("$defs"),
        "type": "object",
        "required": ["variations"],
        "properties": {"variations": {"type": "array", "items": loop_schema}},
    }


def _name_variation_bars(content: str, loop_type: type[objects.Loop]) -> str:
    """Convert each loop's complete bar list to named bars."""
    try:
        loops = [json.dumps(loop) for loop in json.loads(content)["variations"]]
    except (ValueError, KeyError, TypeError):
        return content  # Collection validation reports the malformed output.
    named = [json.loads(_name_bars(loop, loop_type)) for loop in loops]
    return json.dumps({"variations": named})


def loop_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool | None = None,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[objects.Loop, list[ProviderMessage], float | None]:
    """Generate a MIDI loop using the specified Gemini model and prompt."""
    if genai is None:
        raise ImportError("Install conductor-core[google] to use Google models.")
    model_config = utils.get_model_info()["models"]["Google"][model]
    effort_options = model_config.get("effort_options") or []
    effort = _resolve_discrete_effort(model, effort_options, use_thinking, effort)

    assert types is not None
    assert genai_errors is not None
    assert httpx2 is not None
    loop_prompt = system_prompt or utils.get_loop_prompt(loop_type.bar_count)

    as_list = loop_type.bar_count == 16
    config: GenerateContentConfigDict = {
        "system_instruction": loop_prompt,
        "response_mime_type": "application/json",
        "response_json_schema": (
            _bar_list_schema(loop_type) if as_list else loop_type.model_json_schema()
        ),
    }
    if model_config.get("temperature_supported", True):
        config["temperature"] = temp
    model_with_thinking = model_config["extended_thinking"]
    if effort_options:
        # The SDK accepts model instances at runtime, though its dict type omits them.
        config["thinking_config"] = cast(
            "ThinkingConfigDict",
            types.ThinkingConfig(thinking_level=effort, include_thoughts=True),
        )
    elif model_with_thinking and use_thinking:
        config["thinking_config"] = cast(
            "ThinkingConfigDict",
            types.ThinkingConfig(
                thinking_budget=model_config["max_thinking_budget"],
                include_thoughts=True,
            ),
        )
    elif model_with_thinking and not use_thinking:
        config["thinking_config"] = cast(
            "ThinkingConfigDict",
            types.ThinkingConfig(
                thinking_budget=model_config["min_thinking_budget"],
                include_thoughts=True,
            ),
        )

    with closing(
        initialize_gemini_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except (
            genai_errors.APIError,
            httpx2.TimeoutException,
            *_CONNECTION_ERRORS,
        ) as exc:
            _raise_google_error(exc, "request")
        except JSONDecodeError as exc:
            raise unreadable_reply_error("Google", exc) from exc
    content, thinking_content = process_output(response)
    if as_list:
        content = _name_bars(content, loop_type)
    midi_loop = validate_output("Google", loop_type, content)

    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": content},
    ]
    if thinking_content:
        messages.insert(2, {"role": "assistant", "content": thinking_content})

    usage = response.usage_metadata
    cost = calc_cost(model, usage) if usage is not None else None
    return midi_loop, messages, cost


def variations_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool | None = None,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[
    VariationCollection, list[ProviderMessage], float | None, VariationUsage | None
]:
    """Generate an ordered collection of loops in one Gemini response."""
    if genai is None:
        raise ImportError("Install conductor-core[google] to use Google models.")
    model_config = utils.get_model_info()["models"]["Google"][model]
    effort_options = model_config.get("effort_options") or []
    effort = _resolve_discrete_effort(model, effort_options, use_thinking, effort)

    assert types is not None
    assert genai_errors is not None
    assert httpx2 is not None
    collection_type = VARIATION_TYPES[loop_type.bar_count]
    loop_prompt = system_prompt or utils.get_variation_prompt(loop_type.bar_count)
    as_list = loop_type.bar_count == 16
    config: GenerateContentConfigDict = {
        "system_instruction": loop_prompt,
        "response_mime_type": "application/json",
        "response_json_schema": (
            _variation_list_schema(loop_type)
            if as_list
            else collection_type.model_json_schema()
        ),
    }
    if model_config.get("temperature_supported", True):
        config["temperature"] = temp
    if effort_options:
        config["thinking_config"] = cast(
            "ThinkingConfigDict",
            types.ThinkingConfig(thinking_level=effort, include_thoughts=True),
        )
    elif model_config.get("extended_thinking"):
        config["thinking_config"] = cast(
            "ThinkingConfigDict",
            types.ThinkingConfig(
                thinking_budget=(
                    model_config["max_thinking_budget"]
                    if use_thinking
                    else model_config["min_thinking_budget"]
                ),
                include_thoughts=True,
            ),
        )
    with closing(
        initialize_gemini_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except (
            genai_errors.APIError,
            httpx2.TimeoutException,
            *_CONNECTION_ERRORS,
        ) as exc:
            _raise_google_error(exc, "request")
        except JSONDecodeError as exc:
            raise unreadable_reply_error("Google", exc) from exc
    content, thinking_content = process_output(response)
    if as_list:
        content = _name_variation_bars(content, loop_type)
    collection = validate_output("Google", collection_type, content)
    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
    ]
    if thinking_content:
        messages.append({"role": "assistant", "content": thinking_content})
    messages.append({"role": "assistant", "content": content})
    raw_usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(raw_usage, "prompt_token_count", None)
    candidate_tokens = getattr(raw_usage, "candidates_token_count", None)
    thought_tokens = getattr(raw_usage, "thoughts_token_count", None)
    output_tokens = (
        (candidate_tokens or 0) + (thought_tokens or 0)
        if candidate_tokens is not None or thought_tokens is not None
        else None
    )
    usage = (
        VariationUsage(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=(
                prompt_tokens + output_tokens
                if prompt_tokens is not None and output_tokens is not None
                else None
            ),
        )
        if raw_usage is not None
        else None
    )
    cost = calc_cost(model, raw_usage) if raw_usage is not None else None
    return collection, messages, cost, usage
