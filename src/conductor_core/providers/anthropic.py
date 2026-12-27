"""Anthropic provider adapter for Conductor Core."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from contextlib import closing
from typing import TYPE_CHECKING, Any, Literal, NoReturn, NotRequired, cast

from pydantic import BaseModel
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from anthropic import Anthropic as AnthropicClient
    from anthropic.types import (
        MessageParam,
        OutputConfigParam,
        TextBlockParam,
        ThinkingConfigParam,
        ToolChoiceParam,
        ToolUnionParam,
    )

from conductor_core import models as objects
from conductor_core import music as utils
from conductor_core.errors import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from conductor_core.provider_types import ProviderMessage
from conductor_core.providers._output import validate_output
from conductor_core.providers._reasoning import _resolve_discrete_effort
from conductor_core.providers._variations import VariationCollection
from conductor_core.variations import VariationUsage

try:
    from anthropic import (
        Anthropic,
        APIConnectionError,
        APIError,
        APITimeoutError,
        AuthenticationError,
        RateLimitError,
    )
except ImportError:  # pragma: no cover - exercised only in minimal installs
    # Keep exception names as classes so handlers remain valid in minimal installs.
    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class APITimeoutError(APIError):
        pass

    class AuthenticationError(APIError):
        pass

    class RateLimitError(APIError):
        pass

    Anthropic = None

# Supported SDK versions use either HTTPX or its fork. Each is optional.
try:
    import httpx
except ImportError:  # pragma: no cover - depends on the installed extras
    httpx = None

try:
    import httpx2
except ImportError:  # pragma: no cover - depends on the installed extras
    httpx2 = None

_HTTP_TIMEOUT_ERRORS = tuple(
    backend.TimeoutException for backend in (httpx, httpx2) if backend is not None
)
_HTTP_CONNECTION_ERRORS = tuple(
    error
    for backend in (httpx, httpx2)
    if backend is not None
    for error in (backend.NetworkError, backend.RemoteProtocolError)
)

logger = logging.getLogger(__name__)


class _AnthropicRequest(TypedDict):
    model: str
    max_tokens: int
    system: list[TextBlockParam]
    messages: list[MessageParam]
    tools: list[ToolUnionParam]
    tool_choice: ToolChoiceParam
    stream: Literal[True]
    thinking: NotRequired[ThinkingConfigParam]
    output_config: NotRequired[OutputConfigParam]


def _validated_effort(
    effort: str | None,
) -> Literal["low", "medium", "high", "xhigh", "max"]:
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"Unsupported Anthropic reasoning effort: {effort}")
    return effort


ANTHROPIC_CACHE_CONTROL_MIN_CHARS = 4096


def _apply_thinking_params(
    api_params: _AnthropicRequest,
    model_config: utils.ModelConfig,
    use_thinking: bool,
    effort: str | None,
) -> None:
    """Add thinking, effort, and tool-choice settings to a request.

    Thinking is only enabled when requested, except on models whose thinking
    is always on; those can only lower effort. Forced tool choice is
    incompatible with thinking, so thinking requests let the model choose.
    """
    effort_options = model_config.get("effort_options") or []
    thinking_enabled = False
    if model_config.get("always_on_adaptive_thinking", False):
        # Some always-on models turn thinking off with a model-specific type.
        if not use_thinking and model_config.get("thinking_off_type"):
            # The off type is model-specific metadata, not one of the SDK literals.
            api_params["thinking"] = cast(
                "ThinkingConfigParam", {"type": model_config["thinking_off_type"]}
            )
        api_params["output_config"] = {
            "effort": _validated_effort(effort if use_thinking else effort_options[0])
        }
        thinking_enabled = True
    elif use_thinking and effort_options:
        api_params["thinking"] = {"type": "adaptive"}
        api_params["output_config"] = {"effort": _validated_effort(effort)}
        thinking_enabled = True
    elif use_thinking and model_config.get("extended_thinking"):
        api_params["thinking"] = {
            "type": "enabled",
            "budget_tokens": model_config["max_thinking_budget"],
        }
        thinking_enabled = True
    elif effort_options:
        # Some adaptive-thinking models think by default unless disabled.
        api_params["thinking"] = {"type": "disabled"}

    if thinking_enabled:
        api_params["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}


def _raise_anthropic_error(exc: Exception, operation: str) -> NoReturn:
    if isinstance(exc, AuthenticationError):
        error = ProviderAuthenticationError("Anthropic", str(exc), operation=operation)
    elif isinstance(exc, RateLimitError):
        error = ProviderRateLimitError("Anthropic", str(exc), operation=operation)
    elif isinstance(exc, (APITimeoutError, *_HTTP_TIMEOUT_ERRORS)):
        error = ProviderTimeoutError("Anthropic", str(exc), operation=operation)
    elif isinstance(exc, (APIConnectionError, *_HTTP_CONNECTION_ERRORS)):
        error = ProviderConnectionError("Anthropic", str(exc), operation=operation)
    else:
        error = ProviderRequestError("Anthropic", str(exc), operation=operation)
    raise error from exc


def initialize_anthropic_client(
    api_key: str | None = None, timeout: float | None = None
) -> AnthropicClient:
    """Initialize and return an Anthropic client."""
    if Anthropic is None:
        raise ImportError("Install conductor-core[anthropic] to use Anthropic models.")

    resolved_api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not resolved_api_key or not resolved_api_key.strip():
        raise ProviderAuthenticationError(
            "Anthropic",
            "ANTHROPIC_API_KEY is not set and no usable api_key was provided",
            operation="client initialization",
        )
    try:
        if timeout is None:
            return Anthropic(api_key=resolved_api_key)
        return Anthropic(api_key=resolved_api_key, timeout=timeout)
    except (
        AuthenticationError,
        RateLimitError,
        APITimeoutError,
        APIConnectionError,
        APIError,
    ) as exc:
        _raise_anthropic_error(exc, "client initialization")


def _token_counts(output: Mapping[str, Any]) -> dict[str, int]:
    """Return non-negative usage counts shared by pricing and reported usage."""
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation",
        "cache_read",
        "cache_creation_1h",
    )
    return {key: max(0, output.get(key, 0) or 0) for key in keys}


def calc_price(model: str, output: Mapping[str, Any]) -> float | None:
    """Calculate the cost for a completion based on token usage."""
    model_info = utils.get_model_info()
    anthropic_models = model_info["models"]["Anthropic"]
    if model not in anthropic_models:
        logger.warning("Model %s not found in model info.", model)
        return None

    model_cost = anthropic_models[model]["cost"]
    input_cost = model_cost["input"] / 1000000
    output_cost = model_cost["output"] / 1000000
    cached_5min = model_cost.get("5m cache input", 0) / 1000000
    cached_1hour = model_cost.get("1h cache input", 0) / 1000000
    cache_hits = model_cost.get("cache hits/refreshes", 0) / 1000000

    counts = _token_counts(output)
    input_tokens = counts["input_tokens"]
    output_tokens = counts["output_tokens"]
    cache_creation = counts["cache_creation"]
    cache_read = counts["cache_read"]
    reported_1hour = counts["cache_creation_1h"]

    # The aggregate cache_creation count is authoritative. Bill the reported 1h
    # portion at the 1h rate and everything else at the 5m rate, so cache writes
    # without a TTL breakdown deliberately land on the cheaper rate.
    cache_creation_1hour = min(cache_creation, reported_1hour)
    cache_creation_5min = cache_creation - cache_creation_1hour

    return (
        input_tokens * input_cost
        + output_tokens * output_cost
        + cache_creation_5min * cached_5min
        + cache_creation_1hour * cached_1hour
        + cache_read * cache_hits
    )


def build_system_prompt_block(loop_prompt: str) -> TextBlockParam:
    """Build Anthropic's system text block, marking only likely-cacheable prompts."""
    block: TextBlockParam = {"type": "text", "text": loop_prompt}
    if len(loop_prompt) >= ANTHROPIC_CACHE_CONTROL_MIN_CHARS:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def _output_tool(
    name: str, description: str, output_type: type[BaseModel]
) -> ToolUnionParam:
    """Build a strict tool, so the API enforces the output's structure.

    Strict schemas reject numeric ranges. The SDK moves those into descriptions,
    and Core still checks them when it validates the output.
    """
    from anthropic import transform_schema

    return {
        "name": name,
        "description": description,
        "input_schema": transform_schema(output_type),
        "strict": True,
    }


def process_streaming_response(
    completion: Iterable[Any],
    expected_tool_name: str | None = None,
) -> dict[str, Any]:
    """Extract text, tool JSON, and usage.

    Reject streams without message_stop and output that never matched the schema.
    """
    output = {
        "loop": "",
        "text": "",
        "thinking_content": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation": 0,
        "cache_creation_5m": 0,
        "cache_creation_1h": 0,
        "cache_read": 0,
    }

    usage_fields = {
        "input_tokens": "input_tokens",
        "output_tokens": "output_tokens",
        "cache_creation": "cache_creation_input_tokens",
        "cache_read": "cache_read_input_tokens",
    }
    ttl_fields = {
        "cache_creation_5m": "ephemeral_5m_input_tokens",
        "cache_creation_1h": "ephemeral_1h_input_tokens",
    }

    def apply_usage(usage: object) -> None:
        # Anthropic usage snapshots are cumulative message totals: message_start
        # reports the baseline and message_delta reports the running total, so
        # each reported (non-None) field replaces the prior value instead of
        # being added to it.
        for key, attr in usage_fields.items():
            value = getattr(usage, attr, None)
            if value is not None:
                output[key] = value
        cache_creation = getattr(usage, "cache_creation", None)
        if cache_creation is not None:
            for key, attr in ttl_fields.items():
                value = getattr(cache_creation, attr, None)
                if value is not None:
                    output[key] = value

    tool_calls: list[tuple[int, str]] = []
    active_tool_index: int | None = None

    for chunk in completion:
        if chunk.type == "message_start":
            if hasattr(chunk, "message") and hasattr(chunk.message, "usage"):
                apply_usage(chunk.message.usage)
        elif chunk.type == "content_block_start":
            block = chunk.content_block
            if block.type == "tool_use":
                tool_calls.append((chunk.index, block.name))
                if len(tool_calls) > 1:
                    calls = ", ".join(
                        f"{name} (block index {index})" for index, name in tool_calls
                    )
                    raise ProviderResponseError(
                        "Anthropic",
                        f"contains multiple tool calls: {calls}. "
                        "Expected exactly one tool call.",
                    )
                if expected_tool_name is not None and block.name != expected_tool_name:
                    raise ProviderResponseError(
                        "Anthropic",
                        f"called unexpected tool {block.name} "
                        f"(block index {chunk.index}); expected {expected_tool_name}.",
                    )
                active_tool_index = chunk.index
        elif chunk.type == "content_block_stop":
            if chunk.index == active_tool_index:
                active_tool_index = None
        elif chunk.type == "content_block_delta":
            if hasattr(chunk.delta, "thinking"):
                output["thinking_content"] += chunk.delta.thinking
            elif hasattr(chunk.delta, "text"):
                output["text"] += chunk.delta.text
            elif hasattr(chunk.delta, "partial_json"):
                if active_tool_index is None or chunk.index != active_tool_index:
                    raise ProviderResponseError(
                        "Anthropic",
                        f"tool JSON delta at block index {chunk.index} "
                        "does not belong to an active tool call.",
                    )
                output["loop"] += chunk.delta.partial_json
        elif chunk.type == "message_delta":
            if hasattr(chunk, "usage"):
                apply_usage(chunk.usage)
            # Claude models after 5.5 can stop this way, with the tool call
            # missing or cut short. SDK types up to 1.8.0 don't list this reason.
            stop_reason = getattr(getattr(chunk, "delta", None), "stop_reason", None)
            if stop_reason == "schema_enforcement_failed":
                raise ProviderResponseError(
                    "Anthropic",
                    "model could not match the output schema "
                    f"(stop_reason: {stop_reason}). Trying again can succeed.",
                )
        elif chunk.type == "message_stop":
            break
    else:
        raise ProviderConnectionError(
            "Anthropic",
            "Incomplete response: stream ended before message_stop.",
            operation="stream",
        )
    return output


def loop_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
) -> tuple[objects.Loop, list[ProviderMessage], float | None]:
    """Generate a MIDI loop using the specified Anthropic model and prompt."""
    if Anthropic is None:
        raise ImportError("Install conductor-core[anthropic] to use Anthropic models.")
    model_config = utils.get_model_info()["models"]["Anthropic"][model]
    effort = _resolve_discrete_effort(
        model, model_config.get("effort_options") or [], use_thinking, effort
    )

    loop_prompt = system_prompt or utils.get_loop_prompt()
    api_params: _AnthropicRequest = {
        "model": model,
        "max_tokens": model_config["max_tokens"],
        "system": [build_system_prompt_block(loop_prompt)],
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            _output_tool(
                "build_MIDI_loop", "builds a music loop in MIDI format", objects.Loop
            )
        ],
        "tool_choice": {
            "type": "tool",
            "name": "build_MIDI_loop",
            "disable_parallel_tool_use": True,
        },
        "stream": True,
    }
    _apply_thinking_params(api_params, model_config, use_thinking, effort)

    with closing(
        initialize_anthropic_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            completion = client.messages.create(**api_params)
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
        ) as exc:
            _raise_anthropic_error(exc, "request")

        try:
            output = process_streaming_response(completion, "build_MIDI_loop")
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
            *_HTTP_TIMEOUT_ERRORS,
            *_HTTP_CONNECTION_ERRORS,
        ) as exc:
            _raise_anthropic_error(exc, "stream")
        finally:
            completion.close()
    if not output["loop"]:
        raise ProviderResponseError(
            "Anthropic",
            f"model {model} did not call the build_MIDI_loop tool. "
            f"Response text: {output['text'][:200]}",
        )
    loop = validate_output("Anthropic", objects.Loop, output["loop"])

    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
    ]
    if output["thinking_content"]:
        messages.append({"role": "assistant", "content": output["thinking_content"]})
    messages.append({"role": "assistant", "content": output["loop"]})

    # Same presence rule as variations: any billed input, cache, or output tokens.
    counts = _token_counts(output)
    billed = ("input_tokens", "cache_read", "cache_creation", "output_tokens")
    cost = calc_price(model, output) if any(counts[key] for key in billed) else None
    return loop, messages, cost


def variations_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
) -> tuple[
    VariationCollection, list[ProviderMessage], float | None, VariationUsage | None
]:
    """Generate an ordered collection of loops in one Anthropic response."""
    if Anthropic is None:
        raise ImportError("Install conductor-core[anthropic] to use Anthropic models.")
    model_config = utils.get_model_info()["models"]["Anthropic"][model]
    effort = _resolve_discrete_effort(
        model, model_config.get("effort_options") or [], use_thinking, effort
    )

    loop_prompt = system_prompt or utils.get_variation_prompt()
    api_params: _AnthropicRequest = {
        "model": model,
        "max_tokens": model_config["max_tokens"],
        "system": [build_system_prompt_block(loop_prompt)],
        "messages": [{"role": "user", "content": prompt}],
        "tools": [
            _output_tool(
                "build_MIDI_variations",
                "builds ordered music-loop variations",
                VariationCollection,
            )
        ],
        "tool_choice": {
            "type": "tool",
            "name": "build_MIDI_variations",
            "disable_parallel_tool_use": True,
        },
        "stream": True,
    }
    _apply_thinking_params(api_params, model_config, use_thinking, effort)
    if api_params["tool_choice"]["type"] == "auto":
        # The shared prompt asks for a JSON object, which Claude can write as
        # text when the tool is not forced.
        api_params["system"].append(
            {
                "type": "text",
                "text": "Return the JSON object by calling the "
                "build_MIDI_variations tool. Do not write it as text.",
            }
        )
    with closing(
        initialize_anthropic_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            completion = client.messages.create(**api_params)
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
        ) as exc:
            _raise_anthropic_error(exc, "request")
        try:
            output = process_streaming_response(completion, "build_MIDI_variations")
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
            *_HTTP_TIMEOUT_ERRORS,
            *_HTTP_CONNECTION_ERRORS,
        ) as exc:
            _raise_anthropic_error(exc, "stream")
        finally:
            completion.close()
    if not output["loop"]:
        raise ProviderResponseError(
            "Anthropic", f"model {model} did not call the build_MIDI_variations tool."
        )
    collection = validate_output("Anthropic", VariationCollection, output["loop"])
    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
    ]
    if output["thinking_content"]:
        messages.append({"role": "assistant", "content": output["thinking_content"]})
    messages.append({"role": "assistant", "content": output["loop"]})
    # Normalize to inclusive input like the other providers: uncached input plus
    # cache reads and aggregate cache writes, from the same counts calc_price
    # bills. The 5m/1h split is part of cache_creation already.
    counts = _token_counts(output)
    input_tokens = (
        counts["input_tokens"] + counts["cache_read"] + counts["cache_creation"]
    )
    output_tokens = counts["output_tokens"]
    usage = (
        VariationUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )
        if input_tokens or output_tokens
        else None
    )
    cost = calc_price(model, output) if usage is not None else None
    return collection, messages, cost, usage
