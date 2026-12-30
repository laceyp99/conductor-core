"""OpenAI provider adapter for Conductor Core."""

from __future__ import annotations

import os
from contextlib import closing
from json import JSONDecodeError
from typing import TYPE_CHECKING, NoReturn, NotRequired, TypeVar, cast

from pydantic import BaseModel, ValidationError
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from openai import OpenAI as OpenAIClient
    from openai._legacy_response import LegacyAPIResponse
    from openai.types.responses import ParsedResponse, Response
    from openai.types.shared.reasoning_effort import ReasoningEffort
    from openai.types.shared_params.reasoning import Reasoning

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
from conductor_core.provider_types import ProviderId, ProviderMessage
from conductor_core.providers._output import (
    output_error,
    unreadable_reply_error,
    validate_output,
)
from conductor_core.providers._reasoning import _resolve_discrete_effort
from conductor_core.providers._variations import VARIATION_TYPES, VariationCollection
from conductor_core.variations import VariationUsage

try:
    from openai import (
        APIConnectionError,
        APIError,
        APITimeoutError,
        AuthenticationError,
        OpenAI,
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

    OpenAI = None


OutputT = TypeVar("OutputT", bound=BaseModel)


class _LoopParseKwargs(TypedDict):
    model: str
    instructions: str
    input: str
    text_format: type[objects.Loop]
    store: bool
    reasoning: NotRequired[Reasoning]
    temperature: NotRequired[float]


class _VariationParseKwargs(TypedDict):
    model: str
    instructions: str
    input: str
    text_format: type[VariationCollection]
    store: bool
    reasoning: NotRequired[Reasoning]
    temperature: NotRequired[float]


def _reasoning_params(effort: str) -> Reasoning:
    if effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError(f"Unsupported OpenAI reasoning effort: {effort}")
    return {"effort": cast("ReasoningEffort", effort), "summary": "auto"}


def _raise_openai_error(
    exc: Exception, operation: str, provider: ProviderId = "OpenAI"
) -> NoReturn:
    if isinstance(exc, AuthenticationError):
        error = ProviderAuthenticationError(provider, str(exc), operation=operation)
    elif isinstance(exc, RateLimitError):
        error = ProviderRateLimitError(provider, str(exc), operation=operation)
    elif isinstance(exc, APITimeoutError):
        error = ProviderTimeoutError(provider, str(exc), operation=operation)
    elif isinstance(exc, APIConnectionError):
        error = ProviderConnectionError(provider, str(exc), operation=operation)
    else:
        error = ProviderRequestError(provider, str(exc), operation=operation)
    raise error from exc


def read_reply(
    raw: LegacyAPIResponse[ParsedResponse[OutputT]], provider: ProviderId
) -> ParsedResponse[OutputT]:
    """Parse a successful reply after checking that it is a JSON object.

    The SDK does not check. Given a web page or ``null``, it raises an
    ``AttributeError`` that looks like a bug in Core.
    """
    if not isinstance(raw.http_response.json(), dict):
        raise ProviderResponseError(provider, "reply is not a JSON object.")
    return raw.parse()


def initialize_openai_client(
    api_key: str | None = None, timeout: float | None = None
) -> OpenAIClient:
    """Initialize and return an OpenAI client."""
    if OpenAI is None:
        raise ImportError("Install conductor-core[openai] to use OpenAI models.")

    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key or not resolved_api_key.strip():
        raise ProviderAuthenticationError(
            "OpenAI",
            "OPENAI_API_KEY is not set and no usable api_key was provided",
            operation="client initialization",
        )
    try:
        if timeout is None:
            return OpenAI(api_key=resolved_api_key)
        return OpenAI(api_key=resolved_api_key, timeout=timeout)
    except (
        AuthenticationError,
        RateLimitError,
        APITimeoutError,
        APIConnectionError,
        APIError,
    ) as exc:
        _raise_openai_error(exc, "client initialization")


def calc_price(model: str, response: Response) -> float:
    """Calculate the cost for a given response based on token usage."""
    model_info = utils.get_model_info()
    usage = response.usage
    if usage is None:
        raise ProviderResponseError("OpenAI", "did not report token usage.")
    model_cost = model_info["models"]["OpenAI"][model]["cost"]
    input_tokens = max(0, usage.input_tokens or 0)
    output_tokens = max(0, usage.output_tokens or 0)
    input_cost = model_cost.get("input", 0) / 1000000
    output_cost = model_cost.get("output", 0) / 1000000
    cached_input_cost = model_cost.get("cached input", 0) / 1000000
    cache_write_cost = model_cost.get("cache write", model_cost.get("input", 0))
    cache_write_cost /= 1000000
    input_details = getattr(usage, "input_tokens_details", None)
    reported_cache_writes = max(0, getattr(input_details, "cache_write_tokens", 0) or 0)
    reported_cached_tokens = max(0, getattr(input_details, "cached_tokens", 0) or 0)
    cache_write_tokens = min(input_tokens, reported_cache_writes)
    cached_tokens = min(
        input_tokens - cache_write_tokens,
        reported_cached_tokens,
    )
    new_input_tokens = input_tokens - cache_write_tokens - cached_tokens

    return (
        input_cost * new_input_tokens
        + output_cost * output_tokens
        + cached_input_cost * cached_tokens
        + cache_write_cost * cache_write_tokens
    )


def extract_reasoning(response: Response) -> str:
    reasoning = ""
    for item in getattr(response, "output", []):
        if getattr(item, "type", None) == "reasoning":
            for summary in getattr(item, "summary", []) or []:
                text = getattr(summary, "text", None)
                if text:
                    reasoning += text + "\n"
    return reasoning


def loop_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[objects.Loop, list[ProviderMessage], float | None]:
    """Generate a MIDI loop using the specified OpenAI model and prompt."""
    if OpenAI is None:
        raise ImportError("Install conductor-core[openai] to use OpenAI models.")
    model_config = utils.get_model_info()["models"]["OpenAI"][model]
    effort_options = model_config.get("effort_options") or []
    effort = _resolve_discrete_effort(model, effort_options, use_thinking, effort)

    loop_prompt = system_prompt or utils.get_loop_prompt(loop_type.bar_count)
    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
    ]

    request_params: _LoopParseKwargs = {
        "model": model,
        "instructions": loop_prompt,
        "input": prompt,
        "text_format": loop_type,
        "store": False,
    }

    if model_config.get("extended_thinking") and effort:
        request_params["reasoning"] = _reasoning_params(effort)
    elif model_config.get("temperature_supported", True):
        request_params["temperature"] = temp

    with closing(
        initialize_openai_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            response = read_reply(
                client.responses.with_raw_response.parse(**request_params), "OpenAI"
            )
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
        ) as exc:
            _raise_openai_error(exc, "request")
        except (JSONDecodeError, UnicodeDecodeError) as exc:
            raise unreadable_reply_error("OpenAI", exc) from exc
        except ValidationError as exc:
            # The SDK validates the model's JSON against text_format.
            raise output_error("OpenAI", loop_type, exc) from exc

    if response.output_parsed is None:
        raise ProviderResponseError("OpenAI", "did not include parsed loop content.")

    reasoning = extract_reasoning(response)
    if reasoning:
        messages.append({"role": "assistant", "content": reasoning})
    messages.append(
        {"role": "assistant", "content": response.output_parsed.model_dump_json()}
    )

    cost = calc_price(model, response) if response.usage is not None else None
    return response.output_parsed, messages, cost


def variations_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[
    VariationCollection, list[ProviderMessage], float | None, VariationUsage | None
]:
    """Generate an ordered collection of loops in one OpenAI response."""
    if OpenAI is None:
        raise ImportError("Install conductor-core[openai] to use OpenAI models.")
    model_config = utils.get_model_info()["models"]["OpenAI"][model]
    effort_options = model_config.get("effort_options") or []
    effort = _resolve_discrete_effort(model, effort_options, use_thinking, effort)

    collection_type = VARIATION_TYPES[loop_type.bar_count]
    loop_prompt = system_prompt or utils.get_variation_prompt(loop_type.bar_count)
    messages: list[ProviderMessage] = [
        {"role": "system", "content": loop_prompt},
        {"role": "user", "content": prompt},
    ]
    request_params: _VariationParseKwargs = {
        "model": model,
        "instructions": loop_prompt,
        "input": prompt,
        "text_format": collection_type,
        "store": False,
    }
    if model_config.get("extended_thinking") and effort:
        request_params["reasoning"] = _reasoning_params(effort)
    elif model_config.get("temperature_supported", True):
        request_params["temperature"] = temp
    with closing(
        initialize_openai_client(
            api_key=api_key,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        try:
            response = read_reply(
                client.responses.with_raw_response.parse(**request_params), "OpenAI"
            )
        except (
            AuthenticationError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            APIError,
        ) as exc:
            _raise_openai_error(exc, "request")
        except (JSONDecodeError, UnicodeDecodeError) as exc:
            raise unreadable_reply_error("OpenAI", exc) from exc
        except ValidationError as exc:
            # The SDK validates the model's JSON against text_format.
            raise output_error("OpenAI", collection_type, exc) from exc
    if response.output_parsed is None:
        raise ProviderResponseError(
            "OpenAI", "did not include parsed variation content."
        )
    collection = validate_output("OpenAI", collection_type, response.output_parsed)
    reasoning = extract_reasoning(response)
    if reasoning:
        messages.append({"role": "assistant", "content": reasoning})
    messages.append({"role": "assistant", "content": collection.model_dump_json()})
    raw_usage = getattr(response, "usage", None)
    input_tokens = getattr(raw_usage, "input_tokens", None)
    output_tokens = getattr(raw_usage, "output_tokens", None)
    usage = (
        VariationUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=(
                input_tokens + output_tokens
                if input_tokens is not None and output_tokens is not None
                else None
            ),
        )
        if raw_usage is not None
        else None
    )
    cost = calc_price(model, response) if raw_usage is not None else None
    return collection, messages, cost, usage
