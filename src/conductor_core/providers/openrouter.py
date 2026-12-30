"""OpenRouter provider adapter for Conductor Core.

Supported models and their reasoning options are curated in Core's model
metadata. Generation uses OpenRouter's OpenAI-compatible Responses API through
the OpenAI SDK.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import closing
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from openai import OpenAI as OpenAIClient
    from openai.types.responses import Response

from conductor_core import models as objects
from conductor_core import music as utils
from conductor_core.errors import (
    ProviderAuthenticationError,
    ProviderResponseError,
)
from conductor_core.music import ModelConfig
from conductor_core.provider_types import ProviderMessage
from conductor_core.providers import openai as openai_api
from conductor_core.providers._output import (
    output_error,
    unreadable_reply_error,
    validate_output,
)
from conductor_core.providers._reasoning import _resolve_discrete_effort
from conductor_core.providers._variations import VARIATION_TYPES, VariationCollection
from conductor_core.variations import VariationUsage

BASE_URL = "https://openrouter.ai/api/v1"

OutputT = TypeVar("OutputT", bound=BaseModel)


def resolve_api_key(api_key: str | None = None) -> str:
    """Return the injected or environment API key, or raise if neither is usable."""
    resolved = api_key or os.getenv("OPENROUTER_API_KEY")
    if not resolved or not resolved.strip():
        raise ProviderAuthenticationError(
            "OpenRouter",
            "OPENROUTER_API_KEY is not set and no usable api_key was provided",
            operation="client initialization",
        )
    return resolved


def initialize_openrouter_client(
    api_key: str, timeout: float | None = None
) -> OpenAIClient:
    """Return an OpenAI SDK client for OpenRouter; the caller owns closing it."""
    if openai_api.OpenAI is None:
        raise ImportError("Install conductor-core[openai] to use OpenRouter models.")
    client = openai_api.OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        **({"timeout": timeout} if timeout is not None else {}),
    )
    # The SDK reads these from OPENAI_* variables; they are not for OpenRouter.
    client.organization = None
    client.project = None
    return client


def _raise_openrouter_error(exc: Exception, operation: str) -> NoReturn:
    """Raise a Core error holding only the response's message.

    OpenRouter puts the account's user ID beside the error, and the SDK copies
    the whole response into its exception text. That text is replaced too,
    because a traceback prints it as the cause.
    """
    status = getattr(exc, "status_code", None)
    if status is not None:
        body = getattr(exc, "body", None)
        detail = body.get("message") if isinstance(body, Mapping) else None
        exc.args = (str(detail or f"HTTP {status}"),)
    openai_api._raise_openai_error(exc, operation, "OpenRouter")


def _reasoning_settings(
    model_config: ModelConfig, use_thinking: bool, effort: str | None
) -> dict[str, object] | None:
    """Return the request's ``reasoning`` object, or None to leave it out."""
    if not model_config["extended_thinking"]:
        return None
    if model_config.get("effort_options"):
        return {"effort": effort, "summary": "auto"}
    if use_thinking:
        return {"enabled": True, "summary": "auto"}
    if model_config.get("thinking_off") == "disabled":
        return {"enabled": False}
    # Always-on reasoning without an effort selector has nothing to configure.
    return None


def _extract_reasoning(response: Response) -> str:
    """Join reasoning summaries, or raw reasoning text where no summary exists."""
    texts = []
    for item in response.output or []:
        if getattr(item, "type", None) != "reasoning":
            continue
        parts = getattr(item, "summary", None) or getattr(item, "content", None) or []
        texts.extend(
            text for part in parts if (text := getattr(part, "text", None)) is not None
        )
    return "\n".join(texts)


def _generate(
    output_type: type[OutputT],
    prompt: str,
    model: str,
    temp: float,
    use_thinking: bool,
    effort: str | None,
    api_key: str | None,
    system_prompt: str,
    request_timeout: float | None,
) -> tuple[OutputT, list[ProviderMessage], float | None, VariationUsage | None]:
    """Request one structured output and normalize its messages, cost, and usage."""
    if openai_api.OpenAI is None:
        raise ImportError("Install conductor-core[openai] to use OpenRouter models.")
    model_config = utils.get_model_info()["models"]["OpenRouter"][model]
    effort = _resolve_discrete_effort(
        model, model_config.get("effort_options") or [], use_thinking, effort
    )
    resolved_api_key = resolve_api_key(api_key)

    # Skip hosts that would silently ignore the schema or another parameter.
    extra_body: dict[str, object] = {"provider": {"require_parameters": True}}
    reasoning = _reasoning_settings(model_config, use_thinking, effort)
    if reasoning is not None:
        extra_body["reasoning"] = reasoning

    request_params: dict[str, Any] = {}
    if model_config.get("temperature_supported", True):
        request_params["temperature"] = temp

    with closing(
        initialize_openrouter_client(api_key=resolved_api_key, timeout=request_timeout)
    ) as client:
        try:
            raw = client.responses.with_raw_response.parse(
                model=model,
                instructions=system_prompt,
                input=prompt,
                text_format=output_type,
                store=False,
                extra_body=extra_body,
                **request_params,
            )
            response = openai_api.read_reply(raw, "OpenRouter")
        except openai_api.APIError as exc:
            _raise_openrouter_error(exc, "request")
        except (JSONDecodeError, UnicodeDecodeError) as exc:
            raise unreadable_reply_error("OpenRouter", exc) from exc
        except ValidationError as exc:
            # The SDK validates the model's JSON against text_format.
            raise output_error("OpenRouter", output_type, exc) from exc

    if response.output_parsed is None:
        # A host can fail after OpenRouter has already answered with HTTP 200.
        detail = getattr(getattr(response, "error", None), "message", None)
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason == "max_output_tokens":
            detail = (
                "the model reached its output token limit before answering. "
                "Lower the effort or turn thinking off"
            )
        raise ProviderResponseError(
            "OpenRouter",
            f"did not include parsed {output_type.__name__} content"
            + (f": {detail}" if detail else "."),
        )
    output = validate_output("OpenRouter", output_type, response.output_parsed)

    messages: list[ProviderMessage] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    reasoning_text = _extract_reasoning(response)
    if reasoning_text:
        messages.append({"role": "assistant", "content": reasoning_text})
    messages.append({"role": "assistant", "content": output.model_dump_json()})

    raw_usage = response.usage
    if raw_usage is None:
        return output, messages, None, None
    usage = VariationUsage(
        input_tokens=raw_usage.input_tokens,
        output_tokens=raw_usage.output_tokens,
        total_tokens=raw_usage.total_tokens,
    )
    # OpenRouter adds the charged amount to the standard usage object.
    return output, messages, getattr(raw_usage, "cost", None), usage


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
    """Generate a MIDI loop using the specified OpenRouter model and prompt."""
    loop, messages, cost, _ = _generate(
        loop_type,
        prompt,
        model,
        temp,
        use_thinking,
        effort,
        api_key,
        system_prompt or utils.get_loop_prompt(loop_type.bar_count),
        request_timeout,
    )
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
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[
    VariationCollection, list[ProviderMessage], float | None, VariationUsage | None
]:
    """Generate an ordered collection of loops in one OpenRouter response."""
    return _generate(
        VARIATION_TYPES[loop_type.bar_count],
        prompt,
        model,
        temp,
        use_thinking,
        effort,
        api_key,
        system_prompt or utils.get_variation_prompt(loop_type.bar_count),
        request_timeout,
    )
