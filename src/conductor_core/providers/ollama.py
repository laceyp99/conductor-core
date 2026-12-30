"""Ollama provider adapter for Conductor Core."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ollama import ChatResponse, ShowResponse
    from ollama import Client as OllamaClient

from conductor_core import models as objects
from conductor_core import music as utils
from conductor_core.errors import (
    ProviderConnectionError,
    ProviderContextLengthError,
    ProviderError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    error_for_status,
)
from conductor_core.provider_types import ProviderMessage
from conductor_core.providers._output import validate_output
from conductor_core.providers._variations import VARIATION_TYPES, VariationCollection
from conductor_core.variations import VariationUsage

try:
    import httpx
    import ollama
except ImportError:  # pragma: no cover - exercised only in minimal installs
    httpx = None
    ollama = None


@dataclass(frozen=True)
class OllamaModelInspection:
    """One installed model's inspected capabilities or typed inspection error."""

    name: str
    capabilities: dict[str, object] | None
    error: ProviderError | None

    def __post_init__(self) -> None:
        if (self.capabilities is None) == (self.error is None):
            raise ValueError(
                "An inspection must contain either capabilities or an error."
            )


@dataclass(frozen=True)
class OllamaStatus:
    """A successful catalog listing with every completion model's inspection."""

    host: str
    models: tuple[OllamaModelInspection, ...]


def _get_thinking_metadata(
    client: OllamaClient, model_name: str, model_info: ShowResponse
) -> tuple[list[str], bool | None]:
    """Read Ollama's per-model think values when the SDK preserves them.

    Returns the supported effort levels and whether ``think=False`` is
    accepted, or ``None`` when Ollama did not report its think values.
    """
    thinking = getattr(model_info, "thinking", None)

    # ollama-python currently parses /api/show into ShowResponse, which drops
    # the API's `thinking` field. Use its raw request path so SDK auth, host,
    # and timeout settings are retained. Keep this optional for older SDKs and
    # lightweight client implementations.
    if thinking is None:
        request_raw = getattr(client, "_request_raw", None)
        if callable(request_raw):
            with _ollama_errors(f"thinking metadata inspection for {model_name!r}"):
                response = request_raw("POST", "/api/show", json={"model": model_name})
                thinking = response.json().get("thinking")

    if not isinstance(thinking, dict):
        return [], None
    values = thinking.get("values") or []
    # The API exposes explicit accepted values. Only advertise the supported
    # effort vocabulary Core can route; never infer it from a model name.
    supported = {value for value in values if isinstance(value, str)}
    effort_options = [
        level for level in ("low", "medium", "high") if level in supported
    ]
    return effort_options, any(value is False for value in values)


def _show_model(client: OllamaClient, model_name: str, host: str) -> ShowResponse:
    with _ollama_errors(f"capability inspection for {model_name!r} at {host}"):
        return client.show(model_name)


def _supports_completion(model_info: ShowResponse) -> bool:
    """Whether Core can chat with the model, e.g. not an embedding-only model."""
    capabilities = getattr(model_info, "capabilities", None)
    # Ollama servers older than capability reporting omit the field; keep those.
    return capabilities is None or "completion" in capabilities


def _get_model_capabilities(
    client: OllamaClient,
    model_name: str,
    host: str,
    model_info: ShowResponse | None = None,
) -> dict[str, object]:
    effort_options = []
    accepts_think_false = None
    if model_info is None:
        model_info = _show_model(client, model_name, host)
    with _ollama_errors(f"capability inspection for {model_name!r} at {host}"):
        capabilities = getattr(model_info, "capabilities", None) or []
        effort_options, accepts_think_false = _get_thinking_metadata(
            client, model_name, model_info
        )
        supports_thinking = "thinking" in capabilities or bool(effort_options)
    if not supports_thinking:
        thinking_off = None
    elif accepts_think_false is False:
        # Ollama reports only effort levels (for example gpt-oss).
        thinking_off = "lowest_effort"
    else:
        # Reported values include false, or none were reported and the model
        # takes a boolean think value.
        thinking_off = "disabled"
    return {
        "extended_thinking": supports_thinking,
        "effort_options": effort_options,
        "temperature_supported": True,
        "thinking_fixed_temperature": None,
        "thinking_off": thinking_off,
    }


def _resolve_host(host_address: str | None = None) -> str:
    return (
        host_address or os.getenv("OLLAMA_API_HOST_ADDRESS") or "http://localhost:11434"
    )


def _ollama_error(exc: Exception, operation: str) -> ProviderError:
    """Map an SDK failure to the matching Core provider error."""
    assert httpx is not None
    assert ollama is not None
    if isinstance(exc, httpx.TimeoutException):
        error = ProviderTimeoutError("Ollama", str(exc), operation=operation)
    elif isinstance(
        exc, (httpx.NetworkError, httpx.RemoteProtocolError, ConnectionError)
    ):
        error = ProviderConnectionError("Ollama", str(exc), operation=operation)
    elif isinstance(exc, ollama.ResponseError):
        error = error_for_status(
            "Ollama",
            str(exc),
            exc.status_code,
            operation=operation,
        )
    elif isinstance(exc, httpx.HTTPStatusError):
        error = error_for_status(
            "Ollama", str(exc), exc.response.status_code, operation=operation
        )
    else:
        error = ProviderRequestError("Ollama", str(exc), operation=operation)
    return error


@contextmanager
def _ollama_errors(operation: str) -> Iterator[None]:
    """Re-raise any failure inside the block as a Core provider error."""
    try:
        yield
    except (ProviderError, ImportError):
        # Already normalized, for example by a nested block.
        raise
    except Exception as exc:
        raise _ollama_error(exc, operation) from exc


def initialize_ollama_client(
    host_address: str | None = None, timeout: float | None = None
) -> OllamaClient:
    """Initialize and return an Ollama client; the caller owns closing it."""
    if ollama is None:
        raise ImportError("Install conductor-core[ollama] to use Ollama models.")

    client_args = {"host": _resolve_host(host_address)}
    if timeout is not None:
        client_args["timeout"] = timeout
    with _ollama_errors("client initialization"):
        return ollama.Client(**client_args)


def _inspect_model(
    client: OllamaClient, model_name: str, host: str
) -> OllamaModelInspection | None:
    """Keep a model's capabilities and any inspection failure in one record.

    Returns None for a model Ollama reports without completion support.
    """
    try:
        model_info = _show_model(client, model_name, host)
        if not _supports_completion(model_info):
            return None
        capabilities = _get_model_capabilities(client, model_name, host, model_info)
    except ProviderError as exc:
        return OllamaModelInspection(model_name, None, exc)
    return OllamaModelInspection(model_name, capabilities, None)


def _may_support_completion(client: OllamaClient, model_name: str, host: str) -> bool:
    try:
        return _supports_completion(_show_model(client, model_name, host))
    except ProviderError:
        # Unknown capabilities stay listed; selecting the model raises the error.
        return True


def get_ollama_status(
    host_address: str | None = None,
    request_timeout: float | None = None,
) -> OllamaStatus:
    """List and inspect named completion models, retaining individual failures.

    Listing and client initialization failures raise directly. A successful
    listing returns one inspection record per listed completion model, even if
    inspection fails; failed records contain a typed error instead of guessed
    capabilities. Models Ollama reports without completion support, such as
    embedding-only models, are left out.
    """
    host = _resolve_host(host_address)
    with closing(
        initialize_ollama_client(
            host_address=host,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        inspections = (
            _inspect_model(client, name, host) for name in _list_models(client)
        )
        return OllamaStatus(
            host=host,
            models=tuple(record for record in inspections if record is not None),
        )


def get_model_status(
    model_name: str,
    host_address: str | None = None,
    request_timeout: float | None = None,
) -> OllamaModelInspection | None:
    """Inspect one installed model; return None if it is not a listed model.

    An omitted tag means ``latest``, so ``tiny`` matches an installed
    ``tiny:latest`` and the record carries the installed name. Installed models
    without completion support also return None. Listing failures raise
    directly. An installed model's inspection failure returns a record with
    unknown capabilities and the typed error.
    """
    host = _resolve_host(host_address)
    with closing(
        initialize_ollama_client(
            host_address=host,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        requested = _with_default_tag(model_name)
        installed = next(
            (
                name
                for name in _list_models(client)
                if _with_default_tag(name) == requested
            ),
            None,
        )
        if installed is None:
            return None
        return _inspect_model(client, installed, host)


def _with_default_tag(model_name: str) -> str:
    """Spell out Ollama's implied ``latest`` tag so equivalent names compare equal.

    The tag follows the last ``:`` in the final path segment, so namespaces and
    registry ports (``host:5000/user/model``) do not count as tags.
    """
    if ":" in model_name.rsplit("/", 1)[-1]:
        return model_name
    return f"{model_name}:latest"


def _list_models(client: OllamaClient) -> list[str]:
    """List named models, preserving the SDK failure and operation."""
    with _ollama_errors("model listing"):
        return [model.model for model in client.list().models if model.model]


def get_model_list(
    host_address: str | None = None,
    request_timeout: float | None = None,
) -> list[str]:
    """List named models that support completion, without reasoning inspection.

    Each model costs one ``/api/show`` request to confirm completion support.
    A model whose check fails stays listed so selecting it raises the error.
    An empty list means discovery succeeded with no usable named models. Listing
    failures raise Core provider errors; a missing SDK raises ImportError. The
    timeout applies to network operations, not a total deadline; None leaves it
    unbounded.
    """
    host = _resolve_host(host_address)
    with closing(
        initialize_ollama_client(
            host_address=host,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        return [
            name
            for name in _list_models(client)
            if _may_support_completion(client, name, host)
        ]


def _thinking_option(
    model_capabilities: Mapping[str, Any] | None,
    use_thinking: bool,
    effort: str | None,
) -> bool | Literal["low", "medium", "high"] | None:
    """Return the Ollama ``think`` value, or None when unsupported/unknown."""
    if not model_capabilities or not model_capabilities.get("extended_thinking"):
        return None
    effort_options = model_capabilities.get("effort_options") or []
    if not use_thinking:
        thinking_off = model_capabilities.get(
            "thinking_off", "lowest_effort" if effort_options else "disabled"
        )
        if thinking_off == "disabled":
            return False
        # Ignore the requested effort when reasoning cannot be turned off.
        effort = effort_options[0] if effort_options else None
    validated_effort: Literal["low", "medium", "high"] | None = None
    if effort_options and effort is not None:
        if effort not in effort_options:
            raise ValueError(f"Unsupported Ollama reasoning effort for model: {effort}")
        if effort not in ("low", "medium", "high"):
            raise ValueError(f"Unsupported Ollama reasoning effort: {effort}")
        validated_effort = effort
    if effort_options:
        return validated_effort
    return True if use_thinking else None


def _chat_options(temp: float, num_ctx: int | None) -> dict[str, float | int]:
    """Build Ollama model options, leaving context size to Ollama by default."""
    options = {"temperature": temp}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    return options


def _raise_if_out_of_context(
    completion: ChatResponse, model: str, num_ctx: int | None
) -> None:
    """Raise a clear error when Ollama stopped because the context was full."""
    if getattr(completion, "done_reason", None) != "length":
        return
    raise ProviderContextLengthError(
        "Ollama",
        model,
        prompt_tokens=getattr(completion, "prompt_eval_count", None),
        output_tokens=getattr(completion, "eval_count", None),
        context_length=num_ctx,
        operation="response",
    )


def loop_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    host_address: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    use_thinking: bool = False,
    effort: str | None = "low",
    model_capabilities: Mapping[str, Any] | None = None,
    num_ctx: int | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[objects.Loop, list[ProviderMessage], float]:
    """Generate a MIDI loop using the specified Ollama model and prompt."""
    with closing(
        initialize_ollama_client(
            host_address=host_address,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        loop_prompt = system_prompt or utils.get_loop_prompt(loop_type.bar_count)
        messages: list[ProviderMessage] = [
            {"role": "system", "content": loop_prompt},
            {"role": "user", "content": prompt},
        ]
        if model_capabilities is None:
            model_capabilities = _get_model_capabilities(
                client, model, _resolve_host(host_address)
            )
        think = _thinking_option(model_capabilities, use_thinking, effort)
        response_format = loop_type.model_json_schema()
        options = _chat_options(temp, num_ctx)
        with _ollama_errors("request"):
            completion = client.chat(
                model=model,
                messages=messages,
                format=response_format,
                options=options,
                **({"think": think} if think is not None else {}),
            )
    _raise_if_out_of_context(completion, model, num_ctx)
    message = getattr(completion, "message", None)
    content = getattr(message, "content", None)
    if not content:
        raise ProviderResponseError("Ollama", "did not include generated content.")

    midi_loop = validate_output("Ollama", loop_type, content)
    thinking = getattr(message, "thinking", None)
    if thinking:
        messages.append({"role": "assistant", "content": thinking})
    messages.append({"role": "assistant", "content": midi_loop.model_dump_json()})
    return midi_loop, messages, 0


def variations_gen(
    prompt: str,
    model: str,
    temp: float = 0.0,
    host_address: str | None = None,
    system_prompt: str | None = None,
    request_timeout: float | None = None,
    use_thinking: bool = False,
    effort: str | None = "low",
    model_capabilities: Mapping[str, Any] | None = None,
    num_ctx: int | None = None,
    loop_type: type[objects.Loop] = objects.Loop,
) -> tuple[VariationCollection, list[ProviderMessage], float, VariationUsage | None]:
    """Generate an ordered collection of loops in one Ollama response."""
    collection_type = VARIATION_TYPES[loop_type.bar_count]
    with closing(
        initialize_ollama_client(
            host_address=host_address,
            **({"timeout": request_timeout} if request_timeout is not None else {}),
        )
    ) as client:
        loop_prompt = system_prompt or utils.get_variation_prompt(loop_type.bar_count)
        messages: list[ProviderMessage] = [
            {"role": "system", "content": loop_prompt},
            {"role": "user", "content": prompt},
        ]
        if model_capabilities is None:
            model_capabilities = _get_model_capabilities(
                client, model, _resolve_host(host_address)
            )
        think = _thinking_option(model_capabilities, use_thinking, effort)
        response_format = collection_type.model_json_schema()
        options = _chat_options(temp, num_ctx)
        with _ollama_errors("request"):
            completion = client.chat(
                model=model,
                messages=messages,
                format=response_format,
                options=options,
                **({"think": think} if think is not None else {}),
            )
    _raise_if_out_of_context(completion, model, num_ctx)
    message = getattr(completion, "message", None)
    content = getattr(message, "content", None)
    if not content:
        raise ProviderResponseError("Ollama", "did not include generated content.")
    collection = validate_output("Ollama", collection_type, content)
    thinking = getattr(message, "thinking", None)
    if thinking:
        messages.append({"role": "assistant", "content": thinking})
    messages.append({"role": "assistant", "content": content})
    input_tokens = getattr(completion, "prompt_eval_count", None)
    output_tokens = getattr(completion, "eval_count", None)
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
        if input_tokens is not None or output_tokens is not None
        else None
    )
    return collection, messages, 0, usage
