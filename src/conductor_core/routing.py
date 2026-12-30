"""Provider routing for Conductor Core."""

import importlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from conductor_core.config import (
    ProviderCredentials,
    _cloud_model_config,
    validate_loop_bars,
)
from conductor_core.models import LOOP_TYPES, Loop, LoopBars
from conductor_core.music import get_model_info
from conductor_core.provider_types import ProviderId, ProviderMessage
from conductor_core.providers._reasoning import _resolve_discrete_effort
from conductor_core.variations import VariationUsage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoopProviderResult:
    """Normalized result of a single provider loop request."""

    loop: Loop
    messages: list[ProviderMessage]
    cost: float | None
    provider: ProviderId


@dataclass(frozen=True)
class VariationProviderResult:
    """Normalized result of a single provider variation request."""

    variations: tuple[Loop, ...]
    provider: ProviderId
    messages: list[ProviderMessage]
    usage: VariationUsage | None
    cost: float | None


def _resolve_reasoning_effort(
    model_choice: str,
    model_config: Mapping[str, Any],
    use_thinking: bool,
    effort: str | None,
) -> str | None:
    """Validate reasoning options and return the effective provider effort."""
    effort_options = model_config.get("effort_options") or []
    effort = _resolve_discrete_effort(
        model_choice, effort_options, use_thinking, effort
    )
    if not effort_options and effort not in (None, "low"):
        logger.warning(
            "Effort %r was requested for %s, but this model does not support "
            "configurable effort; the setting will be ignored.",
            effort,
            model_choice,
        )

    if use_thinking and not model_config.get("extended_thinking"):
        logger.warning(
            "Thinking was requested for %s, but this model does not support "
            "extended thinking; the setting will be ignored.",
            model_choice,
        )

    return effort


# Cloud adapters keep their own loop_gen/variations_gen so wire schemas stay explicit.
# Adapters import their SDKs at module level, so routing imports them on first
# use to keep `import conductor_core` free of provider SDKs.
_CLOUD_ADAPTER_MODULES = {
    "OpenAI": "conductor_core.providers.openai",
    "Google": "conductor_core.providers.google",
    "Anthropic": "conductor_core.providers.anthropic",
    "OpenRouter": "conductor_core.providers.openrouter",
}


def _cloud_adapter(provider: ProviderId) -> ModuleType:
    """Import and return the adapter module for a cloud provider."""
    return importlib.import_module(_CLOUD_ADAPTER_MODULES[provider])


@dataclass(frozen=True)
class _Route:
    """Reasoning settings resolved for the requested provider."""

    effort: str | None
    # Inspected Ollama capabilities; None for cloud models.
    model_capabilities: Mapping[str, Any] | None


def _resolve_route(
    provider: ProviderId,
    model_choice: str,
    credentials: ProviderCredentials,
    use_thinking: bool,
    effort: str | None,
    request_timeout: float | None,
    ollama_num_ctx: int | None,
) -> _Route:
    """Resolve reasoning settings for the selected provider and model."""
    if provider != "Ollama":
        model_config = _cloud_model_config(provider, model_choice, get_model_info())
        if ollama_num_ctx is not None:
            logger.warning(
                "ollama_num_ctx=%r only applies to Ollama models; ignoring it for %s.",
                ollama_num_ctx,
                model_choice,
            )
        return _Route(
            effort=_resolve_reasoning_effort(
                model_choice, model_config, use_thinking, effort
            ),
            model_capabilities=None,
        )

    from conductor_core.providers import ollama as ollama_api

    status = ollama_api.get_model_status(
        model_choice,
        host_address=credentials.ollama_host,
        request_timeout=request_timeout,
    )
    if status is None:
        raise ValueError(f"Model {model_choice!r} is not installed on Ollama")
    if status.error is not None:
        raise status.error
    model_capabilities = status.capabilities
    # Successful inspection is required before routing reasoning controls.
    assert model_capabilities is not None
    return _Route(
        effort=_resolve_reasoning_effort(
            model_choice, model_capabilities, use_thinking, effort
        ),
        model_capabilities=model_capabilities,
    )


def _cloud_api_key(
    credentials: ProviderCredentials, provider: ProviderId
) -> str | None:
    """Return the configured API key for a cloud provider."""
    return {
        "OpenAI": credentials.openai_api_key,
        "Google": credentials.google_api_key,
        "Anthropic": credentials.anthropic_api_key,
        "OpenRouter": credentials.openrouter_api_key,
    }[provider]


def generate_midi(
    model_choice: str,
    prompt: str,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = "low",
    provider_credentials: ProviderCredentials | None = None,
    request_timeout: float | None = None,
    system_prompt: str | None = None,
    ollama_num_ctx: int | None = None,
    *,
    provider: ProviderId,
    bars: LoopBars = 4,
) -> LoopProviderResult:
    """Generate loop data by routing a prompt to the selected provider.

    Returns:
        A :class:`LoopProviderResult` with the generated loop, provider
        messages, total cost, and the name of the provider that handled the
        request.
    """
    validate_loop_bars(bars)
    credentials = provider_credentials or ProviderCredentials()
    route = _resolve_route(
        provider,
        model_choice,
        credentials,
        use_thinking,
        effort,
        request_timeout,
        ollama_num_ctx,
    )
    if provider == "Ollama":
        from conductor_core.providers import ollama as ollama_api

        loop, messages, loop_cost = ollama_api.loop_gen(
            prompt=prompt,
            model=model_choice,
            temp=temp,
            host_address=credentials.ollama_host,
            system_prompt=system_prompt,
            use_thinking=use_thinking,
            effort=route.effort,
            model_capabilities=route.model_capabilities,
            request_timeout=request_timeout,
            num_ctx=ollama_num_ctx,
            loop_type=LOOP_TYPES[bars],
        )
    else:
        loop, messages, loop_cost = _cloud_adapter(provider).loop_gen(
            prompt=prompt,
            model=model_choice,
            temp=temp,
            use_thinking=use_thinking,
            effort=route.effort,
            api_key=_cloud_api_key(credentials, provider),
            system_prompt=system_prompt,
            request_timeout=request_timeout,
            loop_type=LOOP_TYPES[bars],
        )
    return LoopProviderResult(
        loop=loop, messages=messages, cost=loop_cost, provider=provider
    )


def generate_variations(
    model_choice: str,
    prompt: str,
    count: int,
    temp: float = 0.0,
    use_thinking: bool = False,
    effort: str | None = "low",
    provider_credentials: ProviderCredentials | None = None,
    request_timeout: float | None = None,
    system_prompt: str | None = None,
    ollama_num_ctx: int | None = None,
    *,
    provider: ProviderId,
    bars: LoopBars = 4,
) -> VariationProviderResult:
    """Route one ordered variation collection request to a provider."""
    validate_loop_bars(bars)
    credentials = provider_credentials or ProviderCredentials()
    route = _resolve_route(
        provider,
        model_choice,
        credentials,
        use_thinking,
        effort,
        request_timeout,
        ollama_num_ctx,
    )
    variation_prompt = f"Requested variation count: {count}\n\n{prompt}"
    if provider == "Ollama":
        from conductor_core.providers import ollama as ollama_api

        collection, messages, cost, usage = ollama_api.variations_gen(
            prompt=variation_prompt,
            model=model_choice,
            temp=temp,
            host_address=credentials.ollama_host,
            system_prompt=system_prompt,
            use_thinking=use_thinking,
            effort=route.effort,
            model_capabilities=route.model_capabilities,
            request_timeout=request_timeout,
            num_ctx=ollama_num_ctx,
            loop_type=LOOP_TYPES[bars],
        )
    else:
        collection, messages, cost, usage = _cloud_adapter(provider).variations_gen(
            prompt=variation_prompt,
            model=model_choice,
            temp=temp,
            use_thinking=use_thinking,
            effort=route.effort,
            api_key=_cloud_api_key(credentials, provider),
            system_prompt=system_prompt,
            request_timeout=request_timeout,
            loop_type=LOOP_TYPES[bars],
        )
    return VariationProviderResult(
        variations=tuple(collection.variations),
        provider=provider,
        messages=messages,
        usage=usage,
        cost=cost,
    )
