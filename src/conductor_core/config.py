"""Public configuration and request/result contracts for Conductor Core."""

import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal, get_args

from conductor_core.models import LOOP_TYPES, Loop, LoopBars
from conductor_core.music import (
    ENHARMONIC_NOTE_NAMES,
    SCALE_INTERVALS,
    ModelConfig,
    ModelInfo,
    get_model_info,
)
from conductor_core.paths import resolve_default_artifact_root
from conductor_core.provider_types import ProviderId, ProviderMessage
from conductor_core.storage import (
    MAX_GENERATIONS,
    GenerationMetadata,
    _validate_max_generations,
)
from conductor_core.variations import UnsavedLoopCode, VariationProgressStatus


def validate_variation_count(count: int = 4) -> int:
    """Validate a variation count without coercing booleans or numeric strings."""
    if type(count) is not int:
        raise TypeError("count must be an integer")
    if not 2 <= count <= 8:
        raise ValueError("count must be between 2 and 8 (inclusive)")
    return count


def validate_loop_bars(bars: int = 4) -> LoopBars:
    """Validate a loop length without coercing booleans or numeric strings."""
    if type(bars) is not int:
        raise TypeError(f"Invalid bars {bars!r}. Expected an integer")
    if bars not in LOOP_TYPES:
        raise ValueError(
            f"Invalid bars {bars!r}. Expected one of: {', '.join(map(str, LOOP_TYPES))}"
        )
    return bars


@dataclass(frozen=True)
class ProviderCredentials:
    """Provider credentials supplied by an app or script.

    API keys are left out of the printed form so logs and notebooks do not leak
    them. ``dataclasses.asdict()`` and direct attribute access still expose them.
    """

    openai_api_key: str | None = field(default=None, repr=False)
    anthropic_api_key: str | None = field(default=None, repr=False)
    google_api_key: str | None = field(default=None, repr=False)
    ollama_host: str | None = None
    openrouter_api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EngineConfig:
    """Environment, resource, and storage configuration for the core engine."""

    artifact_root: str | Path = field(default_factory=resolve_default_artifact_root)
    provider_credentials: ProviderCredentials = field(
        default_factory=ProviderCredentials
    )
    prompt_override: str | None = None
    default_soundfont_path: str | Path | None = None
    max_generations: int | None = MAX_GENERATIONS
    request_timeout: float | None = None

    def __post_init__(self) -> None:
        _validate_max_generations(self.max_generations)
        if self.request_timeout is not None and (
            isinstance(self.request_timeout, bool)
            or not isinstance(self.request_timeout, int | float)
            or not isfinite(self.request_timeout)
            or self.request_timeout <= 0
        ):
            raise ValueError("request_timeout must be None or a positive finite number")

    @classmethod
    def from_defaults(
        cls,
        artifact_root: str | Path | None = None,
        provider_credentials: ProviderCredentials | None = None,
        prompt_override: str | None = None,
        default_soundfont_path: str | Path | None = None,
        max_generations: int | None = MAX_GENERATIONS,
        request_timeout: float | None = None,
    ) -> "EngineConfig":
        """Create a config using Core defaults plus caller-provided overrides."""
        return cls(
            artifact_root=(
                artifact_root
                if artifact_root is not None
                else resolve_default_artifact_root()
            ),
            provider_credentials=provider_credentials or ProviderCredentials(),
            prompt_override=prompt_override,
            default_soundfont_path=default_soundfont_path,
            max_generations=max_generations,
            request_timeout=request_timeout,
        )


@dataclass(frozen=True)
class GenerationRequest:
    """One prompt-to-loop generation request.

    ``use_thinking=False`` turns reasoning off where the provider allows it,
    otherwise it selects the model's lowest supported effort; each model's
    ``thinking_off`` metadata reports which. The requested ``effort`` is used
    unchanged when thinking is enabled.
    """

    key: str
    scale: str
    description: str
    model: str
    provider: ProviderId = field(kw_only=True)
    temperature: float = 0.0
    use_thinking: bool = False
    effort: str | None = None
    prompt_override: str | None = None
    render_audio: bool = False
    soundfont_path: str | os.PathLike | None = None
    ollama_num_ctx: int | None = None
    # Loop length. It decides the length even if the description names another.
    bars: LoopBars = field(default=4, kw_only=True)

    def __post_init__(self) -> None:
        _validate_generation_request_fields(self)
        validate_loop_bars(self.bars)


@dataclass(frozen=True)
class VariationGenerationRequest:
    """One request for an ordered collection of complete loop alternatives."""

    key: str
    scale: str
    description: str
    model: str
    provider: ProviderId = field(kw_only=True)
    count: int = 4
    temperature: float = 0.0
    use_thinking: bool = False
    effort: str | None = None
    prompt_override: str | None = None
    render_audio: bool = False
    soundfont_path: str | os.PathLike | None = None
    ollama_num_ctx: int | None = None
    # Length of every variation, as in GenerationRequest.
    bars: LoopBars = field(default=4, kw_only=True)

    def __post_init__(self) -> None:
        _validate_generation_request_fields(self)
        validate_variation_count(self.count)
        validate_loop_bars(self.bars)


def _cloud_model_config(
    provider: ProviderId, model: str, catalog: ModelInfo
) -> ModelConfig:
    if not isinstance(provider, str):
        raise TypeError(f"Invalid provider {provider!r}. Expected a string")
    if provider not in get_args(ProviderId):
        raise ValueError(
            f"Invalid provider {provider!r}. Expected one of: {', '.join(get_args(ProviderId))}"
        )
    config = catalog["models"].get(provider, {}).get(model)
    if config is None:
        raise ValueError(f"Model {model!r} is not registered for {provider}")
    return config


def _validate_generation_request_fields(
    request: GenerationRequest | VariationGenerationRequest,
) -> None:
    """Validate fields shared by singular and variation generation requests."""
    valid_keys = tuple(note for notes in ENHARMONIC_NOTE_NAMES for note in notes)
    if not isinstance(request.key, str):
        raise TypeError(f"Invalid key {request.key!r}. Expected a string")
    if request.key not in valid_keys:
        raise ValueError(
            f"Invalid key {request.key!r}. Expected one of: {', '.join(valid_keys)}"
        )

    if not isinstance(request.scale, str):
        raise TypeError(f"Invalid scale {request.scale!r}. Expected a string")
    if request.scale.lower() not in SCALE_INTERVALS:
        raise ValueError(
            f"Invalid scale {request.scale!r}. Expected one of: "
            f"{', '.join(SCALE_INTERVALS)} (case-insensitive)"
        )

    for field_name, value in (
        ("description", request.description),
        ("model", request.model),
    ):
        if not isinstance(value, str):
            raise TypeError(f"Invalid {field_name} {value!r}. Expected a string")
        if not value.strip():
            raise ValueError(
                f"Invalid {field_name} {value!r}. Expected a nonblank string"
            )

    if request.provider != "Ollama":
        _cloud_model_config(request.provider, request.model, get_model_info())

    if isinstance(request.temperature, bool) or not isinstance(
        request.temperature, int | float
    ):
        raise TypeError(
            f"Invalid temperature {request.temperature!r}. Expected a finite number"
        )
    if not isfinite(request.temperature) or not 0.0 <= request.temperature <= 2.0:
        raise ValueError(
            f"Invalid temperature {request.temperature!r}. "
            "Expected a finite number between 0.0 and 2.0 (inclusive)"
        )

    for field_name, value in (
        ("use_thinking", request.use_thinking),
        ("render_audio", request.render_audio),
    ):
        if type(value) is not bool:
            raise TypeError(f"Invalid {field_name} {value!r}. Expected a boolean")

    if request.effort is not None and not isinstance(request.effort, str):
        raise TypeError(f"Invalid effort {request.effort!r}. Expected a string or None")

    if request.ollama_num_ctx is not None:
        if isinstance(request.ollama_num_ctx, bool) or not isinstance(
            request.ollama_num_ctx, int
        ):
            raise TypeError(
                f"Invalid ollama_num_ctx {request.ollama_num_ctx!r}. "
                "Expected an integer or None"
            )
        if request.ollama_num_ctx <= 0:
            raise ValueError(
                f"Invalid ollama_num_ctx {request.ollama_num_ctx!r}. "
                "Expected a positive integer or None"
            )

    if request.prompt_override is not None:
        if not isinstance(request.prompt_override, str):
            raise TypeError(
                f"Invalid prompt_override {request.prompt_override!r}. "
                "Expected a string or None"
            )
        if not request.prompt_override.strip():
            raise ValueError(
                f"Invalid prompt_override {request.prompt_override!r}. "
                "Expected a nonblank string or None"
            )

    if request.soundfont_path is not None:
        if not isinstance(request.soundfont_path, str | os.PathLike):
            raise TypeError(
                f"Invalid soundfont_path {request.soundfont_path!r}. "
                "Expected a string, os.PathLike, or None"
            )
        if (
            isinstance(request.soundfont_path, str)
            and not request.soundfont_path.strip()
        ):
            raise ValueError(
                f"Invalid soundfont_path {request.soundfont_path!r}. "
                "Expected a nonblank string, os.PathLike, or None"
            )


@dataclass(frozen=True)
class ProgressEvent:
    """Structured progress event emitted by the synchronous engine."""

    stage: str
    message: str
    detail: str | None = None
    batch_id: str | None = None
    variation_index: int | None = None
    status: VariationProgressStatus | None = None

    def __post_init__(self) -> None:
        if self.batch_id is not None and (
            not isinstance(self.batch_id, str) or not self.batch_id.strip()
        ):
            raise ValueError("batch_id must be a nonblank string or None")
        if self.variation_index is not None and (
            type(self.variation_index) is not int or not 0 <= self.variation_index <= 7
        ):
            raise ValueError("variation_index must be an integer between 0 and 7")
        if self.status is not None and self.status not in get_args(
            VariationProgressStatus
        ):
            raise ValueError("unknown variation progress status")


@dataclass(frozen=True)
class GenerationResult:
    """Complete result of a generated loop and its persisted artifacts."""

    generation_id: str
    loop: Loop
    midi_path: str
    audio_path: str | None
    messages: list[ProviderMessage]
    cost: float | None
    metadata: GenerationMetadata
    warnings: list[str] = field(default_factory=list)
    status: Literal["complete"] = field(default="complete", init=False)


@dataclass(frozen=True)
class GenerationFailure:
    """A paid-for loop that Core could not save. No files or history remain.

    Attributes:
        code: "midi_failed" when the loop could not be converted to MIDI, so
            saving again will not help. "save_failed" when the files could not
            be written; the loop itself can still be exported.
        error: The original exception.
        loop: Validated loop from the provider.
        messages: Provider messages, as in ``GenerationResult``.
        cost: Provider cost, or None when unavailable.
    """

    code: UnsavedLoopCode
    error: Exception
    loop: Loop
    messages: list[ProviderMessage]
    cost: float | None
    status: Literal["failed"] = field(default="failed", init=False)
