"""Provider model metadata: types, validation, and the packaged registry.

"Model" here means a provider's LLM. Loop, bar, chord, and note models live in
``conductor_core.models``.
"""

import json
from copy import deepcopy
from importlib import resources
from typing import Any, NotRequired, cast

from typing_extensions import TypedDict

ModelCost = TypedDict(
    "ModelCost",
    {
        "input": float,
        "output": float,
        "cache": NotRequired[dict[str, float]],
        "cached input": NotRequired[float],
        "cache write": NotRequired[float],
        "5m cache input": NotRequired[float],
        "1h cache input": NotRequired[float],
        "cache hits/refreshes": NotRequired[float],
    },
)


class RateLimits(TypedDict):
    RPM: int | None
    TPM: int | None
    RPD: int | None


class ModelConfig(TypedDict):
    extended_thinking: bool
    max_tokens: int
    cost: ModelCost
    rate_limits: RateLimits
    thinking_off: NotRequired[str | None]
    temperature_supported: NotRequired[bool]
    effort_options: NotRequired[list[str]]
    max_thinking_budget: NotRequired[int]
    min_thinking_budget: NotRequired[int]
    thinking_fixed_temperature: NotRequired[float | None]
    always_on_adaptive_thinking: NotRequired[bool]
    thinking_off_type: NotRequired[str]


class ModelInfo(TypedDict):
    models: dict[str, dict[str, ModelConfig]]


_model_info_cache: ModelInfo | None = None

# What ``use_thinking=False`` sends: the provider's official "no reasoning"
# setting, or the model's lowest effort when reasoning cannot be turned off.
THINKING_OFF_MODES = ("disabled", "lowest_effort")

# Model-specific ``thinking`` types that turn reasoning off in place of the
# standard "disabled" type. Add a value here before using it in metadata.
THINKING_OFF_TYPES = ("between_tools",)


def _validate_model_info(model_info: dict[str, Any]) -> None:
    """Validate invariants for packaged, selectable cloud-model metadata."""
    models_by_provider = model_info.get("models")
    if not isinstance(models_by_provider, dict):
        raise ValueError("model metadata must contain a 'models' object")

    expected_rate_limit_fields = {"RPM", "TPM", "RPD"}
    for provider, models in models_by_provider.items():
        if not isinstance(models, dict):
            raise ValueError(f"model metadata for {provider} must be an object")

        for model, model_config in models.items():
            rate_limits = model_config.get("rate_limits")
            model_label = f"{provider}/{model}"
            always_on_adaptive_thinking = model_config.get(
                "always_on_adaptive_thinking", False
            )
            if not isinstance(always_on_adaptive_thinking, bool):
                raise ValueError(
                    f"{model_label} always_on_adaptive_thinking must be a boolean"
                )
            fixed_temperature = model_config.get("thinking_fixed_temperature")
            if fixed_temperature is not None and (
                isinstance(fixed_temperature, bool)
                or not isinstance(fixed_temperature, (int, float))
                or fixed_temperature < 0
            ):
                raise ValueError(
                    f"{model_label} thinking_fixed_temperature must be a "
                    "non-negative number or null"
                )
            temperature_supported = model_config.get("temperature_supported", True)
            if not isinstance(temperature_supported, bool):
                raise ValueError(
                    f"{model_label} temperature_supported must be a boolean"
                )
            if "extended_thinking" in model_config and not isinstance(
                model_config["extended_thinking"], bool
            ):
                raise ValueError(f"{model_label} extended_thinking must be a boolean")
            if fixed_temperature is not None and not temperature_supported:
                raise ValueError(
                    f"{model_label} cannot set thinking_fixed_temperature when "
                    "temperature_supported is false"
                )
            thinking_off = model_config.get("thinking_off")
            if model_config.get("extended_thinking"):
                if thinking_off not in THINKING_OFF_MODES:
                    raise ValueError(
                        f"{model_label} thinking_off must be one of: "
                        f"{', '.join(THINKING_OFF_MODES)}"
                    )
            elif thinking_off is not None:
                raise ValueError(
                    f"{model_label} thinking_off requires extended_thinking"
                )
            if not isinstance(rate_limits, dict):
                raise ValueError(f"{model_label} must define rate_limits")
            if set(rate_limits) != expected_rate_limit_fields:
                raise ValueError(
                    f"{model_label} rate_limits must contain exactly RPM, TPM, and RPD"
                )

            for field in ("RPM", "TPM", "RPD"):
                value = rate_limits[field]
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int) or value <= 0
                ):
                    raise ValueError(
                        f"{model_label} {field} must be a positive integer or null"
                    )

            # These fields form the public metadata contract consumed by routing
            # and provider cost calculations.
            if "extended_thinking" not in model_config:
                raise ValueError(f"{model_label} extended_thinking must be a boolean")
            max_tokens = model_config.get("max_tokens")
            if (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or max_tokens <= 0
            ):
                raise ValueError(f"{model_label} max_tokens must be a positive integer")
            effort_options = model_config.get("effort_options", [])
            if not isinstance(effort_options, list) or not all(
                isinstance(effort, str) for effort in effort_options
            ):
                raise ValueError(
                    f"{model_label} effort_options must be a list of strings"
                )
            for field in ("max_thinking_budget", "min_thinking_budget"):
                if field not in model_config:
                    continue
                value = model_config[field]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{model_label} {field} must be an integer")
            if (
                "thinking_off_type" in model_config
                and model_config["thinking_off_type"] not in THINKING_OFF_TYPES
            ):
                raise ValueError(
                    f"{model_label} thinking_off_type must be one of: "
                    f"{', '.join(THINKING_OFF_TYPES)}"
                )
            cost = model_config.get("cost")
            if not isinstance(cost, dict) or not all(
                isinstance(cost.get(field), (int, float))
                and not isinstance(cost.get(field), bool)
                for field in ("input", "output")
            ):
                raise ValueError(
                    f"{model_label} cost must include numeric input and output"
                )
            for field, value in cost.items():
                if field == "cache":
                    if not isinstance(value, dict) or not all(
                        isinstance(rate, (int, float)) and not isinstance(rate, bool)
                        for rate in value.values()
                    ):
                        raise ValueError(f"{model_label} cache costs must be numeric")
                elif not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"{model_label} {field} cost must be numeric")


def get_model_info() -> ModelInfo:
    """Load, validate, and cache packaged model metadata."""
    # A module-level cache keeps packaged metadata loading to one read per process.
    global _model_info_cache  # noqa: PLW0603

    if _model_info_cache is None:
        model_info_resource = resources.files("conductor_core.resources").joinpath(
            "model_list.json"
        )
        with model_info_resource.open("r", encoding="utf-8") as model_file:
            model_info = json.load(model_file)
        _validate_model_info(model_info)
        _model_info_cache = cast(ModelInfo, model_info)

    return deepcopy(_model_info_cache)
