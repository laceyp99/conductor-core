"""Shared validation for the music a provider returns."""

from json import JSONDecodeError
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from conductor_core.errors import ProviderResponseError
from conductor_core.provider_types import ProviderId

OutputT = TypeVar("OutputT", bound=BaseModel)


def validate_output(
    provider: ProviderId, output_type: type[OutputT], output: object
) -> OutputT:
    """Validate model output as ``output_type``, from JSON text or parsed data."""
    try:
        if isinstance(output, str | bytes):
            return output_type.model_validate_json(output)
        return output_type.model_validate(output)
    except ValidationError as exc:
        raise output_error(provider, output_type, exc) from exc


def output_error(
    provider: ProviderId, output_type: type[BaseModel], exc: ValidationError
) -> ProviderResponseError:
    """Describe model output that failed validation as ``output_type``."""
    return ProviderResponseError(
        provider, f"model output is not a valid {output_type.__name__}: {exc}"
    )


def unreadable_reply_error(
    provider: ProviderId, exc: JSONDecodeError | UnicodeDecodeError
) -> ProviderResponseError:
    """Describe a successful HTTP reply whose body is not readable JSON."""
    return ProviderResponseError(provider, f"reply is not readable JSON: {exc}")
