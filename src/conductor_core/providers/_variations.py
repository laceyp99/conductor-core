"""Internal structured payload shared by variation provider adapters."""

from collections.abc import Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from conductor_core.models import Loop, Loop8, Loop16, _describe_length


class VariationCollection(BaseModel):
    """The private wire shape requested from every provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    bar_count: ClassVar[int] = 4

    variations: Sequence[Loop]

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        """Describe the requested length to the model."""
        schema = super().model_json_schema(*args, **kwargs)
        return schema if cls.bar_count == 4 else _describe_length(schema, cls.bar_count)


class VariationCollection8(VariationCollection):
    bar_count: ClassVar[int] = 8
    variations: Sequence[Loop8]


class VariationCollection16(VariationCollection):
    bar_count: ClassVar[int] = 16
    variations: Sequence[Loop16]


# One class per length, because OpenAI rejects the brackets in generic class names.
VARIATION_TYPES: dict[int, type[VariationCollection]] = {
    4: VariationCollection,
    8: VariationCollection8,
    16: VariationCollection16,
}
