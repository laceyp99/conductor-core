"""Provider-independent contracts for variation batches."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from conductor_core.models import LOOP_TYPES, Loop
from conductor_core.provider_types import ProviderMessage
from conductor_core.storage import GenerationMetadata

VariationBatchStatus = Literal["complete", "partial", "failed"]
VariationProgressStatus = Literal[
    "started", "persisting", "complete", "partial", "failed"
]
# Why a validated loop was not saved; shared by single loops and variations.
UnsavedLoopCode = Literal["midi_failed", "save_failed"]
VariationCount = Annotated[int, Field(strict=True, ge=2, le=8)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonblankString = Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")]


def _load_any_length(value: object) -> object:
    """Load saved loop data with the class for its length."""
    if isinstance(value, dict):
        for bars in (16, 8):
            if f"Bar_{bars}" in value:
                return LOOP_TYPES[bars].model_validate(value)
    return value


# A plain Loop field would drop every bar after the fourth when saved or loaded.
AnyLengthLoop = Annotated[SerializeAsAny[Loop], BeforeValidator(_load_any_length)]


class _VariationContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VariationDiagnostic(_VariationContract):
    """Machine-readable code and human-readable explanation."""

    code: Literal["wrong_count", UnsavedLoopCode]
    message: NonblankString
    location: tuple[str | NonnegativeInt, ...] | None = None


class VariationUsage(_VariationContract):
    """Batch-level token totals; unavailable measurements remain null."""

    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None
    total_tokens: NonnegativeInt | None = None


class VariationBatchMetadata(_VariationContract):
    """Information from the single shared provider request."""

    batch_id: NonblankString
    model: NonblankString
    provider: NonblankString
    prompt_version: NonblankString = "variation_gen_v1"
    requested_count: VariationCount = 4
    received_count: NonnegativeInt
    messages: list[ProviderMessage] = Field(default_factory=list)
    usage: VariationUsage | None = None
    cost: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] | None = None


class VariationResult(_VariationContract):
    """One successfully validated and finalized loop in provider order."""

    index: Annotated[int, Field(strict=True, ge=0, le=7)]
    loop: AnyLengthLoop
    generation: GenerationMetadata
    warnings: tuple[str, ...] = ()


class VariationFailure(_VariationContract):
    """One validated loop that could not be saved as a generation.

    ``code`` has the same meaning as in ``GenerationFailure``.
    """

    index: Annotated[int, Field(strict=True, ge=0, le=7)]
    code: UnsavedLoopCode
    loop: AnyLengthLoop
    message: NonblankString


class VariationBatchResult(_VariationContract):
    """The saved and unsaved loops of one batch.

    When the provider returns more loops than requested, only the first
    ``requested_count`` are kept. The rest remain in the batch messages.

    Attributes:
        metadata: Information from the shared provider request.
        items: Saved variations in provider order.
        failures: Returned variations that could not be saved, in provider order.
        status: "complete" when every requested variation was saved, "partial"
            when some were, and "failed" when none were.
        diagnostics: One entry per kind of problem: "wrong_count" when the
            provider returned a different number than requested, then
            "midi_failed" and "save_failed" when ``failures`` has that code.
            A complete batch can still have a "wrong_count" entry.
    """

    metadata: VariationBatchMetadata
    items: tuple[VariationResult, ...] = ()
    failures: tuple[VariationFailure, ...] = ()
    status: VariationBatchStatus = "failed"
    diagnostics: tuple[VariationDiagnostic, ...] = ()

    @property
    def requested_count(self) -> int:
        return self.metadata.requested_count

    @property
    def received_count(self) -> int:
        return self.metadata.received_count

    @model_validator(mode="after")
    def validate_outcome(self) -> "VariationBatchResult":
        saved = [item.index for item in self.items]
        unsaved = [failure.index for failure in self.failures]
        kept_count = min(self.received_count, self.requested_count)
        if len(saved) + len(unsaved) != kept_count:
            raise ValueError("a batch must account for every variation it kept")
        if (
            saved != sorted(saved)
            or unsaved != sorted(unsaved)
            or sorted(saved + unsaved) != list(range(kept_count))
        ):
            raise ValueError("items must use contiguous provider-order indexes")

        failure_codes = {failure.code for failure in self.failures}
        expected_codes = [
            code
            for code, present in (
                ("wrong_count", self.received_count != self.requested_count),
                ("midi_failed", "midi_failed" in failure_codes),
                ("save_failed", "save_failed" in failure_codes),
            )
            if present
        ]
        if [diagnostic.code for diagnostic in self.diagnostics] != expected_codes:
            raise ValueError(f"batch diagnostics must be {expected_codes}")

        status: VariationBatchStatus = "partial"
        if not saved:
            status = "failed"
        elif len(saved) == self.requested_count:
            status = "complete"
        if "status" in self.model_fields_set and self.status != status:
            raise ValueError("batch status must agree with item outcomes")
        # The model is frozen, so set the derived status directly.
        object.__setattr__(self, "status", status)
        self.model_fields_set.add("status")
        return self
