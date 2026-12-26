import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from conductor_core import (
    ProgressEvent,
    VariationBatchMetadata,
    VariationBatchResult,
    VariationDiagnostic,
    VariationFailure,
    VariationGenerationRequest,
    VariationResult,
    VariationUsage,
    validate_variation_count,
)
from conductor_core.storage import GenerationMetadata


def metadata(*, received_count=2, **options):
    return VariationBatchMetadata(
        batch_id="batch-97",
        model="test-model",
        provider="test-provider",
        requested_count=2,
        received_count=received_count,
        **options,
    )


def generation(index=0):
    return GenerationMetadata(
        id=f"generation-{index}",
        timestamp=datetime(2026, 1, 2, tzinfo=UTC),
        prompt="prompt",
        key="C",
        scale="major",
        model="model",
        provider="provider",
        temperature=0.0,
        cost=None,
        midi_path=f"loop-{index}.mid",
    )


def item(index, loop):
    return VariationResult(index=index, loop=loop, generation=generation(index))


@pytest.mark.parametrize("count", range(2, 9))
def test_validate_variation_count_accepts_supported_range(count):
    assert validate_variation_count(count) == count


@pytest.mark.parametrize("count", [0, 1, -1, 9, 100])
def test_validate_variation_count_rejects_out_of_range(count):
    with pytest.raises(ValueError, match="between 2 and 8"):
        validate_variation_count(count)


@pytest.mark.parametrize("count", [True, False, 4.0, "4", None])
def test_validate_variation_count_does_not_coerce(count):
    with pytest.raises(TypeError):
        validate_variation_count(count)


def test_variation_request_is_distinct_and_strict():
    request = VariationGenerationRequest(
        key="C",
        scale="Major",
        description="warm keys",
        provider="OpenAI",
        model="gpt-4o-mini",
    )
    assert request.count == 4

    with pytest.raises(TypeError):
        VariationGenerationRequest(
            key="C",
            scale="Major",
            description="warm keys",
            provider="OpenAI",
            model="gpt-4o-mini",
            count=True,
        )


def test_complete_batch_round_trip_preserves_order_warnings_and_unicode(sample_loop):
    batch = VariationBatchResult(
        metadata=metadata(
            messages=[{"role": "user", "content": "variation 🎵"}],
            usage=VariationUsage(
                input_tokens=12, output_tokens=None, total_tokens=None
            ),
            cost=None,
        ),
        items=(
            VariationResult(
                index=0,
                loop=sample_loop,
                generation=generation(0),
                warnings=("Audio rendering was skipped.",),
            ),
            item(1, sample_loop),
        ),
    )

    encoded = batch.model_dump_json()
    payload = json.loads(encoded)
    assert payload["items"][0]["generation"]["cost"] is None
    assert payload["metadata"]["messages"][0]["content"] == "variation 🎵"
    assert VariationBatchResult.model_validate_json(encoded) == batch
    assert batch.status == "complete"


def failure(index, loop, code="save_failed"):
    return VariationFailure(index=index, code=code, loop=loop, message="OSError: full")


def diagnostics(*codes):
    return tuple(VariationDiagnostic(code=code, message="Why.") for code in codes)


@pytest.mark.parametrize(
    ("received", "saved", "unsaved", "codes", "status"),
    [
        (0, [], {}, ["wrong_count"], "failed"),
        (1, [0], {}, ["wrong_count"], "partial"),
        (1, [], {0: "midi_failed"}, ["wrong_count", "midi_failed"], "failed"),
        (2, [0, 1], {}, [], "complete"),
        (2, [1], {0: "save_failed"}, ["save_failed"], "partial"),
        (
            2,
            [],
            {0: "save_failed", 1: "midi_failed"},
            ["midi_failed", "save_failed"],
            "failed",
        ),
        (3, [0, 1], {}, ["wrong_count"], "complete"),
        (3, [0], {1: "save_failed"}, ["wrong_count", "save_failed"], "partial"),
    ],
)
def test_batch_status_and_diagnostics_follow_outcomes(
    sample_loop, received, saved, unsaved, codes, status
):
    def build(*reported):
        return VariationBatchResult(
            metadata=metadata(received_count=received),
            items=tuple(item(index, sample_loop) for index in saved),
            failures=tuple(
                failure(index, sample_loop, code) for index, code in unsaved.items()
            ),
            diagnostics=diagnostics(*reported),
        )

    batch = build(*codes)

    assert batch.status == status
    assert batch.model_dump(exclude_unset=True)["status"] == status
    assert VariationBatchResult.model_validate_json(batch.model_dump_json()) == batch
    with pytest.raises(ValidationError, match="batch diagnostics must be"):
        build(*([] if codes else ["wrong_count"]))


def test_batch_rejects_unaccounted_reordered_or_misreported_items(sample_loop):
    with pytest.raises(ValidationError, match="every variation it kept"):
        VariationBatchResult(metadata=metadata(), items=(item(0, sample_loop),))
    with pytest.raises(ValidationError, match="provider-order"):
        VariationBatchResult(
            metadata=metadata(), items=(item(1, sample_loop), item(0, sample_loop))
        )
    with pytest.raises(ValidationError, match="provider-order"):
        VariationBatchResult(
            metadata=metadata(),
            items=(item(0, sample_loop),),
            failures=(failure(0, sample_loop),),
            diagnostics=diagnostics("save_failed"),
        )
    with pytest.raises(ValidationError, match="status must agree"):
        VariationBatchResult(
            metadata=metadata(),
            items=(item(0, sample_loop), item(1, sample_loop)),
            status="partial",
        )


def test_progress_event_rejects_unknown_variation_status():
    with pytest.raises(ValueError, match="unknown variation progress status"):
        ProgressEvent(
            stage="variations",
            message="Working",
            status="unknown",  # ty: ignore[invalid-argument-type]  # Exercise runtime validation.
        )


@pytest.mark.parametrize("status", ["started", "persisting", "complete", "failed"])
def test_progress_event_accepts_variation_statuses(status):
    assert (
        ProgressEvent(stage="variations", message="Working", status=status).status
        == status
    )


def test_public_api_exports_adopted_variation_contracts():
    import conductor_core

    expected = {
        "VariationBatchStatus",
        "VariationProgressStatus",
        "VariationDiagnostic",
        "VariationFailure",
        "VariationUsage",
        "VariationBatchMetadata",
        "VariationResult",
        "VariationBatchResult",
        "VariationGenerationRequest",
        "VariationHistoryManifest",
        "VariationHistoryRecord",
        "VariationHistoryUsage",
        "VariationHistoryDiagnostic",
        "VariationHistoryDiagnosticCode",
        "VariationHistoryLookupResult",
        "VariationHistoryListResult",
        "list_variation_history",
        "get_variation_history",
        "delete_variation_history",
        "clear_variation_history",
        "validate_variation_count",
    }
    assert expected <= set(conductor_core.__all__)
    assert "VariationStatus" not in conductor_core.__all__
