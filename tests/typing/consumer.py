"""Static consumer contract sample; checked against an installed wheel only."""

from importlib import resources
from pathlib import Path
from typing import assert_type

from conductor_core import (
    EngineConfig,
    GenerationFailure,
    GenerationRequest,
    GenerationResult,
    LoopGenerationEngine,
    ProgressCallback,
    ProgressEvent,
    ProviderId,
    VariationBatchResult,
    VariationDiagnostic,
    VariationGenerationRequest,
    VariationHistoryListResult,
    VariationHistoryLookupResult,
    list_variation_history,
)
from conductor_core.models import Loop
from conductor_core.music import get_loop_prompt, get_model_info
from conductor_core.routing import LoopProviderResult, VariationProviderResult
from conductor_core.storage import (
    FilesystemArtifactStore,
    GenerationAudioStage,
    GenerationMetadata,
    stage_generation_audio,
)


def progress(event: ProgressEvent) -> str:
    assert_type(event.message, str)
    return event.message


def consume(root: Path) -> None:
    callback: ProgressCallback = progress
    store = FilesystemArtifactStore(root, max_generations=None)
    engine = LoopGenerationEngine(EngineConfig(artifact_root=root), store=store)
    request = GenerationRequest(
        "C", "major", "A melody", "gpt-6-sol", provider="OpenAI", bars=8
    )
    assert_type(request.provider, ProviderId)
    result = engine.generate(request, progress_callback=callback)
    assert_type(result, GenerationResult | GenerationFailure)
    if result.status == "failed":
        assert_type(result, GenerationFailure)
        assert_type(result.loop, Loop)
        assert_type(result.error, Exception)
        return
    assert_type(result, GenerationResult)
    assert_type(result.loop, Loop)
    assert_type(result.messages[0]["content"], str)
    assert_type(result.metadata, GenerationMetadata)
    assert_type(result.audio_path, str | None)
    assert_type(engine.render_audio(result.generation_id), GenerationMetadata)

    variations = engine.generate_variations(
        VariationGenerationRequest(
            "C", "major", "Alternatives", "gpt-6-sol", provider="OpenAI", bars=8
        ),
        progress_callback=callback,
    )
    assert_type(variations, VariationBatchResult)
    assert_type(variations.items[0].loop, Loop)
    assert_type(variations.diagnostics, tuple[VariationDiagnostic, ...])
    assert_type(variations.metadata.messages[0]["content"], str)
    assert_type(
        store.get_variation_history(variations.metadata.batch_id),
        VariationHistoryLookupResult,
    )
    assert_type(store.list_variation_history(), VariationHistoryListResult)
    workspace = store.create_generation_workspace()
    metadata = store.finalize_generation(
        workspace, "A melody", "C", "major", "gpt-6-sol", "OpenAI", 0.0
    )
    assert_type(metadata, GenerationMetadata)
    assert_type(stage_generation_audio(metadata.id), GenerationAudioStage)
    with store.stage_generation_audio(metadata.id) as stage:
        assert_type(stage.path, str)
        # A real consumer renders into stage.path before committing.
        assert_type(stage.commit(soundfont="piano.sf2"), GenerationMetadata)


def consume_routing(single: LoopProviderResult, batch: VariationProviderResult) -> None:
    assert_type(single.loop, Loop)
    assert_type(single.messages[0]["content"], str)
    assert_type(batch.variations, tuple[Loop, ...])


assert resources.files("conductor_core").joinpath("py.typed").is_file()
assert_type(get_loop_prompt(), str)
assert_type(get_model_info()["models"]["OpenAI"]["gpt-6-sol"]["max_tokens"], int)
assert_type(get_model_info()["models"]["OpenAI"]["gpt-6-sol"]["cost"]["input"], float)
assert_type(list_variation_history(), VariationHistoryListResult)
