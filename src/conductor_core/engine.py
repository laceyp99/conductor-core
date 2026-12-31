"""Synchronous prompt-to-loop generation engine."""

import json
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from uuid import uuid4

from mido import MidiFile

from conductor_core import music, playback, routing
from conductor_core.config import (
    EngineConfig,
    GenerationFailure,
    GenerationRequest,
    GenerationResult,
    ProgressEvent,
    VariationGenerationRequest,
)
from conductor_core.errors import AudioRenderingError
from conductor_core.midi import loop_to_midi
from conductor_core.models import Loop
from conductor_core.storage import (
    FilesystemArtifactStore,
    GenerationMetadata,
    GenerationWorkspace,
)
from conductor_core.variations import (
    UnsavedLoopCode,
    VariationBatchMetadata,
    VariationBatchResult,
    VariationDiagnostic,
    VariationFailure,
    VariationProgressStatus,
    VariationResult,
)

logger = logging.getLogger(__name__)

# Synchronous progress listener. Core ignores whatever it returns, and logs and
# ignores any exception it raises.
ProgressCallback = Callable[[ProgressEvent], object]

# Renders are FluidSynth/FFmpeg subprocesses. Each loads its own copy of the
# SoundFont, so cap concurrency to bound peak memory.
_MAX_AUDIO_RENDER_WORKERS = 4


def _user_prompt(request: GenerationRequest | VariationGenerationRequest) -> str:
    """Build the provider message with the key's spelled scale notes and triads."""
    notes = ", ".join(music.spell_scale(request.key, request.scale))
    chords = ", ".join(music.spell_triads(request.key, request.scale))
    return (
        f"Key: {request.key} {request.scale}\n"
        f"Scale notes: {notes}\n"
        f"Chords: {chords}\n\n"
        f"{request.description}."
    )


class LoopGenerationEngine:
    """Synchronous Core engine for provider-backed loop generation."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        store: FilesystemArtifactStore | None = None,
    ) -> None:
        self.config: EngineConfig = config or EngineConfig.from_defaults()
        self.store: FilesystemArtifactStore = store or FilesystemArtifactStore(
            self.config.artifact_root,
            max_generations=self.config.max_generations,
        )

    def _emit(
        self,
        progress_callback: ProgressCallback | None,
        stage: str,
        message: str,
        detail: str | None = None,
        *,
        batch_id: str | None = None,
        variation_index: int | None = None,
        status: VariationProgressStatus | None = None,
    ) -> None:
        if progress_callback is None:
            return
        event = ProgressEvent(
            stage=stage,
            message=message,
            detail=detail,
            batch_id=batch_id,
            variation_index=variation_index,
            status=status,
        )
        try:
            progress_callback(event)
        # A broken listener must not cost the caller a paid-for result.
        except Exception:
            logger.exception("Progress callback failed during %s", stage)

    def generate(
        self,
        request: GenerationRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> GenerationResult | GenerationFailure:
        """Generate a loop and persist MIDI/messages/metadata artifacts.

        Provider errors are raised. Once the provider has returned a valid loop,
        a failure to convert or save it is returned as a ``GenerationFailure``
        with the loop, messages, and cost.
        """
        prompt = _user_prompt(request)
        system_prompt = (
            request.prompt_override
            or self.config.prompt_override
            or music.get_loop_prompt()
        )

        self._emit(progress_callback, "provider_call", "Generating MIDI...")
        provider_result = routing.generate_midi(
            provider=request.provider,
            model_choice=request.model,
            prompt=prompt,
            temp=request.temperature,
            use_thinking=request.use_thinking,
            effort=request.effort,
            ollama_num_ctx=request.ollama_num_ctx,
            provider_credentials=self.config.provider_credentials,
            request_timeout=self.config.request_timeout,
            system_prompt=system_prompt,
        )

        def failure(code: UnsavedLoopCode, error: Exception) -> GenerationFailure:
            return GenerationFailure(
                code=code,
                error=error,
                loop=provider_result.loop,
                messages=provider_result.messages,
                cost=provider_result.cost,
            )

        self._emit(progress_callback, "midi", "Processing MIDI...")
        midi = MidiFile()
        try:
            warnings = loop_to_midi(midi, provider_result.loop)
        except Exception as exc:
            logger.exception("Failed to convert the generated loop to MIDI")
            return failure("midi_failed", exc)

        workspace = None
        finalized = False
        try:
            workspace = self.store.create_generation_workspace()
            midi.save(workspace.midi_path)

            with open(workspace.messages_path, "w", encoding="utf-8") as messages_file:
                json.dump(provider_result.messages, messages_file, indent=2)

            metadata = self.store.finalize_generation(
                workspace=workspace,
                prompt=request.description,
                key=request.key,
                scale=request.scale,
                model=request.model,
                provider=provider_result.provider,
                temperature=request.temperature,
                use_thinking=request.use_thinking,
                effort=request.effort,
                cost=provider_result.cost,
            )
            finalized = True
        except Exception as exc:
            logger.exception("Failed to save the generated loop")
            return failure("save_failed", exc)
        finally:
            if workspace is not None and not finalized:
                self._discard_workspace(workspace)

        if request.render_audio:
            self._emit(progress_callback, "audio", "Rendering Audio...")
            metadata, audio_warnings = self._render_optional_audio(
                metadata, request.soundfont_path
            )
            warnings.extend(audio_warnings)
        return GenerationResult(
            generation_id=metadata.id,
            loop=provider_result.loop,
            midi_path=metadata.midi_path,
            audio_path=metadata.audio_path,
            messages=provider_result.messages,
            cost=provider_result.cost,
            metadata=metadata,
            warnings=warnings,
        )

    def generate_variations(
        self,
        request: VariationGenerationRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> VariationBatchResult:
        """Generate one ordered variation batch and save each variation.

        The shared provider response is saved to batch history before any
        variation. A variation that cannot be saved is returned in ``failures``
        and does not stop the others. If batch history cannot be saved, nothing
        is written and every variation is returned in ``failures``.

        If the provider returns fewer variations than requested, all of them are
        saved. If it returns more, only the first ``request.count`` are.
        """
        batch_id = uuid4().hex
        self._emit(
            progress_callback,
            "variations",
            "Generating variations...",
            batch_id=batch_id,
            status="started",
        )

        try:
            system_prompt = (
                request.prompt_override
                or self.config.prompt_override
                or music.get_variation_prompt()
            )
            prompt_version = (
                "override"
                if request.prompt_override or self.config.prompt_override
                else music.VARIATION_PROMPT_VERSION
            )
            prompt = _user_prompt(request)
            max_generations = self.store.max_generations
            if max_generations is not None and request.count > max_generations:
                raise ValueError(
                    f"Requested {request.count} variations, but this store retains "
                    f"at most {max_generations} generations. Set "
                    f"max_generations >= {request.count} or None."
                )
            provider_result = routing.generate_variations(
                provider=request.provider,
                model_choice=request.model,
                prompt=prompt,
                count=request.count,
                temp=request.temperature,
                use_thinking=request.use_thinking,
                effort=request.effort,
                ollama_num_ctx=request.ollama_num_ctx,
                provider_credentials=self.config.provider_credentials,
                request_timeout=self.config.request_timeout,
                system_prompt=system_prompt,
            )
            received_count = len(provider_result.variations)
            metadata = VariationBatchMetadata(
                batch_id=batch_id,
                model=request.model,
                provider=provider_result.provider,
                prompt_version=prompt_version,
                requested_count=request.count,
                received_count=received_count,
                messages=provider_result.messages,
                usage=provider_result.usage,
                cost=provider_result.cost,
            )

            diagnostics = []
            if received_count != request.count:
                message = (
                    f"Provider returned {received_count} variations; "
                    f"expected {request.count}."
                )
                if received_count > request.count:
                    message += f" Kept the first {request.count}."
                diagnostics.append(
                    VariationDiagnostic(code="wrong_count", message=message)
                )
            if not received_count:
                result = VariationBatchResult(
                    metadata=metadata, diagnostics=tuple(diagnostics)
                )
                self._emit(
                    progress_callback,
                    "variations",
                    "Variation generation failed.",
                    batch_id=batch_id,
                    status="failed",
                )
                return result

            loops = provider_result.variations[: request.count]
            items, failures = self._persist_variations(
                loops,
                request,
                metadata,
                progress_callback,
            )
            if request.render_audio and items:
                items = self._render_variations(items, request.soundfont_path)
            unsaved_codes = [failure.code for failure in failures]
            reasons: tuple[tuple[UnsavedLoopCode, str], ...] = (
                ("midi_failed", "converted to MIDI"),
                ("save_failed", "saved"),
            )
            for code, action in reasons:
                if unsaved := unsaved_codes.count(code):
                    message = (
                        f"{unsaved} of {len(loops)} variations could not be {action}."
                    )
                    diagnostics.append(VariationDiagnostic(code=code, message=message))
            result = VariationBatchResult(
                metadata=metadata,
                items=tuple(items),
                failures=tuple(failures),
                diagnostics=tuple(diagnostics),
            )
            message = "Variation batch complete."
            if result.status != "complete":
                message = " ".join(diagnostic.message for diagnostic in diagnostics)
            self._emit(
                progress_callback,
                "variations",
                message,
                batch_id=batch_id,
                status=result.status,
            )
            return result
        except Exception:
            self._emit(
                progress_callback,
                "variations",
                "Variation generation failed.",
                batch_id=batch_id,
                status="failed",
            )
            raise

    def _persist_variations(
        self,
        loops: tuple[Loop, ...],
        request: VariationGenerationRequest,
        metadata: VariationBatchMetadata,
        progress_callback: ProgressCallback | None,
    ) -> tuple[list[VariationResult], list[VariationFailure]]:
        """Save the batch manifest, then each variation as an ordinary generation.

        The manifest comes first so a later failure cannot lose the shared
        response, usage, cost, or sibling links. Saving, retention and progress
        events stay in provider order.
        """
        workspaces: list[GenerationWorkspace] = []
        items: list[VariationResult] = []
        failures: list[VariationFailure] = []
        try:
            try:
                workspaces.extend(
                    self.store.create_generation_workspace() for _ in loops
                )
                history = self.store.save_variation_history(
                    metadata, tuple(workspace.id for workspace in workspaces)
                )
            # Without a manifest, save nothing but return the paid-for loops.
            except Exception as exc:
                logger.exception(
                    "Failed to save history for batch %s", metadata.batch_id
                )
                message = (
                    f"Batch history could not be saved: {type(exc).__name__}: {exc}"
                )
                return [], [
                    VariationFailure(
                        index=index, code="save_failed", loop=loop, message=message
                    )
                    for index, loop in enumerate(loops)
                ]

            outcomes: dict[str, Literal["saved", "failed"]] = {}

            def record_outcome(
                generation_id: str, outcome: Literal["saved", "failed"]
            ) -> None:
                # Carry missed writes forward without changing the generation result.
                outcomes[generation_id] = outcome
                try:
                    self.store._update_variation_outcomes(history.manifest, outcomes)
                except Exception as exc:
                    logger.warning(
                        "Failed to record save outcomes for batch %s: %s",
                        metadata.batch_id,
                        exc,
                        exc_info=True,
                    )

            for index, (loop, workspace) in enumerate(
                zip(loops, workspaces, strict=True)
            ):
                self._emit(
                    progress_callback,
                    "variations",
                    f"Persisting variation {index + 1} of {len(loops)}...",
                    batch_id=metadata.batch_id,
                    variation_index=index,
                    status="persisting",
                )
                code: UnsavedLoopCode = "midi_failed"
                try:
                    midi = MidiFile()
                    midi_warnings = tuple(loop_to_midi(midi, loop))
                    code = "save_failed"
                    midi.save(workspace.midi_path)
                    generation = self.store.finalize_generation(
                        workspace=workspace,
                        prompt=request.description,
                        key=request.key,
                        scale=request.scale,
                        model=request.model,
                        provider=metadata.provider,
                        temperature=request.temperature,
                        use_thinking=request.use_thinking,
                        effort=request.effort,
                        cost=None,
                        protected_generation_ids=(
                            *(item.generation.id for item in items),
                            workspace.id,
                        ),
                    )
                # One unsaved variation must not discard its paid-for siblings.
                except Exception as exc:
                    logger.exception(
                        "Failed to save variation %s of batch %s",
                        index + 1,
                        metadata.batch_id,
                    )
                    message = f"{type(exc).__name__}: {exc}"
                    failures.append(
                        VariationFailure(
                            index=index, code=code, loop=loop, message=message
                        )
                    )
                    record_outcome(workspace.id, "failed")
                    self._emit(
                        progress_callback,
                        "variations",
                        f"Could not save variation {index + 1} of {len(loops)}.",
                        message,
                        batch_id=metadata.batch_id,
                        variation_index=index,
                        status="failed",
                    )
                    continue
                record_outcome(workspace.id, "saved")
                items.append(
                    VariationResult(
                        index=index,
                        loop=loop,
                        generation=generation,
                        warnings=midi_warnings,
                    )
                )
                self._emit(
                    progress_callback,
                    "variations",
                    f"Completed variation {index + 1} of {len(loops)}.",
                    batch_id=metadata.batch_id,
                    variation_index=index,
                    status="complete",
                )
            return items, failures
        finally:
            finalized_ids = {item.generation.id for item in items}
            for workspace in workspaces:
                if workspace.id not in finalized_ids:
                    self._discard_workspace(workspace)

    def _discard_workspace(self, workspace: GenerationWorkspace) -> None:
        """Remove an unsaved workspace without hiding the generation outcome."""
        try:
            self.store.cleanup_generation_workspace(workspace)
        except (OSError, ValueError) as exc:
            logger.warning(
                "Failed to remove unsaved generation %s: %s", workspace.id, exc
            )

    def _render_variations(
        self, items: list[VariationResult], soundfont_path: str | os.PathLike | None
    ) -> list[VariationResult]:
        # Executor submission can queue a task and then fail to start a
        # worker, leaving no future for the caller. Record its outcome in the
        # task itself in case a surviving worker runs it.
        outcomes: dict[int, VariationResult | BaseException] = {}

        def render(index: int, item: VariationResult) -> None:
            try:
                generation, warnings = self._render_optional_audio(
                    item.generation, soundfont_path
                )
                outcomes[index] = item.model_copy(
                    update={
                        "generation": generation,
                        "warnings": item.warnings + warnings,
                    }
                )
            except BaseException as exc:
                outcomes[index] = exc
                raise

        scheduler_warnings: tuple[str, ...] = ()
        try:
            with ThreadPoolExecutor(
                max_workers=min(
                    len(items), os.cpu_count() or 1, _MAX_AUDIO_RENDER_WORKERS
                ),
                thread_name_prefix="conductor-audio",
            ) as pool:
                for index, item in enumerate(items):
                    pool.submit(render, index, item)
        except (RuntimeError, OSError) as exc:
            scheduler_warnings = (
                f"Audio rendering was skipped or failed. {exc}".rstrip(),
            )

        results = []
        for index, item in enumerate(items):
            outcome = outcomes.get(index)
            if isinstance(outcome, BaseException):
                raise outcome
            if outcome is None:
                outcome = item.model_copy(
                    update={"warnings": item.warnings + scheduler_warnings}
                )
            results.append(outcome)
        return results

    def _render_optional_audio(
        self, generation: GenerationMetadata, soundfont_path: str | os.PathLike | None
    ) -> tuple[GenerationMetadata, tuple[str, ...]]:
        try:
            return self.render_audio(generation.id, soundfont_path), ()
        except AudioRenderingError as exc:
            warning = f"Audio rendering was skipped or failed. {exc}".rstrip()
            return generation, (warning,)

    def render_audio(
        self, generation_id: str, soundfont_path: str | os.PathLike | None = None
    ) -> GenerationMetadata:
        """Render a saved generation and return its updated metadata.

        Uses the current engine default unless a SoundFont is supplied.
        Raises AudioRenderingError on lookup, rendering or commit failure,
        including a concurrent update of this generation in this process.
        """
        try:
            with self.store.stage_generation_audio(generation_id) as stage:
                selected = (
                    soundfont_path
                    if soundfont_path is not None
                    else self.config.default_soundfont_path
                )
                requested = os.fspath(selected) if selected is not None else None
                if isinstance(requested, bytes):
                    raise TypeError(
                        "soundfont_path must resolve to a text path, not bytes"
                    )
                resolved = playback.resolve_soundfont(requested)
                playback.midi_to_mp3(
                    stage.midi_path,
                    output_path=stage.path,
                    soundfont_name=resolved or requested,
                )
                return stage.commit(soundfont=resolved)
        except AudioRenderingError:
            raise
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            raise AudioRenderingError(detail) from exc
