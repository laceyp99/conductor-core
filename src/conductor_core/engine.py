"""Synchronous prompt-to-loop generation engine."""

import json
import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from uuid import uuid4

from mido import MidiFile

from conductor_core import music, playback, routing
from conductor_core.config import (
    EngineConfig,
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
    GenerationWorkspace,
)
from conductor_core.variations import (
    VariationBatchMetadata,
    VariationBatchResult,
    VariationDiagnostic,
    VariationProgressStatus,
    VariationResult,
)

# Synchronous progress listener. Core ignores whatever it returns.
ProgressCallback = Callable[[ProgressEvent], object]

# (audio_path, soundfont file name, warning) from one optional audio render.
_AudioOutcome = tuple[str | None, str | None, str | None]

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
        if progress_callback:
            progress_callback(
                ProgressEvent(
                    stage=stage,
                    message=message,
                    detail=detail,
                    batch_id=batch_id,
                    variation_index=variation_index,
                    status=status,
                )
            )

    def generate(
        self,
        request: GenerationRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> GenerationResult:
        """Generate a loop and persist MIDI/messages/metadata artifacts."""
        workspace = None
        finalized = False
        warnings = []
        prompt = _user_prompt(request)
        system_prompt = (
            request.prompt_override
            or self.config.prompt_override
            or music.get_loop_prompt()
        )

        try:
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

            self._emit(progress_callback, "midi", "Processing MIDI...")
            workspace = self.store.create_generation_workspace()
            midi = MidiFile()
            warnings.extend(
                loop_to_midi(
                    midi,
                    provider_result.loop,
                )
            )
            midi.save(workspace.midi_path)

            audio_path = soundfont = None
            if request.render_audio:
                self._emit(progress_callback, "audio", "Rendering Audio...")
                audio_path, soundfont, audio_warning = self._render_optional_audio(
                    workspace, request.soundfont_path
                )
                if audio_warning:
                    warnings.append(audio_warning)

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
                soundfont=soundfont,
                audio_render_succeeded=audio_path is not None,
            )
            finalized = True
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
        finally:
            if workspace is not None and not finalized:
                self.store.cleanup_generation_workspace(workspace)

    def generate_variations(
        self,
        request: VariationGenerationRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> VariationBatchResult:
        """Generate and persist one ordered, all-or-nothing variation batch."""
        batch_id = uuid4().hex
        self._emit(
            progress_callback,
            "variations",
            "Generating variations...",
            batch_id=batch_id,
            status="started",
        )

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

        try:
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

            if received_count != request.count:
                result = VariationBatchResult(
                    metadata=metadata,
                    diagnostic=VariationDiagnostic(
                        code="wrong_count",
                        message=(
                            f"Provider returned {received_count} variations; "
                            f"expected {request.count}."
                        ),
                    ),
                )
                self._emit(
                    progress_callback,
                    "variations",
                    "Variation generation failed.",
                    batch_id=batch_id,
                    status="failed",
                )
                return result

            items = self._persist_variations(
                provider_result.variations,
                request,
                metadata,
                progress_callback,
            )
            result = VariationBatchResult(metadata=metadata, items=tuple(items))
            self.store.save_variation_history(
                metadata,
                tuple(item.generation.id for item in result.items),
            )
            self._emit(
                progress_callback,
                "variations",
                "Variation batch complete.",
                batch_id=batch_id,
                status="complete",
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
    ) -> list[VariationResult]:
        """Persist already-validated variations as ordinary generations.

        Every MIDI file is written first so audio renders can run on worker
        threads. Finalization, retention, and progress events stay on this
        thread in provider order, so each finalize protects exactly the
        variations finalized before it.
        """
        workspaces: list[GenerationWorkspace] = []
        items: list[VariationResult] = []
        pool = (
            ThreadPoolExecutor(
                max_workers=min(
                    len(loops), os.cpu_count() or 1, _MAX_AUDIO_RENDER_WORKERS
                ),
                thread_name_prefix="conductor-audio",
            )
            if request.render_audio
            else None
        )
        try:
            prepared: list[
                tuple[
                    GenerationWorkspace, tuple[str, ...], Future[_AudioOutcome] | None
                ]
            ] = []
            for loop in loops:
                workspace = self.store.create_generation_workspace()
                workspaces.append(workspace)
                midi = MidiFile()
                midi_warnings = tuple(loop_to_midi(midi, loop))
                midi.save(workspace.midi_path)
                render = (
                    pool.submit(
                        self._render_optional_audio, workspace, request.soundfont_path
                    )
                    if pool is not None
                    else None
                )
                prepared.append((workspace, midi_warnings, render))

            for index, (loop, (workspace, midi_warnings, render)) in enumerate(
                zip(loops, prepared, strict=True)
            ):
                self._emit(
                    progress_callback,
                    "variations",
                    f"Persisting variation {index + 1} of {request.count}...",
                    batch_id=metadata.batch_id,
                    variation_index=index,
                    status="persisting",
                )
                audio_path, soundfont, audio_warning = (
                    render.result() if render is not None else (None, None, None)
                )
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
                    soundfont=soundfont,
                    audio_render_succeeded=audio_path is not None,
                    protected_generation_ids=(
                        *(item.generation.id for item in items),
                        workspace.id,
                    ),
                )
                items.append(
                    VariationResult(
                        index=index,
                        loop=loop,
                        generation=generation,
                        warnings=(
                            *midi_warnings,
                            *((audio_warning,) if audio_warning else ()),
                        ),
                    )
                )
                self._emit(
                    progress_callback,
                    "variations",
                    f"Completed variation {index + 1} of {request.count}.",
                    batch_id=metadata.batch_id,
                    variation_index=index,
                    status="complete",
                )
            return items
        finally:
            # Renders write into the workspaces, so stop them before cleanup.
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            finalized_ids = {item.generation.id for item in items}
            for workspace in workspaces:
                if workspace.id not in finalized_ids:
                    self.store.cleanup_generation_workspace(workspace)

    def _render_optional_audio(
        self,
        workspace: GenerationWorkspace,
        soundfont_path: str | os.PathLike | None,
    ) -> _AudioOutcome:
        """Render the workspace MIDI to MP3 without letting failures escape.

        Returns ``(audio_path, soundfont, warning)``. ``soundfont`` is the
        resolved SoundFont's file name, set only when audio was rendered.
        ``warning`` is set only when no audio was produced.
        """
        audio_path = None
        resolved_soundfont = None
        audio_error = None
        try:
            selected_soundfont = (
                soundfont_path
                if soundfont_path is not None
                else self.config.default_soundfont_path
            )
            requested_soundfont = (
                os.fspath(selected_soundfont)
                if selected_soundfont is not None
                else None
            )
            if isinstance(requested_soundfont, bytes):
                raise TypeError("soundfont_path must resolve to a text path, not bytes")
            resolved_soundfont = playback.resolve_soundfont(requested_soundfont)
            audio_path = playback.midi_to_mp3(
                workspace.midi_path,
                output_path=workspace.audio_path,
                soundfont_name=resolved_soundfont or requested_soundfont,
            )
        except AudioRenderingError as exc:
            audio_error = str(exc)
        # Audio is optional, so any rendering failure becomes a warning.
        except Exception as exc:  # noqa: BLE001
            audio_error = (
                f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            )

        if audio_path is None:
            warning = "Audio rendering was skipped or failed."
            if audio_error:
                warning = f"{warning} {audio_error}"
            return None, None, warning
        soundfont = os.path.basename(resolved_soundfont) if resolved_soundfont else None
        return audio_path, soundfont, None
