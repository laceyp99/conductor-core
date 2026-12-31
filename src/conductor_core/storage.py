"""Generation history management for Conductor.

This module provides functionality to save, load, and manage
the history of MIDI loop generations. Each generation is stored
with its MIDI file, audio file (if available), and metadata.

Storage structure:
    ~/.conductor/core/generations/
        gen_<timestamp>/
            loop.mid        # Generated MIDI file
            loop-<timestamp>.mp3  # Optional engine preview
            messages.json   # Provider message history (if available)
            metadata.json   # Generation parameters and info

Older generations and direct finalize_generation calls may use loop.mp3.
Read the current preview path from GenerationMetadata.audio_path.
"""

import json
import logging
import os
import re
import shutil
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from threading import Lock, RLock
from types import TracebackType
from typing import Annotated, Literal, Optional, TextIO, TypeVar
from uuid import uuid4
from weakref import WeakValueDictionary

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    field_validator,
)

from conductor_core.errors import AudioCommitRecoveryError, AudioUpdateInProgressError
from conductor_core.paths import resolve_default_artifact_root

logger = logging.getLogger(__name__)

# Default generation retention limit; None keeps every generation.
MAX_GENERATIONS: int | None = None

_T = TypeVar("_T")
# A delete must not land between checking the original batch and replacing it.
_MANIFEST_WRITE_GUARD = Lock()
_FILE_ACCESS_ATTEMPTS = 5
# Match the full name so cleanup never removes a caller's similarly named directory.
_DELETING_DIRECTORY = re.compile(r"\.deleting-[0-9a-f]{8}")


def _retry_file_access(operation: Callable[[], _T]) -> _T:
    """Retry a briefly locked file, waiting 15 ms in total before raising."""
    # On Windows a concurrent reader can briefly block replacement and vice versa.
    for attempt in range(_FILE_ACCESS_ATTEMPTS - 1):
        try:
            return operation()
        except PermissionError:
            time.sleep(0.001 * 2**attempt)
    return operation()


@dataclass(frozen=True)
class _RetentionCandidate:
    """A generation directory considered by the disk-retention policy."""

    gen_id: str
    timestamp: float


class FilesystemArtifactStore:
    """Filesystem generation store bound to a caller-provided artifact root."""

    def __init__(
        self,
        artifact_root: str | Path | None = None,
        max_generations: int | None = MAX_GENERATIONS,
    ) -> None:
        self.artifact_root: str = _resolve_artifact_root(artifact_root)
        self.max_generations: int | None = _validate_max_generations(max_generations)

    def create_generation_workspace(self) -> "GenerationWorkspace":
        return _create_generation_workspace(self.artifact_root)

    def finalize_generation(
        self,
        workspace: "GenerationWorkspace",
        prompt: str,
        key: str,
        scale: str,
        model: str,
        provider: str,
        temperature: float,
        use_thinking: bool | None = None,
        effort: str | None = None,
        cost: float | None = None,
        soundfont: str | None = None,
        audio_render_succeeded: bool | None = None,
        *,
        protected_generation_ids: tuple[str, ...] = (),
    ) -> "GenerationMetadata":
        """Finalize with optional generation IDs protected from this retention pass."""
        return _finalize_generation(
            self.artifact_root,
            workspace=workspace,
            prompt=prompt,
            key=key,
            scale=scale,
            model=model,
            provider=provider,
            temperature=temperature,
            use_thinking=use_thinking,
            effort=effort,
            cost=cost,
            soundfont=soundfont,
            audio_render_succeeded=audio_render_succeeded,
            max_generations=self.max_generations,
            protected_generation_ids=protected_generation_ids,
        )

    def cleanup_generation_workspace(self, workspace: "GenerationWorkspace") -> bool:
        return _cleanup_generation_workspace(self.artifact_root, workspace)

    def stage_generation_audio(self, gen_id: str) -> "GenerationAudioStage":
        """Own a separate render path and commit audio with rollback on failure."""
        return GenerationAudioStage(self.artifact_root, gen_id)

    def load_history(self) -> list["GenerationMetadata"]:
        return _load_history(self.artifact_root)

    def get_generation(self, gen_id: str) -> Optional["GenerationMetadata"]:
        return _get_generation(self.artifact_root, gen_id)

    def delete_generation(self, gen_id: str) -> bool:
        return _delete_generation(self.artifact_root, gen_id)

    def save_variation_history(
        self, metadata: object, generation_ids: list[str] | tuple[str, ...]
    ) -> "VariationHistoryRecord":
        return _save_variation_history(self.artifact_root, metadata, generation_ids)

    def _update_variation_outcomes(
        self,
        original: "VariationHistoryManifest",
        outcomes: dict[str, Literal["saved", "failed"]],
    ) -> None:
        """Update only the batch published by this generation run."""

        def update() -> None:
            # Recheck ownership on retry in case history was deleted in the meantime.
            current = _load_variation_manifest(self.artifact_root, original.batch_id)
            if current.model_copy(update={"save_outcomes": {}}) != original:
                raise ValueError("variation batch changed during generation")
            updated = original.model_copy(update={"save_outcomes": outcomes})
            _write_variation_manifest(self.artifact_root, updated, replace=True)

        with _MANIFEST_WRITE_GUARD:
            _retry_file_access(update)

    def list_variation_history(self) -> "VariationHistoryListResult":
        """Return all valid batches and diagnostics without changing history."""
        return _list_variation_history(self.artifact_root)

    def get_variation_history(self, batch_id: str) -> "VariationHistoryLookupResult":
        return _get_variation_history(self.artifact_root, batch_id)

    def delete_variation_history(self, batch_id: str) -> bool:
        return _delete_variation_history(self.artifact_root, batch_id)

    def clear_variation_history(self) -> int:
        return _clear_variation_history(self.artifact_root)


class GenerationMetadata(BaseModel):
    """Metadata for a single generation.

    Attributes:
        id: Unique identifier (timestamp-based).
        timestamp: UTC finalization time; timezone-free stored values use local time.
        prompt: User's description/prompt.
        key: Musical key (C, D, etc.).
        scale: Major or minor.
        model: Model name used for generation.
        provider: API provider (OpenAI, Anthropic, Google, Ollama, OpenRouter).
        temperature: Temperature setting used.
        use_thinking: Whether reasoning was requested. None means not recorded.
        effort: Requested reasoning effort. None means not recorded.
        cost: API cost if available.
        midi_path: Path to the MIDI file.
        audio_path: Path to the audio file, or None when unavailable.
        audio_status: Audio availability at load or save time, excluded from storage.
        messages_path: Path to the provider message history file.
        soundfont: SoundFont filename the saved audio was rendered with, kept even
            if that audio file is missing.
    """

    id: str
    timestamp: datetime
    prompt: str
    key: str
    scale: str
    model: str
    provider: str
    temperature: float
    use_thinking: bool | None = None
    effort: str | None = None
    cost: float | None = None
    midi_path: str
    audio_path: str | None = None
    audio_status: Literal["present", "missing", "not_rendered"] = Field(
        default_factory=lambda data: (
            "present" if data["audio_path"] else "not_rendered"
        ),
    )
    messages_path: str | None = None
    soundfont: str | None = None


NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonblankString = Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")]


class _VariationHistoryContract(BaseModel):
    """Strict immutable base for public variation-history contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class VariationHistoryUsage(_VariationHistoryContract):
    """Token totals recorded for the single shared provider request."""

    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None
    total_tokens: NonnegativeInt | None = None


class VariationHistoryManifest(_VariationHistoryContract):
    """Versioned durable index for one variation batch, saved before its items."""

    schema_version: Literal[1] = 1
    batch_id: NonblankString
    created_at: datetime
    model: NonblankString
    provider: NonblankString
    prompt_version: NonblankString
    requested_count: Annotated[int, Field(strict=True, ge=2, le=8)]
    received_count: NonnegativeInt | None = None
    messages: tuple[dict[str, JsonValue], ...] = ()
    usage: VariationHistoryUsage | None = None
    cost: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] | None = None
    generation_ids: tuple[NonblankString, ...]
    save_outcomes: dict[str, Literal["saved", "failed"]] = Field(default_factory=dict)

    @field_validator("generation_ids")
    @classmethod
    def _validate_generation_ids(cls, ids: tuple[str, ...]) -> tuple[str, ...]:
        if not ids:
            raise ValueError(
                "generation ID count must match the variations being saved"
            )
        if len(set(ids)) != len(ids):
            raise ValueError("variation generation IDs must be unique")
        return ids


class VariationHistoryRecord(_VariationHistoryContract):
    """A manifest resolved against generation history as it exists right now."""

    manifest: VariationHistoryManifest
    generations: tuple[GenerationMetadata, ...]
    missing_generation_ids: tuple[str, ...]
    invalid_generation_ids: tuple[str, ...] = ()

    @property
    def save_outcomes(self) -> dict[str, Literal["saved", "failed", "unknown"]]:
        """Original save results, independent of current file availability."""
        return {
            generation_id: self.manifest.save_outcomes.get(generation_id, "unknown")
            for generation_id in self.manifest.generation_ids
        }


VariationHistoryDiagnosticCode = Literal[
    "manifest_missing",
    "manifest_invalid",
    "generation_missing",
    "generation_invalid",
]


class VariationHistoryDiagnostic(_VariationHistoryContract):
    """A machine-readable problem found during a read-only history lookup."""

    code: VariationHistoryDiagnosticCode
    batch_id: str
    generation_id: str | None = None
    message: str


class VariationHistoryLookupResult(_VariationHistoryContract):
    """One batch record, or diagnostics explaining why it is unavailable."""

    record: VariationHistoryRecord | None = None
    diagnostics: tuple[VariationHistoryDiagnostic, ...] = ()


class VariationHistoryListResult(_VariationHistoryContract):
    """All valid batch records and diagnostics from the history directory."""

    records: tuple[VariationHistoryRecord, ...] = ()
    diagnostics: tuple[VariationHistoryDiagnostic, ...] = ()


class GenerationWorkspace(BaseModel):
    """Canonical artifact paths for a generation in progress.

    Workspaces created by Core retain their resolved artifact root internally so
    lifecycle operations are not redirected if the process environment changes.
    """

    id: str
    directory: str
    midi_path: str
    audio_path: str
    messages_path: str
    metadata_path: str
    _artifact_root: str | None = PrivateAttr(default=None)


def _resolve_artifact_root(artifact_root: str | Path | None = None) -> str:
    selected_root = (
        artifact_root if artifact_root is not None else resolve_default_artifact_root()
    )
    return str(selected_root)


def _ensure_generations_dir(artifact_root: str | Path | None = None) -> None:
    """Ensure the shared generations directory exists, including concurrent use."""
    root = _resolve_artifact_root(artifact_root)
    os.makedirs(root, exist_ok=True)
    logger.debug("Ensured generations directory: %s", root)


def _generate_id() -> str:
    """Generate a unique ID for a generation based on UTC time.

    Returns:
        str: A unique identifier string.
    """
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


def _get_generation_dir(gen_id: str, artifact_root: str | Path | None = None) -> str:
    """Get the directory path for a specific generation.

    Args:
        gen_id: The generation ID.

    Returns:
        str: Path to the generation's directory.
    """
    _validate_generation_id(gen_id)

    root = Path(_resolve_artifact_root(artifact_root)).resolve()
    generation_name = f"gen_{gen_id}"
    # Before Python 3.13, Path.resolve() raises RuntimeError for a self-pointing link.
    candidate = Path(os.path.realpath(root / generation_name))
    if candidate.parent != root or candidate.name != generation_name:
        raise ValueError("generation path must be a direct child of the artifact root")

    return str(candidate)


def _validate_generation_id(gen_id: str) -> None:
    """Reject generation IDs that can be interpreted as filesystem paths."""
    if (
        not isinstance(gen_id, str)
        or not gen_id
        or gen_id in {".", ".."}
        or "/" in gen_id
        or "\\" in gen_id
        or "\x00" in gen_id
    ):
        raise ValueError("generation ID must be a non-empty path component")


def _validate_batch_id(batch_id: str) -> None:
    """Reject batch IDs that can be interpreted as filesystem paths."""
    if (
        not isinstance(batch_id, str)
        or not batch_id
        or batch_id in {".", ".."}
        or "/" in batch_id
        or "\\" in batch_id
        or "\x00" in batch_id
    ):
        raise ValueError("batch ID must be a non-empty path component")


def _get_variations_dir(artifact_root: str | Path) -> Path:
    """Return the variation-history directory owned by this artifact root."""
    artifact_path = Path(_resolve_artifact_root(artifact_root)).resolve()
    candidate = (artifact_path / "variations").resolve()
    if candidate.parent != artifact_path or candidate.name != "variations":
        raise ValueError("variations path must be a direct child of the artifact root")
    return candidate


def _get_variation_manifest_path(artifact_root: str | Path, batch_id: str) -> Path:
    _validate_batch_id(batch_id)
    root = _get_variations_dir(artifact_root)
    name = f"batch_{batch_id}.json"
    candidate = (root / name).resolve()
    if candidate.parent != root or candidate.name != name:
        raise ValueError(
            "variation manifest must be a direct child of its history root"
        )
    return candidate


def _build_workspace(
    gen_id: str, artifact_root: str | Path | None = None
) -> GenerationWorkspace:
    """Build the canonical path set for a generation ID."""
    root = _resolve_artifact_root(artifact_root)
    gen_dir = _get_generation_dir(gen_id, root)
    workspace = GenerationWorkspace(
        id=gen_id,
        directory=gen_dir,
        midi_path=os.path.join(gen_dir, "loop.mid"),
        audio_path=os.path.join(gen_dir, "loop.mp3"),
        messages_path=os.path.join(gen_dir, "messages.json"),
        metadata_path=os.path.join(gen_dir, "metadata.json"),
    )
    workspace._artifact_root = root
    return workspace


def _workspace_artifact_root(workspace: GenerationWorkspace) -> str:
    """Return the root pinned when Core created a generation workspace."""
    if workspace._artifact_root is None:
        raise ValueError("workspace must be created by Conductor Core")
    return workspace._artifact_root


def _validate_workspace(
    artifact_root: str | Path, workspace: GenerationWorkspace
) -> GenerationWorkspace:
    """Require every workspace path to match the store's canonical path set."""
    canonical = _build_workspace(workspace.id, artifact_root)
    for field_name in (
        "directory",
        "midi_path",
        "audio_path",
        "messages_path",
        "metadata_path",
    ):
        supplied_path = Path(getattr(workspace, field_name)).resolve()
        canonical_path = Path(getattr(canonical, field_name)).resolve()
        if supplied_path != canonical_path:
            raise ValueError(
                f"workspace {field_name} does not match generation {workspace.id!r} "
                "under this artifact root"
            )

    return canonical


def _validate_artifact_file(
    path: str, *, required: bool, allow_hard_links: bool = False
) -> str | None:
    """Validate a regular artifact, rejecting hard links unless explicitly allowed."""
    try:
        file_stat = os.lstat(path)
    except FileNotFoundError:
        if required:
            raise
        return None

    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attributes = getattr(file_stat, "st_file_attributes", 0)
    if stat.S_ISLNK(file_stat.st_mode) or file_attributes & reparse_point:
        raise ValueError(
            f"artifact path must not be a symbolic link or reparse point: {path}"
        )
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"artifact path must be a regular file: {path}")
    if not allow_hard_links and file_stat.st_nlink != 1:
        raise ValueError(f"artifact path must not be hard linked: {path}")

    return path


def _open_temporary_file(directory: str | Path, prefix: str) -> TextIO:
    """Create a private text file beside its destination, raising if denied.

    ``tempfile`` is avoided under the artifact root. On Windows it mistakes a
    folder that denies writes for a name collision and retries for hours.
    """
    return open(
        os.path.join(directory, f"{prefix}{uuid4().hex}.tmp"),
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    )


def _cleanup_temporary_file(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("Could not clean up temporary file %s", path, exc_info=True)


def _soundfont_name(soundfont: str | None) -> str | None:
    """Record a SoundFont by file name so metadata never holds its local path."""
    return os.path.basename(soundfont) if soundfont else soundfont


def _prepare_metadata_file(path: str, metadata: GenerationMetadata) -> str:
    """Serialize metadata beside its destination before promoting any artifacts.

    Artifact paths are stored as file names relative to the generation directory,
    so records never contain the local artifact root. Loading rebinds them.
    """
    stored = metadata.model_copy(
        update={
            field: os.path.basename(value)
            for field in ("midi_path", "audio_path", "messages_path")
            if (value := getattr(metadata, field)) is not None
        }
    )
    directory = os.path.dirname(path)
    metadata_file = _open_temporary_file(directory, ".metadata-")
    temporary_path = metadata_file.name
    try:
        with metadata_file:
            metadata_file.write(
                stored.model_dump_json(indent=2, exclude={"audio_status"})
            )
    except BaseException:
        _cleanup_temporary_file(temporary_path)
        raise
    return temporary_path


def _write_metadata_file(path: str, metadata: GenerationMetadata) -> None:
    """Atomically replace metadata without following an existing destination link."""
    temporary_path = _prepare_metadata_file(path, metadata)
    try:
        _retry_file_access(lambda: os.replace(temporary_path, path))
    finally:
        _cleanup_temporary_file(temporary_path)


def _metadata_values(metadata: object) -> dict[str, object]:
    """Convert batch metadata without importing the variation result module."""
    if isinstance(metadata, BaseModel):
        return metadata.model_dump(mode="json")
    if isinstance(metadata, dict):
        return dict(metadata)
    fields = (
        "batch_id",
        "model",
        "provider",
        "prompt_version",
        "requested_count",
        "received_count",
        "messages",
        "usage",
        "cost",
    )
    try:
        return {field: getattr(metadata, field) for field in fields}
    except AttributeError as exc:
        raise TypeError(
            "metadata must provide variation batch metadata fields"
        ) from exc


def _load_referenced_generation(
    artifact_root: str | Path, generation_id: str
) -> tuple[GenerationMetadata | None, Literal["missing", "invalid"] | None]:
    try:
        _validate_generation_id(generation_id)
        return _load_generation_metadata(artifact_root, generation_id), None
    except FileNotFoundError:
        generation_dir = Path(_resolve_artifact_root(artifact_root)) / (
            f"gen_{generation_id}"
        )
        if os.path.lexists(generation_dir):
            return None, "invalid"
        return None, "missing"
    # One unreadable entry must not hide the rest of history; log it and move on.
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Invalid generation %s in variation history: %s", generation_id, exc
        )
        return None, "invalid"


def _resolve_variation_manifest(
    artifact_root: str | Path, manifest: VariationHistoryManifest
) -> VariationHistoryRecord:
    generations = []
    missing_ids = []
    invalid_ids = []
    for generation_id in manifest.generation_ids:
        generation, status = _load_referenced_generation(artifact_root, generation_id)
        if status == "missing":
            missing_ids.append(generation_id)
        elif status == "invalid":
            invalid_ids.append(generation_id)
        else:
            assert generation is not None
            generations.append(generation)
    return VariationHistoryRecord(
        manifest=manifest,
        generations=tuple(generations),
        missing_generation_ids=tuple(missing_ids),
        invalid_generation_ids=tuple(invalid_ids),
    )


def _save_variation_history(
    artifact_root: str | Path,
    metadata: object,
    generation_ids: list[str] | tuple[str, ...],
) -> VariationHistoryRecord:
    """Atomically create a batch manifest, raising FileExistsError on ID reuse."""
    values = _metadata_values(metadata)
    ordered_ids = tuple(generation_ids)
    for generation_id in ordered_ids:
        _validate_generation_id(generation_id)
    allowed_fields = {
        "batch_id",
        "model",
        "provider",
        "prompt_version",
        "requested_count",
        "received_count",
        "messages",
        "usage",
        "cost",
    }
    manifest_values = {
        key: value for key, value in values.items() if key in allowed_fields
    }
    manifest_values.update(created_at=datetime.now(UTC), generation_ids=ordered_ids)
    manifest = VariationHistoryManifest.model_validate(manifest_values)
    kept_count = manifest.requested_count
    if manifest.received_count is not None:
        kept_count = min(kept_count, manifest.received_count)
    if len(ordered_ids) != kept_count:
        raise ValueError("generation ID count must match the variations being saved")

    _get_variations_dir(artifact_root).mkdir(parents=True, exist_ok=True)
    _write_variation_manifest(artifact_root, manifest, replace=False)
    return _resolve_variation_manifest(artifact_root, manifest)


def _write_variation_manifest(
    artifact_root: str | Path, manifest: VariationHistoryManifest, *, replace: bool
) -> None:
    manifest_path = _get_variation_manifest_path(artifact_root, manifest.batch_id)
    manifest_file = _open_temporary_file(manifest_path.parent, ".variation-")
    temporary_path = manifest_file.name
    try:
        with manifest_file:
            manifest_file.write(manifest.model_dump_json(indent=2))
        if replace:
            os.replace(temporary_path, manifest_path)
        else:
            # Initial publication must never overwrite a concurrent batch.
            os.link(temporary_path, manifest_path)
    finally:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(
                "Failed to remove temporary variation manifest %s: %s",
                temporary_path,
                exc,
            )


def _load_variation_manifest(
    artifact_root: str | Path, batch_id: str
) -> VariationHistoryManifest:
    path = _get_variation_manifest_path(artifact_root, batch_id)
    # Create-only publication links the completed file before removing its temp
    # name. Manifests also accept other hard links; generation artifacts do not.
    validated_path = _validate_artifact_file(
        str(path), required=True, allow_hard_links=True
    )
    assert validated_path is not None
    with open(validated_path, encoding="utf-8") as manifest_file:
        manifest = VariationHistoryManifest(**json.load(manifest_file))
    if manifest.batch_id != batch_id:
        raise ValueError(
            f"manifest batch ID {manifest.batch_id!r} does not match filename ID "
            f"{batch_id!r}"
        )
    return manifest


def _get_variation_history(
    artifact_root: str | Path, batch_id: str
) -> VariationHistoryLookupResult:
    _validate_batch_id(batch_id)
    try:
        manifest = _retry_file_access(
            lambda: _load_variation_manifest(artifact_root, batch_id)
        )
    except FileNotFoundError:
        return VariationHistoryLookupResult(
            diagnostics=(
                VariationHistoryDiagnostic(
                    code="manifest_missing",
                    batch_id=batch_id,
                    message=f"Variation batch {batch_id!r} does not exist.",
                ),
            )
        )
    except Exception as exc:
        logger.exception("Failed to load variation batch %s: %s", batch_id, exc)
        return VariationHistoryLookupResult(
            diagnostics=(
                VariationHistoryDiagnostic(
                    code="manifest_invalid",
                    batch_id=batch_id,
                    message=f"Variation batch {batch_id!r} is invalid: {exc}",
                ),
            )
        )
    return _lookup_variation_manifest(artifact_root, manifest)


def _lookup_variation_manifest(
    artifact_root: str | Path, manifest: VariationHistoryManifest
) -> VariationHistoryLookupResult:
    batch_id = manifest.batch_id
    record = _resolve_variation_manifest(artifact_root, manifest)
    diagnostics = tuple(
        VariationHistoryDiagnostic(
            code="generation_missing",
            batch_id=batch_id,
            generation_id=generation_id,
            message=f"Generation {generation_id!r} is missing from batch {batch_id!r}.",
        )
        for generation_id in record.missing_generation_ids
    ) + tuple(
        VariationHistoryDiagnostic(
            code="generation_invalid",
            batch_id=batch_id,
            generation_id=generation_id,
            message=f"Generation {generation_id!r} is invalid in batch {batch_id!r}.",
        )
        for generation_id in record.invalid_generation_ids
    )
    return VariationHistoryLookupResult(record=record, diagnostics=diagnostics)


def _read_variation_manifest_for_listing(
    artifact_root: str | Path, batch_id: str
) -> tuple[
    VariationHistoryManifest | None, int | None, VariationHistoryDiagnostic | None
]:
    try:
        manifest = _retry_file_access(
            lambda: _load_variation_manifest(artifact_root, batch_id)
        )
        if manifest.created_at.utcoffset() is None:
            path = _get_variation_manifest_path(artifact_root, batch_id)
            order = (
                datetime(1970, 1, 1, tzinfo=UTC).toordinal() * 86400 * 1_000_000
                + os.lstat(path).st_mtime_ns // 1_000
            )
        else:
            order = _variation_created_at_order(manifest)
        return manifest, order, None
    except Exception as exc:
        logger.exception("Failed to load variation batch %s: %s", batch_id, exc)
        return (
            None,
            None,
            VariationHistoryDiagnostic(
                code="manifest_invalid",
                batch_id=batch_id,
                message=f"Variation batch {batch_id!r} is invalid: {exc}",
            ),
        )


def _variation_created_at_order(manifest: VariationHistoryManifest) -> int:
    """Order the full supported datetime range without platform time conversion."""
    created = manifest.created_at
    microseconds = (
        created.toordinal() * 86400
        + created.hour * 3600
        + created.minute * 60
        + created.second
    ) * 1_000_000 + created.microsecond
    offset = created.utcoffset()
    if offset is not None:
        microseconds -= (
            offset.days * 86400 + offset.seconds
        ) * 1_000_000 + offset.microseconds
    return microseconds


def _list_variation_history(
    artifact_root: str | Path,
) -> VariationHistoryListResult:
    variations_dir = _get_variations_dir(artifact_root)
    if not variations_dir.is_dir():
        return VariationHistoryListResult()
    manifests = []
    malformed_diagnostics = []
    for item in variations_dir.iterdir():
        if not item.name.startswith("batch_") or item.suffix != ".json":
            continue
        batch_id = item.stem.removeprefix("batch_")
        manifest, order, diagnostic = _read_variation_manifest_for_listing(
            artifact_root, batch_id
        )
        if manifest is not None:
            assert order is not None
            key = (-order, manifest.batch_id)
            manifests.append((key, manifest))
        if diagnostic is not None:
            malformed_diagnostics.append(diagnostic)
    manifests.sort(key=lambda item: item[0])
    malformed_diagnostics.sort(key=lambda diagnostic: diagnostic.batch_id)
    results = [
        _lookup_variation_manifest(artifact_root, manifest) for _, manifest in manifests
    ]
    selected_records = tuple(result.record for result in results if result.record)
    reference_diagnostics = [
        diagnostic for result in results for diagnostic in result.diagnostics
    ]
    reference_diagnostics.sort(
        key=lambda diagnostic: (
            diagnostic.batch_id,
            diagnostic.generation_id or "",
            diagnostic.code,
        )
    )
    diagnostics = reference_diagnostics + malformed_diagnostics
    return VariationHistoryListResult(
        records=selected_records,
        diagnostics=tuple(diagnostics),
    )


def _delete_variation_history(artifact_root: str | Path, batch_id: str) -> bool:
    path = _get_variation_manifest_path(artifact_root, batch_id)
    try:
        with _MANIFEST_WRITE_GUARD:
            _retry_file_access(path.unlink)
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.exception("Failed to delete variation batch %s: %s", batch_id, exc)
        return False
    return True


def _clear_variation_history(artifact_root: str | Path) -> int:
    variations_dir = _get_variations_dir(artifact_root)
    if not variations_dir.is_dir():
        return 0
    batch_ids = (
        item.stem.removeprefix("batch_")
        for item in variations_dir.iterdir()
        if item.name.startswith("batch_") and item.suffix == ".json"
    )
    return sum(
        _delete_variation_history(artifact_root, batch_id)
        for batch_id in batch_ids
        if _read_variation_manifest_for_listing(artifact_root, batch_id)[0] is not None
    )


_AUDIO_NAME = re.compile(r"loop(-\d{8}_\d{6}_\d{6})?\.mp3")


def _stored_audio_name(stored_path: str | None) -> str | None:
    """Return the audio file name a record points to, or None for no audio.

    Metadata is the source of truth: ``None`` means Core found no valid audio,
    even if a stray file sits on disk. Older records may hold an absolute path
    from another machine, so only the final component is used. A name Core does
    not write is ignored, so the generation loads without audio.
    """
    if stored_path is None:
        return None
    name = PureWindowsPath(stored_path).name
    if not _AUDIO_NAME.fullmatch(name):
        logger.warning("Ignoring unrecognized metadata audio_path %r", name)
        return None
    return name


def _read_metadata_file(path: str) -> GenerationMetadata:
    """Validate and parse one metadata file, retrying while it is briefly locked."""

    def read() -> GenerationMetadata:
        metadata_path = _validate_artifact_file(path, required=True)
        assert metadata_path is not None
        with open(metadata_path, encoding="utf-8") as metadata_file:
            return GenerationMetadata(**json.load(metadata_file))

    return _retry_file_access(read)


def _read_workspace_metadata(workspace: GenerationWorkspace) -> GenerationMetadata:
    metadata = _read_metadata_file(workspace.metadata_path)
    if metadata.id != workspace.id:
        raise ValueError(
            f"metadata generation ID {metadata.id!r} does not match directory ID {workspace.id!r}"
        )
    return metadata


def _load_generation_metadata(
    artifact_root: str | Path, gen_id: str
) -> GenerationMetadata:
    """Load metadata and bind all artifact paths to its validated directory."""
    workspace = _build_workspace(gen_id, artifact_root)
    metadata = _read_workspace_metadata(workspace)

    # Legacy timezone-free timestamps represent local time; normalize in memory.
    metadata.timestamp = metadata.timestamp.astimezone(UTC)

    midi_path = _validate_artifact_file(workspace.midi_path, required=True)
    assert midi_path is not None
    audio_name = _stored_audio_name(metadata.audio_path)
    audio_path = (
        _validate_artifact_file(
            os.path.join(workspace.directory, audio_name), required=False
        )
        if audio_name is not None
        else None
    )
    messages_path = _validate_artifact_file(workspace.messages_path, required=False)
    metadata.midi_path = midi_path
    metadata.audio_path = audio_path
    metadata.messages_path = messages_path
    if audio_name is None:
        metadata.audio_status = "not_rendered"
        metadata.soundfont = None
    else:
        metadata.audio_status = "present" if audio_path else "missing"
    return metadata


def create_generation_workspace() -> GenerationWorkspace:
    """Create a generation directory and return its canonical artifact paths.

    Returns:
        GenerationWorkspace: The newly allocated generation workspace.

    Raises:
        RuntimeError: If a unique generation ID cannot be allocated.
    """
    return _create_generation_workspace(_resolve_artifact_root())


def _create_generation_workspace(artifact_root: str | Path) -> GenerationWorkspace:
    """Create a generation workspace under an explicit artifact root."""
    _ensure_generations_dir(artifact_root)

    for _ in range(100):
        gen_id = _generate_id()
        workspace = _build_workspace(gen_id, artifact_root)
        try:
            os.makedirs(workspace.directory)
            logger.info("Created generation workspace: %s", workspace.directory)
            return workspace
        except FileExistsError:
            continue

    raise RuntimeError("Unable to allocate a unique generation workspace")


def finalize_generation(
    workspace: GenerationWorkspace,
    prompt: str,
    key: str,
    scale: str,
    model: str,
    provider: str,
    temperature: float,
    use_thinking: bool | None = None,
    effort: str | None = None,
    cost: float | None = None,
    soundfont: str | None = None,
    audio_render_succeeded: bool | None = None,
) -> GenerationMetadata:
    """Finalize a generation after its artifacts have been written.

    Args:
        workspace: Generation workspace with canonical artifact paths.
        prompt: User's description/prompt.
        key: Musical key.
        scale: Major or minor.
        model: Model name used.
        provider: API provider.
        temperature: Temperature setting.
        use_thinking: Whether reasoning was requested (optional).
        effort: Requested reasoning effort (optional).
        cost: API cost (optional).
        soundfont: SoundFont filename used to render the audio file (optional).
        audio_render_succeeded: False omits audio without deleting the shared
            file. True publishes the direct preview if present. When omitted,
            discover audio on first save and retain recorded audio on retries.

    Returns:
        GenerationMetadata: The persisted metadata.
    """
    return _finalize_generation(
        _workspace_artifact_root(workspace),
        workspace=workspace,
        prompt=prompt,
        key=key,
        scale=scale,
        model=model,
        provider=provider,
        temperature=temperature,
        use_thinking=use_thinking,
        effort=effort,
        cost=cost,
        soundfont=soundfont,
        audio_render_succeeded=audio_render_succeeded,
        max_generations=MAX_GENERATIONS,
    )


# Waiting writers keep the lock alive. Idle generations need no registry entry.
_METADATA_LOCKS: WeakValueDictionary[str, RLock] = WeakValueDictionary()
_METADATA_GUARD = Lock()


def _metadata_lock(workspace: GenerationWorkspace) -> RLock:
    """Serialize metadata read-modify-write operations for one generation."""
    key = os.path.normcase(workspace.directory)
    with _METADATA_GUARD:
        return _METADATA_LOCKS.setdefault(key, RLock())


def _finalize_generation(
    artifact_root: str | Path,
    workspace: GenerationWorkspace,
    prompt: str,
    key: str,
    scale: str,
    model: str,
    provider: str,
    temperature: float,
    use_thinking: bool | None = None,
    effort: str | None = None,
    cost: float | None = None,
    soundfont: str | None = None,
    audio_render_succeeded: bool | None = None,
    max_generations: int | None = MAX_GENERATIONS,
    *,
    protected_generation_ids: tuple[str, ...] = (),
) -> GenerationMetadata:
    """Finalize a generation using an explicit artifact root."""
    max_generations = _validate_max_generations(max_generations)
    workspace = _validate_workspace(artifact_root, workspace)
    protected_generation_ids = tuple(
        dict.fromkeys((*protected_generation_ids, workspace.id))
    )
    if max_generations is not None and len(protected_generation_ids) > max_generations:
        raise ValueError("protected generation count exceeds max_generations")

    try:
        _validate_artifact_file(workspace.midi_path, required=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing MIDI file for generation: {workspace.midi_path}"
        ) from exc

    with _metadata_lock(workspace):
        previous = None
        if audio_render_succeeded is None:
            try:
                info = os.lstat(workspace.metadata_path)
            except FileNotFoundError:
                pass
            else:
                # Replace a hard-linked destination without reading its target.
                if info.st_nlink == 1:
                    previous = _read_workspace_metadata(workspace)

        missing_audio = False
        if audio_render_succeeded is False:
            # Direct writers share loop.mp3. Only staged renders own a disposable file.
            audio_path = None
        elif previous is not None:
            # Persist the reference even when the file is temporarily unavailable.
            name = _stored_audio_name(previous.audio_path)
            audio_path = os.path.join(workspace.directory, name) if name else None
            if audio_path:
                missing_audio = (
                    _validate_artifact_file(audio_path, required=False) is None
                )
            soundfont = previous.soundfont
        else:
            audio_path = _validate_artifact_file(
                workspace.audio_path,
                required=False,
            )

        messages_path = _validate_artifact_file(
            workspace.messages_path,
            required=False,
        )

        metadata = GenerationMetadata(
            id=workspace.id,
            timestamp=datetime.now(UTC),
            prompt=prompt,
            key=key,
            scale=scale,
            model=model,
            provider=provider,
            temperature=temperature,
            use_thinking=use_thinking,
            effort=effort,
            cost=cost,
            midi_path=workspace.midi_path,
            audio_path=audio_path,
            messages_path=messages_path,
            soundfont=_soundfont_name(soundfont) if audio_path else None,
        )

        _write_metadata_file(workspace.metadata_path, metadata)
    if missing_audio:
        metadata.audio_path = None
        metadata.audio_status = "missing"

    logger.info("Finalized generation %s in history", workspace.id)
    _enforce_limit(
        artifact_root,
        max_generations=max_generations,
        protected_generation_ids=protected_generation_ids,
    )

    return metadata


def cleanup_generation_workspace(workspace: GenerationWorkspace) -> bool:
    """Remove an unfinalized generation workspace.

    Finalized generation directories are left intact so cleanup can be called
    from broad exception handlers without deleting visible history entries.

    Args:
        workspace: Generation workspace to remove.

    Returns:
        bool: True if the workspace was removed, False otherwise.
    """
    return _cleanup_generation_workspace(_workspace_artifact_root(workspace), workspace)


def _cleanup_generation_workspace(
    artifact_root: str | Path, workspace: GenerationWorkspace
) -> bool:
    """Remove an unfinalized generation workspace."""
    workspace = _validate_workspace(artifact_root, workspace)

    if os.path.exists(workspace.metadata_path):
        return False

    if not os.path.isdir(workspace.directory):
        return False

    shutil.rmtree(workspace.directory)
    logger.info("Removed unfinalized generation workspace: %s", workspace.directory)
    return True


def _new_audio_path(directory: str) -> str:
    """Return an unused timestamped MP3 path, so each audio commit gets a new URL.

    A coarse clock can repeat a timestamp, so draw again while the name is taken.
    The cap stops a frozen clock, such as one patched in tests, from looping forever.
    """
    for _ in range(10):
        path = os.path.join(directory, f"loop-{_generate_id()}.mp3")
        if not os.path.lexists(path):
            return path
    raise RuntimeError("Unable to allocate a unique audio file name")


_AUDIO_STAGE_PREFIX = ".audio-stage-"


def _remove_stale_audio(directory: str, *, keep_audio: str, keep_stage: str) -> None:
    """Remove superseded MP3s and abandoned stages after metadata promotion.

    A file that cannot be deleted, such as one a player holds open on Windows,
    is logged and retried on the next commit.
    """
    kept = {os.path.basename(keep_audio), os.path.basename(keep_stage)}
    try:
        names = os.listdir(directory)
    except OSError:
        logger.warning("Could not list replaced audio in %s", directory, exc_info=True)
        return
    for name in names:
        if name in kept:
            continue
        path = os.path.join(directory, name)
        try:
            if _AUDIO_NAME.fullmatch(name):
                os.unlink(path)
            elif name.startswith(_AUDIO_STAGE_PREFIX):
                info = os.lstat(path)
                # Never descend into a link or Windows junction.
                if stat.S_ISDIR(info.st_mode) and not (
                    getattr(info, "st_file_attributes", 0)
                    & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                ):
                    shutil.rmtree(path)
        except OSError:
            logger.warning("Could not remove replaced audio %s", path, exc_info=True)


_AUDIO_COMMIT_GUARD = Lock()
_ACTIVE_AUDIO_COMMITS: set[tuple[str, str]] = set()


class GenerationAudioStage:
    """Single-use render context returned by stage_generation_audio()."""

    def __init__(self, artifact_root: str | Path, gen_id: str) -> None:
        self._root = _resolve_artifact_root(artifact_root)
        self._workspace = _build_workspace(gen_id, self._root)
        self._key = (
            os.path.normcase(os.path.realpath(self._root)),
            os.path.normcase(gen_id),
        )
        self._directory: str | None = None
        self._active = False
        self._entered = False
        self._used = False
        self._recovery_required = False

    @property
    def midi_path(self) -> str:
        """Path to the saved MIDI validated on stage entry."""
        return self._workspace.midi_path

    @property
    def path(self) -> str:
        """Render destination, available only inside the active context."""
        if not self._active or self._directory is None:
            raise RuntimeError("audio stage is not active")
        return os.path.join(self._directory, "loop.mp3")

    def __enter__(self) -> "GenerationAudioStage":
        if self._entered:
            raise RuntimeError("audio stage cannot be reused")
        self._entered = True
        with _AUDIO_COMMIT_GUARD:
            if self._key in _ACTIVE_AUDIO_COMMITS:
                raise AudioUpdateInProgressError(
                    "an audio update is already active for this generation"
                )
            _ACTIVE_AUDIO_COMMITS.add(self._key)
        try:
            _load_generation_metadata(self._root, self._workspace.id)
            # Not tempfile.mkdtemp, for the reason given in _open_temporary_file.
            directory = os.path.join(
                self._workspace.directory, f"{_AUDIO_STAGE_PREFIX}{uuid4().hex}"
            )
            os.mkdir(directory, 0o700)
            self._directory = directory
            self._active = True
            return self
        except BaseException:
            self._release()
            raise

    def _release(self) -> None:
        with _AUDIO_COMMIT_GUARD:
            _ACTIVE_AUDIO_COMMITS.discard(self._key)
        self._active = False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self._directory is not None and not self._recovery_required:
                try:
                    shutil.rmtree(self._directory)
                except OSError:
                    logger.warning(
                        "Could not clean up audio stage %s",
                        self._directory,
                        exc_info=True,
                    )
        finally:
            self._release()

    def commit(self, *, soundfont: str | None) -> GenerationMetadata:
        """Promote staged audio under a new file name, then replace metadata.

        The previous audio file is removed only after the metadata replacement
        succeeds, so a failed commit never touches the saved audio.
        """
        if not self._active or self._used:
            raise RuntimeError("audio stage must be active and may commit only once")
        self._used = True
        staged_audio = self.path
        _validate_artifact_file(staged_audio, required=True)
        if os.path.getsize(staged_audio) == 0:
            raise ValueError("staged audio must not be empty")
        with _metadata_lock(self._workspace):
            return self._commit_locked(staged_audio, soundfont)

    def _commit_locked(
        self, staged_audio: str, soundfont: str | None
    ) -> GenerationMetadata:
        metadata = _load_generation_metadata(self._root, self._workspace.id)
        audio_path = _new_audio_path(self._workspace.directory)
        updated = metadata.model_copy(
            update={
                "audio_path": audio_path,
                "audio_status": "present",
                "soundfont": _soundfont_name(soundfont),
            }
        )
        assert self._directory is not None
        # Keep preparation inside the stage so context cleanup owns every artifact.
        prepared_metadata = _prepare_metadata_file(
            os.path.join(self._directory, "metadata.json"), updated
        )
        os.replace(staged_audio, audio_path)
        try:
            _retry_file_access(
                lambda: os.replace(prepared_metadata, self._workspace.metadata_path)
            )
        except OSError as commit_error:
            try:
                os.unlink(audio_path)
            except OSError as rollback_error:
                # The next successful commit sweeps both the stage and orphan MP3.
                self._recovery_required = True
                raise AudioCommitRecoveryError(
                    commit_error, rollback_error, self._directory
                ) from commit_error
            raise
        _remove_stale_audio(
            self._workspace.directory, keep_audio=audio_path, keep_stage=self._directory
        )
        return updated


def stage_generation_audio(gen_id: str) -> GenerationAudioStage:
    """Stage an audio update in the default artifact root; use as a context manager."""
    return GenerationAudioStage(_resolve_artifact_root(), gen_id)


def load_history() -> list[GenerationMetadata]:
    """Load all generations from history.

    Returns:
        list: List of GenerationMetadata objects, sorted by timestamp (newest first).
    """
    return _load_history(_resolve_artifact_root())


def _load_history(artifact_root: str | Path) -> list[GenerationMetadata]:
    """Load generation history from an explicit artifact root."""
    root = _resolve_artifact_root(artifact_root)
    if not os.path.isdir(root):
        return []

    generations = []

    for item in os.listdir(root):
        if not item.startswith("gen_"):
            continue

        try:
            gen_dir = _get_generation_dir(item.removeprefix("gen_"), root)
        except ValueError as exc:
            logger.warning("Skipping unsafe generation path %s: %s", item, exc)
            continue
        if not os.path.isdir(gen_dir):
            continue

        try:
            metadata = _load_generation_metadata(root, item.removeprefix("gen_"))
            generations.append(metadata)
        except FileNotFoundError as exc:
            logger.warning(
                "Missing required artifact for generation %s: %s", item, exc.filename
            )
            continue
        # One unreadable entry must not hide the rest of history; log it and move on.
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to load generation %s: %s", item, e)
            continue

    # Sort by timestamp, newest first
    generations.sort(key=lambda g: g.timestamp, reverse=True)

    return generations


def get_generation(gen_id: str) -> GenerationMetadata | None:
    """Get a specific generation by ID.

    Args:
        gen_id: The generation ID.

    Returns:
        GenerationMetadata or None if not found.
    """
    return _get_generation(_resolve_artifact_root(), gen_id)


def _get_generation(
    artifact_root: str | Path, gen_id: str
) -> GenerationMetadata | None:
    """Get a specific generation from an explicit artifact root."""
    _validate_generation_id(gen_id)
    try:
        return _load_generation_metadata(artifact_root, gen_id)
    except FileNotFoundError as exc:
        workspace = _build_workspace(gen_id, artifact_root)
        if exc.filename != workspace.metadata_path:
            logger.warning(
                "Missing required artifact for generation %s: %s", gen_id, exc.filename
            )
        return None
    except Exception as e:
        logger.exception("Failed to load generation %s: %s", gen_id, e)
        return None


def delete_generation(gen_id: str) -> bool:
    """Delete a generation from history.

    Args:
        gen_id: The generation ID to delete.

    Returns:
        bool: True once the generation is gone from history. False if it was not
        found or could not be deleted; its files are then unchanged.
    """
    return _delete_generation(_resolve_artifact_root(), gen_id)


def _remove_directory(path: str) -> None:
    """Remove a directory, skipping files that another delete already removed."""

    def skip_missing(function: object, name: str, error: tuple) -> None:
        if not isinstance(error[1], FileNotFoundError):
            raise error[1]

    # Python 3.11 lacks the newer onexc argument.
    shutil.rmtree(path, onerror=skip_missing)


def _remove_leftover_directories(root: str) -> None:
    """Remove files that earlier deletes could not; those deletes already warned."""
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if _DELETING_DIRECTORY.fullmatch(name):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def _delete_generation(artifact_root: str | Path, gen_id: str) -> bool:
    """Clear earlier leftovers, then delete a generation from an explicit root."""
    _remove_leftover_directories(_resolve_artifact_root(artifact_root))
    return _remove_generation(artifact_root, gen_id)


def _remove_generation(artifact_root: str | Path, gen_id: str) -> bool:
    """Delete one generation. Bulk callers clear leftovers once, not per item."""
    gen_dir = _get_generation_dir(gen_id, artifact_root)

    if not os.path.isdir(gen_dir):
        logger.warning("Generation not found: %s", gen_id)
        return False

    # Windows refuses to rename a directory while a file inside it is open, so a
    # locked generation stays complete instead of losing only some of its files.
    # History ignores the new name.
    removed_dir = os.path.join(os.path.dirname(gen_dir), f".deleting-{uuid4().hex[:8]}")
    try:
        _retry_file_access(lambda: os.rename(gen_dir, removed_dir))
    except OSError as exc:
        logger.exception("Failed to delete generation %s: %s", gen_id, exc)
        return False

    try:
        _retry_file_access(lambda: _remove_directory(removed_dir))
    except OSError as exc:
        logger.warning(
            "Deleted generation %s but could not remove its files from %s; "
            "a later delete will try again: %s",
            gen_id,
            removed_dir,
            exc,
        )
    logger.info("Deleted generation: %s", gen_id)
    return True


def _enforce_limit(
    artifact_root: str | Path | None = None,
    max_generations: int | None = MAX_GENERATIONS,
    *,
    protected_generation_ids: tuple[str, ...] = (),
) -> None:
    """Retain protected generations first, then newest remaining history."""
    max_generations = _validate_max_generations(max_generations)
    if max_generations is None:
        return

    root = _resolve_artifact_root(artifact_root)
    generations = _load_retention_candidates(root)

    if len(generations) <= max_generations:
        return

    # Preserve timestamp order within each group; protection lasts for this pass.
    protected = set(protected_generation_ids)
    generations.sort(
        key=lambda generation: generation.gen_id in protected, reverse=True
    )
    generations_to_delete = generations[max_generations:]
    _remove_leftover_directories(root)

    for gen in generations_to_delete:
        logger.info("Removing old generation %s to enforce limit", gen.gen_id)
        # The new generation is already saved, so a failed removal must not fail it.
        # A parallel save removing the same generation can make its path check fail.
        try:
            _remove_generation(root, gen.gen_id)
        except ValueError as exc:
            logger.warning("Could not remove old generation %s: %s", gen.gen_id, exc)


def _load_retention_candidates(artifact_root: str | Path) -> list[_RetentionCandidate]:
    """Return finalized safe generations, including records missing artifacts."""
    root = _resolve_artifact_root(artifact_root)
    if not os.path.isdir(root):
        return []

    # The new generation is already saved when retention runs, so a directory that
    # cannot be read must not fail the request.
    try:
        items = os.listdir(root)
    except OSError as exc:
        logger.warning("Skipping retention; could not list %s: %s", root, exc)
        return []

    candidates = []
    for item in items:
        if not item.startswith("gen_"):
            continue

        gen_id = item.removeprefix("gen_")
        try:
            workspace = _build_workspace(gen_id, root)
            directory_stat = os.lstat(workspace.directory)
        except (OSError, ValueError) as exc:
            logger.warning(
                "Skipping uninspectable retention candidate %s: %s", item, exc
            )
            continue

        reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        file_attributes = getattr(directory_stat, "st_file_attributes", 0)
        if (
            not stat.S_ISDIR(directory_stat.st_mode)
            or stat.S_ISLNK(directory_stat.st_mode)
            or file_attributes & reparse_point
        ):
            logger.warning("Skipping unsafe retention candidate %s", item)
            continue

        try:
            metadata = _read_metadata_file(workspace.metadata_path)
            if metadata.id != gen_id:
                raise ValueError(
                    f"metadata generation ID {metadata.id!r} does not match "
                    f"directory ID {gen_id!r}"
                )
            timestamp = metadata.timestamp.timestamp()
        except FileNotFoundError:
            # Workspaces do not receive metadata until finalization. Excluding them
            # prevents another request's retention pass from deleting active work.
            logger.debug("Skipping non-finalized retention candidate %s", item)
            continue
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("Skipping invalid retention candidate %s: %s", item, exc)
            continue

        candidates.append(_RetentionCandidate(gen_id=gen_id, timestamp=timestamp))

    candidates.sort(
        key=lambda candidate: (candidate.timestamp, candidate.gen_id), reverse=True
    )
    return candidates


def _validate_max_generations(max_generations: int | None) -> int | None:
    """Validate the maximum number of retained generations."""
    if max_generations is not None and (
        isinstance(max_generations, bool)
        or not isinstance(max_generations, int)
        or max_generations <= 0
    ):
        raise ValueError("max_generations must be None or a positive integer")

    return max_generations


def get_history_count() -> int:
    """Get the number of generations in history.

    Returns:
        int: Number of saved generations.
    """
    return len(load_history())


def clear_history() -> int:
    """Clear all generations from history.

    Returns:
        int: Number of generations deleted.
    """
    root = _resolve_artifact_root()
    generations = _load_history(root)
    count = 0

    _remove_leftover_directories(root)
    for gen in generations:
        if _remove_generation(root, gen.id):
            count += 1

    return count


def save_variation_history(
    metadata: object, generation_ids: list[str] | tuple[str, ...]
) -> VariationHistoryRecord:
    """Persist a variation manifest under the default history location."""
    return _save_variation_history(_resolve_artifact_root(), metadata, generation_ids)


def list_variation_history() -> VariationHistoryListResult:
    """Return all valid batches and diagnostics without changing history."""
    return _list_variation_history(_resolve_artifact_root())


def get_variation_history(batch_id: str) -> VariationHistoryLookupResult:
    """Load a variation record or explain why its manifest is unavailable."""
    return _get_variation_history(_resolve_artifact_root(), batch_id)


def delete_variation_history(batch_id: str) -> bool:
    """Delete one variation manifest without deleting any generation artifacts."""
    return _delete_variation_history(_resolve_artifact_root(), batch_id)


def clear_variation_history() -> int:
    """Delete all valid variation manifests, leaving generations untouched."""
    return _clear_variation_history(_resolve_artifact_root())
