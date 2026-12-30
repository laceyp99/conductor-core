"""Conductor Core public API."""

import logging

from conductor_core.config import (
    EngineConfig,
    GenerationFailure,
    GenerationRequest,
    GenerationResult,
    ProgressEvent,
    ProviderCredentials,
    VariationGenerationRequest,
    validate_loop_bars,
    validate_variation_count,
)
from conductor_core.engine import LoopGenerationEngine, ProgressCallback
from conductor_core.errors import (
    AudioCommitRecoveryError,
    AudioRenderingError,
    AudioUpdateInProgressError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderContextLengthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from conductor_core.paths import (
    resolve_conductor_home,
    resolve_data_dir,
    resolve_default_artifact_root,
)
from conductor_core.provider_types import ProviderId
from conductor_core.storage import (
    GenerationMetadata,
    VariationHistoryDiagnostic,
    VariationHistoryDiagnosticCode,
    VariationHistoryListResult,
    VariationHistoryLookupResult,
    VariationHistoryManifest,
    VariationHistoryRecord,
    VariationHistoryUsage,
    clear_variation_history,
    delete_variation_history,
    get_variation_history,
    list_variation_history,
)
from conductor_core.variations import (
    VariationBatchMetadata,
    VariationBatchResult,
    VariationBatchStatus,
    VariationDiagnostic,
    VariationFailure,
    VariationProgressStatus,
    VariationResult,
    VariationUsage,
)

# Library logging: Core emits records under the "conductor_core" namespace and
# never configures handlers itself. Consumers attach handlers (for example via
# logging.basicConfig or a handler on this logger) to surface Core logs.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "AudioCommitRecoveryError",
    "AudioRenderingError",
    "AudioUpdateInProgressError",
    "EngineConfig",
    "GenerationFailure",
    "GenerationMetadata",
    "GenerationRequest",
    "GenerationResult",
    "LoopGenerationEngine",
    "ProgressCallback",
    "ProgressEvent",
    "ProviderAuthenticationError",
    "ProviderConnectionError",
    "ProviderContextLengthError",
    "ProviderCredentials",
    "ProviderError",
    "ProviderId",
    "ProviderRateLimitError",
    "ProviderRequestError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "VariationBatchMetadata",
    "VariationBatchResult",
    "VariationBatchStatus",
    "VariationDiagnostic",
    "VariationFailure",
    "VariationGenerationRequest",
    "VariationHistoryDiagnostic",
    "VariationHistoryDiagnosticCode",
    "VariationHistoryListResult",
    "VariationHistoryLookupResult",
    "VariationHistoryManifest",
    "VariationHistoryRecord",
    "VariationHistoryUsage",
    "VariationProgressStatus",
    "VariationResult",
    "VariationUsage",
    "clear_variation_history",
    "delete_variation_history",
    "get_variation_history",
    "list_variation_history",
    "resolve_conductor_home",
    "resolve_data_dir",
    "resolve_default_artifact_root",
    "validate_loop_bars",
    "validate_variation_count",
]
