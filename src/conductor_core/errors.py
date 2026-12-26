"""Public exceptions raised by Conductor Core."""

from conductor_core.provider_types import ProviderId


class AudioRenderingError(RuntimeError):
    """Core could not render a MIDI file to audio."""


class AudioUpdateInProgressError(RuntimeError):
    """Another audio stage owns this generation in this process."""


class AudioCommitRecoveryError(OSError):
    """Audio rollback failed; the saved audio and metadata are unchanged.

    ``recovery_directory`` is the retained, disposable stage directory.
    ``rollback_error.filename`` names the unreferenced new MP3.
    The next successful audio commit for this generation attempts to remove both.
    """

    def __init__(
        self,
        commit_error: OSError,
        rollback_error: OSError,
        recovery_directory: str,
    ) -> None:
        self.commit_error = commit_error
        self.rollback_error = rollback_error
        self.recovery_directory = recovery_directory
        super().__init__(
            f"Audio commit failed: {commit_error}; rollback failed: {rollback_error}. "
            f"Recovery artifacts retained at {recovery_directory}"
        )


class ProviderError(RuntimeError):
    """Base error raised when a provider SDK fails.

    Attributes:
        provider: Display name of the provider that failed, such as
            ``"OpenAI"`` or ``"Ollama"``.
        operation: Provider operation that failed, when known.
    """

    def __init__(
        self, provider: ProviderId, message: str, *, operation: str | None = None
    ) -> None:
        self.provider = provider
        self.operation = operation
        context = f" {operation}" if operation else ""
        super().__init__(f"{provider}{context} failed: {message}")


class ProviderAuthenticationError(ProviderError):
    """Provider credentials are missing or were rejected."""


class ProviderRateLimitError(ProviderError):
    """The provider rejected a request because of a rate limit."""


class ProviderConnectionError(ProviderError):
    """Core could not establish or maintain a connection to a provider."""


class ProviderTimeoutError(ProviderConnectionError):
    """A provider operation exceeded its configured or SDK-default timeout."""


class ProviderRequestError(ProviderError):
    """A provider rejected or failed while processing a request."""


class ProviderResponseError(ProviderRequestError):
    """A provider answered, but Core could not use the answer.

    Raised when model output is missing or is not valid music, such as an
    unknown note name. Google, OpenAI, and OpenRouter also raise it when a JSON
    reply cannot be read. ``operation`` is ``"response"``. The validation or
    decoding error, when there is one, is the ``__cause__``.
    """

    def __init__(self, provider: ProviderId, message: str) -> None:
        super().__init__(provider, message, operation="response")


class ProviderContextLengthError(ProviderRequestError):
    """A response filled the model's context window before it was complete.

    Attributes:
        model: Model that ran out of context.
        prompt_tokens: Prompt tokens the provider reported, when known.
        output_tokens: Generated tokens, including thinking, when known.
        context_length: Context window size Core requested, when known.
    """

    def __init__(
        self,
        provider: ProviderId,
        model: str,
        *,
        prompt_tokens: int | None = None,
        output_tokens: int | None = None,
        context_length: int | None = None,
        operation: str | None = None,
    ) -> None:
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.context_length = context_length
        usage = []
        if prompt_tokens is not None:
            usage.append(f"prompt ({prompt_tokens:,} tokens)")
        if output_tokens is not None:
            usage.append(f"response ({output_tokens:,} tokens)")
        usage_text = " and ".join(usage) if usage else "prompt and response"
        window = (
            f"{context_length:,}-token context window"
            if context_length is not None
            else "context window"
        )
        super().__init__(
            provider,
            f"model {model!r} ran out of context: the {usage_text} filled the "
            f"{window} before the answer was complete. Lower or disable thinking, "
            "use a model or server with a larger context, or request a larger context "
            "size.",
            operation=operation,
        )


def error_for_status(
    provider: ProviderId,
    message: str,
    status_code: int | None,
    *,
    operation: str,
) -> ProviderError:
    """Return the normalized error type for an HTTP-like provider status."""
    if status_code in {401, 403}:
        return ProviderAuthenticationError(provider, message, operation=operation)
    if status_code == 429:
        return ProviderRateLimitError(provider, message, operation=operation)
    if status_code in {408, 504}:
        return ProviderTimeoutError(provider, message, operation=operation)
    return ProviderRequestError(provider, message, operation=operation)
