import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("google.genai")
pytest.importorskip("ollama")
pytest.importorskip("openai")

import httpx
import httpx2
from google import genai
from google.genai import types as genai_types
from openai import OpenAI

from conductor_core import (
    EngineConfig,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from conductor_core.music import get_model_info
from conductor_core.providers import anthropic as anthropic_api
from conductor_core.providers import google as google_api
from conductor_core.providers import ollama as ollama_api
from conductor_core.providers import openai as openai_api
from conductor_core.providers import openrouter as openrouter_api

OPENROUTER_MODEL = next(iter(get_model_info()["models"]["OpenRouter"]))

HOSTED_PROVIDERS = [
    pytest.param(
        openai_api,
        "initialize_openai_client",
        "OpenAI",
        "OPENAI_API_KEY",
        ("OpenAI",),
        id="openai",
    ),
    pytest.param(
        anthropic_api,
        "initialize_anthropic_client",
        "Anthropic",
        "ANTHROPIC_API_KEY",
        ("Anthropic",),
        id="anthropic",
    ),
    pytest.param(
        google_api,
        "initialize_gemini_client",
        "Google",
        "GEMINI_API_KEY",
        ("genai", "Client"),
        id="google",
    ),
]


@pytest.mark.parametrize(
    ("error_name", "expected"),
    [
        ("ReadTimeout", ProviderTimeoutError),
        ("ConnectError", ProviderConnectionError),
        ("RemoteProtocolError", ProviderConnectionError),
        ("ProxyError", ProviderConnectionError),
        ("DecodingError", ProviderConnectionError),
        ("TooManyRedirects", ProviderConnectionError),
    ],
)
@pytest.mark.parametrize("operation", ["initialize", "loop_gen", "variations_gen"])
def test_google_normalizes_transport_errors(
    monkeypatch, error_name, expected, operation
):
    module = pytest.importorskip("httpx2")
    original = getattr(module, error_name)("offline transport failure")

    def fail(**kwargs):
        raise original

    if operation == "initialize":
        monkeypatch.setattr(google_api.genai, "Client", fail)

        def call():
            return google_api.initialize_gemini_client(api_key="test-key")
    else:
        client = SimpleNamespace(
            close=Mock(), models=SimpleNamespace(generate_content=fail)
        )
        monkeypatch.setattr(
            google_api, "initialize_gemini_client", lambda **kwargs: client
        )

        def call():
            return getattr(google_api, operation)(
                "write a loop", "gemini-4-hydrogen", use_thinking=True, effort="high"
            )

    with pytest.raises(expected) as raised:
        call()
    assert raised.value.__cause__ is original


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        pytest.param("application/json", b"not json", id="bad-json"),
        pytest.param("application/json", b"{\xff}", id="bad-utf8"),
        pytest.param("text/html", b"<html>Sign in</html>", id="web-page"),
    ],
)
@pytest.mark.parametrize(
    ("module", "initializer_name", "provider", "model"),
    [
        (google_api, "initialize_gemini_client", "Google", "gemini-3.1-flash-lite"),
        (openai_api, "initialize_openai_client", "OpenAI", "gpt-6-sol"),
        (
            openrouter_api,
            "initialize_openrouter_client",
            "OpenRouter",
            OPENROUTER_MODEL,
        ),
    ],
)
def test_unreadable_json_reply_is_a_response_error(
    monkeypatch,
    module,
    initializer_name,
    provider,
    model,
    content_type,
    body,
    generation,
):
    """Run the real SDKs against a successful reply that is not JSON."""
    http_client = httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(
                200, headers={"content-type": content_type}, content=body
            )
        )
    )
    if provider == "Google":
        client = genai.Client(
            api_key="unused",
            http_options=genai_types.HttpOptions(httpx_client=http_client),
        )
    else:
        client = OpenAI(api_key="unused", http_client=http_client)
    monkeypatch.setattr(module, initializer_name, lambda **_: client)

    with pytest.raises(ProviderResponseError, match="not readable JSON") as raised:
        getattr(module, generation)("write a loop", model, api_key="unused")

    assert raised.value.provider == provider
    assert isinstance(
        raised.value.__cause__, (json.JSONDecodeError, UnicodeDecodeError)
    )


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("module", "initializer_name", "model"),
    [
        (openai_api, "initialize_openai_client", "gpt-6-sol"),
        (openrouter_api, "initialize_openrouter_client", OPENROUTER_MODEL),
    ],
)
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], "not a JSON object"),
        ({"error": {"message": "host failed"}}, "did not include parsed"),
    ],
)
def test_openai_sdk_reply_without_output_is_a_response_error(
    monkeypatch, module, initializer_name, model, generation, body, message
):
    http_client = httpx2.Client(
        transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
    )
    client = OpenAI(api_key="unused", http_client=http_client)
    monkeypatch.setattr(module, initializer_name, lambda **_: client)

    with pytest.raises(ProviderResponseError, match=message):
        getattr(module, generation)("write a loop", model, api_key="unused")


def _patch_client_constructor(monkeypatch, module, client_path, replacement):
    target = module
    for attribute in client_path[:-1]:
        target = getattr(target, attribute)
    monkeypatch.setattr(target, client_path[-1], replacement)


def test_engine_config_rejects_invalid_request_timeouts():
    for timeout in (0, -1, float("inf"), "5", True):
        with pytest.raises(
            ValueError, match="request_timeout must be None or a positive finite number"
        ):
            # Include a string to exercise validation for untyped callers.
            EngineConfig.from_defaults(request_timeout=timeout)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("module", "initializer_name", "provider", "env_var", "client_path"),
    HOSTED_PROVIDERS,
)
@pytest.mark.parametrize(
    ("key_args", "environment_key"),
    [
        pytest.param({"api_key": None}, None, id="missing-key"),
        pytest.param({"api_key": "   "}, None, id="blank-key"),
        pytest.param({}, "   ", id="blank-environment"),
    ],
)
def test_hosted_provider_initializers_fail_fast_without_credentials(
    monkeypatch,
    module,
    initializer_name,
    provider,
    env_var,
    client_path,
    key_args,
    environment_key,
):
    if environment_key is None:
        monkeypatch.delenv(env_var, raising=False)
    else:
        monkeypatch.setenv(env_var, environment_key)

    constructor = Mock()
    _patch_client_constructor(monkeypatch, module, client_path, constructor)

    with pytest.raises(ProviderAuthenticationError) as raised:
        getattr(module, initializer_name)(**key_args)

    assert raised.value.provider == provider
    assert raised.value.operation == "client initialization"
    assert str(raised.value) == (
        f"{provider} client initialization failed: {env_var} is not set "
        "and no usable api_key was provided"
    )
    constructor.assert_not_called()


@pytest.mark.parametrize(
    ("module", "initializer_name", "provider", "env_var", "client_path"),
    HOSTED_PROVIDERS,
)
def test_hosted_provider_initializers_prefer_explicit_credentials(
    monkeypatch,
    module,
    initializer_name,
    provider,
    env_var,
    client_path,
):
    monkeypatch.setenv(env_var, "environment-key")
    captured = {}
    _patch_client_constructor(
        monkeypatch,
        module,
        client_path,
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    getattr(module, initializer_name)(api_key="explicit-key")

    assert captured["api_key"] == "explicit-key"


@pytest.mark.parametrize("generation", ["loop_gen", "variations_gen"])
def test_anthropic_stream_normalizes_timeout_error(monkeypatch, generation):
    class AnthropicTimeoutError(Exception):
        pass

    original = AnthropicTimeoutError("stream timed out")

    class FailingStream:
        closed = False

        def __iter__(self):
            return self

        def __next__(self):
            raise original

        def close(self):
            self.closed = True

    completion = FailingStream()
    client = SimpleNamespace(
        close=Mock(), messages=SimpleNamespace(create=lambda **kwargs: completion)
    )
    monkeypatch.setattr(anthropic_api, "APITimeoutError", AnthropicTimeoutError)
    monkeypatch.setattr(
        anthropic_api, "initialize_anthropic_client", lambda **kwargs: client
    )

    with pytest.raises(ProviderTimeoutError) as raised:
        getattr(anthropic_api, generation)("write a loop", "claude-sonnet-4-6")

    assert raised.value.provider == "Anthropic"
    assert raised.value.operation == "stream"
    assert raised.value.__cause__ is original
    assert completion.closed
    client.close.assert_called_once_with()


def test_google_request_treats_invalid_api_key_as_authentication_error(monkeypatch):
    from google.genai import errors as genai_errors

    original = genai_errors.ClientError(
        400,
        {
            "error": {
                "code": 400,
                "message": "API key not valid. Please pass a valid API key.",
                "status": "INVALID_ARGUMENT",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "API_KEY_INVALID",
                        "domain": "googleapis.com",
                    }
                ],
            }
        },
    )
    client = Mock()
    client.models.generate_content.side_effect = original
    monkeypatch.setattr(google_api, "initialize_gemini_client", lambda **kwargs: client)

    with pytest.raises(ProviderAuthenticationError) as raised:
        google_api.loop_gen("write a loop", "gemini-3.1-flash-lite")

    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original


def test_google_request_normalizes_rate_limit_error(monkeypatch):
    class GoogleAPIError(Exception):
        def __init__(self, code):
            self.code = code
            super().__init__(f"status {code}")

    original = GoogleAPIError(429)
    client = SimpleNamespace(
        close=Mock(),
        models=SimpleNamespace(
            generate_content=lambda **kwargs: (_ for _ in ()).throw(original)
        ),
    )
    monkeypatch.setattr(
        google_api, "genai_errors", SimpleNamespace(APIError=GoogleAPIError)
    )
    monkeypatch.setattr(google_api, "initialize_gemini_client", lambda **kwargs: client)

    with pytest.raises(ProviderRateLimitError) as raised:
        google_api.loop_gen("write a loop", "gemini-3.1-flash-lite")

    assert raised.value.provider == "Google"
    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original


def test_ollama_request_normalizes_authentication_error(monkeypatch):
    class OllamaResponseError(Exception):
        def __init__(self, status_code):
            self.status_code = status_code
            super().__init__("unauthorized")

    original = OllamaResponseError(401)
    client = SimpleNamespace(
        close=Mock(), chat=lambda **kwargs: (_ for _ in ()).throw(original)
    )
    monkeypatch.setattr(
        ollama_api,
        "ollama",
        SimpleNamespace(ResponseError=OllamaResponseError),
    )
    monkeypatch.setattr(ollama_api, "initialize_ollama_client", lambda **kwargs: client)

    with pytest.raises(ProviderAuthenticationError) as raised:
        ollama_api.loop_gen(
            "write a loop", "llama3", model_capabilities={"extended_thinking": False}
        )

    assert raised.value.provider == "Ollama"
    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original


def test_ollama_request_normalizes_sdk_connection_error(monkeypatch):
    original = ConnectionError("connection refused")
    client = SimpleNamespace(
        close=Mock(), chat=lambda **kwargs: (_ for _ in ()).throw(original)
    )
    monkeypatch.setattr(ollama_api, "initialize_ollama_client", lambda **kwargs: client)

    with pytest.raises(ProviderConnectionError) as raised:
        ollama_api.loop_gen(
            "write a loop", "llama3", model_capabilities={"extended_thinking": False}
        )

    assert raised.value.provider == "Ollama"
    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original


@pytest.mark.parametrize("generator", ["loop_gen", "variations_gen"])
@pytest.mark.parametrize(
    ("original", "error_type"),
    [
        (httpx.RemoteProtocolError("server disconnected"), ProviderConnectionError),
        (ValueError("unreadable response"), ProviderRequestError),
    ],
)
def test_ollama_request_normalizes_unexpected_sdk_failure(
    monkeypatch, generator, original, error_type
):
    client = Mock()
    client.chat.side_effect = original
    monkeypatch.setattr(ollama_api, "initialize_ollama_client", lambda **kwargs: client)

    with pytest.raises(error_type) as raised:
        getattr(ollama_api, generator)(
            "write a loop", "llama3", model_capabilities={"extended_thinking": False}
        )

    assert raised.value.operation == "request"
    assert raised.value.__cause__ is original


def test_ollama_client_normalizes_malformed_host():
    with pytest.raises(ProviderRequestError) as raised:
        ollama_api.initialize_ollama_client("http://localhost:not-a-port")

    assert raised.value.operation == "client initialization"
    assert isinstance(raised.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("initializer", "client_attr"),
    [
        (openai_api.initialize_openai_client, "OpenAI"),
        (anthropic_api.initialize_anthropic_client, "Anthropic"),
    ],
)
def test_openai_and_anthropic_initializers_pass_timeout(
    monkeypatch, initializer, client_attr
):
    module = openai_api if client_attr == "OpenAI" else anthropic_api
    captured = {}
    monkeypatch.setattr(
        module, client_attr, lambda **kwargs: captured.update(kwargs) or object()
    )

    initializer(api_key="test-key", timeout=2.5)

    assert captured == {"api_key": "test-key", "timeout": 2.5}


def test_google_initializer_converts_timeout_to_milliseconds(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        google_api.genai,
        "Client",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    google_api.initialize_gemini_client(api_key="test-key", timeout=2.5)

    assert captured["api_key"] == "test-key"
    assert captured["http_options"].timeout == 2500


def test_ollama_initializer_passes_timeout(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        ollama_api.ollama,
        "Client",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    ollama_api.initialize_ollama_client(host_address="http://ollama.test", timeout=2.5)

    assert captured == {"host": "http://ollama.test", "timeout": 2.5}


def test_ollama_status_forwards_request_timeout(monkeypatch):
    captured = {}
    client = SimpleNamespace(close=Mock(), list=lambda: SimpleNamespace(models=[]))
    monkeypatch.setattr(
        ollama_api,
        "initialize_ollama_client",
        lambda **kwargs: captured.update(kwargs) or client,
    )

    status = ollama_api.get_ollama_status(
        host_address="http://ollama.test",
        request_timeout=2.5,
    )

    assert status.models == ()
    assert captured == {"host_address": "http://ollama.test", "timeout": 2.5}


def test_ollama_status_queries_each_host_on_every_call(monkeypatch):
    calls = []

    def initialize_client(**kwargs):
        host = kwargs["host_address"]
        calls.append(host)
        model = f"{host.rsplit('/', 1)[-1]}-{calls.count(host)}"
        return SimpleNamespace(
            close=Mock(),
            list=lambda: SimpleNamespace(models=[SimpleNamespace(model=model)]),
        )

    monkeypatch.setattr(ollama_api, "initialize_ollama_client", initialize_client)

    first = ollama_api.get_ollama_status(host_address="http://ollama.test/one")
    second = ollama_api.get_ollama_status(host_address="http://ollama.test/one")
    other = ollama_api.get_ollama_status(host_address="http://ollama.test/two")
    third = ollama_api.get_ollama_status(host_address="http://ollama.test/one")

    assert calls == [
        "http://ollama.test/one",
        "http://ollama.test/one",
        "http://ollama.test/two",
        "http://ollama.test/one",
    ]
    assert [model.name for model in first.models] == ["one-1"]
    assert [model.name for model in second.models] == ["one-2"]
    assert [model.name for model in other.models] == ["two-1"]
    assert [model.name for model in third.models] == ["one-3"]
    assert first is not second


@pytest.mark.parametrize(
    ("module", "initializer_name", "client_attr"),
    [
        (openai_api, "initialize_openai_client", "OpenAI"),
        (anthropic_api, "initialize_anthropic_client", "Anthropic"),
        (google_api, "initialize_gemini_client", "genai"),
        (ollama_api, "initialize_ollama_client", "ollama"),
    ],
)
def test_initializers_omit_timeout_when_unset(
    monkeypatch, module, initializer_name, client_attr
):
    captured = {}
    if client_attr == "genai":
        monkeypatch.setattr(
            module.genai,
            "Client",
            lambda **kwargs: captured.update(kwargs) or object(),
        )
    elif client_attr == "ollama":
        monkeypatch.setattr(
            module.ollama,
            "Client",
            lambda **kwargs: captured.update(kwargs) or object(),
        )
    else:
        monkeypatch.setattr(
            module, client_attr, lambda **kwargs: captured.update(kwargs) or object()
        )

    initializer = getattr(module, initializer_name)
    if client_attr == "ollama":
        initializer()
    else:
        initializer(api_key="test-key")

    assert "timeout" not in captured
    assert "http_options" not in captured


@pytest.mark.parametrize("generator", ["loop_gen", "variations_gen"])
def test_ollama_request_keeps_core_failures_unwrapped(monkeypatch, generator):
    def broken_options(temp, num_ctx):
        raise TypeError("core bug")

    monkeypatch.setattr(ollama_api, "_chat_options", broken_options)
    monkeypatch.setattr(ollama_api, "initialize_ollama_client", lambda **kwargs: Mock())

    with pytest.raises(TypeError, match="core bug"):
        getattr(ollama_api, generator)(
            "write a loop", "llama3", model_capabilities={"extended_thinking": False}
        )
