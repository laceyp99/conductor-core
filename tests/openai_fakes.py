"""Fakes for the OpenAI SDK's raw responses resource."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any


def raw_reply(response: object) -> SimpleNamespace:
    """Return a raw SDK reply with a JSON object body that parses to ``response``."""
    return SimpleNamespace(
        http_response=SimpleNamespace(json=dict), parse=lambda: response
    )


def fake_responses(parse: Callable[..., Any]) -> SimpleNamespace:
    """Return a ``client.responses`` whose raw requests are answered by ``parse``."""
    return SimpleNamespace(
        with_raw_response=SimpleNamespace(
            parse=lambda **kwargs: raw_reply(parse(**kwargs))
        )
    )
