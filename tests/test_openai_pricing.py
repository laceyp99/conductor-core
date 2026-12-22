from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from conductor_core.providers import openai as openai_api

if TYPE_CHECKING:
    from openai.types.responses import Response

MINI = "gpt-4o-mini"
SOL = "gpt-5.6-sol"
NULL_DETAILS = {"input_tokens_details": None}


def _reads(count):
    return {"input_tokens_details": SimpleNamespace(cached_tokens=count)}


def _cache(reads, writes):
    return {
        "input_tokens_details": SimpleNamespace(
            cached_tokens=reads, cache_write_tokens=writes
        )
    }


@pytest.mark.parametrize(
    ("model", "input_tokens", "output_tokens", "details", "expected_microdollars"),
    [
        pytest.param(MINI, 100, 0, _reads(150), 7.5, id="excess-cache-reads"),
        pytest.param(SOL, 1000, 100, _cache(300, 200), 6900, id="writes-before-reads"),
        pytest.param(MINI, 100, 0, _cache(20, 30), 13.5, id="missing-write-rate"),
        pytest.param(MINI, 100, 20, {}, 27, id="omitted-details"),
        pytest.param(MINI, 100, 20, NULL_DETAILS, 27, id="null-details"),
        pytest.param(MINI, 100, 20, _reads(25), 25.125, id="reads-only"),
        pytest.param(MINI, 100, 20, _cache(None, None), 27, id="null-cache-counts"),
        pytest.param(SOL, 100, 0, _cache(80, 150), 625, id="excess-writes"),
        pytest.param(
            SOL, 100, 0, _cache(150, -20), 50, id="excess-reads-negative-writes"
        ),
        pytest.param(SOL, -100, 0, _cache(50, 50), 0, id="negative-input"),
        pytest.param(SOL, 100, 0, _cache(-50, -50), 500, id="negative-cache-counts"),
        pytest.param(MINI, 100, None, NULL_DETAILS, 15, id="null-output"),
        pytest.param(MINI, 100, -50, NULL_DETAILS, 15, id="negative-output"),
    ],
)
def test_openai_calc_price(
    model, input_tokens, output_tokens, details, expected_microdollars
):
    usage = SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens, **details
    )
    # Exercise pricing without requiring the optional SDK.
    cost = openai_api.calc_price(model, cast("Response", SimpleNamespace(usage=usage)))

    if expected_microdollars == 0:
        assert cost == 0
    else:
        assert cost == pytest.approx(expected_microdollars / 1_000_000)
