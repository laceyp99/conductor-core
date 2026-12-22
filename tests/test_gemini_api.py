from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from conductor_core.providers import google as gemini_api

if TYPE_CHECKING:
    from google.genai.types import GenerateContentResponseUsageMetadata

FLASH = "gemini-3.8-flash"
FLASH_LITE = "gemini-3.5-flash-lite"
MISSING = (None, None, None, None)


@pytest.mark.parametrize(
    ("model", "counts", "expected_microdollars"),
    [
        pytest.param(FLASH, (1000, 200, None, 400), 2460, id="reported-cache-reads"),
        pytest.param(
            "gemini-helium",
            (6000, 200, 300, 5000),
            5625,
            id="helium-implicit-cache-and-thinking",
        ),
        pytest.param(
            "gemini-4-neon",
            (250_000, 100, None, 0),
            751_500,
            id="above-legacy-threshold",
        ),
        pytest.param(
            FLASH_LITE, (1000, 200, 300, 400), 1442, id="flash-lite-thought-tokens"
        ),
        pytest.param(
            "gemini-4-hydrogen",
            (1000, 200, 300, 400),
            4680,
            id="hydrogen-thought-tokens",
        ),
        pytest.param(FLASH_LITE, (1000, 200, None, 400), 692, id="null-thought-count"),
        pytest.param(FLASH_LITE, (1000, 200, 0, 400), 692, id="zero-thought-count"),
        pytest.param(FLASH, (100, 0, None, 150), 15, id="excess-cache-reads"),
        pytest.param(
            "gemini-3.1-flash-lite",
            (1000, 200, None, None),
            550,
            id="null-cache-count",
        ),
        pytest.param(FLASH, MISSING, 0, id="flash-missing-counts"),
        pytest.param(FLASH_LITE, MISSING, 0, id="flash-lite-missing-counts"),
    ],
)
def test_calc_cost(model, counts, expected_microdollars):
    prompt, candidates, thoughts, cached = counts
    usage = SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        cached_content_token_count=cached,
    )
    # Exercise pricing without requiring the optional SDK.
    cost = gemini_api.calc_cost(
        model, cast("GenerateContentResponseUsageMetadata", usage)
    )

    if expected_microdollars == 0:
        assert cost == 0
    else:
        assert cost == pytest.approx(expected_microdollars / 1_000_000)
