from types import SimpleNamespace

import pytest

from conductor_core.providers import google as gemini_api

FLASH = "gemini-2.5-flash"
PRO = "gemini-2.5-pro"
MISSING = (None, None, None, None)


@pytest.mark.parametrize(
    ("model", "counts", "expected_microdollars"),
    [
        pytest.param(PRO, (1000, 200, None, 400), 2800, id="reported-cache-reads"),
        pytest.param(
            "gemini-3.1-pro-preview",
            (250_000, 100, None, 0),
            501_200,
            id="above-legacy-threshold",
        ),
        pytest.param(FLASH, (1000, 200, 300, 400), 1442, id="flash-thought-tokens"),
        pytest.param(
            "gemini-4-argon", (1000, 200, 300, 400), 6240, id="argon-thought-tokens"
        ),
        pytest.param(
            "gemini-4-hydrogen",
            (1000, 200, 300, 400),
            4680,
            id="hydrogen-thought-tokens",
        ),
        pytest.param(FLASH, (1000, 200, None, 400), 692, id="null-thought-count"),
        pytest.param(FLASH, (1000, 200, 0, 400), 692, id="zero-thought-count"),
        pytest.param(PRO, (100, 0, None, 150), 12.5, id="excess-cache-reads"),
        pytest.param(
            "gemini-2.5-flash-lite",
            (1000, 200, None, None),
            180,
            id="without-cache-pricing",
        ),
        pytest.param(FLASH, MISSING, 0, id="flash-missing-counts"),
        pytest.param(PRO, MISSING, 0, id="pro-missing-counts"),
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
    cost = gemini_api.calc_cost(model, usage)

    if expected_microdollars == 0:
        assert cost == 0
    else:
        assert cost == pytest.approx(expected_microdollars / 1_000_000)
