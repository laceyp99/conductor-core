import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from conductor_core.providers import google as gemini_api
from conductor_core.variations import VariationUsage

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
        pytest.param(FLASH_LITE, (0, -400, 300, 0), 750, id="negative-candidates"),
        pytest.param(FLASH_LITE, (0, 200, -400, 0), 500, id="negative-thoughts"),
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


@pytest.mark.parametrize(
    ("prompt", "candidates", "thoughts", "expected_usage", "microdollars"),
    [
        (
            -100,
            -400,
            300,
            VariationUsage(input_tokens=0, output_tokens=300, total_tokens=300),
            750,
        ),
        (
            100,
            200,
            -400,
            VariationUsage(input_tokens=100, output_tokens=200, total_tokens=300),
            530,
        ),
        (100, None, None, VariationUsage(input_tokens=100), 30),
    ],
)
def test_variation_usage_handles_invalid_and_missing_counts(
    monkeypatch, sample_loop, prompt, candidates, thoughts, expected_usage, microdollars
):
    types = pytest.importorskip("google.genai.types")
    content = json.dumps({"variations": [sample_loop.model_dump()]})
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(parts=[types.Part(text=content)]))
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        ),
    )
    client = SimpleNamespace(
        close=lambda: None,
        models=SimpleNamespace(generate_content=lambda **_: response),
    )
    monkeypatch.setattr(gemini_api, "initialize_gemini_client", lambda **_: client)

    _, _, cost, usage = gemini_api.variations_gen("brief", FLASH_LITE)

    assert usage == expected_usage
    assert cost == pytest.approx(microdollars / 1_000_000)
