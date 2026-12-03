import pytest

from conductor_core import music


def test_model_info_results_are_isolated_from_caller_mutations():
    first = music.get_model_info()
    model_name = "gemini-3.8-flash"
    first_model = first["models"]["Google"][model_name]

    first["caller_only"] = True
    first_model["cost"]["input"] = -1

    second = music.get_model_info()
    second_model = second["models"]["Google"][model_name]

    assert "caller_only" not in second
    assert second_model["cost"]["input"] == 0.75
    assert first is not second
    assert first["models"] is not second["models"]
    assert first_model is not second_model
    assert first_model["cost"] is not second_model["cost"]


def test_effort_options_are_ordered_from_lowest_to_highest():
    effort_rank = {
        "none": 0,
        "minimal": 1,
        "low": 2,
        "medium": 3,
        "high": 4,
        "xhigh": 5,
        "max": 6,
    }

    for provider, models in music.get_model_info()["models"].items():
        for model, model_config in models.items():
            effort_options = model_config.get("effort_options") or []
            ranks = [effort_rank[effort] for effort in effort_options]
            assert ranks == sorted(ranks), f"{provider}/{model}"


def test_selectable_cloud_models_have_normalized_rate_limits():
    model_info = music.get_model_info()

    for provider, models in model_info["models"].items():
        assert models, f"{provider} must expose at least one selectable model"
        for model, model_config in models.items():
            rate_limits = model_config["rate_limits"]
            assert set(rate_limits) == {"RPM", "TPM", "RPD"}, f"{provider}/{model}"

            rpm = rate_limits["RPM"]
            assert isinstance(rpm, int), f"{provider}/{model}"
            assert not isinstance(rpm, bool), f"{provider}/{model}"
            assert rpm > 0, f"{provider}/{model}"

            for field in ("TPM", "RPD"):
                value = rate_limits[field]
                assert value is None or (
                    isinstance(value, int) and not isinstance(value, bool) and value > 0
                ), f"{provider}/{model} {field}"


def test_gemini_pro_models_use_standard_context_pricing():
    models = music.get_model_info()["models"]["Google"]
    for name, config in models.items():
        if "pro" in name.split("-"):
            cost = config["cost"]
            assert set(cost) == {"input", "output", "cache"}, name
            assert set(cost["cache"]) == {"text", "storage hour"}, name
            for rate in (cost["input"], cost["output"], *cost["cache"].values()):
                assert isinstance(rate, (int, float)), name


def test_model_metadata_rejects_non_boolean_always_on_adaptive_thinking():
    model_info = {
        "models": {
            "Anthropic": {
                "test-model": {
                    "always_on_adaptive_thinking": "yes",
                    "rate_limits": {"RPM": 1, "TPM": None, "RPD": None},
                }
            }
        }
    }

    with pytest.raises(
        ValueError, match="always_on_adaptive_thinking must be a boolean"
    ):
        music._validate_model_info(model_info)


@pytest.mark.parametrize(
    ("rate_limits", "message"),
    [
        ({"TPM": None, "RPD": None}, "must contain exactly"),
        ({"RPM": None, "TPM": None, "RPD": None}, "RPM must be"),
        ({"RPM": 0, "TPM": None, "RPD": None}, "RPM must be"),
        ({"RPM": True, "TPM": None, "RPD": None}, "RPM must be"),
        ({"RPM": 1, "TPM": 0, "RPD": None}, "TPM must be"),
        ({"RPM": 1, "TPM": None, "RPD": False}, "RPD must be"),
    ],
)
def test_model_metadata_validation_rejects_invalid_rate_limits(rate_limits, message):
    model_info = {
        "models": {
            "Cloud": {
                "selectable-model": {
                    "rate_limits": rate_limits,
                }
            }
        }
    }

    with pytest.raises(ValueError, match=message):
        music._validate_model_info(model_info)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("extended_thinking", "yes", "extended_thinking"),
        ("max_tokens", True, "max_tokens"),
        ("effort_options", ["low", 3], "effort_options"),
        ("cost", {"input": 1.0, "output": "free"}, "cost"),
        ("max_thinking_budget", None, "max_thinking_budget"),
        ("min_thinking_budget", None, "min_thinking_budget"),
        ("thinking_off_type", "between_tool", "thinking_off_type"),
    ],
)
def test_model_metadata_rejects_invalid_public_fields(field, value, message):
    model_config = {
        "extended_thinking": False,
        "max_tokens": 1024,
        "cost": {"input": 1.0, "output": 2.0},
        "rate_limits": {"RPM": 1, "TPM": None, "RPD": None},
    }
    model_config[field] = value

    with pytest.raises(ValueError, match=message):
        music._validate_model_info({"models": {"Cloud": {"model": model_config}}})
