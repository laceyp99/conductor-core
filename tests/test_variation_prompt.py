from conductor_core.music import get_variation_prompt


def test_get_variation_prompt_loads_standalone_batch_instructions():
    prompt = get_variation_prompt()

    assert "JSON object with a `variations` array" in prompt
    assert "exactly the requested number" in prompt
    assert "2 through 8" in prompt
    assert "Bar_1" in prompt
    assert "Bar_4" in prompt
    assert "start_beat" in prompt
    assert "duration" in prompt
    assert "beyond the end of bar 4" in prompt
    assert "Markdown" in prompt
    assert "bass_first" in prompt
    assert "keep dim even with a 7" in prompt
