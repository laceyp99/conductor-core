import importlib.util
from itertools import pairwise
from pathlib import Path

import pytest


@pytest.fixture
def release_check():
    # CI runs this standalone script with the runner's Python 3.11 or newer.
    script = Path(__file__).parents[1] / ".github/scripts/release_check.py"
    spec = importlib.util.spec_from_file_location("release_check", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "body",
    [
        "### Added\n\n### Fixed",
        "<!-- Write release notes here. -->",
        "<!--\nWrite release notes here.\n-->",
        "### Fixed\n<!--\n- Hidden placeholder.\n-->\n<!-- Another placeholder. -->",
        "<!--\nUnfinished hidden placeholder.",
    ],
)
def test_changelog_rejects_sections_without_visible_entries(
    release_check, tmp_path, monkeypatch, body
):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(f"## [0.8.4] - 2026-10-10\n\n{body}\n", encoding="utf-8")
    monkeypatch.setattr(release_check, "CHANGELOG_PATH", str(changelog))

    with pytest.raises(SystemExit, match="1"):
        release_check.changelog_was_handled("0.8.4")


@pytest.mark.parametrize(
    "body",
    [
        "### Fixed\n\n- Fixed MIDI export.",
        "<!--\nHidden placeholder.\n-->\n### Fixed\n\n- Fixed MIDI export.",
        "<!-- Hidden -->- Fixed MIDI export.<!-- Hidden too -->",
    ],
)
def test_changelog_accepts_visible_entries(release_check, tmp_path, monkeypatch, body):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(f"## [0.8.4] - 2026-10-10\n\n{body}\n", encoding="utf-8")
    monkeypatch.setattr(release_check, "CHANGELOG_PATH", str(changelog))

    release_check.changelog_was_handled("0.8.4")


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        " - not-a-date",
        " - 2026-2-03",
        " - 20261010",
        " - 2026-10-10T12:00:00",
        " - 2026-02-29",
        " - 2026-04-31",
        " - 0000-01-01",
    ],
)
def test_section_body_rejects_invalid_heading_dates(release_check, capsys, suffix):
    text = f"## [0.8.4]{suffix}\n\n- Fixed MIDI export.\n"
    with pytest.raises(SystemExit, match="1"):
        release_check.section_body(text, "0.8.4")
    assert "[0.8.4] heading needs a valid YYYY-MM-DD date" in capsys.readouterr().err


def test_hidden_release_heading_cannot_supply_notes(release_check):
    hidden = "<!--\n## [0.8.4] - 2026-10-10\n- Draft\n-->\n"
    assert release_check.section_body(hidden, "0.8.4") is None
    visible = "## [0.8.4] - 2026-10-10\n- Published\n"
    assert (
        release_check.section_body(hidden + visible, "0.8.4").strip() == "- Published"
    )


def test_literal_comment_markers_preserve_release_notes(release_check):
    notes = "- Strings like `<!--` are visible.\n- Keep this too."
    text = (
        "## [Unreleased]\n- Document ``<!--`` syntax.\n"
        f"## [0.8.4] - 2026-10-10\n{notes}\n"
        "<!-- hidden notes -->\n## [0.8.3] - 2026-10-09\n"
    )
    assert release_check.section_body(text, "0.8.4").strip() == notes


@pytest.mark.parametrize("tick", [r"\`", "`"])
def test_unpaired_ticks_cannot_expose_hidden_release_entries(
    release_check, tmp_path, monkeypatch, tick
):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        f"## [Unreleased]\n- Marker {tick}\n\n"
        "## [0.8.4] - 2026-10-10\n<!-- hidden draft -->\n\n"
        f"## [0.8.3] - 2026-10-09\n- Marker {tick}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(release_check, "CHANGELOG_PATH", str(changelog))
    with pytest.raises(SystemExit):
        release_check.changelog_was_handled("0.8.4")


@pytest.mark.parametrize("marker", ["```", "~~~~"])
def test_fenced_examples_do_not_change_release_boundaries(release_check, marker):
    example = f"  {marker}html\n<!--\n## [0.8.4] - invalid\n{marker}{marker[0]}"
    notes = f"- Published\n{example}\n- Still published"
    text = (
        f"## [Unreleased]\n{example}\n"
        f"## [0.8.4] - 2026-10-10\n{notes}\n"
        "## [0.8.3] - 2026-10-09\n- Older"
    )
    assert release_check.section_body(text, "0.8.4") == notes


@pytest.mark.parametrize(
    "example",
    ["```<!--``` is literal", "    <!--", "\t<!--", " \t<!--", "  \t<!--", "   \t<!--"],
)
def test_code_example_cannot_hide_next_release(release_check, example):
    text = f"## [Unreleased]\n\n{example}\n\n## [0.8.4] - 2026-10-10\n- Published"
    assert release_check.section_body(text, "0.8.4") == "- Published"


def test_release_notes_keep_first_example_indented(release_check):
    notes = "    <!--\n\n- Published"
    text = f"## [0.8.4] - 2026-10-10\n\n{notes}\n\n## [0.8.3] - 2026-10-09"
    assert release_check.section_body(text, "0.8.4") == notes


def test_changelog_gate_rejects_invalid_heading_date(
    release_check, tmp_path, monkeypatch, capsys
):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "## [0.8.4] - 2026-02-29\n\n- Fixed MIDI export.\n", encoding="utf-8"
    )
    monkeypatch.setattr(release_check, "CHANGELOG_PATH", str(changelog))

    with pytest.raises(SystemExit, match="1"):
        release_check.changelog_was_handled("0.8.4")
    assert "[0.8.4] heading needs a valid YYYY-MM-DD date" in capsys.readouterr().err


@pytest.mark.parametrize("heading_date", ["2026-10-10", "2024-02-29"])
def test_changelog_accepts_valid_heading_dates(
    release_check, tmp_path, monkeypatch, heading_date
):
    changelog = tmp_path / "CHANGELOG.md"
    text = (
        "## [Unreleased]\n\n- Future changes.\n\n"
        f"## [0.8.4] - {heading_date}\n\n- Fixed MIDI export.\n\n"
        "## [0.8.3] - not-a-date\n\n- Older notes.\n"
    )
    changelog.write_text(text, encoding="utf-8")
    monkeypatch.setattr(release_check, "CHANGELOG_PATH", str(changelog))

    release_check.changelog_was_handled("0.8.4")
    assert release_check.section_body(text, "0.8.4").strip() == "- Fixed MIDI export."


# SemVer 2.0.0 section 11.4 example ordering, lowest to highest.
SEMVER_ORDER = [
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-beta.2",
    "1.0.0-beta.11",
    "1.0.0-rc.1",
    "1.0.0",
]


@pytest.mark.parametrize(("lower", "higher"), list(pairwise(SEMVER_ORDER)))
def test_greater_than_follows_semver_prerelease_precedence(
    release_check, lower, higher
):
    assert release_check.greater_than(higher, lower)
    assert not release_check.greater_than(lower, higher)


def _write_install_docs(tmp_path, version):
    pin = f"git+https://github.com/laceyp99/conductor-core.git@v{version}"
    (tmp_path / "README.md").write_text(f'uv add "conductor-core @ {pin}"\n')
    guides = tmp_path / "docs" / "guides"
    guides.mkdir(parents=True)
    (guides / "install.md").write_text(f'    pip install "conductor-core @ {pin}"\n')
    return tmp_path / "docs"


def test_install_pins_accept_the_new_version(release_check, tmp_path, monkeypatch):
    docs = _write_install_docs(tmp_path, "0.15.0")
    monkeypatch.setattr(
        release_check, "INSTALL_DOC_PATHS", (str(tmp_path / "README.md"), str(docs))
    )

    release_check.install_pins_match("0.15.0")


def test_install_pins_report_every_stale_pin(
    release_check, tmp_path, monkeypatch, capsys
):
    docs = _write_install_docs(tmp_path, "0.13.2")
    monkeypatch.setattr(
        release_check, "INSTALL_DOC_PATHS", (str(tmp_path / "README.md"), str(docs))
    )

    with pytest.raises(SystemExit, match="1"):
        release_check.install_pins_match("0.15.0")
    error = capsys.readouterr().err
    assert "README.md:1 pins v0.13.2" in error
    assert "install.md:1 pins v0.13.2" in error
