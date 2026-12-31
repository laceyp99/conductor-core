#!/usr/bin/env python3
"""Validate pull-request release metadata.

A non-skip pull request must:

1. declare a valid Semantic Versioning version in ``pyproject.toml``,
2. bump that version above the version on the base branch, and
3. add a non-empty ``[x.y.z] - YYYY-MM-DD`` section to ``CHANGELOG.md`` matching
   the new version. The release workflow publishes that section as release notes.
4. pin every ``conductor-core.git@vX.Y.Z`` install command in the README and
   ``docs/`` to the new version, so merged docs install the release they describe.

Pull requests are skipped when they carry the ``skip-release`` label or use a
Conventional Commit title whose type is test, ci, docs, style, or chore. The
script is intentionally stdlib-only so CI can run it without environment setup.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path
from typing import NoReturn

CHANGELOG_PATH = "CHANGELOG.md"
PYPROJECT_PATH = "pyproject.toml"
# Markdown files, or directories searched recursively, that hold install pins.
INSTALL_DOC_PATHS = ("README.md", "docs")
# Numeric versions only, so placeholders such as ``@vX.Y.Z`` in prose are ignored.
INSTALL_PIN = re.compile(r"conductor-core\.git@v(?P<version>\d+\.\d+\.\d+[^\s\"'`]*)")

SKIP_LABEL = "skip-release"
SKIP_TYPES = {"test", "ci", "docs", "style", "chore"}

CONVENTIONAL_TITLE = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]+\))?!?: ")

# Semantic Versioning 2.0.0, https://semver.org
SEMVER = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+(?P<build>[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)

# A Keep a Changelog version heading, e.g. "## [0.6.0] - 2026-09-11".
HEADING = re.compile(r"^##\s+\[(?P<version>[^\]]+)\](?:\s*-\s*(?P<date>.+))?\s*$")


def fail(message: str) -> NoReturn:
    print(f"release-check: {message}", file=sys.stderr)
    sys.exit(1)


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        fail(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def declared_version(raw: str, source: str) -> str:
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as error:
        fail(f"could not parse {source}: {error}")
    try:
        return str(data["project"]["version"])
    except KeyError:
        fail(f"{source} does not declare project.version")


def is_skipped() -> str | None:
    labels = json.loads(os.environ.get("PR_LABELS", "[]"))
    if SKIP_LABEL in labels:
        return f"the {SKIP_LABEL!r} label is present"

    title = os.environ.get("PR_TITLE", "")
    match = CONVENTIONAL_TITLE.match(title)
    if match and match.group("type") in SKIP_TYPES:
        return f"the PR title type {match.group('type')!r} does not affect releases"
    return None


def parse_semver(version: str) -> tuple[int, int, int, list[str] | None] | None:
    match = SEMVER.match(version)
    if match is None:
        return None
    prerelease = match.group("prerelease")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        None if prerelease is None else prerelease.split("."),
    )


def greater_than(left: str, right: str) -> bool:
    left_key = parse_semver(left)
    right_key = parse_semver(right)
    if left_key is None or right_key is None:
        return False

    if left_key[:3] != right_key[:3]:
        return left_key[:3] > right_key[:3]

    left_pre, right_pre = left_key[3], right_key[3]
    if left_pre is None or right_pre is None:
        return left_pre is None and right_pre is not None

    for left_part, right_part in zip(left_pre, right_pre, strict=False):
        if left_part == right_part:
            continue
        left_numeric = left_part.isdigit()
        right_numeric = right_part.isdigit()
        if left_numeric and right_numeric:
            return int(left_part) > int(right_part)
        if left_numeric != right_numeric:
            # SemVer 11.4.3: numeric identifiers sort below nonnumeric ones.
            return not left_numeric
        return left_part > right_part
    return len(left_pre) > len(right_pre)


def section_body(text: str, version: str) -> str | None:
    """Return the selected release's notes, rejecting an invalid heading date."""
    lines = text.splitlines()
    found = []
    fence = None
    in_comment = False

    def strip_comment(match: re.Match[str]) -> str:
        nonlocal in_comment
        if not match["comment"]:
            return match[0]
        in_comment = not match["closed"]
        return ""

    for index, original in enumerate(lines):
        line = original
        if fence is not None:
            if fence.fullmatch(line):
                fence = None
            continue
        if in_comment:
            _, end, line = line.partition("-->")
            in_comment = not end
        elif line.expandtabs(4).startswith("    "):
            continue
        elif opening := re.fullmatch(r" {0,3}(?:(`{3,})[^`]*|(~{3,}).*)", line):
            marker = opening[1] or opening[2]
            # A closing fence can be longer, but must use the same marker.
            fence = re.compile(r" {0,3}" + marker + marker[0] + r"*[ \t]*")
            continue

        # Escapes and inline code take precedence over comment openers.
        lines[index] = re.sub(
            r"\\[\\`]|(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
            r"|(?P<comment><!--.*?(?:(?P<closed>-->)|$))",
            strip_comment,
            line,
        )
        if match := HEADING.fullmatch(lines[index]):
            found.append((index, match))
    for position, (start, match) in enumerate(found):
        if match.group("version") != version:
            continue
        heading_date = (match.group("date") or "").strip()
        try:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", heading_date):
                raise ValueError("expected YYYY-MM-DD")
            date.fromisoformat(heading_date)
        except ValueError:
            fail(f"{CHANGELOG_PATH} [{version}] heading needs a valid YYYY-MM-DD date.")
        end = found[position + 1][0] if position + 1 < len(found) else len(lines)
        # Leading spaces can make the first line a Markdown code example.
        return "\n".join(lines[start + 1 : end]).strip("\n")
    return None


def entry_lines(body: str) -> list[str]:
    """Return non-empty lines from the visible section body."""
    return [line.strip() for line in body.splitlines() if line.strip()]


def changelog_was_handled(new_version: str) -> None:
    if not Path(CHANGELOG_PATH).exists():
        fail(f"{CHANGELOG_PATH} does not exist")

    text = Path(CHANGELOG_PATH).read_text(encoding="utf-8")
    # Subheadings like "### Added" and HTML comments are outline, not notes.
    entries = [
        line
        for line in entry_lines(section_body(text, new_version) or "")
        if not line.startswith("#")
    ]
    if not entries:
        fail(
            f"{CHANGELOG_PATH} needs a [{new_version}] section with user-facing "
            "entries. Merging publishes that section as the release notes."
        )

    print(
        f"release-check: {CHANGELOG_PATH} has a [{new_version}] section "
        "matching pyproject.toml."
    )


def install_pins_match(new_version: str) -> None:
    files = []
    for name in INSTALL_DOC_PATHS:
        path = Path(name)
        files.extend(sorted(path.rglob("*.md")) if path.is_dir() else [path])

    stale = []
    for path in files:
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        stale.extend(
            f"{path}:{number} pins v{match.group('version')}"
            for number, line in enumerate(lines, start=1)
            for match in INSTALL_PIN.finditer(line)
            if match.group("version") != new_version
        )
    if stale:
        details = "\n  ".join(stale)
        fail(f"install commands must pin v{new_version}:\n  {details}")
    print(f"release-check: install commands pin v{new_version}.")


def main() -> None:
    skipped_reason = is_skipped()
    if skipped_reason is not None:
        print(f"release-check: skipped because {skipped_reason}.")
        return

    base_ref = os.environ.get("BASE_REF", "main")
    new_version = declared_version(
        Path(PYPROJECT_PATH).read_text(encoding="utf-8"), PYPROJECT_PATH
    )
    if parse_semver(new_version) is None:
        fail(
            f"pyproject.toml version {new_version!r} is not valid Semantic Versioning."
        )

    base_version = declared_version(
        git("show", f"origin/{base_ref}:{PYPROJECT_PATH}"),
        f"origin/{base_ref}:{PYPROJECT_PATH}",
    )
    if parse_semver(base_version) is None:
        fail(
            f"the {base_version!r} version on {base_ref} is not valid Semantic "
            "Versioning."
        )
    if not greater_than(new_version, base_version):
        fail(
            f"pyproject.toml version {new_version!r} must be greater than the "
            f"{base_version!r} version on {base_ref}."
        )

    changelog_was_handled(new_version)
    install_pins_match(new_version)
    print(
        f"release-check: version {base_version} -> {new_version} and "
        f"{CHANGELOG_PATH} are consistent."
    )


if __name__ == "__main__":
    main()
