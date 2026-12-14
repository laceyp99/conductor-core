"""Collect non-fatal music adjustments for one expansion or export."""

import warnings
from collections.abc import Callable


class WarningCollector:
    """Group repeated adjustments, preserving every dropped note individually."""

    def __init__(self) -> None:
        self._groups: dict[str, dict[str, list[str]]] = {}
        self._drops: list[str] = []

    def record(self, category: str, detail: str, location: str = "") -> None:
        group = self._groups.setdefault(category, {})
        group.setdefault(detail, []).append(location)

    def drop(self, reason: str, bar: int, step: int | None) -> None:
        location = f"bar {bar}" if step is None else f"bar {bar}, step {step}"
        self._drops.append(f"{reason.removesuffix('.')} ({location}).")

    def messages(self) -> list[str]:
        result = []
        for category, group in self._groups.items():
            count = sum(map(len, group.values()))
            details = []
            for detail, locations in group.items():
                where = ", ".join(filter(None, locations))
                details.append(f"{where}: {detail}" if where else detail)
            prefix = f"{category} ({count}): " if count > 1 else ""
            result.append(prefix + " | ".join(details))
        return [*result, *self._drops]

    def emit(self, callback: Callable[[str], None] | None = None) -> None:
        for message in self.messages():
            if callback is None:
                warnings.warn(message, UserWarning, stacklevel=3)
            else:
                callback(message)
