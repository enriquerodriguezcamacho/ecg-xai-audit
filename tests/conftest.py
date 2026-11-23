"""Pytest configuration: tests marked ``data`` are skipped when data/processed/ is absent."""

from pathlib import Path

import pytest

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if PROCESSED.is_dir() and any(PROCESSED.iterdir()):
        return
    skip = pytest.mark.skip(reason="data/processed/ is absent (run `make data && make cache`)")
    for item in items:
        # get_closest_marker, not `"data" in item.keywords`: keywords include directory names, so the latter
        # silently skipped every test under tests/data/.
        if item.get_closest_marker("data") is not None:
            item.add_marker(skip)
