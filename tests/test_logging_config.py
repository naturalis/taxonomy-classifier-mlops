"""Unit tests for the entrypoint logging setup."""

from __future__ import annotations

import logging

import pytest

from taxonomy_classifier_mlops.pipelines.entrypoints.logging_config import configure_logging

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _restore_root_logging():
    """Snapshot and restore the root logger so ``force=True`` does not leak across tests."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def test_configure_logging_emits_info_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    logging.getLogger("taxonomy_classifier_mlops.test").info("hello-signal")
    out = capsys.readouterr().out
    assert "hello-signal" in out
    assert "INFO" in out


def test_configure_logging_respects_log_level_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    configure_logging()
    log = logging.getLogger("taxonomy_classifier_mlops.test_env")
    log.info("info-hidden")
    log.warning("warn-shown")
    out = capsys.readouterr().out
    assert "info-hidden" not in out
    assert "warn-shown" in out


def test_configure_logging_resolves_named_level_lowercase() -> None:
    # Named levels resolve via logging.getLevelName (portable to Python 3.10, where
    # logging.getLevelNamesMapping does not exist -- the GPU training env).
    configure_logging("debug")
    assert logging.getLogger().level == logging.DEBUG


def test_configure_logging_unknown_name_falls_back_to_info() -> None:
    configure_logging("not-a-level")
    assert logging.getLogger().level == logging.INFO


def test_configure_logging_accepts_numeric_string() -> None:
    configure_logging("10")
    assert logging.getLogger().level == logging.DEBUG
