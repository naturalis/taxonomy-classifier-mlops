"""Shared logging setup for the pipeline component entrypoints."""

from __future__ import annotations

import logging
import os
import sys


def configure_logging(level: str | int | None = None) -> None:
    """Route component logs to stdout so Azure ML captures them in ``std_log.txt``.

    Azure ML writes each job process's stdout/stderr to ``std_log.txt`` -- the first
    place you look when debugging a remote run. Python's root logger defaults to WARNING
    with no handler, so the pipeline's INFO/DEBUG signals (per-rank class counts, label
    availability, per-epoch loss and F1) are silently dropped. Every entrypoint ``main``
    calls this so those messages actually surface.

    The level defaults to the ``LOG_LEVEL`` environment variable (falling back to INFO),
    letting a job dial verbosity up to DEBUG without a code change. ``force=True`` makes
    our handler win even if an imported library (accelerate, transformers) already
    touched the root logger, and each ``StreamHandler`` record is flushed on emit so logs
    stream live rather than appearing only after the job ends.
    """
    resolved = level if level is not None else os.environ.get("LOG_LEVEL", "INFO")
    if isinstance(resolved, str):
        candidate = resolved.strip().upper()
        if candidate.lstrip("-").isdigit():
            resolved = int(candidate)
        else:
            # ``logging.getLevelName`` maps a known name to its int level on both
            # Python 3.10 and 3.11 (``getLevelNamesMapping`` is 3.11+ only, and the GPU
            # training env runs 3.10); unknown names return a "Level X" string.
            mapped = logging.getLevelName(candidate)
            resolved = mapped if isinstance(mapped, int) else None
    if not isinstance(resolved, int):
        resolved = logging.INFO
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
