"""
Structured logging setup for the Japanese MDD project.

Provides a ``setup_logger`` factory that creates loggers with:

* **Console handler** – colorised output for interactive use.
* **File handler**    – plain-text logs written to ``<log_dir>/<name>.log``.

Colours are applied via ANSI escape codes and degrade gracefully on
terminals that do not support them.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


# =====================================================================
# ANSI colour codes (no-op when ``NO_COLOR`` env var is set or on
# non-TTY streams).
# =====================================================================

_RESET = "\033[0m"
_COLOURS: dict[int, str] = {
    logging.DEBUG:    "\033[36m",    # cyan
    logging.INFO:     "\033[32m",    # green
    logging.WARNING:  "\033[33m",    # yellow
    logging.ERROR:    "\033[31m",    # red
    logging.CRITICAL: "\033[1;31m",  # bold red
}


class _ColouredFormatter(logging.Formatter):
    """Formatter that prepends an ANSI colour code based on log level."""

    def __init__(self, fmt: str, datefmt: str | None = None) -> None:
        super().__init__(fmt, datefmt=datefmt)
        self._use_colour = (
            "NO_COLOR" not in os.environ
            and hasattr(sys.stderr, "isatty")
            and sys.stderr.isatty()
        )

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if self._use_colour:
            colour = _COLOURS.get(record.levelno, "")
            return f"{colour}{message}{_RESET}"
        return message


# =====================================================================
# Public API
# =====================================================================

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name: str = "mdd",
    log_dir: str | Path | None = None,
    level: int | str = logging.INFO,
) -> logging.Logger:
    """Create and configure a logger instance.

    If the logger *name* already has handlers (e.g. from a previous call),
    they are cleared and re-created so that settings can be updated safely
    during interactive / notebook workflows.

    Parameters
    ----------
    name : str
        Logger name (usually ``__name__`` of the calling module or a
        project-wide name such as ``"mdd"``).
    log_dir : str | Path | None
        Directory for the log file.  When *None* only console output is
        configured.
    level : int | str
        Logging level – accepts integers (``logging.DEBUG``) or strings
        (``"DEBUG"``).

    Returns
    -------
    logging.Logger
        Configured logger.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove stale handlers from previous calls.
    for handler in list(logger.handlers):
        handler.close()
    logger.handlers.clear()

    # --- Console handler (coloured) ---
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(
        _ColouredFormatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
    )
    logger.addHandler(console_handler)

    # --- File handler (plain text) ---
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_path = log_dir / f"{name}.log"
        file_handler = logging.FileHandler(
            str(file_path), encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
        )
        logger.addHandler(file_handler)
        logger.debug("Log file: %s", file_path)

    # Prevent messages from propagating to the root logger and being
    # printed twice when other libraries also configure root.
    logger.propagate = False

    return logger
