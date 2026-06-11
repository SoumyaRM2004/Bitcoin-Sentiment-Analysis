"""
Bitcoin Risk Analytics — Centralized Logging
==============================================
Provides consistent, named loggers across all modules.

Usage:
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Pipeline started")
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(
    name: str,
    log_file: Optional[str] = None,
    level: Optional[str] = None,
) -> logging.Logger:
    """
    Create and configure a named logger with console and optional file output.

    Args:
        name: Logger name — use ``__name__`` for automatic module hierarchy.
        log_file: Optional log filename (stored under ``PROJECT_ROOT/logs/``).
        level: Override log level (e.g. "DEBUG"). Defaults to config value.

    Returns:
        A configured ``logging.Logger`` instance.

    Notes:
        Loggers are cached by name. Subsequent calls with the same name
        return the existing logger without adding duplicate handlers.
    """
    # Late import to avoid circular dependency at module load time
    from config.config import LOG_DIR, LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT

    logger = logging.getLogger(name)

    # Prevent adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    resolved_level = getattr(logging, (level or LOG_LEVEL).upper(), logging.INFO)
    logger.setLevel(resolved_level)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # --- Console Handler (stdout) ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # --- File Handler (optional) ---
    if log_file:
        file_path = LOG_DIR / log_file
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
