from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a simple default configuration."""

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )
    return logging.getLogger(name)
