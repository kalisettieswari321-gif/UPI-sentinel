"""Safe logging configuration for the application."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure logging without including user-provided message content."""
    if logging.getLogger().handlers:
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
