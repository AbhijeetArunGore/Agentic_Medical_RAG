"""Centralized structured logger for Agentic Medical RAG with request-ID correlation."""

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from app.utils.config import settings

# Context variable populated by HTTP middleware so every log line correlates to a request
request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class _StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking extra secrets."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _RequestIdFilter(logging.Filter):
    """Injects the current request_id into text-formatted log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


def get_logger(name: str) -> logging.Logger:
    """Configures and returns a standardized logger instance.

    Args:
        name (str): Name of the logger module.

    Returns:
        logging.Logger: Standard python logger configured with text or JSON format.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

        handler = logging.StreamHandler(sys.stdout)
        handler.addFilter(_RequestIdFilter())
        if settings.LOG_FORMAT == "json":
            handler.setFormatter(_StructuredJsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] [%(levelname)s] [%(name)s] [req=%(request_id)s]: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
        logger.addHandler(handler)
        logger.propagate = False

    return logger
