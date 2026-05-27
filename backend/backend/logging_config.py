"""Structured JSON logging setup.

Adds request_id / portfolio_id fields when set via contextvars, so every log
line within a request can be correlated.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar

from pythonjsonlogger import jsonlogger

from backend.config import get_settings

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
portfolio_id_var: ContextVar[str | None] = ContextVar("portfolio_id", default=None)


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.portfolio_id = portfolio_id_var.get()
        return True


def configure_logging() -> None:
    settings = get_settings()
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(ContextFilter())
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(request_id)s %(portfolio_id)s"
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level.upper())
