"""Structured JSON logging setup.

Adds request_id / portfolio_id fields when set via contextvars, so every log
line within a request can be correlated.
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar

try:
    # python-json-logger >= 3.1 moved the formatter to a `json` submodule.
    from pythonjsonlogger.json import JsonFormatter
except ImportError:  # older versions
    from pythonjsonlogger.jsonlogger import JsonFormatter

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
    formatter = JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(request_id)s %(portfolio_id)s"
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level.upper())
