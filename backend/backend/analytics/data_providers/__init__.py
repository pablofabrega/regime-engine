"""Data provider package. Import the factory from here."""

from backend.analytics.data_providers.base import DataProvider
from backend.analytics.data_providers.factory import get_data_provider

__all__ = ["DataProvider", "get_data_provider"]
