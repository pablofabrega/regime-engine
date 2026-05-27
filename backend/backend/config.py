"""Application settings, loaded from environment variables.

Centralizing config here keeps credential handling in one place and lets the
DataProvider factory pick an implementation purely from env without leaking
keys into call sites.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ProviderName = Literal["yfinance", "polygon", "alpaca"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Data provider ---
    market_data_provider: ProviderName = Field(default="yfinance", alias="MARKET_DATA_PROVIDER")
    polygon_api_key: str | None = Field(default=None, alias="POLYGON_API_KEY")
    alpaca_api_key: str | None = Field(default=None, alias="ALPACA_API_KEY")
    alpaca_api_secret: str | None = Field(default=None, alias="ALPACA_API_SECRET")
    fred_api_key: str | None = Field(default=None, alias="FRED_API_KEY")

    # --- Database ---
    database_url: str = Field(
        default="postgresql+psycopg2://regime:regime@localhost:5432/regime_engine",
        alias="DATABASE_URL",
    )

    # --- Cache ---
    data_cache_dir: Path = Field(default=Path("./data_cache"), alias="DATA_CACHE_DIR")

    # --- App ---
    app_env: str = Field(default="dev", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    cors_origins: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance. Safe to call from anywhere."""
    return Settings()
