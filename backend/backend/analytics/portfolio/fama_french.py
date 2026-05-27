"""Fama-French 3-factor decomposition for portfolio returns.

Methodology
-----------
We regress daily portfolio excess returns on the three Fama-French factors:

    R_p,t - Rf_t = alpha + beta_Mkt * (R_m - Rf)_t + beta_SMB * SMB_t
                   + beta_HML * HML_t + epsilon_t

where:
  Mkt-Rf  is the market excess return (CRSP value-weighted index minus 1-month T-bill)
  SMB     is Small-minus-Big, the size premium
  HML     is High-minus-Low book-to-market, the value premium
  alpha   is the intercept (unexplained return)

Inputs
------
Factor data comes from Ken French's data library:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html

We download the daily 3-factor file, which is published as percentages (so
0.05 means 0.05%, not 5%). We convert to decimals before regression.

Outputs
-------
FactorFitResult with:
  beta (dict of factor → coefficient)
  t_stats (dict of factor → t-statistic)
  r_squared
  n_observations
  date_range (start, end)

Interpretation in interviews
----------------------------
  beta_Mkt ≈ 1       diversified equity; tracks SPX
  beta_Mkt < 1       defensive tilt (utilities, staples, bonds)
  beta_SMB > 0       small-cap tilt
  beta_HML > 0       value tilt
  large |t| (≥2)     factor loading is statistically significant
  R² high            portfolio returns explained well by the three factors
  alpha ≈ 0          no systematic idiosyncratic return vs factors
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import statsmodels.api as sm

from backend.config import get_settings

logger = logging.getLogger(__name__)

_FF_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


@dataclass
class FactorFitResult:
    alpha: float
    alpha_tstat: float
    beta: dict[str, float]     # Mkt-RF, SMB, HML
    tstat: dict[str, float]
    r_squared: float
    n_observations: int
    start: date
    end: date


class FamaFrenchLoader:
    """Cached loader for Ken French daily 3-factor data."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or get_settings().data_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._cache_dir / "ff3_daily.parquet"

    def load(self) -> pd.DataFrame:
        """Return a DataFrame indexed by date with columns: Mkt-RF, SMB, HML, RF.

        Values are DECIMALS (not percentages). So 0.0005 = 5 bps.
        """
        if self._path.exists():
            df = pd.read_parquet(self._path)
            df.index = pd.to_datetime(df.index)
            return df

        logger.info("downloading Fama-French daily factors from Ken French library")
        resp = httpx.get(_FF_URL, timeout=60.0, headers={"User-Agent": "regime-engine/0.1"})
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            raw = zf.read(name).decode("latin-1")

        df = self._parse_ff_daily_csv(raw)
        df.to_parquet(self._path)
        return df

    @staticmethod
    def _parse_ff_daily_csv(text: str) -> pd.DataFrame:
        """Ken French CSV quirks:
         - Header is preceded by a few lines of prose; we find the first line
           starting with a date-like token.
         - Trailing lines contain annual factor data which we discard — they
           don't parse as an 8-digit date.
         - Values are percentages. Divide by 100.
        """
        lines = text.splitlines()
        header_idx = None
        for i, ln in enumerate(lines):
            parts = [p.strip() for p in ln.split(",")]
            # Header row: 4 columns starting with an empty cell then factor names.
            if len(parts) >= 4 and parts[1:4] == ["Mkt-RF", "SMB", "HML"]:
                header_idx = i
                break
        if header_idx is None:
            raise RuntimeError("Could not find header row in Fama-French CSV")

        data_lines = [lines[header_idx]]
        for ln in lines[header_idx + 1:]:
            token = ln.split(",")[0].strip()
            if len(token) == 8 and token.isdigit():
                data_lines.append(ln)
            else:
                # Annual section starts; stop.
                break

        df = pd.read_csv(io.StringIO("\n".join(data_lines)))
        df.columns = ["date", "Mkt-RF", "SMB", "HML", "RF"]
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        df = df.set_index("date")
        return df / 100.0  # convert percentages → decimals


def fit_fama_french(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame | None = None,
) -> FactorFitResult:
    """Regress portfolio daily returns on Fama-French 3 factors.

    portfolio_returns — daily simple or log returns, indexed by date.
    factors          — optional pre-loaded factor frame. If None, we load from
                       the Ken French library (cached).

    Returns a FactorFitResult with coefficients, t-stats, and R-squared.
    Uses OLS via statsmodels so t-stats and R² come with no extra math.
    """
    if factors is None:
        factors = FamaFrenchLoader().load()

    # Align on trading-day intersection. The FF file is on CRSP's calendar
    # which matches SPX trading days modulo rare exceptions.
    joined = pd.concat(
        [portfolio_returns.rename("r"), factors[["Mkt-RF", "SMB", "HML", "RF"]]], axis=1
    ).dropna()
    if len(joined) < 30:
        raise RuntimeError(f"Too few overlapping days for regression: {len(joined)}")

    y = (joined["r"] - joined["RF"]).values
    x = joined[["Mkt-RF", "SMB", "HML"]].values
    x = sm.add_constant(x)

    model = sm.OLS(y, x).fit()
    params = model.params
    tvalues = model.tvalues

    return FactorFitResult(
        alpha=float(params[0]),
        alpha_tstat=float(tvalues[0]),
        beta={"Mkt-RF": float(params[1]), "SMB": float(params[2]), "HML": float(params[3])},
        tstat={"Mkt-RF": float(tvalues[1]), "SMB": float(tvalues[2]), "HML": float(tvalues[3])},
        r_squared=float(model.rsquared),
        n_observations=int(len(joined)),
        start=joined.index.min().date(),
        end=joined.index.max().date(),
    )
