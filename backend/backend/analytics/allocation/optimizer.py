"""Portfolio optimizer (Module 6) — convex allocation under regime risk.

Two user-selectable objectives, both solved with cvxpy:

  A. Minimize variance        min  w' Sigma w
  B. Minimize CVaR (95%)      min  CVaR_alpha( portfolio loss )

Both are constrained to be long-only, fully invested (after an optional cash
reserve), capped per asset and per sector, and to clear a return floor that
encodes the user's risk preference.

Risk preference as a walk along the efficient frontier
------------------------------------------------------
Rather than inventing an ad-hoc knob, we traverse the efficient frontier. Two
anchor portfolios are solved first under the same constraints:

  * the minimum-risk portfolio  -> its expected return r_min
  * the maximum-return portfolio -> its expected return r_max

The risk preference then sets a return *floor* tau between those anchors:

      conservative -> tau = r_min                (pure risk minimization)
      balanced     -> tau = r_min + 0.5*(r_max-r_min)
      aggressive   -> tau = r_min + 0.95*(r_max-r_min)

The chosen objective is minimized subject to w' mu >= tau. Because tau never
exceeds the feasible maximum, the problem stays feasible. Aggressive investors
accept more risk to sit near the high-return end of the frontier; conservative
investors sit at the low-risk end.

A caveat we surface honestly: expected returns ``mu`` are estimated from the
historical sample mean, which is the noisiest input in mean-variance
optimization (Markowitz portfolios are notoriously sensitive to return
estimates). The variance/CVaR structure is far more stable than mu, which is why
the *risk* side of this engine is the trustworthy part.

CVaR objective (Rockafellar-Uryasev)
------------------------------------
For a scenario matrix R (S daily return scenarios x N assets), the 95% CVaR of
the portfolio loss is the convex program

    min_{w, zeta, u>=0}   zeta + 1/((1-conf) * S) * sum_s u_s
    s.t.                   u_s >= -(R_s . w) - zeta      for all s

zeta converges to the VaR threshold and the objective equals the CVaR (the mean
loss in the worst (1-conf) tail). This is exact and linear — no distributional
assumption, unlike parametric VaR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS = 252

RISK_PREFERENCE_FRAC = {
    "conservative": 0.0,
    "balanced": 0.5,
    "aggressive": 0.95,
}


@dataclass
class OptimizerConstraints:
    """Allocation constraints from the CLAUDE.md spec.

    max_weight        per-asset cap (default 30%).
    max_sector_weight per-sector cap (default 50%); requires `sectors`.
    min_cash          fraction held as risk-free cash (default 0%); the risky
                      weights then sum to 1 - min_cash.
    """

    max_weight: float = 0.30
    max_sector_weight: float = 0.50
    min_cash: float = 0.0
    long_only: bool = True


@dataclass
class OptimizationResult:
    weights: dict[str, float]            # risky-asset weights (sum to 1 - min_cash)
    cash: float                          # reserved cash weight
    objective: str                       # "min_variance" | "min_cvar"
    risk_preference: str
    expected_return_annual: float        # w' mu * 252
    expected_vol_annual: float           # sqrt(w' Sigma w * 252)  (when cov available)
    cvar_95_daily: float                 # daily 95% CVaR of the solution (when scenarios available)
    return_floor_annual: float           # tau used (annualized)
    status: str
    risk_contributions: dict[str, float] = field(default_factory=dict)


class PortfolioOptimizer:
    """cvxpy-based optimizer over a fixed asset universe.

    Provide a sector map once; then call ``optimize`` with the regime's
    covariance (for min-variance) or scenario returns (for min-CVaR).
    """

    def __init__(
        self,
        assets: list[str],
        sectors: dict[str, str] | None = None,
        constraints: OptimizerConstraints | None = None,
    ) -> None:
        self.assets = list(assets)
        self.sectors = sectors or {}
        self.cons = constraints or OptimizerConstraints()

    # --- public API ---------------------------------------------------------

    def optimize(
        self,
        objective: str = "min_variance",
        *,
        cov: pd.DataFrame | None = None,
        scenarios: pd.DataFrame | None = None,
        mu: pd.Series | None = None,
        risk_preference: str = "balanced",
    ) -> OptimizationResult:
        """Solve the chosen objective under the constraints + risk preference.

        min_variance needs `cov`. min_cvar needs `scenarios` (dates x assets).
        `mu` (expected DAILY returns) drives the return floor; if omitted it is
        the mean of `scenarios` (or zero if only `cov` is supplied).
        """
        if risk_preference not in RISK_PREFERENCE_FRAC:
            raise ValueError(f"unknown risk_preference: {risk_preference}")

        mu_vec = self._resolve_mu(mu, scenarios)
        # Anchor returns define the feasible return band for the floor.
        r_min = self._anchor_return(objective, cov, scenarios, mu_vec, minimize_risk=True)
        r_max = self._max_return(mu_vec)
        frac = RISK_PREFERENCE_FRAC[risk_preference]
        tau = r_min + frac * max(r_max - r_min, 0.0)

        w = cp.Variable(len(self.assets))
        constraints = self._base_constraints(w)
        constraints.append(mu_vec.values @ w >= tau)

        if objective == "min_variance":
            if cov is None:
                raise ValueError("min_variance requires a covariance matrix")
            sigma = self._aligned(cov).values
            prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma))), constraints)
        elif objective == "min_cvar":
            if scenarios is None:
                raise ValueError("min_cvar requires a scenario return matrix")
            obj = self._cvar_objective(w, scenarios, constraints)
            prob = cp.Problem(cp.Minimize(obj), constraints)
        else:
            raise ValueError(f"unknown objective: {objective}")

        self._solve(prob)
        weights = self._extract_weights(w)
        return self._build_result(
            weights, objective, risk_preference, mu_vec, cov, scenarios, tau, prob.status
        )

    # --- objective / constraint construction --------------------------------

    def _base_constraints(self, w: cp.Variable) -> list:
        """Long-only, budget (after cash), per-asset cap, per-sector cap."""
        budget = 1.0 - self.cons.min_cash
        cons = [cp.sum(w) == budget]
        if self.cons.long_only:
            cons.append(w >= 0)
        cons.append(w <= self.cons.max_weight)
        # Sector caps: sum of weights within each sector <= max_sector_weight.
        if self.sectors:
            for sector in sorted(set(self.sectors.values())):
                idx = [i for i, a in enumerate(self.assets) if self.sectors.get(a) == sector]
                if idx:
                    cons.append(cp.sum(w[idx]) <= self.cons.max_sector_weight)
        return cons

    def _cvar_objective(self, w: cp.Variable, scenarios: pd.DataFrame, constraints: list):
        """Rockafellar-Uryasev CVaR; appends its auxiliary constraints in place."""
        r = self._aligned_cols(scenarios).dropna(how="any").values  # (S, N)
        s = r.shape[0]
        conf = 0.95
        zeta = cp.Variable()
        u = cp.Variable(s, nonneg=True)
        # loss_s = -(R_s . w);  u_s >= loss_s - zeta
        constraints.append(u >= -(r @ w) - zeta)
        return zeta + (1.0 / ((1.0 - conf) * s)) * cp.sum(u)

    # --- anchor portfolios for the return band -------------------------------

    def _anchor_return(
        self,
        objective: str,
        cov: pd.DataFrame | None,
        scenarios: pd.DataFrame | None,
        mu_vec: pd.Series,
        *,
        minimize_risk: bool,
    ) -> float:
        """Expected return of the minimum-risk portfolio under the same risk
        measure as the objective (variance or CVaR), constraints applied."""
        w = cp.Variable(len(self.assets))
        constraints = self._base_constraints(w)
        if objective == "min_variance" and cov is not None:
            sigma = self._aligned(cov).values
            prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma))), constraints)
        elif objective == "min_cvar" and scenarios is not None:
            obj = self._cvar_objective(w, scenarios, constraints)
            prob = cp.Problem(cp.Minimize(obj), constraints)
        else:
            # Fall back to variance anchor if inputs are mismatched.
            return float(mu_vec.min()) * (1.0 - self.cons.min_cash)
        self._solve(prob)
        if w.value is None:
            return float(mu_vec.min()) * (1.0 - self.cons.min_cash)
        return float(mu_vec.values @ np.clip(w.value, 0, None))

    def _max_return(self, mu_vec: pd.Series) -> float:
        """Max achievable expected return under the constraints (an LP)."""
        w = cp.Variable(len(self.assets))
        constraints = self._base_constraints(w)
        prob = cp.Problem(cp.Maximize(mu_vec.values @ w), constraints)
        self._solve(prob)
        if w.value is None:
            return float(mu_vec.max()) * (1.0 - self.cons.min_cash)
        return float(mu_vec.values @ w.value)

    # --- helpers -------------------------------------------------------------

    def _resolve_mu(self, mu: pd.Series | None, scenarios: pd.DataFrame | None) -> pd.Series:
        if mu is not None:
            return mu.reindex(self.assets).fillna(0.0)
        if scenarios is not None:
            return self._aligned_cols(scenarios).mean().reindex(self.assets).fillna(0.0)
        return pd.Series(0.0, index=self.assets)

    def _aligned(self, cov: pd.DataFrame) -> pd.DataFrame:
        return cov.reindex(index=self.assets, columns=self.assets)

    def _aligned_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.reindex(columns=self.assets)

    def _solve(self, prob: cp.Problem) -> None:
        # CLARABEL handles QP/LP/SOCP robustly and ships with cvxpy. Fall back to
        # SCS (first-order) if the interior-point solver chokes on a problem.
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                prob.solve(solver=solver)
                if prob.status in ("optimal", "optimal_inaccurate"):
                    return
            except cp.error.SolverError as exc:
                logger.warning("solver %s failed: %s", solver, exc)
        logger.warning("optimization status: %s", prob.status)

    def _extract_weights(self, w: cp.Variable) -> dict[str, float]:
        if w.value is None:
            # Infeasible/failed: fall back to an equal-weight allocation so the
            # caller always gets a usable portfolio (and a non-optimal status).
            budget = 1.0 - self.cons.min_cash
            eq = budget / len(self.assets)
            return {a: eq for a in self.assets}
        raw = np.clip(np.asarray(w.value).flatten(), 0.0, None)
        # Tiny numerical dust -> 0; renormalize to the intended budget.
        raw[raw < 1e-6] = 0.0
        budget = 1.0 - self.cons.min_cash
        total = raw.sum()
        if total > 0:
            raw = raw * (budget / total)
        return {a: float(raw[i]) for i, a in enumerate(self.assets)}

    def _build_result(
        self,
        weights: dict[str, float],
        objective: str,
        risk_preference: str,
        mu_vec: pd.Series,
        cov: pd.DataFrame | None,
        scenarios: pd.DataFrame | None,
        tau: float,
        status: str,
    ) -> OptimizationResult:
        w = np.array([weights[a] for a in self.assets])
        exp_ret = float(mu_vec.values @ w) * TRADING_DAYS

        exp_vol = float("nan")
        risk_contrib: dict[str, float] = {}
        if cov is not None:
            sigma = self._aligned(cov).values
            var_daily = float(w @ sigma @ w)
            exp_vol = float(np.sqrt(max(var_daily, 0.0) * TRADING_DAYS))
            risk_contrib = self._variance_contributions(w, sigma)

        cvar_daily = float("nan")
        if scenarios is not None:
            cvar_daily = self._portfolio_cvar(w, scenarios)
            if not risk_contrib:
                risk_contrib = self._cvar_contributions(w, scenarios)

        return OptimizationResult(
            weights=weights,
            cash=self.cons.min_cash,
            objective=objective,
            risk_preference=risk_preference,
            expected_return_annual=exp_ret,
            expected_vol_annual=exp_vol,
            cvar_95_daily=cvar_daily,
            return_floor_annual=tau * TRADING_DAYS,
            status=status,
            risk_contributions=risk_contrib,
        )

    # --- risk attribution (consumed by the rationale engine, Module 6) -------

    def _variance_contributions(self, w: np.ndarray, sigma: np.ndarray) -> dict[str, float]:
        """Percent contribution of each asset to portfolio variance.

        Euler decomposition: total variance = sum_i w_i (Sigma w)_i, so asset i's
        share is w_i (Sigma w)_i / (w' Sigma w). These sum to 1 and answer
        "where is my risk actually coming from"."""
        port_var = float(w @ sigma @ w)
        if port_var <= 0:
            return {a: 0.0 for a in self.assets}
        marginal = sigma @ w
        contrib = w * marginal / port_var
        return {a: float(contrib[i]) for i, a in enumerate(self.assets)}

    def _portfolio_cvar(self, w: np.ndarray, scenarios: pd.DataFrame, conf: float = 0.95) -> float:
        r = self._aligned_cols(scenarios).dropna(how="any").values
        port = r @ w
        losses = -port
        var = np.quantile(losses, conf)
        tail = losses[losses >= var]
        return float(tail.mean()) if tail.size else float(var)

    def _cvar_contributions(
        self, w: np.ndarray, scenarios: pd.DataFrame, conf: float = 0.95
    ) -> dict[str, float]:
        """Percent contribution of each asset to portfolio CVaR.

        Average each asset's signed loss contribution (-w_i r_{s,i}) over the
        tail scenarios that define CVaR, normalized to sum to 1. Tells you which
        holdings drive the worst-case losses (e.g. tech names dominating crisis
        CVaR)."""
        r = self._aligned_cols(scenarios).dropna(how="any").values
        port = r @ w
        losses = -port
        var = np.quantile(losses, conf)
        tail = losses >= var
        if tail.sum() == 0:
            return {a: 0.0 for a in self.assets}
        # per-asset loss in tail scenarios: -(w_i * r_{s,i})
        per_asset = -(r[tail] * w)  # (T, N)
        avg = per_asset.mean(axis=0)
        total = avg.sum()
        if abs(total) < 1e-12:
            return {a: 0.0 for a in self.assets}
        return {a: float(avg[i] / total) for i, a in enumerate(self.assets)}
