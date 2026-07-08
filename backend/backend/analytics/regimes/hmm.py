"""Hidden Markov Model regime detector (Module 3b).

This is the quantitative core of the project, so the code is written to be read.
A Gaussian HMM models the market as moving between a small number of unobserved
("hidden") states. Each state emits the daily feature vector from a multivariate
Gaussian; the state itself evolves as a first-order Markov chain. We fit three
states and, after fitting, *label* them by their volatility characteristics:

    lowest  vol-feature mean  ->  "risk-on / trending"
    middle  vol-feature mean  ->  "elevated / transitional"
    highest vol-feature mean  ->  "crisis / risk-off"

What the model gives us
-----------------------
1. Viterbi decoding (``model.predict``): the single globally most-likely state
   *sequence* given all observations. This is a hard assignment — exactly one
   regime per day — and is what Module 4 uses to slice the return history when
   estimating regime-conditional covariance.

2. Forward-backward posteriors (``model.predict_proba``): the smoothed marginal
   P(state_t = k | all observations). These are *soft* assignments that sum to 1
   across states each day. Module 4 blends the regime covariances with these
   posteriors to produce a smooth, continuously-updating covariance estimate
   (we do NOT hard-switch on the regime label).

The key HMM parameters (also annotated inline below)
----------------------------------------------------
* startprob_ (pi):        P(state at t=0). Mostly a nuisance parameter here.
* transmat_  (A):         A[i, j] = P(state_t = j | state_{t-1} = i). The
                          diagonal is regime *persistence* — high diagonals mean
                          regimes are sticky, which is exactly what we observe in
                          markets (vol clusters).
* means_     (mu_k):      the mean feature vector emitted in state k. This is what
                          we sort on to attach economic labels to latent states.
* covars_    (Sigma_k):   the feature covariance within state k. A "crisis" state
                          has both a higher vol mean AND a wider covariance.

A note on lookahead (read this before using posteriors in a backtest)
---------------------------------------------------------------------
``predict_proba`` runs the forward-backward algorithm over the *entire* sequence
you pass it, so the posterior at an interior date t is *smoothed* — it uses
observations after t. That is fine, and even desirable, for **visualizing**
historical regimes and for reporting the **current** regime (the last row has no
future, so its smoothed posterior equals the online/filtered estimate). It is
NOT acceptable inside the walk-forward backtester, which must only ever see data
up to t-1. The backtester (Module 7 / 11) therefore re-fits or filters on a
growing window and asserts the no-lookahead invariant itself; it does not call
this convenience decoder over the full sample.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from backend.analytics.regimes.labels import REGIME_ORDER, Regime

logger = logging.getLogger(__name__)


def _softmax(log_weights: np.ndarray) -> np.ndarray:
    """Numerically-stable softmax: exp(x - max) / sum. Used to normalize a
    log-space alpha vector into a probability distribution."""
    shifted = log_weights - log_weights.max()
    w = np.exp(shifted)
    return w / w.sum()


# The HMM consumes the full z-scored feature set EXCEPT the duplicated sentiment
# proxy ``vix_level_z`` (identical to ``vix_z`` when VXV is unavailable). Feeding
# two perfectly-collinear columns would make the within-state covariance singular
# and destabilize EM, so we drop it here.
HMM_FEATURES = [
    "vol_20d_z",
    "vix_z",
    "momentum_20d_z",
    "yield_curve_z",
    "hy_spread_z",
    "spy_tlt_corr_z",
    "drawdown_63d_z",
]

# Required vs soft features (mirrors the baseline classifier's policy).
# The credit and equity-bond-correlation features depend on ETFs with late
# inceptions (HYG: 2007, TLT: 2002) and a doubled rolling-window warmup, so they
# are simply unavailable during the 2008 GFC. We impute those *soft* features
# with 0 (a neutral z-score) when missing — exactly as the baseline does — rather
# than dropping the row, which would silently delete the single most important
# crisis from both training and validation. The core stress features are always
# available (SPY back to 1993, VIX/curve from FRED) and carry the regime signal.
HMM_REQUIRED_FEATURES = ["vol_20d_z", "vix_z", "drawdown_63d_z"]
HMM_SOFT_FEATURES = [f for f in HMM_FEATURES if f not in HMM_REQUIRED_FEATURES]

# The feature we sort latent states on to assign economic labels. Realized vol is
# the single most regime-discriminating dimension, so ordering states by their
# vol mean gives a stable, interpretable label mapping regardless of EM's
# arbitrary internal state numbering.
LABEL_FEATURE = "vol_20d_z"

# Default boundary between the training window and the out-of-sample period.
# The spec asks for train=2000-2018, validate=2019-present. (Note: TLT and HYG
# only began trading in 2002 and 2007 respectively, so the SPY/TLT-correlation
# and credit features cannot exist before then; in practice training starts at
# the first fully-populated feature date. We surface this honestly rather than
# fabricating pre-inception history.)
DEFAULT_TRAIN_END = pd.Timestamp("2018-12-31")


@dataclass
class HMMFitSummary:
    """Human-readable description of a fitted HMM, for the methodology page."""

    log_likelihood: float
    n_train_obs: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    # transition matrix in canonical Regime order (risk_on, elevated, crisis)
    transition_matrix: pd.DataFrame
    # emission means per feature per regime (Regime-labeled rows)
    emission_means: pd.DataFrame
    # implied long-run (stationary) regime distribution
    stationary_distribution: dict[str, float]
    # per-regime average self-persistence and expected duration in trading days
    expected_durations: dict[str, float]


@dataclass
class HMMDecodeResult:
    """Output of decoding a feature matrix through a fitted HMM."""

    viterbi: pd.Series  # hard regime label per date (Regime values)
    # soft P(regime | obs); columns in Regime order, each row sums to 1
    posteriors: pd.DataFrame
    log_likelihood: float


class HMMRegimeModel:
    """Gaussian HMM with vol-ordered, economically-labeled latent states.

    Usage
    -----
        model = HMMRegimeModel().fit(features)        # fits on rows <= train_end
        result = model.decode(features)               # Viterbi + posteriors for all rows
        summary = model.summary()                     # transition matrix, means, etc.

    Determinism
    -----------
    EM (Baum-Welch) only finds a *local* optimum and is sensitive to its random
    initialization. We fit ``n_restarts`` times from different seeds and keep the
    run with the highest training log-likelihood. Combined with the deterministic
    vol-ordering of labels, this makes the regime assignments reproducible.
    """

    def __init__(
        self,
        n_components: int = 3,
        covariance_type: str = "full",
        n_restarts: int = 8,
        n_iter: int = 300,
        random_state: int = 42,
        train_end: pd.Timestamp = DEFAULT_TRAIN_END,
    ) -> None:
        if n_components != 3:
            # The whole labeling scheme (risk_on / elevated / crisis) assumes 3.
            raise ValueError("HMMRegimeModel is hard-wired for 3 regimes")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_restarts = n_restarts
        self.n_iter = n_iter
        self.random_state = random_state
        self.train_end = train_end

        self.model: GaussianHMM | None = None
        # maps raw hmmlearn state index -> Regime; built after fit by vol ordering
        self._state_to_regime: dict[int, Regime] = {}
        self._train_index: pd.DatetimeIndex | None = None
        self._train_loglik: float = float("nan")

    # --- preprocessing ------------------------------------------------------

    @staticmethod
    def _prepare(features: pd.DataFrame) -> pd.DataFrame:
        """Select HMM features, impute soft ones with 0, drop rows missing a
        required feature.

        A Gaussian emission is undefined on a missing dimension, so we cannot
        feed NaN to the model. Imputing the inception-limited soft features with
        a neutral z-score keeps early-history rows (notably 2008) usable while
        the always-available core features carry the actual stress signal.
        """
        f = features[HMM_FEATURES].copy()
        f[HMM_SOFT_FEATURES] = f[HMM_SOFT_FEATURES].fillna(0.0)
        return f.dropna(subset=HMM_REQUIRED_FEATURES)

    # --- fitting ------------------------------------------------------------

    def fit(self, features: pd.DataFrame) -> HMMRegimeModel:
        """Fit on the training window (rows with index <= train_end).

        Soft features are imputed (see ``_prepare``); rows still missing a core
        feature after imputation are dropped.
        """
        prepared = self._prepare(features)
        train = prepared.loc[prepared.index <= self.train_end]
        if len(train) < 250:
            raise RuntimeError(
                f"Too few complete training rows for HMM: {len(train)} (need >= 250)"
            )
        x = train.values
        self._train_index = train.index

        best_model: GaussianHMM | None = None
        best_score = -np.inf
        for restart in range(self.n_restarts):
            model = GaussianHMM(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=1e-4,
                random_state=self.random_state + restart,
                # init_params="stmc": initialize Startprob, Transmat, Means, Covars.
                # hmmlearn seeds the means with k-means, which is why varying the
                # seed across restarts explores different EM basins.
                init_params="stmc",
            )
            try:
                model.fit(x)
                score = model.score(x)
            except Exception as exc:  # numerical failure on a bad init
                logger.warning("HMM restart %d failed: %s", restart, exc)
                continue
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_model = model

        if best_model is None:
            raise RuntimeError("All HMM restarts failed to converge")

        self.model = best_model
        self._train_loglik = float(best_score)
        self._state_to_regime = self._label_states_by_vol(best_model)
        logger.info(
            "HMM fitted: train_obs=%d loglik=%.1f labels=%s",
            len(train),
            best_score,
            {int(k): v.value for k, v in self._state_to_regime.items()},
        )
        return self

    def _label_states_by_vol(self, model: GaussianHMM) -> dict[int, Regime]:
        """Attach economic labels by sorting latent states on their vol mean.

        lowest vol mean -> risk_on, middle -> elevated, highest -> crisis.
        EM numbers its states arbitrarily; this is what makes the mapping stable
        and interpretable across refits.
        """
        vol_col = HMM_FEATURES.index(LABEL_FEATURE)
        vol_means = model.means_[:, vol_col]
        order = np.argsort(vol_means)  # ascending: [lowest, mid, highest] state ids
        return {
            int(order[0]): Regime.RISK_ON,
            int(order[1]): Regime.ELEVATED,
            int(order[2]): Regime.CRISIS,
        }

    # --- decoding -----------------------------------------------------------

    def decode(self, features: pd.DataFrame) -> HMMDecodeResult:
        """Viterbi hard labels + forward-backward soft posteriors for all rows.

        See the module docstring's lookahead note: posteriors here are *smoothed*
        over the whole input, suitable for display and current-regime reporting,
        not for walk-forward backtesting.
        """
        model = self._fitted()
        usable = self._prepare(features)
        x = usable.values

        # Viterbi: dynamic program returning the globally most-likely STATE PATH
        # (not the pointwise-most-likely states). Returns raw state indices.
        raw_states = model.predict(x)
        # Forward-backward: posterior marginals gamma_t(k) = P(state_t=k | x_{1:T}).
        raw_post = model.predict_proba(x)
        loglik = float(model.score(x))

        viterbi = pd.Series(
            [self._state_to_regime[int(s)].value for s in raw_states],
            index=usable.index,
            name="regime_hmm",
            dtype=object,
        ).reindex(features.index)

        # Re-order posterior columns from raw state id -> canonical Regime order.
        post = pd.DataFrame(raw_post, index=usable.index)
        post.columns = [self._state_to_regime[c].value for c in post.columns]
        post = post.reindex(columns=[r.value for r in REGIME_ORDER]).reindex(features.index)

        return HMMDecodeResult(viterbi=viterbi, posteriors=post, log_likelihood=loglik)

    def filtered_posteriors(self, features: pd.DataFrame) -> pd.DataFrame:
        """Online (no-lookahead) filtered posteriors  P(state_t | obs_{1..t}).

        ``decode`` returns *smoothed* posteriors from the full forward-backward
        recursion, which peek at observations after t. This method runs ONLY the
        forward pass, so the posterior at date t depends solely on observations
        up to and including t — exactly what an analyst would have known in real
        time. The walk-forward backtester consumes THIS, never ``decode``.

        Forward filtering with per-step normalization (the standard scaled
        recursion):
            alpha_1(k)  proportional to  pi_k * B_k(x_1)
            alpha_t(k)  proportional to  [ sum_j alpha_{t-1}(j) A_{jk} ] * B_k(x_t)
        where B_k is the Gaussian emission density of state k and we renormalize
        alpha_t to sum to 1 each step (that normalized vector IS the filtered
        posterior).
        """
        model = self._fitted()
        usable = self._prepare(features)
        log_b = self._log_emission(usable.values)  # (T, K) emission log-densities
        a_mat = model.transmat_
        pi = model.startprob_
        n_obs, n_states = log_b.shape
        filt = np.zeros((n_obs, n_states))

        # t = 0: combine prior with first emission, in log-space for stability.
        log_alpha = np.log(pi + 1e-300) + log_b[0]
        filt[0] = _softmax(log_alpha)
        for t in range(1, n_obs):
            predicted = filt[t - 1] @ a_mat  # P(state_t | obs_{1..t-1})
            log_alpha = np.log(predicted + 1e-300) + log_b[t]
            filt[t] = _softmax(log_alpha)

        df = pd.DataFrame(filt, index=usable.index)
        df.columns = [self._state_to_regime[c].value for c in df.columns]
        return df.reindex(columns=[r.value for r in REGIME_ORDER]).reindex(features.index)

    def _log_emission(self, x: np.ndarray) -> np.ndarray:
        """Per-state Gaussian emission log-density, shape (n_obs, n_states)."""
        from scipy.stats import multivariate_normal

        model = self._fitted()
        covars = model.covars_  # full covariance: (n_states, n_feat, n_feat)
        out = np.empty((x.shape[0], self.n_components))
        for k in range(self.n_components):
            out[:, k] = multivariate_normal(
                mean=model.means_[k], cov=covars[k], allow_singular=True
            ).logpdf(x)
        return out

    # --- introspection ------------------------------------------------------

    def summary(self) -> HMMFitSummary:
        """Build the methodology-page description of the fitted model."""
        model = self._fitted()
        regimes = [r.value for r in REGIME_ORDER]
        # raw_index[r] = the hmmlearn state id that we labeled as Regime r
        raw_index = {self._state_to_regime[s]: s for s in self._state_to_regime}

        # Transition matrix A re-indexed into canonical Regime order so that
        # A.loc["risk_on", "crisis"] reads as P(risk_on today -> crisis tomorrow).
        a = model.transmat_
        trans = pd.DataFrame(
            [[a[raw_index[Regime(i)], raw_index[Regime(j)]] for j in regimes] for i in regimes],
            index=regimes,
            columns=regimes,
        )

        means = pd.DataFrame(
            [model.means_[raw_index[Regime(r)]] for r in regimes],
            index=regimes,
            columns=HMM_FEATURES,
        )

        stationary = self._stationary_distribution(trans.values)
        stationary_d = {regimes[i]: float(stationary[i]) for i in range(3)}

        # Expected duration of a regime = 1 / (1 - self-transition prob). A 0.95
        # diagonal implies an expected run of 20 trading days.
        durations = {
            r: float(1.0 / (1.0 - trans.loc[r, r])) if trans.loc[r, r] < 1.0 else float("inf")
            for r in regimes
        }

        return HMMFitSummary(
            log_likelihood=self._train_loglik,
            n_train_obs=len(self._train_index) if self._train_index is not None else 0,
            train_start=self._train_index.min() if self._train_index is not None else pd.NaT,
            train_end=self._train_index.max() if self._train_index is not None else pd.NaT,
            transition_matrix=trans,
            emission_means=means,
            stationary_distribution=stationary_d,
            expected_durations=durations,
        )

    @staticmethod
    def _stationary_distribution(transmat: np.ndarray) -> np.ndarray:
        """Long-run regime frequencies = left eigenvector of A for eigenvalue 1.

        Solves pi A = pi, sum(pi) = 1. This is the fraction of time the chain
        spends in each regime in the limit, independent of the starting state.
        """
        eigvals, eigvecs = np.linalg.eig(transmat.T)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        vec = np.real(eigvecs[:, idx])
        vec = vec / vec.sum()
        return np.clip(vec, 0.0, None) / np.clip(vec, 0.0, None).sum()

    def _fitted(self) -> GaussianHMM:
        """Return the fitted model, or raise if ``fit`` has not run yet.

        Returning the narrowed (non-None) model lets both the type checker and
        the reader rely on it being present in the decoding methods.
        """
        if self.model is None:
            raise RuntimeError("HMMRegimeModel.fit() must be called before use")
        return self.model

    @property
    def train_index(self) -> pd.DatetimeIndex:
        """The training window's DatetimeIndex (raises if not yet fitted).

        Public accessor for the backtester's no-lookahead assertion, so callers
        do not reach into the private ``_train_index`` attribute."""
        if self._train_index is None:
            raise RuntimeError("HMMRegimeModel.fit() must be called before use")
        return self._train_index
