# Regime-Aware Risk and Allocation Platform

[![CI](https://github.com/pablofabrega/regime-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/pablofabrega/regime-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Detect the current market regime from real market and macro data, evaluate
portfolio risk *conditional on that regime*, and generate explainable
rebalancing recommendations. A full-stack application — FastAPI analytics
backend, Next.js frontend — built to answer three questions for someone managing
a personal or model portfolio:

1. **What regime are we in right now, and why?**
2. **How does my portfolio's risk change under this regime?**
3. **How should I rebalance to reduce downside and concentration risk?**

It is deliberately honest about what regime detection can and cannot do — every
method is comparable to a simpler baseline, and the backtest reports where the
regime-aware logic *hurt* as well as where it helped.

---

## Architecture

```mermaid
flowchart TD
    subgraph Data["Data layer (real data only)"]
        DP[DataProvider\nyfinance / Polygon / Alpaca] --> CACHE[(parquet cache)]
        FRED[FRED macro\nVIX · curve · HY spread · T-bill] --> CACHE
        FF[Ken French\nFama-French factors] --> CACHE
    end

    subgraph Analytics["Analytics (pandas / numpy / sklearn / hmmlearn / cvxpy)"]
        CACHE --> FEAT[Feature pipeline\n8 z-scored features]
        FEAT --> BASE[Baseline classifier\nthresholds + k-means]
        FEAT --> HMM[Gaussian HMM\nViterbi + forward-backward]
        HMM --> COV[Regime covariance\nLedoit-Wolf + posterior blend]
        COV --> OPT[cvxpy optimizer\nmin-var / min-CVaR]
        COV --> RISK[VaR · CVaR · drawdown · concentration]
        HMM --> BT[Walk-forward backtester\nno-lookahead assertion]
        OPT --> REB[Rebalancing triggers + rationale]
    end

    subgraph Services["Service layer (cached)"]
        ENG[AnalyticsEngine]
        PS[PortfolioService]
        BTS[BacktestService]
    end

    Analytics --> Services

    subgraph API["FastAPI (typed Pydantic)"]
        ROUTES[/regime · /optimize · /portfolios\n/risk · /backtest · /covariance/]
    end

    Services --> ROUTES
    ROUTES --> UI[Next.js + Recharts\n7 pages, tooltips everywhere]
```

---

## Screenshots

Captured end-to-end from the running app by the Playwright suite
([`frontend/e2e/pages.spec.ts`](frontend/e2e/pages.spec.ts)) against live market
data. The current regime is **crisis** on the capture date, which is why the
risk-off styling is prominent throughout.

**Market regime** — current label, per-state posteriors, the features driving the
call, the HMM transition matrix, and live warnings:

![Market regime overview](docs/screenshots/1-regime-overview.png)

**Risk analytics** — VaR/CVaR, unconditional vs regime-conditioned volatility,
how the same holdings get riskier as the regime deteriorates, drawdown, and
concentration:

![Risk analytics](docs/screenshots/4-risk-analytics.png)

**Backtest comparison** — static 60/40 vs equal-weight vs regime-aware,
walk-forward, with a regime overlay and an honest where-it-helped/where-it-hurt
readout:

![Backtest comparison](docs/screenshots/6-backtest.png)

The remaining pages — [regime explorer](docs/screenshots/2-regime-explorer.png),
[portfolio dashboard](docs/screenshots/3-portfolio-dashboard.png),
[rebalancing recommendations](docs/screenshots/5-rebalancing.png), and the
[methodology page](docs/screenshots/7-methodology.png) — are in
[`docs/screenshots/`](docs/screenshots).

---

## Quickstart

```bash
cp .env.example .env            # defaults work out of the box (yfinance + free FRED)

# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn backend.main:app --reload          # http://localhost:8000  (docs at /docs)

# Frontend (separate terminal)
cd frontend
npm install
npm run dev                                 # http://localhost:3000
```

Optional but recommended: set `FRED_API_KEY` in `.env` for the full high-yield
credit-spread history (the free FRED CSV endpoint truncates that one series, so
the app transparently falls back to an HYG/IEF proxy and says so in the UI).

To pre-warm the caches and pre-compute demo results for all four preset
portfolios (including the slow walk-forward backtest):

```bash
cd backend && python -m scripts.seed_demo      # writes demo_snapshot.json
```

Docker:

```bash
docker-compose up        # postgres + backend + frontend
```

---

## Data

All data is **real** — there is no synthetic generation anywhere in the product
surface. Sources, behind a swappable `DataProvider` (set `MARKET_DATA_PROVIDER`):

| Source | Series |
| --- | --- |
| yfinance / Polygon / Alpaca | Daily OHLCV for ETFs and equities (SPY, QQQ, TLT, GLD, HYG, BND, sector ETFs, single names) |
| FRED | VIXCLS, T10Y2Y, BAMLH0A0HYM2 (HY OAS), DGS3MO (risk-free rate) |
| Ken French data library | Fama-French 3 factors (daily) |

Fetches are cached as parquet keyed by `(provider, ticker)`. Macro fetches
degrade gracefully to the stale cache when FRED is unreachable, surfacing a
warning rather than failing.

## Features

Eight features, each z-scored on a rolling 252-day window with **no lookahead**
(`min_periods = 252`):

| Feature | What it measures |
| --- | --- |
| SPY 20-day realized vol | Recent equity turbulence (vol clusters) |
| VIX level | Forward-looking implied vol |
| SPY 20-day momentum | Trend strength |
| 10Y–2Y spread | Yield-curve slope / recession signal |
| HY credit spread | Credit stress (cracks before equities) |
| SPY/TLT correlation | Equity-bond relationship (flips in crises) |
| SPY 63-day drawdown | Depth of the recent decline |
| VIX sentiment z-score | Sentiment proxy |

## Models — baseline first, HMM second

- **Baseline** (built and validated first): interpretable threshold rules *and*
  k-means (k=3). Both pass the validation gate — they flag 2008, 2020, 2022, and
  Q4-2018 as crisis/elevated.
- **HMM**: a 3-state Gaussian HMM. Viterbi gives a hard label sequence; the
  forward-backward recursion gives posteriors. We use the **filtered** (online)
  posterior for live reads and the walk-forward backtest, and the smoothed
  posterior only to visualize history. Latent states are labeled by their
  volatility mean (risk-on / elevated / crisis).
- **Regime covariance**: per-regime Ledoit-Wolf shrinkage (the crisis sample is
  small), blended by the current posterior into a smooth, continuously-updating
  estimate.

## Evaluation & no-lookahead

The HMM trains on ~2005–2018 and is validated out-of-sample on 2019–present. The
walk-forward backtester re-fits the model quarterly using only data strictly
before each boundary, enforced by `assert train_index < t` — the run fails if
that is ever violated. Three strategies are compared (static 60/40, equal-weight,
regime-aware) with Sharpe (vs the 3M T-bill), Calmar, max drawdown, turnover, and
**regime-conditional** Sharpe.

Because a single out-of-sample path is one draw from a distribution, the backtest
also reports whether the Sharpe gap between regime-aware and 60/40 is
statistically real: a **Jobson-Korkie-Memmel** Sharpe-difference test (z, p) and a
**circular block-bootstrap** 95% confidence interval on each strategy's Sharpe.
It further deducts a linear turnover cost and reports the **break-even trading
cost**, so the reader sees how much of any edge survives friction.

## Tradeoffs and limitations (read this)

- **Regime detection ≠ profitable timing.** In our backtest the regime-aware
  strategy *underperformed* static 60/40 on a risk-adjusted basis. The HMM's
  "crisis" state is a high-*volatility* state that includes violent rebound days,
  so a naive "go defensive in crisis" rule sells bottoms and misses recoveries.
  We report this; we do not hide it.
- **Regime-labeling ambiguity** — unsupervised states need not form a clean
  low/med/high vol ladder.
- **Non-stationarity** — parameters fit on history need not describe the future.
- **Expected-return noise** — the optimizer's `mu` is a sample mean (noisy); the
  risk side is far more stable, which is why the product leans on risk framing.
- **Transaction costs** — headline returns are gross; the backtest additionally
  reports net-of-cost returns at an assumed 10 bps per unit turnover and the
  break-even cost, and market impact is still ignored.

## Future work

- Background data-refresh job (instead of on-request fetching) and DB-backed
  portfolio persistence (SQLAlchemy models + Alembic migration are already wired).
- Regime-switching with duration models / sticky priors to reduce whipsaw.
- Transaction-cost-aware backtest and net-of-cost frontier.
- Richer factor model (FF5 + momentum) and per-asset regime betas.

---

## Tech stack

FastAPI · pandas / numpy / scipy / scikit-learn · hmmlearn · statsmodels · cvxpy
· PostgreSQL + Alembic · Next.js + TypeScript + Tailwind + Recharts · Docker ·
pytest.

## Tests

```bash
cd backend && pytest -q                                   # analytics + API
python -m backend.analytics.regimes.validation            # baseline gate report
python -m backend.analytics.regimes.hmm_validation        # HMM gate report
python -m backend.analytics.backtest.backtester           # walk-forward backtest
```

The Python suite covers feature engineering, the no-lookahead invariant,
returns/risk math, the baseline and HMM classifiers, covariance
shrinkage/blending, the optimizer, the rebalancing engine, the backtest core, and
the API contract. The captured baseline and HMM gate reports — both pass on real
data — are saved under [`docs/validation/`](docs/validation).

**Frontend end-to-end (Playwright)** — drives the real app against a running
backend, asserting every page loads without an error state and the primary nav
routes across all seven pages. It also captures the screenshots above.

```bash
# Terminal 1: backend on :8000 (the e2e default; override with NEXT_PUBLIC_API_BASE_URL)
cd backend && uvicorn backend.main:app --port 8000

# Terminal 2: Playwright starts the frontend dev server itself
cd frontend && npm run test:e2e
```

Cold analytics requests (HMM fit, walk-forward backtest) are slow on first hit,
so the suite uses generous timeouts; running `scripts.seed_demo` first warms the
caches.

## Repo layout

See [`docs/REPO_TREE.md`](docs/REPO_TREE.md) for the annotated tree and
[`docs/DEMO.md`](docs/DEMO.md) for a 3–5 minute walkthrough script.
