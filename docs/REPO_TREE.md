# Repository structure

```
regime-engine/
├── README.md                      Problem, architecture (Mermaid), setup, limitations
├── docker-compose.yml             postgres + backend + frontend
├── .env.example                   All config via env; no hardcoded credentials
│
├── backend/
│   ├── pyproject.toml             Deps, pytest + ruff config
│   ├── alembic/                   Migrations (initial portfolios/holdings schema)
│   ├── scripts/
│   │   └── seed_demo.py           Warm caches + pre-compute demo snapshot
│   ├── backend/
│   │   ├── main.py                FastAPI app factory, request-id middleware
│   │   ├── config.py              Pydantic settings (provider, keys, DB, cache)
│   │   ├── db.py                  SQLAlchemy engine/session
│   │   ├── logging_config.py      Structured JSON logging (request_id/portfolio_id)
│   │   ├── api/routes.py          All endpoints + Pydantic request/response models
│   │   ├── models/                SQLAlchemy Portfolio/Holding (production persistence)
│   │   ├── services/
│   │   │   ├── analytics_engine.py    Cached features + HMM + baselines + covariance
│   │   │   ├── portfolio_service.py   CRUD + analytics + risk + optimize + alerts
│   │   │   └── backtest_service.py    Cached walk-forward backtest
│   │   └── analytics/
│   │       ├── data_providers/    DataProvider iface + yfinance/Polygon/Alpaca,
│   │       │                      parquet cache, FRED macro, returns, ETF proxies
│   │       ├── features/pipeline.py   8 z-scored, no-lookahead features
│   │       ├── regimes/
│   │       │   ├── baseline.py         Threshold + k-means classifiers
│   │       │   ├── hmm.py              Gaussian HMM: Viterbi, smoothed + filtered posteriors
│   │       │   ├── labels.py           Regime enum (risk_on/elevated/crisis)
│   │       │   ├── validation.py       Baseline gate report (2008/2020/2022/2018)
│   │       │   └── hmm_validation.py   HMM gate report
│   │       ├── risk/
│   │       │   ├── covariance.py       Ledoit-Wolf + posterior blending
│   │       │   ├── var_cvar.py         Historical + parametric VaR/CVaR
│   │       │   ├── drawdown.py         Drawdown series, episodes, recovery
│   │       │   └── concentration.py    HHI, effective-N, top-N
│   │       ├── allocation/
│   │       │   ├── optimizer.py        cvxpy min-variance + min-CVaR (RU)
│   │       │   └── rebalancing.py      Triggers + explainable rationale engine
│   │       ├── backtest/backtester.py  Walk-forward, no-lookahead assertion
│   │       └── portfolio/             Loader, analytics, Fama-French, presets
│   └── tests/                     pytest: features, returns, cache, baseline, hmm,
│                                  covariance, optimizer, rebalancing, risk,
│                                  backtester (no-lookahead), portfolio, api
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx               1. Market regime overview (home)
│   │   ├── explorer/              2. Regime explorer (baseline vs HMM, similar periods)
│   │   ├── portfolio/             3. Portfolio dashboard (vol, FF, corr heatmaps)
│   │   ├── risk/                  4. Risk analytics (VaR/CVaR, drawdown, concentration)
│   │   ├── rebalance/             5. Rebalancing recommendations + scenarios + alerts
│   │   ├── backtest/              6. Backtest comparison (3 strategies, honest notes)
│   │   └── methodology/           7. Methodology + limitations
│   ├── components/                Nav, RegimeOverview, RegimeRibbon, CorrHeatmap, ui.tsx
│   └── lib/                       api client, types, glossary (tooltips), formatters, useApi
│
└── docs/
    ├── DEMO.md                    3–5 minute walkthrough script
    ├── REPO_TREE.md               This file
    └── sample_portfolio.csv       Example CSV upload
```
