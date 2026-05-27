## Session protocol
- Always read this entire file before writing any code
- State which phase and module you are currently working on
- Do not proceed to the next phase without explicit confirmation
- If a validation step fails (regime classifier, lookahead assertion), stop and report it

---

You are a senior staff engineer and quantitative researcher. Build a polished, production-quality portfolio project called:

Regime-Aware Risk and Allocation Platform

## Goal
A full-stack application that detects the current market regime using real market and macro data, evaluates portfolio risk conditional on that regime, and generates explainable rebalancing recommendations. The product should be useful for someone managing a personal or model portfolio and should showcase strong engineering and quantitative thinking.

## Recruiting context
This is a flagship recruiting project for a CS student targeting new-grad quant research, SWE, and consulting roles. The code will be shown in interviews. Optimize for polished demoability, clear architecture, and interview-friendly explanations. Avoid overclaiming predictive power — every method must be explainable from first principles and compared honestly against simpler baselines. The quant methods must be correct and defensible, not just impressive-sounding.

## Core user questions this answers
1. What market regime are we in right now, and why?
2. How does my portfolio risk change under this regime?
3. How should I rebalance to reduce downside and concentration risk given current conditions?

## Non-negotiable constraints
- All data must be real — no synthetic generation
- Build baseline first, advanced model second, compare them honestly
- No lookahead bias anywhere in the backtester — enforce with assertions
- Every quant method needs a docstring explaining the math
- Interpretability is more important than theoretical elegance
- Avoid toy notebooks as the main product; build a working end-to-end application
- Do not overclaim predictive power anywhere in the UI or docs

---

## Tech stack

Backend: FastAPI (Python)
Frontend: Next.js + TypeScript + Tailwind CSS
Charts: Recharts
Quant / analytics: pandas, numpy, scipy, scikit-learn, hmmlearn, statsmodels, cvxpy
Database: PostgreSQL
Deployment: Docker + docker-compose
Testing: pytest (backend analytics and feature generation), Playwright (key frontend flows)

Data sources:
- Primary: Polygon.io or Alpaca for equity/ETF price data
- Macro: FRED API
- Dev fallback: yfinance — behind a DataProvider abstraction layer, swappable via config
- Key instruments: SPY, QQQ, IWM, TLT, GLD, HYG, XLF, XLK, XLE + FRED series below
- All credentials via environment variables; include .env.example

---

## Architecture

backend/
  api/            ← FastAPI routes + Pydantic schemas
  services/       ← orchestration logic
  models/         ← database models (SQLAlchemy)
  analytics/
    data_providers/   ← DataProvider interface + implementations
    features/         ← feature engineering pipeline
    regimes/          ← baseline classifier + HMM
    risk/             ← VaR, CVaR, drawdown, covariance
    allocation/       ← optimizer + rebalancing engine
    backtest/         ← walk-forward backtester
frontend/
  app/            ← Next.js pages
  components/     ← reusable UI components
  lib/            ← API client, types, utils
infra/
docs/

---

## Module 1: Data layer (build this first)

DataProvider interface with concrete implementations for Polygon, Alpaca, and yfinance.
Switch provider via MARKET_DATA_PROVIDER env variable.

HistoricalDataFetcher:
- Fetches daily OHLCV for any ticker
- Caches as local parquet keyed by (ticker, date_range)
- Cache miss: fetch and store; cache hit: return immediately
- Ticker not found: log warning, skip gracefully, surface to caller

MacroDataFetcher (FRED):
- DGS10: 10Y Treasury yield
- DGS2: 2Y Treasury yield
- T10Y2Y: 10Y-2Y spread (yield curve slope)
- VIXCLS: VIX level
- BAMLH0A0HYM2: HY credit spread
- DTWEXBGS: USD index

ReturnsCalculator:
- Log returns and simple returns
- Rolling realized volatility (annualized), configurable window
- Rolling correlation matrix
- All computations fully vectorized — no Python loops over time series

---

## Module 2: Feature engineering pipeline

Extract these features daily from real data. All features must be normalized to z-scores using a rolling 252-day window with no lookahead. Stack into a feature matrix for regime model input.

Features:
- SPY 20-day realized volatility (annualized)
- VIX level (FRED: VIXCLS)
- SPY 20-day return momentum (price / 20-day SMA - 1)
- 10Y-2Y yield spread (FRED: T10Y2Y)
- HY credit spread (FRED: BAMLH0A0HYM2)
- Rolling 20-day SPY/TLT correlation (equity-bond relationship flips in crisis)
- VIX/VXV ratio as sentiment proxy (if VXV available; else use VIX z-score alone)
- SPY 63-day max drawdown

Each feature function must have a docstring explaining:
- what the feature measures economically
- why it helps identify a market regime

---

## Module 3: Regime detection — build baseline first, HMM second

### 3a. Baseline regime classifier (build and validate this first)
A rules-based or clustering classifier using the feature matrix from module 2.

Option A — threshold rules:
  - Vol z-score > 1.5 AND drawdown < -5% → crisis
  - Vol z-score > 0.5 OR credit spread z-score > 1.0 → elevated / defensive
  - Otherwise → risk-on
Option B — K-means clustering (k=3) on normalized features, then label clusters by centroid characteristics

Implement both options. Let the user toggle between them in the UI.
Validate: the crisis regime must capture 2008, March 2020, and late 2022. Print a validation report.

### 3b. Advanced model: Hidden Markov Model
Use hmmlearn GaussianHMM with n_components=3.
Training window: 2000–2018. Validation: 2019–present.

Implementation requirements — read carefully:
- Use Viterbi decoding for the most likely regime sequence
- Also compute posterior probabilities (soft assignments) via the forward-backward algorithm
- Use posterior probabilities for smooth covariance blending — do not hard-switch on regimes
- After fitting, label the three latent states by their emission means:
    lowest vol mean → "risk-on / trending"
    mid vol mean → "elevated / transitional"
    highest vol mean → "crisis / risk-off"
- Include detailed comments explaining what each HMM parameter represents:
    transition matrix A[i,j]: probability of moving from state i to state j
    emission means and covariances: the feature distribution in each state
    Viterbi: the globally most likely state sequence given observations
    forward-backward: posterior marginals P(state_t | all observations)
  This code will appear on screen during quant interviews. Make it interview-readable.

Validation requirement:
Before proceeding to modules 4+, print a regime assignment table showing:
- What regime the model assigns to: Sep–Nov 2008, Feb–Mar 2020, Jan–Dec 2022, and Oct–Dec 2018
- If any of these periods are not classified as elevated or crisis, note it explicitly and explain why
Do not proceed past module 3 until the HMM validation passes.

### 3c. Model comparison
The UI must show both models' current regime assignment and historical assignments side by side.
The methodology page must explain:
- why you built the baseline first
- where HMM improves on the baseline and where it doesn't
- what HMM cannot do (non-stationarity, regime labeling ambiguity, overfitting risk)
Honest comparison is required. Do not assume the more complex model wins.

---

## Module 4: Regime-conditional covariance estimation

For each of the three regimes, compute a separate covariance matrix:
- Filter the return history to days classified as each regime (use hard Viterbi assignments for this)
- Apply Ledoit-Wolf shrinkage (sklearn.covariance.LedoitWolf) to produce a well-conditioned estimate
- Document in comments: what Ledoit-Wolf does, why plain sample covariance is unreliable with few observations

Dynamic covariance:
At any point in time, blend regime covariances using current posterior probabilities:
  effective_cov = sum(posterior[i] * regime_cov[i] for i in range(3))
This produces a smooth, continuously updating covariance estimate.

Also compute regime-conditional correlation matrices for UI visualization.

Show in the UI: unconditional covariance vs current regime-conditioned covariance, side by side.
Highlight cells where correlation differs by more than 0.25 between regimes.

---

## Module 5: Portfolio engine

PortfolioLoader:
- Accepts JSON { "AAPL": { "quantity": 100, "cost_basis": 145.00 }, ... } or CSV upload
- Normalizes weights, tags sector and asset class via yfinance .info or static lookup
- Validates all tickers against the data provider before accepting

PortfolioAnalytics:
- Current market value, per-holding weights, sector weights
- Portfolio-level daily return history
- Factor decomposition: OLS regression of portfolio returns on Fama-French 3 factors
  → outputs market beta, SMB exposure, HML exposure, t-stats, R-squared
  → download Fama-French data from Ken French data library
- Regime-conditioned expected vol: portfolio vol using the current blended covariance from module 4
  vs unconditional vol using full-history covariance — show both

Preset portfolios (seed data):
- Concentrated tech: AAPL 40%, NVDA 25%, MSFT 20%, AMZN 15%
- Classic 60/40: SPY 60%, BND 40%
- Growth diversified: QQQ 20%, VTI 15%, IEMG 15%, VNQ 15%, GLD 10%, TLT 10%, HYG 15%
- Defensive: VYD 30%, XLU 20%, XLP 20%, TLT 15%, GLD 15%

---

## Module 6: Rebalancing trigger engine and optimizer

### Rebalancing triggers — check these conditions continuously:
- Regime transition: regime posterior shifts by more than 0.3 in any state → flag
- Weight drift: any holding drifts more than 5% from target → flag
- CVaR breach: portfolio CVaR (95%) exceeds user-defined threshold → flag
- Correlation cluster: rolling correlation between two holdings exceeds 0.85 → flag (concentration risk)
Log all triggered events with timestamp, current regime, and which condition fired.

### Optimizer
Implement using cvxpy:

Objective options (user-selectable):
  A. Minimize portfolio variance: min w^T Σ w
  B. Minimize CVaR (95%): minimize expected loss in worst 5% of scenarios

Constraints:
  - weights sum to 1
  - long-only (no shorting)
  - max 30% in any single asset
  - max 50% in any single sector
  - user-configurable min cash / defensive allocation (default 0%)
  - user risk preference: conservative / balanced / aggressive
    → adjusts the target return constraint or risk budget accordingly

Run the optimizer under three scenarios and show all three in the UI:
  1. Pure regime 1 (risk-on): what optimal allocation looks like if we were certain it's risk-on
  2. Pure regime 3 (crisis): what optimal allocation looks like in crisis
  3. Blended: using current posterior probabilities to weight the regime covariances

Each recommendation must state why the allocation changed. Examples:
  - "Reduced NVDA from 25% to 14% because tech concentration contributes 58% of crisis CVaR"
  - "Increased TLT from 0% to 12% because equity-bond correlation is negative in current regime"
  - "Added GLD as a 10% position because current regime shows elevated credit stress (HY spread z-score: 1.8)"
Interpretability is mandatory. Do not just output weights — explain each change.

---

## Module 7: Walk-forward backtester

Compare three strategies over the full out-of-sample period (2019–present) using real daily returns:
  - Static 60/40: SPY 60%, BND 40%, rebalance quarterly
  - Regime-aware: blend between aggressive (regime 1) and defensive (regime 3) allocations
    using posterior probabilities, rebalance when triggered by module 6 conditions
  - Equal weight: equal weight across all portfolio assets, rebalance monthly

Walk-forward requirement (non-negotiable):
  At each point in time t, the regime model may only use data available up to t-1.
  The HMM must be retrained or incrementally updated using only historical data.
  Add an assertion at the start of each backtest step: assert all training data indices < t
  Lookahead bias is the first thing a quant interviewer will ask about.

Performance metrics:
  - Cumulative return
  - Annualized return and volatility
  - Sharpe ratio (use 3-month T-bill from FRED as risk-free rate)
  - Maximum drawdown and recovery time
  - Calmar ratio
  - Turnover (annualized)
  - Regime-conditional Sharpe: how did each strategy perform specifically during crisis regime periods?

Backtest results page must also show:
  - Periods where regime-aware logic helped (with explanation)
  - Periods where regime-aware logic hurt (with explanation)
  - Explicit note on transaction cost simplification

---

## API design (FastAPI)

POST   /portfolios                      — create portfolio
GET    /portfolios/{id}                 — load portfolio with analytics
POST   /portfolios/{id}/holdings        — add / update holdings

GET    /regime/current                  — current regime label + posterior probabilities
GET    /regime/history                  — full regime time series (baseline + HMM)
GET    /regime/similar-periods          — 3 most similar historical windows to current regime

POST   /optimize                        — { portfolio_id, objective, risk_preference } → weights + rationale
GET    /portfolios/{id}/rebalancing-alerts  — triggered conditions with timestamps
GET    /portfolios/{id}/risk            — risk snapshot: VaR, CVaR, vol (conditional + unconditional), drawdown
GET    /portfolios/{id}/backtest        — backtest results for all three strategies
GET    /covariance/{regime}             — regime-conditional correlation matrix

GET    /health                          — service status + data source freshness
GET    /data-status                     — last fetch timestamp per source

All endpoints use typed Pydantic request/response models. No untyped dicts in API contracts.

---

## Frontend pages (Next.js)

Every page: loading skeleton, error state with retry, tooltip on every metric explaining what it means and how it is calculated.

1. Market regime overview (home page)
   - Current regime card: large label (risk-on / elevated / crisis) with color coding
   - Confidence bar: posterior probability for each of the three states
   - Key drivers: top 3 features that most influenced the current regime assignment
   - Regime history chart: stacked area of posteriors over trailing 252 trading days
   - Transition matrix heatmap: HMM A matrix (probability of moving between states)
   - Current warnings: CVaR breach, correlation spike, yield curve inversion, credit stress

2. Regime explorer
   - Side-by-side comparison: baseline classifier vs HMM assignments on the same timeline
   - Methodology toggle: explain what each model is doing and where they disagree
   - Historical regime periods table: start/end dates, duration, SPY return during period
   - Similar historical periods: 3 windows most similar to current regime (cosine similarity on feature vector)

3. Portfolio dashboard
   - Holdings table: weight, sector, beta, regime-conditional vol contribution
   - Unconditional vs regime-conditioned vol: side-by-side metric cards
   - Regime-conditional correlation heatmaps: one per regime, highlight shifts > 0.25
   - Fama-French factor exposures: bar chart with beta, SMB, HML and t-stats

4. Risk analytics
   - Rolling vol chart (21-day and 63-day)
   - VaR and CVaR over time: unconditional vs regime-conditioned
   - Drawdown chart
   - Concentration metrics: HHI gauge, top-N weight bar chart

5. Rebalancing recommendations
   - Current allocation vs recommended allocation: side-by-side bar chart
   - Per-recommendation cards: instrument, direction, magnitude, rationale
   - Triggered alert log with timestamps
   - Regime scenario comparison: optimal weights under pure regime 1 vs 3 vs blended

6. Backtest comparison
   - Cumulative return chart: all three strategies on one chart
   - Underwater equity curve: drawdown chart
   - Metrics table: all performance metrics side by side
   - Regime-conditional performance: Sharpe per regime per strategy
   - Regime overlay: color bands showing which regime was active during each backtest period

7. Methodology page
   - Data sources and feature descriptions
   - Baseline classifier: method, threshold logic, pros and cons
   - HMM: what it is, what each parameter means, why it was chosen second not first
   - Limitations: non-stationarity, regime labeling ambiguity, lookahead risk, overfitting
   - Evaluation approach and honest comparison

---

## Engineering quality

- DataProvider interface with Polygon, Alpaca, yfinance implementations — switch via env var
- FeaturePipeline: deterministic, tested, no side effects
- All analytics functions: docstrings with formula and economic interpretation, pytest unit tests
- API: typed Pydantic models for all request/response shapes
- Structured JSON logging with request_id and portfolio_id
- Health endpoint: service status, DB connectivity, data source freshness
- Error handling: missing ticker → warn and skip; API timeout → retry with exponential backoff (max 3); stale cache → surface warning in UI
- No hardcoded credentials

---

## Documentation

README must include:
- Problem statement and motivation
- Architecture diagram (Mermaid)
- Setup instructions
- Feature descriptions
- Model overview: baseline → HMM → comparison
- Evaluation approach
- Tradeoffs and limitations
- Future work

Include a section titled exactly: "How to explain this project in interviews"
  - SWE version: provider abstraction, feature pipeline, API design, walk-forward backtest enforcement
  - Quant version: Ledoit-Wolf shrinkage, posterior blending, Viterbi vs forward-backward, walk-forward lookahead assertion, Fama-French decomposition
  - Consulting version: the three core user questions, regime-conditioned risk framing, recommendation rationale engine, methodology page

---

## Deliverables

- Complete codebase
- .env.example
- SQL schema + Alembic migrations
- Sample CSV portfolio upload file
- pytest test suite: feature engineering, analytics, no-lookahead assertion
- Seeded demo data: four preset portfolios with pre-run backtest and risk results
- README with Mermaid architecture diagram
- Demo script: 3–5 minute walkthrough narrative
- Resume bullets (3 each for SWE, quant, consulting)
- Repo tree at end

---

## Build sequence (phase-gated — do not skip ahead)

Phase 1 — foundation:
1. Scaffold repo, docker-compose, .env.example, Alembic migrations, folder structure
2. Data provider interface + yfinance implementation + parquet caching
3. Feature engineering pipeline with unit tests
4. Baseline regime classifier (threshold rules + k-means) with validation report
5. Portfolio ingestion + Fama-French factor decomposition
6. Core dashboard frontend: regime card, portfolio summary

Phase 2 — quant core:
7. HMM implementation with validation report (must pass before continuing)
8. Regime-conditional covariance (Ledoit-Wolf + posterior blending)
9. cvxpy optimizer (min-var first, then CVaR)
10. Rebalancing trigger engine
11. Walk-forward backtester with lookahead assertions
12. Risk analytics: VaR, CVaR, drawdown, concentration

Phase 3 — product polish:
13. FastAPI endpoints + Pydantic models
14. Remaining frontend pages
15. Methodology page
16. Explainability tooltips throughout UI
17. Tests, README, demo script, resume bullets

Do not proceed to phase 2 until the baseline regime classifier correctly identifies all four validation periods.
Do not proceed to phase 3 until the HMM validation report passes and walk-forward assertions are in place.
