# Regime-Aware Risk and Allocation Platform

Detect the current market regime from real market/macro data, evaluate portfolio risk conditional on that regime, and generate explainable rebalancing recommendations.

> Status: **Phase 1 — foundation.** Full README, architecture diagram, and "how to explain this in interviews" section land at Phase 3.

## Quickstart (dev)

```bash
cp .env.example .env
docker-compose up postgres -d

# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn backend.main:app --reload

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. Backend docs at http://localhost:8000/docs.

## Layout

```
backend/    FastAPI + analytics (data, features, regimes, risk, allocation, backtest)
frontend/   Next.js + TypeScript + Tailwind + Recharts
infra/      Dockerfiles and ops
docs/       Design notes and methodology
```

Detailed documentation will be filled in at Phase 3.
