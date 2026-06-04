# Demo walkthrough (3–5 minutes)

A suggested narrative for showing the platform end to end. Start both servers
(`uvicorn backend.main:app` and `npm run dev`) and open http://localhost:3000.

> Tip: run `python -m scripts.seed_demo` first so the feature/HMM bundle and the
> walk-forward backtest are already warm — otherwise the first regime read takes
> ~30s and the first backtest load takes a couple of minutes.

## 1. Market regime (home) — ~45s

> "The first question is *what regime are we in, and why*. The card shows the
> current regime with a confidence bar across three states. I can toggle between
> the **HMM** and the two **baselines** — I built the baselines first so the HMM
> has something honest to beat."

- Point to **key drivers** — the top features pushing today's assignment (e.g.
  VIX, credit spread, drawdown), each as a z-score.
- Scroll to the **regime history** stacked area (filtered posteriors, no
  lookahead) and the **transition matrix** — "the high diagonals mean regimes are
  persistent; volatility clusters."

## 2. Regime explorer — ~30s

> "Here the baseline and HMM are overlaid on the same timeline. They mostly agree
> — and where they disagree is informative. Below, the three historical windows
> most similar to today by cosine similarity, which right now are 2022 and 2018
> selloffs."

## 3. Portfolio dashboard — ~45s

> "Pick the **concentrated tech** portfolio. Its regime-conditioned volatility is
> meaningfully higher than the full-history figure — because we're in a stressed
> regime. The Fama-French panel confirms a high market beta and a tech tilt. The
> correlation heatmaps show the punchline of the whole project: cells that shift
> by more than 0.25 between regimes are highlighted — diversification that exists
> in calm markets evaporates in a crisis."

## 4. Risk analytics — ~30s

> "VaR and CVaR, conditional vs unconditional. The vol-by-regime bars show the
> same portfolio is far riskier in crisis. The HHI gauge flags concentration —
> this 4-name portfolio has an effective holding count well below four."

## 5. Rebalancing recommendations — ~60s

> "Now the actionable part. The optimizer runs under three scenarios — pure
> risk-on, pure crisis, and the blended current regime — and every recommended
> change comes with a reason: *'Reduced AAPL from 40% to 6%; added TLT and GLD
> because their correlation with the equity sleeve is negative in the current
> regime.'* That rationale engine is the difference between a number and a
> decision."

- Show the **triggered alert log** — e.g. a CVaR-breach flag with its timestamp.

## 6. Backtest comparison — ~45s (the honest part)

> "Finally, did any of this actually help? Three strategies, walk-forward, with a
> hard no-lookahead assertion. And the honest answer is: the regime-aware
> strategy *underperformed* static 60/40. The notes explain why — the HMM's
> crisis state is a high-*volatility* state that includes violent rebound days,
> so a naive defensive rule sells the bottom. I'd rather show that than overclaim.
> The methodology page lays out every limitation."

## Closing line

> "So the platform answers all three questions — what regime, what it does to my
> risk, and how to rebalance — with an explanation at every step and an honest
> account of where the model falls short."
