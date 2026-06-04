import { PageHeader, Card, CardTitle } from "@/components/ui";

export const metadata = { title: "Methodology — Regime Engine" };

function P({ children }: { children: React.ReactNode }) {
  return <p className="mt-2 text-sm leading-relaxed text-neutral-300">{children}</p>;
}
function LI({ children }: { children: React.ReactNode }) {
  return <li className="text-sm leading-relaxed text-neutral-300">{children}</li>;
}

export default function MethodologyPage() {
  return (
    <main className="space-y-6">
      <PageHeader
        title="Methodology"
        subtitle="How the regime models work, how they are evaluated, and — honestly — what they cannot do."
      />

      <Card>
        <CardTitle>Data sources</CardTitle>
        <P>
          All data is real. Daily OHLCV for ETFs and equities comes through a swappable{" "}
          <code className="text-neutral-200">DataProvider</code> abstraction (yfinance for dev;
          Polygon/Alpaca implementations included), cached locally as parquet. Macro series come from
          FRED: VIX (VIXCLS), the 10Y–2Y curve (T10Y2Y), and the high-yield credit spread
          (BAMLH0A0HYM2). Fama-French factors come from the Ken French data library. When the free
          FRED endpoint truncates the HY spread, the pipeline substitutes a transparent ETF-based
          proxy (HYG/IEF) and surfaces that it is doing so.
        </P>
      </Card>

      <Card>
        <CardTitle>Features</CardTitle>
        <P>
          Eight features are computed daily and normalized to z-scores over a rolling 252-day window
          (with <code className="text-neutral-200">min_periods = 252</code> so early values are NaN
          rather than leaking future information): SPY 20-day realized volatility, VIX level, SPY
          20-day momentum, the 10Y–2Y yield-curve slope, the HY credit spread, the rolling SPY/TLT
          correlation, SPY 63-day drawdown, and a VIX sentiment z-score. Each is chosen because it
          carries a distinct economic signal about the risk environment.
        </P>
      </Card>

      <Card>
        <CardTitle>Baseline first, HMM second</CardTitle>
        <P>
          We built the baseline classifier <em>before</em> the HMM, on purpose: a complex model is
          only worth its risk if it beats a simple, transparent one. The baseline offers two
          interchangeable variants — hand-written threshold rules on the vol/drawdown/credit
          z-scores, and k-means (k=3) on the feature matrix with clusters labeled by their volatility
          centroid. Both are fully interpretable: every assignment traces to a specific number.
        </P>
        <P>
          Both baselines pass the validation gate — they classify the 2008 GFC, the 2020 COVID
          crash, the 2022 rates bear market, and Q4-2018 as crisis or elevated.
        </P>
      </Card>

      <Card>
        <CardTitle>The Hidden Markov Model</CardTitle>
        <P>
          The HMM treats the market as moving between three unobserved states, each emitting the
          daily feature vector from a multivariate Gaussian, with the state evolving as a first-order
          Markov chain. After fitting (Baum-Welch EM, multiple restarts for a stable optimum) we{" "}
          <em>label</em> the latent states by their volatility mean: lowest → risk-on, middle →
          elevated, highest → crisis. It exposes two distinct objects:
        </P>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          <LI>
            <strong>Viterbi decoding</strong> — the single most likely state sequence (a hard label
            per day), used to slice the return history for regime-conditional covariance.
          </LI>
          <LI>
            <strong>Forward-backward posteriors</strong> — soft P(state | observations). We use the{" "}
            <strong>filtered</strong> (online) posterior for live regime reads and the walk-forward
            backtest, and the smoothed posterior only for visualizing history.
          </LI>
        </ul>
        <P>
          Regime covariances are estimated per regime with Ledoit-Wolf shrinkage (the crisis sample
          is small, so the plain sample covariance would be unstable and near-singular), then blended
          by the current posterior — a smooth, continuously-updating risk estimate rather than a
          hard switch.
        </P>
      </Card>

      <Card>
        <CardTitle>Evaluation & no-lookahead</CardTitle>
        <P>
          The HMM trains on ~2005–2018 and is validated out-of-sample on 2019–present. The
          walk-forward backtester re-fits the model on a quarterly schedule using only data strictly
          before each boundary — enforced by an assertion that fails the run if any training index is
          ≥ the decision date. Regimes are read from the filtered posterior (no future data), and the
          regime estimate from t-1 sizes the portfolio for day t. Sharpe uses the 3-month T-bill as
          the risk-free rate.
        </P>
      </Card>

      <Card>
        <CardTitle>Honest limitations</CardTitle>
        <ul className="mt-2 list-disc space-y-2 pl-5">
          <LI>
            <strong>Regime detection ≠ profitable timing.</strong> In our backtest the regime-aware
            strategy <em>underperformed</em> static 60/40 on a risk-adjusted basis. The HMM&apos;s
            &quot;crisis&quot; state is a high-<em>volatility</em> state, which includes violent
            rebound days (e.g. spring 2020); a naive &quot;go defensive in crisis&quot; rule sells
            bottoms and misses sharp recoveries. We report this rather than hide it.
          </LI>
          <LI>
            <strong>Regime-labeling ambiguity.</strong> The unsupervised states need not form a clean
            low/medium/high vol ladder — the &quot;elevated&quot; state can capture a distinct macro
            axis (e.g. curve shape) rather than mid-vol. Labels are a human interpretation of latent
            states, not ground truth.
          </LI>
          <LI>
            <strong>Non-stationarity.</strong> Market structure drifts; parameters fit on 2005–2018
            need not describe 2025. Rolling z-scores and walk-forward refits mitigate but do not solve
            this.
          </LI>
          <LI>
            <strong>Overfitting risk & expected-return noise.</strong> The optimizer&apos;s expected
            returns are sample means — the noisiest input in mean-variance optimization. The risk
            (covariance) side is far more stable, which is why this product leans on risk framing, not
            return forecasts.
          </LI>
          <LI>
            <strong>Transaction costs.</strong> Backtest returns are gross of costs; the regime-aware
            strategy turns over far more than 60/40, so its net edge is smaller than the gross figures
            suggest. Turnover is reported so the reader can haircut accordingly.
          </LI>
        </ul>
      </Card>
    </main>
  );
}
