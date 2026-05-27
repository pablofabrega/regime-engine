import { RegimeCard } from "@/components/RegimeCard";
import { PortfolioSummary } from "@/components/PortfolioSummary";

export default function Home() {
  return (
    <main className="space-y-8">
      <header className="space-y-1">
        <h1 className="text-3xl font-semibold tracking-tight">Regime Engine</h1>
        <p className="text-sm text-neutral-400">
          Detect the current market regime, measure risk conditional on it, and get explainable
          rebalancing recommendations.
        </p>
      </header>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <RegimeCard />
        </div>
        <div>
          <PortfolioSummary />
        </div>
      </section>
    </main>
  );
}
