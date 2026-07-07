/** The seven product pages, with their nav label and <h1> title. */
export interface Route {
  slug: string;
  path: string;
  navLabel: string;
  h1: string;
}

export const ROUTES: Route[] = [
  { slug: "1-regime-overview", path: "/", navLabel: "Regime", h1: "Market regime" },
  { slug: "2-regime-explorer", path: "/explorer", navLabel: "Explorer", h1: "Regime explorer" },
  { slug: "3-portfolio-dashboard", path: "/portfolio", navLabel: "Portfolio", h1: "Portfolio dashboard" },
  { slug: "4-risk-analytics", path: "/risk", navLabel: "Risk", h1: "Risk analytics" },
  { slug: "5-rebalancing", path: "/rebalance", navLabel: "Rebalance", h1: "Rebalancing recommendations" },
  { slug: "6-backtest", path: "/backtest", navLabel: "Backtest", h1: "Backtest comparison" },
  { slug: "7-methodology", path: "/methodology", navLabel: "Methodology", h1: "Methodology" },
];
