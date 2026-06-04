"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Regime" },
  { href: "/explorer", label: "Explorer" },
  { href: "/portfolio", label: "Portfolio" },
  { href: "/risk", label: "Risk" },
  { href: "/rebalance", label: "Rebalance" },
  { href: "/backtest", label: "Backtest" },
  { href: "/methodology", label: "Methodology" },
];

export function Nav() {
  const path = usePathname();
  return (
    <nav className="mb-8 flex flex-wrap items-center gap-1 border-b border-neutral-800 pb-3">
      <span className="mr-4 text-sm font-semibold tracking-tight text-neutral-200">
        Regime Engine
      </span>
      {LINKS.map((l) => {
        const active = l.href === "/" ? path === "/" : path.startsWith(l.href);
        return (
          <Link
            key={l.href}
            href={l.href}
            className={`rounded px-3 py-1.5 text-sm transition-colors ${
              active
                ? "bg-neutral-800 text-neutral-100"
                : "text-neutral-400 hover:text-neutral-200"
            }`}
          >
            {l.label}
          </Link>
        );
      })}
    </nav>
  );
}
