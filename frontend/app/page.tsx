import { RegimeOverview } from "@/components/RegimeOverview";
import { PageHeader } from "@/components/ui";

export default function Home() {
  return (
    <main>
      <PageHeader
        title="Market regime"
        subtitle="What regime are we in right now, and why — detected from real market and macro data."
      />
      <RegimeOverview />
    </main>
  );
}
