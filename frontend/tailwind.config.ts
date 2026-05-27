import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        regime: {
          risk_on: "#16a34a",
          elevated: "#f59e0b",
          crisis: "#dc2626",
        },
      },
    },
  },
  plugins: [],
};

export default config;
