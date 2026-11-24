import React from "react";

const TIER_STYLES: Record<string, string> = {
  "Common Staple": "bg-slate-100 text-slate-600",
  "Standard Ingredient": "bg-sky-100 text-sky-700",
  "Specialty Ingredient": "bg-violet-100 text-violet-700",
};

export const TierBadge: React.FC<{ tier: string }> = ({ tier }) => (
  <span
    className={`rounded px-1.5 py-px text-[10px] font-semibold ${
      TIER_STYLES[tier] ?? TIER_STYLES["Common Staple"]
    }`}
  >
    {tier}
  </span>
);
