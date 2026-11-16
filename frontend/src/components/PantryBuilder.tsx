import React, { useState, useEffect, useRef } from "react";
import { solverClient } from "../api/solverClient";
import { AutocompleteIngredient } from "../types/api";

interface PantryBuilderProps {
  pantry: string[];
  onChange: (newPantry: string[]) => void;
  unrecognizedItems?: string[];
  onSurpriseMe?: () => void;
}

// All 64 verified canonical vocabulary tokens partitioned into exact categories
export const VERIFIED_CATEGORIES: Record<
  string,
  { label: string; icon: string; items: string[] }
> = {
  produce: {
    label: "Produce",
    icon: "🥬",
    items: [
      "avocado",
      "carrot",
      "cherry tomato",
      "cucumber",
      "green onion",
      "jalapeno",
      "onion",
      "pea",
      "potato",
      "red onion",
      "roma tomato",
      "spinach",
      "tomato",
    ],
  },
  proteins: {
    label: "Proteins",
    icon: "🥩",
    items: [
      "bacon",
      "beef",
      "black bean",
      "brown lentil",
      "chicken breast",
      "chickpea",
      "egg",
      "salmon fillet",
      "shrimp",
      "tofu",
    ],
  },
  dairy: {
    label: "Dairy",
    icon: "🧀",
    items: [
      "butter",
      "cheddar cheese",
      "feta cheese",
      "heavy cream",
      "milk",
      "parmesan cheese",
      "sour cream",
    ],
  },
  grains: {
    label: "Grains",
    icon: "🌾",
    items: ["bread", "flour", "noodle", "penne pasta", "rice", "spaghetti"],
  },
  seasonings: {
    label: "Seasonings & Oils",
    icon: "🫒",
    items: [
      "basil",
      "black pepper",
      "chili powder",
      "cilantro",
      "cinnamon",
      "cumin",
      "dijon mustard",
      "fish sauce",
      "garlic",
      "ginger",
      "honey",
      "lemon juice",
      "lime juice",
      "olive oil",
      "oregano",
      "parsley",
      "peanut butter",
      "red pepper flake",
      "salt",
      "sesame oil",
      "sesame seed",
      "soy sauce",
      "sugar",
      "thai basil",
      "thai chili",
      "vegetable broth",
      "vegetable oil",
      "white wine",
    ],
  },
};

const COMMON_STAPLES = [
  "salt",
  "black pepper",
  "olive oil",
  "garlic",
  "onion",
  "egg",
];

const CURATED_SURPRISE_COMBOS = [
  {
    name: "Lemon Garlic Chicken",
    items: ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"],
  },
  {
    name: "Classic Aglio e Olio",
    items: ["spaghetti", "garlic", "olive oil", "red pepper flake", "parmesan cheese", "salt"],
  },
  {
    name: "Veggie Fried Rice",
    items: ["rice", "egg", "soy sauce", "sesame oil", "green onion", "garlic", "carrot", "pea"],
  },
  {
    name: "Mediterranean Chickpea",
    items: ["chickpea", "cucumber", "cherry tomato", "red onion", "olive oil", "lemon juice", "feta cheese"],
  },
  {
    name: "Garlic Butter Shrimp",
    items: ["shrimp", "butter", "garlic", "lemon juice", "salt", "black pepper", "parsley"],
  },
];

export const PantryBuilder: React.FC<PantryBuilderProps> = ({
  pantry,
  onChange,
  unrecognizedItems = [],
  onSurpriseMe,
}) => {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<AutocompleteIngredient[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isOpen, setIsOpen] = useState(false);
  const [activeCategory, setActiveCategory] = useState<string>("produce");
  const [showCategoryDrawer, setShowCategoryDrawer] = useState<boolean>(true);
  const containerRef = useRef<HTMLDivElement>(null);

  // Debounced search query
  useEffect(() => {
    if (!query.trim()) {
      setSuggestions([]);
      setIsOpen(false);
      return;
    }

    const timer = setTimeout(async () => {
      setIsLoading(true);
      try {
        const res = await solverClient.autocompleteIngredients(query, 10);
        setSuggestions(res.results);
        setIsOpen(true);
      } catch (err) {
        console.error("Autocomplete lookup failed:", err);
      } finally {
        setIsLoading(false);
      }
    }, 200);

    return () => clearTimeout(timer);
  }, [query]);

  // Click outside listener
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(e.target as Node)
      ) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const toggleIngredient = (name: string) => {
    const cleanName = name.toLowerCase().trim();
    if (pantry.includes(cleanName)) {
      onChange(pantry.filter((item) => item !== cleanName));
    } else {
      onChange([...pantry, cleanName]);
    }
  };

  const removeIngredient = (name: string) => {
    onChange(pantry.filter((item) => item !== name));
  };

  const addStaples = () => {
    const updated = Array.from(new Set([...pantry, ...COMMON_STAPLES]));
    onChange(updated);
  };

  const clearPantry = () => {
    onChange([]);
  };

  const handleSurpriseMe = () => {
    const randomCombo =
      CURATED_SURPRISE_COMBOS[
        Math.floor(Math.random() * CURATED_SURPRISE_COMBOS.length)
      ];
    onChange(randomCombo.items);
    if (onSurpriseMe) {
      onSurpriseMe();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && query.trim()) {
      e.preventDefault();
      if (suggestions.length > 0) {
        toggleIngredient(suggestions[0].name);
      } else {
        toggleIngredient(query.trim());
      }
      setQuery("");
      setIsOpen(false);
    }
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5 space-y-4">
      {/* Header with Title & Surprise Me */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-black text-slate-800 flex items-center gap-2">
            <span>🥗</span> Virtual Pantry Shelf
          </h2>
          <p className="text-xs text-slate-500">
            Select items you have on hand ({pantry.length} active)
          </p>
        </div>
        <button
          type="button"
          onClick={handleSurpriseMe}
          className="text-xs px-3 py-1.5 rounded-xl bg-gradient-to-r from-amber-500 to-amber-600 hover:from-amber-600 hover:to-amber-700 text-white font-bold transition-all shadow-sm flex items-center gap-1.5 active:scale-95"
          title="Load a curated pantry combination that matches real recipes"
        >
          <span>🎲</span> Surprise Me
        </button>
      </div>

      {/* Autocomplete Input */}
      <div className="relative" ref={containerRef}>
        <div className="relative flex items-center">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Search 64 verified ingredients (e.g., chicken, garlic, rice)..."
            aria-label="Search ingredients"
            className="w-full px-4 py-2.5 rounded-xl border border-slate-300 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 text-xs sm:text-sm placeholder:text-slate-400 pr-10"
          />
          {isLoading && (
            <div className="absolute right-3 w-4 h-4 border-2 border-emerald-500 border-t-transparent rounded-full animate-spin" />
          )}
        </div>

        {/* Suggestions Dropdown */}
        {isOpen && suggestions.length > 0 && (
          <div className="absolute z-20 left-0 right-0 mt-1 bg-white rounded-xl shadow-xl border border-slate-200 max-h-60 overflow-y-auto">
            {suggestions.map((item) => {
              const isSelected = pantry.includes(item.name.toLowerCase());
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    toggleIngredient(item.name);
                    setQuery("");
                    setIsOpen(false);
                  }}
                  className="w-full text-left px-4 py-2 hover:bg-slate-50 flex items-center justify-between text-xs sm:text-sm transition-colors border-b border-slate-100 last:border-0"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className={`w-4 h-4 rounded flex items-center justify-center text-[10px] font-bold ${
                        isSelected
                          ? "bg-emerald-600 text-white"
                          : "border border-slate-300 text-transparent"
                      }`}
                    >
                      ✓
                    </span>
                    <span className="font-medium text-slate-800 capitalize">
                      {item.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                        item.tier === "Common Staple"
                          ? "bg-slate-100 text-slate-600"
                          : item.tier === "Standard Ingredient"
                          ? "bg-blue-100 text-blue-700"
                          : "bg-purple-100 text-purple-700"
                      }`}
                    >
                      {item.tier}
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono">
                      IDF {item.idf.toFixed(2)}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Unrecognized Ingredients Warning */}
      {unrecognizedItems.length > 0 && (
        <div className="p-2.5 rounded-xl bg-amber-50 border border-amber-200 text-amber-800 text-xs flex items-start gap-2">
          <span className="text-sm">⚠️</span>
          <div className="space-y-0.5">
            <span className="font-bold">Items not in recipe vocabulary:</span>
            <div className="flex flex-wrap gap-1 mt-1">
              {unrecognizedItems.map((u, i) => (
                <span
                  key={i}
                  className="px-2 py-0.5 rounded bg-amber-100 text-amber-900 font-medium font-mono text-[11px]"
                >
                  {u}
                </span>
              ))}
            </div>
            <p className="text-[10px] text-amber-700 mt-0.5">
              These items were skipped during matching.
            </p>
          </div>
        </div>
      )}

      {/* Active Pantry Chips Container */}
      <div className="p-3 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-slate-600 uppercase tracking-wider text-[11px]">
            In Your Kitchen ({pantry.length})
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={addStaples}
              className="text-[11px] px-2 py-1 rounded-lg bg-emerald-100 text-emerald-800 hover:bg-emerald-200 font-bold transition-colors"
            >
              + Basic Staples
            </button>
            {pantry.length > 0 && (
              <button
                type="button"
                onClick={clearPantry}
                className="text-[11px] px-2 py-1 rounded-lg bg-slate-200 text-slate-700 hover:bg-slate-300 font-semibold transition-colors"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {pantry.length === 0 ? (
          <div className="text-xs text-slate-400 italic text-center py-3">
            Your pantry is empty. Tap ingredient bubbles below or click "🎲 Surprise Me".
          </div>
        ) : (
          <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto pr-1">
            {pantry.map((item) => (
              <span
                key={item}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold bg-white text-emerald-900 border border-emerald-300 shadow-xs capitalize"
              >
                <span>{item}</span>
                <button
                  type="button"
                  onClick={() => removeIngredient(item)}
                  className="text-slate-400 hover:text-rose-600 font-black transition-colors"
                  aria-label={`Remove ${item}`}
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Visual Category Bubbles Shelf */}
      <div className="space-y-2 pt-1 border-t border-slate-100">
        <div className="flex items-center justify-between">
          <span className="text-xs font-bold text-slate-700 uppercase tracking-wide">
            Browse Pantry Shelves (64 Items)
          </span>
          <button
            type="button"
            onClick={() => setShowCategoryDrawer(!showCategoryDrawer)}
            className="text-xs text-emerald-700 hover:underline font-semibold"
          >
            {showCategoryDrawer ? "Hide Shelves" : "Show Shelves"}
          </button>
        </div>

        {showCategoryDrawer && (
          <div className="space-y-3">
            {/* Category Tabs */}
            <div className="flex items-center gap-1 overflow-x-auto pb-1 scrollbar-none">
              {Object.entries(VERIFIED_CATEGORIES).map(([catKey, cat]) => (
                <button
                  key={catKey}
                  type="button"
                  onClick={() => setActiveCategory(catKey)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-bold whitespace-nowrap transition-all flex items-center gap-1.5 ${
                    activeCategory === catKey
                      ? "bg-slate-900 text-white shadow-xs"
                      : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                  }`}
                >
                  <span>{cat.icon}</span>
                  <span>{cat.label}</span>
                  <span className="text-[10px] opacity-70">
                    ({cat.items.length})
                  </span>
                </button>
              ))}
            </div>

            {/* Bubble Selector Grid for Active Category */}
            <div className="flex flex-wrap gap-1.5 p-2 rounded-xl bg-slate-50/80 border border-slate-200/80 max-h-48 overflow-y-auto">
              {VERIFIED_CATEGORIES[activeCategory]?.items.map((item) => {
                const isSelected = pantry.includes(item);
                return (
                  <button
                    key={item}
                    type="button"
                    onClick={() => toggleIngredient(item)}
                    className={`px-2.5 py-1 rounded-lg text-xs font-medium capitalize transition-all border ${
                      isSelected
                        ? "bg-emerald-600 border-emerald-600 text-white font-bold shadow-xs scale-102"
                        : "bg-white border-slate-200 text-slate-700 hover:border-emerald-400 hover:bg-emerald-50/50"
                    }`}
                  >
                    {isSelected ? "✓ " : "+ "}
                    {item}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
