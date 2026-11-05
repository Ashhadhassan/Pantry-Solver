import React, { useState, useEffect, useRef } from "react";
import { solverClient } from "../api/solverClient";
import { AutocompleteIngredient } from "../types/api";

interface PantryBuilderProps {
  pantry: string[];
  onChange: (newPantry: string[]) => void;
}

const COMMON_STAPLES = [
  "salt",
  "black pepper",
  "olive oil",
  "garlic",
  "onion",
  "egg",
];

export const PantryBuilder: React.FC<PantryBuilderProps> = ({
  pantry,
  onChange,
}) => {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<AutocompleteIngredient[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isOpen, setIsOpen] = useState(false);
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

  const addIngredient = (name: string) => {
    const cleanName = name.toLowerCase().trim();
    if (cleanName && !pantry.includes(cleanName)) {
      onChange([...pantry, cleanName]);
    }
    setQuery("");
    setIsOpen(false);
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

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && query.trim()) {
      e.preventDefault();
      if (suggestions.length > 0) {
        addIngredient(suggestions[0].name);
      } else {
        addIngredient(query.trim());
      }
    }
  };

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-slate-800 flex items-center gap-2">
            <span>🥗</span> Active Session Pantry
          </h2>
          <p className="text-xs text-slate-500">
            Add items currently available in your kitchen
          </p>
        </div>
        <span className="text-xs font-semibold px-2.5 py-1 bg-emerald-100 text-emerald-800 rounded-full">
          {pantry.length} items
        </span>
      </div>

      {/* Quick Add Staples & Clear */}
      <div className="flex flex-wrap items-center gap-2 pt-1">
        <button
          type="button"
          onClick={addStaples}
          className="text-xs px-2.5 py-1.5 rounded-lg bg-emerald-50 text-emerald-700 hover:bg-emerald-100 font-medium transition-colors border border-emerald-200 flex items-center gap-1"
        >
          <span>⚡</span> Add Common Staples
        </button>
        {pantry.length > 0 && (
          <button
            type="button"
            onClick={clearPantry}
            className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-100 text-slate-600 hover:bg-slate-200 font-medium transition-colors ml-auto"
          >
            Clear All
          </button>
        )}
      </div>

      {/* Autocomplete Input */}
      <div className="relative" ref={containerRef}>
        <div className="relative flex items-center">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Type ingredient (e.g. chicken breast, garlic, pasta)..."
            className="w-full px-4 py-2.5 rounded-lg border border-slate-300 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 text-sm placeholder:text-slate-400 pr-10"
          />
          {isLoading && (
            <div className="absolute right-3 w-4 h-4 border-2 border-emerald-500 border-t-transparent rounded-full animate-spin" />
          )}
        </div>

        {/* Suggestions Dropdown */}
        {isOpen && suggestions.length > 0 && (
          <div className="absolute z-20 left-0 right-0 mt-1 bg-white rounded-lg shadow-lg border border-slate-200 max-h-60 overflow-y-auto">
            {suggestions.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => addIngredient(item.name)}
                className="w-full text-left px-4 py-2 hover:bg-slate-50 flex items-center justify-between text-sm transition-colors border-b border-slate-100 last:border-0"
              >
                <div className="font-medium text-slate-800 capitalize">
                  {item.name}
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
                  <span className="text-xs text-slate-400">
                    IDF {item.idf.toFixed(2)}
                  </span>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Active Pantry Chips */}
      <div className="min-h-[70px] p-3 rounded-lg bg-slate-50 border border-slate-200">
        {pantry.length === 0 ? (
          <div className="text-xs text-slate-400 italic text-center py-4">
            Your pantry is currently empty. Type an ingredient or click "Add Common Staples" above.
          </div>
        ) : (
          <div className="flex flex-wrap gap-2">
            {pantry.map((item) => (
              <span
                key={item}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-white text-slate-700 border border-slate-300 shadow-sm"
              >
                <span className="capitalize">{item}</span>
                <button
                  type="button"
                  onClick={() => removeIngredient(item)}
                  className="text-slate-400 hover:text-red-500 font-bold transition-colors ml-0.5"
                  title={`Remove ${item}`}
                >
                  &times;
                </button>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
