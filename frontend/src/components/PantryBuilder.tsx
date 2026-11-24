import React, { useEffect, useRef, useState } from "react";
import { solverClient } from "../api/solverClient";
import { AutocompleteIngredient } from "../types/api";
import { COMMON_STAPLES, SAMPLE_PANTRIES, SHELF_ITEM_COUNT, SHELVES } from "../lib/pantryData";
import { TierBadge } from "./ui/TierBadge";

interface PantryBuilderProps {
  pantry: string[];
  onChange: (pantry: string[]) => void;
  unrecognizedItems?: string[];
}

const AUTOCOMPLETE_DEBOUNCE_MS = 200;

export const PantryBuilder: React.FC<PantryBuilderProps> = ({ pantry, onChange, unrecognizedItems = [] }) => {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<AutocompleteIngredient[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [isOpen, setIsOpen] = useState(false);
  const [activeShelf, setActiveShelf] = useState("produce");
  const [showShelves, setShowShelves] = useState(true);
  const searchRef = useRef<HTMLDivElement>(null);

  // Debounced autocomplete; a newer query cancels an older one
  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setSuggestions([]);
      setIsOpen(false);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      setIsSearching(true);
      try {
        const res = await solverClient.autocompleteIngredients(q, 10);
        if (!cancelled) {
          setSuggestions(res.results);
          setIsOpen(true);
        }
      } catch (err) {
        console.error("Autocomplete failed:", err);
      } finally {
        if (!cancelled) setIsSearching(false);
      }
    }, AUTOCOMPLETE_DEBOUNCE_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query]);

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) setIsOpen(false);
    };
    document.addEventListener("mousedown", onMouseDown);
    return () => document.removeEventListener("mousedown", onMouseDown);
  }, []);

  const toggle = (name: string) => {
    const clean = name.toLowerCase().trim();
    onChange(pantry.includes(clean) ? pantry.filter((i) => i !== clean) : [...pantry, clean]);
  };

  const pick = (name: string) => {
    toggle(name);
    setQuery("");
    setIsOpen(false);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && query.trim()) {
      e.preventDefault();
      pick(suggestions[0]?.name ?? query.trim());
    } else if (e.key === "Escape") {
      setIsOpen(false);
    }
  };

  const surprise = () => {
    const others = SAMPLE_PANTRIES.filter((p) => p.items.join() !== pantry.join());
    onChange(others[Math.floor(Math.random() * others.length)].items);
  };

  return (
    <section className="card space-y-4 p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-black text-slate-800">
            <span aria-hidden>🥗</span> Your pantry
          </h2>
          <p className="text-xs text-slate-500">Add what you have on hand</p>
        </div>
        <button
          type="button"
          onClick={surprise}
          title="Load a sample pantry"
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-amber-500 px-3 py-1.5 text-xs font-bold text-white shadow-xs transition-colors hover:bg-amber-600 active:scale-95"
        >
          <span aria-hidden>🎲</span> Surprise me
        </button>
      </div>

      {/* Search */}
      <div className="relative" ref={searchRef}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          onFocus={() => suggestions.length > 0 && setIsOpen(true)}
          placeholder="Search 12,000+ ingredients…"
          aria-label="Search ingredients"
          aria-expanded={isOpen}
          className="w-full rounded-xl border border-slate-300 px-4 py-2.5 pr-10 text-sm placeholder:text-slate-400 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500"
        />
        {isSearching && (
          <div className="absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
        )}
        {isOpen && (
          <div className="absolute left-0 right-0 z-20 mt-1 max-h-64 overflow-y-auto rounded-xl border border-slate-200 bg-white shadow-xl">
            {suggestions.length === 0 ? (
              <p className="px-4 py-3 text-xs text-slate-500">No ingredient matches "{query.trim()}".</p>
            ) : (
              suggestions.map((item) => {
                const selected = pantry.includes(item.name.toLowerCase());
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => pick(item.name)}
                    className="flex w-full items-center justify-between gap-2 border-b border-slate-100 px-4 py-2 text-left text-sm transition-colors last:border-0 hover:bg-slate-50"
                  >
                    <span className="flex items-center gap-2">
                      <span
                        className={`flex h-4 w-4 items-center justify-center rounded text-[10px] font-bold ${
                          selected ? "bg-emerald-600 text-white" : "border border-slate-300 text-transparent"
                        }`}
                      >
                        ✓
                      </span>
                      <span className="font-medium capitalize text-slate-800">{item.name}</span>
                    </span>
                    <span className="flex items-center gap-2">
                      <TierBadge tier={item.tier} />
                      <span className="hidden font-mono text-[11px] text-slate-400 sm:inline">
                        {item.recipe_count.toLocaleString()} recipes
                      </span>
                    </span>
                  </button>
                );
              })
            )}
          </div>
        )}
      </div>

      {unrecognizedItems.length > 0 && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-800">
          <span aria-hidden>⚠️</span>
          <div>
            <p className="font-bold">Not in the recipe vocabulary, so skipped:</p>
            <div className="mt-1 flex flex-wrap gap-1">
              {unrecognizedItems.map((u) => (
                <span key={u} className="chip bg-amber-100 font-mono text-amber-900">
                  {u}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Selected items */}
      <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3">
        <div className="flex items-center justify-between">
          <span className="section-label">In your kitchen ({pantry.length})</span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onChange(Array.from(new Set([...pantry, ...COMMON_STAPLES])))}
              className="rounded-lg bg-emerald-100 px-2 py-1 text-[11px] font-bold text-emerald-800 transition-colors hover:bg-emerald-200"
            >
              + Staples
            </button>
            {pantry.length > 0 && (
              <button
                type="button"
                onClick={() => onChange([])}
                className="rounded-lg bg-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-700 transition-colors hover:bg-slate-300"
              >
                Clear
              </button>
            )}
          </div>
        </div>
        {pantry.length === 0 ? (
          <p className="py-3 text-center text-xs italic text-slate-400">
            Your pantry is empty. Pick items from the shelves below or try "Surprise me".
          </p>
        ) : (
          <div className="flex max-h-36 flex-wrap gap-1.5 overflow-y-auto pr-1">
            {pantry.map((item) => (
              <span
                key={item}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-white px-2.5 py-1 text-xs font-semibold capitalize text-emerald-900 shadow-xs"
              >
                {item}
                <button
                  type="button"
                  onClick={() => toggle(item)}
                  aria-label={`Remove ${item}`}
                  className="font-black text-slate-400 transition-colors hover:text-rose-600"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Quick-pick shelves */}
      <div className="space-y-2 border-t border-slate-100 pt-3">
        <div className="flex items-center justify-between">
          <span className="section-label">Quick-pick shelves ({SHELF_ITEM_COUNT})</span>
          <button
            type="button"
            aria-expanded={showShelves}
            onClick={() => setShowShelves(!showShelves)}
            className="text-xs font-semibold text-emerald-700 hover:underline"
          >
            {showShelves ? "Hide" : "Show"}
          </button>
        </div>
        {showShelves && (
          <div className="space-y-2">
            <div className="flex flex-wrap gap-1" role="tablist">
              {Object.entries(SHELVES).map(([key, shelf]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={activeShelf === key}
                  onClick={() => setActiveShelf(key)}
                  className={`flex items-center gap-1.5 whitespace-nowrap rounded-xl px-3 py-1.5 text-xs font-bold transition-colors ${
                    activeShelf === key ? "bg-slate-900 text-white shadow-xs" : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                  }`}
                >
                  <span aria-hidden>{shelf.icon}</span>
                  {shelf.label}
                  <span className="text-[10px] opacity-70">{shelf.items.length}</span>
                </button>
              ))}
            </div>
            <div className="flex max-h-48 flex-wrap gap-1.5 overflow-y-auto rounded-xl border border-slate-200/80 bg-slate-50/80 p-2">
              {SHELVES[activeShelf].items.map((item) => {
                const selected = pantry.includes(item);
                return (
                  <button
                    key={item}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => toggle(item)}
                    className={`rounded-lg border px-2.5 py-1 text-xs capitalize transition-colors ${
                      selected
                        ? "border-emerald-600 bg-emerald-600 font-bold text-white shadow-xs"
                        : "border-slate-200 bg-white font-medium text-slate-700 hover:border-emerald-400 hover:bg-emerald-50/50"
                    }`}
                  >
                    {selected ? "✓ " : "+ "}
                    {item}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
