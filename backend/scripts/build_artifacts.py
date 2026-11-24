"""
Offline data pipeline: Food.com CSVs -> precomputed artifacts used by the API.

Writes to artifacts/:
  recipes_clean.pkl / .parquet  cleaned recipes with nutrition, allergen flags, popularity
  inverted_index.pkl            ingredient id -> recipe row indices
  idf_dictionary.pkl            ingredient id -> smooth IDF
  tfidf_baseline.pkl            ingredient-level TF-IDF matrix for the cosine baseline
  ingredient_vocab.json         vocabulary, rarity-tier thresholds, autocomplete list

Falls back to a small synthetic dataset when the raw CSVs are missing.

Usage:  python backend/scripts/build_artifacts.py [--workers 4]
"""

import argparse
import ast
import json
import math
import os
import pickle
import string
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfTransformer  # noqa: E402

from backend.app import config  # noqa: E402
from backend.app.engine.explainer import classify_tier  # noqa: E402
from backend.app.engine.scorer import build_incidence_matrix  # noqa: E402
from backend.app.engine.text import clean_ingredient, tag_allergens  # noqa: E402

NUTRITION_COLS = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "saturated_fat_pdv", "carbs_pdv"]
ALLERGEN_COLS = [f"contains_{a}" for a in config.ALLERGENS]
OUTPUT_COLS = (["id", "name", "minutes", "steps", "ingredients", "ingredients_canonical",
                "ingredient_ids"] + NUTRITION_COLS + ALLERGEN_COLS
               + ["review_count", "mean_rating", "popularity_score"])
CHUNK_SIZE = 5000


def default_workers() -> int:
    """Leave one core free and cap at 4 to keep memory use modest."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


# --------------------------------------------------------------------------- parsing
def parse_list(value) -> list:
    """Food.com stores lists as Python literals, e.g. "['salt', 'pepper']"."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return [x.strip() for x in value.strip("[]'\"").split(",") if x.strip()]
    return []


def parse_nutrition(value) -> List[float]:
    """'[cal, fat, sugar, sodium, protein, sat_fat, carbs]' -> 7 floats."""
    parsed = parse_list(value) if not isinstance(value, list) else value
    parsed = [float(x) for x in parsed][:7]
    return parsed + [0.0] * (7 - len(parsed))


# --------------------------------------------------------------------------- steps
def load_raw(recipes_path: Path, interactions_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if recipes_path.exists() and interactions_path.exists():
        print(f"[*] Loading {recipes_path} and {interactions_path}")
        return pd.read_csv(recipes_path), pd.read_csv(interactions_path)
    print("[!] Raw Kaggle CSVs not found; using the synthetic sample dataset")
    from backend.scripts.sample_data import generate_sample_dataset
    return generate_sample_dataset()


def clean_recipes(raw: pd.DataFrame) -> pd.DataFrame:
    """Structural filters (0 < minutes <= 1440, >= 2 ingredients, >= 1 step, 0 < kcal <= 5000)."""
    df = raw[(raw["minutes"] > 0) & (raw["minutes"] <= 1440)].copy()
    df["ingredients"] = df["ingredients"].apply(parse_list)
    df["steps"] = df["steps"].apply(parse_list)
    df["name"] = df["name"].fillna("").astype(str).apply(lambda n: string.capwords(" ".join(n.split())))
    df["steps"] = df["steps"].apply(
        lambda steps: [s.strip()[:1].upper() + s.strip()[1:] for s in steps if str(s).strip()])
    df = df[df["name"].str.len() > 0].drop_duplicates(subset="id")
    df = df[(df["ingredients"].apply(len) >= 2) & (df["steps"].apply(len) >= 1)].copy()

    nutrition = np.array(df["nutrition"].apply(parse_nutrition).tolist(), dtype=np.float32)
    for i, col in enumerate(NUTRITION_COLS):
        df[col] = nutrition[:, i]
    return df[(df["calories"] > 0) & (df["calories"] <= 5000)].reset_index(drop=True)


def _canonicalize_chunk(ingredient_lists: List[List[str]]):
    """Worker: canonical names and allergen flags for one chunk of recipes."""
    canonical = [[clean_ingredient(item) for item in items] for items in ingredient_lists]
    return canonical, [tag_allergens(c) for c in canonical]


def canonicalize(df: pd.DataFrame, workers: int) -> Dict[str, int]:
    """Add canonical ingredients, ingredient ids and allergen flags. Returns name -> id."""
    lists = df["ingredients"].tolist()
    chunks = [lists[i:i + CHUNK_SIZE] for i in range(0, len(lists), CHUNK_SIZE)]
    if workers > 1 and len(chunks) > 1:
        print(f"[*] Canonicalizing on {workers} worker processes")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_canonicalize_chunk, chunks))
    else:
        parts = [_canonicalize_chunk(c) for c in chunks]

    df["ingredients_canonical"] = [c for canonical, _ in parts for c in canonical]
    allergens = pd.DataFrame([flags for _, flags in parts for flags in flags])
    for col in ALLERGEN_COLS:
        df[col] = allergens[col].astype(bool).values

    vocab = sorted({name for names in df["ingredients_canonical"] for name in names})
    name_to_id = {name: i for i, name in enumerate(vocab)}  # alphabetical => deterministic ids
    df["ingredient_ids"] = df["ingredients_canonical"].apply(lambda names: [name_to_id[n] for n in names])
    return name_to_id


def add_popularity(df: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    """Bayesian average rating; rating 0 means 'review without a rating' and is ignored."""
    rated = interactions[interactions["rating"] > 0]
    agg = rated.groupby("recipe_id")["rating"].agg(["count", "mean"]).reset_index()
    agg.columns = ["id", "review_count", "mean_rating"]
    prior = float(rated["rating"].mean())

    df = df.merge(agg, on="id", how="left")
    df["review_count"] = df["review_count"].fillna(0).astype(np.int32)
    df["mean_rating"] = df["mean_rating"].fillna(prior).astype(np.float32)
    v, r, m = df["review_count"].values, df["mean_rating"].values, config.BAYESIAN_M
    df["popularity_score"] = ((v * r + m * prior) / (v + m)).astype(np.float32)
    return df


def build_inverted_index(id_lists: List[List[int]], vocab_size: int) -> Dict[int, np.ndarray]:
    postings: Dict[int, list] = {i: [] for i in range(vocab_size)}
    for row, ids in enumerate(id_lists):
        for ing_id in set(ids):
            postings[ing_id].append(row)
    return {i: np.array(rows, dtype=np.int32) for i, rows in postings.items()}


def compute_idf(inverted_index: Dict[int, np.ndarray], n_recipes: int) -> Dict[int, float]:
    """Smooth IDF: ln(N / (1 + df)) + 1."""
    return {i: float(math.log(n_recipes / (1.0 + len(rows))) + 1.0) for i, rows in inverted_index.items()}


def rarity_thresholds(idf: Dict[int, float], inverted_index: Dict[int, np.ndarray]) -> Tuple[float, float]:
    """
    Occurrence-weighted IDF terciles: each tier covers about a third of all ingredient slots,
    rather than a third of vocabulary entries (which are dominated by one-off strings).
    """
    ids = sorted(idf)
    idf_arr = np.array([idf[i] for i in ids])
    counts = np.array([len(inverted_index[i]) for i in ids], dtype=np.float64)
    order = np.argsort(idf_arr, kind="stable")
    cumulative = np.cumsum(counts[order]) / counts.sum()
    q33 = float(idf_arr[order][np.searchsorted(cumulative, 0.33)])
    q66 = float(idf_arr[order][np.searchsorted(cumulative, 0.66)])
    return q33, q66


def build_vocab_artifact(name_to_id, idf, inverted_index, n_recipes, q33, q66) -> dict:
    autocomplete = [
        {"id": i, "name": name, "recipe_count": len(inverted_index[i]),
         "idf": round(idf[i], 2), "tier": classify_tier(idf[i], q33, q66)}
        for name, i in name_to_id.items()
    ]
    autocomplete.sort(key=lambda x: x["recipe_count"], reverse=True)
    return {
        "metadata": {"total_recipes": n_recipes, "vocabulary_size": len(name_to_id),
                     "q33_idf": round(q33, 4), "q66_idf": round(q66, 4)},
        "name_to_id": name_to_id,
        "id_to_name": {str(i): name for name, i in name_to_id.items()},
        "autocomplete": autocomplete,
    }


def build_tfidf(id_lists: List[List[int]], vocab_size: int) -> dict:
    """Ingredient-level TF-IDF: each canonical ingredient is one term, l2-normalized rows."""
    transformer = TfidfTransformer(norm="l2", smooth_idf=True)
    matrix = transformer.fit_transform(build_incidence_matrix(id_lists, vocab_size)).tocsr()
    return {"tfidf_matrix": matrix, "idf": transformer.idf_.astype(np.float32)}


def save_artifacts(out_dir: Path, recipes: pd.DataFrame, inverted_index, idf, tfidf, vocab) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes.to_pickle(out_dir / "recipes_clean.pkl")
    try:
        recipes.to_parquet(out_dir / "recipes_clean.parquet", engine="pyarrow", index=False)
    except Exception as exc:  # the pickle is enough to run; parquet is a portable extra
        print(f"[!] Parquet export skipped ({exc})")
    for name, obj in (("inverted_index.pkl", inverted_index), ("idf_dictionary.pkl", idf),
                      ("tfidf_baseline.pkl", tfidf)):
        with open(out_dir / name, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_dir / "ingredient_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    for path in sorted(out_dir.glob("*")):
        if path.suffix in (".pkl", ".parquet", ".json") and not path.name.endswith("_report.json"):
            print(f"    {path.name:<24} {path.stat().st_size:>13,} bytes")


# --------------------------------------------------------------------------- pipeline
def build_artifacts(raw_recipes_path: Path, raw_interactions_path: Path, artifacts_dir: Path,
                    workers: int = 1) -> None:
    raw_recipes, interactions = load_raw(raw_recipes_path, raw_interactions_path)
    print(f"[*] Raw: {len(raw_recipes):,} recipes, {len(interactions):,} interactions")

    df = clean_recipes(raw_recipes)
    print(f"[*] After structural and nutrition filters: {len(df):,} recipes")

    name_to_id = canonicalize(df, workers)
    print(f"[*] Vocabulary: {len(name_to_id):,} canonical ingredients")

    df = add_popularity(df, interactions)

    id_lists = df["ingredient_ids"].tolist()
    inverted_index = build_inverted_index(id_lists, len(name_to_id))
    idf = compute_idf(inverted_index, len(df))
    q33, q66 = rarity_thresholds(idf, inverted_index)
    print(f"[*] Rarity tiers: common <= {q33:.2f} < standard <= {q66:.2f} < specialty")

    vocab = build_vocab_artifact(name_to_id, idf, inverted_index, len(df), q33, q66)
    tfidf = build_tfidf(id_lists, len(name_to_id))

    print(f"[*] Writing artifacts to {artifacts_dir}")
    save_artifacts(artifacts_dir, df[OUTPUT_COLS].copy(), inverted_index, idf, tfidf, vocab)
    print("[OK] Build complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipes", type=Path, default=config.RAW_RECIPES_PATH)
    parser.add_argument("--interactions", type=Path, default=config.RAW_INTERACTIONS_PATH)
    parser.add_argument("--artifacts", type=Path, default=config.ARTIFACTS_DIR)
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="worker processes for ingredient cleaning (1 = single process)")
    args = parser.parse_args()
    build_artifacts(args.recipes, args.interactions, args.artifacts, args.workers)


if __name__ == "__main__":
    main()
