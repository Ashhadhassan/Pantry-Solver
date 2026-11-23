"""
Offline Data Engineering & Indexing Pipeline
Builds precomputed artifacts from Kaggle Food.com dataset (or realistic seed data):
- recipes_clean.parquet
- inverted_index.pkl
- idf_dictionary.pkl
- tfidf_baseline.pkl
- ingredient_vocab.json
"""

import os
import re
import ast
import json
import math
import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# Canonicalization & Plural Lemmatization rules
PLURAL_MAP = {
    "tomatoes": "tomato",
    "potatoes": "potato",
    "onions": "onion",
    "garlics": "garlic",
    "cloves": "clove",
    "leaves": "leaf",
    "berries": "berry",
    "strawberries": "strawberry",
    "blueberries": "blueberry",
    "raspberries": "raspberry",
    "apples": "apple",
    "oranges": "orange",
    "lemons": "lemon",
    "limes": "lime",
    "peppers": "pepper",
    "carrots": "carrot",
    "mushrooms": "mushroom",
    "eggs": "egg",
    "breasts": "breast",
    "thighs": "thigh",
    "wings": "wing",
    "beans": "bean",
    "peas": "pea",
    "noodles": "noodle",
    "nuts": "nut",
    "walnuts": "walnut",
    "almonds": "almond",
    "cashews": "cashew",
    "pecans": "pecan",
    "seeds": "seed",
    "crumbs": "crumb",
}

# Tokens that end in "s" but are already singular
NO_SINGULARIZE = {
    "couscous", "hummus", "molasses", "asparagus", "lemongrass", "watercress",
    "citrus", "swiss", "bass", "cress", "grits", "oats", "hominy", "lentils",
    "brussels", "gras", "bulgur", "harissa", "chorizo", "tahini", "swiss",
}

STOP_PREFIXES = [
    "fresh", "freshly", "chopped", "diced", "sliced", "minced", "crushed",
    "grated", "shredded", "melted", "ground", "dried", "dry", "whole",
    "organic", "pure", "extra-virgin", "virgin", "raw", "cooked", "canned",
    "frozen", "unsalted", "salted", "large", "medium", "small", "lean",
    "boneless", "skinless", "all-purpose"
]

ALLERGEN_KEYWORDS = {
    "contains_dairy": [
        "milk", "butter", "cheese", "cream", "yogurt", "cheddar", "parmesan",
        "mozzarella", "ghee", "whey", "casein", "sour cream", "ricotta",
        "heavy cream", "buttermilk", "cream cheese"
    ],
    "contains_gluten": [
        "flour", "wheat", "barley", "rye", "bread", "pasta", "noodle",
        "spaghetti", "macaroni", "couscous", "gluten", "soy sauce"
    ],
    "contains_nuts": [
        "peanut", "almond", "walnut", "cashew", "pecan", "pistachio",
        "hazelnut", "macadamia", "pine nut", "peanut butter", "walnuts",
        "almonds", "cashews", "pecans"
    ],
    "contains_eggs": [
        "egg", "eggs", "egg white", "egg whites", "egg yolk", "egg yolks",
        "mayonnaise"
    ],
    "contains_shellfish": [
        "shrimp", "crab", "lobster", "prawn", "prawns", "clam", "clams",
        "mussel", "mussels", "oyster", "oysters", "scallop", "scallops",
        "squid",
        "shellfish", "crawfish", "crayfish", "langoustine", "cockle"
    ],
    "contains_soy": [
        "soy", "soybean", "tofu", "edamame", "miso", "tempeh", "soy milk",
        "soy sauce", "tamari"
    ]
}


def clean_ingredient_string(raw: str) -> str:
    """Normalize and canonicalize an individual ingredient string."""
    s = raw.lower().strip()
    # Remove parenthetical descriptions, e.g., 'roma tomatoes (diced)' -> 'roma tomatoes'
    s = re.sub(r"\(.*?\)", "", s)
    # Strip punctuation and non-alphanumeric except spaces and hyphens
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    tokens = s.split()
    # Filter common prep stop words if string has multiple tokens
    if len(tokens) > 1:
        tokens = [t for t in tokens if t not in STOP_PREFIXES]
        if not tokens:  # don't drop completely
            tokens = s.split()

    # Lemmatize plural tokens
    cleaned_tokens = []
    for token in tokens:
        if token in NO_SINGULARIZE:
            cleaned_tokens.append(token)
        elif token in PLURAL_MAP:
            cleaned_tokens.append(PLURAL_MAP[token])
        elif token.endswith("ies") and len(token) > 4:
            cleaned_tokens.append(token[:-3] + "y")
        elif token.endswith("es") and len(token) > 4 and token[:-2] in PLURAL_MAP.values():
            cleaned_tokens.append(token[:-2])
        elif token.endswith("oes") and len(token) > 4:
            cleaned_tokens.append(token[:-2])
        elif token.endswith(("ches", "shes", "xes")) and len(token) > 4:
            cleaned_tokens.append(token[:-2])
        elif token.endswith("s") and len(token) > 3 and not token.endswith(("ss", "us", "is")):
            cleaned_tokens.append(token[:-1])
        else:
            cleaned_tokens.append(token)

    result = " ".join(cleaned_tokens).strip()
    return result if result else raw.lower().strip()


def check_allergens(canonical_ingredients: list) -> dict:
    """Populate boolean bitmasks for allergen presence."""
    ing_text = " ".join(canonical_ingredients).lower()
    flags = {}
    for allergen_col, keywords in ALLERGEN_KEYWORDS.items():
        flags[allergen_col] = any(
            re.search(rf"\b{re.escape(kw)}\b", ing_text) for kw in keywords
        )
    return flags


def parse_nutrition_column(val) -> list:
    """Parse '[cal, fat, sugar, sodium, protein, sat_fat, carbs]' into 7 floats."""
    if isinstance(val, list):
        parsed = val
    elif isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
        except Exception:
            parsed = [float(x.strip()) for x in val.strip("[]").split(",")]
    else:
        return [0.0] * 7

    if len(parsed) < 7:
        parsed = list(parsed) + [0.0] * (7 - len(parsed))
    return [float(x) for x in parsed[:7]]


def generate_rich_sample_dataset() -> tuple:
    """
    Generates a rich, realistic culinary dataset of diverse recipes
    and interactions when raw Kaggle CSV files are not yet present.
    """
    sample_recipes = [
        {
            "id": 1001,
            "name": "Pan-Seared Lemon Garlic Chicken",
            "minutes": 25,
            "nutrition": [380.0, 18.0, 2.0, 14.0, 64.0, 12.0, 3.0],
            "ingredients": ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper", "fresh parsley"],
            "steps": [
                "Season chicken breast with salt and black pepper.",
                "Heat olive oil in a skillet over medium-high heat and sear chicken for 6 minutes per side.",
                "Add minced garlic and lemon juice to the pan, garnish with fresh parsley, and serve."
            ]
        },
        {
            "id": 1002,
            "name": "Classic Spaghetti Aglio e Olio",
            "minutes": 15,
            "nutrition": [420.0, 16.0, 1.0, 8.0, 12.0, 3.0, 62.0],
            "ingredients": ["spaghetti", "garlic", "olive oil", "red pepper flake", "fresh parsley", "parmesan cheese", "salt"],
            "steps": [
                "Boil spaghetti in salted water until al dente.",
                "In a large pan, gently sauté sliced garlic and red pepper flakes in olive oil until golden.",
                "Toss drained pasta in the flavored oil, stir in chopped parsley, and top with grated parmesan."
            ]
        },
        {
            "id": 1003,
            "name": "Quick Vegetable Fried Rice",
            "minutes": 20,
            "nutrition": [340.0, 9.0, 3.0, 24.0, 8.0, 2.0, 56.0],
            "ingredients": ["cooked rice", "egg", "soy sauce", "sesame oil", "green onion", "garlic", "carrot", "pea"],
            "steps": [
                "Scramble eggs in a hot wok with sesame oil and set aside.",
                "Stir fry garlic, diced carrot, and peas until crisp-tender.",
                "Add cold cooked rice and soy sauce, tossing continuously over high heat. Mix in scrambled eggs and sliced green onion."
            ]
        },
        {
            "id": 1004,
            "name": "Creamy Tomato Basil Penne",
            "minutes": 30,
            "nutrition": [490.0, 22.0, 6.0, 19.0, 15.0, 11.0, 58.0],
            "ingredients": ["penne pasta", "canned tomato", "heavy cream", "garlic", "olive oil", "fresh basil", "parmesan cheese", "salt", "black pepper"],
            "steps": [
                "Cook penne in boiling salted water.",
                "Simmer crushed canned tomatoes with sautéed garlic and olive oil for 15 minutes.",
                "Stir in heavy cream and fresh basil leaves, toss with penne, and finish with parmesan."
            ]
        },
        {
            "id": 1005,
            "name": "Mediterranean Chickpea Salad",
            "minutes": 10,
            "nutrition": [290.0, 12.0, 4.0, 15.0, 11.0, 2.0, 35.0],
            "ingredients": ["chickpea", "cucumber", "cherry tomato", "red onion", "olive oil", "lemon juice", "feta cheese", "oregano", "salt"],
            "steps": [
                "Rinse and drain canned chickpeas.",
                "Chop cucumber, cherry tomatoes, and red onion into uniform bite-sized pieces.",
                "Whisk olive oil, lemon juice, salt, and oregano. Combine with vegetables and crumbled feta cheese."
            ]
        },
        {
            "id": 1006,
            "name": "Garlic Butter Shrimp Scampi",
            "minutes": 15,
            "nutrition": [310.0, 18.0, 1.0, 26.0, 32.0, 9.0, 5.0],
            "ingredients": ["shrimp", "butter", "garlic", "lemon juice", "white wine", "fresh parsley", "salt", "black pepper", "red pepper flake"],
            "steps": [
                "Melt butter in a skillet over medium heat.",
                "Add minced garlic and cook for 1 minute until fragrant.",
                "Add peeled shrimp, seasoning with salt, pepper, and red pepper flakes. Cook for 2-3 minutes per side until pink.",
                "Deglaze with lemon juice and white wine, sprinkle fresh parsley, and serve immediately."
            ]
        },
        {
            "id": 1007,
            "name": "Hearty Beef and Black Bean Chili",
            "minutes": 45,
            "nutrition": [520.0, 20.0, 7.0, 32.0, 42.0, 7.0, 44.0],
            "ingredients": ["ground beef", "black bean", "canned tomato", "onion", "garlic", "chili powder", "cumin", "olive oil", "salt"],
            "steps": [
                "Brown ground beef with diced onion and garlic in olive oil.",
                "Add chili powder, ground cumin, and salt, stirring until fragrant.",
                "Pour in diced tomatoes and rinsed black beans. Simmer covered on low heat for 35 minutes."
            ]
        },
        {
            "id": 1008,
            "name": "Avocado Egg Breakfast Toast",
            "minutes": 8,
            "nutrition": [260.0, 14.0, 2.0, 11.0, 12.0, 3.0, 22.0],
            "ingredients": ["bread", "avocado", "egg", "salt", "black pepper", "red pepper flake", "olive oil"],
            "steps": [
                "Toast bread slices until golden brown and crispy.",
                "Mash ripe avocado with a pinch of salt and black pepper, spreading generously onto toast.",
                "Fry or poach an egg to desired doneness, place on avocado toast, and garnish with red pepper flakes and olive oil."
            ]
        },
        {
            "id": 1009,
            "name": "Thai Basil Chicken Stir-Fry",
            "minutes": 18,
            "nutrition": [360.0, 14.0, 3.0, 28.0, 44.0, 3.0, 12.0],
            "ingredients": ["chicken breast", "thai basil", "garlic", "thai chili", "soy sauce", "fish sauce", "vegetable oil", "sugar"],
            "steps": [
                "Pound garlic and thai chilis into a coarse paste.",
                "Heat vegetable oil in a hot wok, fry the garlic-chili paste until aromatic.",
                "Add thinly sliced chicken breast, stir-frying until cooked through.",
                "Season with soy sauce, fish sauce, and sugar. Fold in fresh thai basil leaves until wilted."
            ]
        },
        {
            "id": 1010,
            "name": "Baked Honey Mustard Salmon",
            "minutes": 20,
            "nutrition": [410.0, 22.0, 8.0, 16.0, 38.0, 4.0, 9.0],
            "ingredients": ["salmon fillet", "dijon mustard", "honey", "garlic", "olive oil", "lemon juice", "salt", "black pepper"],
            "steps": [
                "Preheat oven to 400°F (200°C) and line a baking sheet with foil.",
                "Whisk together dijon mustard, honey, minced garlic, olive oil, and lemon juice.",
                "Place salmon fillets on sheet, brush liberally with honey mustard glaze, season with salt and pepper.",
                "Bake for 12-15 minutes until salmon flakes easily with a fork."
            ]
        },
        {
            "id": 1011,
            "name": "Crispy Tofu and Peanut Noodle Bowl",
            "minutes": 25,
            "nutrition": [460.0, 21.0, 6.0, 25.0, 18.0, 3.0, 52.0],
            "ingredients": ["tofu", "peanut butter", "soy sauce", "sesame oil", "lime juice", "garlic", "noodle", "green onion"],
            "steps": [
                "Press tofu, cut into cubes, and pan-fry in sesame oil until golden and crispy.",
                "Boil noodles according to package instructions.",
                "Whisk peanut butter, warm water, soy sauce, lime juice, and minced garlic into a smooth sauce.",
                "Toss noodles and crispy tofu in peanut sauce, topping with chopped green onion."
            ]
        },
        {
            "id": 1012,
            "name": "Loaded Cheddar Potato Soup",
            "minutes": 35,
            "nutrition": [480.0, 26.0, 4.0, 34.0, 14.0, 16.0, 48.0],
            "ingredients": ["potato", "cheddar cheese", "bacon", "onion", "butter", "all-purpose flour", "milk", "sour cream", "green onion"],
            "steps": [
                "Cook diced bacon in a Dutch oven until crisp, remove and reserve fat.",
                "Sauté diced onion in bacon fat and butter, then whisk in flour to make a light roux.",
                "Gradually whisk in milk, bring to a gentle simmer, and add cubed potatoes.",
                "Simmer until potatoes are tender, then stir in sharp cheddar cheese and sour cream. Top with bacon and green onion."
            ]
        },
        {
            "id": 1013,
            "name": "Moroccan Spiced Lentil Stew",
            "minutes": 40,
            "nutrition": [330.0, 6.0, 5.0, 18.0, 19.0, 1.0, 53.0],
            "ingredients": ["brown lentil", "canned tomato", "onion", "carrot", "garlic", "cumin", "cinnamon", "ginger", "vegetable broth", "spinach"],
            "steps": [
                "Sauté diced onion, carrot, and garlic in a pot until softened.",
                "Stir in cumin, cinnamon, and minced ginger.",
                "Add lentils, canned tomatoes, and vegetable broth. Simmer for 30 minutes until lentils are soft.",
                "Stir in fresh baby spinach leaves until wilted and serve warm."
            ]
        },
        {
            "id": 1014,
            "name": "Simple French Crepes",
            "minutes": 20,
            "nutrition": [210.0, 8.0, 4.0, 6.0, 7.0, 4.0, 26.0],
            "ingredients": ["all-purpose flour", "milk", "egg", "butter", "sugar", "salt"],
            "steps": [
                "Whisk flour, milk, eggs, melted butter, sugar, and a pinch of salt until smooth.",
                "Heat a lightly buttered nonstick pan over medium heat.",
                "Pour a thin layer of batter, tilting the pan to coat evenly.",
                "Cook for 1-2 minutes until golden, flip, and cook for 30 seconds more."
            ]
        },
        {
            "id": 1015,
            "name": "Zesty Guacamole Dip",
            "minutes": 10,
            "nutrition": [180.0, 16.0, 1.0, 8.0, 2.0, 2.0, 9.0],
            "ingredients": ["avocado", "lime juice", "red onion", "roma tomato", "jalapeno", "fresh cilantro", "garlic", "salt"],
            "steps": [
                "Cut ripe avocados in half, remove pits, and scoop flesh into a bowl.",
                "Coarsely mash with a fork, incorporating fresh lime juice and salt.",
                "Fold in finely diced red onion, seeded jalapeno, roma tomato, minced garlic, and chopped cilantro."
            ]
        }
    ]

    # Generate additional combinatorial recipes to provide a robust corpus (100+ recipes)
    bases = [
        ("Chicken", ["chicken breast", "olive oil", "garlic", "salt", "black pepper"]),
        ("Penne", ["penne pasta", "olive oil", "garlic", "salt", "parmesan cheese"]),
        ("Beef", ["ground beef", "onion", "garlic", "salt", "black pepper"]),
        ("Tofu", ["tofu", "sesame oil", "soy sauce", "garlic", "green onion"]),
        ("Salmon", ["salmon fillet", "olive oil", "lemon juice", "salt", "black pepper"]),
        ("Shrimp", ["shrimp", "butter", "garlic", "lemon juice", "salt"]),
        ("Rice", ["cooked rice", "vegetable oil", "garlic", "egg", "green onion"]),
        ("Lentil", ["brown lentil", "onion", "garlic", "carrot", "olive oil"])
    ]
    sauces = [
        ("Tomato Basil", ["canned tomato", "fresh basil", "oregano"]),
        ("Lemon Pepper", ["lemon juice", "black pepper", "fresh parsley"]),
        ("Creamy Garlic", ["heavy cream", "butter", "parmesan cheese"]),
        ("Spicy Chili", ["chili powder", "cumin", "red pepper flake"]),
        ("Ginger Teriyaki", ["soy sauce", "ginger", "sugar", "sesame seed"]),
        ("Mediterranean Herb", ["cherry tomato", "cucumber", "feta cheese", "oregano"])
    ]

    extra_id = 2000
    for base_name, base_ings in bases:
        for sauce_name, sauce_ings in sauces:
            combined_ings = list(dict.fromkeys(base_ings + sauce_ings))
            recipe_name = f"{sauce_name} {base_name}"
            mins = 15 + (extra_id % 45)
            cals = 250.0 + (extra_id % 400)
            prot = 15.0 + (extra_id % 45)
            fat = 8.0 + (extra_id % 20)
            carb = 10.0 + (extra_id % 50)
            sample_recipes.append({
                "id": extra_id,
                "name": recipe_name,
                "minutes": mins,
                "nutrition": [cals, fat, 4.0, 15.0, prot, 5.0, carb],
                "ingredients": combined_ings,
                "steps": [
                    f"Prepare and season the {base_name.lower()} ingredients.",
                    f"Combine with the {sauce_name.lower()} sauce in a pan over medium heat.",
                    "Simmer for 10-15 minutes until thoroughly heated and flavors meld. Serve warm."
                ]
            })
            extra_id += 1

    # Generate synthetic interactions
    np.random.seed(42)
    users = [f"user_{i}" for i in range(1, 201)]
    interactions = []
    for r in sample_recipes:
        n_reviews = np.random.randint(5, 50)
        for _ in range(n_reviews):
            u = np.random.choice(users)
            rating = float(np.random.choice([3, 4, 4.5, 5, 5], p=[0.05, 0.15, 0.20, 0.35, 0.25]))
            interactions.append({
                "user_id": u,
                "recipe_id": r["id"],
                "rating": rating,
                "date": "2023-01-01"
            })

    df_recipes = pd.DataFrame(sample_recipes)
    df_interactions = pd.DataFrame(interactions)
    return df_recipes, df_interactions


def _canon_allergen_chunk(ing_lists):
    """Worker: canonicalize ingredient lists and tag allergens for one chunk of recipes."""
    canon = [[clean_ingredient_string(item) for item in lst] for lst in ing_lists]
    return canon, [check_allergens(c) for c in canon]


def default_build_workers() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def build_artifacts(raw_recipes_path: Path, raw_interactions_path: Path, artifacts_dir: Path, workers: int = 1):
    """Main pipeline for offline data engineering and indexing."""
    print("=" * 70)
    print("Starting Offline Data Engineering & Indexing Pipeline")
    print("=" * 70)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    use_sample = False
    if not raw_recipes_path.exists() or not raw_interactions_path.exists():
        print(f"[*] Raw Kaggle files not found at:\n    {raw_recipes_path}\n    {raw_interactions_path}")
        print("[*] Generating rich synthetic seed dataset for initial indexing & testing...")
        df_recipes_raw, df_interactions = generate_rich_sample_dataset()
        use_sample = True
    else:
        print(f"[*] Loading raw recipes from: {raw_recipes_path}")
        df_recipes_raw = pd.read_csv(raw_recipes_path)
        print(f"[*] Loading raw interactions from: {raw_interactions_path}")
        df_interactions = pd.read_csv(raw_interactions_path)

    print(f"[*] Raw recipes count: {len(df_recipes_raw)}")
    print(f"[*] Raw interactions count: {len(df_interactions)}")

    # 1. Structural Filtering
    print("[*] Applying Structural Filtering (0 < minutes <= 1440, >= 2 ingredients, non-empty steps)...")
    if "minutes" in df_recipes_raw.columns:
        df = df_recipes_raw[(df_recipes_raw["minutes"] > 0) & (df_recipes_raw["minutes"] <= 1440)].copy()
    else:
        df = df_recipes_raw.copy()

    # Parse ingredients and steps if stored as stringified python lists
    def parse_list_col(x):
        if isinstance(x, list):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except Exception:
                return [i.strip() for i in x.strip("[]'\"").split(",") if i.strip()]
        return []

    df["ingredients"] = df["ingredients"].apply(parse_list_col)
    df["steps"] = df["steps"].apply(parse_list_col)

    import string as _string
    df["name"] = df["name"].fillna("").astype(str).apply(lambda n: _string.capwords(" ".join(n.split())))
    df = df[df["name"].str.len() > 0].copy()
    df["steps"] = df["steps"].apply(lambda st: [x.strip()[:1].upper() + x.strip()[1:] for x in st if str(x).strip()])
    df = df.drop_duplicates(subset="id").copy()
    df = df[df["ingredients"].apply(len) >= 2].copy()
    df = df[df["steps"].apply(len) >= 1].copy()

    # 2. Nutritional Unpacking
    print("[*] Unpacking nutrition vector into 7 explicit float32 columns...")
    nutri_cols = [
        "calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
        "protein_pdv", "saturated_fat_pdv", "carbs_pdv"
    ]
    parsed_nutri = np.array(df["nutrition"].apply(parse_nutrition_column).tolist(), dtype=np.float32)
    for idx, col in enumerate(nutri_cols):
        df[col] = parsed_nutri[:, idx]

    # Filter calories (0 < calories <= 5000)
    df = df[(df["calories"] > 0) & (df["calories"] <= 5000)].reset_index(drop=True)
    print(f"[*] Recipes surviving structural & nutritional filters: {len(df)}")

    # 3. Ingredient Canonicalization
    print("[*] Canonicalizing ingredients and generating integer vocabulary...")
    canonical_ingredient_lists = []
    vocab_counter = {}

    ing_lists = df["ingredients"].tolist()
    chunks = [ing_lists[i:i + 5000] for i in range(0, len(ing_lists), 5000)]
    if workers > 1 and len(chunks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        print(f"[*] Canonicalizing + allergen tagging on {workers} worker processes...")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_canon_allergen_chunk, chunks))
    else:
        parts = [_canon_allergen_chunk(c) for c in chunks]
    canonical_ingredient_lists = [c for canon, _ in parts for c in canon]
    allergen_records = [a for _, al in parts for a in al]
    for cleaned in canonical_ingredient_lists:
        for c in set(cleaned):
            vocab_counter[c] = vocab_counter.get(c, 0) + 1

    df["ingredients_canonical"] = canonical_ingredient_lists

    # Sort vocabulary alphabetically for deterministic IDs
    sorted_vocab = sorted(vocab_counter.keys())
    name_to_id = {name: idx for idx, name in enumerate(sorted_vocab)}
    id_to_name = {idx: name for idx, name in enumerate(sorted_vocab)}
    N_recipes = len(df)
    V_size = len(sorted_vocab)
    print(f"[*] Total unique canonical ingredients in vocabulary: {V_size}")

    # Map recipe ingredients to list of integer IDs
    df["ingredient_ids"] = df["ingredients_canonical"].apply(
        lambda items: [name_to_id[i] for i in items if i in name_to_id]
    )

    # 4. Deterministic Allergen Tagging
    print("[*] Deterministic Allergen bitmask tagging...")
    allergen_df = pd.DataFrame(allergen_records)
    for col in allergen_df.columns:
        df[col] = allergen_df[col].astype(bool)

    # 5. Popularity Aggregation (Bayesian average rating)
    print("[*] Aggregating interactions and computing Bayesian Popularity scores (m=10)...")
    if not df_interactions.empty and "rating" in df_interactions.columns:
        df_interactions = df_interactions[df_interactions["rating"] > 0]
    if not df_interactions.empty and "recipe_id" in df_interactions.columns:
        agg = df_interactions.groupby("recipe_id")["rating"].agg(["count", "mean"]).reset_index()
        agg.columns = ["id", "review_count", "mean_rating"]
        C = float(df_interactions["rating"].mean())
    else:
        agg = pd.DataFrame({"id": df["id"], "review_count": 10, "mean_rating": 4.5})
        C = 4.5

    df = df.merge(agg, on="id", how="left")
    df["review_count"] = df["review_count"].fillna(0).astype(np.int32)
    df["mean_rating"] = df["mean_rating"].fillna(C).astype(np.float32)

    m = 10.0
    v = df["review_count"].values
    R = df["mean_rating"].values
    df["popularity_score"] = ((v * R + m * C) / (v + m)).astype(np.float32)

    # 6. Precomputed Index Structures
    print("[*] Constructing Inverted Ingredient Index...")
    inverted_index = {idx: [] for idx in range(V_size)}
    for row_idx, ing_ids in enumerate(df["ingredient_ids"]):
        for ing_id in set(ing_ids):
            inverted_index[ing_id].append(row_idx)

    # Convert lists to int32 numpy arrays for fast vectorized candidate retrieval
    for ing_id in inverted_index:
        inverted_index[ing_id] = np.array(inverted_index[ing_id], dtype=np.int32)

    # 7. Global IDF Lookup Table
    print("[*] Computing Global Smooth IDF lookup dictionary...")
    idf_dictionary = {}
    idf_values_list = []
    for ing_name, ing_id in name_to_id.items():
        df_count = len(inverted_index[ing_id])
        # Smooth IDF formulation: ln(N / (1 + df)) + 1.0
        idf_val = float(math.log(N_recipes / (1.0 + df_count)) + 1.0)
        idf_dictionary[ing_id] = idf_val
        idf_values_list.append(idf_val)

    # Rarity tiers: occurrence-weighted 33rd / 66th percentiles of IDF, so each tier covers
    # roughly one third of all ingredient slots across recipes (not one third of vocabulary
    # entries, which would be dominated by thousands of one-off ingredient strings).
    idf_arr = np.array([idf_dictionary[i] for i in range(V_size)])
    cnt_arr = np.array([len(inverted_index[i]) for i in range(V_size)], dtype=np.float64)
    ordr = np.argsort(idf_arr, kind="stable")
    cum = np.cumsum(cnt_arr[ordr]) / cnt_arr.sum()
    q33 = float(idf_arr[ordr][np.searchsorted(cum, 0.33)])
    q66 = float(idf_arr[ordr][np.searchsorted(cum, 0.66)])
    print(f"[*] IDF Rarity Tiers (occurrence-weighted): Q33={q33:.2f}, Q66={q66:.2f}")

    # Build autocomplete items for ingredient_vocab.json
    autocomplete_list = []
    for ing_name, ing_id in name_to_id.items():
        cnt = len(inverted_index[ing_id])
        idf_val = idf_dictionary[ing_id]
        if idf_val <= q33:
            tier = "Common Staple"
        elif idf_val <= q66:
            tier = "Standard Ingredient"
        else:
            tier = "Specialty Ingredient"

        autocomplete_list.append({
            "id": ing_id,
            "name": ing_name,
            "recipe_count": cnt,
            "idf": round(idf_val, 2),
            "tier": tier
        })

    # Sort autocomplete list by recipe frequency (most common first)
    autocomplete_list.sort(key=lambda x: x["recipe_count"], reverse=True)

    vocab_artifact = {
        "metadata": {
            "total_recipes": N_recipes,
            "vocabulary_size": V_size,
            "q33_idf": round(q33, 4),
            "q66_idf": round(q66, 4)
        },
        "name_to_id": name_to_id,
        "id_to_name": {str(k): v for k, v in id_to_name.items()},
        "autocomplete": autocomplete_list
    }

    # 8. Baseline 1: TF-IDF over ingredient-level terms (each canonical ingredient is one term)
    print("[*] Fitting Baseline 1 TF-IDF model (ingredient-level terms)...")
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfTransformer
    id_lists = df["ingredient_ids"].tolist()
    rows = np.repeat(np.arange(len(id_lists)), [len(x) for x in id_lists])
    cols = np.concatenate([np.asarray(x, dtype=np.int64) for x in id_lists])
    inc = sparse.csr_matrix((np.ones(cols.size, dtype=np.float32), (rows, cols)), shape=(len(id_lists), V_size))
    inc.sum_duplicates()
    inc.data[:] = 1.0
    transformer = TfidfTransformer(norm="l2", smooth_idf=True)
    tfidf_matrix = transformer.fit_transform(inc).tocsr()
    tfidf_artifact = {
        "vectorizer": None,
        "tfidf_matrix": tfidf_matrix,
        "idf": transformer.idf_.astype(np.float32),
    }

    # 9. Save Artifacts
    print("[*] Serializing artifacts to disk...")
    # Clean dataframe columns for export
    clean_cols = [
        "id", "name", "minutes", "steps", "ingredients", "ingredients_canonical",
        "ingredient_ids", "calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
        "protein_pdv", "saturated_fat_pdv", "carbs_pdv", "contains_dairy",
        "contains_gluten", "contains_nuts", "contains_eggs", "contains_shellfish",
        "contains_soy", "review_count", "mean_rating", "popularity_score"
    ]
    df_clean = df[clean_cols].copy()

    recipes_parquet_path = artifacts_dir / "recipes_clean.parquet"
    recipes_pkl_path = artifacts_dir / "recipes_clean.pkl"
    inverted_index_path = artifacts_dir / "inverted_index.pkl"
    idf_dict_path = artifacts_dir / "idf_dictionary.pkl"
    tfidf_path = artifacts_dir / "tfidf_baseline.pkl"
    vocab_json_path = artifacts_dir / "ingredient_vocab.json"

    # Save pickle first (guaranteed zero DLL dependency)
    df_clean.to_pickle(recipes_pkl_path)
    try:
        df_clean.to_parquet(recipes_parquet_path, engine="pyarrow", index=False)
        print(f"[OK] Saved: {recipes_parquet_path} ({os.path.getsize(recipes_parquet_path):,} bytes)")
    except Exception as e:
        print(f"[WARN] Parquet save skipped ({e}), relying on {recipes_pkl_path}")
    with open(inverted_index_path, "wb") as f:
        pickle.dump(inverted_index, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(idf_dict_path, "wb") as f:
        pickle.dump(idf_dictionary, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(tfidf_path, "wb") as f:
        pickle.dump(tfidf_artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(vocab_json_path, "w", encoding="utf-8") as f:
        json.dump(vocab_artifact, f, indent=2)

    print(f"[OK] Saved: {recipes_parquet_path} ({os.path.getsize(recipes_parquet_path):,} bytes)")
    print(f"[OK] Saved: {inverted_index_path} ({os.path.getsize(inverted_index_path):,} bytes)")
    print(f"[OK] Saved: {idf_dict_path} ({os.path.getsize(idf_dict_path):,} bytes)")
    print(f"[OK] Saved: {tfidf_path} ({os.path.getsize(tfidf_path):,} bytes)")
    print(f"[OK] Saved: {vocab_json_path} ({os.path.getsize(vocab_json_path):,} bytes)")
    print("=" * 70)
    print("Data Engineering & Indexing Pipeline completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build offline artifacts for Pantry Constraint Solver")
    parser.add_argument("--recipes", type=str, default="data_raw/RAW_recipes.csv")
    parser.add_argument("--interactions", type=str, default="data_raw/RAW_interactions.csv")
    parser.add_argument("--artifacts", type=str, default="artifacts")
    parser.add_argument("--workers", type=int, default=default_build_workers(),
                        help="parallel worker processes for ingredient cleaning (1 = single process)")
    args = parser.parse_args()

    build_artifacts(
        raw_recipes_path=Path(args.recipes),
        raw_interactions_path=Path(args.interactions),
        artifacts_dir=Path(args.artifacts),
        workers=args.workers
    )
