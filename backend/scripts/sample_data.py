"""
Small synthetic Food.com-shaped dataset (recipes + interactions).

Used only when data_raw/RAW_recipes.csv and RAW_interactions.csv are missing, so the
pipeline, API and tests can still run end to end without the Kaggle download.
"""

from typing import Tuple

import numpy as np
import pandas as pd


def generate_sample_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (recipes, interactions) DataFrames with the raw Food.com column layout."""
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
