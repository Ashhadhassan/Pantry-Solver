"""
Ingredient text normalization and allergen tagging.

Both run once, offline, inside the artifact build. They live in the engine package so the
rules are importable and testable on their own.
"""

import re
from typing import Dict, List

# Irregular plurals that the suffix rules below would get wrong
PLURAL_MAP = {
    "tomatoes": "tomato", "potatoes": "potato", "onions": "onion", "garlics": "garlic",
    "cloves": "clove", "leaves": "leaf", "berries": "berry", "strawberries": "strawberry",
    "blueberries": "blueberry", "raspberries": "raspberry", "apples": "apple",
    "oranges": "orange", "lemons": "lemon", "limes": "lime", "peppers": "pepper",
    "carrots": "carrot", "mushrooms": "mushroom", "eggs": "egg", "breasts": "breast",
    "thighs": "thigh", "wings": "wing", "beans": "bean", "peas": "pea", "noodles": "noodle",
    "nuts": "nut", "walnuts": "walnut", "almonds": "almond", "cashews": "cashew",
    "pecans": "pecan", "seeds": "seed", "crumbs": "crumb",
}

# Tokens that end in "s" but are already singular
NO_SINGULARIZE = {
    "couscous", "hummus", "molasses", "asparagus", "lemongrass", "watercress", "citrus",
    "swiss", "bass", "cress", "grits", "oats", "hominy", "lentils", "brussels", "gras",
    "bulgur", "harissa", "chorizo", "tahini",
}

# Preparation words dropped from multi-word ingredient names
STOP_PREFIXES = {
    "fresh", "freshly", "chopped", "diced", "sliced", "minced", "crushed", "grated",
    "shredded", "melted", "ground", "dried", "dry", "whole", "organic", "pure",
    "extra-virgin", "virgin", "raw", "cooked", "canned", "frozen", "unsalted", "salted",
    "large", "medium", "small", "lean", "boneless", "skinless", "all-purpose",
}

ALLERGEN_KEYWORDS: Dict[str, List[str]] = {
    "contains_dairy": [
        "milk", "butter", "cheese", "cream", "yogurt", "cheddar", "parmesan", "mozzarella",
        "ghee", "whey", "casein", "sour cream", "ricotta", "heavy cream", "buttermilk",
        "cream cheese",
    ],
    "contains_gluten": [
        "flour", "wheat", "barley", "rye", "bread", "pasta", "noodle", "spaghetti",
        "macaroni", "couscous", "gluten", "soy sauce",
    ],
    "contains_nuts": [
        "peanut", "almond", "walnut", "cashew", "pecan", "pistachio", "hazelnut",
        "macadamia", "pine nut", "peanut butter", "walnuts", "almonds", "cashews", "pecans",
    ],
    "contains_eggs": [
        "egg", "eggs", "egg white", "egg whites", "egg yolk", "egg yolks", "mayonnaise",
    ],
    "contains_shellfish": [
        "shrimp", "crab", "lobster", "prawn", "prawns", "clam", "clams", "mussel", "mussels",
        "oyster", "oysters", "scallop", "scallops", "squid", "shellfish", "crawfish",
        "crayfish", "langoustine", "cockle",
    ],
    "contains_soy": [
        "soy", "soybean", "tofu", "edamame", "miso", "tempeh", "soy milk", "soy sauce", "tamari",
    ],
}

# Phrases that contain an allergen keyword but are not that allergen; removed before matching
ALLERGEN_SAFE_PHRASES: Dict[str, List[str]] = {
    "contains_dairy": [
        "almond milk", "coconut milk", "soy milk", "rice milk", "oat milk", "cashew milk",
        "coconut cream", "cream of tartar", "peanut butter", "almond butter", "cocoa butter",
        "nut butter", "apple butter", "cashew butter", "sunflower butter", "coconut butter",
        "cream of coconut", "dairy free", "non dairy",
    ],
    "contains_gluten": [
        "rice flour", "almond flour", "coconut flour", "corn flour", "potato flour",
        "chickpea flour", "tapioca flour", "gluten free", "rice noodle", "rice pasta",
        "cornflour", "bean flour", "soy flour", "arrowroot flour",
    ],
}

_KEYWORD_PATTERNS = {
    col: [re.compile(rf"\b{re.escape(kw)}\b") for kw in kws]
    for col, kws in ALLERGEN_KEYWORDS.items()
}


def _singularize(token: str) -> str:
    if token in NO_SINGULARIZE:
        return token
    if token in PLURAL_MAP:
        return PLURAL_MAP[token]
    if len(token) > 4:
        if token.endswith("ies"):
            return token[:-3] + "y"
        if token.endswith("es") and token[:-2] in PLURAL_MAP.values():
            return token[:-2]
        if token.endswith("oes"):
            return token[:-2]
        if token.endswith(("ches", "shes", "xes")):
            return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def clean_ingredient(raw: str) -> str:
    """Lower-case, strip notes and punctuation, drop prep words and singularize."""
    s = re.sub(r"\(.*?\)", "", raw.lower().strip())  # 'tomatoes (diced)' -> 'tomatoes'
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    tokens = s.split()
    if len(tokens) > 1:
        tokens = [t for t in tokens if t not in STOP_PREFIXES] or s.split()

    result = " ".join(_singularize(t) for t in tokens).strip()
    return result or raw.lower().strip()


def tag_allergens(canonical_ingredients: List[str]) -> Dict[str, bool]:
    """Keyword-based allergen flags for one recipe's canonical ingredient list."""
    text = " | ".join(canonical_ingredients).lower()
    flags = {}
    for col, patterns in _KEYWORD_PATTERNS.items():
        scrubbed = text
        for phrase in ALLERGEN_SAFE_PHRASES.get(col, []):
            scrubbed = scrubbed.replace(phrase, " ")
        flags[col] = any(p.search(scrubbed) for p in patterns)
    return flags
