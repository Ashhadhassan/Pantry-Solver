"""Ingredient canonicalization and allergen tagging rules."""

import pytest

from backend.app.engine.text import clean_ingredient, tag_allergens


@pytest.mark.parametrize("raw, expected", [
    ("Roma Tomatoes (diced)", "roma tomato"),
    ("fresh garlic cloves", "garlic clove"),
    ("couscous", "couscous"),
    ("hummus", "hummus"),
    ("peaches", "peach"),
    ("fresh", "fresh"),  # a lone prep word is kept rather than emptied
])
def test_clean_ingredient(raw, expected):
    assert clean_ingredient(raw) == expected


def test_plant_milks_and_nut_butters_are_not_dairy():
    flags = tag_allergens(["coconut milk", "peanut butter", "banana"])
    assert not flags["contains_dairy"]
    assert flags["contains_nuts"]


def test_real_dairy_is_still_detected_next_to_a_safe_phrase():
    assert tag_allergens(["almond milk", "butter"])["contains_dairy"]


def test_gluten_free_flours_are_not_gluten():
    assert not tag_allergens(["rice flour", "almond flour"])["contains_gluten"]
    assert tag_allergens(["rice flour", "flour"])["contains_gluten"]
