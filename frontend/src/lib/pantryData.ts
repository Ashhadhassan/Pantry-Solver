/**
 * Quick-pick pantry shelves. Every name is a canonical ingredient in the Food.com vocabulary
 * (artifacts/ingredient_vocab.json), so it always resolves on the backend.
 */

export interface Shelf {
  label: string;
  icon: string;
  items: string[];
}

export const SHELVES: Record<string, Shelf> = {
  produce: {
    label: "Produce",
    icon: "🥬",
    items: ["avocado", "carrot", "cherry tomato", "cucumber", "green onion", "jalapeno", "onion", "pea",
      "potato", "red onion", "roma tomato", "spinach", "tomato"],
  },
  proteins: {
    label: "Proteins",
    icon: "🥩",
    items: ["bacon", "beef", "black bean", "lentils", "chicken breast", "chickpea", "egg", "salmon fillet",
      "shrimp", "tofu"],
  },
  dairy: {
    label: "Dairy",
    icon: "🧀",
    items: ["butter", "cheddar cheese", "feta cheese", "heavy cream", "milk", "parmesan cheese", "sour cream"],
  },
  grains: {
    label: "Grains",
    icon: "🌾",
    items: ["bread", "flour", "noodle", "penne pasta", "rice", "spaghetti"],
  },
  seasonings: {
    label: "Seasonings & oils",
    icon: "🫒",
    items: ["basil", "black pepper", "chili powder", "cilantro", "cinnamon", "cumin", "dijon mustard",
      "fish sauce", "garlic", "ginger", "honey", "lemon juice", "lime juice", "olive oil", "oregano", "parsley",
      "peanut butter", "red pepper flake", "salt", "sesame oil", "sesame seed", "soy sauce", "sugar",
      "thai basil", "red chile", "vegetable broth", "vegetable oil", "white wine"],
  },
};

export const SHELF_ITEM_COUNT = Object.values(SHELVES).reduce((n, s) => n + s.items.length, 0);

export const COMMON_STAPLES = ["salt", "black pepper", "olive oil", "garlic", "onion", "egg"];

export const SAMPLE_PANTRIES: { name: string; items: string[] }[] = [
  { name: "Lemon garlic chicken", items: ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"] },
  { name: "Aglio e olio", items: ["spaghetti", "garlic", "olive oil", "red pepper flake", "parmesan cheese", "salt"] },
  { name: "Veggie fried rice", items: ["rice", "egg", "soy sauce", "sesame oil", "green onion", "garlic", "carrot", "pea"] },
  { name: "Chickpea salad", items: ["chickpea", "cucumber", "cherry tomato", "red onion", "olive oil", "lemon juice", "feta cheese"] },
  { name: "Garlic butter shrimp", items: ["shrimp", "butter", "garlic", "lemon juice", "salt", "black pepper", "parsley"] },
];
