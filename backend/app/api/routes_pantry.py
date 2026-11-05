"""
Ingredient Autocomplete API Routes.
Matches Section 5.2 of the System Implementation Document.
"""

from fastapi import APIRouter, Query, Request
from backend.app.schemas import AutocompleteResponse, AutocompleteIngredient

router = APIRouter(prefix="/ingredients", tags=["Ingredients"])


@router.get("/autocomplete", response_model=AutocompleteResponse)
async def autocomplete_ingredients(
    request: Request,
    q: str = Query(..., min_length=1, description="Prefix or search substring"),
    limit: int = Query(15, ge=1, le=100, description="Max results returned")
):
    """
    Returns ranked ingredient autocomplete suggestions matching prefix or substring query.
    """
    vocab_data = request.app.state.vocab_data
    autocomplete_list = vocab_data.get("autocomplete", [])

    q_lower = q.lower().strip()
    matched = []

    # First match prefix matches, then substring matches
    prefix_matches = []
    substring_matches = []

    for item in autocomplete_list:
        name = item["name"]
        if name.startswith(q_lower):
            prefix_matches.append(AutocompleteIngredient(**item))
        elif q_lower in name:
            substring_matches.append(AutocompleteIngredient(**item))

        if len(prefix_matches) >= limit:
            break

    matched = (prefix_matches + substring_matches)[:limit]

    return AutocompleteResponse(
        query=q,
        results=matched
    )
