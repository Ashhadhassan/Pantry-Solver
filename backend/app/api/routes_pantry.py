"""GET /ingredients/autocomplete: prefix matches first, then substring matches."""

from fastapi import APIRouter, Query, Request

from backend.app.schemas import AutocompleteIngredient, AutocompleteResponse

router = APIRouter(prefix="/ingredients", tags=["Ingredients"])


@router.get("/autocomplete", response_model=AutocompleteResponse)
async def autocomplete_ingredients(
    request: Request,
    q: str = Query(..., min_length=1, description="Prefix or substring to search for"),
    limit: int = Query(15, ge=1, le=100, description="Maximum number of results"),
):
    query = q.lower().strip()
    prefix, substring = [], []
    # The vocabulary is sorted by recipe count, so earlier matches are more common ingredients
    for item in request.app.state.vocab_data.get("autocomplete", []):
        name = item["name"]
        if name.startswith(query):
            prefix.append(AutocompleteIngredient(**item))
            if len(prefix) >= limit:
                break
        elif query in name:
            substring.append(AutocompleteIngredient(**item))
    return AutocompleteResponse(query=q, results=(prefix + substring)[:limit])
