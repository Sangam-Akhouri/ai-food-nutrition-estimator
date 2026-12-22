"""
AI Computer Vision, Food Recognition & Follow-Up Nutritionist Q&A Module.

Includes automatic retry + fallback across Gemini models so temporary
503 "high demand" spikes never break a live demo.
"""

from __future__ import annotations

import json
import time
from typing import Any

from PIL import Image

from src.nutrition_engine import enrich_and_calculate_items

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"]

DEMO_MEALS: dict[str, dict[str, Any]] = {
    "Indian Thali (Rice, Dal, Sabzi & Roti)": {
        "meal_title": "Traditional Indian Thali (Rice, Dal & Sabzi)",
        "dietary_tags": ["Vegetarian", "Balanced Home Meal"],
        "health_tip": "Solid everyday Indian thali combining complex carbs and plant protein. Adding a small bowl of curd or extra dal boosts protein.",
        "smart_swaps": [
            "Swap half the white rice for brown rice or 1 extra katori of dal to increase fiber and protein.",
            "Add a bowl of plain curd or raita (+3.5g protein and gut-friendly probiotics).",
            "Keep sabzi oil light to maintain a healthy fat ratio."
        ],
        "items": [
            {"name": "Steamed White Rice", "portion_description": "1 medium bowl", "estimated_grams": 180, "confidence": 0.96},
            {"name": "Dal Tadka", "portion_description": "1 katori", "estimated_grams": 150, "confidence": 0.94},
            {"name": "Mixed Vegetable Sabzi", "portion_description": "1 katori", "estimated_grams": 120, "confidence": 0.91},
            {"name": "Chapati", "portion_description": "2 medium rotis", "estimated_grams": 70, "confidence": 0.95},
            {"name": "Cucumber Salad", "portion_description": "1 small side", "estimated_grams": 60, "confidence": 0.89},
        ],
    },
    "South Indian Breakfast (Masala Dosa & Sambar)": {
        "meal_title": "Masala Dosa with Sambar & Coconut Chutney",
        "dietary_tags": ["Vegetarian", "Gluten-Free", "Fermented"],
        "health_tip": "Fermented dosa batter supports digestion, while sambar supplies lentils and vegetables.",
        "smart_swaps": [
            "Ask for less oil/ghee on the dosa to cut ~60-80 kcal of extra fat.",
            "Double up on sambar instead of coconut chutney for higher protein and lower saturated fat."
        ],
        "items": [
            {"name": "Masala Dosa", "portion_description": "1 large dosa", "estimated_grams": 200, "confidence": 0.97},
            {"name": "Sambar", "portion_description": "1 bowl", "estimated_grams": 150, "confidence": 0.93},
            {"name": "Coconut Chutney", "portion_description": "2 tablespoons", "estimated_grams": 40, "confidence": 0.90},
        ],
    },
    "High-Protein Plate (Grilled Salmon & Veggies)": {
        "meal_title": "Grilled Salmon with Roasted Carrots & Asparagus",
        "dietary_tags": ["High-Protein", "Low-Carb", "Gluten-Free"],
        "health_tip": "Rich in omega-3 fatty acids and lean protein with very low refined carbohydrates.",
        "smart_swaps": [
            "Add a small portion of quinoa or brown rice if you need extra energy before a workout.",
            "Squeeze fresh lemon over the salmon for vitamin C and better iron absorption."
        ],
        "items": [
            {"name": "Grilled Salmon", "portion_description": "1 medium fillet", "estimated_grams": 160, "confidence": 0.96},
            {"name": "Steamed Asparagus", "portion_description": "8-10 spears", "estimated_grams": 90, "confidence": 0.94},
            {"name": "Roasted Carrots", "portion_description": "1 small serving", "estimated_grams": 85, "confidence": 0.92},
        ],
    },
}

VISION_PROMPT = """
You are an AI Computer Vision food recognition and nutrition estimation system.
Analyze the uploaded food photograph carefully.

Tasks:
1. Identify EVERY distinct food item visible on the plate or bowl (e.g., Steamed White Rice, Dal Tadka, Butter Naan, Paneer Sabzi, Gulab Jamun, Salad).
2. Estimate the realistic portion size in both a household description (e.g., "1 bowl", "2 rotis", "1 katori") and grams.
3. Estimate approximate calories (kcal), protein (g), carbohydrates (g), fat (g), and fiber (g) for that estimated portion.
4. Provide a confidence score between 0.0 and 1.0 and list any common allergens (e.g., "Dairy", "Gluten", "Nuts", "Egg", "Fish") for each item.
5. Provide 2-3 short dietary tags (e.g., "Vegetarian", "High-Protein", "High-Carb"), one concise general nutrition observation, and 2-3 practical healthier swap suggestions.

Return ONLY valid JSON matching this exact schema (no markdown fences, no extra text):
{
  "meal_title": "Short descriptive name of the meal",
  "dietary_tags": ["Vegetarian", "Balanced"],
  "health_tip": "One concise general nutrition insight",
  "smart_swaps": [
    "Practical swap suggestion 1",
    "Practical swap suggestion 2"
  ],
  "items": [
    {
      "name": "Food Item Name",
      "portion_description": "e.g., 1 medium bowl",
      "estimated_grams": 150,
      "confidence": 0.92,
      "allergens": ["Dairy"],
      "calories": 195,
      "protein_g": 4.0,
      "carbs_g": 42.0,
      "fat_g": 0.5,
      "fiber_g": 0.6
    }
  ]
}
If the image does not contain food, return {"meal_title": "No Food Detected", "dietary_tags": [], "health_tip": "Please upload a clear photo of a meal.", "smart_swaps": [], "items": []}.
"""


def get_demo_analysis(meal_key: str) -> dict[str, Any]:
    """Return a pre-built demo meal analysis using the local nutrition database."""
    selected = DEMO_MEALS[meal_key]
    items = enrich_and_calculate_items(selected["items"])
    return {
        "meal_title": selected["meal_title"],
        "dietary_tags": selected.get("dietary_tags", []),
        "health_tip": selected["health_tip"],
        "smart_swaps": selected.get("smart_swaps", []),
        "items": items,
        "mode": "Offline Demo Mode (Local Nutrition DB)",
    }


def _clean_json_text(raw_text: str) -> str:
    """Strip accidental markdown code fences if present."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for temporary high-demand / rate-limit errors."""
    msg = str(exc).upper()
    return any(tok in msg for tok in ("503", "UNAVAILABLE", "HIGH DEMAND", "429", "RESOURCE_EXHAUSTED"))


def _generate_with_fallback(
    client: Any,
    contents: Any,
    preferred_model: str,
    config: Any = None,
) -> tuple[Any, str]:
    """
    Call Gemini with automatic retry and fallback across models so temporary
    503 high-demand spikes don't interrupt a live demo.
    """
    candidates = [preferred_model] + [m for m in FALLBACK_MODELS if m != preferred_model]
    last_exc: Exception | None = None

    for model_id in candidates:
        for attempt in range(2):
            try:
                kwargs: dict[str, Any] = {"model": model_id, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                return client.models.generate_content(**kwargs), model_id
            except Exception as exc:
                last_exc = exc
                if _is_retryable_error(exc):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                # Non-retryable error on this model (e.g. 404), try next fallback model
                break

    assert last_exc is not None
    raise last_exc


def analyze_food_image(
    image: Image.Image,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Send a PIL Image to the Gemini Vision API with auto-retry and model fallback."""
    if not api_key or not api_key.strip():
        raise ValueError("Missing GEMINI_API_KEY. Add your free key in the sidebar or .env file.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    try:
        response, used_model = _generate_with_fallback(
            client=client,
            contents=[image, VISION_PROMPT],
            preferred_model=model_name,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
    finally:
        client.close()

    if not response.text:
        raise RuntimeError("The AI model returned an empty response. Please try another image.")

    parsed = json.loads(_clean_json_text(response.text))
    raw_items = parsed.get("items", [])
    enriched_items = enrich_and_calculate_items(raw_items)

    return {
        "meal_title": parsed.get("meal_title", "Detected Meal"),
        "dietary_tags": parsed.get("dietary_tags", []),
        "health_tip": parsed.get("health_tip", "Balanced portions support steady energy levels."),
        "smart_swaps": parsed.get("smart_swaps", []),
        "items": enriched_items,
        "mode": f"Live AI Vision ({used_model})",
    }


def ask_nutrition_coach(
    question: str,
    meal_title: str,
    summary: dict[str, Any],
    items: list[dict[str, Any]],
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    demo_mode: bool = False,
) -> str:
    """Answer a user's follow-up question about the currently analyzed meal."""
    if demo_mode or not api_key.strip():
        return (
            f"**Offline Coach Summary for {meal_title}:** "
            f"This meal provides roughly **{summary['total_calories']:.0f} kcal** "
            f"({summary['total_protein_g']:.1f}g protein, {summary['total_carbs_g']:.1f}g carbs, "
            f"{summary['total_fat_g']:.1f}g fat, {summary['total_fiber_g']:.1f}g fiber). "
            "To boost protein, pair it with curd, paneer, lentils, or boiled eggs. "
            "Switch to Live AI Vision with your Gemini API key for custom conversational answers!"
        )

    from google import genai

    item_lines = ", ".join(
        f"{i['name']} ({int(i['estimated_grams'])}g, {i['calories']} kcal)" for i in items
    )
    prompt = (
        "You are a helpful, beginner-friendly general nutrition assistant (not a doctor). "
        f"The user just analyzed this meal: {meal_title}. "
        f"Items: {item_lines}. "
        f"Totals: {summary['total_calories']} kcal, {summary['total_protein_g']}g protein, "
        f"{summary['total_carbs_g']}g carbs, {summary['total_fat_g']}g fat, {summary['total_fiber_g']}g fiber. "
        f"Answer the user's question concisely in 3-5 clear bullet points or short sentences. "
        f"Remind them this is general educational guidance, not medical advice if relevant.\n\n"
        f"User question: {question}"
    )

    client = genai.Client(api_key=api_key.strip())
    try:
        response, _ = _generate_with_fallback(
            client=client,
            contents=prompt,
            preferred_model=model_name,
        )
        return response.text or "Sorry, I couldn't generate a response right now."
    finally:
        client.close()
