"""
Nutrition Calculation, Health Scoring, BMR/TDEE & Exercise Engine.

Provides:
- Local per-100g nutrition DB lookup & fuzzy matching
- Interactive portion-weight scaling
- Atwater macronutrient calorie percentage breakdown
- Explainable Meal Health Score (0-100) + grade
- Mifflin-St Jeor Daily Calorie & Macro Goal calculator
- MET-based Exercise Equivalent calculator
- Printable HTML nutrition report generator
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "nutrition_db.json"


def load_nutrition_db() -> dict[str, dict[str, Any]]:
    """Load the local per-100g nutrition reference database."""
    if not DB_PATH.exists():
        return {}
    with DB_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def match_food_in_db(food_name: str, db: dict[str, dict[str, Any]]) -> str | None:
    """Find the closest matching food item key in the local database."""
    normalized = food_name.strip().lower()
    if normalized in db:
        return normalized
    for key in db:
        if normalized in key or key in normalized:
            return key
    matches = get_close_matches(normalized, list(db.keys()), n=1, cutoff=0.72)
    return matches[0] if matches else None


def scale_nutrition(per_100g: dict[str, float], grams: float) -> dict[str, float]:
    """Scale per-100g nutrition values to a target gram weight."""
    factor = max(grams, 0.0) / 100.0
    return {
        "calories": round(per_100g.get("calories", 0.0) * factor, 1),
        "protein_g": round(per_100g.get("protein", 0.0) * factor, 1),
        "carbs_g": round(per_100g.get("carbs", 0.0) * factor, 1),
        "fat_g": round(per_100g.get("fat", 0.0) * factor, 1),
        "fiber_g": round(per_100g.get("fiber", 0.0) * factor, 1),
    }


def enrich_and_calculate_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Standardize AI-detected items and attach per-100g rates for live slider updates."""
    db = load_nutrition_db()
    enriched: list[dict[str, Any]] = []

    for item in raw_items:
        name = str(item.get("name", "Unknown Food")).strip()
        grams = float(item.get("estimated_grams", 100) or 100)
        grams = max(grams, 10.0)
        portion_label = str(item.get("portion_description", f"{int(grams)}g")).strip()
        confidence = float(item.get("confidence", 0.85) or 0.85)

        db_key = match_food_in_db(name, db)
        if db_key and not item.get("prefer_ai_macros", False):
            ref = db[db_key]
            per_100g = {
                "calories": float(ref["calories"]),
                "protein": float(ref["protein"]),
                "carbs": float(ref["carbs"]),
                "fat": float(ref["fat"]),
                "fiber": float(ref.get("fiber", 0.0)),
            }
            allergens = list(ref.get("allergens", []))
            source = f"Local DB ({db_key.title()})"
        else:
            scale = 100.0 / grams
            per_100g = {
                "calories": round(float(item.get("calories", 0)) * scale, 1),
                "protein": round(float(item.get("protein_g", 0)) * scale, 1),
                "carbs": round(float(item.get("carbs_g", 0)) * scale, 1),
                "fat": round(float(item.get("fat_g", 0)) * scale, 1),
                "fiber": round(float(item.get("fiber_g", 0)) * scale, 1),
            }
            allergens = list(item.get("allergens", []))
            source = "AI Vision Estimate"

        scaled = scale_nutrition(per_100g, grams)
        enriched.append(
            {
                "name": name,
                "portion_description": portion_label,
                "estimated_grams": round(grams, 1),
                "confidence": round(min(max(confidence, 0.0), 1.0), 2),
                "per_100g": per_100g,
                "allergens": allergens,
                "source": source,
                **scaled,
            }
        )

    return enriched


def compute_meal_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate total calories, macros, allergens, and Atwater calorie-percentage split."""
    total_calories = round(sum(i["calories"] for i in items), 1)
    total_protein = round(sum(i["protein_g"] for i in items), 1)
    total_carbs = round(sum(i["carbs_g"] for i in items), 1)
    total_fat = round(sum(i["fat_g"] for i in items), 1)
    total_fiber = round(sum(i["fiber_g"] for i in items), 1)
    total_grams = round(sum(i["estimated_grams"] for i in items), 1)

    protein_kcal = total_protein * 4.0
    carbs_kcal = total_carbs * 4.0
    fat_kcal = total_fat * 9.0
    macro_kcal_sum = protein_kcal + carbs_kcal + fat_kcal

    if macro_kcal_sum > 0:
        protein_pct = round((protein_kcal / macro_kcal_sum) * 100, 1)
        carbs_pct = round((carbs_kcal / macro_kcal_sum) * 100, 1)
        fat_pct = round(max(0.0, 100.0 - protein_pct - carbs_pct), 1)
    else:
        protein_pct = carbs_pct = fat_pct = 0.0

    allergens = sorted({a for i in items for a in i.get("allergens", []) if a})

    return {
        "total_calories": total_calories,
        "total_protein_g": total_protein,
        "total_carbs_g": total_carbs,
        "total_fat_g": total_fat,
        "total_fiber_g": total_fiber,
        "total_grams": total_grams,
        "allergens": allergens,
        "macro_split_pct": {
            "Protein": protein_pct,
            "Carbs": carbs_pct,
            "Fat": fat_pct,
        },
    }


def compute_health_score(summary: dict[str, Any]) -> dict[str, Any]:
    """
    Compute an explainable 0-100 Nutritional Balance Score based on:
    - Protein share (target ~15-35% of meal calories)
    - Fat moderation (target ~20-35% of meal calories)
    - Fiber density (target >= 8g per 500 kcal)
    - Portion calorie moderation (target 350-800 kcal per main meal)
    """
    cals = summary["total_calories"]
    if cals <= 0:
        return {"score": 0, "grade": "N/A", "label": "No Data", "reasons": []}

    split = summary["macro_split_pct"]
    p_pct = split["Protein"]
    f_pct = split["Fat"]
    fiber = summary["total_fiber_g"]

    score = 50
    reasons: list[str] = []

    # Protein check
    if 18 <= p_pct <= 40:
        score += 20
        reasons.append("Strong protein balance")
    elif 12 <= p_pct < 18:
        score += 10
        reasons.append("Moderate protein (consider adding dal, curd, paneer, or eggs)")
    else:
        score += 2
        reasons.append("Low protein ratio for a full meal")

    # Fiber check
    fiber_per_500 = (fiber / max(cals, 1.0)) * 500.0
    if fiber_per_500 >= 7.0:
        score += 15
        reasons.append("Good dietary fiber content")
    elif fiber_per_500 >= 3.5:
        score += 8
        reasons.append("Moderate fiber (adding salad or veggies helps)")
    else:
        reasons.append("Low fiber density")

    # Fat check
    if 15 <= f_pct <= 35:
        score += 15
        reasons.append("Healthy fat proportion")
    elif f_pct < 15:
        score += 10
        reasons.append("Very low fat meal")
    else:
        score += 3
        reasons.append("Higher fat share (watch oil, butter, or fried items)")

    # Calorie moderation check
    if cals > 950:
        score -= 8
        reasons.append("High-calorie single serving (>950 kcal)")

    score = int(min(max(score, 10), 100))
    if score >= 85:
        grade, label = "A", "Well-Balanced Meal"
    elif score >= 70:
        grade, label = "B", "Good Everyday Choice"
    elif score >= 55:
        grade, label = "C", "Moderately Balanced"
    else:
        grade, label = "D", "Indulgent / Needs Balance"

    return {"score": score, "grade": grade, "label": label, "reasons": reasons}


def calculate_daily_targets(
    age: int,
    gender: str,
    weight_kg: float,
    height_cm: float,
    activity_level: str,
    goal: str,
) -> dict[str, float]:
    """Compute daily calorie and macro targets using the Mifflin-St Jeor equation."""
    if gender == "Male":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161

    multipliers = {
        "Sedentary (Desk / Student)": 1.2,
        "Lightly Active (1-3 days/wk)": 1.375,
        "Moderately Active (3-5 days/wk)": 1.55,
        "Very Active (6-7 days/wk)": 1.725,
    }
    tdee = bmr * multipliers.get(activity_level, 1.375)

    if goal == "Lose Weight":
        target_kcal = max(1200.0, tdee - 400.0)
        p_ratio, c_ratio, f_ratio = 0.30, 0.40, 0.30
    elif goal == "Gain Muscle":
        target_kcal = tdee + 300.0
        p_ratio, c_ratio, f_ratio = 0.30, 0.45, 0.25
    else:
        target_kcal = tdee
        p_ratio, c_ratio, f_ratio = 0.25, 0.50, 0.25

    return {
        "calories": round(target_kcal),
        "protein_g": round((target_kcal * p_ratio) / 4.0),
        "carbs_g": round((target_kcal * c_ratio) / 4.0),
        "fat_g": round((target_kcal * f_ratio) / 9.0),
        "fiber_g": 30,
    }


def calculate_exercise_equivalents(calories: float, weight_kg: float = 65.0) -> dict[str, int]:
    """Estimate minutes of common activities to burn the meal's calories using MET values."""
    if calories <= 0:
        return {"Brisk Walking": 0, "Jogging": 0, "Cycling": 0, "Yoga": 0}

    # kcal/min = (MET * 3.5 * weight_kg) / 200
    mets = {
        "Brisk Walking": 4.3,
        "Jogging": 8.0,
        "Cycling": 6.8,
        "Yoga": 3.0,
    }
    equivalents: dict[str, int] = {}
    for activity, met in mets.items():
        kcal_per_min = (met * 3.5 * max(weight_kg, 35.0)) / 200.0
        equivalents[activity] = max(1, int(round(calories / kcal_per_min)))
    return equivalents


def build_html_report(
    meal_title: str,
    summary: dict[str, Any],
    health: dict[str, Any],
    items: list[dict[str, Any]],
    swaps: list[str],
) -> str:
    """Generate a clean, printable standalone HTML nutrition report."""
    rows_html = ""
    for item in items:
        rows_html += (
            f"<tr>"
            f"<td>{html.escape(str(item['name']))}</td>"
            f"<td>{html.escape(str(item['portion_description']))} ({int(item['estimated_grams'])}g)</td>"
            f"<td>{item['calories']} kcal</td>"
            f"<td>{item['protein_g']} g</td>"
            f"<td>{item['carbs_g']} g</td>"
            f"<td>{item['fat_g']} g</td>"
            f"<td>{item['fiber_g']} g</td>"
            f"</tr>"
        )

    swaps_html = "".join(f"<li>{html.escape(s)}</li>" for s in swaps) if swaps else "<li>Well-balanced meal!</li>"
    timestamp = datetime.now().strftime("%d %b %Y, %I:%M %p")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NutriVision AI Report - {html.escape(meal_title)}</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #1F2937; max-width: 820px; margin: 32px auto; padding: 0 20px; }}
  h1 {{ color: #1B4332; margin-bottom: 4px; }}
  .meta {{ color: #6B7280; font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 18px 0; }}
  .kpi {{ background: #F0FDF4; border: 1px solid #BBF7D0; border-radius: 8px; padding: 12px; text-align: center; }}
  .kpi strong {{ display: block; font-size: 20px; color: #166534; }}
  .kpi span {{ font-size: 12px; color: #4B5563; }}
  table {{ width: 100%; border-collapse: collapse; margin: 18px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #E5E7EB; padding: 8px 10px; text-align: left; }}
  th {{ background: #1B4332; color: white; }}
  .box {{ background: #FFFBEB; border-left: 4px solid #D97706; padding: 12px 14px; margin-top: 20px; font-size: 13px; }}
</style>
</head>
<body>
  <h1>NutriVision AI — Meal Nutrition Report</h1>
  <div class="meta">Meal: <strong>{html.escape(meal_title)}</strong> | Generated: {timestamp} | Health Score: <strong>{health['score']}/100 (Grade {health['grade']})</strong></div>
  <div class="kpi-grid">
    <div class="kpi"><strong>{summary['total_calories']:.0f} kcal</strong><span>Calories</span></div>
    <div class="kpi"><strong>{summary['total_protein_g']:.1f} g</strong><span>Protein</span></div>
    <div class="kpi"><strong>{summary['total_carbs_g']:.1f} g</strong><span>Carbs</span></div>
    <div class="kpi"><strong>{summary['total_fat_g']:.1f} g</strong><span>Fat</span></div>
    <div class="kpi"><strong>{summary['total_fiber_g']:.1f} g</strong><span>Fiber</span></div>
  </div>
  <h3>Item-by-Item Breakdown</h3>
  <table>
    <thead><tr><th>Food Item</th><th>Portion</th><th>Calories</th><th>Protein</th><th>Carbs</th><th>Fat</th><th>Fiber</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <h3>Smart Improvement Suggestions</h3>
  <ul>{swaps_html}</ul>
  <div class="box"><strong>Disclaimer:</strong> Nutritional values are AI-based estimates for educational and informational purposes only, not medical-grade measurements.</div>
</body>
</html>"""
