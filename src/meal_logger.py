"""
Persistent Daily Meal Log Module.

Stores analyzed meals locally in data/meal_log.json so users can track
daily calories and macronutrients across multiple meals.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "meal_log.json"


def load_meal_log() -> list[dict[str, Any]]:
    """Load all saved meal entries."""
    if not LOG_PATH.exists():
        return []
    try:
        with LOG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_meal_entry(
    meal_title: str,
    meal_type: str,
    summary: dict[str, Any],
    health_score: int,
    item_names: list[str],
) -> dict[str, Any]:
    """Append a new meal entry to data/meal_log.json."""
    entries = load_meal_log()
    entry = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "date": date.today().isoformat(),
        "time": datetime.now().strftime("%I:%M %p"),
        "meal_type": meal_type,
        "meal_title": meal_title,
        "items": ", ".join(item_names),
        "calories": summary["total_calories"],
        "protein_g": summary["total_protein_g"],
        "carbs_g": summary["total_carbs_g"],
        "fat_g": summary["total_fat_g"],
        "fiber_g": summary["total_fiber_g"],
        "health_score": health_score,
    }
    entries.append(entry)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return entry


def get_today_entries() -> list[dict[str, Any]]:
    """Return only meals logged today."""
    today_str = date.today().isoformat()
    return [e for e in load_meal_log() if e.get("date") == today_str]


def clear_today_entries() -> None:
    """Remove today's logged meals while keeping older days intact."""
    today_str = date.today().isoformat()
    remaining = [e for e in load_meal_log() if e.get("date") != today_str]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
