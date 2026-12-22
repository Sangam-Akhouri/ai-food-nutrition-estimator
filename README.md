# 🍽️ NutriVision AI v2.0 — Advanced AI Food Recognition & Nutrition Estimator

An interactive, 100% free AI web application that recognizes multiple dishes on a plate from an uploaded photo or live webcam capture, estimates portion sizes, computes calories and macronutrients, scores meal balance, tracks daily nutrition goals, and provides a context-aware AI Nutrition Coach.

> **Disclaimer:** Nutritional values displayed by this application are AI-generated estimates for educational and informational purposes only, not medical-grade measurements.

---

## ✨ Advanced Features (v2.0)

- **📸 Photo Upload + Live Camera Capture:** Upload any plate photo or snap one live with your webcam/phone.
- **🍛 Multi-Item Computer Vision Recognition:** Detects every distinct dish on a plate (e.g., Rice, Dal, Sabzi, Roti, Salad) with confidence scores.
- **⚖️ Interactive Portion Sliders:** Fine-tune estimated gram weights and watch calories, macros, and Health Score recalculate live.
- **⭐ Explainable AI Meal Health Score (0–100 + Grade):** Evaluates protein share, fiber density, fat balance, and calorie moderation.
- **🏷️ Dietary & Allergen Badges + Smart Swaps:** Highlights vegetarian/high-protein tags, common allergens (Dairy, Gluten, Nuts, etc.), and practical healthier swaps.
- **🎯 Personalized Daily Goal Tracker (Mifflin-St Jeor BMR/TDEE):** Computes daily calorie & macro goals from your profile and shows how much of your day each meal covers.
- **🏃 Exercise Burn Equivalents:** Converts meal calories into walking, jogging, cycling, and yoga minutes using standard MET formulas.
- **📅 Persistent Daily Meal Log & Analytics:** Save meals across the day, view calorie distribution charts, and export daily logs.
- **💬 Context-Aware AI Nutrition Coach:** Chat with AI about your exact analyzed plate.
- **📄 Dual Export:** Download raw **CSV** data or a formatted **Printable HTML Nutrition Report**.

---

## 📁 Project Structure

```text
ai-food-nutrition-estimator/
├── app.py                     # Main multi-tab Streamlit web app
├── requirements.txt           # Python dependencies
├── .env.example               # Free Gemini API key template
├── .gitignore                 # Protects secrets (.env) and local logs
├── README.md                  # Full documentation & viva guide
├── data/
│   └── nutrition_db.json      # Local per-100g nutrition & allergen reference DB (38+ foods)
└── src/
    ├── __init__.py
    ├── vision_analyzer.py     # Gemini Vision API (gemini-3.5-flash-lite), Coach Q&A & Demo Mode
    ├── nutrition_engine.py    # Portion scaling, Health Score, BMR/TDEE, MET burn & HTML export
    └── meal_logger.py         # Persistent JSON daily meal log manager
```

---

## 🚀 Quick Run in VS Code (Windows)

```powershell
python -m venv venv
.env\Scripts\pip install -r requirements.txt
.env\Scripts\streamlit run app.py
```

Add your free Google AI Studio key inside `.env`:
```env
GEMINI_API_KEY=your_actual_key_here
```
