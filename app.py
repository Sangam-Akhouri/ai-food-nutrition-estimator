"""
NutriVision AI v2.0 — Interactive AI Food Recognition & Nutrition Studio
"""

from __future__ import annotations

import os
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from src.meal_logger import clear_today_entries, get_today_entries, save_meal_entry
from src.nutrition_engine import (
    build_html_report,
    calculate_daily_targets,
    calculate_exercise_equivalents,
    compute_health_score,
    compute_meal_summary,
    scale_nutrition,
)
from src.vision_analyzer import (
    DEFAULT_MODEL,
    DEMO_MEALS,
    analyze_food_image,
    ask_nutrition_coach,
    get_demo_analysis,
)

load_dotenv()

st.set_page_config(
    page_title="NutriVision AI | Interactive Nutrition Studio",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Crazy Interactive Modern UI Styling ---
st.markdown(
    """
    <style>
    /* Hero Banner */
    .hero-box {
        background: linear-gradient(125deg, #064E3B 0%, #0F766E 45%, #1E3A8A 100%);
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 18px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        color: #FFFFFF;
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        background: linear-gradient(90deg, #A7F3D0, #FFFFFF, #93C5FD);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        font-size: 1.02rem;
        color: #D1FAE5;
        margin-top: 0.35rem;
        margin-bottom: 0.9rem;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #FFFFFF;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    /* Glass Feature Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: #10B981;
    }
    /* Score Banner */
    .score-card {
        background: linear-gradient(135deg, #065F46, #047857, #0D9488);
        color: white;
        padding: 1.2rem 1.35rem;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.25);
        margin-bottom: 0.8rem;
    }
    /* Badges */
    .badge {
        display: inline-block;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .badge-diet { background: #064E3B; color: #A7F3D0; border: 1px solid #10B981; }
    .badge-allergen { background: #7F1D1D; color: #FECACA; border: 1px solid #EF4444; }
    /* Exercise Card */
    .ex-card {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        text-align: center;
        margin-bottom: 0.6rem;
    }
    .ex-val { font-size: 1.35rem; font-weight: 800; color: #10B981; }
    .ex-lbl { font-size: 0.82rem; opacity: 0.85; }
    .disclaimer-box {
        background-color: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #F59E0B;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        font-size: 0.86rem;
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_macro_donut(macro_split: dict[str, float]) -> plt.Figure:
    """Create a transparent dark/light-friendly donut chart of macro calorie share."""
    labels = list(macro_split.keys())
    sizes = [max(v, 0.0) for v in macro_split.values()]
    colors = ["#10B981", "#F59E0B", "#EF4444"]

    fig, ax = plt.subplots(figsize=(4.2, 3.3), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    if sum(sizes) <= 0:
        ax.text(0.5, 0.5, "No macro data", ha="center", va="center", color="#9CA3AF")
        ax.axis("off")
        return fig

    _, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.0f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.78,
        wedgeprops={"width": 0.42, "edgecolor": "#111827", "linewidth": 2},
    )
    for t in texts:
        t.set_fontsize(10)
        t.set_color("#E5E7EB")
        t.set_fontweight("bold")
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white")
        at.set_fontweight("bold")

    ax.set_title("Calorie Share by Macronutrient", fontsize=11, fontweight="bold", color="#34D399", pad=10)
    fig.tight_layout()
    return fig


def render_item_calories_bar(items: list[dict]) -> plt.Figure:
    """Create a sleek horizontal bar chart of calories per detected food item."""
    names = [item["name"] for item in items]
    cals = [item["calories"] for item in items]

    fig, ax = plt.subplots(figsize=(5.0, max(2.8, len(items) * 0.58 + 1.0)), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    bars = ax.barh(names[::-1], cals[::-1], color="#10B981", height=0.55)
    ax.set_xlabel("Approximate Calories (kcal)", fontsize=9.5, color="#D1D5DB")
    ax.set_title("Calories per Detected Food Item", fontsize=11, fontweight="bold", color="#34D399", pad=10)
    ax.tick_params(colors="#E5E7EB")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B5563")
    ax.spines["bottom"].set_color("#4B5563")
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#9CA3AF")

    max_cal = max(cals, default=10)
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + max_cal * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.0f} kcal",
            va="center",
            fontsize=8.5,
            color="#F9FAFB",
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


# --- Sidebar Configuration ---
with st.sidebar:
    st.title("⚙️ NutriVision Studio")
    app_mode = st.radio(
        "Analysis Mode",
        ["Live AI Vision (Gemini API)", "Offline Demo Mode (No API Key)"],
    )

    api_key = os.getenv("GEMINI_API_KEY", "")
    model_name = DEFAULT_MODEL

    if app_mode == "Live AI Vision (Gemini API)":
        api_key = st.text_input(
            "Google Gemini API Key (Free)",
            value=api_key,
            type="password",
            help="Auto-loaded if saved in your .env file or Streamlit Secrets.",
        )
        model_name = st.selectbox(
            "Vision Model",
            ["gemini-3.5-flash-lite", "gemini-3.5-flash"],
            index=0,
        )

    st.divider()
    st.subheader("🎯 Personal Goal Profile")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        age = st.number_input("Age", min_value=12, max_value=90, value=19)
        weight_kg = st.number_input("Weight (kg)", min_value=30, max_value=180, value=65)
    with p_col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        height_cm = st.number_input("Height (cm)", min_value=120, max_value=220, value=172)

    activity_level = st.selectbox(
        "Activity Level",
        [
            "Sedentary (Desk / Student)",
            "Lightly Active (1-3 days/wk)",
            "Moderately Active (3-5 days/wk)",
            "Very Active (6-7 days/wk)",
        ],
        index=1,
    )
    goal = st.selectbox("Fitness Goal", ["Maintain Weight", "Lose Weight", "Gain Muscle"])

    daily_targets = calculate_daily_targets(
        age=int(age),
        gender=gender,
        weight_kg=float(weight_kg),
        height_cm=float(height_cm),
        activity_level=activity_level,
        goal=goal,
    )
    bmi = round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 1)
    st.success(
        f"**Daily Target:** {daily_targets['calories']} kcal | **BMI:** {bmi}\n\n"
        f"Protein: **{daily_targets['protein_g']}g** • Carbs: **{daily_targets['carbs_g']}g** • Fat: **{daily_targets['fat_g']}g**"
    )

# --- Interactive Hero Banner ---
today_entries_top = get_today_entries()
today_cal_top = sum(e["calories"] for e in today_entries_top)

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">🍽️ NutriVision AI — Interactive Nutrition Studio</div>
        <div class="hero-sub">Snap or upload any meal plate for instant multi-item Computer Vision detection, live portion sliders, Health Score, MET burn times, and AI coaching.</div>
        <div class="pill-row">
            <span class="hero-pill">📸 Live Camera + Upload</span>
            <span class="hero-pill">⭐ AI Health Score (0–100)</span>
            <span class="hero-pill">🎯 Goal: {daily_targets['calories']} kcal/day</span>
            <span class="hero-pill">📅 Logged Today: {today_cal_top:.0f} kcal ({len(today_entries_top)} meals)</span>
            <span class="hero-pill">💬 AI Nutrition Coach</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Session State Initialization
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "coach_history" not in st.session_state:
    st.session_state.coach_history = []

# --- Main Tabs ---
tab_scan, tab_tracker, tab_coach = st.tabs(
    ["📸 Scan & Analyze Meal", "📅 Daily Meal Tracker", "💬 Ask AI Nutrition Coach"]
)

# ==============================================================================
# TAB 1: SCAN & ANALYZE MEAL
# ==============================================================================
with tab_scan:
    # Interactive Quick-Try Sample Strip right on the main page
    st.markdown("#### ⚡ Instant 1-Click Demo Plates (Or Upload / Snap Your Own Below)")
    q1, q2, q3 = st.columns(3)
    demo_keys = list(DEMO_MEALS.keys())
    if q1.button("🍛 Try Indian Thali Demo", use_container_width=True):
        st.session_state.analysis_result = get_demo_analysis(demo_keys[0])
        st.session_state.coach_history = []
    if q2.button("🥞 Try Masala Dosa Demo", use_container_width=True):
        st.session_state.analysis_result = get_demo_analysis(demo_keys[1])
        st.session_state.coach_history = []
    if q3.button("🐟 Try High-Protein Plate Demo", use_container_width=True):
        st.session_state.analysis_result = get_demo_analysis(demo_keys[2])
        st.session_state.coach_history = []

    st.write("")
    col_in, col_info = st.columns([1.25, 1.0], gap="large")

    with col_in:
        if app_mode == "Live AI Vision (Gemini API)":
            input_source = st.radio(
                "Choose How to Capture Your Meal",
                ["📁 Upload Food Photo", "📷 Live Camera Capture"],
                horizontal=True,
            )
            image_obj = None
            if input_source == "📁 Upload Food Photo":
                uploaded_file = st.file_uploader(
                    "Drop a food photo here (JPG, PNG, WEBP)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded_file is not None:
                    image_obj = Image.open(uploaded_file).convert("RGB")
            else:
                camera_photo = st.camera_input("Point your camera at your plate and take a photo")
                if camera_photo is not None:
                    image_obj = Image.open(camera_photo).convert("RGB")

            if image_obj is not None:
                st.image(image_obj, caption="Meal Photograph Ready for AI Vision", use_container_width=True)
                if st.button("🚀 Analyze Meal with AI Vision", type="primary", use_container_width=True):
                    with st.spinner("Identifying every dish, estimating portion grams & calculating macros..."):
                        try:
                            st.session_state.analysis_result = analyze_food_image(
                                image=image_obj,
                                api_key=api_key,
                                model_name=model_name,
                            )
                            st.session_state.coach_history = []
                            st.balloons()
                        except Exception as exc:
                            st.error(f"Analysis failed: {exc}")
        else:
            st.info("Offline Demo Mode is active — click any 1-click demo button above or pick a sample plate below.")
            demo_choice = st.selectbox("Choose Sample Plate", demo_keys)
            if st.button("✨ Load Demo Meal Analysis", type="primary", use_container_width=True):
                st.session_state.analysis_result = get_demo_analysis(demo_choice)
                st.session_state.coach_history = []

    with col_info:
        st.markdown(
            """
            <div class="glass-card">
                <h4 style="margin-top:0; color:#34D399;">🧠 How NutriVision AI Works</h4>
                <p style="font-size:0.92rem; line-height:1.6; margin-bottom:0;">
                <strong>1. Multimodal Vision:</strong> Detects multiple dishes on one plate simultaneously.<br>
                <strong>2. Hybrid Nutrition Engine:</strong> Cross-references AI portion estimates with our local per-100g food database.<br>
                <strong>3. Live Interactive Calibration:</strong> Move any portion slider to watch calories, Health Score, and burn times update instantly.<br>
                <strong>4. Smart Coaching & Logging:</strong> Save meals to your daily tracker and chat with the AI Coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="disclaimer-box"><strong>Disclaimer:</strong> Nutritional values are AI-based estimates for educational and informational purposes only — not medical-grade measurements.</div>',
            unsafe_allow_html=True,
        )

    # --- Render Interactive Results Dashboard ---
    result = st.session_state.analysis_result
    if result:
        st.divider()
        items = result.get("items", [])
        if not items:
            st.warning(result.get("health_tip", "No food items were detected in this image."))
        else:
            st.subheader(f"🥗 {result['meal_title']}")
            st.caption(f"Engine: {result['mode']}")

            # Interactive Portion Sliders
            st.markdown("#### ⚖️ Live Portion Size Adjuster (Slide Grams to Recalculate Everything)")
            updated_items = []
            slider_cols = st.columns(min(len(items), 3))
            for idx, item in enumerate(items):
                col = slider_cols[idx % len(slider_cols)]
                with col:
                    new_grams = st.slider(
                        f"{item['name']} ({item['portion_description']})",
                        min_value=10,
                        max_value=600,
                        value=int(round(item["estimated_grams"])),
                        step=5,
                        key=f"v2_slider_{result['meal_title']}_{idx}",
                        help=f"AI Confidence: {int(item['confidence'] * 100)}% | Source: {item['source']}",
                    )
                    recalc = scale_nutrition(item["per_100g"], float(new_grams))
                    updated_items.append({**item, "estimated_grams": float(new_grams), **recalc})

            summary = compute_meal_summary(updated_items)
            health = compute_health_score(summary)
            exercise = calculate_exercise_equivalents(summary["total_calories"], float(weight_kg))

            st.session_state.latest_summary = summary
            st.session_state.latest_items = updated_items

            # Dietary & Allergen Badges
            badges_html = ""
            for tag in result.get("dietary_tags", []):
                badges_html += f'<span class="badge badge-diet">✓ {tag}</span>'
            for alg in summary.get("allergens", []):
                badges_html += f'<span class="badge badge-allergen">⚠ Allergen: {alg}</span>'
            if badges_html:
                st.markdown(badges_html, unsafe_allow_html=True)

            # Health Score + KPI Row
            score_col, kpi_col = st.columns([1.05, 2.25], gap="medium")
            with score_col:
                st.markdown(
                    f"""
                    <div class="score-card">
                        <div style="font-size:0.82rem; letter-spacing:0.8px; opacity:0.9;">AI MEAL HEALTH SCORE</div>
                        <div style="font-size:2.4rem; font-weight:800; line-height:1.15;">{health['score']}/100 <span style="font-size:1.25rem;">(Grade {health['grade']})</span></div>
                        <div style="font-size:0.95rem; margin-top:0.25rem;">{health['label']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kpi_col:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("🔥 Calories", f"{summary['total_calories']:.0f} kcal")
                m2.metric("💪 Protein", f"{summary['total_protein_g']:.1f} g")
                m3.metric("🍚 Carbs", f"{summary['total_carbs_g']:.1f} g")
                m4.metric("🥑 Fats", f"{summary['total_fat_g']:.1f} g")
                m5.metric("🌿 Fiber", f"{summary['total_fiber_g']:.1f} g")

                cal_pct = min(summary["total_calories"] / max(daily_targets["calories"], 1), 1.0)
                prot_pct = min(summary["total_protein_g"] / max(daily_targets["protein_g"], 1), 1.0)
                st.progress(
                    cal_pct,
                    text=f"Covers {int(round(cal_pct * 100))}% of daily calories ({daily_targets['calories']} kcal) • {int(round(prot_pct * 100))}% of daily protein ({daily_targets['protein_g']}g)",
                )

            # Save to Daily Log Bar
            log_c1, log_c2 = st.columns([1.2, 1.0])
            with log_c1:
                meal_type = st.selectbox(
                    "Meal Category",
                    ["Breakfast", "Lunch", "Dinner", "Snack"],
                    label_visibility="collapsed",
                )
            with log_c2:
                if st.button("➕ Save This Meal to Today's Log", type="primary", use_container_width=True):
                    save_meal_entry(
                        meal_title=result["meal_title"],
                        meal_type=meal_type,
                        summary=summary,
                        health_score=health["score"],
                        item_names=[i["name"] for i in updated_items],
                    )
                    st.toast("Meal saved to Today's Log!", icon="✅")
                    st.success("Saved! Open the **📅 Daily Meal Tracker** tab to see your daily progress.")

            # Smart Swaps + MET Exercise Burn Cards
            ins_col, ex_col = st.columns([1.3, 1.0], gap="large")
            with ins_col:
                st.success(f"💡 **AI Nutrition Insight:** {result.get('health_tip', '')}")
                if result.get("smart_swaps"):
                    st.markdown("#### 🔄 Smart Healthier Swaps")
                    for swap in result["smart_swaps"]:
                        st.markdown(f"- {swap}")
            with ex_col:
                st.markdown("#### 🏃 Exercise Equivalent to Burn This Meal")
                ex1, ex2 = st.columns(2)
                with ex1:
                    st.markdown(f'<div class="ex-card"><div class="ex-val">{exercise["Brisk Walking"]} min</div><div class="ex-lbl">🚶 Brisk Walking</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ex-card"><div class="ex-val">{exercise["Cycling"]} min</div><div class="ex-lbl">🚴 Cycling</div></div>', unsafe_allow_html=True)
                with ex2:
                    st.markdown(f'<div class="ex-card"><div class="ex-val">{exercise["Jogging"]} min</div><div class="ex-lbl">🏃 Jogging</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="ex-card"><div class="ex-val">{exercise["Yoga"]} min</div><div class="ex-lbl">🧘 Yoga</div></div>', unsafe_allow_html=True)

            # Charts Row
            chart_col1, chart_col2 = st.columns(2, gap="large")
            with chart_col1:
                st.pyplot(render_macro_donut(summary["macro_split_pct"]), use_container_width=True)
            with chart_col2:
                st.pyplot(render_item_calories_bar(updated_items), use_container_width=True)

            # Detailed Breakdown Table
            st.markdown("#### 📊 Item-by-Item Nutrition Table")
            df = pd.DataFrame(
                [
                    {
                        "Food Item": i["name"],
                        "Est. Portion": i["portion_description"],
                        "Weight (g)": int(i["estimated_grams"]),
                        "Calories (kcal)": i["calories"],
                        "Protein (g)": i["protein_g"],
                        "Carbs (g)": i["carbs_g"],
                        "Fat (g)": i["fat_g"],
                        "Fiber (g)": i["fiber_g"],
                        "Confidence": f"{int(i['confidence'] * 100)}%",
                        "Data Source": i["source"],
                    }
                    for i in updated_items
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Export Row (CSV + Printable HTML Report)
            exp1, exp2 = st.columns(2)
            with exp1:
                csv_buffer = BytesIO()
                df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download CSV Data",
                    data=csv_buffer.getvalue(),
                    file_name="meal_nutrition_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with exp2:
                html_report = build_html_report(
                    meal_title=result["meal_title"],
                    summary=summary,
                    health=health,
                    items=updated_items,
                    swaps=result.get("smart_swaps", []),
                )
                st.download_button(
                    label="📄 Download Printable Report (HTML)",
                    data=html_report.encode("utf-8"),
                    file_name="nutrivision_meal_report.html",
                    mime="text/html",
                    use_container_width=True,
                )


# ==============================================================================
# TAB 2: DAILY MEAL TRACKER
# ==============================================================================
with tab_tracker:
    st.subheader("📅 Today's Nutrition Log & Goal Progress")
    today_entries = get_today_entries()

    if not today_entries:
        st.info("No meals logged today yet. Analyze a meal in Tab 1 and click **➕ Save This Meal to Today's Log**!")
    else:
        log_df = pd.DataFrame(today_entries)
        tot_cal = log_df["calories"].sum()
        tot_p = log_df["protein_g"].sum()
        tot_c = log_df["carbs_g"].sum()
        tot_f = log_df["fat_g"].sum()

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Today's Calories", f"{tot_cal:.0f} / {daily_targets['calories']} kcal")
        t2.metric("Today's Protein", f"{tot_p:.1f} / {daily_targets['protein_g']} g")
        t3.metric("Today's Carbs", f"{tot_c:.1f} / {daily_targets['carbs_g']} g")
        t4.metric("Today's Fats", f"{tot_f:.1f} / {daily_targets['fat_g']} g")

        st.progress(min(tot_cal / max(daily_targets["calories"], 1), 1.0), text="Daily Calorie Goal Progress")

        st.dataframe(
            log_df[["time", "meal_type", "meal_title", "calories", "protein_g", "carbs_g", "fat_g", "health_score"]],
            use_container_width=True,
            hide_index=True,
        )

        fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=140)
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        ax.bar(log_df["meal_type"] + "\n(" + log_df["time"] + ")", log_df["calories"], color="#10B981", width=0.45)
        ax.axhline(daily_targets["calories"] / 3.0, color="#F59E0B", linestyle="--", label="Avg Per-Meal Target")
        ax.set_ylabel("Calories (kcal)", color="#D1D5DB")
        ax.set_title("Today's Meals Calorie Distribution", fontweight="bold", color="#34D399")
        ax.tick_params(colors="#E5E7EB")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4B5563")
        ax.spines["bottom"].set_color("#4B5563")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)

        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                "📥 Export Today's Log (CSV)",
                data=log_df.to_csv(index=False).encode("utf-8"),
                file_name="daily_nutrition_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with b2:
            if st.button("🗑️ Clear Today's Log", use_container_width=True):
                clear_today_entries()
                st.rerun()


# ==============================================================================
# TAB 3: ASK AI NUTRITION COACH
# ==============================================================================
with tab_coach:
    st.subheader("💬 Ask AI Nutrition Coach About Your Meal")
    if not st.session_state.analysis_result or not st.session_state.get("latest_items"):
        st.info("Analyze a meal (or click a 1-click demo plate) in Tab 1 first, then ask anything here!")
    else:
        st.caption(f"Currently discussing: **{st.session_state.analysis_result['meal_title']}**")

        q_cols = st.columns(3)
        quick_q = None
        if q_cols[0].button("💪 How to boost protein?", use_container_width=True):
            quick_q = "How can I boost protein in this exact meal without adding too many calories?"
        if q_cols[1].button("🏋️ Good post-workout?", use_container_width=True):
            quick_q = "Is this meal a good post-workout option, and what small change would make it better?"
        if q_cols[2].button("⚖️ Good for weight loss?", use_container_width=True):
            quick_q = "How should I adjust the portions in this meal if my goal is healthy weight loss?"

        for msg in st.session_state.coach_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_q = st.chat_input("Ask anything about this meal (e.g., 'What should I eat for dinner to balance this?')")
        active_q = quick_q or user_q

        if active_q:
            st.session_state.coach_history.append({"role": "user", "content": active_q})
            with st.chat_message("user"):
                st.markdown(active_q)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    reply = ask_nutrition_coach(
                        question=active_q,
                        meal_title=st.session_state.analysis_result["meal_title"],
                        summary=st.session_state.latest_summary,
                        items=st.session_state.latest_items,
                        api_key=api_key,
                        model_name=model_name,
                        demo_mode=(app_mode != "Live AI Vision (Gemini API)"),
                    )
                    st.markdown(reply)
            st.session_state.coach_history.append({"role": "assistant", "content": reply})
