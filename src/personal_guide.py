"""Personal Guide Training engine for M-fitness.

Generates goal-specific (Lean / Bulky / Athletic Recomp / Strength) multi-day
training & Veg/Non-Veg/Eggetarian diet plans for 15, 30, 45, 60, or 90 days,
tracks daily workout & nutrition completion in SQLite, and renders the nightly
Planned vs. Achieved report dashboard.
"""

from __future__ import annotations

from datetime import date, timedelta
from html import escape
from typing import Any, Dict, List, Optional, Tuple

from db_operations import (
    get_active_training_plan,
    get_plan_checkins,
    save_training_plan,
    upsert_daily_checkin,
)

GOAL_OPTIONS = [
    "Lean / Fat Loss (Cut & Tone)",
    "Bulky / Muscle Gain (Hypertrophy Bulk)",
    "Athletic Recomp (Lean Muscle + Fat Burn)",
    "Strength & Power",
]

DIET_OPTIONS = [
    "Vegetarian (Veg)",
    "Non-Vegetarian (Non-Veg)",
    "Eggetarian (Veg + Eggs)",
]

DURATION_OPTIONS = [15, 30, 45, 60, 90]
LEVEL_OPTIONS = ["Beginner", "Intermediate", "Advanced"]
FOCUS_OPTIONS = [
    "Full Body",
    "Upper Body & Chest",
    "Legs & Glutes",
    "Back & Shoulders",
    "Core & Abs",
]
REPORT_TIME_OPTIONS = ["20:00 (8:00 PM)", "21:00 (9:00 PM)", "22:00 (10:00 PM)", "23:00 (11:00 PM)"]


def compute_daily_targets(
    goal: str, weight_kg: float, height_cm: float, age: int, level: str
) -> Dict[str, Any]:
    """Calculate personalized daily calorie, macro, and hydration targets."""
    weight_kg = max(35.0, min(220.0, float(weight_kg or 75.0)))
    height_cm = max(130.0, min(220.0, float(height_cm or 175.0)))
    age = max(15, min(80, int(age or 25)))

    # Mifflin-St Jeor baseline + training activity multiplier
    bmr = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + 5.0
    activity_mult = {"Beginner": 1.45, "Intermediate": 1.55, "Advanced": 1.65}.get(level, 1.55)
    tdee = bmr * activity_mult

    if "Lean" in goal:
        calories = int(round((tdee - 420) / 50.0) * 50)
        protein_g = int(round(weight_kg * 2.1))
        fat_ratio = 0.25
        cardio_min = 25
    elif "Bulky" in goal:
        calories = int(round((tdee + 350) / 50.0) * 50)
        protein_g = int(round(weight_kg * 2.0))
        fat_ratio = 0.25
        cardio_min = 10
    elif "Strength" in goal:
        calories = int(round((tdee + 150) / 50.0) * 50)
        protein_g = int(round(weight_kg * 1.9))
        fat_ratio = 0.27
        cardio_min = 15
    else:  # Athletic Recomp
        calories = int(round(tdee / 50.0) * 50)
        protein_g = int(round(weight_kg * 2.0))
        fat_ratio = 0.26
        cardio_min = 20

    calories = max(1400, min(4800, calories))
    fats_g = max(40, int(round((calories * fat_ratio) / 9.0)))
    carbs_g = max(90, int(round((calories - (protein_g * 4 + fats_g * 9)) / 4.0)))
    water_l = round(max(2.5, min(4.5, weight_kg * 0.04)), 1)

    return {
        "target_calories": calories,
        "target_protein_g": protein_g,
        "target_carbs_g": carbs_g,
        "target_fats_g": fats_g,
        "target_water_l": water_l,
        "target_cardio_min": cardio_min,
        "target_sleep_hrs": 7.5,
    }


# Rotating workout templates using exercises from M-fitness Exercise Library
_WORKOUT_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "Bulky": [
        {
            "title": "Push — Chest, Shoulders & Triceps (Hypertrophy)",
            "exercises": [
                "Dumbbell Bench Press · 4 × 8–10",
                "Barbell Overhead Press · 4 × 6–8",
                "Dumbbell Lateral Raise · 4 × 12–15",
                "Cable Triceps Pushdown · 3 × 10–12",
                "Plank · 3 × 45s",
            ],
        },
        {
            "title": "Pull — Back & Biceps (Thickness & Width)",
            "exercises": [
                "Lat Pulldown · 4 × 8–10",
                "Seated Cable Row · 4 × 8–10",
                "Romanian Deadlift · 3 × 8",
                "Dumbbell Biceps Curl · 4 × 10–12",
                "Plank · 3 × 45s",
            ],
        },
        {
            "title": "Legs — Quads, Glutes & Hamstrings",
            "exercises": [
                "Barbell Squat · 4 × 6–8",
                "Romanian Deadlift · 4 × 8–10",
                "Walking Lunges · 3 × 10 / leg",
                "Glute Bridge · 3 × 12",
                "Hip Flexor Stretch · 2 × 45s / side",
            ],
        },
        {
            "title": "Upper Body Volume & Arms",
            "exercises": [
                "Dumbbell Bench Press · 4 × 10",
                "Seated Cable Row · 4 × 10",
                "Dumbbell Lateral Raise · 3 × 15",
                "Dumbbell Biceps Curl · 3 × 12",
                "Cable Triceps Pushdown · 3 × 12",
            ],
        },
        {
            "title": "Posterior Chain & Power",
            "exercises": [
                "Barbell Squat · 3 × 8",
                "Kettlebell Swing · 4 × 15",
                "Lat Pulldown · 3 × 10",
                "Glute Bridge · 3 × 12",
                "Plank · 3 × 50s",
            ],
        },
        {
            "title": "Active Recovery & Mobility",
            "exercises": [
                "Hip Flexor Stretch · 3 × 45s / side",
                "Plank · 2 × 45s",
                "Light Brisk Walk · 20 min",
            ],
        },
    ],
    "Lean": [
        {
            "title": "Upper Body Strength + Metabolic Finish",
            "exercises": [
                "Dumbbell Bench Press · 3 × 10–12",
                "Lat Pulldown · 3 × 10–12",
                "Barbell Overhead Press · 3 × 10",
                "Mountain Climbers · 4 × 35s",
                "Plank · 3 × 45s",
            ],
        },
        {
            "title": "Lower Body Burn & Conditioning",
            "exercises": [
                "Barbell Squat · 4 × 10",
                "Walking Lunges · 3 × 12 / leg",
                "Romanian Deadlift · 3 × 10",
                "Kettlebell Swing · 4 × 15",
                "Hip Flexor Stretch · 2 × 45s / side",
            ],
        },
        {
            "title": "Core, Cardio & Back Sculpt",
            "exercises": [
                "Seated Cable Row · 3 × 12",
                "Dumbbell Lateral Raise · 3 × 15",
                "Mountain Climbers · 4 × 40s",
                "Plank · 3 × 60s",
                "Brisk Incline Walk / Jog · 25 min",
            ],
        },
        {
            "title": "Full-Body Circuit (Fat Loss)",
            "exercises": [
                "Barbell Squat · 3 × 12",
                "Dumbbell Bench Press · 3 × 12",
                "Lat Pulldown · 3 × 12",
                "Kettlebell Swing · 4 × 15",
                "Mountain Climbers · 3 × 40s",
            ],
        },
        {
            "title": "Glutes, Arms & Core Tone",
            "exercises": [
                "Glute Bridge · 4 × 15",
                "Walking Lunges · 3 × 12 / leg",
                "Dumbbell Biceps Curl · 3 × 12",
                "Cable Triceps Pushdown · 3 × 12",
                "Plank · 3 × 50s",
            ],
        },
        {
            "title": "Active Recovery — Steps & Mobility",
            "exercises": [
                "Hip Flexor Stretch · 3 × 45s / side",
                "Plank · 2 × 45s",
                "Zone-2 Brisk Walk · 30 min",
            ],
        },
    ],
    "Strength": [
        {
            "title": "Squat & Lower Strength",
            "exercises": [
                "Barbell Squat · 5 × 5",
                "Romanian Deadlift · 4 × 6",
                "Glute Bridge · 3 × 10",
                "Plank · 3 × 60s",
            ],
        },
        {
            "title": "Press & Upper Strength",
            "exercises": [
                "Dumbbell Bench Press · 5 × 6",
                "Barbell Overhead Press · 4 × 5",
                "Seated Cable Row · 4 × 8",
                "Cable Triceps Pushdown · 3 × 10",
            ],
        },
        {
            "title": "Hinge, Pull & Power",
            "exercises": [
                "Romanian Deadlift · 5 × 5",
                "Lat Pulldown · 4 × 8",
                "Kettlebell Swing · 4 × 12",
                "Dumbbell Biceps Curl · 3 × 10",
            ],
        },
        {
            "title": "Full-Body Accessory & Mobility",
            "exercises": [
                "Walking Lunges · 3 × 10 / leg",
                "Dumbbell Lateral Raise · 3 × 12",
                "Plank · 3 × 50s",
                "Hip Flexor Stretch · 3 × 45s / side",
            ],
        },
        {
            "title": "Active Recovery & Mobility",
            "exercises": [
                "Hip Flexor Stretch · 3 × 45s / side",
                "Light Recovery Walk · 20 min",
            ],
        },
    ],
}

_FOCUS_BONUS_EXERCISE: Dict[str, str] = {
    "Upper Body & Chest": "Dumbbell Bench Press (Incline/Pause Finisher) · 2 × 12",
    "Legs & Glutes": "Glute Bridge (Pause Squeeze) · 2 × 15",
    "Back & Shoulders": "Dumbbell Lateral Raise (Strict Tempo) · 2 × 15",
    "Core & Abs": "Plank + Mountain Climbers Superset · 2 × 40s",
}

# Authentic rotating Veg / Non-Veg / Eggetarian meal menus
_MEAL_TEMPLATES: Dict[str, List[List[Tuple[str, str, float, float]]]] = {
    # Each entry: (meal_slot, description, kcal_share, protein_share)
    "Vegetarian (Veg)": [
        [
            ("Breakfast", "High-protein oats with whey/soy isolate, chia seeds, almonds & banana", 0.24, 0.26),
            ("Lunch", "Grilled paneer tikka bowl with brown rice/2 whole-wheat rotis, dal tadka & cucumber salad", 0.32, 0.30),
            ("Snack", "Greek yogurt / thick dahi parfait with roasted chana & berries", 0.16, 0.18),
            ("Dinner", "Soya chunks & mixed-vegetable stir-fry with quinoa or multigrain roti", 0.28, 0.26),
        ],
        [
            ("Breakfast", "Moong dal chilla (3) stuffed with grated paneer & mint chutney", 0.24, 0.25),
            ("Lunch", "Tofu & chickpea protein bowl with jasmine rice, broccoli & olive oil drizzle", 0.32, 0.30),
            ("Snack", "Protein smoothie (whey/plant protein, milk/soy milk, oats & peanut butter)", 0.16, 0.20),
            ("Dinner", "Palak paneer / cottage cheese curry with 2 phulkas & sautéed green beans", 0.28, 0.25),
        ],
        [
            ("Breakfast", "Tofu scramble with spinach, bell peppers & 2 slices whole-grain toast", 0.24, 0.25),
            ("Lunch", "Rajma / black-bean bowl with basmati rice, low-fat curd & kachumber salad", 0.32, 0.28),
            ("Snack", "Edamame (150 g) or roasted soya nuts + apple", 0.16, 0.20),
            ("Dinner", "Herb-grilled paneer & roasted sweet potato with steamed zucchini", 0.28, 0.27),
        ],
    ],
    "Non-Vegetarian (Non-Veg)": [
        [
            ("Breakfast", "3 whole eggs + 3 egg whites veggie omelet with 2 whole-grain toasts", 0.24, 0.26),
            ("Lunch", "Grilled chicken breast (180 g) with rice, roasted broccoli & avocado", 0.32, 0.32),
            ("Snack", "Whey protein shake with banana & a handful of almonds", 0.16, 0.18),
            ("Dinner", "Baked salmon or spiced fish fillet with sweet potato & green beans", 0.28, 0.24),
        ],
        [
            ("Breakfast", "Greek yogurt bowl with whey scoop, oats, berries & pumpkin seeds", 0.24, 0.26),
            ("Lunch", "Tandoori chicken / lean chicken wrap with whole-wheat flatbread & salad", 0.32, 0.31),
            ("Snack", "2 boiled eggs + cottage cheese & fruit", 0.16, 0.18),
            ("Dinner", "Lean chicken or turkey stir-fry with bell peppers, mushrooms & rice", 0.28, 0.25),
        ],
        [
            ("Breakfast", "Scrambled eggs with smoked turkey/chicken sausage & sautéed spinach", 0.24, 0.26),
            ("Lunch", "Tuna or grilled shrimp quinoa bowl with cucumber, tomatoes & olive oil", 0.32, 0.30),
            ("Snack", "High-protein Greek yogurt + roasted peanuts or whey shake", 0.16, 0.19),
            ("Dinner", "Herb-roasted chicken thighs (skinless) with roasted potatoes & asparagus", 0.28, 0.25),
        ],
    ],
    "Eggetarian (Veg + Eggs)": [
        [
            ("Breakfast", "3-egg + egg-white spinach omelet with 2 whole-grain toasts", 0.24, 0.26),
            ("Lunch", "Grilled paneer & dal bowl with brown rice and fresh garden salad", 0.32, 0.30),
            ("Snack", "2 boiled eggs + Greek yogurt with berries", 0.16, 0.19),
            ("Dinner", "Soya chunks & veggie curry with 2 multigrain rotis", 0.28, 0.25),
        ],
        [
            ("Breakfast", "Protein pancakes (oats, egg whites, banana & whey/plant scoop)", 0.24, 0.26),
            ("Lunch", "Egg curry (3 eggs) with jeera rice, curd & cucumber salad", 0.32, 0.29),
            ("Snack", "Roasted chana + protein shake", 0.16, 0.20),
            ("Dinner", "Tofu & broccoli stir-fry with quinoa or 2 phulkas", 0.28, 0.25),
        ],
    ],
}


def _phase_name(day_num: int, total_days: int) -> str:
    pct = day_num / max(1, total_days)
    if pct <= 0.30:
        return "Phase 1 · Foundation & Form"
    if pct <= 0.65:
        return "Phase 2 · Progressive Volume"
    if pct <= 0.90:
        return "Phase 3 · Intensity Push"
    return "Phase 4 · Peak & Consolidation"


def generate_personal_plan(
    goal: str,
    diet_type: str,
    duration_days: int,
    weight_kg: float,
    height_cm: float,
    age: int,
    level: str,
    focus_area: str,
    report_time: str,
) -> Dict[str, Any]:
    """Generate and persist a full N-day personalized workout & diet plan."""
    duration_days = max(7, min(90, int(duration_days or 30)))
    targets = compute_daily_targets(goal, weight_kg, height_cm, age, level)

    if "Bulky" in goal:
        tpl_key = "Bulky"
    elif "Strength" in goal:
        tpl_key = "Strength"
    else:
        tpl_key = "Lean"

    workout_cycle = _WORKOUT_TEMPLATES[tpl_key]
    meal_cycle = _MEAL_TEMPLATES.get(diet_type, _MEAL_TEMPLATES["Vegetarian (Veg)"])
    start = date.today()

    days: List[Dict[str, Any]] = []
    for d in range(1, duration_days + 1):
        day_date = (start + timedelta(days=d - 1)).isoformat()
        w_tpl = workout_cycle[(d - 1) % len(workout_cycle)]
        exercises = list(w_tpl["exercises"])

        # Add focus-area bonus exercise on non-recovery days if user selected a specific body focus
        if (
            focus_area in _FOCUS_BONUS_EXERCISE
            and "Recovery" not in w_tpl["title"]
            and d % 2 == 1
        ):
            bonus = _FOCUS_BONUS_EXERCISE[focus_area]
            if bonus not in exercises:
                exercises.append(bonus)

        # Build scaled meals for this day
        raw_meals = meal_cycle[(d - 1) % len(meal_cycle)]
        meals = []
        for slot, desc, kcal_share, prot_share in raw_meals:
            m_kcal = int(round((targets["target_calories"] * kcal_share) / 10.0) * 10)
            m_prot = int(round(targets["target_protein_g"] * prot_share))
            meals.append(
                {
                    "slot": slot,
                    "label": f"{slot} ({m_kcal} kcal · {m_prot}g protein)",
                    "description": desc,
                    "calories": m_kcal,
                    "protein_g": m_prot,
                }
            )

        days.append(
            {
                "day_number": d,
                "date": day_date,
                "phase": _phase_name(d, duration_days),
                "workout_title": w_tpl["title"],
                "exercises": exercises,
                "meals": meals,
                "target_calories": targets["target_calories"],
                "target_protein_g": targets["target_protein_g"],
                "target_water_l": targets["target_water_l"],
                "target_cardio_min": targets["target_cardio_min"],
                "target_sleep_hrs": targets["target_sleep_hrs"],
            }
        )

    plan_record: Dict[str, Any] = {
        "goal": goal,
        "diet_type": diet_type,
        "duration_days": duration_days,
        "weight_kg": float(weight_kg),
        "height_cm": float(height_cm),
        "age": int(age),
        "level": level,
        "focus_area": focus_area,
        "report_time": report_time,
        "start_date": start.isoformat(),
        "target_calories": targets["target_calories"],
        "target_protein_g": targets["target_protein_g"],
        "target_carbs_g": targets["target_carbs_g"],
        "target_fats_g": targets["target_fats_g"],
        "target_water_l": targets["target_water_l"],
        "days": days,
    }
    plan_id = save_training_plan(plan_record)
    plan_record["id"] = plan_id
    return plan_record


def compute_day_score(
    day_plan: Dict[str, Any], checkin: Optional[Dict[str, Any]], goal: str
) -> Dict[str, Any]:
    """Compute Planned vs. Achieved breakdown and 0-100% score for a plan day."""
    planned_ex: List[str] = day_plan["exercises"]
    planned_meals: List[str] = [m["slot"] for m in day_plan["meals"]]

    if not checkin:
        return {
            "logged": False,
            "score": 0,
            "status_label": "Pending Nightly Check-In",
            "status_color": "#64748b",
            "ex_done": 0,
            "ex_total": len(planned_ex),
            "ex_pct": 0,
            "meal_done": 0,
            "meal_total": len(planned_meals),
            "meal_pct": 0,
            "prot_actual": 0.0,
            "prot_target": float(day_plan["target_protein_g"]),
            "prot_pct": 0,
            "cal_actual": 0.0,
            "cal_target": float(day_plan["target_calories"]),
            "cal_pct": 0,
            "water_actual": 0.0,
            "water_target": float(day_plan["target_water_l"]),
            "water_pct": 0,
            "sleep_actual": 0.0,
            "sleep_target": float(day_plan.get("target_sleep_hrs", 7.5)),
            "sleep_pct": 0,
        }

    done_ex_set = set(checkin.get("completed_exercises") or [])
    ex_done = sum(1 for e in planned_ex if e in done_ex_set)
    ex_total = max(1, len(planned_ex))
    ex_pct = int(round((ex_done / ex_total) * 100))

    done_meal_set = set(checkin.get("completed_meals") or [])
    meal_done = sum(1 for s in planned_meals if s in done_meal_set)
    meal_total = max(1, len(planned_meals))
    meal_pct = int(round((meal_done / meal_total) * 100))

    prot_target = max(1.0, float(day_plan["target_protein_g"]))
    prot_actual = float(checkin.get("actual_protein_g") or 0.0)
    prot_pct = min(100, int(round((prot_actual / prot_target) * 100)))

    cal_target = max(1.0, float(day_plan["target_calories"]))
    cal_actual = float(checkin.get("actual_calories") or 0.0)
    if cal_actual <= 0:
        cal_pct = 0
    elif "Lean" in goal:
        # Reward staying close to or under target without extreme under-eating
        diff_ratio = abs(cal_actual - cal_target) / cal_target
        cal_pct = max(0, min(100, int(round((1.0 - diff_ratio * 1.4) * 100))))
    else:
        cal_pct = min(100, int(round((cal_actual / cal_target) * 100)))

    water_target = max(0.5, float(day_plan["target_water_l"]))
    water_actual = float(checkin.get("actual_water_l") or 0.0)
    water_pct = min(100, int(round((water_actual / water_target) * 100)))

    sleep_target = float(day_plan.get("target_sleep_hrs", 7.5))
    sleep_actual = float(checkin.get("sleep_hours") or 0.0)
    sleep_pct = min(100, int(round((sleep_actual / max(1.0, sleep_target)) * 100)))

    score = int(
        round(
            ex_pct * 0.35
            + meal_pct * 0.25
            + prot_pct * 0.20
            + cal_pct * 0.10
            + water_pct * 0.10
        )
    )

    if score >= 85:
        status_label, status_color = "Crushed It 🔥", "#16a34a"
    elif score >= 65:
        status_label, status_color = "Solid Progress ✅", "#ea580c"
    elif score > 0:
        status_label, status_color = "Partial Day ⚡", "#d97706"
    else:
        status_label, status_color = "Logged · Needs Push", "#dc2626"

    return {
        "logged": True,
        "score": score,
        "status_label": status_label,
        "status_color": status_color,
        "ex_done": ex_done,
        "ex_total": len(planned_ex),
        "ex_pct": ex_pct,
        "meal_done": meal_done,
        "meal_total": len(planned_meals),
        "meal_pct": meal_pct,
        "prot_actual": prot_actual,
        "prot_target": prot_target,
        "prot_pct": prot_pct,
        "cal_actual": cal_actual,
        "cal_target": cal_target,
        "cal_pct": cal_pct,
        "water_actual": water_actual,
        "water_target": water_target,
        "water_pct": water_pct,
        "sleep_actual": sleep_actual,
        "sleep_target": sleep_target,
        "sleep_pct": sleep_pct,
    }


def _bar_html(pct: int, color: str) -> str:
    pct = max(0, min(100, int(pct)))
    return (
        f'<div style="height:7px;width:100%;border-radius:999px;background:#e5e7eb;overflow:hidden;margin-top:4px;">'
        f'<div style="height:100%;width:{pct}%;border-radius:999px;background:{color};"></div></div>'
    )


def render_plan_overview_html(plan: Optional[Dict[str, Any]], checkins: Dict[int, Dict[str, Any]]) -> str:
    """Render top dashboard banner showing active goal, macros, and N-day journey tiles."""
    if not plan:
        return """
        <div style="border:1px dashed #cbd5e1; border-radius:16px; padding:20px; background:#f8fafc;
                    color:#334155; font-family:system-ui,-apple-system,sans-serif;">
          <h3 style="margin:0 0 6px; color:#0f172a;">No Active Personal Guide Plan Yet</h3>
          <p style="margin:0; font-size:14px;">
            Choose your body goal (<strong>Lean</strong> or <strong>Bulky</strong>), select <strong>Veg / Non-Veg</strong> diet,
            pick your plan duration (<strong>15 / 30 / 45 / 60 / 90 days</strong>), and click
            <strong>Generate My Personal Plan</strong> above to unlock your personalized workouts, diet plan, and nightly reports.
          </p>
        </div>
        """

    total_days = int(plan["duration_days"])
    logged_days = len(checkins)
    scores = [
        compute_day_score(plan["days"][d - 1], checkins[d], plan["goal"])["score"]
        for d in checkins
        if 1 <= d <= len(plan["days"])
    ]
    avg_score = int(round(sum(scores) / len(scores))) if scores else 0
    progress_pct = int(round((logged_days / max(1, total_days)) * 100))

    # Build compact N-day visual streak strip
    tiles = []
    for day_obj in plan["days"]:
        d_num = int(day_obj["day_number"])
        ci = checkins.get(d_num)
        if ci:
            sc = compute_day_score(day_obj, ci, plan["goal"])["score"]
            if sc >= 80:
                bg, fg = "#16a34a", "#ffffff"
            elif sc >= 50:
                bg, fg = "#f59e0b", "#ffffff"
            else:
                bg, fg = "#ef4444", "#ffffff"
            tip = f"Day {d_num}: {sc}%"
        else:
            bg, fg = "#e5e7eb", "#52525b"
            tip = f"Day {d_num}: Pending"
        tiles.append(
            f'<span title="{escape(tip)}" style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:26px;height:26px;border-radius:7px;font-size:11px;font-weight:700;background:{bg};color:{fg};">{d_num}</span>'
        )

    return f"""
    <div style="border:1px solid #e5e7eb; border-radius:18px; padding:18px;
                background:linear-gradient(135deg, #fff7ed 0%, #ffffff 55%, #f0fdf4 100%);
                color:#171717; font-family:system-ui,-apple-system,sans-serif;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px;">
        <div>
          <div style="font-size:12px; font-weight:700; color:#ea580c; text-transform:uppercase; letter-spacing:0.05em;">
            Active {total_days}-Day Personal Guide
          </div>
          <h3 style="margin:2px 0 0; font-size:20px; font-weight:700; color:#111827;">
            {escape(plan['goal'])}
          </h3>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:6px;">
          <span style="padding:5px 10px; border-radius:999px; background:#ecfdf5; border:1px solid #6ee7b7; color:#047857; font-size:12px; font-weight:700;">🥗 {escape(plan['diet_type'])}</span>
          <span style="padding:5px 10px; border-radius:999px; background:#eff6ff; border:1px solid #93c5fd; color:#1d4ed8; font-size:12px; font-weight:700;">🎯 Focus: {escape(plan['focus_area'])}</span>
          <span style="padding:5px 10px; border-radius:999px; background:#f4f4f5; border:1px solid #d4d4d8; color:#27272a; font-size:12px; font-weight:600;">🌙 Nightly Report: {escape(plan['report_time'])}</span>
        </div>
      </div>

      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(125px, 1fr)); gap:10px; margin-bottom:14px;">
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">DAILY CALORIES</div>
          <div style="font-size:18px; font-weight:800; color:#111827;">{plan['target_calories']:,} <span style="font-size:12px;font-weight:600;color:#6b7280;">kcal</span></div>
        </div>
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">DAILY PROTEIN</div>
          <div style="font-size:18px; font-weight:800; color:#dc2626;">{plan['target_protein_g']} <span style="font-size:12px;font-weight:600;color:#6b7280;">g</span></div>
        </div>
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">CARBS / FATS</div>
          <div style="font-size:16px; font-weight:800; color:#111827;">{plan['target_carbs_g']}g / {plan['target_fats_g']}g</div>
        </div>
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">DAILY WATER</div>
          <div style="font-size:18px; font-weight:800; color:#0284c7;">{plan['target_water_l']} <span style="font-size:12px;font-weight:600;color:#6b7280;">L</span></div>
        </div>
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">DAYS LOGGED</div>
          <div style="font-size:18px; font-weight:800; color:#16a34a;">{logged_days} / {total_days} <span style="font-size:12px;font-weight:600;color:#6b7280;">({progress_pct}%)</span></div>
        </div>
        <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:10px 12px;">
          <div style="font-size:11px; color:#6b7280; font-weight:600;">AVG NIGHTLY SCORE</div>
          <div style="font-size:18px; font-weight:800; color:#ea580c;">{avg_score}%</div>
        </div>
      </div>

      <div style="font-size:12px; font-weight:700; color:#374151; margin-bottom:6px;">
        {total_days}-Day Consistency Tracker
        <span style="font-weight:500; color:#6b7280; margin-left:6px;">(Green ≥80% · Amber 50–79% · Red &lt;50% · Grey Upcoming)</span>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:5px;">
        {"".join(tiles)}
      </div>
    </div>
    """


def render_day_plan_html(plan: Optional[Dict[str, Any]], day_number: int) -> str:
    """Render the selected day's Planned Workout and Personalized Veg/Non-Veg Diet Plan."""
    if not plan:
        return ""
    idx = max(0, min(len(plan["days"]) - 1, int(day_number) - 1))
    day_obj = plan["days"][idx]

    ex_items = "".join(
        f'<li style="margin:6px 0; font-size:13.5px; color:#1f2937;"><strong>{escape(ex)}</strong></li>'
        for ex in day_obj["exercises"]
    )
    meal_items = "".join(
        f"""
        <div style="padding:9px 11px; border-radius:10px; background:#f8fafc; border:1px solid #e2e8f0; margin-bottom:8px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <span style="font-size:12.5px; font-weight:700; color:#047857;">{escape(m['slot'])}</span>
            <span style="font-size:11.5px; font-weight:700; color:#475569;">{m['calories']} kcal · {m['protein_g']}g protein</span>
          </div>
          <div style="font-size:13px; color:#334155; margin-top:3px;">{escape(m['description'])}</div>
        </div>
        """
        for m in day_obj["meals"]
    )

    return f"""
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(290px, 1fr)); gap:16px;
                font-family:system-ui,-apple-system,sans-serif; color:#171717;">
      <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:14px; padding:15px;">
        <div style="font-size:11.5px; font-weight:700; color:#ea580c; text-transform:uppercase; letter-spacing:0.04em;">
          Day {day_obj['day_number']} of {plan['duration_days']} · {escape(day_obj['date'])} · {escape(day_obj['phase'])}
        </div>
        <h4 style="margin:4px 0 10px; font-size:17px; font-weight:700; color:#111827;">
          🏋️ Planned Workout: {escape(day_obj['workout_title'])}
        </h4>
        <ul style="margin:0; padding-left:20px;">{ex_items}</ul>
        <div style="margin-top:10px; padding:8px 10px; border-radius:8px; background:#fff7ed; font-size:12.5px; color:#9a3412;">
          Target Cardio: <strong>{day_obj['target_cardio_min']} min</strong> · Hydration: <strong>{day_obj['target_water_l']} L</strong> · Sleep: <strong>{day_obj['target_sleep_hrs']} hrs</strong>
        </div>
      </div>

      <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:14px; padding:15px;">
        <div style="font-size:11.5px; font-weight:700; color:#059669; text-transform:uppercase; letter-spacing:0.04em;">
          Personalized {escape(plan['diet_type'])} Menu
        </div>
        <h4 style="margin:4px 0 10px; font-size:17px; font-weight:700; color:#111827;">
          🍽️ Planned Meals ({day_obj['target_calories']} kcal · {day_obj['target_protein_g']}g protein)
        </h4>
        {meal_items}
      </div>
    </div>
    """


def render_nightly_report_html(
    plan: Optional[Dict[str, Any]],
    day_number: int,
    checkins: Dict[int, Dict[str, Any]],
) -> str:
    """Render the Nightly Planned vs. Achieved accountability report for the selected day."""
    if not plan:
        return ""
    idx = max(0, min(len(plan["days"]) - 1, int(day_number) - 1))
    day_obj = plan["days"][idx]
    d_num = int(day_obj["day_number"])
    ci = checkins.get(d_num)
    stats = compute_day_score(day_obj, ci, plan["goal"])

    done_ex = set((ci or {}).get("completed_exercises") or [])
    done_meals = set((ci or {}).get("completed_meals") or [])

    ex_checklist = "".join(
        f'<div style="font-size:12.5px; padding:3px 0; color:{"#15803d" if e in done_ex else "#6b7280"};">'
        f'{"✅" if e in done_ex else "⬜"} {escape(e)}</div>'
        for e in day_obj["exercises"]
    )
    meal_checklist = "".join(
        f'<div style="font-size:12.5px; padding:3px 0; color:{"#15803d" if m["slot"] in done_meals else "#475569"};">'
        f'{"✅" if m["slot"] in done_meals else "⬜"} <strong style="color:{"#15803d" if m["slot"] in done_meals else "#1e293b"};">{escape(m["slot"])}</strong> ({m["calories"]} kcal · {m["protein_g"]}g P)</div>'
        for m in day_obj["meals"]
    )

    # Smart nightly takeaway
    if not stats["logged"]:
        takeaway = (
            f"Nightly report for Day {d_num} ({day_obj['date']}) is waiting for your check-in. "
            "Tick off the exercises and meals you completed above and click **Save Nightly Check-In** to see your Planned vs. Achieved score!"
        )
    else:
        tips = []
        if stats["ex_done"] == stats["ex_total"]:
            tips.append("You completed 100% of your planned workout exercises.")
        else:
            missed = stats["ex_total"] - stats["ex_done"]
            tips.append(f"You completed {stats['ex_done']}/{stats['ex_total']} planned exercises ({missed} missed — prioritize those first next session).")

        prot_gap = round(stats["prot_target"] - stats["prot_actual"])
        if prot_gap <= 5:
            tips.append(f"Protein target nailed ({stats['prot_actual']:g}g / {stats['prot_target']:g}g) — great for muscle recovery overnight.")
        else:
            suggestion = "paneer/Greek yogurt or a whey/plant shake" if "Veg" in plan["diet_type"] else "Greek yogurt, boiled eggs, or a whey shake"
            tips.append(f"Protein is {prot_gap}g short of target — a quick serving of {suggestion} closes the gap.")

        if stats["water_actual"] < stats["water_target"] * 0.85:
            tips.append(f"Hydration was {stats['water_actual']:g}L vs {stats['water_target']:g}L planned — start tomorrow with 500 ml water upon waking.")
        if ci and ci.get("notes"):
            tips.append(f"Your reflection: \"{ci['notes']}\"")
        takeaway = " ".join(tips)

    return f"""
    <div style="border:2px solid {stats['status_color']}33; border-radius:18px; padding:18px;
                background:linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
                color:#f8fafc; font-family:system-ui,-apple-system,sans-serif;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:14px;">
        <div>
          <div style="font-size:12px; font-weight:700; color:#a3e635; text-transform:uppercase; letter-spacing:0.06em;">
            🌙 Nightly Planned vs. Achieved Report · {escape(plan['report_time'])}
          </div>
          <h3 style="margin:3px 0 0; font-size:20px; font-weight:800; color:#ffffff;">
            Day {d_num} of {plan['duration_days']} ({escape(day_obj['date'])}) — {escape(day_obj['workout_title'])}
          </h3>
        </div>
        <div style="display:flex; align-items:center; gap:10px;">
          <div style="text-align:right;">
            <div style="font-size:11px; color:#94a3b8; font-weight:600;">DAILY ACHIEVEMENT</div>
            <div style="font-size:26px; font-weight:800; color:#a3e635; line-height:1.1;">{stats['score']}%</div>
          </div>
          <span style="padding:7px 13px; border-radius:999px; background:{stats['status_color']}; color:#ffffff; font-size:12.5px; font-weight:700;">
            {escape(stats['status_label'])}
          </span>
        </div>
      </div>

      <!-- Planned vs Achieved Metrics Grid -->
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(165px, 1fr)); gap:10px; margin-bottom:14px;">
        <div style="background:#ffffff; color:#111827; border-radius:12px; padding:11px 13px;">
          <div style="font-size:11px; font-weight:700; color:#6b7280;">WORKOUT (PLANNED vs DONE)</div>
          <div style="font-size:16px; font-weight:800; color:#0f172a; margin-top:2px;">{stats['ex_done']} / {stats['ex_total']} exercises</div>
          {_bar_html(stats['ex_pct'], '#16a34a')}
        </div>
        <div style="background:#ffffff; color:#111827; border-radius:12px; padding:11px 13px;">
          <div style="font-size:11px; font-weight:700; color:#6b7280;">DIET MEALS ({escape(plan['diet_type'].split()[0].upper())})</div>
          <div style="font-size:16px; font-weight:800; color:#0f172a; margin-top:2px;">{stats['meal_done']} / {stats['meal_total']} meals</div>
          {_bar_html(stats['meal_pct'], '#059669')}
        </div>
        <div style="background:#ffffff; color:#111827; border-radius:12px; padding:11px 13px;">
          <div style="font-size:11px; font-weight:700; color:#6b7280;">PROTEIN ACHIEVED</div>
          <div style="font-size:16px; font-weight:800; color:#0f172a; margin-top:2px;">{stats['prot_actual']:g}g / {stats['prot_target']:g}g</div>
          {_bar_html(stats['prot_pct'], '#ef4444')}
        </div>
        <div style="background:#ffffff; color:#111827; border-radius:12px; padding:11px 13px;">
          <div style="font-size:11px; font-weight:700; color:#6b7280;">CALORIES ACHIEVED</div>
          <div style="font-size:16px; font-weight:800; color:#0f172a; margin-top:2px;">{stats['cal_actual']:,.0f} / {stats['cal_target']:,.0f}</div>
          {_bar_html(stats['cal_pct'], '#f97316')}
        </div>
        <div style="background:#ffffff; color:#111827; border-radius:12px; padding:11px 13px;">
          <div style="font-size:11px; font-weight:700; color:#6b7280;">WATER / SLEEP</div>
          <div style="font-size:15px; font-weight:800; color:#0f172a; margin-top:2px;">{stats['water_actual']:g}L / {stats['water_target']:g}L · {stats['sleep_actual']:g}h</div>
          {_bar_html(stats['water_pct'], '#0284c7')}
        </div>
      </div>

      <!-- Detailed Planned vs Achieved Checklists -->
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; margin-bottom:12px;">
        <div style="background:#ffffff; border-radius:12px; padding:12px 14px;">
          <div style="font-size:12px; font-weight:700; color:#111827; margin-bottom:6px;">🏋️ Planned Exercises Breakdown</div>
          {ex_checklist}
        </div>
        <div style="background:#ffffff; border-radius:12px; padding:12px 14px;">
          <div style="font-size:12px; font-weight:700; color:#111827; margin-bottom:6px;">🍽️ Planned Meals Breakdown</div>
          {meal_checklist}
        </div>
      </div>

      <div style="padding:11px 14px; border-radius:10px; background:#1e293b; border:1px solid #334155;">
        <div style="font-size:11.5px; font-weight:700; color:#a3e635; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:3px;">
          Nightly Coach Summary
        </div>
        <div style="font-size:13.5px; color:#e2e8f0; line-height:1.5;">{escape(takeaway)}</div>
      </div>
    </div>
    """


def build_nightly_history_rows(
    plan: Optional[Dict[str, Any]], checkins: Dict[int, Dict[str, Any]]
) -> List[List[str]]:
    """Return table rows summarizing every day in the N-day plan (Planned vs. Achieved)."""
    if not plan:
        return []
    rows: List[List[str]] = []
    for day_obj in plan["days"]:
        d_num = int(day_obj["day_number"])
        ci = checkins.get(d_num)
        st = compute_day_score(day_obj, ci, plan["goal"])
        rows.append(
            [
                f"Day {d_num}",
                day_obj["date"],
                day_obj["workout_title"],
                f"{st['ex_done']}/{st['ex_total']}",
                f"{st['meal_done']}/{st['meal_total']}",
                f"{st['prot_actual']:g}g / {st['prot_target']:g}g" if st["logged"] else f"- / {st['prot_target']:g}g",
                f"{st['cal_actual']:,.0f} / {st['cal_target']:,.0f}" if st["logged"] else f"- / {st['cal_target']:,.0f}",
                f"{st['score']}%" if st["logged"] else "-",
                st["status_label"],
            ]
        )
    return rows


def plan_to_markdown_export(
    plan: Dict[str, Any], checkins: Dict[int, Dict[str, Any]], selected_day: int
) -> str:
    """Export the personalized plan and nightly Planned vs. Achieved report to Markdown."""
    lines = [
        f"# M-fitness {plan['duration_days']}-Day Personal Guide Plan",
        "",
        f"- **Goal:** {plan['goal']}",
        f"- **Diet Preference:** {plan['diet_type']}",
        f"- **Body Focus:** {plan['focus_area']} ({plan['level']})",
        f"- **Daily Targets:** {plan['target_calories']} kcal | {plan['target_protein_g']}g Protein | {plan['target_carbs_g']}g Carbs | {plan['target_fats_g']}g Fats | {plan['target_water_l']}L Water",
        f"- **Nightly Report Schedule:** {plan['report_time']}",
        "",
        "## Planned vs. Achieved Log",
        "| Day | Date | Planned Workout | Exercises | Meals | Protein | Calories | Score | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in build_nightly_history_rows(plan, checkins):
        lines.append("| " + " | ".join(r) + " |")

    idx = max(0, min(len(plan["days"]) - 1, int(selected_day) - 1))
    d_obj = plan["days"][idx]
    lines.extend(
        [
            "",
            f"## Highlighted Day — Day {d_obj['day_number']} ({d_obj['date']})",
            f"### Workout: {d_obj['workout_title']}",
        ]
    )
    for ex in d_obj["exercises"]:
        lines.append(f"- {ex}")
    lines.append(f"\n### {plan['diet_type']} Meals")
    for m in d_obj["meals"]:
        lines.append(f"- **{m['slot']}** ({m['calories']} kcal, {m['protein_g']}g protein): {m['description']}")
    return "\n".join(lines)


def save_day_checkin_and_reload(
    day_number: int,
    completed_exercises: List[str],
    completed_meals: List[str],
    actual_protein_g: float,
    actual_calories: float,
    actual_water_l: float,
    sleep_hours: float,
    cardio_minutes: float,
    notes: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    """Persist check-in for the active plan day and return refreshed plan + checkins."""
    plan = get_active_training_plan()
    if not plan:
        return None, {}
    idx = max(0, min(len(plan["days"]) - 1, int(day_number) - 1))
    day_obj = plan["days"][idx]
    upsert_daily_checkin(
        plan_id=int(plan["id"]),
        day_number=int(day_obj["day_number"]),
        checkin_date=day_obj["date"],
        completed_exercises=list(completed_exercises or []),
        completed_meals=list(completed_meals or []),
        actual_protein_g=float(actual_protein_g or 0.0),
        actual_calories=float(actual_calories or 0.0),
        actual_water_l=float(actual_water_l or 0.0),
        sleep_hours=float(sleep_hours or 0.0),
        cardio_minutes=float(cardio_minutes or 0.0),
        notes=notes or "",
    )
    return plan, get_plan_checkins(int(plan["id"]))
