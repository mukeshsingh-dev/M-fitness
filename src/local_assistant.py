"""Built-in local fitness and nutrition assistant for M-fitness.

Provides immediate out-of-the-box chat functionality (workout logging, progress
lookup, last-workout table, workout deletion, PDF/MD/TXT plan export, and
evidence-based gym/nutrition guidance) when no Gemini API key is configured.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, List, Optional, Tuple

from db_operations import (
    add_sets,
    create_workout,
    delete_last_workout_with_sets,
    get_exercise_series,
    get_last_workout_with_sets,
)
from exercise_visuals import EXERCISE_METADATA
from tools import save_to_md_file, save_to_pdf_file, save_to_txt_file
from utils import merge_set_notes, normalize_date_input
from workout_validation import validate_and_normalize_workout_payload

LOCAL_MODE_NOTE = (
    "\n\n---\n"
    "*Built-in Local Mode · Add a Gemini API key in **API & Model Settings** above "
    "(or set `GEMINI_API_KEY` in `.env`) to enable full Gemini AI coaching.*"
)

FULL_BODY_3_DAY_PLAN = """### 3-Day Full-Body Strength Program

**Schedule:** Mon / Wed / Fri (rest at least 1 day between sessions) · **Rest:** 2–3 min on main lifts, 60–90s on accessories.

#### Day 1 — Squat & Horizontal Push Focus
| Exercise | Sets × Reps | Target RPE |
| --- | --- | --- |
| Barbell Squat | 4 × 5 | 7.5–8 |
| Dumbbell Bench Press | 4 × 6–8 | 8 |
| Seated Cable Row | 3 × 8–10 | 8 |
| Romanian Deadlift | 3 × 8 | 7.5 |
| Plank | 3 × 45s | Controlled |

#### Day 2 — Hinge & Vertical Push Focus
| Exercise | Sets × Reps | Target RPE |
| --- | --- | --- |
| Romanian Deadlift | 4 × 6 | 8 |
| Barbell Overhead Press | 4 × 5–6 | 8 |
| Lat Pulldown | 4 × 8–10 | 8 |
| Walking Lunges | 3 × 10 / leg | 7.5 |
| Dumbbell Biceps Curl | 3 × 10–12 | 8.5 |

#### Day 3 — Balanced Strength & Posterior Chain
| Exercise | Sets × Reps | Target RPE |
| --- | --- | --- |
| Barbell Squat | 3 × 6 | 7.5 |
| Dumbbell Bench Press | 3 × 8 | 8 |
| Lat Pulldown or Seated Cable Row | 3 × 8–10 | 8 |
| Glute Bridge | 3 × 10–12 | 8 |
| Cable Triceps Pushdown | 3 × 10–12 | 8.5 |

**Progression:** Add 2.5 kg when you hit the top of the rep range on all sets with solid form."""

PPL_PLAN = """### Push / Pull / Legs (PPL) Split for Hypertrophy

Run **3 days/week** (P / P / L) or **6 days/week** (P / P / L / Rest / P / P / L). Aim for 1–2 reps in reserve (RIR) on most working sets.

#### Push (Chest · Shoulders · Triceps)
- **Dumbbell Bench Press:** 4 × 6–10
- **Barbell Overhead Press:** 3 × 6–8
- **Incline Dumbbell Press:** 3 × 8–12
- **Dumbbell Lateral Raise:** 4 × 12–15
- **Cable Triceps Pushdown:** 3 × 10–15

#### Pull (Back · Rear Delts · Biceps)
- **Lat Pulldown:** 4 × 8–12
- **Seated Cable Row:** 4 × 8–12
- **Chest-Supported Row or Face Pull:** 3 × 12–15
- **Dumbbell Biceps Curl:** 3 × 10–12
- **Hammer Curl:** 2 × 12–15

#### Legs (Quads · Hamstrings · Glutes · Core)
- **Barbell Squat:** 4 × 6–8
- **Romanian Deadlift:** 4 × 8–10
- **Walking Lunges:** 3 × 10–12 / leg
- **Glute Bridge or Hip Thrust:** 3 × 10–12
- **Plank / Hanging Knee Raise:** 3 sets

**Key hypertrophy tip:** Track every session and aim to beat your previous reps or load gradually over 6–8 weeks."""

FAT_LOSS_MEAL_PLAN = """### 1-Week High-Protein Fat-Loss Meal Plan

**Daily Targets (adjust portions to your bodyweight):**
- **Protein:** 1.8–2.2 g/kg bodyweight (preserves muscle while losing fat)
- **Calorie deficit:** ~300–500 kcal below maintenance
- **Fiber & hydration:** 25–35 g fiber/day and 2.5–3.5 L water

| Day | Breakfast | Lunch | Dinner | High-Protein Snack |
| --- | --- | --- | --- | --- |
| **Mon** | Greek yogurt (250 g), berries, chia & scoop whey | Grilled chicken breast, quinoa & roasted broccoli | Baked salmon, sweet potato & green beans | Cottage cheese + apple |
| **Tue** | 3-egg + egg-white veggie omelet, 1 slice whole-grain toast | Turkey & avocado whole-wheat wrap + side salad | Lean beef stir-fry with mixed veggies & jasmine rice | Protein shake + almonds |
| **Wed** | Protein oats (oats, whey, cinnamon, banana) | Tuna salad bowl with chickpeas, cucumber & olive oil | Grilled chicken thighs, roasted zucchini & potatoes | Skyr yogurt + blueberries |
| **Thu** | Scrambled eggs, spinach, mushrooms & cottage cheese | Chicken burrito bowl (rice, black beans, salsa) | Baked cod/tilapia, asparagus & couscous | Hard-boiled eggs (2) + carrot sticks |
| **Fri** | Greek yogurt parfait with pumpkin seeds & strawberries | Grilled tofu or shrimp quinoa salad | Turkey meatballs with zucchini noodles & marinara | Whey shake + rice cakes |
| **Sat** | High-protein pancakes (oats, egg whites, whey) | Lean chicken Caesar-style salad (light yogurt dressing) | Grilled sirloin steak, roasted carrots & baked potato | Edamame (150 g) |
| **Sun** | 3 poached eggs, smoked salmon & sautéed spinach | Meal-prep chicken, brown rice & steamed greens | Herb-baked chicken breast, roasted squash & salad | Cottage cheese + pineapple |

*Tip: Ask me to **"save this meal plan as PDF"** if you'd like a downloadable copy!*"""

FITNESS_KEYWORDS = {
    "workout", "workouts", "gym", "train", "training", "exercise", "exercises",
    "lift", "lifting", "strength", "hypertrophy", "muscle", "muscles", "fat",
    "weight", "cut", "cutting", "bulk", "bulking", "lean", "cardio", "run",
    "running", "jog", "jogging", "hiit", "core", "abs", "legs", "chest", "back",
    "shoulders", "arms", "biceps", "triceps", "glutes", "hamstrings", "quads",
    "squat", "bench", "deadlift", "press", "row", "pulldown", "pullup", "pull-up",
    "curl", "lunge", "lunges", "plank", "climber", "bridge", "swing", "stretch",
    "mobility", "warmup", "warm-up", "cooldown", "sets", "reps", "rpe", "rir",
    "split", "ppl", "push", "pull", "upper", "lower", "full-body", "full body",
    "nutrition", "diet", "meal", "meals", "food", "protein", "carb", "carbs",
    "calories", "calorie", "macro", "macros", "creatine", "whey", "hydration",
    "water", "recovery", "sleep", "rest", "log", "progress", "history", "delete",
    "save", "export", "pdf", "markdown", "txt", "kg", "lbs", "lb", "bmi", "tdee",
    "routine", "plan", "program", "form", "posture", "technique", "dumbbell",
    "barbell", "kettlebell", "cable", "bodyweight",
}

GREETING_WORDS = {"hi", "hello", "hey", "yo", "help", "start", "thanks", "thank you"}


def _is_fitness_related(text: str) -> bool:
    low = text.lower().strip()
    if not low:
        return True
    clean_words = set(re.findall(r"[a-z0-9\-]+", low))
    if low in GREETING_WORDS or (len(clean_words) <= 3 and clean_words & GREETING_WORDS):
        return True
    if clean_words & FITNESS_KEYWORDS:
        return True
    for ex_name in EXERCISE_METADATA:
        if ex_name.lower() in low:
            return True
    return False


def _format_last_workout_table() -> str:
    workout, sets = get_last_workout_with_sets()
    if workout is None:
        return (
            "No workouts logged yet. Try saying:\n"
            "`Log workout: Bench Press 3 sets 8 reps 60kg`"
        )

    header = (
        f"### Last Logged Workout — {workout['workout_date']}"
        + (f" ({workout['notes']})" if workout.get("notes") else "")
        + "\n\n"
        "| Exercise | Set | Reps | Weight (kg) | Duration (min) | Distance (km) | Notes |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
    )
    rows = []
    for s in sets:
        reps = str(s["reps"]) if s["reps"] is not None else "-"
        weight = f"{s['weight']:g}" if s["weight"] is not None else "-"
        duration = f"{s['duration_minutes']:g}" if s["duration_minutes"] is not None else "-"
        distance = f"{s['distance_km']:g}" if s["distance_km"] is not None else "-"
        notes = str(s["notes"]) if s["notes"] else "-"
        rows.append(
            f"| {s['exercise_name']} | {s['set_number']} | {reps} | {weight} | {duration} | {distance} | {notes} |"
        )
    return header + "\n".join(rows)


def _try_log_workout(message: str) -> Optional[str]:
    low = message.lower()
    if not any(k in low for k in ("log workout", "log my workout", "logged", "log:")):
        # Also detect concise format like "log bench press 3x8 60kg"
        if not re.match(r"^\s*log\b", low):
            return None

    # Detect date
    date_str = "today"
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", low)
    if iso_match:
        date_str = iso_match.group(1)
    elif "yesterday" in low:
        date_str = "yesterday"
    elif "tomorrow" in low:
        date_str = "tomorrow"

    # Strip leading trigger phrase
    body = re.sub(r"^\s*(?:please\s+)?log(?:\s+my)?(?:\s+a)?(?:\s+workout)?\s*:?\s*", "", message, flags=re.I)
    body = re.sub(r"\b(today|yesterday|tomorrow|\d{4}-\d{2}-\d{2})\b", "", body, flags=re.I).strip(" ,.-:")

    # Split multiple exercises on semicolons or newlines
    chunks = [c.strip() for c in re.split(r"[;\n]+", body) if c.strip()]
    if not chunks:
        return (
            "Tell me the exercise, sets, reps, and weight (or cardio duration/distance) so I can log it.\n"
            "Example: `Log workout: Bench Press 3 sets 8 reps 60kg`"
        )

    entries = []
    for chunk in chunks:
        sets_count = 1
        reps: Optional[int] = None
        weight: Optional[float] = None
        duration: Optional[float] = None
        distance: Optional[float] = None

        # Check "3x8" or "3 x 10"
        sxr = re.search(r"(\d+)\s*[x×]\s*(\d+)", chunk, flags=re.I)
        if sxr:
            sets_count = int(sxr.group(1))
            reps = int(sxr.group(2))
        else:
            m_sets = re.search(r"(\d+)\s*sets?", chunk, flags=re.I)
            if m_sets:
                sets_count = int(m_sets.group(1))
            m_reps = re.search(r"(\d+)\s*reps?", chunk, flags=re.I)
            if m_reps:
                reps = int(m_reps.group(1))

        m_wt = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kgs|lb|lbs)\b", chunk, flags=re.I)
        if m_wt:
            val = float(m_wt.group(1))
            unit = m_wt.group(2).lower()
            weight = round(val * 0.453592, 1) if unit.startswith("lb") else val

        m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|mins|minutes?)\b", chunk, flags=re.I)
        if m_dur:
            duration = float(m_dur.group(1))

        m_dist = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilometers?)\b", chunk, flags=re.I)
        if m_dist:
            distance = float(m_dist.group(1))

        # Extract exercise name by removing numeric metric tokens
        ex_name = re.sub(
            r"(?:\d+\s*[x×]\s*\d+|\d+\s*sets?|\d+\s*reps?|\d+(?:\.\d+)?\s*(?:kg|kgs|lb|lbs|min|mins|minutes?|km|kilometers?)\b|\bat\b|\bfor\b|\bof\b|\bwith\b)",
            " ",
            chunk,
            flags=re.I,
        )
        ex_name = re.sub(r"[,:\-]+", " ", ex_name)
        ex_name = re.sub(r"\s+", " ", ex_name).strip().title()
        if not ex_name:
            ex_name = "Workout Exercise"

        if all(v is None for v in (reps, weight, duration, distance)):
            return (
                f"I caught **{ex_name}**, but I need at least reps, weight, duration, or distance to log it.\n"
                "Example: `Log workout: Bench Press 3 sets 8 reps 60kg`"
            )

        set_list = [
            {
                "set_number": i,
                "reps": reps,
                "weight": weight,
                "duration_minutes": duration,
                "distance_km": distance,
                "notes": None,
            }
            for i in range(1, max(1, min(sets_count, 20)) + 1)
        ]
        entries.append({"exercise_name": ex_name, "sets": set_list})

    payload = {
        "workout_date": normalize_date_input(date_str),
        "notes": "",
        "entries": entries,
    }
    try:
        normalized = validate_and_normalize_workout_payload(payload)
    except ValueError as exc:
        return f"Could not validate workout: {exc}"

    workout_id = create_workout(
        workout_date=normalized.workout_date, notes=normalized.notes or ""
    )
    total_sets = 0
    for entry in normalized.entries:
        set_rows = [
            {
                "set_number": s.set_number or idx,
                "reps": s.reps,
                "weight": s.weight,
                "duration_minutes": s.duration_minutes,
                "distance_km": s.distance_km,
                "notes": merge_set_notes(s.notes),
            }
            for idx, s in enumerate(entry.sets, start=1)
        ]
        add_sets(workout_id=workout_id, exercise_name=entry.exercise_name, set_rows=set_rows)
        total_sets += len(set_rows)

    return (
        f"Logged workout **#{workout_id}** on **{normalized.workout_date}** "
        f"with **{len(normalized.entries)}** exercise(s) and **{total_sets}** set(s).\n\n"
        + _format_last_workout_table()
    )


def _try_exercise_progress(message: str) -> Optional[str]:
    low = message.lower()
    if not any(k in low for k in ("progress", "history", "progression", "trend")):
        return None

    # Try matching known exercises first, then extract after "for"/"on"/"my"
    target = None
    for ex_name in EXERCISE_METADATA:
        if ex_name.lower() in low:
            target = ex_name
            break

    if not target:
        m = re.search(
            r"(?:progress|history|progression|trend)\s+(?:for|on|of|in)\s+([a-zA-Z\s\-]+)",
            message,
            flags=re.I,
        )
        if m:
            target = m.group(1).strip(" ?.!")
        else:
            m2 = re.search(r"my\s+([a-zA-Z\s\-]+?)\s+(?:exercise\s+)?(?:progress|history)", message, flags=re.I)
            if m2:
                target = m2.group(1).strip(" ?.!")

    if not target:
        return "Which exercise would you like to see progress for? (e.g., `Show my Bench Press progress`)"

    rows = get_exercise_series(exercise_name=target, limit=200)
    if not rows:
        return f"No logged sets found for **{target}** yet. Log a workout first to track progression!"

    lines = [f"### Progress History — {target}", ""]
    weights = []
    for workout_date, reps, weight, duration_minutes, distance_km in rows:
        parts = []
        if reps is not None:
            parts.append(f"{reps} reps")
        if weight is not None:
            parts.append(f"{weight:g} kg")
            weights.append(weight)
        if duration_minutes is not None:
            parts.append(f"{duration_minutes:g} min")
        if distance_km is not None:
            parts.append(f"{distance_km:g} km")
        lines.append(f"- **{workout_date}:** " + ", ".join(parts))

    if len(weights) >= 2:
        delta = weights[-1] - weights[0]
        direction = "up" if delta > 0 else ("down" if delta < 0 else "steady")
        lines.append(f"\n**Summary:** {len(rows)} logged set(s); weight trend is {direction} ({delta:+g} kg from first to latest set).")
    else:
        lines.append(f"\n**Summary:** {len(rows)} logged set(s) recorded.")
    return "\n".join(lines)


def _try_export_file(message: str, history_texts: List[Tuple[str, str]]) -> Optional[dict]:
    low = message.lower()
    if not any(k in low for k in ("save ", "export ", "download ")):
        return None
    if not any(k in low for k in ("pdf", "markdown", ".md", "md ", "txt", "text", "file")):
        return None

    # Find content to save: either requested plan or latest assistant reply
    content = ""
    if "meal" in low or "fat loss" in low:
        content = FAT_LOSS_MEAL_PLAN
        label = "meal plan"
    elif "ppl" in low or "push/pull/legs" in low or "hypertrophy" in low:
        content = PPL_PLAN
        label = "push/pull/legs plan"
    elif "full-body" in low or "full body" in low or "3-day" in low or "workout" in low:
        content = FULL_BODY_3_DAY_PLAN
        label = "workout plan"
    else:
        for role, text in reversed(history_texts):
            if role == "assistant" and text.strip():
                content = text.split("\n\n---\n*Built-in Local Mode")[0].strip()
                break
        label = "plan"

    if not content:
        content = FULL_BODY_3_DAY_PLAN
        label = "workout plan"

    if "pdf" in low:
        path = save_to_pdf_file.invoke({"content": content})
        fmt = "PDF"
    elif "markdown" in low or re.search(r"\bmd\b", low):
        path = save_to_md_file.invoke({"content": content})
        fmt = "Markdown"
    else:
        plain = re.sub(r"[#*_`]+", "", content)
        path = save_to_txt_file.invoke({"content": plain})
        fmt = "TXT"

    return {"text": f"Saved {label} as {fmt}" + LOCAL_MODE_NOTE, "files": [path]}


def _protein_guidance(message: str) -> str:
    m_kg = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|kilos?|kilograms?)\b", message, flags=re.I)
    m_lb = re.search(r"(\d+(?:\.\d+)?)\s*(?:lb|lbs|pounds?)\b", message, flags=re.I)
    if m_kg:
        kg = float(m_kg.group(1))
        lo, hi = round(kg * 1.6), round(kg * 2.2)
        per_meal_lo, per_meal_hi = round(lo / 4), round(hi / 4)
        return (
            f"### Daily Protein Target for {kg:g} kg\n\n"
            f"- **Recommended range:** **{lo}–{hi} g of protein/day** (`1.6–2.2 g/kg` for strength & muscle growth)\n"
            f"- **Sweet spot for getting stronger:** ~**{round(kg * 1.8)}–{round(kg * 2.0)} g/day**\n"
            f"- **Meal distribution:** Aim for **{per_meal_lo}–{per_meal_hi} g per meal** across 3–4 meals\n"
            f"- **Great sources:** Chicken breast, lean beef, eggs, Greek yogurt, cottage cheese, fish, tofu/tempeh, and whey/plant protein."
        )
    if m_lb:
        lb = float(m_lb.group(1))
        kg = lb * 0.453592
        lo, hi = round(kg * 1.6), round(kg * 2.2)
        return (
            f"### Daily Protein Target for {lb:g} lbs ({kg:.1f} kg)\n\n"
            f"- **Recommended range:** **{lo}–{hi} g of protein/day** (`0.7–1.0 g/lb`)\n"
            f"- Split across 3–4 meals of ~{round(lo / 4)}–{round(hi / 4)} g protein each to maximize muscle protein synthesis."
        )
    return (
        "### Daily Protein Guidelines\n\n"
        "- **Strength & hypertrophy:** `1.6–2.2 g` per kg of bodyweight (`0.7–1.0 g/lb`)\n"
        "- **Fat loss (muscle retention):** aim toward the upper end (`1.8–2.2 g/kg`)\n"
        "- Tell me your bodyweight (e.g., `75 kg`) and I'll calculate your exact daily target!"
    )


def local_fitness_chat(
    message: str,
    history_texts: List[Tuple[str, str]],
    attached_files: Optional[List[str]] = None,
) -> Any:
    """Handle chat locally using SQLite tools, export tools, and curated coaching."""
    text = (message or "").strip()
    files = list(attached_files or [])
    low = text.lower()

    if files:
        names = [Path(p).name for p in files]
        text_previews: List[str] = []
        for p in files:
            fp = Path(p)
            if fp.is_file() and fp.suffix.lower() in {".txt", ".md", ".csv", ".json", ".log"}:
                try:
                    snippet = fp.read_text(encoding="utf-8", errors="replace").strip()[:500]
                    if snippet:
                        text_previews.append(f"**{fp.name}:**\n```\n{snippet}\n```")
                except OSError:
                    pass
        if not text:
            summary = f"Received **{len(files)}** attachment(s): {', '.join(f'`{n}`' for n in names)}."
            if text_previews:
                summary += "\n\n**Extracted preview:**\n" + "\n\n".join(text_previews)
            summary += (
                "\n\nConnect your Gemini API key in **API & Model Settings** above for full visual analysis of "
                "meal photos, form checks, and PDFs—or tell me what you'd like to log or plan from this file!"
            )
            return summary + LOCAL_MODE_NOTE
        # If text was also provided with a text attachment, let normal routing handle it and note the attachment
        if text_previews:
            text = text + "\n" + "\n".join(text_previews)

    if not text:
        return "Ask me anything about workouts, exercise form, nutrition, or attach a meal photo/workout file!" + LOCAL_MODE_NOTE

    # 1. File export request
    exported = _try_export_file(text, history_texts)
    if exported is not None:
        return exported

    # 2. Delete last workout
    if any(k in low for k in ("delete last workout", "delete the last workout", "remove last workout", "delete latest workout")):
        deleted = delete_last_workout_with_sets()
        if deleted is None:
            return "No workouts logged yet." + LOCAL_MODE_NOTE
        return (
            f"Deleted workout **#{deleted['id']}** from **{deleted['workout_date']}** "
            f"and **{deleted['deleted_sets']}** related set(s)." + LOCAL_MODE_NOTE
        )

    # 3. Last / latest workout lookup
    if any(k in low for k in ("last workout", "latest workout", "last logged workout", "recent workout")):
        return _format_last_workout_table() + LOCAL_MODE_NOTE

    # 4. Log workout
    logged = _try_log_workout(text)
    if logged is not None:
        return logged + LOCAL_MODE_NOTE

    # 5. Progress lookup
    progress = _try_exercise_progress(text)
    if progress is not None:
        return progress + LOCAL_MODE_NOTE

    # 6. Enforce fitness & nutrition scope
    if not _is_fitness_related(text):
        return (
            "I'm **M-fitness**, focused strictly on **gym training, workouts, strength/hypertrophy, and healthy eating**. "
            "Ask me for a workout split, protein target, meal plan, exercise form cues, or to log your sets!"
            + LOCAL_MODE_NOTE
        )

    # 7. Specific exercise form query from library
    for ex_name, meta in EXERCISE_METADATA.items():
        if ex_name.lower() in low and any(
            k in low for k in ("form", "how", "posture", "cue", "cues", "tip", "tips", "technique", "muscle")
        ):
            cps = "\n".join(f"- **{lbl}:** {txt}" for lbl, txt in meta["checkpoints"])  # type: ignore[index]
            return (
                f"### {ex_name} — Form Guide\n"
                f"**Target muscles:** {meta['muscles']} · **Tempo:** {meta['tempo']}\n\n"
                f"{meta['cue']}\n\n"
                f"{cps}\n\n"
                "*(Open the **Exercise Library** tab to watch the animated joint-locked posture demo.)*"
                + LOCAL_MODE_NOTE
            )

    # 8. Protein / nutrition calculation
    if "protein" in low:
        return _protein_guidance(text) + LOCAL_MODE_NOTE

    # 9. Meal plan / fat loss
    if any(k in low for k in ("meal plan", "fat loss", "lose fat", "diet plan", "eating plan")):
        return FAT_LOSS_MEAL_PLAN + LOCAL_MODE_NOTE

    # 10. Push/Pull/Legs
    if any(k in low for k in ("push/pull/legs", "push pull legs", "ppl")):
        return PPL_PLAN + LOCAL_MODE_NOTE

    # 11. Full-body / 3-day workout
    if any(k in low for k in ("full-body", "full body", "3-day", "3 day", "workout plan", "workout routine", "strength")):
        return FULL_BODY_3_DAY_PLAN + LOCAL_MODE_NOTE

    # 12. General helpful response
    return (
        "### M-fitness Coach (Local Mode)\n\n"
        "Here's what I can help you with right now:\n"
        "- **Workout Plans:** Ask for a *3-day full-body strength plan* or a *Push/Pull/Legs hypertrophy split*\n"
        "- **Nutrition & Macros:** Ask *\"How much protein do I need at 75 kg?\"* or *\"1-week fat-loss meal plan\"*\n"
        "- **Log Workouts:** Say *\"Log workout: Bench Press 3 sets 8 reps 60kg\"*\n"
        "- **Track Progress:** Ask *\"Show my last logged workout\"* or *\"Show my Bench Press progress\"*\n"
        "- **Export Plans:** Say *\"Save workout plan as PDF\"* (or Markdown / TXT)\n"
        "- **Form Guides:** Ask about any exercise from the **Exercise Library** tab!"
        + LOCAL_MODE_NOTE
    )
