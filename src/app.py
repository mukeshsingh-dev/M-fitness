import os
import re
import tempfile
from pathlib import Path
from typing import Any, List, Tuple

from dotenv import load_dotenv
import gradio as gr
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from db_operations import get_active_training_plan, get_plan_checkins
from exercise_visuals import (
    EXERCISES,
    EXERCISE_GROUP_ORDER,
    EXERCISE_METADATA,
    EXERCISE_POSTURE_CARDS,
    exercise_demo_html,
    get_exercises_for_group,
    get_gallery_cards_for_group,
    get_gallery_items_for_group,
    render_group_summary_html,
)
from local_assistant import local_fitness_chat
from personal_guide import (
    DIET_OPTIONS,
    DURATION_OPTIONS,
    FOCUS_OPTIONS,
    GOAL_OPTIONS,
    LEVEL_OPTIONS,
    REPORT_TIME_OPTIONS,
    build_nightly_history_rows,
    compute_day_score,
    generate_personal_plan,
    plan_to_markdown_export,
    render_day_plan_html,
    render_nightly_report_html,
    render_plan_overview_html,
    save_day_checkin_and_reload,
)
from prompts import SYSTEM_PROMPT
from tools import (
    delete_last_workout,
    get_exercise_progress,
    get_last_workout,
    log_workout,
    save_to_md_file,
    save_to_pdf_file,
    save_to_txt_file,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
ASSETS_DIR = PROJECT_ROOT / "assets"
MFITNESS_ICON_PATH = str(ASSETS_DIR / "arlo.png")

load_dotenv(ENV_PATH)

DEFAULT_MODEL = "gemini-helium"
AVAILABLE_MODELS = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
]
_DEPRECATED_MODEL_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-", "gemini-4-argon")


def normalize_model_name(model_name: str | None) -> str:
    """Return a valid current Gemini model ID, upgrading deprecated defaults."""
    raw = (model_name or "").strip()
    if not raw or raw.startswith(_DEPRECATED_MODEL_PREFIXES):
        return DEFAULT_MODEL
    return raw


def _initial_api_key() -> str:
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


RUNTIME_CONFIG: dict[str, str] = {
    "api_key": _initial_api_key(),
    "model": normalize_model_name(os.environ.get("MODEL")),
    "key_source": "env" if _initial_api_key() else "none",
}


def get_active_api_key() -> str:
    """Return active Gemini API key from runtime settings or environment."""
    return (
        RUNTIME_CONFIG.get("api_key")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def get_active_model() -> str:
    return normalize_model_name(RUNTIME_CONFIG.get("model") or os.environ.get("MODEL"))


def _mask_key(key: str) -> str:
    if len(key) <= 8:
        return "••••"
    return f"{key[:4]}…{key[-4:]}"


def status_banner_markdown() -> str:
    key = get_active_api_key()
    model = get_active_model()
    if key:
        source_label = "`.env` / environment" if RUNTIME_CONFIG.get("key_source") == "env" else "session settings"
        return (
            f"**Status:** 🟢 **Gemini AI Connected** · Model: `{model}` · "
            f"Key (`{_mask_key(key)}`) loaded from {source_label}."
        )
    return (
        "**Status:** 🟡 **Built-in Local Mode** — Workout logging, progress tracking, plans & exports work right now. "
        "Add a free [Google AI Studio Gemini API key](https://aistudio.google.com/apikey) below to enable full Gemini AI coaching."
    )


def _upsert_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Safely update or append key=value entries in local .env file."""
    lines: List[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: List[str] = []
    for line in lines:
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m and m.group(1) in remaining:
            key_name = m.group(1)
            new_lines.append(f"{key_name}={remaining.pop(key_name)}")
        else:
            new_lines.append(line)

    for key_name, val in remaining.items():
        new_lines.append(f"{key_name}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def apply_api_settings(api_key_input: str, model_choice: str, save_to_env: bool = False) -> Tuple[str, str]:
    """Apply Gemini API key and model selection for the running session (and optionally .env)."""
    cleaned_model = normalize_model_name(model_choice)
    RUNTIME_CONFIG["model"] = cleaned_model
    os.environ["MODEL"] = cleaned_model

    cleaned_key = (api_key_input or "").strip()
    if cleaned_key:
        RUNTIME_CONFIG["api_key"] = cleaned_key
        RUNTIME_CONFIG["key_source"] = "env" if save_to_env else "session"
        os.environ["GEMINI_API_KEY"] = cleaned_key

    if save_to_env:
        updates = {"MODEL": cleaned_model}
        if cleaned_key:
            updates["GEMINI_API_KEY"] = cleaned_key
        try:
            _upsert_env_file(ENV_PATH, updates)
            note = "Saved to local `.env`."
        except OSError as exc:
            note = f"Applied for session, but could not write `.env`: {exc}"
        return status_banner_markdown() + f" *{note}*", ""

    return status_banner_markdown(), ""


def clear_api_key() -> Tuple[str, str]:
    """Clear active runtime API key and switch back to Built-in Local Mode."""
    RUNTIME_CONFIG["api_key"] = ""
    RUNTIME_CONFIG["key_source"] = "none"
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GOOGLE_API_KEY", None)
    return status_banner_markdown(), ""


def content_to_text(content: Any) -> str:
    """Convert Gradio / LangChain / Gemini message content into clean plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        if "content" in content:
            return content_to_text(content["content"])
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                # Gemini/LangChain structured text block: {"type": "text", "text": "..."}
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif "text" in part and isinstance(part["text"], str):
                    parts.append(part["text"])
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


def normalize_history_pairs(history: List[Any]) -> List[Tuple[str, str]]:
    """Extract normalized (role, text) pairs from Gradio 6 or legacy tuple history."""
    pairs: List[Tuple[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            text = content_to_text(item.get("content")).strip()
            if role in ("user", "assistant") and text:
                pairs.append((role, text))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_text = content_to_text(item[0]).strip()
            bot_text = content_to_text(item[1]).strip()
            if user_text:
                pairs.append(("user", user_text))
            if bot_text:
                pairs.append(("assistant", bot_text))
    return pairs


def build_history_messages(history: List[Any]) -> List[AIMessage | HumanMessage]:
    """Build LangChain history messages from Gradio chat history."""
    messages: List[AIMessage | HumanMessage] = []
    for role, text in normalize_history_pairs(history):
        if role == "user":
            messages.append(HumanMessage(content=text))
        elif role == "assistant":
            messages.append(AIMessage(content=text))
    return messages


def extract_generated_files(messages: List[Any]) -> List[str]:
    """Return the most recent tool-returned file path (if any)."""
    found: List[str] = []
    for m in messages or []:
        if not isinstance(m, ToolMessage):
            continue
        text = content_to_text(m.content).strip()
        if text and os.path.isfile(text):
            found.append(text)
    return [found[-1]] if found else []


def _format_gemini_error(exc: Exception, model: str) -> str:
    msg = str(exc)
    low = msg.lower()
    if any(tok in low for tok in ("api_key_invalid", "api key not valid", "invalid api key", "401", "403", "permission_denied", "unauthenticated")):
        return (
            "**Gemini API key error:** The configured API key was rejected by Google Gemini.\n\n"
            "- Double-check your key in **API & Model Settings** above, or generate a new key at "
            "[Google AI Studio](https://aistudio.google.com/apikey).\n"
            "- You can also click **Use Local Mode** to keep using M-fitness without an API key."
        )
    if any(tok in low for tok in ("429", "resource_exhausted", "quota", "rate limit")):
        return (
            f"**Gemini rate limit / quota reached** for `{model}`.\n\n"
            "- Wait a moment and retry, switch to `gemini-3.5-flash-lite` in **API & Model Settings**, "
            "or click **Use Local Mode** to continue offline."
        )
    if any(tok in low for tok in ("404", "not found", "is not supported")):
        return (
            f"**Model `{model}` unavailable:** Please select `gemini-helium` or `gemini-3.5-flash-lite` "
            "in **API & Model Settings** above."
        )
    return f"Gemini request error (`{type(exc).__name__}`): {msg}"


def chat(message: str, history: List[Any]) -> Any:
    """Entrypoint function for M-fitness chat (Gemini AI when keyed, Built-in Local Mode otherwise)."""
    clean_message = content_to_text(message).strip()
    gemini_api_key = get_active_api_key()

    if not gemini_api_key:
        return local_fitness_chat(clean_message, normalize_history_pairs(history))

    model = get_active_model()
    try:
        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=0.3,
            google_api_key=gemini_api_key,
        )

        agent = create_agent(
            model=llm,
            tools=[
                save_to_md_file,
                save_to_pdf_file,
                save_to_txt_file,
                log_workout,
                get_exercise_progress,
                get_last_workout,
                delete_last_workout,
            ],
            system_prompt=SYSTEM_PROMPT,
        )

        state_messages = build_history_messages(history)
        state_messages.append(HumanMessage(content=clean_message))
        result = agent.invoke({"messages": state_messages})
    except Exception as exc:
        return _format_gemini_error(exc, model)

    latest_text = ""
    for m in reversed(result.get("messages", [])):
        if isinstance(m, AIMessage):
            candidate = content_to_text(m.content).strip()
            if candidate:
                latest_text = candidate
                break

    final_text = latest_text or "Done."
    files = extract_generated_files(result.get("messages", []))

    if files:
        return {"text": final_text, "files": files}
    return final_text


def filter_exercises(search: str, body_group: str):
    query = (search or "").strip().lower()
    rows = []
    for row in EXERCISES:
        if body_group and body_group != "All Groups" and row[1] != body_group:
            continue
        if query and query not in row[0].lower() and query not in row[1].lower() and query not in row[2].lower():
            continue
        rows.append(row)
    return rows


def on_select_body_group(body_group: str, search: str, playing: bool):
    """Switch the Exercise Library tab cleanly to a specific muscle group (Legs, Abs & Core, etc.)."""
    ex_names = get_exercises_for_group(body_group)
    selected = ex_names[0] if ex_names else "Barbell Squat"
    return (
        render_group_summary_html(body_group),
        gr.update(choices=ex_names, value=selected),
        exercise_demo_html(selected, playing),
        get_gallery_cards_for_group(body_group),
        filter_exercises(search, body_group),
    )


def select_exercise_from_gallery(body_group: str, evt: gr.SelectData, playing: bool):
    """Clicking any card in the group-filtered studio gallery loads that exercise's live demo."""
    idx = evt.index if isinstance(evt.index, int) else evt.index[0]
    items = get_gallery_items_for_group(body_group)
    if 0 <= idx < len(items):
        name = items[idx][0]
        return name, exercise_demo_html(name, playing)
    return gr.update(), gr.update()


def select_exercise_from_table(table_data: Any, evt: gr.SelectData, playing: bool):
    """Clicking any row in the Exercise Library table loads that exercise's animated demo."""
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    selected_name = None
    try:
        if hasattr(table_data, "iloc"):
            selected_name = str(table_data.iloc[row_idx, 0])
        elif isinstance(table_data, list) and 0 <= row_idx < len(table_data):
            selected_name = str(table_data[row_idx][0])
    except Exception:
        selected_name = None

    if selected_name and selected_name in EXERCISE_METADATA:
        return selected_name, exercise_demo_html(selected_name, playing)
    return gr.update(), gr.update()


# ---------------------------------------------------------------------------
# Personal Guide Training UI Helpers
# ---------------------------------------------------------------------------

def _day_choices_for_plan(plan: dict | None) -> List[Tuple[str, int]]:
    if not plan:
        return [("Day 1", 1)]
    return [
        (f"Day {d['day_number']} ({d['date']}) — {d['workout_title']}", int(d["day_number"]))
        for d in plan["days"]
    ]


def _default_day_for_plan(plan: dict | None) -> int:
    if not plan or not plan.get("days"):
        return 1
    from datetime import date as _date

    today_iso = _date.today().isoformat()
    for d in plan["days"]:
        if d["date"] == today_iso:
            return int(d["day_number"])
    return 1


def _pack_personal_guide_state(plan: dict | None, day_number: int, checkins: dict):
    """Return synchronized Gradio updates for every widget in Personal Guide Training."""
    overview_html = render_plan_overview_html(plan, checkins)
    if not plan:
        return (
            overview_html,
            gr.update(choices=[("Day 1", 1)], value=1),
            "",
            gr.update(choices=[], value=[]),
            gr.update(choices=["Breakfast", "Lunch", "Snack", "Dinner"], value=[]),
            0,
            0,
            0.0,
            7.5,
            0,
            "",
            "",
            [],
        )

    day_num = max(1, min(int(plan["duration_days"]), int(day_number or 1)))
    day_obj = plan["days"][day_num - 1]
    ci = checkins.get(day_num)

    ex_choices = list(day_obj["exercises"])
    meal_choices = [m["slot"] for m in day_obj["meals"]]

    done_ex = list(ci["completed_exercises"]) if ci else []
    done_meals = list(ci["completed_meals"]) if ci else []
    prot_val = float(ci["actual_protein_g"]) if ci and ci["actual_protein_g"] is not None else float(day_obj["target_protein_g"])
    cal_val = float(ci["actual_calories"]) if ci and ci["actual_calories"] is not None else float(day_obj["target_calories"])
    water_val = float(ci["actual_water_l"]) if ci and ci["actual_water_l"] is not None else float(day_obj["target_water_l"])
    sleep_val = float(ci["sleep_hours"]) if ci and ci["sleep_hours"] is not None else float(day_obj.get("target_sleep_hrs", 7.5))
    cardio_val = float(ci["cardio_minutes"]) if ci and ci["cardio_minutes"] is not None else float(day_obj.get("target_cardio_min", 15))
    notes_val = ci["notes"] if ci else ""

    return (
        overview_html,
        gr.update(choices=_day_choices_for_plan(plan), value=day_num),
        render_day_plan_html(plan, day_num),
        gr.update(choices=ex_choices, value=done_ex),
        gr.update(choices=meal_choices, value=done_meals),
        prot_val,
        cal_val,
        water_val,
        sleep_val,
        cardio_val,
        notes_val,
        render_nightly_report_html(plan, day_num, checkins),
        build_nightly_history_rows(plan, checkins),
    )


def on_generate_personal_plan(
    goal: str,
    diet_type: str,
    duration_days: int,
    weight_kg: float,
    height_cm: float,
    age: int,
    level: str,
    focus_area: str,
    report_time: str,
):
    plan = generate_personal_plan(
        goal=goal,
        diet_type=diet_type,
        duration_days=int(duration_days),
        weight_kg=float(weight_kg),
        height_cm=float(height_cm),
        age=int(age),
        level=level,
        focus_area=focus_area,
        report_time=report_time,
    )
    checkins = get_plan_checkins(int(plan["id"]))
    return _pack_personal_guide_state(plan, 1, checkins)


def on_select_plan_day(day_number: int):
    plan = get_active_training_plan()
    checkins = get_plan_checkins(int(plan["id"])) if plan else {}
    return _pack_personal_guide_state(plan, int(day_number or 1), checkins)


def on_select_history_row(evt: gr.SelectData):
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    return on_select_plan_day(int(row_idx) + 1)


def on_save_daily_checkin(
    day_number: int,
    completed_exercises: List[str],
    completed_meals: List[str],
    actual_protein: float,
    actual_calories: float,
    actual_water: float,
    sleep_hours: float,
    cardio_minutes: float,
    notes: str,
):
    plan, checkins = save_day_checkin_and_reload(
        day_number=int(day_number or 1),
        completed_exercises=completed_exercises,
        completed_meals=completed_meals,
        actual_protein_g=actual_protein,
        actual_calories=actual_calories,
        actual_water_l=actual_water,
        sleep_hours=sleep_hours,
        cardio_minutes=cardio_minutes,
        notes=notes,
    )
    return _pack_personal_guide_state(plan, int(day_number or 1), checkins)


def on_mark_all_planned_done(day_number: int):
    plan = get_active_training_plan()
    if not plan:
        return on_select_plan_day(1)
    day_num = max(1, min(int(plan["duration_days"]), int(day_number or 1)))
    day_obj = plan["days"][day_num - 1]
    return on_save_daily_checkin(
        day_number=day_num,
        completed_exercises=list(day_obj["exercises"]),
        completed_meals=[m["slot"] for m in day_obj["meals"]],
        actual_protein=float(day_obj["target_protein_g"]),
        actual_calories=float(day_obj["target_calories"]),
        actual_water=float(day_obj["target_water_l"]),
        sleep_hours=float(day_obj.get("target_sleep_hrs", 7.5)),
        cardio_minutes=float(day_obj.get("target_cardio_min", 15)),
        notes="Completed all planned workout exercises and meals!",
    )


def on_ai_nightly_review(day_number: int) -> str:
    plan = get_active_training_plan()
    if not plan:
        return "Generate a Personal Guide plan first to request a nightly coaching review."
    day_num = max(1, min(int(plan["duration_days"]), int(day_number or 1)))
    day_obj = plan["days"][day_num - 1]
    checkins = get_plan_checkins(int(plan["id"]))
    ci = checkins.get(day_num)
    stats = compute_day_score(day_obj, ci, plan["goal"])

    key = get_active_api_key()
    if not key:
        return (
            f"### Nightly Coach Review — Day {day_num}/{plan['duration_days']} ({stats['score']}%)\n"
            f"- **Workout:** {stats['ex_done']}/{stats['ex_total']} exercises completed\n"
            f"- **Diet ({plan['diet_type']}):** {stats['meal_done']}/{stats['meal_total']} meals · "
            f"{stats['prot_actual']:g}g / {stats['prot_target']:g}g protein · "
            f"{stats['cal_actual']:,.0f} / {stats['cal_target']:,.0f} kcal\n"
            "- **Tomorrow's focus:** Prep your first meal tonight, hit your hydration early, and start with your hardest compound lift fresh."
        )

    prompt = (
        f"You are M-fitness personal trainer giving a concise, encouraging nightly review for Day {day_num} of {plan['duration_days']}.\n"
        f"Goal: {plan['goal']} | Diet: {plan['diet_type']} | Focus: {plan['focus_area']}\n"
        f"Planned Workout: {day_obj['workout_title']} ({day_obj['exercises']})\n"
        f"Achieved Workout: {stats['ex_done']}/{stats['ex_total']} completed ({(ci or {}).get('completed_exercises', [])})\n"
        f"Achieved Meals: {stats['meal_done']}/{stats['meal_total']} ({(ci or {}).get('completed_meals', [])})\n"
        f"Protein: {stats['prot_actual']:g}g / {stats['prot_target']:g}g | Calories: {stats['cal_actual']:.0f} / {stats['cal_target']:.0f} kcal\n"
        f"Water: {stats['water_actual']:g}L / {stats['water_target']:g}L | Sleep: {stats['sleep_actual']:g} hrs\n"
        f"User Notes: {(ci or {}).get('notes', 'None')}\n\n"
        "Give a crisp 4-bullet nightly review: (1) What went well, (2) Planned vs Achieved gap, "
        "(3) One quick nutrition tweak matching their Veg/Non-Veg preference, (4) Actionable goal for tomorrow."
    )
    model = get_active_model()
    try:
        llm = ChatGoogleGenerativeAI(model=model, temperature=0.3, google_api_key=key)
        resp = llm.invoke(prompt)
        return content_to_text(resp.content).strip() or "Great work today—stay consistent tomorrow!"
    except Exception as exc:
        return _format_gemini_error(exc, model)


def on_export_personal_plan_pdf(day_number: int):
    plan = get_active_training_plan()
    if not plan:
        return None
    checkins = get_plan_checkins(int(plan["id"]))
    md_text = plan_to_markdown_export(plan, checkins, int(day_number or 1))
    return save_to_pdf_file.invoke({"content": md_text})


with gr.Blocks(title="M-fitness - Gym and Nutrition Assistant") as demo:
    with gr.Tab("M-fitness Assistant"):
        status_md = gr.Markdown(value=status_banner_markdown())
        with gr.Accordion("API & Model Settings (Optional Gemini API Key)", open=False):
            gr.Markdown(
                "M-fitness works out of the box in **Built-in Local Mode**. "
                "To unlock full Gemini AI coaching, paste a free API key from "
                "[Google AI Studio](https://aistudio.google.com/apikey) below."
            )
            with gr.Row():
                api_key_box = gr.Textbox(
                    label="Gemini API Key",
                    placeholder="Paste AIza... key here",
                    type="password",
                    scale=3,
                )
                model_dropdown = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value=get_active_model() if get_active_model() in AVAILABLE_MODELS else DEFAULT_MODEL,
                    label="Gemini Model",
                    scale=2,
                )
            with gr.Row():
                apply_session_btn = gr.Button("Apply for Session", variant="primary")
                save_env_btn = gr.Button("Save to .env", variant="secondary")
                local_mode_btn = gr.Button("Use Local Mode (Clear Key)")

            apply_session_btn.click(
                lambda k, m: apply_api_settings(k, m, save_to_env=False),
                inputs=[api_key_box, model_dropdown],
                outputs=[status_md, api_key_box],
            )
            save_env_btn.click(
                lambda k, m: apply_api_settings(k, m, save_to_env=True),
                inputs=[api_key_box, model_dropdown],
                outputs=[status_md, api_key_box],
            )
            local_mode_btn.click(
                clear_api_key,
                inputs=[],
                outputs=[status_md, api_key_box],
            )

        chatbot_ui = gr.ChatInterface(
            fn=chat,
            chatbot=gr.Chatbot(
                height=500,
                avatar_images=(
                    None,
                    MFITNESS_ICON_PATH if os.path.isfile(MFITNESS_ICON_PATH) else None,
                ),
            ),
            title="M-fitness - Gym and Nutrition Assistant",
            description="Chat with M-fitness about workouts, strength/hypertrophy programming, and healthy eating.",
            examples=[
                "Give me a 3-day full-body workout focused on strength.",
                "How many grams of protein should I aim for if I weigh 75 kg and want to get stronger?",
                "Make a simple 1-week meal plan for fat loss with high protein.",
                "What is a good push/pull/legs split for hypertrophy?",
            ],
            save_history=True,
        )

    with gr.Tab("Exercise Library"):
        gr.Markdown(
            "## Exercise Library (Grouped by Muscle Group)\n"
            "Pick a body group (**Legs**, **Abs & Core**, **Chest**, **Back**, **Shoulders**, **Arms**, or **Full Body & Mobility**) "
            "to browse only that group's exercises, moving studio form, and targeted muscle effects."
        )

        body_group_selector = gr.Radio(
            choices=["All Groups"] + EXERCISE_GROUP_ORDER,
            value="Legs",
            label="Select Muscle Group",
        )
        group_summary_html = gr.HTML(value=render_group_summary_html("Legs"))

        with gr.Row():
            demo_exercise = gr.Dropdown(
                choices=get_exercises_for_group("Legs"),
                value="Barbell Squat",
                label="Exercise in Selected Group",
            )
            demo_playing = gr.Checkbox(value=True, label="Play motion")

        demo_preview = gr.HTML(value=exercise_demo_html("Barbell Squat", True))
        demo_exercise.change(exercise_demo_html, [demo_exercise, demo_playing], demo_preview)
        demo_playing.change(exercise_demo_html, [demo_exercise, demo_playing], demo_preview)

        gr.Markdown("### Group Studio Gallery\nClick any exercise card below to load its animated movement and muscle impact above.")
        posture_gallery = gr.Gallery(
            value=get_gallery_cards_for_group("Legs"),
            columns=4,
            height=340,
            object_fit="contain",
            show_label=False,
        )
        posture_gallery.select(
            select_exercise_from_gallery,
            inputs=[body_group_selector, demo_playing],
            outputs=[demo_exercise, demo_preview],
        )

        with gr.Row():
            search = gr.Textbox(
                label="Quick search within selected group",
                placeholder="e.g. squat, plank, press, curl",
            )

        exercise_table = gr.Dataframe(
            headers=["Exercise", "Muscle Group", "Equipment", "Training Type", "Level"],
            value=filter_exercises("", "Legs"),
            datatype=["str", "str", "str", "str", "str"],
            interactive=False,
            wrap=True,
        )

        body_group_selector.change(
            on_select_body_group,
            inputs=[body_group_selector, search, demo_playing],
            outputs=[group_summary_html, demo_exercise, demo_preview, posture_gallery, exercise_table],
        )
        search.change(filter_exercises, [search, body_group_selector], exercise_table)
        exercise_table.select(
            select_exercise_from_table,
            inputs=[exercise_table, demo_playing],
            outputs=[demo_exercise, demo_preview],
        )

    with gr.Tab("Personal Guide Training"):
        _init_plan = get_active_training_plan()
        _init_checkins = get_plan_checkins(int(_init_plan["id"])) if _init_plan else {}
        _init_day = _default_day_for_plan(_init_plan)
        _init_day_obj = _init_plan["days"][_init_day - 1] if _init_plan else None
        _init_ci = _init_checkins.get(_init_day) if _init_plan else None

        gr.Markdown(
            "## Personal Guide Training\n"
            "Set your body goal (**Lean** or **Bulky**), choose **Veg / Non-Veg** nutrition, and pick your "
            "program length (**15, 30, 45, 60, or 90 days**). Track your workouts & meals daily and check your "
            "**Nightly Planned vs. Achieved Report** every evening."
        )

        with gr.Accordion("1. Goal, Diet & Plan Duration Setup", open=(_init_plan is None)):
            with gr.Row():
                pg_goal = gr.Dropdown(
                    choices=GOAL_OPTIONS,
                    value=_init_plan["goal"] if _init_plan else GOAL_OPTIONS[1],
                    label="Body Goal (Bulky / Lean / Recomp / Strength)",
                )
                pg_diet = gr.Radio(
                    choices=DIET_OPTIONS,
                    value=_init_plan["diet_type"] if _init_plan else DIET_OPTIONS[0],
                    label="Diet Preference",
                )
                pg_duration = gr.Dropdown(
                    choices=DURATION_OPTIONS,
                    value=int(_init_plan["duration_days"]) if _init_plan else 30,
                    label="Plan Duration (Days)",
                )
            with gr.Row():
                pg_weight = gr.Number(
                    value=float(_init_plan["weight_kg"]) if _init_plan else 75.0,
                    label="Weight (kg)",
                    minimum=35,
                    maximum=220,
                )
                pg_height = gr.Number(
                    value=float(_init_plan["height_cm"]) if _init_plan else 175.0,
                    label="Height (cm)",
                    minimum=130,
                    maximum=220,
                )
                pg_age = gr.Number(
                    value=int(_init_plan["age"]) if _init_plan else 25,
                    label="Age",
                    minimum=15,
                    maximum=80,
                    precision=0,
                )
                pg_level = gr.Dropdown(
                    choices=LEVEL_OPTIONS,
                    value=_init_plan["level"] if _init_plan else "Intermediate",
                    label="Experience Level",
                )
            with gr.Row():
                pg_focus = gr.Dropdown(
                    choices=FOCUS_OPTIONS,
                    value=_init_plan["focus_area"] if _init_plan else "Full Body",
                    label="Target Body Focus",
                )
                pg_report_time = gr.Dropdown(
                    choices=REPORT_TIME_OPTIONS,
                    value=_init_plan["report_time"] if _init_plan else "21:00 (9:00 PM)",
                    label="Nightly Report Time",
                )
                pg_generate_btn = gr.Button("Generate My Personal Plan", variant="primary")

        pg_overview_html = gr.HTML(value=render_plan_overview_html(_init_plan, _init_checkins))

        gr.Markdown("### 2. Daily Personalized Workout & Diet Plan")
        pg_day_dropdown = gr.Dropdown(
            choices=_day_choices_for_plan(_init_plan),
            value=_init_day,
            label="Select Plan Day (or click any row in the Nightly Report Log below)",
        )
        pg_day_plan_html = gr.HTML(value=render_day_plan_html(_init_plan, _init_day))

        gr.Markdown("### 3. Daily Tracking & Nightly Check-In")
        with gr.Row():
            pg_done_exercises = gr.CheckboxGroup(
                choices=list(_init_day_obj["exercises"]) if _init_day_obj else [],
                value=list(_init_ci["completed_exercises"]) if _init_ci else [],
                label="Tick Completed Exercises",
            )
            pg_done_meals = gr.CheckboxGroup(
                choices=[m["slot"] for m in _init_day_obj["meals"]] if _init_day_obj else ["Breakfast", "Lunch", "Snack", "Dinner"],
                value=list(_init_ci["completed_meals"]) if _init_ci else [],
                label="Tick Completed Planned Meals",
            )
        with gr.Row():
            pg_actual_protein = gr.Number(
                value=float(_init_ci["actual_protein_g"]) if _init_ci and _init_ci["actual_protein_g"] is not None else (float(_init_day_obj["target_protein_g"]) if _init_day_obj else 150.0),
                label="Actual Protein (g)",
                minimum=0,
            )
            pg_actual_calories = gr.Number(
                value=float(_init_ci["actual_calories"]) if _init_ci and _init_ci["actual_calories"] is not None else (float(_init_day_obj["target_calories"]) if _init_day_obj else 2400.0),
                label="Actual Calories (kcal)",
                minimum=0,
            )
            pg_actual_water = gr.Number(
                value=float(_init_ci["actual_water_l"]) if _init_ci and _init_ci["actual_water_l"] is not None else (float(_init_day_obj["target_water_l"]) if _init_day_obj else 3.0),
                label="Water Intake (L)",
                minimum=0,
                step=0.2,
            )
            pg_sleep_hours = gr.Number(
                value=float(_init_ci["sleep_hours"]) if _init_ci and _init_ci["sleep_hours"] is not None else 7.5,
                label="Sleep (hrs)",
                minimum=0,
                maximum=16,
                step=0.5,
            )
            pg_cardio_min = gr.Number(
                value=float(_init_ci["cardio_minutes"]) if _init_ci and _init_ci["cardio_minutes"] is not None else 15.0,
                label="Cardio / Walk (min)",
                minimum=0,
            )
        pg_notes = gr.Textbox(
            value=_init_ci["notes"] if _init_ci else "",
            label="Nightly Reflection / Notes (energy, soreness, cravings, PRs)",
            placeholder="e.g. Felt strong on bench press, stayed on diet, hit 3L water.",
        )
        with gr.Row():
            pg_save_checkin_btn = gr.Button("Save Nightly Check-In", variant="primary")
            pg_mark_all_btn = gr.Button("Mark All Planned Done", variant="secondary")

        gr.Markdown("### 4. Nightly Planned vs. Achieved Report")
        pg_nightly_report_html = gr.HTML(
            value=render_nightly_report_html(_init_plan, _init_day, _init_checkins)
        )
        with gr.Row():
            pg_ai_review_btn = gr.Button("Get Gemini AI Nightly Coach Review", variant="secondary")
            pg_export_pdf_btn = gr.Button("Export Plan & Nightly Report (PDF)")
        pg_ai_review_md = gr.Markdown(value="")
        pg_export_file = gr.File(label="Downloadable Personal Guide & Report PDF", interactive=False)

        gr.Markdown("### 5. Full Plan Nightly Tracking Log (Planned vs. Achieved)")
        pg_history_table = gr.Dataframe(
            headers=["Day", "Date", "Planned Workout", "Exercises", "Meals", "Protein (Act/Plan)", "Calories (Act/Plan)", "Score", "Status"],
            value=build_nightly_history_rows(_init_plan, _init_checkins),
            datatype=["str"] * 9,
            interactive=False,
            wrap=True,
        )

        _pg_outputs = [
            pg_overview_html,
            pg_day_dropdown,
            pg_day_plan_html,
            pg_done_exercises,
            pg_done_meals,
            pg_actual_protein,
            pg_actual_calories,
            pg_actual_water,
            pg_sleep_hours,
            pg_cardio_min,
            pg_notes,
            pg_nightly_report_html,
            pg_history_table,
        ]

        pg_generate_btn.click(
            on_generate_personal_plan,
            inputs=[
                pg_goal,
                pg_diet,
                pg_duration,
                pg_weight,
                pg_height,
                pg_age,
                pg_level,
                pg_focus,
                pg_report_time,
            ],
            outputs=_pg_outputs,
        )
        pg_day_dropdown.change(on_select_plan_day, inputs=[pg_day_dropdown], outputs=_pg_outputs)
        pg_history_table.select(on_select_history_row, inputs=[], outputs=_pg_outputs)
        pg_save_checkin_btn.click(
            on_save_daily_checkin,
            inputs=[
                pg_day_dropdown,
                pg_done_exercises,
                pg_done_meals,
                pg_actual_protein,
                pg_actual_calories,
                pg_actual_water,
                pg_sleep_hours,
                pg_cardio_min,
                pg_notes,
            ],
            outputs=_pg_outputs,
        )
        pg_mark_all_btn.click(on_mark_all_planned_done, inputs=[pg_day_dropdown], outputs=_pg_outputs)
        pg_ai_review_btn.click(on_ai_nightly_review, inputs=[pg_day_dropdown], outputs=[pg_ai_review_md])
        pg_export_pdf_btn.click(on_export_personal_plan_pdf, inputs=[pg_day_dropdown], outputs=[pg_export_file])

chatbot_ui.saved_conversations.secret = os.environ.get("GRADIO_SECRET")
chatbot_ui.saved_conversations.storage_key = os.environ.get("GRADIO_STORAGE_KEY")

if __name__ == "__main__":
    gradio_temp = os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()
    allowed_paths = [gradio_temp, str(ASSETS_DIR)]
    demo.launch(
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=allowed_paths,
        favicon_path=MFITNESS_ICON_PATH if os.path.isfile(MFITNESS_ICON_PATH) else None,
    )
