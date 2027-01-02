import base64
from datetime import date as _date
import json
import mimetypes
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, List, Tuple

from dotenv import load_dotenv
import gc
import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from apple_watch import (
    APPLE_WATCH_MODELS,
    SYNC_METHODS,
    build_shortcut_setup_html,
    build_watch_history_rows,
    connect_apple_watch,
    disconnect_apple_watch,
    import_apple_health_file,
    ingest_watch_webhook,
    render_watch_connection_banner_html,
    render_watch_dashboard_html,
    sync_latest_watch_to_personal_guide,
    sync_sample_apple_watch_week,
)
from auth import (
    DEMO_EMAIL,
    DEMO_PASSWORD,
    authenticate_user,
    ensure_demo_user,
    logout_session,
    regenerate_watch_sync_token,
    register_user,
    render_account_bar_html,
    render_login_hero_html,
    verify_session_token,
)
from db_operations import (
    get_active_training_plan,
    get_health_metrics,
    get_plan_checkins,
    get_watch_connection,
    set_current_user_id,
    upsert_health_metric,
)
from exercise_visuals import (
    EXERCISES,
    EXERCISE_GROUP_ORDER,
    EXERCISE_METADATA,
    exercise_demo_html,
    get_exercises_for_group,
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
from ui_theme import CUSTOM_CSS, build_mfitness_theme, render_hero_header_html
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

IS_PUBLIC_DEPLOY = bool(
    os.environ.get("SPACE_ID")
    or os.environ.get("RENDER")
    or os.environ.get("PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes"}
)

# Maps live Gradio session_hash -> persistent browser user_id (bounded to avoid unbounded growth)
_SESSION_TO_USER: dict[str, str] = {}
_MAX_SESSION_MAP = 5000


def _bind_session_user(stored_uid: str | None, request: gr.Request | None) -> str:
    """Resolve and bind the active visitor's private user_id to the current request context."""
    uid = (stored_uid or "").strip()
    if not uid and request is not None and getattr(request, "session_hash", None):
        uid = _SESSION_TO_USER.get(request.session_hash, "")
    if not uid:
        uid = f"usr_{uuid.uuid4().hex[:16]}"
    if request is not None and getattr(request, "session_hash", None):
        if len(_SESSION_TO_USER) >= _MAX_SESSION_MAP:
            _SESSION_TO_USER.clear()
        _SESSION_TO_USER[request.session_hash] = uid
    return set_current_user_id(uid)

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
    if IS_PUBLIC_DEPLOY:
        if key:
            return (
                f"**Status:** 🟢 **Gemini AI Active** · Model: `{model}` · "
                "🔒 Private per-browser workout & plan tracking enabled."
            )
        return (
            "**Status:** 🟡 **Built-in Local Mode** — Workouts, exercise library, plans & nightly tracking work right now. "
            "*(Space owner: add `GEMINI_API_KEY` in Space Settings → Secrets to enable Gemini AI for all visitors.)*"
        )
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
    """Apply Gemini API key and model selection (locked against mutation in public deployments)."""
    if IS_PUBLIC_DEPLOY:
        return status_banner_markdown() + " *(Server API settings are managed via Space Secrets.)*", ""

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
    if IS_PUBLIC_DEPLOY:
        return status_banner_markdown() + " *(Server API settings are locked in public mode.)*", ""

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
                elif part.get("type") == "file" and isinstance(part.get("file"), dict):
                    fname = Path(str(part["file"].get("path", "attachment"))).name
                    parts.append(f" [Attached file: {fname}] ")
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


_TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".log", ".xml", ".html", ".htm", ".py", ".ini", ".cfg",
}
_GEMINI_INLINE_FILE_PREFIXES = ("audio/", "video/", "application/pdf")
_MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024  # 20 MB per file


def extract_message_and_files(message: Any) -> Tuple[str, List[str]]:
    """Extract (text, file_paths) from Gradio MultimodalTextbox dict or plain string."""
    if isinstance(message, dict):
        text = content_to_text(message.get("text", "")).strip()
        raw_files = message.get("files") or []
        paths: List[str] = []
        for item in raw_files:
            if isinstance(item, str) and item.strip():
                paths.append(item.strip())
            elif isinstance(item, dict):
                p = item.get("path") or item.get("name") or item.get("url")
                if isinstance(p, str) and p.strip():
                    paths.append(p.strip())
        return text, paths
    return content_to_text(message).strip(), []


def build_multimodal_human_message(text: str, file_paths: List[str]) -> HumanMessage:
    """Build a LangChain HumanMessage supporting text, images, PDFs, media, and text files."""
    if not file_paths:
        return HumanMessage(content=text)

    prompt_text = text or (
        "Analyze the attached file(s) from a gym training, exercise form, or nutrition perspective "
        "and provide clear, actionable fitness advice."
    )
    blocks: List[dict[str, Any]] = [{"type": "text", "text": prompt_text}]

    for raw_path in file_paths:
        path = Path(raw_path)
        if not path.is_file():
            blocks.append({"type": "text", "text": f"\n[Attachment not found on disk: {path.name}]"})
            continue

        size = path.stat().st_size
        if size > _MAX_ATTACHMENT_BYTES:
            blocks.append(
                {
                    "type": "text",
                    "text": f"\n[Attached file '{path.name}' is too large ({size / (1024 * 1024):.1f} MB > 20 MB limit).]",
                }
            )
            continue

        suffix = path.suffix.lower()
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "application/octet-stream"

        # 1. Images (PNG, JPG, WebP, GIF, HEIC, etc.) -> native Gemini image block
        if mime_type.startswith("image/") or suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif"}:
            if not mime_type.startswith("image/"):
                mime_type = "image/jpeg" if suffix in {".jpg", ".jpeg"} else f"image/{suffix.lstrip('.')}"
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            blocks.append({"type": "image", "base64": b64, "mime_type": mime_type})
            continue

        # 2. Text / CSV / Markdown / JSON files -> read UTF-8 directly into text block
        if suffix in _TEXT_EXTENSIONS or mime_type.startswith("text/"):
            try:
                content_str = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                blocks.append({"type": "text", "text": f"\n[Could not read '{path.name}': {exc}]"})
                continue
            if len(content_str) > 24000:
                content_str = content_str[:24000] + "\n... [truncated]"
            blocks.append(
                {
                    "type": "text",
                    "text": f"\n\n--- Attached file: {path.name} ---\n{content_str}\n--- End of {path.name} ---",
                }
            )
            continue

        # 3. PDF, Audio, Video -> native Gemini inline file block
        if mime_type == "application/pdf" or suffix == ".pdf" or mime_type.startswith(_GEMINI_INLINE_FILE_PREFIXES):
            if suffix == ".pdf":
                mime_type = "application/pdf"
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            blocks.append({"type": "file", "base64": b64, "mime_type": mime_type})
            continue

        # 4. Other binary attachments (e.g. DOCX/XLSX/ZIP): try UTF-8 preview or pass metadata cleanly
        blocks.append(
            {
                "type": "text",
                "text": (
                    f"\n[Attached file: {path.name} ({mime_type}, {size / 1024:.1f} KB). "
                    "For best analysis of documents, attach as image, PDF, TXT, CSV, or Markdown.]"
                ),
            }
        )

    return HumanMessage(content=blocks)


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


def chat(message: Any, history: List[Any], request: gr.Request = None) -> Any:
    """Entrypoint function for M-fitness chat (supports text, images, PDFs & file attachments)."""
    if request is not None:
        _bind_session_user(None, request)
    clean_message, file_paths = extract_message_and_files(message)
    gemini_api_key = get_active_api_key()

    if not gemini_api_key:
        return local_fitness_chat(clean_message, normalize_history_pairs(history), attached_files=file_paths)

    model = get_active_model()
    try:
        from langchain.agents import create_agent
        from langchain_google_genai import ChatGoogleGenerativeAI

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
        state_messages.append(build_multimodal_human_message(clean_message, file_paths))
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


def filter_exercises(body_group: str):
    rows = []
    for row in EXERCISES:
        if body_group and body_group != "All Groups" and row[1] != body_group:
            continue
        rows.append(row)
    return rows


def on_select_body_group(body_group: str, playing: bool):
    """Switch the Exercise Library tab cleanly to a specific muscle group (Legs, Abs & Core, etc.)."""
    ex_names = get_exercises_for_group(body_group)
    selected = ex_names[0] if ex_names else "Barbell Squat"
    return (
        render_group_summary_html(body_group),
        gr.update(choices=ex_names, value=selected),
        exercise_demo_html(selected, playing),
        filter_exercises(body_group),
    )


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
    user_id: str,
    goal: str,
    diet_type: str,
    duration_days: int,
    weight_kg: float,
    height_cm: float,
    age: int,
    level: str,
    focus_area: str,
    report_time: str,
    request: gr.Request = None,
):
    uid = _bind_session_user(user_id, request)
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
    return (uid, *_pack_personal_guide_state(plan, 1, checkins))


def on_select_plan_day(user_id: str, day_number: int, request: gr.Request = None):
    _bind_session_user(user_id, request)
    plan = get_active_training_plan()
    checkins = get_plan_checkins(int(plan["id"])) if plan else {}
    return _pack_personal_guide_state(plan, int(day_number or 1), checkins)


def on_select_history_row(user_id: str, evt: gr.SelectData, request: gr.Request = None):
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    return on_select_plan_day(user_id, int(row_idx) + 1, request=request)


def on_save_daily_checkin(
    user_id: str,
    day_number: int,
    completed_exercises: List[str],
    completed_meals: List[str],
    actual_protein: float,
    actual_calories: float,
    actual_water: float,
    sleep_hours: float,
    cardio_minutes: float,
    notes: str,
    request: gr.Request = None,
):
    _bind_session_user(user_id, request)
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


def on_mark_all_planned_done(user_id: str, day_number: int, request: gr.Request = None):
    _bind_session_user(user_id, request)
    plan = get_active_training_plan()
    if not plan:
        return on_select_plan_day(user_id, 1, request=request)
    day_num = max(1, min(int(plan["duration_days"]), int(day_number or 1)))
    day_obj = plan["days"][day_num - 1]
    return on_save_daily_checkin(
        user_id=user_id,
        day_number=day_num,
        completed_exercises=list(day_obj["exercises"]),
        completed_meals=[m["slot"] for m in day_obj["meals"]],
        actual_protein=float(day_obj["target_protein_g"]),
        actual_calories=float(day_obj["target_calories"]),
        actual_water=float(day_obj["target_water_l"]),
        sleep_hours=float(day_obj.get("target_sleep_hrs", 7.5)),
        cardio_minutes=float(day_obj.get("target_cardio_min", 15)),
        notes="Completed all planned workout exercises and meals!",
        request=request,
    )


def on_ai_nightly_review(user_id: str, day_number: int, request: gr.Request = None) -> str:
    _bind_session_user(user_id, request)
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
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model=model, temperature=0.3, google_api_key=key)
        resp = llm.invoke(prompt)
        return (content_to_text(resp.content).strip() or "Great work today—stay consistent tomorrow!").replace("~", "≈")
    except Exception as exc:
        return _format_gemini_error(exc, model)


def on_export_personal_plan_pdf(user_id: str, day_number: int, request: gr.Request = None):
    _bind_session_user(user_id, request)
    plan = get_active_training_plan()
    if not plan:
        return None
    checkins = get_plan_checkins(int(plan["id"]))
    md_text = plan_to_markdown_export(plan, checkins, int(day_number or 1))
    return save_to_pdf_file.invoke({"content": md_text})


def _extract_base_url(request: gr.Request | None) -> str:
    if request is not None:
        try:
            headers = getattr(request, "headers", None) or {}
            host = headers.get("x-forwarded-host") or headers.get("host") or ""
            proto = headers.get("x-forwarded-proto") or ("https" if ".gradio.live" in host else "http")
            if host:
                return f"{proto}://{host}"
        except Exception:
            pass
    return ""


def _pack_watch_state(user: dict | None, status_msg: str = "", base_url: str = ""):
    """Return synchronized Gradio updates for the Apple Watch & Health tab."""
    uid = user["user_id"] if user else None
    conn = get_watch_connection(uid)
    history = get_health_metrics(limit=30, user_id=uid)
    watch_tok = user.get("watch_sync_token", "") if user else ""
    latest = history[0] if history else None
    return (
        render_account_bar_html(user, conn),
        render_watch_connection_banner_html(conn, watch_tok, base_url=base_url),
        render_watch_dashboard_html(conn, history),
        status_msg,
        conn["device_name"],
        conn["sync_method"],
        int(conn["step_goal"]),
        float(conn["sleep_goal_hrs"]),
        build_shortcut_setup_html(watch_tok, base_url=base_url),
        build_watch_history_rows(history),
        latest["metric_date"] if latest else _date.today().isoformat(),
        int(latest["steps"]) if latest else 8500,
        float(latest["walking_distance_km"]) if latest else 6.2,
        float(latest["walking_minutes"]) if latest else 60.0,
        float(latest["avg_heart_rate"]) if latest and latest["avg_heart_rate"] is not None else 75.0,
        float(latest["resting_heart_rate"]) if latest and latest["resting_heart_rate"] is not None else 58.0,
        float(latest["max_heart_rate"]) if latest and latest["max_heart_rate"] is not None else 145.0,
        float(latest["sleep_hours"]) if latest else 7.5,
        float(latest["sleep_deep_hrs"]) if latest else 1.6,
        float(latest["sleep_rem_hrs"]) if latest else 1.8,
        float(latest["active_calories"]) if latest else 520.0,
    )


def _unlock_for_user(user: dict, request: gr.Request | None, watch_msg: str = ""):
    uid = _bind_session_user(user["user_id"], request)
    plan = get_active_training_plan(uid)
    checkins = get_plan_checkins(int(plan["id"])) if plan else {}
    day_num = _default_day_for_plan(plan)
    return (
        user["session_token"],
        uid,
        gr.update(visible=False),
        gr.update(visible=True),
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        None,
        "",
        *_pack_personal_guide_state(plan, day_num, checkins),
        *_pack_watch_state(user, status_msg=watch_msg, base_url=_extract_base_url(request)),
    )


def _locked_state(auth_message: str = ""):
    return (
        "",
        "",
        gr.update(visible=True),
        gr.update(visible=False),
        auth_message,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        None,
        "",
        *_pack_personal_guide_state(None, 1, {}),
        *_pack_watch_state(None, status_msg=""),
    )


def init_user_session(session_token: str, stored_uid: str, request: gr.Request = None):
    """Restore an authenticated member session on page load, or show the login page."""
    user = verify_session_token(session_token)
    if user:
        return _unlock_for_user(user, request)
    return _locked_state("")


def on_login_submit(email: str, password: str, request: gr.Request = None):
    user, err = authenticate_user(email, password)
    if err or not user:
        return _locked_state(f"⚠️ {err or 'Sign in failed.'}")
    return _unlock_for_user(user, request)


def on_demo_login(request: gr.Request = None):
    user = ensure_demo_user()
    return _unlock_for_user(user, request)


def on_register_submit(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    request: gr.Request = None,
):
    user, err = register_user(full_name, email, password, confirm_password)
    if err or not user:
        return _locked_state(f"⚠️ {err or 'Could not create account.'}")
    return _unlock_for_user(user, request)


def on_logout_click(session_token: str, request: gr.Request = None):
    logout_session(session_token)
    if request is not None and getattr(request, "session_hash", None):
        _SESSION_TO_USER.pop(request.session_hash, None)
    set_current_user_id("default")
    return _locked_state("✅ Signed out cleanly. Sign back in anytime.")


def _resolve_auth_user(session_token: str, stored_uid: str, request: gr.Request | None) -> tuple[dict | None, str]:
    user = verify_session_token(session_token)
    if user:
        uid = _bind_session_user(user["user_id"], request)
        return user, uid
    uid = _bind_session_user(stored_uid, request)
    return None, uid


def on_connect_watch(
    session_token: str,
    user_id: str,
    device_name: str,
    sync_method: str,
    step_goal: float,
    sleep_goal: float,
    request: gr.Request = None,
):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    connect_apple_watch(
        device_name=device_name,
        sync_method=sync_method,
        step_goal=int(step_goal or 10000),
        sleep_goal_hrs=float(sleep_goal or 7.5),
        user_id=uid,
    )
    return _pack_watch_state(
        user,
        status_msg=f"✅ Connected **{device_name}** via **{sync_method}** (Goals: {int(step_goal or 10000):,} steps · {float(sleep_goal or 7.5):g}h sleep).",
        base_url=_extract_base_url(request),
    )


def on_disconnect_watch(session_token: str, user_id: str, request: gr.Request = None):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    disconnect_apple_watch(user_id=uid)
    return _pack_watch_state(
        user,
        status_msg="🔌 Apple Watch disconnected. Your historical metrics remain safely saved.",
        base_url=_extract_base_url(request),
    )


def on_sync_sample_watch(
    session_token: str,
    user_id: str,
    device_name: str,
    step_goal: float,
    sleep_goal: float,
    request: gr.Request = None,
):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    sync_sample_apple_watch_week(
        device_name=device_name,
        step_goal=int(step_goal or 10000),
        sleep_goal_hrs=float(sleep_goal or 7.5),
        user_id=uid,
    )
    return _pack_watch_state(
        user,
        status_msg=f"✅ Synced 7 days of **{device_name}** steps, walking, heart rate & sleep stages!",
        base_url=_extract_base_url(request),
    )


def on_import_watch_file(
    session_token: str, user_id: str, uploaded_file: Any, request: gr.Request = None
):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    path = None
    if isinstance(uploaded_file, str):
        path = uploaded_file
    elif isinstance(uploaded_file, dict):
        path = uploaded_file.get("path") or uploaded_file.get("name")
    elif uploaded_file is not None and hasattr(uploaded_file, "name"):
        path = str(uploaded_file.name)
    if not path:
        return _pack_watch_state(
            user,
            status_msg="⚠️ Please select an Apple Health `.zip`, `.xml`, `.json`, or `.csv` file first.",
            base_url=_extract_base_url(request),
        )
    count, msg = import_apple_health_file(path, user_id=uid)
    prefix = "✅ " if count > 0 else "⚠️ "
    return _pack_watch_state(user, status_msg=prefix + msg, base_url=_extract_base_url(request))


def on_save_manual_watch_metrics(
    session_token: str,
    user_id: str,
    metric_date: str,
    steps: float,
    walk_km: float,
    walk_min: float,
    avg_hr: float,
    rest_hr: float,
    max_hr: float,
    sleep_hrs: float,
    deep_hrs: float,
    rem_hrs: float,
    active_kcal: float,
    request: gr.Request = None,
):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    core_hrs = max(0.0, round(float(sleep_hrs or 0.0) - float(deep_hrs or 0.0) - float(rem_hrs or 0.0), 2))
    d_str = (metric_date or "").strip()[:10] or _date.today().isoformat()
    upsert_health_metric(
        metric_date=d_str,
        steps=int(steps or 0),
        walking_distance_km=float(walk_km or 0.0),
        walking_minutes=float(walk_min or 0.0),
        active_calories=float(active_kcal or 0.0),
        avg_heart_rate=float(avg_hr) if avg_hr else None,
        resting_heart_rate=float(rest_hr) if rest_hr else None,
        max_heart_rate=float(max_hr) if max_hr else None,
        sleep_hours=float(sleep_hrs or 0.0),
        sleep_deep_hrs=float(deep_hrs or 0.0),
        sleep_rem_hrs=float(rem_hrs or 0.0),
        sleep_core_hrs=core_hrs,
        source="Apple Watch Manual Log",
        user_id=uid,
    )
    conn = get_watch_connection(uid)
    connect_apple_watch(conn["device_name"], conn["sync_method"], conn["step_goal"], conn["sleep_goal_hrs"], user_id=uid)
    return _pack_watch_state(
        user,
        status_msg=f"✅ Saved Apple Watch metrics for **{d_str}** ({int(steps or 0):,} steps · {float(sleep_hrs or 0.0):.1f}h sleep · {float(avg_hr or 0.0):.0f} avg bpm).",
        base_url=_extract_base_url(request),
    )


def on_test_shortcut_webhook(session_token: str, user_id: str, request: gr.Request = None):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    if not user:
        return _pack_watch_state(user, status_msg="⚠️ Sign in first to test live Apple Shortcuts webhook sync.", base_url=_extract_base_url(request))
    res = ingest_watch_webhook(
        user["watch_sync_token"],
        {
            "date": _date.today().isoformat(),
            "steps": 10420,
            "walking_distance_km": 7.9,
            "walking_minutes": 78,
            "avg_heart_rate": 74,
            "resting_heart_rate": 56,
            "max_heart_rate": 151,
            "sleep_hours": 7.9,
            "sleep_deep_hrs": 1.8,
            "sleep_rem_hrs": 1.9,
            "sleep_core_hrs": 4.2,
            "active_calories": 610,
            "device_name": get_watch_connection(uid)["device_name"],
        },
    )
    msg = (
        f"✅ Live Shortcut Webhook verified for **{res.get('account')}** ({res.get('synced_days')} day synced)!"
        if res.get("ok")
        else f"⚠️ Webhook test failed: {res.get('error')}"
    )
    return _pack_watch_state(user, status_msg=msg, base_url=_extract_base_url(request))


def on_rotate_watch_token(session_token: str, user_id: str, request: gr.Request = None):
    user, _uid = _resolve_auth_user(session_token, user_id, request)
    if not user:
        return _pack_watch_state(user, status_msg="⚠️ Sign in to rotate your Apple Watch token.", base_url=_extract_base_url(request))
    new_tok = regenerate_watch_sync_token(user["id"])
    user = dict(user)
    user["watch_sync_token"] = new_tok
    return _pack_watch_state(
        user,
        status_msg="🔄 Rotated your private Apple Watch Sync Token. Update your iPhone Shortcut with the new token.",
        base_url=_extract_base_url(request),
    )


def on_ble_status_update(ble_json: str) -> str:
    try:
        data = json.loads(ble_json) if ble_json else {}
    except Exception:
        return "⚠️ Bluetooth status unavailable."
    if data.get("ok"):
        return f"🔵 {data.get('message', 'Bluetooth Heart Rate Monitor connected!')}"
    return f"⚠️ {data.get('error', 'Could not pair Bluetooth Heart Rate Monitor.')}"


def on_save_ble_hr_session(
    session_token: str,
    user_id: str,
    ble_json: str,
    request: gr.Request = None,
):
    user, uid = _resolve_auth_user(session_token, user_id, request)
    base_url = _extract_base_url(request)
    try:
        data = json.loads(ble_json) if ble_json else {}
    except Exception:
        data = {}
    if not data.get("ok") or not data.get("avg_hr"):
        err = data.get("error") or "Pair a live Bluetooth Heart Rate device first and wait 2–3 seconds for BPM readings."
        return _pack_watch_state(user, status_msg=f"⚠️ {err}", base_url=base_url)

    today_iso = _date.today().isoformat()
    existing = next((r for r in get_health_metrics(limit=5, user_id=uid) if r["metric_date"] == today_iso), None)
    device = str(data.get("device") or "Bluetooth Heart Rate Monitor")
    avg_hr = float(data["avg_hr"])
    min_hr = float(data.get("min_hr") or avg_hr)
    max_hr = float(data.get("max_hr") or avg_hr)
    samples = int(data.get("samples") or 1)

    upsert_health_metric(
        metric_date=today_iso,
        steps=existing["steps"] if existing else 0,
        walking_distance_km=existing["walking_distance_km"] if existing else 0.0,
        walking_minutes=existing["walking_minutes"] if existing else 0.0,
        active_calories=existing["active_calories"] if existing else 0.0,
        avg_heart_rate=avg_hr,
        resting_heart_rate=min_hr,
        max_heart_rate=max_hr,
        sleep_hours=existing["sleep_hours"] if existing else 0.0,
        sleep_deep_hrs=existing["sleep_deep_hrs"] if existing else 0.0,
        sleep_rem_hrs=existing["sleep_rem_hrs"] if existing else 0.0,
        sleep_core_hrs=existing["sleep_core_hrs"] if existing else 0.0,
        source=f"Bluetooth Live HR ({device})",
        user_id=uid,
    )
    conn = get_watch_connection(uid)
    connect_apple_watch(
        device_name=device,
        sync_method=conn["sync_method"],
        step_goal=conn["step_goal"],
        sleep_goal_hrs=conn["sleep_goal_hrs"],
        user_id=uid,
    )
    return _pack_watch_state(
        user,
        status_msg=f"✅ Saved live Bluetooth HR session from **{device}** ({samples} readings · Avg **{avg_hr:.0f} bpm**, Low **{min_hr:.0f} bpm**, Peak **{max_hr:.0f} bpm**)!",
        base_url=base_url,
    )


BLE_PAIR_JS = """
async (prev) => {
  const pill = document.getElementById('mf-ble-state-pill');
  const bpmEl = document.getElementById('mf-ble-bpm-value');
  const devEl = document.getElementById('mf-ble-device-name');
  const statEl = document.getElementById('mf-ble-stats');
  if (!navigator.bluetooth) {
    if (pill) { pill.textContent = 'Chrome Required'; pill.style.color = '#f87171'; }
    if (devEl) devEl.textContent = 'Open in Chrome or Edge (HTTPS / localhost) for Web Bluetooth';
    return [JSON.stringify({ok: false, error: 'Web Bluetooth requires Google Chrome or Edge (HTTPS or localhost). On iPhone/Safari, use Wi-Fi Apple Shortcuts Sync or Apple Health Upload below!'})];
  }
  try {
    if (pill) { pill.textContent = 'Scanning...'; pill.style.color = '#38bdf8'; }
    const device = await navigator.bluetooth.requestDevice({
      filters: [{ services: ['heart_rate'] }]
    });
    const server = await device.gatt.connect();
    const service = await server.getPrimaryService('heart_rate');
    const ch = await service.getCharacteristic('heart_rate_measurement');
    window.__mfBle = { deviceObj: device, device: device.name || 'Bluetooth HR Sensor', samples: [], last_bpm: null };
    ch.addEventListener('characteristicvaluechanged', (ev) => {
      const val = ev.target.value;
      const flags = val.getUint8(0);
      const bpm = (flags & 0x01) ? val.getUint16(1, true) : val.getUint8(1);
      const st = window.__mfBle;
      st.last_bpm = bpm;
      st.samples.push(bpm);
      const min = Math.min(...st.samples);
      const max = Math.max(...st.samples);
      const avg = Math.round(st.samples.reduce((a, b) => a + b, 0) / st.samples.length);
      if (bpmEl) bpmEl.textContent = String(bpm);
      if (pill) { pill.textContent = '● Live Streaming'; pill.style.color = '#34d399'; }
      if (devEl) devEl.textContent = 'Connected: ' + st.device;
      if (statEl) statEl.textContent = 'Avg ' + avg + ' · Low ' + min + ' · Peak ' + max + ' bpm (' + st.samples.length + ' pts)';
    });
    await ch.startNotifications();
    if (pill) { pill.textContent = '● Connected'; pill.style.color = '#34d399'; }
    if (devEl) devEl.textContent = 'Connected: ' + (device.name || 'Bluetooth HR Sensor');
    return [JSON.stringify({ok: true, message: 'Paired with ' + (device.name || 'Bluetooth HR Sensor') + ' — live BPM streaming! Click "Save Live Bluetooth HR" whenever ready.'})];
  } catch (err) {
    if (pill) { pill.textContent = 'Cancelled'; pill.style.color = '#fbbf24'; }
    return [JSON.stringify({ok: false, error: 'Bluetooth pairing cancelled or no Heart Rate sensor found (' + (err && err.message ? err.message : err) + '). Tip: On Apple Watch, launch the free HeartCast app first to broadcast BLE Heart Rate.'})];
  }
}
"""

BLE_SAVE_JS = """
(tok, uid, prev) => {
  const st = window.__mfBle;
  if (!st || !st.samples || st.samples.length === 0) {
    return [tok, uid, JSON.stringify({ok: false, error: 'No live Bluetooth heart rate samples yet. Click "Pair Bluetooth Heart Rate (Chrome)" first.'})];
  }
  const min = Math.min(...st.samples);
  const max = Math.max(...st.samples);
  const avg = Math.round((st.samples.reduce((a, b) => a + b, 0) / st.samples.length) * 10) / 10;
  return [tok, uid, JSON.stringify({ok: true, device: st.device, avg_hr: avg, min_hr: min, max_hr: max, samples: st.samples.length})];
}
"""

BLE_DISCONNECT_JS = """
(prev) => {
  try {
    if (window.__mfBle && window.__mfBle.deviceObj && window.__mfBle.deviceObj.gatt && window.__mfBle.deviceObj.gatt.connected) {
      window.__mfBle.deviceObj.gatt.disconnect();
    }
  } catch (e) {}
  window.__mfBle = null;
  const pill = document.getElementById('mf-ble-state-pill');
  const bpmEl = document.getElementById('mf-ble-bpm-value');
  const devEl = document.getElementById('mf-ble-device-name');
  if (pill) { pill.textContent = 'Standby'; pill.style.color = '#fbbf24'; }
  if (bpmEl) bpmEl.textContent = '--';
  if (devEl) devEl.textContent = 'Disconnected';
  return [JSON.stringify({ok: true, message: 'Disconnected Bluetooth Heart Rate sensor.'})];
}
"""


def on_sync_watch_to_guide(session_token: str, user_id: str, day_number: int, request: gr.Request = None):
    _user, uid = _resolve_auth_user(session_token, user_id, request)
    msg = sync_latest_watch_to_personal_guide(uid)
    plan = get_active_training_plan(uid)
    checkins = get_plan_checkins(int(plan["id"])) if plan else {}
    return (msg, *_pack_personal_guide_state(plan, int(day_number or 1), checkins))


def on_ai_watch_insights(session_token: str, user_id: str, request: gr.Request = None) -> str:
    _user, uid = _resolve_auth_user(session_token, user_id, request)
    history = get_health_metrics(limit=7, user_id=uid)
    conn = get_watch_connection(uid)
    if not history:
        return "Sync or log your Apple Watch data first to generate personalized health & recovery insights."

    avg_steps = int(round(sum(m["steps"] for m in history) / len(history)))
    avg_sleep = round(sum(m["sleep_hours"] for m in history) / len(history), 2)
    avg_walk = round(sum(m["walking_distance_km"] for m in history) / len(history), 2)
    rhrs = [m["resting_heart_rate"] for m in history if m["resting_heart_rate"] is not None]
    avg_rhr = round(sum(rhrs) / len(rhrs), 1) if rhrs else None

    key = get_active_api_key()
    if not key:
        return (
            f"### ⌚ 7-Day Apple Watch Health Summary ({conn['device_name']})\n"
            f"- **Steps & Walking:** Averaging **{avg_steps:,} steps/day** (goal {conn['step_goal']:,}) and **{avg_walk:.2f} km** walking.\n"
            f"- **Sleep Recovery:** Averaging **{avg_sleep:.1f} hrs/night** (target {conn['sleep_goal_hrs']:g}h).\n"
            f"- **Resting Heart Rate:** **{avg_rhr if avg_rhr is not None else 'N/A'} bpm**.\n"
            "- **Coach Tip:** Aim for 7.5+ hours sleep on heavy strength days and add a brisk 15-minute post-meal walk to easily cross your step goal."
        )

    summary_lines = [
        f"{m['metric_date']}: {m['steps']} steps, {m['walking_distance_km']} km ({m['walking_minutes']}m walk), "
        f"HR avg/rest/max={m['avg_heart_rate']}/{m['resting_heart_rate']}/{m['max_heart_rate']} bpm, "
        f"Sleep={m['sleep_hours']}h (Deep {m['sleep_deep_hrs']}h, REM {m['sleep_rem_hrs']}h), Active={m['active_calories']} kcal"
        for m in history
    ]
    prompt = (
        f"You are M-fitness AI Coach analyzing a member's real {len(history)}-day {conn['device_name']} health telemetry.\n"
        f"Daily Step Goal: {conn['step_goal']} | Sleep Goal: {conn['sleep_goal_hrs']} hrs\n"
        "Data:\n" + "\n".join(summary_lines) + "\n\n"
        "Provide 4 concise, actionable bullet points covering: (1) Sleep quality & recovery, "
        "(2) Resting & workout heart-rate trend, (3) Steps & walking consistency, and "
        "(4) How to adjust tomorrow's training intensity based on this watch data."
    )
    model = get_active_model()
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model=model, temperature=0.3, google_api_key=key)
        resp = llm.invoke(prompt)
        return (content_to_text(resp.content).strip() or "Great consistency on your Apple Watch metrics!").replace("~", "≈")
    except Exception as exc:
        return _format_gemini_error(exc, model)


def api_apple_watch_sync(watch_token: str, payload_json: str) -> str:
    """Gradio JSON API endpoint for iPhone Apple Shortcuts live Apple Watch sync."""
    try:
        payload = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Invalid JSON payload: {exc}"})
    result = ingest_watch_webhook(watch_token, payload)
    return json.dumps(result)


with gr.Blocks(title="M-fitness - Gym and Nutrition Assistant") as demo:
    # Persistent authenticated session token + private user_id stored per browser
    session_token_state = gr.BrowserState(default_value="", storage_key="mfitness_auth_session_v1")
    user_id_state = gr.BrowserState(default_value="", storage_key="mfitness_user_profile_v1")

    # ── LOGIN & SIGN-UP GATE ────────────────────────────────────────────────
    with gr.Column(visible=True, elem_id="mf-auth-gate") as auth_view:
        gr.HTML(value=render_login_hero_html())
        auth_status_md = gr.Markdown(value="")
        with gr.Tabs():
            with gr.Tab("🔑 Sign In"):
                with gr.Row():
                    login_email = gr.Textbox(
                        label="Email Address",
                        placeholder="you@example.com",
                        value="",
                    )
                    login_password = gr.Textbox(
                        label="Password",
                        placeholder="Enter your password",
                        type="password",
                        value="",
                    )
                with gr.Row():
                    login_btn = gr.Button("Sign In to M-fitness", variant="primary")
                    demo_login_btn = gr.Button("⚡ Quick Demo Sign In (1-Click)", variant="secondary")
                gr.Markdown(
                    f"*Want to test immediately? Click **Quick Demo Sign In** or use `{DEMO_EMAIL}` / `{DEMO_PASSWORD}` — or switch to **Create Account** to register your own private profile.*"
                )

            with gr.Tab("✨ Create Account"):
                with gr.Row():
                    reg_name = gr.Textbox(label="Full Name", placeholder="e.g. Mukesh Singh")
                    reg_email = gr.Textbox(label="Email Address", placeholder="you@example.com")
                with gr.Row():
                    reg_password = gr.Textbox(
                        label="Password (min 6 characters)",
                        placeholder="Create a strong password",
                        type="password",
                    )
                    reg_confirm = gr.Textbox(
                        label="Confirm Password",
                        placeholder="Re-enter your password",
                        type="password",
                    )
                reg_btn = gr.Button("Create Account & Start Training", variant="primary")

    # ── AUTHENTICATED MAIN M-FITNESS STUDIO ─────────────────────────────────
    with gr.Column(visible=False, elem_id="mf-main-app") as main_app_view:
        hero_header_html = gr.HTML(
            value=render_hero_header_html(
                ai_active=bool(get_active_api_key()),
                model_name=get_active_model(),
                is_public=IS_PUBLIC_DEPLOY,
            )
        )
        with gr.Row():
            account_bar_html = gr.HTML(value="", scale=6)
            logout_btn = gr.Button("🚪 Sign Out", variant="secondary", scale=0, min_width=130)

        with gr.Tabs():
            with gr.Tab("🤖 AI Assistant"):
                status_md = gr.Markdown(value=status_banner_markdown())
                if not IS_PUBLIC_DEPLOY:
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
                    multimodal=True,
                    textbox=gr.MultimodalTextbox(
                        file_count="multiple",
                        sources=["upload"],
                        placeholder="Ask M-fitness or attach pictures, meal photos, workout PDFs, CSV/TXT logs...",
                        show_label=False,
                    ),
                    chatbot=gr.Chatbot(
                        height=500,
                        avatar_images=(
                            None,
                            MFITNESS_ICON_PATH if os.path.isfile(MFITNESS_ICON_PATH) else None,
                        ),
                    ),
                    title="M-fitness - Gym and Nutrition Assistant",
                    description="Chat with M-fitness about workouts, strength/hypertrophy programming, and healthy eating — or attach pictures, meal photos, PDFs, and files.",
                    examples=[
                        {"text": "Give me a 3-day full-body workout focused on strength.", "files": []},
                        {"text": "How many grams of protein should I aim for if I weigh 75 kg and want to get stronger?", "files": []},
                        {"text": "Make a simple 1-week meal plan for fat loss with high protein.", "files": []},
                        {"text": "What is a good push/pull/legs split for hypertrophy?", "files": []},
                    ],
                    save_history=True,
                )

            with gr.Tab("🏋️ Exercise Library"):
                gr.Markdown(
                    "## Exercise Library (Grouped by Muscle Group)\n"
                    "Pick a body group (**Legs**, **Abs & Core**, **Chest**, **Back**, **Shoulders**, **Arms**, or **Full Body & Mobility**) "
                    "to browse only that group's exercises, slow-motion human studio form, and targeted muscle effects."
                )

                body_group_selector = gr.Radio(
                    choices=["All Groups"] + EXERCISE_GROUP_ORDER,
                    value="Legs",
                    label="Select Muscle Group",
                    elem_classes=["mf-group-radio"],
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

                gr.Markdown("### Exercises in Selected Group\nClick any row below to load its slow-motion human movement and targeted muscle effect above.")
                exercise_table = gr.Dataframe(
                    headers=["Exercise", "Muscle Group", "Equipment", "Training Type", "Level"],
                    value=filter_exercises("Legs"),
                    datatype=["str", "str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                    elem_classes=["mf-interactive-table"],
                )

                body_group_selector.change(
                    on_select_body_group,
                    inputs=[body_group_selector, demo_playing],
                    outputs=[group_summary_html, demo_exercise, demo_preview, exercise_table],
                )
                exercise_table.select(
                    select_exercise_from_table,
                    inputs=[exercise_table, demo_playing],
                    outputs=[demo_exercise, demo_preview],
                )

            with gr.Tab("🎯 Personal Guide"):
                _init_plan = None
                _init_checkins = {}
                _init_day = 1
                _init_day_obj = None
                _init_ci = None

                gr.Markdown(
                    "## Personal Guide Training\n"
                    "Set your body goal (**Lean** or **Bulky**), choose **Veg / Non-Veg** nutrition, and pick your "
                    "program length (**15, 30, 45, 60, or 90 days**). Track your workouts & meals daily and check your "
                    "**Nightly Planned vs. Achieved Report** every evening. *(🔒 Saved privately to your M-fitness account.)*"
                )

                with gr.Accordion("1. Goal, Diet & Plan Duration Setup", open=True):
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
                    elem_classes=["mf-interactive-table"],
                )

            with gr.Tab("⌚ Apple Watch"):
                gr.Markdown(
                    "## ⌚ Apple Watch & Health Tracking\n"
                    "Connect via **🔵 Live Bluetooth Heart Rate** (Chrome + HeartCast/BLE strap), **📡 Automatic iPhone Shortcut over Wi-Fi/5G**, "
                    "or **📥 Apple Health Export** to track **Sleep (Deep/REM/Core)**, **Heart Rate**, **Steps**, and **Walking Distance**."
                )

                watch_conn_banner_html = gr.HTML(value="")
                ble_payload_box = gr.Textbox(value="", visible=False)
                with gr.Row():
                    ble_pair_btn = gr.Button("🔵 Pair Live Bluetooth Heart Rate (Chrome)", variant="primary")
                    ble_save_btn = gr.Button("💾 Save Live Bluetooth HR to Today's Log", variant="secondary")
                    ble_disconnect_btn = gr.Button("Stop Bluetooth HR")

                watch_dashboard_html = gr.HTML(value="")
                watch_status_md = gr.Markdown(value="")

                with gr.Accordion("1. Connect Apple Watch & Daily Targets", open=True):
                    with gr.Row():
                        watch_device = gr.Dropdown(
                            choices=APPLE_WATCH_MODELS,
                            value=APPLE_WATCH_MODELS[0],
                            label="Apple Watch Model",
                        )
                        watch_sync_method = gr.Dropdown(
                            choices=SYNC_METHODS,
                            value=SYNC_METHODS[0],
                            label="Sync Method",
                        )
                    with gr.Row():
                        watch_step_goal = gr.Number(
                            value=10000,
                            label="Daily Step Goal",
                            minimum=1000,
                            maximum=50000,
                            precision=0,
                        )
                        watch_sleep_goal = gr.Number(
                            value=7.5,
                            label="Daily Sleep Goal (hrs)",
                            minimum=4.0,
                            maximum=12.0,
                            step=0.5,
                        )
                    with gr.Row():
                        watch_connect_btn = gr.Button("⌚ Connect Apple Watch", variant="primary")
                        watch_sample_btn = gr.Button("⚡ Connect & Sync 7-Day Watch Sample", variant="secondary")
                        watch_disconnect_btn = gr.Button("Disconnect Watch")

                with gr.Accordion("2. Real Apple Health Import (.zip / .xml / .json / .csv) & iPhone Shortcuts Live Sync", open=False):
                    with gr.Row():
                        watch_import_file = gr.File(
                            label="Upload Apple Health export.zip, export.xml, Health Auto Export .json, or .csv",
                            file_types=[".zip", ".xml", ".json", ".csv"],
                        )
                        watch_import_btn = gr.Button("📥 Import Apple Health File", variant="primary")
                    watch_shortcut_html = gr.HTML(value="")
                    with gr.Row():
                        watch_test_webhook_btn = gr.Button("📡 Test Live iPhone Shortcut Webhook Sync", variant="secondary")
                        watch_rotate_token_btn = gr.Button("🔄 Rotate Private Sync Token")

                with gr.Accordion("3. Log or Update Daily Watch Reading Manually", open=False):
                    with gr.Row():
                        w_date = gr.Textbox(value=_date.today().isoformat(), label="Date (YYYY-MM-DD)")
                        w_steps = gr.Number(value=8500, label="Steps", minimum=0, precision=0)
                        w_walk_km = gr.Number(value=6.2, label="Walking Distance (km)", minimum=0, step=0.1)
                        w_walk_min = gr.Number(value=60.0, label="Walking Time (min)", minimum=0)
                        w_active_kcal = gr.Number(value=520.0, label="Active Calories (kcal)", minimum=0)
                    with gr.Row():
                        w_avg_hr = gr.Number(value=75.0, label="Avg Heart Rate (bpm)", minimum=30, maximum=220)
                        w_rest_hr = gr.Number(value=58.0, label="Resting Heart Rate (bpm)", minimum=30, maximum=140)
                        w_max_hr = gr.Number(value=145.0, label="Peak Heart Rate (bpm)", minimum=40, maximum=230)
                        w_sleep = gr.Number(value=7.5, label="Total Sleep (hrs)", minimum=0, maximum=16, step=0.1)
                        w_deep = gr.Number(value=1.6, label="Deep Sleep (hrs)", minimum=0, maximum=8, step=0.1)
                        w_rem = gr.Number(value=1.8, label="REM Sleep (hrs)", minimum=0, maximum=8, step=0.1)
                    watch_save_manual_btn = gr.Button("💾 Save Daily Watch Metrics", variant="primary")

                with gr.Row():
                    watch_sync_guide_btn = gr.Button("🔄 Sync Today's Watch Sleep & Walking to Personal Guide", variant="primary")
                    watch_ai_insights_btn = gr.Button("🤖 Get Gemini AI Sleep, Heart Rate & Steps Insights", variant="secondary")
                watch_ai_insights_md = gr.Markdown(value="")

                gr.Markdown("### 4. Apple Watch Health History Log")
                watch_history_table = gr.Dataframe(
                    headers=["Date", "Steps", "Walking", "Heart Rate (Avg/Rest/Max)", "Sleep (Total · Deep/REM)", "Active Energy", "Source"],
                    value=[],
                    datatype=["str"] * 7,
                    interactive=False,
                    wrap=True,
                    elem_classes=["mf-interactive-table"],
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

    _watch_outputs = [
        account_bar_html,
        watch_conn_banner_html,
        watch_dashboard_html,
        watch_status_md,
        watch_device,
        watch_sync_method,
        watch_step_goal,
        watch_sleep_goal,
        watch_shortcut_html,
        watch_history_table,
        w_date,
        w_steps,
        w_walk_km,
        w_walk_min,
        w_avg_hr,
        w_rest_hr,
        w_max_hr,
        w_sleep,
        w_deep,
        w_rem,
        w_active_kcal,
    ]

    _auth_outputs = [
        session_token_state,
        user_id_state,
        auth_view,
        main_app_view,
        auth_status_md,
        login_email,
        login_password,
        reg_name,
        reg_email,
        reg_password,
        reg_confirm,
        pg_ai_review_md,
        pg_export_file,
        watch_ai_insights_md,
        *_pg_outputs,
        *_watch_outputs,
    ]

    # Auth wiring
    login_btn.click(
        on_login_submit,
        inputs=[login_email, login_password],
        outputs=_auth_outputs,
    )
    login_password.submit(
        on_login_submit,
        inputs=[login_email, login_password],
        outputs=_auth_outputs,
    )
    demo_login_btn.click(
        on_demo_login,
        inputs=[],
        outputs=_auth_outputs,
    )
    reg_btn.click(
        on_register_submit,
        inputs=[reg_name, reg_email, reg_password, reg_confirm],
        outputs=_auth_outputs,
    )
    logout_btn.click(
        on_logout_click,
        inputs=[session_token_state],
        outputs=_auth_outputs,
    )

    # Personal Guide wiring
    pg_generate_btn.click(
        on_generate_personal_plan,
        inputs=[
            user_id_state,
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
        outputs=[user_id_state, *_pg_outputs],
    )
    pg_day_dropdown.change(
        on_select_plan_day,
        inputs=[user_id_state, pg_day_dropdown],
        outputs=_pg_outputs,
    )
    pg_history_table.select(
        on_select_history_row,
        inputs=[user_id_state],
        outputs=_pg_outputs,
    )
    pg_save_checkin_btn.click(
        on_save_daily_checkin,
        inputs=[
            user_id_state,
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
    pg_mark_all_btn.click(
        on_mark_all_planned_done,
        inputs=[user_id_state, pg_day_dropdown],
        outputs=_pg_outputs,
    )
    pg_ai_review_btn.click(
        on_ai_nightly_review,
        inputs=[user_id_state, pg_day_dropdown],
        outputs=[pg_ai_review_md],
    )
    pg_export_pdf_btn.click(
        on_export_personal_plan_pdf,
        inputs=[user_id_state, pg_day_dropdown],
        outputs=[pg_export_file],
    )

    # Apple Watch wiring
    ble_pair_btn.click(
        on_ble_status_update,
        inputs=[ble_payload_box],
        outputs=[watch_status_md],
        js=BLE_PAIR_JS,
    )
    ble_save_btn.click(
        on_save_ble_hr_session,
        inputs=[session_token_state, user_id_state, ble_payload_box],
        outputs=_watch_outputs,
        js=BLE_SAVE_JS,
    )
    ble_disconnect_btn.click(
        on_ble_status_update,
        inputs=[ble_payload_box],
        outputs=[watch_status_md],
        js=BLE_DISCONNECT_JS,
    )
    watch_connect_btn.click(
        on_connect_watch,
        inputs=[session_token_state, user_id_state, watch_device, watch_sync_method, watch_step_goal, watch_sleep_goal],
        outputs=_watch_outputs,
    )
    watch_sample_btn.click(
        on_sync_sample_watch,
        inputs=[session_token_state, user_id_state, watch_device, watch_step_goal, watch_sleep_goal],
        outputs=_watch_outputs,
    )
    watch_disconnect_btn.click(
        on_disconnect_watch,
        inputs=[session_token_state, user_id_state],
        outputs=_watch_outputs,
    )
    watch_import_btn.click(
        on_import_watch_file,
        inputs=[session_token_state, user_id_state, watch_import_file],
        outputs=_watch_outputs,
    )
    watch_save_manual_btn.click(
        on_save_manual_watch_metrics,
        inputs=[
            session_token_state,
            user_id_state,
            w_date,
            w_steps,
            w_walk_km,
            w_walk_min,
            w_avg_hr,
            w_rest_hr,
            w_max_hr,
            w_sleep,
            w_deep,
            w_rem,
            w_active_kcal,
        ],
        outputs=_watch_outputs,
    )
    watch_test_webhook_btn.click(
        on_test_shortcut_webhook,
        inputs=[session_token_state, user_id_state],
        outputs=_watch_outputs,
    )
    watch_rotate_token_btn.click(
        on_rotate_watch_token,
        inputs=[session_token_state, user_id_state],
        outputs=_watch_outputs,
    )
    watch_sync_guide_btn.click(
        on_sync_watch_to_guide,
        inputs=[session_token_state, user_id_state, pg_day_dropdown],
        outputs=[watch_status_md, *_pg_outputs],
    )
    watch_ai_insights_btn.click(
        on_ai_watch_insights,
        inputs=[session_token_state, user_id_state],
        outputs=[watch_ai_insights_md],
    )

    # Expose live JSON API endpoint for iPhone Apple Shortcuts sync
    gr.api(api_apple_watch_sync, api_name="apple_watch_sync")

    demo.load(
        init_user_session,
        inputs=[session_token_state, user_id_state],
        outputs=_auth_outputs,
    )

chatbot_ui.saved_conversations.secret = os.environ.get("GRADIO_SECRET")
chatbot_ui.saved_conversations.storage_key = os.environ.get("GRADIO_STORAGE_KEY")

if __name__ == "__main__":
    gradio_temp = os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()
    allowed_paths = [gradio_temp, str(ASSETS_DIR)]
    server_port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT", "7860"))
    server_name = os.environ.get("GRADIO_SERVER_NAME") or ("0.0.0.0" if IS_PUBLIC_DEPLOY else "127.0.0.1")
    share_public = os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes"}
    favicon = MFITNESS_ICON_PATH if os.path.isfile(MFITNESS_ICON_PATH) else None

    if os.environ.get("RENDER") and not share_public:
        # Production ASGI mount for Render Docker (avoids Gradio's localhost self-ping check)
        from fastapi import FastAPI
        import uvicorn

        fastapi_app = FastAPI(title="M-fitness")

        @fastapi_app.get("/healthz")
        def _healthz():
            return {"status": "ok", "service": "m-fitness"}

        demo.queue()
        gc.collect()
        mounted_app = gr.mount_gradio_app(
            fastapi_app,
            demo,
            path="",
            server_name="0.0.0.0",
            server_port=server_port,
            theme=build_mfitness_theme(),
            css=CUSTOM_CSS,
            allowed_paths=allowed_paths,
            favicon_path=favicon,
            ssr_mode=False,
        )
        uvicorn.run(mounted_app, host="0.0.0.0", port=server_port, proxy_headers=True, forwarded_allow_ips="*")
    else:
        demo.queue().launch(
            server_name=server_name,
            server_port=server_port,
            share=share_public,
            theme=build_mfitness_theme(),
            css=CUSTOM_CSS,
            allowed_paths=allowed_paths,
            favicon_path=favicon,
        )
