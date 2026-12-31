import os
import tempfile
import base64
from html import escape
from typing import Any, List, Tuple

from dotenv import load_dotenv
import gradio as gr
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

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

load_dotenv()

MODEL = os.environ.get("MODEL", "gemini-2.0-flash")
ASSETS_DIR = os.path.join(os.getcwd(), "assets")
MFITNESS_ICON_PATH = os.path.join(ASSETS_DIR, "arlo.png")


def build_history_messages(
    history: List[Tuple[str, str]],
) -> List[AIMessage | HumanMessage]:
    """Build a history message list from a list of tuples.

    Args:
        history (List[Tuple[str, str]]): A list of tuples.

    Returns:
        List[AIMessage | HumanMessage]: A history message list.
    """
    messages = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        else:
            user_msg, bot_msg = item[:2]
            messages.append(HumanMessage(content=user_msg))
            messages.append(AIMessage(content=bot_msg))
    return messages


def content_to_text(content: Any) -> str:
    """Convert a content of any type to a text string.

    Args:
        content (Any): The content to be converted.

    Returns:
        str: Content converted to text string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part) for part in content)
    return str(content)


def extract_generated_files(messages: List[Any]) -> List[str]:
    """Return the most recent tool-returned file path (if any).

    Args:
        messages (List[Any]): A list of messages.

    Returns:
        List[str]: A list of file paths.
    """
    found: list[str] = []

    for m in messages or []:
        if not isinstance(m, ToolMessage):
            continue

        # The save tool returns the file path directly
        text = content_to_text(m.content).strip()
        if text and os.path.isfile(text):
            found.append(text)

    return [found[-1]] if found else []


def chat(message: str, history: List) -> Any:
    """Entrypoint function for chat.

    Args:
        message (str): Message to send.
        history (List[Tuple[str, str]]): A list of tuples containing history messages.

    Returns:
        Any: Assistant text, or a dict with `text` and `files`.
    """
    gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not gemini_api_key:
        return "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable."

    llm = ChatGoogleGenerativeAI(
        model=MODEL,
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
    state_messages.append(HumanMessage(content=message))

    try:
        result = agent.invoke({"messages": state_messages})
    except Exception as e:
        return f"Unexpected error: {type(e).__name__}: {e}"

    latest_text = ""
    for m in reversed(result["messages"]):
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


EXERCISES = [
    ["Barbell Squat", "Legs", "Barbell", "Strength", "Beginner"],
    ["Dumbbell Bench Press", "Chest", "Dumbbells", "Strength", "Beginner"],
    ["Romanian Deadlift", "Hamstrings", "Barbell", "Strength", "Intermediate"],
    ["Lat Pulldown", "Back", "Cable Machine", "Strength", "Beginner"],
    ["Seated Cable Row", "Back", "Cable Machine", "Strength", "Beginner"],
    ["Dumbbell Lateral Raise", "Shoulders", "Dumbbells", "Hypertrophy", "Beginner"],
    ["Barbell Overhead Press", "Shoulders", "Barbell", "Strength", "Intermediate"],
    ["Walking Lunges", "Legs", "Bodyweight", "Strength", "Beginner"],
    ["Plank", "Core", "Bodyweight", "Core", "Beginner"],
    ["Mountain Climbers", "Core", "Bodyweight", "Cardio", "Beginner"],
    ["Cable Triceps Pushdown", "Arms", "Cable Machine", "Hypertrophy", "Beginner"],
    ["Dumbbell Biceps Curl", "Arms", "Dumbbells", "Hypertrophy", "Beginner"],
    ["Hip Flexor Stretch", "Mobility", "Bodyweight", "Mobility", "Beginner"],
    ["Glute Bridge", "Glutes", "Bodyweight", "Strength", "Beginner"],
    ["Kettlebell Swing", "Full Body", "Kettlebell", "Power", "Intermediate"],
]

EXERCISE_POSTURE_CARDS = [
    (os.path.join(ASSETS_DIR, "exercises", "barbell-squat.png"), "Barbell squat · knees track over toes"),
    (os.path.join(ASSETS_DIR, "exercises", "dumbbell-press.png"), "Dumbbell press · wrists stacked over chest"),
    (os.path.join(ASSETS_DIR, "exercises", "romanian-deadlift.png"), "Romanian deadlift · neutral spine and hip hinge"),
    (os.path.join(ASSETS_DIR, "exercises", "lat-pulldown.png"), "Lat pulldown · chest lifted, shoulders down"),
]


def cycle_posture_cards(index: int):
    """Keep the posture gallery in a stable order."""
    return EXERCISE_POSTURE_CARDS, 0


EXERCISE_DEMO_IMAGES = {
    "Barbell Squat": ("squat", "Squat down under control; knees track over toes and spine stays neutral."),
    "Dumbbell Bench Press": ("press", "Lower with control, keep wrists stacked, then press without flaring the elbows."),
    "Romanian Deadlift": ("hinge", "Push the hips back with a soft knee bend; keep a long, neutral spine."),
    "Lat Pulldown": ("pull", "Pull to the upper chest with shoulders down; do not swing the torso."),
    "Seated Cable Row": ("row", "Keep the chest tall, pull toward the ribs, and return without rounding."),
    "Dumbbell Lateral Raise": ("raise", "Raise with soft elbows to shoulder height without shrugging."),
    "Barbell Overhead Press": ("press", "Brace the core and press overhead with wrists stacked over shoulders."),
    "Walking Lunges": ("lunge", "Step softly, lower under control, and keep the front knee tracking over the foot."),
    "Plank": ("plank", "Keep shoulders, hips, and heels in one straight line while bracing the core."),
    "Mountain Climbers": ("climber", "Stay strong through the shoulders while driving one knee at a time."),
    "Cable Triceps Pushdown": ("pushdown", "Keep elbows pinned to the ribs and extend without swinging."),
    "Dumbbell Biceps Curl": ("curl", "Keep elbows still and curl through the full controlled range."),
    "Hip Flexor Stretch": ("stretch", "Tuck the pelvis gently and shift forward without arching the lower back."),
    "Glute Bridge": ("bridge", "Drive through the heels and squeeze the glutes at the top without overextending."),
    "Kettlebell Swing": ("swing", "Hinge at the hips and snap them forward; the arms stay relaxed and the spine neutral."),
}


def exercise_demo_html(exercise_name: str, playing: bool = True) -> str:
    """Render an exercise-specific joint animation rather than translating one image."""
    motion, cue = EXERCISE_DEMO_IMAGES.get(exercise_name, EXERCISE_DEMO_IMAGES["Barbell Squat"])
    animation_class = "mfitness-demo-playing" if playing else "mfitness-demo-paused"
    title = escape(exercise_name or "Barbell Squat")
    safe_cue = escape(cue)
    if motion == "squat":
        gif_path = os.path.join(ASSETS_DIR, "exercises", "barbell-squat-slow.gif")
        with open(gif_path, "rb") as gif_file:
            gif_data = base64.b64encode(gif_file.read()).decode("ascii")
        return f"""
        <style>
          .mfitness-video-demo {{ border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px;
            background: linear-gradient(135deg, #fff7ed, #ffffff); }}
          .mfitness-video-demo h3 {{ margin: 0 0 4px; color: #171717; }}
          .mfitness-video-demo p {{ margin: 0 0 12px; color: #525252; }}
          .mfitness-video-stage {{ position: relative; height: 430px; border-radius: 14px;
            overflow: hidden; background: #eee; display: flex; justify-content: center; }}
          .mfitness-video-stage img {{ height: 100%; width: 100%; object-fit: contain; }}
          .mfitness-video-note {{ margin-top: 10px; color: #525252; font-size: 13px; }}
        </style>
        <div class="mfitness-video-demo">
          <h3>{title} · realistic male-athlete slow motion</h3>
          <p>{safe_cue}</p>
          <div class="mfitness-video-stage">
            <img src="data:image/gif;base64,{gif_data}" alt="Realistic slow-motion male barbell squat movement">
          </div>
          <div class="mfitness-video-note">Local M-fitness motion reference · slow controlled repetition · no external video player.</div>
        </div>
        """
        frame_paths = [
            os.path.join(ASSETS_DIR, "exercises", "barbell-squat-top.png"),
            os.path.join(ASSETS_DIR, "exercises", "barbell-squat-bottom.png"),
        ]
        frame_data = []
        for frame_path in frame_paths:
            with open(frame_path, "rb") as frame_file:
                frame_data.append(base64.b64encode(frame_file.read()).decode("ascii"))
        return f"""
        <style>
          .mfitness-photo-demo {{ border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px;
            background: linear-gradient(135deg, #fff7ed, #ffffff); }}
          .mfitness-photo-demo h3 {{ margin: 0 0 4px; color: #171717; }}
          .mfitness-photo-demo p {{ margin: 0 0 12px; color: #525252; }}
          .mfitness-photo-stage {{ position: relative; height: 390px; border-radius: 14px;
            background: #eee; overflow: hidden; display: flex; justify-content: center; }}
          .mfitness-photo-stage img {{ position: absolute; height: 100%; width: 100%; object-fit: contain;
            animation-duration: 8s; animation-timing-function: ease-in-out; animation-iteration-count: infinite; }}
          .mfitness-photo-stage img:first-child {{ animation-name: squatTop; }}
          .mfitness-photo-stage img:last-child {{ animation-name: squatBottom; }}
          .mfitness-photo-demo-paused .mfitness-photo-stage img {{ animation: none; }}
          .mfitness-photo-demo-paused .mfitness-photo-stage img:last-child {{ opacity: 0; }}
          .mfitness-photo-demo .motion-label {{ position: absolute; top: 14px; right: 14px; z-index: 3;
            padding: 5px 9px; border-radius: 999px; background: #171717; color: white; font-size: 12px; }}
          @keyframes squatTop {{ 0%, 28% {{ opacity: 1; }} 43%, 78% {{ opacity: 0; }} 93%, 100% {{ opacity: 1; }} }}
          @keyframes squatBottom {{ 0%, 28% {{ opacity: 0; }} 43%, 78% {{ opacity: 1; }} 93%, 100% {{ opacity: 0; }} }}
        </style>
        <div class="mfitness-photo-demo {animation_class}">
          <h3>{title} · realistic motion preview</h3>
          <p>{safe_cue}</p>
          <div class="mfitness-photo-stage">
            <span class="motion-label">{'▶ Playing' if playing else '❚❚ Paused'}</span>
            <img src="data:image/png;base64,{frame_data[0]}" alt="Standing barbell squat start position">
            <img src="data:image/png;base64,{frame_data[1]}" alt="Bottom barbell squat position from the attached reference">
          </div>
        </div>
        """
    if motion == "hinge":
        return f"""
        <style>
          .mfitness-deadlift-demo {{ border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px;
            background: linear-gradient(135deg, #fff7ed, #ffffff); overflow: hidden; }}
          .mfitness-deadlift-demo h3 {{ margin: 0 0 4px; color: #171717; }}
          .mfitness-deadlift-demo p {{ margin: 0 0 12px; color: #525252; }}
          .mfitness-deadlift-stage {{ position: relative; height: 330px; border-radius: 14px;
            background: #f4f4f5; display: flex; justify-content: center; align-items: center; overflow: hidden; }}
          .mfitness-deadlift-stage::after {{ content: ''; position: absolute; left: 12%; right: 12%; bottom: 52px;
            height: 3px; background: #fb923c; border-radius: 99px; box-shadow: 0 0 0 5px #fed7aa; }}
          .mfitness-deadlift-demo svg {{ width: 430px; height: 270px; z-index: 1; overflow: visible; }}
          .mfitness-deadlift-demo .body {{ stroke: #2563eb; stroke-width: 18; stroke-linecap: round; fill: none; }}
          .mfitness-deadlift-demo .limb {{ stroke: #202124; stroke-width: 9; stroke-linecap: round; fill: none; }}
          .mfitness-deadlift-demo .skin {{ fill: #c9855d; stroke: #202124; stroke-width: 4; }}
          .mfitness-deadlift-demo .barbell {{ stroke: #f97316; stroke-width: 6; stroke-linecap: round; fill: none; }}
          .mfitness-deadlift-demo .plate {{ fill: #202124; stroke: #f97316; stroke-width: 4; }}
          .mfitness-deadlift-demo .deadlift-body {{ transform-box: view-box; transform-origin: 205px 150px; }}
          .mfitness-deadlift-demo .deadlift-bar {{ transform-box: view-box; transform-origin: 205px 150px; }}
          .mfitness-deadlift-demo-playing .deadlift-body {{ animation: deadliftHinge 5.2s ease-in-out infinite; }}
          .mfitness-deadlift-demo-playing .deadlift-bar {{ animation: deadliftBar 5.2s ease-in-out infinite; }}
          .mfitness-deadlift-demo-paused .deadlift-body, .mfitness-deadlift-demo-paused .deadlift-bar {{ animation: none; }}
          @keyframes deadliftHinge {{ 0%, 18%, 82%, 100% {{ transform: rotate(0deg) translate(0, 0); }}
            50% {{ transform: rotate(17deg) translate(-5px, 18px); }} }}
          @keyframes deadliftBar {{ 0%, 18%, 82%, 100% {{ transform: translate(0, 0); }}
            50% {{ transform: translate(-5px, 52px); }} }}
          .mfitness-deadlift-demo .motion-label {{ position: absolute; top: 14px; right: 14px; z-index: 2;
            padding: 5px 9px; border-radius: 999px; background: #171717; color: white; font-size: 12px; }}
        </style>
        <div class="mfitness-deadlift-demo {animation_class}">
          <h3>{title} · realistic hip-hinge preview</h3>
          <p>{safe_cue}</p>
          <div class="mfitness-deadlift-stage">
            <span class="motion-label">{'▶ Playing' if playing else '❚❚ Paused'}</span>
            <svg viewBox="0 0 430 270" role="img" aria-label="Side-view male athlete performing a Romanian deadlift with a neutral spine">
              <g class="deadlift-body">
                <circle class="skin" cx="112" cy="66" r="20"/>
                <line class="body" x1="129" y1="83" x2="188" y2="139"/>
                <circle class="skin" cx="188" cy="139" r="13"/>
                <line class="limb" x1="188" y1="145" x2="208" y2="194"/>
                <line class="limb" x1="208" y1="194" x2="210" y2="226"/>
                <line class="limb" x1="210" y1="226" x2="242" y2="226"/>
                <line class="limb" x1="188" y1="145" x2="230" y2="185"/>
                <line class="limb" x1="230" y1="185" x2="248" y2="226"/>
                <line class="limb" x1="248" y1="226" x2="280" y2="226"/>
                <line class="limb" x1="140" y1="94" x2="170" y2="145"/>
                <line class="limb" x1="170" y1="145" x2="188" y2="176"/>
              </g>
              <g class="deadlift-bar">
                <line class="barbell" x1="155" y1="178" x2="290" y2="178"/>
                <circle class="plate" cx="151" cy="178" r="18"/><circle class="plate" cx="294" cy="178" r="18"/>
                <line class="barbell" x1="143" y1="178" x2="302" y2="178"/>
              </g>
            </svg>
          </div>
        </div>
        """
    if motion == "plank":
        return f"""
        <style>
          .mfitness-plank-demo {{ border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px;
            background: linear-gradient(135deg, #fff7ed, #ffffff); overflow: hidden; }}
          .mfitness-plank-demo h3 {{ margin: 0 0 4px; color: #171717; }}
          .mfitness-plank-demo p {{ margin: 0 0 12px; color: #525252; }}
          .mfitness-plank-stage {{ position: relative; height: 330px; border-radius: 14px;
            background: #f4f4f5; display: flex; justify-content: center; align-items: center; overflow: hidden; }}
          .mfitness-plank-stage::after {{ content: ''; position: absolute; left: 12%; right: 12%; bottom: 62px;
            height: 3px; background: #fb923c; border-radius: 99px; box-shadow: 0 0 0 5px #fed7aa; }}
          .mfitness-plank-demo svg {{ width: 430px; height: 260px; z-index: 1; overflow: visible; }}
          .mfitness-plank-demo .body {{ stroke: #2563eb; stroke-width: 18; stroke-linecap: round; fill: none; }}
          .mfitness-plank-demo .limb {{ stroke: #202124; stroke-width: 9; stroke-linecap: round; fill: none; }}
          .mfitness-plank-demo .skin {{ fill: #c9855d; stroke: #202124; stroke-width: 4; }}
          .mfitness-plank-demo .mat {{ stroke: #f97316; stroke-width: 6; stroke-linecap: round; }}
          .mfitness-plank-demo .plank-hip {{ transform-box: fill-box; transform-origin: center; }}
          .mfitness-plank-demo-playing .plank-hip {{ animation: plankHip 4.8s ease-in-out infinite; }}
          .mfitness-plank-demo-paused .plank-hip {{ animation: none; }}
          @keyframes plankHip {{ 0%, 100% {{ transform: translateY(0); }} 50% {{ transform: translateY(7px); }} }}
          .mfitness-plank-demo .motion-label {{ position: absolute; top: 14px; right: 14px; z-index: 2;
            padding: 5px 9px; border-radius: 999px; background: #171717; color: white; font-size: 12px; }}
        </style>
        <div class="mfitness-plank-demo {animation_class}">
          <h3>{title} · realistic alignment preview</h3>
          <p>{safe_cue}</p>
          <div class="mfitness-plank-stage">
            <span class="motion-label">{'▶ Playing' if playing else '❚❚ Paused'}</span>
            <svg viewBox="0 0 430 260" role="img" aria-label="Side-view male athlete forearm plank posture">
              <line class="mat" x1="38" y1="202" x2="392" y2="202"/>
              <circle class="skin" cx="79" cy="99" r="20"/>
              <line class="body" x1="101" y1="115" x2="214" y2="137"/>
              <g class="plank-hip">
                <circle class="skin" cx="214" cy="137" r="13"/>
                <line class="limb" x1="214" y1="143" x2="295" y2="159"/>
                <line class="limb" x1="295" y1="159" x2="360" y2="177"/>
                <line class="limb" x1="360" y1="177" x2="382" y2="199"/>
              </g>
              <line class="limb" x1="104" y1="122" x2="77" y2="171"/>
              <line class="limb" x1="77" y1="171" x2="77" y2="199"/>
              <line class="limb" x1="77" y1="199" x2="112" y2="199"/>
              <line class="limb" x1="113" y1="123" x2="95" y2="171"/>
              <line class="limb" x1="95" y1="171" x2="95" y2="199"/>
              <line class="limb" x1="95" y1="199" x2="128" y2="199"/>
            </svg>
          </div>
        </div>
        """
    if motion in {"press", "pull", "row", "raise", "lunge", "climber", "pushdown", "curl", "stretch", "bridge", "swing"}:
        scenes = {
            "press": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a controlled dumbbell bench press">
              <rect x="110" y="172" width="220" height="12" rx="6" fill="#52525b"/>
              <line class="limb" x1="120" y1="184" x2="110" y2="222"/><line class="limb" x1="310" y1="184" x2="320" y2="222"/>
              <circle class="skin" cx="140" cy="128" r="19"/><line class="body" x1="158" y1="139" x2="255" y2="160"/>
              <line class="limb press-arm" x1="178" y1="143" x2="188" y2="104"/><line class="limb press-arm" x1="248" y1="158" x2="258" y2="112"/>
              <g class="bench-bar"><line class="barbell" x1="170" y1="92" x2="275" y2="92"/><circle class="plate" cx="164" cy="92" r="13"/><circle class="plate" cx="281" cy="92" r="13"/></g>
              <line class="limb" x1="255" y1="160" x2="302" y2="190"/><line class="limb" x1="302" y1="190" x2="324" y2="218"/>
            </svg>''',
            "pull": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a controlled lat pulldown">
              <line class="barbell" x1="104" y1="42" x2="325" y2="42"/><line class="barbell" x1="214" y1="42" x2="214" y2="74"/>
              <g class="pull-handle"><line class="barbell" x1="156" y1="76" x2="272" y2="76"/><line class="limb" x1="174" y1="82" x2="185" y2="116"/><line class="limb" x1="255" y1="82" x2="244" y2="116"/></g>
              <circle class="skin" cx="214" cy="95" r="20"/><line class="body" x1="214" y1="120" x2="214" y2="188"/>
              <line class="limb" x1="214" y1="188" x2="174" y2="232"/><line class="limb" x1="214" y1="188" x2="254" y2="232"/>
              <line class="limb" x1="174" y1="232" x2="155" y2="232"/><line class="limb" x1="254" y1="232" x2="273" y2="232"/>
              <rect x="150" y="236" width="128" height="9" rx="4" fill="#52525b"/>
            </svg>''',
            "row": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a seated cable row with a neutral spine">
              <rect x="70" y="222" width="220" height="10" rx="5" fill="#52525b"/><circle class="skin" cx="130" cy="84" r="20"/>
              <line class="body" x1="146" y1="103" x2="160" y2="170"/><line class="limb" x1="160" y1="170" x2="130" y2="222"/><line class="limb" x1="160" y1="170" x2="190" y2="222"/>
              <g class="row-handle"><line class="limb" x1="151" y1="116" x2="205" y2="152"/><line class="limb" x1="169" y1="116" x2="205" y2="152"/><line class="barbell" x1="204" y1="145" x2="236" y2="145"/></g>
              <line class="barbell" x1="236" y1="145" x2="350" y2="145"/><rect x="350" y="122" width="8" height="52" fill="#52525b"/>
            </svg>''',
            "raise": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a dumbbell lateral raise">
              <circle class="skin" cx="215" cy="50" r="20"/><line class="body" x1="215" y1="75" x2="215" y2="164"/>
              <g class="raise-arms"><line class="limb" x1="202" y1="88" x2="153" y2="126"/><line class="limb" x1="228" y1="88" x2="277" y2="126"/><circle class="plate" cx="147" cy="131" r="10"/><circle class="plate" cx="283" cy="131" r="10"/></g>
              <line class="limb" x1="215" y1="164" x2="184" y2="230"/><line class="limb" x1="215" y1="164" x2="246" y2="230"/><line class="limb" x1="170" y1="230" x2="198" y2="230"/><line class="limb" x1="232" y1="230" x2="260" y2="230"/>
            </svg>''',
            "lunge": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a controlled walking lunge">
              <circle class="skin" cx="190" cy="52" r="20"/><line class="body" x1="190" y1="76" x2="190" y2="150"/>
              <g class="lunge-body"><line class="limb" x1="190" y1="148" x2="145" y2="190"/><line class="limb" x1="145" y1="190" x2="105" y2="228"/><line class="limb" x1="190" y1="148" x2="245" y2="190"/><line class="limb" x1="245" y1="190" x2="315" y2="228"/><line class="limb" x1="90" y1="230" x2="120" y2="230"/><line class="limb" x1="300" y1="230" x2="330" y2="230"/></g>
              <line class="limb" x1="177" y1="86" x2="135" y2="130"/><line class="limb" x1="203" y1="86" x2="245" y2="130"/>
            </svg>''',
            "climber": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing controlled mountain climbers">
              <circle class="skin" cx="94" cy="92" r="18"/><line class="body" x1="112" y1="103" x2="250" y2="145"/>
              <line class="limb" x1="125" y1="108" x2="92" y2="185"/><line class="limb" x1="92" y1="185" x2="72" y2="222"/><line class="limb" x1="146" y1="115" x2="112" y2="185"/><line class="limb" x1="112" y1="185" x2="93" y2="222"/>
              <g class="climber-knee"><line class="limb" x1="250" y1="145" x2="185" y2="165"/><line class="limb" x1="185" y1="165" x2="150" y2="222"/></g>
              <line class="limb" x1="250" y1="145" x2="320" y2="190"/><line class="limb" x1="320" y1="190" x2="352" y2="222"/>
            </svg>''',
            "pushdown": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a cable triceps pushdown">
              <line class="barbell" x1="215" y1="28" x2="215" y2="70"/><circle class="skin" cx="215" cy="67" r="20"/><line class="body" x1="215" y1="91" x2="215" y2="174"/>
              <line class="limb" x1="202" y1="99" x2="186" y2="137"/><g class="pushdown-forearms"><line class="limb" x1="186" y1="137" x2="186" y2="185"/></g><line class="limb" x1="228" y1="99" x2="244" y2="137"/><g class="pushdown-forearms"><line class="limb" x1="244" y1="137" x2="244" y2="185"/></g>
              <line class="barbell" x1="174" y1="185" x2="256" y2="185"/><line class="limb" x1="215" y1="174" x2="185" y2="232"/><line class="limb" x1="215" y1="174" x2="245" y2="232"/><line class="limb" x1="170" y1="232" x2="198" y2="232"/><line class="limb" x1="232" y1="232" x2="260" y2="232"/>
            </svg>''',
            "curl": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing controlled dumbbell biceps curls">
              <circle class="skin" cx="215" cy="50" r="20"/><line class="body" x1="215" y1="75" x2="215" y2="166"/>
              <line class="limb" x1="202" y1="91" x2="170" y2="145"/><g class="curl-forearms"><line class="limb" x1="170" y1="145" x2="183" y2="100"/><circle class="plate" cx="184" cy="94" r="10"/></g>
              <line class="limb" x1="228" y1="91" x2="260" y2="145"/><g class="curl-forearms"><line class="limb" x1="260" y1="145" x2="247" y2="100"/><circle class="plate" cx="246" cy="94" r="10"/></g>
              <line class="limb" x1="215" y1="166" x2="184" y2="230"/><line class="limb" x1="215" y1="166" x2="246" y2="230"/><line class="limb" x1="170" y1="230" x2="198" y2="230"/><line class="limb" x1="232" y1="230" x2="260" y2="230"/>
            </svg>''',
            "stretch": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a half-kneeling hip flexor stretch">
              <circle class="skin" cx="215" cy="58" r="20"/><line class="body" x1="215" y1="82" x2="215" y2="152"/>
              <line class="limb" x1="202" y1="94" x2="172" y2="138"/><line class="limb" x1="228" y1="94" x2="258" y2="138"/><line class="limb" x1="215" y1="152" x2="165" y2="186"/><line class="limb" x1="165" y1="186" x2="117" y2="222"/><line class="limb" x1="215" y1="152" x2="265" y2="185"/><line class="limb" x1="265" y1="185" x2="315" y2="222"/><line class="limb" x1="100" y1="224" x2="130" y2="224"/><line class="limb" x1="300" y1="224" x2="330" y2="224"/>
            </svg>''',
            "bridge": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a controlled glute bridge">
              <circle class="skin" cx="91" cy="161" r="19"/><line class="body" x1="110" y1="164" x2="222" y2="137"/><g class="bridge-hip"><circle class="skin" cx="222" cy="137" r="12"/><line class="limb" x1="222" y1="145" x2="280" y2="186"/><line class="limb" x1="280" y1="186" x2="315" y2="222"/></g>
              <line class="limb" x1="222" y1="137" x2="170" y2="196"/><line class="limb" x1="170" y1="196" x2="145" y2="222"/><line class="limb" x1="132" y1="224" x2="160" y2="224"/><line class="limb" x1="302" y1="224" x2="330" y2="224"/>
            </svg>''',
            "swing": '''<svg viewBox="0 0 430 270" role="img" aria-label="Male athlete performing a controlled kettlebell swing">
              <circle class="skin" cx="120" cy="58" r="20"/><g class="swing-body"><line class="body" x1="137" y1="78" x2="205" y2="143"/><circle class="skin" cx="205" cy="143" r="12"/>
              <line class="limb" x1="205" y1="143" x2="178" y2="192"/><line class="limb" x1="178" y1="192" x2="155" y2="230"/><line class="limb" x1="205" y1="143" x2="245" y2="192"/><line class="limb" x1="245" y1="192" x2="270" y2="230"/>
              <line class="limb" x1="150" y1="96" x2="185" y2="145"/><line class="limb" x1="160" y1="90" x2="185" y2="145"/></g>
              <g class="swing-kb"><circle class="plate" cx="185" cy="176" r="18"/><path class="barbell" d="M174 164 Q185 145 196 164"/></g>
              <line class="limb" x1="140" y1="230" x2="170" y2="230"/><line class="limb" x1="255" y1="230" x2="285" y2="230"/>
            </svg>''',
        }
        scene_svg = scenes[motion]
        return f"""
        <style>
          .mfitness-scene-demo {{ border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px; background: linear-gradient(135deg, #fff7ed, #ffffff); overflow: hidden; }}
          .mfitness-scene-demo h3 {{ margin: 0 0 4px; color: #171717; }} .mfitness-scene-demo p {{ margin: 0 0 12px; color: #525252; }}
          .mfitness-scene-stage {{ position: relative; height: 330px; border-radius: 14px; background: #f4f4f5; display: flex; justify-content: center; align-items: center; overflow: hidden; }}
          .mfitness-scene-stage::after {{ content: ''; position: absolute; left: 12%; right: 12%; bottom: 30px; height: 3px; background: #fb923c; border-radius: 99px; box-shadow: 0 0 0 5px #fed7aa; }}
          .mfitness-scene-demo svg {{ width: 430px; height: 270px; z-index: 1; overflow: visible; }} .body {{ stroke: #2563eb; stroke-width: 18; stroke-linecap: round; fill: none; }} .limb {{ stroke: #202124; stroke-width: 9; stroke-linecap: round; fill: none; }} .skin {{ fill: #c9855d; stroke: #202124; stroke-width: 4; }} .barbell {{ stroke: #f97316; stroke-width: 6; stroke-linecap: round; fill: none; }} .plate {{ fill: #202124; stroke: #f97316; stroke-width: 4; }}
          .motion-label {{ position: absolute; top: 14px; right: 14px; z-index: 2; padding: 5px 9px; border-radius: 999px; background: #171717; color: white; font-size: 12px; }}
          .mfitness-scene-demo-playing .bench-bar {{ animation: benchPress 3.8s ease-in-out infinite; }} .mfitness-scene-demo-playing .pull-handle {{ animation: pulldown 3.8s ease-in-out infinite; }} .mfitness-scene-demo-playing .row-handle {{ animation: cableRow 3.8s ease-in-out infinite; }} .mfitness-scene-demo-playing .raise-arms {{ animation: lateralRaise 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 215px 90px; }} .mfitness-scene-demo-playing .lunge-body {{ animation: lunge 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 190px 148px; }} .mfitness-scene-demo-playing .climber-knee {{ animation: climb 2.6s ease-in-out infinite; transform-box: view-box; transform-origin: 250px 145px; }} .mfitness-scene-demo-playing .pushdown-forearms {{ animation: pushdown 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 215px 137px; }} .mfitness-scene-demo-playing .curl-forearms {{ animation: curl 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 215px 145px; }} .mfitness-scene-demo-playing .bridge-hip {{ animation: bridge 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 222px 137px; }} .mfitness-scene-demo-playing .swing-kb {{ animation: swing 3.8s ease-in-out infinite; transform-box: view-box; transform-origin: 185px 176px; }}
          .mfitness-scene-demo-paused * {{ animation: none !important; }}
          @keyframes benchPress {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(30px); }} }} @keyframes pulldown {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(38px); }} }} @keyframes cableRow {{ 0%,100% {{ transform: translateX(0); }} 50% {{ transform: translateX(-38px); }} }} @keyframes lateralRaise {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-18deg); }} }} @keyframes lunge {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(17px); }} }} @keyframes climb {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-35deg); }} }} @keyframes pushdown {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(42deg); }} }} @keyframes curl {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-55deg); }} }} @keyframes bridge {{ 0%,100% {{ transform: translateY(17px); }} 50% {{ transform: translateY(-9px); }} }} @keyframes swing {{ 0%,100% {{ transform: translate(0, 20px); }} 50% {{ transform: translate(48px, -58px); }} }}
        </style>
        <div class="mfitness-scene-demo {animation_class}"><h3>{title} · human movement preview</h3><p>{safe_cue}</p><div class="mfitness-scene-stage"><span class="motion-label">{'▶ Playing' if playing else '❚❚ Paused'}</span>{scene_svg}</div></div>
        """
    return f"""
    <style>
      .mfitness-demo {{
        border: 1px solid #e5e7eb; border-radius: 18px; padding: 18px;
        background: linear-gradient(135deg, #fff7ed, #ffffff); overflow: hidden;
      }}
      .mfitness-demo h3 {{ margin: 0 0 4px; color: #171717; }}
      .mfitness-demo p {{ margin: 0 0 12px; color: #525252; }}
      .mfitness-demo-stage {{ position: relative; height: 330px; border-radius: 14px;
        background: #f4f4f5; display: flex; justify-content: center; align-items: center;
        overflow: hidden; }}
      .mfitness-demo-stage::after {{ content: ''; position: absolute; left: 12%; right: 12%; bottom: 18px;
        height: 3px; background: #fb923c; border-radius: 99px; box-shadow: 0 0 0 5px #fed7aa; }}
      .mfitness-demo svg {{ width: 300px; height: 310px; z-index: 1; overflow: visible; }}
      .mfitness-demo svg * {{ transform-box: fill-box; transform-origin: center; }}
      .mfitness-demo-playing .joint {{ animation-duration: 2.8s; animation-timing-function: ease-in-out; animation-iteration-count: infinite; }}
      .mfitness-demo-paused .joint {{ animation: none !important; }}
      .joint {{ stroke: #202124; stroke-width: 9; stroke-linecap: round; fill: none; }}
      .skin {{ fill: #c9855d; stroke: #202124; stroke-width: 4; }}
      .shirt {{ stroke: #2563eb; stroke-width: 18; stroke-linecap: round; }}
      .shorts {{ stroke: #111827; stroke-width: 15; stroke-linecap: round; }}
      .equipment {{ stroke: #f97316; stroke-width: 6; stroke-linecap: round; }}
      @keyframes hipMotion {{ 0%,100% {{ transform: translateY(0) rotate(0deg); }} 50% {{ transform: translateY(38px) rotate(10deg); }} }}
      @keyframes kneeLeft {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(38deg); }} }}
      @keyframes kneeRight {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-38deg); }} }}
      @keyframes elbowLeft {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-42deg); }} }}
      @keyframes elbowRight {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(42deg); }} }}
      @keyframes barMotion {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-42px); }} }}
      .mfitness-demo-playing.motion-squat .hip, .mfitness-demo-playing.motion-lunge .hip, .mfitness-demo-playing.motion-bridge .hip {{ animation-name: hipMotion; }}
      .mfitness-demo-playing.motion-squat .knee-left, .mfitness-demo-playing.motion-lunge .knee-left {{ animation-name: kneeLeft; }}
      .mfitness-demo-playing.motion-squat .knee-right, .mfitness-demo-playing.motion-lunge .knee-right {{ animation-name: kneeRight; }}
      .mfitness-demo-playing.motion-hinge .hip, .mfitness-demo-playing.motion-swing .hip {{ animation-name: hingeMotion; }}
      .motion-pull .elbow-left, .motion-pull .elbow-right, .motion-row .elbow-left, .motion-row .elbow-right {{ animation-name: pullMotion; }}
      .mfitness-demo-playing.motion-press .bar {{ animation-name: barMotion; }}
      .mfitness-demo-playing.motion-raise .elbow-left, .mfitness-demo-playing.motion-raise .elbow-right {{ animation-name: raiseMotion; }}
      .mfitness-demo-playing.motion-curl .elbow-left, .mfitness-demo-playing.motion-curl .elbow-right {{ animation-name: curlMotion; }}
      .mfitness-demo-playing.motion-pushdown .elbow-left, .mfitness-demo-playing.motion-pushdown .elbow-right {{ animation-name: pushdownMotion; }}
      @keyframes hingeMotion {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(24deg) translateY(16px); }} }}
      @keyframes pullMotion {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-32deg); }} }}
      @keyframes raiseMotion {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-65deg); }} }}
      @keyframes curlMotion {{ 0%,100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(-78deg); }} }}
      @keyframes pushdownMotion {{ 0%,100% {{ transform: rotate(-45deg); }} 50% {{ transform: rotate(15deg); }} }}
      .mfitness-demo .motion-label {{ position: absolute; top: 14px; right: 14px; z-index: 2;
        padding: 5px 9px; border-radius: 999px; background: #171717; color: white; font-size: 12px; }}
    </style>
    <div class="mfitness-demo motion-{motion} {animation_class}">
      <h3>{title} · motion preview</h3>
      <p>{safe_cue}</p>
      <div class="mfitness-demo-stage">
        <span class="motion-label">{'▶ Playing' if playing else '❚❚ Paused'}</span>
        <svg viewBox="0 0 300 320" role="img" aria-label="Joint-based animated posture preview for {title}">
          <circle class="skin" cx="150" cy="45" r="20"/>
          <line class="shirt" x1="150" y1="70" x2="150" y2="155"/>
          <line class="shorts" x1="150" y1="150" x2="150" y2="178"/>
          <line class="joint elbow-left" x1="140" y1="82" x2="92" y2="135"/>
          <line class="joint elbow-right" x1="160" y1="82" x2="208" y2="135"/>
          <circle class="skin" cx="92" cy="135" r="8"/><circle class="skin" cx="208" cy="135" r="8"/>
          <g class="joint hip"><line class="joint knee-left" x1="140" y1="175" x2="112" y2="235"/><line class="joint knee-right" x1="160" y1="175" x2="188" y2="235"/></g>
          <line class="joint" x1="112" y1="235" x2="105" y2="295"/><line class="joint" x1="188" y1="235" x2="195" y2="295"/>
          <line class="joint" x1="95" y1="297" x2="120" y2="297"/><line class="joint" x1="180" y1="297" x2="205" y2="297"/>
          <line class="equipment bar" x1="75" y1="72" x2="225" y2="72"/><circle class="equipment" cx="66" cy="72" r="14"/><circle class="equipment" cx="234" cy="72" r="14"/>
        </svg>
      </div>
    </div>
    """


def filter_exercises(search: str, muscle: str, equipment: str, training_type: str):
    search = (search or "").strip().lower()
    filters = {
        "Muscle group": muscle,
        "Equipment": equipment,
        "Training type": training_type,
    }
    rows = []
    for row in EXERCISES:
        if search and search not in row[0].lower():
            continue
        if muscle != "All" and row[1] != muscle:
            continue
        if equipment != "All" and row[2] != equipment:
            continue
        if training_type != "All" and row[3] != training_type:
            continue
        rows.append(row)
    return rows


with gr.Blocks(title="M-fitness - Gym and Nutrition Assistant") as demo:
    with gr.Tab("M-fitness Assistant"):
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
        gr.Markdown("## Exercise Library\nBrowse movements by muscle group, equipment, and training goal.")
        gr.Markdown("### Animated posture demo\nSelect an exercise to see a moving male-athlete form reference. Use the play switch to pause the motion while you study alignment.")
        with gr.Row():
            demo_exercise = gr.Dropdown(
                list(EXERCISE_DEMO_IMAGES),
                value="Barbell Squat",
                label="Exercise demo",
            )
            demo_playing = gr.Checkbox(value=True, label="Play motion")
        demo_preview = gr.HTML(value=exercise_demo_html("Barbell Squat", True))
        demo_exercise.change(exercise_demo_html, [demo_exercise, demo_playing], demo_preview)
        demo_playing.change(exercise_demo_html, [demo_exercise, demo_playing], demo_preview)
        gr.Markdown("### Proper posture references\nUse these male athlete form references to understand the starting position and alignment before you train.")
        posture_gallery = gr.Gallery(
            value=EXERCISE_POSTURE_CARDS,
            columns=4,
            height=360,
            object_fit="contain",
            show_label=False,
        )
        with gr.Row():
            search = gr.Textbox(label="Search exercises", placeholder="e.g. squat, press, plank")
            muscle = gr.Dropdown(["All", "Legs", "Chest", "Back", "Shoulders", "Arms", "Core", "Glutes", "Hamstrings", "Mobility", "Full Body"], value="All", label="Muscle group")
        with gr.Row():
            equipment = gr.Dropdown(["All", "Barbell", "Dumbbells", "Cable Machine", "Bodyweight", "Kettlebell"], value="All", label="Equipment")
            training_type = gr.Dropdown(["All", "Strength", "Hypertrophy", "Cardio", "Core", "Mobility", "Power"], value="All", label="Training type")
            search_button = gr.Button("Find exercises", variant="primary")
        exercise_table = gr.Dataframe(
            headers=["Exercise", "Muscle group", "Equipment", "Training type", "Level"],
            value=EXERCISES,
            datatype=["str", "str", "str", "str", "str"],
            interactive=False,
            wrap=True,
        )
        search_button.click(filter_exercises, [search, muscle, equipment, training_type], exercise_table)
        for control in (search, muscle, equipment, training_type):
            control.change(filter_exercises, [search, muscle, equipment, training_type], exercise_table)

chatbot_ui.saved_conversations.secret = os.environ.get("GRADIO_SECRET")
chatbot_ui.saved_conversations.storage_key = os.environ.get("GRADIO_STORAGE_KEY")

if __name__ == "__main__":
    gradio_temp = os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()
    allowed_paths = [gradio_temp, ASSETS_DIR]
    demo.launch(
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=allowed_paths,
        favicon_path=MFITNESS_ICON_PATH if os.path.isfile(MFITNESS_ICON_PATH) else None,
    )
