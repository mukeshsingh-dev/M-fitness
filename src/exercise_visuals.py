"""Photorealistic studio exercise animations and muscle-effect renderer for M-fitness.

Combines consistent male-athlete studio photography (start ↔ peak motion pairs
for all 15 exercises) with an anatomical Front & Back muscle activation heatmap,
muscle-impact percentages, plain-English training effects, and form checkpoints.
"""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from exercise_catalog_extra import EXTRA_EXERCISES, EXTRA_EXERCISE_METADATA
from muscle_map import muscle_map_data_uri

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
EXERCISES_ASSETS_DIR = ASSETS_DIR / "exercises"

# [Exercise, Body Group, Equipment, Training type, Level] — ordered cleanly group-wise (51 total: 7–9 per group)
_CORE_EXERCISES: List[List[str]] = [
    # Legs
    ["Barbell Squat", "Legs", "Barbell", "Strength", "Beginner"],
    ["Romanian Deadlift", "Legs", "Barbell", "Strength", "Intermediate"],
    ["Walking Lunges", "Legs", "Bodyweight", "Strength", "Beginner"],
    ["Glute Bridge", "Legs", "Bodyweight", "Strength", "Beginner"],
    # Abs & Core
    ["Plank", "Abs & Core", "Bodyweight", "Core", "Beginner"],
    ["Mountain Climbers", "Abs & Core", "Bodyweight", "Cardio", "Beginner"],
    # Chest
    ["Dumbbell Bench Press", "Chest", "Dumbbells", "Strength", "Beginner"],
    # Back
    ["Lat Pulldown", "Back", "Cable Machine", "Strength", "Beginner"],
    ["Seated Cable Row", "Back", "Cable Machine", "Strength", "Beginner"],
    # Shoulders
    ["Barbell Overhead Press", "Shoulders", "Barbell", "Strength", "Intermediate"],
    ["Dumbbell Lateral Raise", "Shoulders", "Dumbbells", "Hypertrophy", "Beginner"],
    # Arms
    ["Dumbbell Biceps Curl", "Arms", "Dumbbells", "Hypertrophy", "Beginner"],
    ["Cable Triceps Pushdown", "Arms", "Cable Machine", "Hypertrophy", "Beginner"],
    # Full Body & Mobility
    ["Kettlebell Swing", "Full Body & Mobility", "Kettlebell", "Power", "Intermediate"],
    ["Hip Flexor Stretch", "Full Body & Mobility", "Bodyweight", "Mobility", "Beginner"],
]

EXERCISE_GROUP_ORDER: List[str] = [
    "Legs",
    "Abs & Core",
    "Chest",
    "Back",
    "Shoulders",
    "Arms",
    "Full Body & Mobility",
]

# Merge core 15 + extended 36 in strict group order (9 Legs + 7 each for remaining 6 groups = 51)
EXERCISES: List[List[str]] = [
    row
    for grp in EXERCISE_GROUP_ORDER
    for row in (_CORE_EXERCISES + EXTRA_EXERCISES)
    if row[1] == grp
]

EXERCISE_GROUPS: Dict[str, List[str]] = {
    group: [row[0] for row in EXERCISES if row[1] == group]
    for group in EXERCISE_GROUP_ORDER
}

# Photorealistic thumbnail filename for every exercise
EXERCISE_THUMBNAILS: Dict[str, str] = {
    "Barbell Squat": "barbell-squat.png",
    "Romanian Deadlift": "romanian-deadlift.png",
    "Walking Lunges": "walking-lunges-frame-2.jpg",
    "Glute Bridge": "glute-bridge-frame-2.jpg",
    "Plank": "plank-frame-2.jpg",
    "Mountain Climbers": "mountain-climbers-frame-2.jpg",
    "Dumbbell Bench Press": "dumbbell-press.png",
    "Lat Pulldown": "lat-pulldown.png",
    "Seated Cable Row": "seated-cable-row-frame-2.jpg",
    "Barbell Overhead Press": "overhead-press-frame-2.jpg",
    "Dumbbell Lateral Raise": "lateral-raise-frame-2.jpg",
    "Dumbbell Biceps Curl": "biceps-curl-frame-2.jpg",
    "Cable Triceps Pushdown": "triceps-pushdown-frame-2.jpg",
    "Kettlebell Swing": "kettlebell-swing-frame-2.jpg",
    "Hip Flexor Stretch": "hip-flexor-stretch-frame-2.jpg",
    **{
        name: f"{meta['slug']}.jpg"
        for name, meta in EXTRA_EXERCISE_METADATA.items()
    },
}

# Gallery cards with matching exercise names (clicking any card loads its animated preview)
EXERCISE_POSTURE_GALLERY_ITEMS: List[Tuple[str, str, str]] = [
    (row[0], EXERCISE_THUMBNAILS[row[0]], f"{row[1]} · {row[0]}")
    for row in EXERCISES
]

EXERCISE_POSTURE_CARDS: List[Tuple[str, str]] = [
    (str(EXERCISES_ASSETS_DIR / fname), caption)
    for _, fname, caption in EXERCISE_POSTURE_GALLERY_ITEMS
]


def get_exercises_for_group(group: str) -> List[str]:
    """Return exercise names belonging to a body group (or all exercises)."""
    if not group or group == "All Groups":
        return [row[0] for row in EXERCISES]
    return list(EXERCISE_GROUPS.get(group, []))


def get_gallery_items_for_group(group: str) -> List[Tuple[str, str, str]]:
    """Return (exercise_name, filename, caption) entries for the selected body group."""
    names = set(get_exercises_for_group(group))
    return [item for item in EXERCISE_POSTURE_GALLERY_ITEMS if item[0] in names]


def get_gallery_cards_for_group(group: str) -> List[Tuple[str, str]]:
    """Return (filepath, caption) cards for Gradio Gallery filtered by body group."""
    return [
        (str(EXERCISES_ASSETS_DIR / fname), caption)
        for _, fname, caption in get_gallery_items_for_group(group)
    ]


def render_group_summary_html(selected_group: str) -> str:
    """Render a clean group-wise overview strip showing muscle groups and exercise counts."""
    cards = []
    icons = {
        "Legs": "🦵",
        "Abs & Core": "🔥",
        "Chest": "💪",
        "Back": "🔙",
        "Shoulders": "🏋️",
        "Arms": "💪",
        "Full Body & Mobility": "⚡",
    }
    groups_to_show = EXERCISE_GROUP_ORDER if selected_group == "All Groups" else [selected_group]
    for grp in groups_to_show:
        ex_list = EXERCISE_GROUPS.get(grp, [])
        pills = "".join(
            f'<span style="display:inline-block;padding:3px 8px;margin:2px 4px 2px 0;border-radius:999px;'
            f'background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;font-size:12px;font-weight:600;">{escape(e)}</span>'
            for e in ex_list
        )
        cards.append(
            f"""
            <div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:12px;padding:10px 12px;">
              <div style="font-size:13px;font-weight:700;color:#111827;margin-bottom:6px;">
                {icons.get(grp, '🏋️')} {escape(grp)}
                <span style="font-size:11px;font-weight:600;color:#6b7280;">({len(ex_list)})</span>
              </div>
              <div>{pills}</div>
            </div>
            """
        )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;'
        'font-family:system-ui,-apple-system,sans-serif;">'
        + "".join(cards)
        + "</div>"
    )

EXERCISE_METADATA: Dict[str, Dict[str, object]] = {
    "Barbell Squat": {
        "slug": "barbell-squat",
        "mode": "gif",
        "width": 600,
        "height": 744,
        "cycle_sec": 3.8,
        "phase_labels": ("Standing Setup", "Bottom Parallel Depth"),
        "cue": "Squat down under control; knees track over toes and spine stays neutral.",
        "tempo": "3-1-1 Controlled Tempo",
        "muscles": "Quads · Glutes · Core",
        "primary_regions": ["quads", "glutes"],
        "secondary_regions": ["hamstrings", "lower_back"],
        "stabilizer_regions": ["abs", "calves"],
        "muscle_bars": [
            ("Quadriceps (Front Thighs)", 95, "primary"),
            ("Glutes (Gluteus Maximus)", 88, "primary"),
            ("Hamstrings & Lower Back", 65, "secondary"),
            ("Core & Calves", 42, "stabilizer"),
        ],
        "effect": (
            "Builds foundational lower-body strength, leg muscle mass, and explosive hip drive. "
            "Heavy axial loading also strengthens your core bracing, spinal erectors, and overall athletic stability."
        ),
        "checkpoints": [
            ("Setup", "Bar resting on upper traps, feet shoulder-width, toes slightly turned out."),
            ("Movement", "Break at hips and knees together until thighs reach at least parallel."),
            ("Avoid", "Heels lifting off the floor, knees caving inward, or rounding the lower back."),
        ],
    },
    "Dumbbell Bench Press": {
        "slug": "dumbbell-bench-press",
        "mode": "photo_pair",
        "width": 640,
        "height": 700,
        "cycle_sec": 3.6,
        "phase_labels": ("Top Lockout", "Lowered Stretch"),
        "cue": "Lower dumbbells to outer chest with wrists stacked, then press smoothly to lockout.",
        "tempo": "3-1-1 Controlled Tempo",
        "muscles": "Mid & Upper Chest · Front Delts · Triceps",
        "primary_regions": ["mid_chest", "upper_chest"],
        "secondary_regions": ["front_delts", "triceps"],
        "stabilizer_regions": ["abs", "forearms"],
        "muscle_bars": [
            ("Mid & Upper Chest (Pectoralis Major)", 94, "primary"),
            ("Front Shoulders (Anterior Delts)", 72, "secondary"),
            ("Triceps Brachii", 66, "secondary"),
            ("Core & Shoulder Stabilizers", 38, "stabilizer"),
        ],
        "effect": (
            "Directly targets your mid and upper chest (pectoralis major) to build chest thickness and horizontal pushing strength. "
            "Pressing independent dumbbells allows a deeper chest stretch than a barbell, improves shoulder stability, and corrects left-to-right strength imbalances."
        ),
        "checkpoints": [
            ("Setup", "Lie flat on bench, shoulder blades retracted, feet planted firmly on the floor."),
            ("Movement", "Lower dumbbells with ~45° elbow angle until just outside chest, then press up."),
            ("Avoid", "Flaring elbows to 90°, bouncing off the chest, or lifting feet off the floor."),
        ],
    },
    "Romanian Deadlift": {
        "slug": "romanian-deadlift",
        "mode": "photo_pair",
        "width": 640,
        "height": 960,
        "cycle_sec": 3.8,
        "phase_labels": ("Standing Lockout", "Mid-Shin Hip Hinge"),
        "cue": "Push hips straight back with soft knees; keep the barbell close and spine neutral.",
        "tempo": "3-1-1 Hip Hinge",
        "muscles": "Hamstrings · Glutes · Erectors",
        "primary_regions": ["hamstrings", "glutes"],
        "secondary_regions": ["lower_back", "forearms"],
        "stabilizer_regions": ["lats", "abs", "traps"],
        "muscle_bars": [
            ("Hamstrings (Loaded Stretch)", 96, "primary"),
            ("Glutes (Hip Extension)", 88, "primary"),
            ("Lower Back & Grip (Erectors / Forearms)", 68, "secondary"),
            ("Lats & Core Bracing", 44, "stabilizer"),
        ],
        "effect": (
            "Heavily develops hamstring hypertrophy, glute power, and posterior-chain durability through a deep loaded hip hinge. "
            "Improves sprint speed, protects knees and hamstrings from injury, and reinforces neutral-spine hip mechanics."
        ),
        "checkpoints": [
            ("Setup", "Feet hip-width, soft 10–15° knee bend, lats engaged keeping bar against thighs."),
            ("Movement", "Hinge hips backward until strong hamstring stretch at mid-shin, then drive hips through."),
            ("Avoid", "Rounding the spine, squatting the weight down, or letting the bar drift forward."),
        ],
    },
    "Lat Pulldown": {
        "slug": "lat-pulldown",
        "mode": "photo_pair",
        "width": 640,
        "height": 960,
        "cycle_sec": 3.6,
        "phase_labels": ("Overhead Stretch", "Upper-Chest Pull"),
        "cue": "Pull the bar to the upper chest with shoulders down; keep torso steady.",
        "tempo": "2-1-2 Controlled Pull",
        "muscles": "Lats · Mid-Back · Biceps",
        "primary_regions": ["lats"],
        "secondary_regions": ["mid_back", "biceps", "rear_delts"],
        "stabilizer_regions": ["forearms", "abs"],
        "muscle_bars": [
            ("Latissimus Dorsi (Back Width)", 95, "primary"),
            ("Mid-Back & Rear Delts", 72, "secondary"),
            ("Biceps Brachii", 66, "secondary"),
            ("Forearms & Core", 40, "stabilizer"),
        ],
        "effect": (
            "Builds upper-back width (V-taper) and vertical pulling strength by maximally stretching and contracting the lats. "
            "Carries over directly to pull-up strength and healthier overhead shoulder posture."
        ),
        "checkpoints": [
            ("Setup", "Secure thighs under pad, grip slightly wider than shoulders, chest proud."),
            ("Movement", "Drive elbows down and back until bar nears upper chest, squeeze lats, then extend."),
            ("Avoid", "Swinging torso backward for momentum or shrugging shoulders toward ears."),
        ],
    },
    "Seated Cable Row": {
        "slug": "seated-cable-row",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.6,
        "phase_labels": ("Extended Reach", "Rib-Level Squeeze"),
        "cue": "Keep chest tall, pull handle toward lower ribs, and squeeze shoulder blades together.",
        "tempo": "2-1-2 Controlled Row",
        "muscles": "Mid-Back · Lats · Rear Delts",
        "primary_regions": ["mid_back", "lats"],
        "secondary_regions": ["rear_delts", "biceps", "traps"],
        "stabilizer_regions": ["lower_back", "forearms"],
        "muscle_bars": [
            ("Mid-Back (Rhomboids & Mid-Traps)", 94, "primary"),
            ("Latissimus Dorsi", 88, "primary"),
            ("Rear Delts & Biceps", 68, "secondary"),
            ("Spinal Erectors & Forearms", 42, "stabilizer"),
        ],
        "effect": (
            "Builds thick upper/mid-back density and horizontal pulling power while counteracting desk slouching. "
            "Strong scapular retraction stabilizes your shoulders during bench presses and overhead lifts."
        ),
        "checkpoints": [
            ("Setup", "Feet braced on footplate, knees softly bent, torso upright and braced."),
            ("Movement", "Pull handle smoothly to lower ribs while driving elbows past your torso."),
            ("Avoid", "Rounding the lower back forward or leaning far back at the finish."),
        ],
    },
    "Dumbbell Lateral Raise": {
        "slug": "lateral-raise",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.4,
        "phase_labels": ("Side Start", "Shoulder-Height Peak"),
        "cue": "Raise both arms smoothly to shoulder height with soft elbows and zero shrug.",
        "tempo": "2-1-2 Isolation Tempo",
        "muscles": "Side Delts · Upper Traps",
        "primary_regions": ["side_delts"],
        "secondary_regions": ["front_delts", "traps"],
        "stabilizer_regions": ["forearms", "abs"],
        "muscle_bars": [
            ("Side Shoulders (Lateral Deltoids)", 96, "primary"),
            ("Front Delts & Upper Traps", 60, "secondary"),
            ("Forearms & Core Stability", 35, "stabilizer"),
        ],
        "effect": (
            "Directly isolates the lateral deltoid head to create wider, rounder, better-defined shoulders. "
            "Because it minimizes triceps involvement, it cleanly targets shoulder width without heavy joint strain."
        ),
        "checkpoints": [
            ("Setup", "Stand tall, dumbbells at sides, soft 15° elbow bend, shoulders relaxed down."),
            ("Movement", "Lift arms out to the sides in a slight forward plane until parallel to floor."),
            ("Avoid", "Swinging hips for momentum or raising wrists higher than shoulder level."),
        ],
    },
    "Barbell Overhead Press": {
        "slug": "overhead-press",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.6,
        "phase_labels": ("Front Rack", "Overhead Lockout"),
        "cue": "Brace glutes and core, press bar straight overhead with wrists stacked over shoulders.",
        "tempo": "2-1-2 Vertical Press",
        "muscles": "Front & Side Delts · Triceps · Upper Chest",
        "primary_regions": ["front_delts", "side_delts"],
        "secondary_regions": ["triceps", "upper_chest", "traps"],
        "stabilizer_regions": ["abs", "glutes", "lower_back"],
        "muscle_bars": [
            ("Front & Side Deltoids (Shoulders)", 95, "primary"),
            ("Triceps & Upper Chest (Clavicular)", 74, "secondary"),
            ("Upper Traps", 62, "secondary"),
            ("Core & Glute Bracing", 46, "stabilizer"),
        ],
        "effect": (
            "Builds raw vertical pressing strength, full deltoid mass, triceps lockout power, and upper-chest stability. "
            "Standing overhead pressing also trains full-body core rigidity from feet through fingertips."
        ),
        "checkpoints": [
            ("Setup", "Bar at front collarbone rack, elbows slightly ahead of bar, glutes & abs tight."),
            ("Movement", "Press bar vertically overhead, tuck chin slightly as bar passes, lock out above mid-foot."),
            ("Avoid", "Excessive lower-back arching or pressing the bar forward away from your midline."),
        ],
    },
    "Walking Lunges": {
        "slug": "walking-lunges",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.6,
        "phase_labels": ("Split Stance", "Deep 90/90 Lunge"),
        "cue": "Lower straight down under control until both knees form ~90°, keeping torso tall.",
        "tempo": "2-1-1 Split Stance",
        "muscles": "Quads · Glutes · Hamstrings",
        "primary_regions": ["quads", "glutes"],
        "secondary_regions": ["hamstrings", "calves"],
        "stabilizer_regions": ["abs", "hip_flexors"],
        "muscle_bars": [
            ("Quadriceps", 92, "primary"),
            ("Glutes (Maximus & Medius)", 90, "primary"),
            ("Hamstrings & Calves", 64, "secondary"),
            ("Core & Hip Stabilizers", 45, "stabilizer"),
        ],
        "effect": (
            "Builds single-leg strength, glute/quad hypertrophy, hip mobility, and athletic balance. "
            "Unilateral training eliminates side-to-side leg strength asymmetries and strengthens knee stability."
        ),
        "checkpoints": [
            ("Setup", "Tall upright posture, balanced split stance with front foot flat and back heel raised."),
            ("Movement", "Drop back knee smoothly toward floor while front shin stays nearly vertical."),
            ("Avoid", "Front knee collapsing inward, slamming back knee down, or leaning far forward."),
        ],
    },
    "Plank": {
        "slug": "plank",
        "mode": "photo_pair",
        "width": 640,
        "height": 480,
        "cycle_sec": 3.2,
        "phase_labels": ("Forearm Plank Hold", "Single-Leg Stability Drive"),
        "cue": "Keep ears, shoulders, hips, and heels aligned while bracing your abs and controlling the leg lift.",
        "tempo": "Dynamic Core Stability",
        "muscles": "Deep Core (Abs) · Obliques · Glutes",
        "primary_regions": ["abs", "obliques"],
        "secondary_regions": ["glutes", "front_delts"],
        "stabilizer_regions": ["quads", "lower_back"],
        "muscle_bars": [
            ("Rectus & Transverse Abdominis (Core)", 95, "primary"),
            ("Obliques (Anti-Rotation)", 84, "primary"),
            ("Glutes & Front Shoulders", 66, "secondary"),
            ("Quads & Spinal Stabilizers", 44, "stabilizer"),
        ],
        "effect": (
            "Strengthens your deep core (transverse abdominis, rectus abdominis, and obliques) to resist spinal arching and hip twisting. "
            "Directly protects your lower back, improves posture, and builds rock-solid core bracing for heavy squats, presses, and deadlifts."
        ),
        "checkpoints": [
            ("Setup", "Elbows directly beneath shoulders, forearms parallel on mat, toes tucked."),
            ("Movement", "Brace abs hard, squeeze glutes, and lift one straight leg smoothly without rotating hips."),
            ("Avoid", "Letting the lower back sag down, twisting the pelvis, or piking hips high."),
        ],
    },
    "Mountain Climbers": {
        "slug": "mountain-climbers",
        "mode": "photo_pair",
        "width": 640,
        "height": 480,
        "cycle_sec": 1.8,
        "phase_labels": ("Right Knee Drive", "Left Knee Drive"),
        "cue": "Stay stacked over hands in a strong high plank while driving alternating knees forward.",
        "tempo": "Brisk Alternating Cardio Drive",
        "muscles": "Core · Hip Flexors · Shoulders",
        "primary_regions": ["abs", "hip_flexors"],
        "secondary_regions": ["obliques", "quads", "front_delts"],
        "stabilizer_regions": ["triceps", "mid_chest"],
        "muscle_bars": [
            ("Lower Abs & Deep Core", 92, "primary"),
            ("Hip Flexors", 86, "primary"),
            ("Obliques, Quads & Shoulders", 68, "secondary"),
            ("Triceps & Chest Support", 40, "stabilizer"),
        ],
        "effect": (
            "Combines dynamic core endurance with high-intensity cardiovascular conditioning. "
            "Elevates heart rate quickly for calorie burn while strengthening lower-ab compression, hip-flexor drive, and shoulder stability."
        ),
        "checkpoints": [
            ("Setup", "High-plank position with hands stacked directly under shoulders and flat back."),
            ("Movement", "Drive one knee smoothly toward chest, then alternate without bouncing hips."),
            ("Avoid", "Hips bobbing up and down or shifting shoulders far behind the wrists."),
        ],
    },
    "Cable Triceps Pushdown": {
        "slug": "triceps-pushdown",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.4,
        "phase_labels": ("90° Bent Start", "Full Triceps Lockout"),
        "cue": "Pin upper arms firmly to your ribs and extend forearms cleanly to full lockout.",
        "tempo": "2-1-2 Elbow Extension",
        "muscles": "Triceps (Lateral & Medial Heads)",
        "primary_regions": ["triceps"],
        "secondary_regions": ["forearms"],
        "stabilizer_regions": ["abs", "lats"],
        "muscle_bars": [
            ("Triceps Brachii (Back of Arm)", 97, "primary"),
            ("Forearms & Grip", 54, "secondary"),
            ("Core & Lats (Elbow Anchor)", 34, "stabilizer"),
        ],
        "effect": (
            "Keeps constant cable tension across the entire elbow-extension range to target the lateral and medial triceps heads. "
            "Builds arm size and strengthens the final lockout phase of bench presses and overhead presses."
        ),
        "checkpoints": [
            ("Setup", "Stand tall facing cable, slight hip hinge, elbows tucked tightly beside ribs."),
            ("Movement", "Pivot strictly at the elbow from ~90° down to straight arms; squeeze triceps."),
            ("Avoid", "Elbows drifting forward/backward or leaning bodyweight over the bar."),
        ],
    },
    "Dumbbell Biceps Curl": {
        "slug": "biceps-curl",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 3.4,
        "phase_labels": ("Extended Bottom", "Contracted Top Squeeze"),
        "cue": "Keep elbows still at your sides and curl smoothly through the full controlled range.",
        "tempo": "2-1-2 Elbow Flexion",
        "muscles": "Biceps · Brachialis · Forearms",
        "primary_regions": ["biceps"],
        "secondary_regions": ["forearms"],
        "stabilizer_regions": ["front_delts", "abs"],
        "muscle_bars": [
            ("Biceps Brachii & Brachialis", 96, "primary"),
            ("Forearms & Wrist Flexors", 65, "secondary"),
            ("Front Delts & Core Posture", 32, "stabilizer"),
        ],
        "effect": (
            "Directly builds biceps peak, arm fullness, and forearm grip strength through full supinated elbow flexion. "
            "Also reinforces elbow stability and pulling assistance for rows and pulldowns."
        ),
        "checkpoints": [
            ("Setup", "Stand tall, chest proud, upper arms resting vertically against torso."),
            ("Movement", "Flex strictly at the elbows to bring dumbbells toward shoulders, then lower slowly."),
            ("Avoid", "Swinging torso backward or letting elbows swing forward to cheat weight up."),
        ],
    },
    "Hip Flexor Stretch": {
        "slug": "hip-flexor-stretch",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 4.2,
        "phase_labels": ("Neutral Half-Kneel", "Forward Hip-Flexor Glide"),
        "cue": "Tuck pelvis gently in half-kneeling stance and glide hips forward without arching.",
        "tempo": "Slow Mobility Pulse",
        "muscles": "Hip Flexors (Psoas) · Quads · Glutes",
        "primary_regions": ["hip_flexors"],
        "secondary_regions": ["quads", "glutes"],
        "stabilizer_regions": ["abs"],
        "muscle_bars": [
            ("Hip Flexors (Iliopsoas & Rectus Femoris)", 95, "primary"),
            ("Front Thighs (Quads) & Active Glute Tuck", 64, "secondary"),
            ("Core Pelvic Control", 40, "stabilizer"),
        ],
        "effect": (
            "Releases tight front-of-hip muscles caused by prolonged sitting, reduces anterior pelvic tilt, and eases lower-back tightness. "
            "Improves hip extension range for deeper squats, longer running strides, and stronger glute activation."
        ),
        "checkpoints": [
            ("Setup", "Half-kneeling on mat: back knee down, front foot planted forward at ~90°."),
            ("Movement", "Squeeze back glute to tuck pelvis, then glide hips slightly forward into stretch."),
            ("Avoid", "Arching the lower back or letting the front heel lift off the floor."),
        ],
    },
    "Glute Bridge": {
        "slug": "glute-bridge",
        "mode": "photo_pair",
        "width": 640,
        "height": 480,
        "cycle_sec": 3.6,
        "phase_labels": ("Floor Setup", "Full Hip-Bridge Squeeze"),
        "cue": "Drive through the heels to lift hips into a straight shoulder-to-knee line.",
        "tempo": "2-2-2 Glute Squeeze",
        "muscles": "Glutes · Hamstrings · Core",
        "primary_regions": ["glutes"],
        "secondary_regions": ["hamstrings", "lower_back"],
        "stabilizer_regions": ["abs", "quads"],
        "muscle_bars": [
            ("Glutes (Gluteus Maximus)", 96, "primary"),
            ("Hamstrings", 72, "secondary"),
            ("Lower Back & Core Bracing", 48, "stabilizer"),
        ],
        "effect": (
            "Isolates and activates the glutes with minimal lower-back stress, building hip-extension power and glute strength. "
            "Ideal for waking up underactive glutes before squats/deadlifts and supporting healthy hip and knee alignment."
        ),
        "checkpoints": [
            ("Setup", "Lie on back, feet flat hip-width apart near glutes, upper back grounded."),
            ("Movement", "Push through heels and squeeze glutes until shoulders, hips, and knees align."),
            ("Avoid", "Hyperextending the lower back at the top or pushing through the toes."),
        ],
    },
    "Kettlebell Swing": {
        "slug": "kettlebell-swing",
        "mode": "photo_pair",
        "width": 640,
        "height": 853,
        "cycle_sec": 2.4,
        "phase_labels": ("Hip-Hinge Hike", "Explosive Hip Lockout"),
        "cue": "Hinge hips back cleanly, then snap them forward to float the kettlebell to chest height.",
        "tempo": "Explosive Hip Hinge",
        "muscles": "Glutes · Hamstrings · Posterior Chain",
        "primary_regions": ["glutes", "hamstrings"],
        "secondary_regions": ["lower_back", "abs", "forearms"],
        "stabilizer_regions": ["lats", "front_delts", "traps"],
        "muscle_bars": [
            ("Glutes (Explosive Hip Snap)", 95, "primary"),
            ("Hamstrings (Posterior Power)", 90, "primary"),
            ("Lower Back, Core & Grip", 70, "secondary"),
            ("Lats & Shoulders (Arc Control)", 44, "stabilizer"),
        ],
        "effect": (
            "Develops explosive hip power, posterior-chain strength, and high-output metabolic conditioning simultaneously. "
            "Teaches crisp hip-hinge timing while strengthening glutes, hamstrings, grip, and spinal resilience."
        ),
        "checkpoints": [
            ("Setup", "Feet slightly wider than shoulders, neutral spine, arms relaxed like ropes."),
            ("Movement", "Hinge hips back as bell passes between thighs, then snap hips upright to shoulder height."),
            ("Avoid", "Squatting the bell up, rounding the spine, or lifting with the shoulders."),
        ],
    },
}

# Merge extended 36 exercises into EXERCISE_METADATA
EXERCISE_METADATA.update(EXTRA_EXERCISE_METADATA)

_ASSET_B64_CACHE: Dict[str, str] = {}


def _read_asset_b64(filename: str) -> Optional[str]:
    if filename in _ASSET_B64_CACHE:
        return _ASSET_B64_CACHE[filename]
    path = EXERCISES_ASSETS_DIR / filename
    if not path.is_file():
        return None
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    _ASSET_B64_CACHE[filename] = data
    return data


def render_exercise_motion_svg(exercise_name: str, playing: bool = True) -> Optional[str]:
    """Build a self-contained SVG that smoothly animates the photorealistic studio athlete."""
    meta = EXERCISE_METADATA.get(exercise_name, EXERCISE_METADATA["Barbell Squat"])
    mode = str(meta["mode"])
    if mode not in ("photo_pair", "studio_motion"):
        return None

    slug = str(meta["slug"])
    w = int(meta["width"])
    h = int(meta["height"])
    dur = float(meta["cycle_sec"])
    phase_start, phase_peak = meta["phase_labels"]  # type: ignore[misc]
    bar_h = 34
    total_h = h + bar_h
    bar_track_w = w - 36

    if mode == "studio_motion":
        img_b64 = _read_asset_b64(f"{slug}.jpg")
        if not img_b64:
            return None
        axis = str(meta.get("motion_axis", "vertical"))
        if axis == "horizontal":
            tx_vals = "0 0; -8 0; 8 0; 0 0"
            arrow_svg = (
                f'<path d="M {w - 72} 28 L {w - 28} 28 M {w - 36} 21 L {w - 28} 28 L {w - 36} 35 '
                f'M {w - 64} 21 L {w - 72} 28 L {w - 64} 35" stroke="#f97316" stroke-width="3" '
                f'fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        elif axis == "diagonal":
            tx_vals = "0 0; 6 -7; 0 0; -5 5; 0 0"
            arrow_svg = (
                f'<path d="M {w - 66} 44 L {w - 32} 20 M {w - 43} 20 L {w - 32} 20 L {w - 34} 31" '
                f'stroke="#f97316" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        else:
            tx_vals = "0 0; 0 -9; 0 0; 0 5; 0 0"
            arrow_svg = (
                f'<path d="M {w - 46} 18 L {w - 46} 50 M {w - 53} 25 L {w - 46} 18 L {w - 39} 25 '
                f'M {w - 53} 43 L {w - 46} 50 L {w - 39} 43" stroke="#f97316" stroke-width="3" '
                f'fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )

        if not playing:
            return (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {total_h}" width="{w}" height="{total_h}" '
                f'role="img" aria-label="Paused studio form reference for {escape(exercise_name)}">'
                f'<rect width="{w}" height="{total_h}" rx="12" fill="#e6e2dc"/>'
                f'<image href="data:image/jpeg;base64,{img_b64}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>'
                f'<rect x="0" y="{h}" width="{w}" height="{bar_h}" fill="#18181b"/>'
                f'<text x="18" y="{h + 22}" font-family="system-ui,-apple-system,sans-serif" font-size="14" font-weight="600" fill="#e4e4e7">'
                f'❚❚ Paused · {escape(str(phase_peak))}</text>'
                f'<rect x="{w - 130}" y="{h + 13}" width="112" height="8" rx="4" fill="#3f3f46"/>'
                f'<rect x="{w - 130}" y="{h + 13}" width="112" height="8" rx="4" fill="#a3e635"/>'
                f"</svg>"
            )

        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {total_h}" width="{w}" height="{total_h}" '
            f'role="img" aria-label="Animated studio movement guide for {escape(exercise_name)}">'
            f'<defs><clipPath id="stageClip"><rect x="0" y="0" width="{w}" height="{h}" rx="10"/></clipPath></defs>'
            f'<rect width="{w}" height="{total_h}" rx="12" fill="#e6e2dc"/>'
            f'<g clip-path="url(#stageClip)">'
            f'  <g>'
            f'    <image href="data:image/jpeg;base64,{img_b64}" x="-12" y="-12" width="{w + 24}" height="{h + 24}" preserveAspectRatio="xMidYMid slice"/>'
            f'    <animateTransform attributeName="transform" type="translate" values="{tx_vals}" dur="{dur:.2f}s" repeatCount="indefinite"/>'
            f'  </g>'
            f'  <rect x="{w - 86}" y="10" width="76" height="48" rx="10" fill="#18181bcc"/>'
            f'  <g>{arrow_svg}<animate attributeName="opacity" values="0.45;1;0.45" dur="{dur:.2f}s" repeatCount="indefinite"/></g>'
            f'</g>'
            f'<rect x="0" y="{h}" width="{w}" height="{bar_h}" fill="#18181b"/>'
            f'<text x="18" y="{h + 21}" font-family="system-ui,-apple-system,sans-serif" font-size="13.5" font-weight="600" fill="#a3e635">'
            f'▶ {escape(str(phase_start))} ↔ {escape(str(phase_peak))}</text>'
            f'<rect x="18" y="{h + 27}" width="{bar_track_w}" height="4" rx="2" fill="#3f3f46"/>'
            f'<rect x="18" y="{h + 27}" width="10" height="4" rx="2" fill="#f97316">'
            f'  <animate attributeName="width" values="10;10;{bar_track_w};{bar_track_w};10" keyTimes="0;0.18;0.48;0.70;1" dur="{dur:.2f}s" repeatCount="indefinite"/>'
            f"</rect>"
            f"</svg>"
        )

    f1_b64 = _read_asset_b64(f"{slug}-frame-1.jpg")
    f2_b64 = _read_asset_b64(f"{slug}-frame-2.jpg")
    if not f1_b64 or not f2_b64:
        return None

    if not playing:
        # Crisp static Peak Contraction frame when paused
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {total_h}" width="{w}" height="{total_h}" '
            f'role="img" aria-label="Paused studio form reference for {escape(exercise_name)}">'
            f'<rect width="{w}" height="{total_h}" rx="12" fill="#e6e2dc"/>'
            f'<image href="data:image/jpeg;base64,{f2_b64}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>'
            f'<rect x="0" y="{h}" width="{w}" height="{bar_h}" fill="#18181b"/>'
            f'<text x="18" y="{h + 22}" font-family="system-ui,-apple-system,sans-serif" font-size="14" font-weight="600" fill="#e4e4e7">'
            f'❚❚ Paused · {escape(str(phase_peak))}</text>'
            f'<rect x="{w - 130}" y="{h + 13}" width="112" height="8" rx="4" fill="#3f3f46"/>'
            f'<rect x="{w - 130}" y="{h + 13}" width="112" height="8" rx="4" fill="#a3e635"/>'
            f"</svg>"
        )

    # Smooth eased cross-transition with brief hold at Start (0..22%) and Peak (46..72%)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {total_h}" width="{w}" height="{total_h}" '
        f'role="img" aria-label="Animated photorealistic studio movement for {escape(exercise_name)}">'
        f'<rect width="{w}" height="{total_h}" rx="12" fill="#e6e2dc"/>'
        f'<image href="data:image/jpeg;base64,{f1_b64}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>'
        f'<image href="data:image/jpeg;base64,{f2_b64}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" opacity="0">'
        f'  <animate attributeName="opacity" values="0;0;1;1;0" keyTimes="0;0.18;0.48;0.70;1" dur="{dur:.2f}s" repeatCount="indefinite"/>'
        f"</image>"
        f'<rect x="0" y="{h}" width="{w}" height="{bar_h}" fill="#18181b"/>'
        f'<text x="18" y="{h + 21}" font-family="system-ui,-apple-system,sans-serif" font-size="13.5" font-weight="600" fill="#a3e635">'
        f'▶ {escape(str(phase_start))} ↔ {escape(str(phase_peak))}</text>'
        f'<rect x="18" y="{h + 27}" width="{bar_track_w}" height="4" rx="2" fill="#3f3f46"/>'
        f'<rect x="18" y="{h + 27}" width="10" height="4" rx="2" fill="#f97316">'
        f'  <animate attributeName="width" values="10;10;{bar_track_w};{bar_track_w};10" keyTimes="0;0.18;0.48;0.70;1" dur="{dur:.2f}s" repeatCount="indefinite"/>'
        f"</rect>"
        f"</svg>"
    )


def _muscle_bars_html(bars: List[Tuple[str, int, str]]) -> str:
    role_style = {
        "primary": ("#ef4444", "#fef2f2", "#b91c1c", "Primary"),
        "secondary": ("#f59e0b", "#fffbeb", "#b45309", "Secondary"),
        "stabilizer": ("#84cc16", "#f7fee7", "#4d7c0f", "Stabilizer"),
    }
    rows = []
    for label, pct, role in bars:
        bar_col, pill_bg, pill_fg, role_label = role_style.get(role, role_style["secondary"])
        rows.append(
            f"""
            <div style="margin-bottom:8px;">
              <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:4px;">
                <span style="font-size:13px; font-weight:600; color:#1f2937;">{escape(label)}</span>
                <span style="font-size:11px; font-weight:700; padding:2px 7px; border-radius:999px;
                             background:{pill_bg}; color:{pill_fg}; border:1px solid {bar_col}44;">
                  {role_label} · {pct}%
                </span>
              </div>
              <div style="height:7px; width:100%; border-radius:999px; background:#e5e7eb; overflow:hidden;">
                <div style="height:100%; width:{pct}%; border-radius:999px; background:{bar_col};"></div>
              </div>
            </div>
            """
        )
    return "".join(rows)


def exercise_demo_html(exercise_name: str, playing: bool = True) -> str:
    """Render photorealistic animated athlete demo + anatomical muscle effect visualization."""
    name = exercise_name if exercise_name in EXERCISE_METADATA else "Barbell Squat"
    meta = EXERCISE_METADATA[name]
    title = escape(name)
    cue = escape(str(meta["cue"]))
    tempo = escape(str(meta["tempo"]))
    muscles = escape(str(meta["muscles"]))
    effect_text = escape(str(meta["effect"]))
    checkpoints = meta["checkpoints"]  # type: ignore[assignment]
    muscle_bars = meta["muscle_bars"]  # type: ignore[assignment]

    status_badge = "▶ Playing" if playing else "❚❚ Paused"
    badge_bg = "#16a34a" if playing else "#52525b"

    # 1. Realistic male-athlete studio motion stage
    if meta["mode"] == "gif":
        if playing:
            gif_b64 = _read_asset_b64("barbell-squat-slow.gif")
            media_src = f"data:image/gif;base64,{gif_b64}" if gif_b64 else ""
            media_alt = "Realistic slow-motion Barbell Squat movement"
            stage_note = "Studio slow-motion athlete · uncheck Play motion to freeze at bottom depth."
        else:
            still_b64 = _read_asset_b64("barbell-squat-bottom.png") or _read_asset_b64("barbell-squat.png")
            media_src = f"data:image/png;base64,{still_b64}" if still_b64 else ""
            media_alt = "Paused Barbell Squat bottom posture"
            stage_note = "Paused at bottom depth · knees track over toes, spine neutral."
        stage_img_html = (
            f'<img src="{media_src}" alt="{media_alt}" '
            'style="max-height:460px; width:100%; object-fit:contain; border-radius:12px; display:block; margin:0 auto;" />'
        )
    else:
        motion_svg = render_exercise_motion_svg(name, playing=playing) or ""
        svg_b64 = base64.b64encode(motion_svg.encode("utf-8")).decode("ascii")
        stage_img_html = (
            f'<img src="data:image/svg+xml;base64,{svg_b64}" '
            f'alt="Photorealistic studio movement preview for {title}" '
            'style="max-height:460px; width:100%; object-fit:contain; border-radius:12px; display:block; margin:0 auto;" />'
        )
        stage_note = (
            "Realistic studio athlete motion · uncheck Play motion to inspect peak position."
            if playing
            else "Paused at peak contraction · check Play motion to resume movement."
        )

    # 2. Front & Back Anatomical Muscle Heatmap SVG
    heatmap_uri = muscle_map_data_uri(
        primary=meta["primary_regions"],       # type: ignore[arg-type]
        secondary=meta["secondary_regions"],   # type: ignore[arg-type]
        stabilizer=meta["stabilizer_regions"], # type: ignore[arg-type]
        playing=playing,
        title=name,
    )

    checkpoints_html = "".join(
        f"""
        <div style="padding:9px 11px; border-radius:10px; background:#ffffff; border:1px solid #e5e7eb;">
          <div style="font-size:11px; font-weight:700; color:#ea580c; text-transform:uppercase; letter-spacing:0.04em;">{escape(label)}</div>
          <div style="font-size:12.5px; color:#262626; line-height:1.45; margin-top:2px;">{escape(text)}</div>
        </div>
        """
        for label, text in checkpoints
    )

    return f"""
    <div style="border:1px solid #e5e7eb; border-radius:18px; padding:18px;
                background:linear-gradient(135deg, #fff7ed 0%, #ffffff 55%, #f8fafc 100%);
                color:#171717; font-family:system-ui, -apple-system, sans-serif;">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px;">
        <div>
          <h3 style="margin:0; font-size:21px; font-weight:700; color:#171717;">{title}</h3>
          <p style="margin:4px 0 0; font-size:14px; color:#525252;">{cue}</p>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
          <span style="padding:5px 10px; border-radius:999px; background:#fef2f2; border:1px solid #fca5a5; color:#b91c1c; font-size:12px; font-weight:700;">🎯 {muscles}</span>
          <span style="padding:5px 10px; border-radius:999px; background:#f4f4f5; border:1px solid #d4d4d8; color:#27272a; font-size:12px; font-weight:600;">{tempo}</span>
          <span style="padding:5px 10px; border-radius:999px; background:{badge_bg}; color:#ffffff; font-size:12px; font-weight:700;">{status_badge}</span>
        </div>
      </div>

      <div style="display:grid; grid-template-columns:minmax(290px, 1.15fr) minmax(300px, 1fr); gap:18px; align-items:start;">
        <!-- Left: Photorealistic Studio Moving Athlete -->
        <div style="background:#e6e2dc; border-radius:14px; padding:12px; border:1px solid #d6d1c9;">
          {stage_img_html}
          <div style="margin-top:8px; font-size:12px; color:#57534e; text-align:center;">{escape(stage_note)}</div>
        </div>

        <!-- Right: Muscle Impact Map & Exercise Effect -->
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:14px; padding:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
              <div style="font-size:14px; font-weight:700; color:#111827;">Muscle Impact &amp; Exercise Effect</div>
              <div style="display:flex; gap:8px; font-size:11px; font-weight:600; color:#4b5563;">
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#ef4444;margin-right:3px;"></span>Primary</span>
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#f59e0b;margin-right:3px;"></span>Secondary</span>
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#84cc16;margin-right:3px;"></span>Stabilizer</span>
              </div>
            </div>
            <img src="{heatmap_uri}" alt="Front and back muscle activation heatmap for {title}"
                 style="width:100%; max-width:340px; height:auto; display:block; margin:0 auto 10px;" />
            {_muscle_bars_html(muscle_bars)}
            <div style="margin-top:10px; padding:10px 12px; border-radius:10px; background:#fff7ed; border-left:4px solid #f97316;">
              <div style="font-size:11.5px; font-weight:700; color:#c2410c; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:3px;">
                Effect of This Exercise
              </div>
              <div style="font-size:13px; color:#27272a; line-height:1.5;">{effect_text}</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Bottom: Crisp 3-Column Form Checkpoints -->
      <div style="margin-top:14px;">
        <div style="font-size:13px; font-weight:700; color:#171717; margin-bottom:8px;">Form checkpoints</div>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px;">
          {checkpoints_html}
        </div>
      </div>
    </div>
    """
