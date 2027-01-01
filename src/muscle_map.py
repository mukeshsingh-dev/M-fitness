"""Anatomical Front & Back Muscle Activation Heatmap SVG generator for M-fitness.

Renders a crisp, medically inspired front-and-back human muscle diagram
highlighting Primary (red), Secondary (amber), and Stabilizer (lime) muscle
groups for any exercise, with subtle pulsing activation when playing.
"""

from __future__ import annotations

import base64
from html import escape
from typing import Dict, Iterable, List

# Colors by activation role
ROLE_COLORS = {
    "primary": "#ef4444",    # Vivid crimson-red (85-100% target)
    "secondary": "#f59e0b",  # Warm amber-orange (55-75% synergist)
    "stabilizer": "#84cc16", # M-fitness lime (30-45% stabilizer)
    "inactive": "#cbd5e1",   # Neutral slate
}

# Anatomical muscle paths on a 360x250 dual-view (Front: cx=92, Back: cx=268) canvas.
# Each entry maps muscle_id -> list of SVG path strings.
FRONT_MUSCLE_PATHS: Dict[str, List[str]] = {
    # Upper Chest (Clavicular Pectoralis)
    "upper_chest": [
        "M 70 60 Q 81 55 91 61 L 91 69 Q 79 68 68 66 Z",
        "M 114 60 Q 103 55 93 61 L 93 69 Q 105 68 116 66 Z",
    ],
    # Mid & Lower Chest (Sternal Pectoralis)
    "mid_chest": [
        "M 68 67 Q 79 69 91 70 L 91 84 Q 77 86 68 78 Z",
        "M 116 67 Q 105 69 93 70 L 93 84 Q 107 86 116 78 Z",
    ],
    # Front Deltoids (Anterior Delts)
    "front_delts": [
        "M 56 61 Q 63 54 71 60 L 67 74 Q 58 72 56 61 Z",
        "M 128 61 Q 121 54 113 60 L 117 74 Q 126 72 128 61 Z",
    ],
    # Side Deltoids (Lateral Delts)
    "side_delts": [
        "M 49 65 Q 52 57 59 59 L 57 77 Q 50 75 49 65 Z",
        "M 135 65 Q 132 57 125 59 L 127 77 Q 134 75 135 65 Z",
    ],
    # Biceps
    "biceps": [
        "M 51 79 L 61 77 L 58 104 L 47 102 Z",
        "M 133 79 L 123 77 L 126 104 L 137 102 Z",
    ],
    # Forearms
    "forearms": [
        "M 46 105 L 57 106 L 52 135 L 43 133 Z",
        "M 138 105 L 127 106 L 132 135 L 141 133 Z",
    ],
    # Abs / Deep Core (Rectus & Transverse Abdominis)
    "abs": [
        "M 80 86 L 91 86 L 91 96 L 80 96 Z",
        "M 93 86 L 104 86 L 104 96 L 93 96 Z",
        "M 80 98 L 91 98 L 91 108 L 80 108 Z",
        "M 93 98 L 104 98 L 104 108 L 93 108 Z",
        "M 81 110 L 91 110 L 91 122 L 83 122 Z",
        "M 93 110 L 103 110 L 101 122 L 93 122 Z",
    ],
    # Obliques
    "obliques": [
        "M 70 84 L 78 86 L 79 118 L 71 114 Z",
        "M 114 84 L 106 86 L 105 118 L 113 114 Z",
    ],
    # Hip Flexors (Iliopsoas / TFL)
    "hip_flexors": [
        "M 71 118 L 85 123 L 82 138 L 69 134 Z",
        "M 113 118 L 99 123 L 102 138 L 115 134 Z",
    ],
    # Quadriceps
    "quads": [
        "M 69 136 L 88 139 L 86 184 L 71 182 Z",
        "M 115 136 L 96 139 L 98 184 L 113 182 Z",
    ],
    # Front Calves / Tibialis
    "calves": [
        "M 72 192 L 84 192 L 82 228 L 73 228 Z",
        "M 112 192 L 100 192 L 102 228 L 111 228 Z",
    ],
}

BACK_MUSCLE_PATHS: Dict[str, List[str]] = {
    # Upper & Mid Trapezius
    "traps": [
        "M 255 49 L 268 45 L 281 49 L 292 62 L 268 82 L 244 62 Z",
    ],
    # Rear Deltoids
    "rear_delts": [
        "M 227 64 Q 233 55 245 60 L 244 76 Q 232 76 227 64 Z",
        "M 309 64 Q 303 55 291 60 L 292 76 Q 304 76 309 64 Z",
    ],
    # Mid-Back (Rhomboids / Middle Traps)
    "mid_back": [
        "M 253 68 L 283 68 L 280 94 L 256 94 Z",
    ],
    # Latissimus Dorsi (Lats)
    "lats": [
        "M 244 77 L 255 82 L 257 110 L 247 104 Z",
        "M 292 77 L 281 82 L 279 110 L 289 104 Z",
    ],
    # Lower Back (Erector Spinae)
    "lower_back": [
        "M 257 96 L 267 96 L 267 120 L 255 118 Z",
        "M 279 96 L 269 96 L 269 120 L 281 118 Z",
    ],
    # Triceps
    "triceps": [
        "M 227 78 L 238 77 L 235 106 L 224 104 Z",
        "M 309 78 L 298 77 L 301 106 L 312 104 Z",
    ],
    # Back Forearms
    "forearms": [
        "M 223 107 L 234 108 L 229 135 L 220 133 Z",
        "M 313 107 L 302 108 L 307 135 L 316 133 Z",
    ],
    # Glutes
    "glutes": [
        "M 245 121 L 267 122 L 266 146 Q 250 148 244 136 Z",
        "M 291 121 L 269 122 L 270 146 Q 286 148 292 136 Z",
    ],
    # Hamstrings
    "hamstrings": [
        "M 245 147 L 265 148 L 263 185 L 248 184 Z",
        "M 291 147 L 271 148 L 273 185 L 288 184 Z",
    ],
    # Calves
    "calves": [
        "M 248 192 L 262 192 L 259 227 L 250 227 Z",
        "M 288 192 L 274 192 L 277 227 L 286 227 Z",
    ],
}


def _body_outline_svg(cx: float, label: str) -> str:
    """Clean neutral human silhouette backdrop for front or back view."""
    dx = cx - 92.0
    return f"""
    <g transform="translate({dx:.1f}, 0)">
      <!-- Head & neck -->
      <ellipse cx="92" cy="27" rx="13" ry="15.5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.4"/>
      <rect x="85.5" y="41" width="13" height="12" rx="4" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.2"/>
      <!-- Torso & Pelvis base -->
      <path d="M 62 56 Q 92 48 122 56 L 128 74 L 116 118 L 118 142 L 66 142 L 68 118 L 56 74 Z"
            fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.3"/>
      <!-- Arms & Hands base -->
      <path d="M 55 60 L 42 136 L 40 148 L 49 149 L 53 137 L 64 76 Z"
            fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.2"/>
      <path d="M 129 60 L 142 136 L 144 148 L 135 149 L 131 137 L 120 76 Z"
            fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.2"/>
      <!-- Legs & Feet base -->
      <path d="M 67 139 L 90 139 L 87 188 L 84 233 L 88 240 L 70 240 L 72 231 L 69 188 Z"
            fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.3"/>
      <path d="M 117 139 L 94 139 L 97 188 L 100 233 L 96 240 L 114 240 L 112 231 L 115 188 Z"
            fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.3"/>
      <text x="92" y="256" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif"
            font-size="11" font-weight="700" fill="#475569" letter-spacing="0.06em">{escape(label)}</text>
    </g>
    """


def _render_region_paths(
    region_map: Dict[str, List[str]],
    primary: set[str],
    secondary: set[str],
    stabilizer: set[str],
    playing: bool,
) -> str:
    snippets: List[str] = []
    for region, paths in region_map.items():
        if region in primary:
            color = ROLE_COLORS["primary"]
            stroke = "#991b1b"
            base_op = 0.94
            pulse = playing
        elif region in secondary:
            color = ROLE_COLORS["secondary"]
            stroke = "#92400e"
            base_op = 0.85
            pulse = False
        elif region in stabilizer:
            color = ROLE_COLORS["stabilizer"]
            stroke = "#3f6212"
            base_op = 0.82
            pulse = False
        else:
            color = ROLE_COLORS["inactive"]
            stroke = "#94a3b8"
            base_op = 0.45
            pulse = False

        for d in paths:
            if pulse:
                snippets.append(
                    f'<path d="{d}" fill="{color}" stroke="{stroke}" stroke-width="1.1" opacity="{base_op}">'
                    f'<animate attributeName="opacity" values="0.65;1;0.65" dur="2.2s" repeatCount="indefinite"/>'
                    f"</path>"
                )
            else:
                snippets.append(
                    f'<path d="{d}" fill="{color}" stroke="{stroke}" stroke-width="1.0" opacity="{base_op}"/>'
                )
    return "\n".join(snippets)


def render_muscle_map_svg(
    primary: Iterable[str],
    secondary: Iterable[str],
    stabilizer: Iterable[str],
    playing: bool = True,
    title: str = "Targeted Muscles",
) -> str:
    """Return a self-contained SVG showing Front + Back anatomical muscle activation."""
    p_set = set(primary)
    s_set = set(secondary)
    st_set = set(stabilizer)

    front_regions = _render_region_paths(FRONT_MUSCLE_PATHS, p_set, s_set, st_set, playing)
    back_regions = _render_region_paths(BACK_MUSCLE_PATHS, p_set, s_set, st_set, playing)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 268" width="360" height="268"
         role="img" aria-label="Anatomical front and back muscle activation map for {escape(title)}">
      <rect width="360" height="268" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
      <line x1="180" y1="16" x2="180" y2="252" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4 4"/>
      {_body_outline_svg(92.0, "FRONT VIEW")}
      {_body_outline_svg(268.0, "BACK VIEW")}
      {front_regions}
      {back_regions}
    </svg>"""


def muscle_map_data_uri(
    primary: Iterable[str],
    secondary: Iterable[str],
    stabilizer: Iterable[str],
    playing: bool = True,
    title: str = "Targeted Muscles",
) -> str:
    svg = render_muscle_map_svg(primary, secondary, stabilizer, playing=playing, title=title)
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
