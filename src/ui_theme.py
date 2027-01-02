"""Modern colorful athletic UI theme, hero header, and interactive CSS for M-fitness."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import gradio as gr

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# Vibrant per-muscle-group color tokens (accent, soft_bg, border, text)
GROUP_COLORS: dict[str, tuple[str, str, str, str]] = {
    "Legs": ("#10b981", "#ecfdf5", "#6ee7b7", "#047857"),
    "Abs & Core": ("#f97316", "#fff7ed", "#fdba74", "#c2410c"),
    "Chest": ("#f43f5e", "#fff1f2", "#fda4af", "#be123c"),
    "Back": ("#6366f1", "#eef2ff", "#a5b4fc", "#4338ca"),
    "Shoulders": ("#f59e0b", "#fffbeb", "#fcd34d", "#b45309"),
    "Arms": ("#8b5cf6", "#f5f3ff", "#c4b5fd", "#6d28d9"),
    "Full Body & Mobility": ("#06b6d4", "#ecfeff", "#67e8f9", "#0e7490"),
}


def build_mfitness_theme() -> gr.Theme:
    """Return a refined, vibrant athletic Gradio 6 theme."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.orange,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    ).set(
        button_primary_background_fill="linear-gradient(135deg, #f97316 0%, #ea580c 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #fb923c 0%, #f97316 100%)",
        button_primary_text_color="#ffffff",
        button_primary_border_color="transparent",
        button_secondary_background_fill="linear-gradient(135deg, rgba(99, 102, 241, 0.14) 0%, rgba(16, 185, 129, 0.14) 100%)",
        button_secondary_background_fill_hover="linear-gradient(135deg, rgba(99, 102, 241, 0.24) 0%, rgba(16, 185, 129, 0.24) 100%)",
        block_radius="16px",
        block_shadow="0 6px 24px rgba(15, 23, 42, 0.08)",
    )


def _logo_data_uri() -> str:
    icon_path = ASSETS_DIR / "arlo.png"
    if not icon_path.is_file():
        return ""
    b64 = base64.b64encode(icon_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_hero_header_html(ai_active: bool, model_name: str, is_public: bool) -> str:
    """Render a sleek, vibrant athletic hero header across the top of M-fitness."""
    logo_uri = _logo_data_uri()
    logo_img = (
        f'<img src="{logo_uri}" alt="M-fitness logo" '
        'style="width:54px;height:54px;border-radius:14px;object-fit:cover;'
        'border:2px solid rgba(163,230,53,0.85);box-shadow:0 6px 18px rgba(0,0,0,0.35);flex-shrink:0;"/>'
        if logo_uri
        else ""
    )

    if ai_active:
        status_pill = (
            f'<span style="display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;'
            f'background:rgba(16,185,129,0.18);border:1px solid rgba(52,211,153,0.5);color:#6ee7b7;'
            f'font-size:12px;font-weight:700;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:#34d399;box-shadow:0 0 8px #34d399;"></span>'
            f'Gemini AI Live · {escape(model_name)}</span>'
        )
    else:
        status_pill = (
            '<span style="display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;'
            'background:rgba(245,158,11,0.18);border:1px solid rgba(251,191,36,0.5);color:#fcd34d;'
            'font-size:12px;font-weight:700;">'
            '<span style="width:8px;height:8px;border-radius:50%;background:#fbbf24;"></span>'
            'Built-in Local Mode</span>'
        )

    privacy_pill = (
        '<span style="display:inline-flex;align-items:center;gap:5px;padding:6px 11px;border-radius:999px;'
        'background:rgba(99,102,241,0.20);border:1px solid rgba(165,180,252,0.45);color:#c7d2fe;'
        'font-size:12px;font-weight:600;">🔒 Private Session</span>'
        if is_public
        else ""
    )

    return f"""
    <div class="mf-hero-banner" style="
        border-radius: 20px;
        padding: 18px 22px;
        margin-bottom: 6px;
        background: linear-gradient(125deg, #0f172a 0%, #1e1b4b 45%, #172554 75%, #064e3b 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 14px 36px rgba(15, 23, 42, 0.28);
        color: #f8fafc;
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
        position: relative;
        overflow: hidden;
    ">
      <div style="position:absolute;top:-40px;right:-30px;width:180px;height:180px;border-radius:50%;
                  background:radial-gradient(circle, rgba(249,115,22,0.32) 0%, rgba(249,115,22,0) 70%);
                  pointer-events:none;"></div>
      <div style="position:absolute;bottom:-55px;left:28%;width:220px;height:160px;border-radius:50%;
                  background:radial-gradient(circle, rgba(163,230,53,0.18) 0%, rgba(163,230,53,0) 70%);
                  pointer-events:none;"></div>

      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:14px;position:relative;z-index:1;">
        <div style="display:flex;align-items:center;gap:14px;">
          {logo_img}
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span style="font-size:24px;font-weight:800;letter-spacing:-0.02em;
                           background:linear-gradient(90deg, #ffffff 0%, #fdba74 55%, #a3e635 100%);
                           -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                M-fitness
              </span>
              <span style="font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;
                           background:rgba(249,115,22,0.22);border:1px solid rgba(251,146,60,0.5);color:#fdba74;
                           letter-spacing:0.04em;text-transform:uppercase;">
                AI Gym &amp; Nutrition Studio
              </span>
            </div>
            <div style="font-size:13.5px;color:#cbd5e1;margin-top:3px;">
              Smart coaching with photo/PDF analysis · 51 slow-motion studio exercises · Personalized Veg/Non-Veg plans &amp; nightly reports
            </div>
          </div>
        </div>

        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
          {status_pill}
          {privacy_pill}
        </div>
      </div>

      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;position:relative;z-index:1;">
        <span style="font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;
                     background:rgba(255,255,255,0.08);border:1px solid rgba(255,255,255,0.14);color:#e2e8f0;">
          📎 Attach Meal Photos &amp; Workout PDFs
        </span>
        <span style="font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;
                     background:rgba(255,255,255,0.08);border:1px solid rgba(255,255,255,0.14);color:#e2e8f0;">
          🎯 Anatomical Muscle Impact Heatmaps
        </span>
        <span style="font-size:11.5px;font-weight:600;padding:4px 10px;border-radius:999px;
                     background:rgba(255,255,255,0.08);border:1px solid rgba(255,255,255,0.14);color:#e2e8f0;">
          🌙 Nightly Planned vs. Achieved Reports
        </span>
      </div>
    </div>
    """


CUSTOM_CSS = """
/* Smooth modern athletic typography & subtle gradient backdrop */
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    padding-top: 12px !important;
}

/* Vibrant interactive pill-style main navigation tabs */
.tabs > .tab-nav {
    display: flex !important;
    gap: 8px !important;
    padding: 6px !important;
    border-radius: 16px !important;
    background: rgba(148, 163, 184, 0.12) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    margin-bottom: 14px !important;
    border-bottom: none !important;
}

.tabs > .tab-nav > button {
    border-radius: 12px !important;
    padding: 10px 18px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    border: 1px solid transparent !important;
    transition: all 0.2s ease !important;
}

.tabs > .tab-nav > button:hover {
    background: rgba(249, 115, 22, 0.12) !important;
    transform: translateY(-1px) !important;
}

.tabs > .tab-nav > button.selected {
    background: linear-gradient(135deg, #f97316 0%, #ea580c 60%, #e11d48 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 18px rgba(249, 115, 22, 0.35) !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
}

/* Colorful interactive buttons with tactile hover lift */
button.primary {
    border-radius: 12px !important;
    font-weight: 700 !important;
    box-shadow: 0 6px 16px rgba(249, 115, 22, 0.28) !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 10px 22px rgba(249, 115, 22, 0.40) !important;
}

button.secondary {
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: transform 0.18s ease, border-color 0.18s ease !important;
}

button.secondary:hover {
    transform: translateY(-1px) !important;
    border-color: rgba(249, 115, 22, 0.55) !important;
}

/* Interactive Muscle Group Radio Pills */
.mf-group-radio .wrap {
    gap: 8px !important;
}

.mf-group-radio label {
    border-radius: 999px !important;
    padding: 7px 14px !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    border: 1px solid rgba(148, 163, 184, 0.32) !important;
    transition: all 0.18s ease !important;
    cursor: pointer !important;
}

.mf-group-radio label:hover {
    border-color: #f97316 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(249, 115, 22, 0.18) !important;
}

.mf-group-radio label.selected {
    background: linear-gradient(135deg, #f97316 0%, #e11d48 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    box-shadow: 0 5px 14px rgba(249, 115, 22, 0.35) !important;
}

/* Interactive Chat Example Chips */
.examples button, .example-btn, .gallery-item {
    border-radius: 14px !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease !important;
}

.examples button:hover {
    border-color: #f97316 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(249, 115, 22, 0.18) !important;
}

/* Interactive Table Row Hover */
.mf-interactive-table table tbody tr {
    cursor: pointer !important;
    transition: background-color 0.15s ease !important;
}

.mf-interactive-table table tbody tr:hover {
    background: rgba(249, 115, 22, 0.12) !important;
}

/* Subtle polished card hover on custom HTML cards */
.mf-card-hover {
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}

.mf-card-hover:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.12) !important;
}

/* Clean rounded chatbot frame */
.chatbot {
    border-radius: 18px !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
}
"""
