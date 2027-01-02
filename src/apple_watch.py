"""Apple Watch & Apple Health integration engine for M-fitness.

Supports:
1. Live iPhone Apple Shortcuts Webhook Sync (authenticated per-user token).
2. Real Apple Health export parsing (export.xml, export.zip, Health Auto Export JSON, CSV).
3. Direct watch metric logging + 7-day sample watch sync for immediate testing.
4. High-contrast Apple Watch Activity Rings, Sleep Stages (Deep/REM/Core),
   Heart Rate (Avg/Resting/Max), Walking Distance & 7-day inline SVG trend charts.
"""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from auth import get_user_by_watch_token
from db_operations import (
    get_active_training_plan,
    get_current_user_id,
    get_health_metrics,
    get_latest_health_metric,
    get_plan_checkins,
    get_watch_connection,
    set_current_user_id,
    upsert_daily_checkin,
    upsert_health_metric,
    upsert_watch_connection,
)

APPLE_WATCH_MODELS = [
    "Apple Watch Series 10",
    "Apple Watch Ultra 2",
    "Apple Watch Series 9",
    "Apple Watch SE (2nd Gen)",
    "Apple Watch Series 8 / Older",
]

SYNC_METHODS = [
    "Apple Shortcuts Live Sync (Recommended)",
    "Apple Health Export (export.zip / export.xml)",
    "Health Auto Export (JSON / CSV)",
    "Manual Watch Entry",
]


def connect_apple_watch(
    device_name: str,
    sync_method: str,
    step_goal: int = 10000,
    sleep_goal_hrs: float = 7.5,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    return upsert_watch_connection(
        connected=True,
        device_name=device_name,
        sync_method=sync_method,
        step_goal=step_goal,
        sleep_goal_hrs=sleep_goal_hrs,
        last_synced_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        user_id=user_id,
    )


def disconnect_apple_watch(user_id: Optional[str] = None) -> Dict[str, Any]:
    cur = get_watch_connection(user_id)
    return upsert_watch_connection(
        connected=False,
        device_name=cur["device_name"],
        sync_method=cur["sync_method"],
        step_goal=cur["step_goal"],
        sleep_goal_hrs=cur["sleep_goal_hrs"],
        user_id=user_id,
    )


def _normalize_date(raw: Optional[str]) -> str:
    txt = (raw or "").strip()
    if not txt:
        return date.today().isoformat()
    # Handle Apple Health timestamps like "2026-12-31 07:15:00 -0800" or ISO "2026-12-31T..."
    candidate = txt[:10]
    try:
        date.fromisoformat(candidate)
        return candidate
    except ValueError:
        return date.today().isoformat()


def _parse_apple_timestamp(ts: str) -> Optional[datetime]:
    txt = (ts or "").strip()
    if not txt:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S %z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(txt, fmt)
        except ValueError:
            continue
    return None


def _parse_apple_health_xml_stream(stream: io.BufferedIOBase) -> Dict[str, Dict[str, Any]]:
    """Streaming XML parser for Apple Health export.xml (Steps, Walking, Heart Rate, Sleep, Active Energy)."""
    daily: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "steps": 0.0,
            "walking_distance_km": 0.0,
            "walking_minutes": 0.0,
            "active_calories": 0.0,
            "hr_samples": [],
            "rhr_samples": [],
            "sleep_deep_hrs": 0.0,
            "sleep_rem_hrs": 0.0,
            "sleep_core_hrs": 0.0,
            "sleep_unspec_hrs": 0.0,
        }
    )

    for _event, elem in ET.iterparse(stream, events=("end",)):
        tag = elem.tag
        if tag == "Record":
            rtype = elem.attrib.get("type", "")
            start_str = elem.attrib.get("startDate", "")
            end_str = elem.attrib.get("endDate", "")
            val_str = elem.attrib.get("value", "")
            unit = (elem.attrib.get("unit") or "").lower()
            day_key = _normalize_date(end_str or start_str)

            if rtype == "HKQuantityTypeIdentifierStepCount":
                try:
                    daily[day_key]["steps"] += float(val_str)
                except ValueError:
                    pass
            elif rtype == "HKQuantityTypeIdentifierDistanceWalkingRunning":
                try:
                    dist = float(val_str)
                    if "mi" in unit:
                        dist *= 1.60934
                    elif unit == "m":
                        dist /= 1000.0
                    daily[day_key]["walking_distance_km"] += dist
                except ValueError:
                    pass
            elif rtype == "HKQuantityTypeIdentifierAppleExerciseTime":
                try:
                    daily[day_key]["walking_minutes"] += float(val_str)
                except ValueError:
                    pass
            elif rtype == "HKQuantityTypeIdentifierActiveEnergyBurned":
                try:
                    kcal = float(val_str)
                    if "kj" in unit:
                        kcal /= 4.184
                    daily[day_key]["active_calories"] += kcal
                except ValueError:
                    pass
            elif rtype == "HKQuantityTypeIdentifierHeartRate":
                try:
                    daily[day_key]["hr_samples"].append(float(val_str))
                except ValueError:
                    pass
            elif rtype == "HKQuantityTypeIdentifierRestingHeartRate":
                try:
                    daily[day_key]["rhr_samples"].append(float(val_str))
                except ValueError:
                    pass
            elif rtype == "HKCategoryTypeIdentifierSleepAnalysis":
                low_v = val_str.lower()
                if "inbed" in low_v or "awake" in low_v:
                    elem.clear()
                    continue
                t1 = _parse_apple_timestamp(start_str)
                t2 = _parse_apple_timestamp(end_str)
                if t1 and t2 and t2 > t1:
                    hrs = (t2 - t1).total_seconds() / 3600.0
                    if "deep" in low_v:
                        daily[day_key]["sleep_deep_hrs"] += hrs
                    elif "rem" in low_v:
                        daily[day_key]["sleep_rem_hrs"] += hrs
                    elif "core" in low_v:
                        daily[day_key]["sleep_core_hrs"] += hrs
                    else:
                        daily[day_key]["sleep_unspec_hrs"] += hrs
            elem.clear()

    out: Dict[str, Dict[str, Any]] = {}
    for d_key, bucket in daily.items():
        hrs_all = bucket["hr_samples"]
        rhrs = bucket["rhr_samples"]
        deep = round(bucket["sleep_deep_hrs"], 2)
        rem = round(bucket["sleep_rem_hrs"], 2)
        core = round(bucket["sleep_core_hrs"], 2)
        total_sleep = round(deep + rem + core + bucket["sleep_unspec_hrs"], 2)
        dist_km = round(bucket["walking_distance_km"], 2)
        steps_int = int(round(bucket["steps"]))
        walk_min = round(bucket["walking_minutes"], 1)
        if walk_min <= 0 and steps_int > 0:
            walk_min = round(steps_int / 105.0, 1)
        out[d_key] = {
            "metric_date": d_key,
            "steps": steps_int,
            "walking_distance_km": dist_km if dist_km > 0 else round(steps_int * 0.00075, 2),
            "walking_minutes": walk_min,
            "active_calories": round(bucket["active_calories"], 1),
            "avg_heart_rate": round(sum(hrs_all) / len(hrs_all), 1) if hrs_all else None,
            "resting_heart_rate": round(sum(rhrs) / len(rhrs), 1) if rhrs else (round(min(hrs_all), 1) if hrs_all else None),
            "max_heart_rate": round(max(hrs_all), 1) if hrs_all else None,
            "sleep_hours": total_sleep,
            "sleep_deep_hrs": deep,
            "sleep_rem_hrs": rem,
            "sleep_core_hrs": core if core > 0 else round(max(0.0, total_sleep - deep - rem), 2),
        }
    return out


def _coerce_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_json_health_payload(data: Any) -> List[Dict[str, Any]]:
    """Parse either flat daily JSON objects/lists or Health Auto Export iOS JSON format."""
    records: List[Dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("data"), dict) and isinstance(data["data"].get("metrics"), list):
        # Health Auto Export format: {"data": {"metrics": [{"name": "step_count", "data": [{"date": ..., "qty": ...}]}]}}
        by_day: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "steps": 0.0,
                "walking_distance_km": 0.0,
                "walking_minutes": 0.0,
                "active_calories": 0.0,
                "hr_vals": [],
                "rhr_vals": [],
                "sleep_hours": 0.0,
                "sleep_deep_hrs": 0.0,
                "sleep_rem_hrs": 0.0,
                "sleep_core_hrs": 0.0,
            }
        )
        for metric in data["data"]["metrics"]:
            mname = str(metric.get("name", "")).lower()
            for pt in metric.get("data", []) or []:
                dk = _normalize_date(str(pt.get("date") or pt.get("start") or ""))
                qty = _coerce_float(pt.get("qty") if "qty" in pt else pt.get("Avg") or pt.get("value"), 0.0) or 0.0
                if "step" in mname:
                    by_day[dk]["steps"] += qty
                elif "walking_running_distance" in mname or "distance" in mname:
                    by_day[dk]["walking_distance_km"] += qty
                elif "active_energy" in mname:
                    by_day[dk]["active_calories"] += qty
                elif "exercise_time" in mname or "walking_minutes" in mname:
                    by_day[dk]["walking_minutes"] += qty
                elif "resting_heart_rate" in mname:
                    by_day[dk]["rhr_vals"].append(qty)
                elif "heart_rate" in mname:
                    by_day[dk]["hr_vals"].append(qty)
                elif "sleep" in mname:
                    by_day[dk]["sleep_hours"] += _coerce_float(pt.get("asleep") or pt.get("totalSleep") or qty, 0.0) or 0.0
                    by_day[dk]["sleep_deep_hrs"] += _coerce_float(pt.get("deep"), 0.0) or 0.0
                    by_day[dk]["sleep_rem_hrs"] += _coerce_float(pt.get("rem"), 0.0) or 0.0
                    by_day[dk]["sleep_core_hrs"] += _coerce_float(pt.get("core"), 0.0) or 0.0
        for dk, b in by_day.items():
            hrs = b["hr_vals"]
            rhrs = b["rhr_vals"]
            records.append(
                {
                    "metric_date": dk,
                    "steps": int(round(b["steps"])),
                    "walking_distance_km": round(b["walking_distance_km"], 2),
                    "walking_minutes": round(b["walking_minutes"] or (b["steps"] / 105.0), 1),
                    "active_calories": round(b["active_calories"], 1),
                    "avg_heart_rate": round(sum(hrs) / len(hrs), 1) if hrs else None,
                    "resting_heart_rate": round(sum(rhrs) / len(rhrs), 1) if rhrs else None,
                    "max_heart_rate": round(max(hrs), 1) if hrs else None,
                    "sleep_hours": round(b["sleep_hours"], 2),
                    "sleep_deep_hrs": round(b["sleep_deep_hrs"], 2),
                    "sleep_rem_hrs": round(b["sleep_rem_hrs"], 2),
                    "sleep_core_hrs": round(b["sleep_core_hrs"], 2),
                }
            )
        return records

    items = data if isinstance(data, list) else [data]
    for item in items:
        if not isinstance(item, dict):
            continue
        steps = int(round(_coerce_float(item.get("steps") or item.get("step_count"), 0.0) or 0.0))
        dist = _coerce_float(item.get("walking_distance_km") or item.get("distance_km") or item.get("walking_km"), 0.0) or 0.0
        if dist <= 0 and steps > 0:
            dist = round(steps * 0.00075, 2)
        walk_min = _coerce_float(item.get("walking_minutes") or item.get("exercise_minutes"), 0.0) or 0.0
        if walk_min <= 0 and steps > 0:
            walk_min = round(steps / 105.0, 1)
        sleep_h = _coerce_float(item.get("sleep_hours") or item.get("sleep_hrs") or item.get("sleep"), 0.0) or 0.0
        deep_h = _coerce_float(item.get("sleep_deep_hrs") or item.get("deep_sleep_hrs"), 0.0) or 0.0
        rem_h = _coerce_float(item.get("sleep_rem_hrs") or item.get("rem_sleep_hrs"), 0.0) or 0.0
        core_h = _coerce_float(item.get("sleep_core_hrs") or item.get("core_sleep_hrs"), 0.0) or 0.0
        if sleep_h > 0 and (deep_h + rem_h + core_h) == 0:
            deep_h = round(sleep_h * 0.21, 2)
            rem_h = round(sleep_h * 0.24, 2)
            core_h = round(max(0.0, sleep_h - deep_h - rem_h), 2)
        records.append(
            {
                "metric_date": _normalize_date(item.get("date") or item.get("metric_date")),
                "steps": steps,
                "walking_distance_km": dist,
                "walking_minutes": walk_min,
                "active_calories": _coerce_float(item.get("active_calories") or item.get("calories"), 0.0) or 0.0,
                "avg_heart_rate": _coerce_float(item.get("avg_heart_rate") or item.get("heart_rate"), None),
                "resting_heart_rate": _coerce_float(item.get("resting_heart_rate") or item.get("resting_hr"), None),
                "max_heart_rate": _coerce_float(item.get("max_heart_rate") or item.get("max_hr"), None),
                "sleep_hours": sleep_h,
                "sleep_deep_hrs": deep_h,
                "sleep_rem_hrs": rem_h,
                "sleep_core_hrs": core_h,
            }
        )
    return records


def import_apple_health_file(
    file_path: str, user_id: Optional[str] = None
) -> Tuple[int, str]:
    """Import Apple Health export.xml, export.zip, JSON, or CSV into SQLite for active user."""
    p = Path(file_path)
    if not p.is_file():
        return 0, "File not found."
    ext = p.suffix.lower()
    uid = (user_id or get_current_user_id()).strip() or "default"

    imported: List[Dict[str, Any]] = []
    source_label = "Apple Health Import"

    try:
        if ext == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                xml_names = [n for n in zf.namelist() if n.lower().endswith("export.xml") or n.lower().endswith(".xml")]
                if not xml_names:
                    return 0, "No Apple Health `export.xml` found inside the ZIP archive."
                with zf.open(xml_names[0]) as zstream:
                    imported = list(_parse_apple_health_xml_stream(zstream).values())
            source_label = "Apple Health export.zip"
        elif ext == ".xml":
            with open(p, "rb") as f:
                imported = list(_parse_apple_health_xml_stream(f).values())
            source_label = "Apple Health export.xml"
        elif ext == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            imported = _parse_json_health_payload(raw)
            source_label = "Health Auto Export JSON"
        elif ext == ".csv":
            with open(p, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = [{k.strip().lower().replace(" ", "_"): v for k, v in r.items() if k} for r in reader]
            imported = _parse_json_health_payload(rows)
            source_label = "Apple Watch CSV"
        else:
            return 0, f"Unsupported file format `{ext}`. Please upload Apple Health `.zip`, `.xml`, `.json`, or `.csv`."
    except Exception as exc:
        return 0, f"Could not parse Apple Health file: {exc}"

    if not imported:
        return 0, "No daily steps, heart rate, walking, or sleep records were found in that file."

    # Persist newest 60 days
    imported.sort(key=lambda r: r["metric_date"], reverse=True)
    saved = 0
    for rec in imported[:60]:
        upsert_health_metric(
            metric_date=rec["metric_date"],
            steps=rec["steps"],
            walking_distance_km=rec["walking_distance_km"],
            walking_minutes=rec["walking_minutes"],
            active_calories=rec["active_calories"],
            avg_heart_rate=rec["avg_heart_rate"],
            resting_heart_rate=rec["resting_heart_rate"],
            max_heart_rate=rec["max_heart_rate"],
            sleep_hours=rec["sleep_hours"],
            sleep_deep_hrs=rec["sleep_deep_hrs"],
            sleep_rem_hrs=rec["sleep_rem_hrs"],
            sleep_core_hrs=rec["sleep_core_hrs"],
            source=source_label,
            user_id=uid,
        )
        saved += 1

    conn = get_watch_connection(uid)
    upsert_watch_connection(
        connected=True,
        device_name=conn["device_name"],
        sync_method=source_label,
        step_goal=conn["step_goal"],
        sleep_goal_hrs=conn["sleep_goal_hrs"],
        last_synced_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        user_id=uid,
    )
    return saved, f"Imported **{saved} day(s)** of Apple Watch health data from `{p.name}`!"


def ingest_watch_webhook(
    watch_token: str, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Authenticate an Apple Shortcuts webhook payload and store watch readings."""
    user = get_user_by_watch_token(watch_token)
    if not user:
        return {"ok": False, "error": "Invalid Apple Watch sync token."}

    records = _parse_json_health_payload(payload)
    if not records:
        return {"ok": False, "error": "Empty or invalid Apple Watch telemetry payload."}

    uid = user["user_id"]
    device_name = str(payload.get("device_name") or "").strip() if isinstance(payload, dict) else ""
    conn = get_watch_connection(uid)
    saved_dates = []
    for rec in records:
        upsert_health_metric(
            metric_date=rec["metric_date"],
            steps=rec["steps"],
            walking_distance_km=rec["walking_distance_km"],
            walking_minutes=rec["walking_minutes"],
            active_calories=rec["active_calories"],
            avg_heart_rate=rec["avg_heart_rate"],
            resting_heart_rate=rec["resting_heart_rate"],
            max_heart_rate=rec["max_heart_rate"],
            sleep_hours=rec["sleep_hours"],
            sleep_deep_hrs=rec["sleep_deep_hrs"],
            sleep_rem_hrs=rec["sleep_rem_hrs"],
            sleep_core_hrs=rec["sleep_core_hrs"],
            source="Apple Shortcuts Live Sync",
            user_id=uid,
        )
        saved_dates.append(rec["metric_date"])

    upsert_watch_connection(
        connected=True,
        device_name=device_name or conn["device_name"],
        sync_method="Apple Shortcuts Live Sync (Recommended)",
        step_goal=conn["step_goal"],
        sleep_goal_hrs=conn["sleep_goal_hrs"],
        last_synced_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        user_id=uid,
    )
    return {
        "ok": True,
        "account": user["email"],
        "synced_days": len(saved_dates),
        "dates": saved_dates,
    }


def sync_sample_apple_watch_week(
    device_name: str = "Apple Watch Series 10",
    step_goal: int = 10000,
    sleep_goal_hrs: float = 7.5,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulate a realistic 7-day Apple Watch sync so users can immediately test live tracking."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    today = date.today()
    sample_days = [
        # (days_ago, steps, km, walk_min, kcal, avg_hr, rhr, max_hr, sleep, deep, rem, core)
        (6, 7840, 5.7, 58, 440, 74, 59, 138, 6.9, 1.3, 1.6, 4.0),
        (5, 9320, 6.9, 71, 520, 76, 58, 146, 7.4, 1.5, 1.8, 4.1),
        (4, 11240, 8.4, 86, 635, 79, 57, 158, 7.8, 1.7, 1.9, 4.2),
        (3, 6950, 5.1, 52, 395, 72, 60, 129, 6.5, 1.1, 1.5, 3.9),
        (2, 10480, 7.8, 79, 590, 77, 57, 152, 7.6, 1.6, 1.8, 4.2),
        (1, 12150, 9.1, 92, 670, 80, 56, 162, 8.1, 1.9, 2.0, 4.2),
        (0, 9680, 7.3, 74, 565, 75, 57, 149, 7.7, 1.7, 1.9, 4.1),
    ]
    for offset, st, km, wmin, kcal, ahr, rhr, mhr, slp, dp, rm, cr in sample_days:
        d_iso = (today - timedelta(days=offset)).isoformat()
        upsert_health_metric(
            metric_date=d_iso,
            steps=st,
            walking_distance_km=km,
            walking_minutes=wmin,
            active_calories=kcal,
            avg_heart_rate=ahr,
            resting_heart_rate=rhr,
            max_heart_rate=mhr,
            sleep_hours=slp,
            sleep_deep_hrs=dp,
            sleep_rem_hrs=rm,
            sleep_core_hrs=cr,
            source=f"{device_name} (Demo Sync)",
            user_id=uid,
        )
    return connect_apple_watch(
        device_name=device_name,
        sync_method="Apple Shortcuts Live Sync (Recommended)",
        step_goal=step_goal,
        sleep_goal_hrs=sleep_goal_hrs,
        user_id=uid,
    )


def compute_readiness_score(
    metric: Optional[Dict[str, Any]], step_goal: int = 10000, sleep_goal_hrs: float = 7.5
) -> Tuple[int, str, str]:
    """Compute a 0-100% Daily Readiness & Activity score from Sleep, Resting HR, and Steps."""
    if not metric:
        return 0, "Awaiting Watch Sync", "#64748b"

    sleep_pct = min(100.0, (float(metric.get("sleep_hours") or 0.0) / max(4.0, float(sleep_goal_hrs))) * 100.0)
    steps_pct = min(100.0, (float(metric.get("steps") or 0) / max(1000.0, float(step_goal))) * 100.0)

    rhr = metric.get("resting_heart_rate")
    if rhr is None:
        hr_score = 80.0
    elif rhr <= 62:
        hr_score = 96.0
    elif rhr <= 70:
        hr_score = 86.0
    elif rhr <= 78:
        hr_score = 74.0
    else:
        hr_score = 60.0

    score = int(round(sleep_pct * 0.45 + steps_pct * 0.35 + hr_score * 0.20))
    if score >= 85:
        return score, "Peak Recovery 🔥", "#10b981"
    if score >= 70:
        return score, "Ready to Train ✅", "#3b82f6"
    if score >= 50:
        return score, "Moderate Recovery ⚡", "#f59e0b"
    return score, "Prioritize Sleep 🌙", "#ef4444"


def _ring_svg(pct: float, color: str, bg: str, center_top: str, center_sub: str) -> str:
    pct_c = max(0.0, min(100.0, pct))
    r = 36
    circ = 2.0 * math.pi * r
    dash = circ * (pct_c / 100.0)
    return (
        f'<svg width="92" height="92" viewBox="0 0 92 92" style="flex-shrink:0;">'
        f'<circle cx="46" cy="46" r="{r}" fill="none" stroke="{bg}" stroke-width="9"/>'
        f'<circle cx="46" cy="46" r="{r}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circ:.1f}" transform="rotate(-90 46 46)"/>'
        f'<text x="46" y="45" text-anchor="middle" font-size="15" font-weight="800" fill="#ffffff">{escape(center_top)}</text>'
        f'<text x="46" y="60" text-anchor="middle" font-size="10" font-weight="700" fill="#94a3b8">{escape(center_sub)}</text>'
        f'</svg>'
    )


def _seven_day_svg_charts(history: List[Dict[str, Any]], step_goal: int) -> str:
    """Render clean inline SVG 7-day bar/trend charts for Steps, Sleep & Heart Rate."""
    days = list(reversed(history[:7]))
    if not days:
        return ""

    max_steps = max([step_goal] + [int(d["steps"]) for d in days]) or 10000
    bar_w = 34
    gap = 18
    chart_w = max(320, len(days) * (bar_w + gap) + 32)
    chart_h = 148

    step_bars = []
    sleep_bars = []
    for i, d in enumerate(days):
        x = 20 + i * (bar_w + gap)
        lbl = d["metric_date"][5:]  # MM-DD
        st = int(d["steps"])
        sh = max(6, int((st / max_steps) * 96))
        sy = 114 - sh
        col = "#10b981" if st >= step_goal else "#38bdf8"
        step_bars.append(
            f'<rect x="{x}" y="{sy}" width="{bar_w}" height="{sh}" rx="7" fill="{col}"/>'
            f'<text x="{x + bar_w/2}" y="{sy - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#e2e8f0">{st//1000}.{ (st%1000)//100 }k</text>'
            f'<text x="{x + bar_w/2}" y="134" text-anchor="middle" font-size="10" font-weight="600" fill="#94a3b8">{escape(lbl)}</text>'
        )

        slp = float(d["sleep_hours"] or 0.0)
        slp_h = max(6, int((min(10.0, slp) / 10.0) * 96))
        slp_y = 114 - slp_h
        rhr = d.get("resting_heart_rate")
        rhr_txt = f"{int(round(rhr))}bpm" if rhr else "--"
        sleep_bars.append(
            f'<rect x="{x}" y="{slp_y}" width="{bar_w}" height="{slp_h}" rx="7" fill="#818cf8"/>'
            f'<text x="{x + bar_w/2}" y="{slp_y - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="#e2e8f0">{slp:.1f}h</text>'
            f'<text x="{x + bar_w/2}" y="130" text-anchor="middle" font-size="9.5" font-weight="600" fill="#fb7185">{rhr_txt}</text>'
            f'<text x="{x + bar_w/2}" y="143" text-anchor="middle" font-size="9.5" font-weight="600" fill="#94a3b8">{escape(lbl)}</text>'
        )

    goal_y = 114 - int((step_goal / max_steps) * 96)
    return f"""
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:14px; margin-top:14px;">
      <div style="background:#0f172a; border:1px solid #334155; border-radius:16px; padding:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <span style="font-size:13px; font-weight:800; color:#f8fafc;">👟 7-Day Steps &amp; Walking Activity</span>
          <span style="font-size:11px; font-weight:700; color:#34d399;">Goal: {step_goal:,}</span>
        </div>
        <svg viewBox="0 0 {chart_w} {chart_h}" style="width:100%; height:auto; display:block;">
          <line x1="12" y1="{goal_y}" x2="{chart_w - 12}" y2="{goal_y}" stroke="#10b981" stroke-dasharray="4 4" stroke-opacity="0.65"/>
          {''.join(step_bars)}
        </svg>
      </div>
      <div style="background:#0f172a; border:1px solid #334155; border-radius:16px; padding:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <span style="font-size:13px; font-weight:800; color:#f8fafc;">🌙 7-Day Sleep Hours &amp; Resting HR</span>
          <span style="font-size:11px; font-weight:700; color:#fb7185;">❤️ Resting BPM</span>
        </div>
        <svg viewBox="0 0 {chart_w} {chart_h}" style="width:100%; height:auto; display:block;">
          {''.join(sleep_bars)}
        </svg>
      </div>
    </div>
    """


def render_watch_dashboard_html(
    conn: Dict[str, Any], history: List[Dict[str, Any]]
) -> str:
    """Render the complete dark-slate Apple Watch Health Dashboard."""
    latest = history[0] if history else None
    step_goal = int(conn.get("step_goal") or 10000)
    sleep_goal = float(conn.get("sleep_goal_hrs") or 7.5)
    connected = bool(conn.get("connected"))
    device = escape(conn.get("device_name") or "Apple Watch Series 10")
    method = escape(conn.get("sync_method") or "Apple Shortcuts Live Sync")
    last_sync = escape((conn.get("last_synced_at") or "Never").replace("T", " ")[:19])

    status_pill = (
        '<span style="padding:6px 13px; border-radius:999px; background:rgba(16,185,129,0.22); '
        'border:1px solid rgba(52,211,153,0.55); color:#6ee7b7; font-size:12px; font-weight:800;">'
        '● Connected &amp; Syncing</span>'
        if connected
        else '<span style="padding:6px 13px; border-radius:999px; background:rgba(245,158,11,0.2); '
        'border:1px solid rgba(251,191,36,0.55); color:#fcd34d; font-size:12px; font-weight:800;">'
        '○ Not Connected Yet</span>'
    )

    if not latest:
        return f"""
        <div style="border-radius:20px; padding:22px; background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%);
                    border:1px solid #334155; color:#f8fafc; font-family:'Plus Jakarta Sans', system-ui, sans-serif;">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px;">
            <div>
              <div style="font-size:12px; font-weight:800; color:#38bdf8; text-transform:uppercase; letter-spacing:0.06em;">⌚ Apple Watch &amp; Health Studio</div>
              <h3 style="margin:4px 0 0; font-size:21px; font-weight:900; color:#ffffff;">{device}</h3>
            </div>
            {status_pill}
          </div>
          <p style="margin:0; font-size:14px; color:#cbd5e1; line-height:1.55;">
            No Apple Watch data synced yet. Click <strong style="color:#ffffff;">Connect &amp; Sync 7-Day Watch Sample</strong> to test live tracking right away,
            upload your real iPhone <strong style="color:#ffffff;">Apple Health export (.zip / .xml / .json / .csv)</strong>, or connect an automatic <strong style="color:#ffffff;">iPhone Apple Shortcut</strong> below.
          </p>
        </div>
        """

    steps = int(latest["steps"])
    walk_km = float(latest["walking_distance_km"])
    walk_min = float(latest["walking_minutes"])
    active_kcal = float(latest["active_calories"])
    avg_hr = latest.get("avg_heart_rate")
    rhr = latest.get("resting_heart_rate")
    max_hr = latest.get("max_heart_rate")
    sleep_h = float(latest["sleep_hours"])
    deep_h = float(latest["sleep_deep_hrs"])
    rem_h = float(latest["sleep_rem_hrs"])
    core_h = float(latest["sleep_core_hrs"])

    step_pct = min(100.0, (steps / max(1, step_goal)) * 100.0)
    sleep_pct = min(100.0, (sleep_h / max(1.0, sleep_goal)) * 100.0)
    readiness, readiness_lbl, readiness_col = compute_readiness_score(latest, step_goal, sleep_goal)

    # Sleep stages percentages
    s_sum = max(0.01, deep_h + rem_h + core_h)
    deep_w = int(round((deep_h / s_sum) * 100))
    rem_w = int(round((rem_h / s_sum) * 100))
    core_w = max(0, 100 - deep_w - rem_w)

    hr_avg_txt = f"{avg_hr:.0f}" if avg_hr is not None else "--"
    hr_rest_txt = f"{rhr:.0f}" if rhr is not None else "--"
    hr_max_txt = f"{max_hr:.0f}" if max_hr is not None else "--"

    return f"""
    <div style="border-radius:20px; padding:20px; background:linear-gradient(135deg,#0b1120 0%,#111827 55%,#0f172a 100%);
                border:1px solid #334155; color:#f8fafc; font-family:'Plus Jakarta Sans', system-ui, sans-serif;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:16px;">
        <div>
          <div style="font-size:11.5px; font-weight:800; color:#38bdf8; text-transform:uppercase; letter-spacing:0.06em;">
            ⌚ {device} · {method}
          </div>
          <h3 style="margin:3px 0 0; font-size:21px; font-weight:900; color:#ffffff;">
            Latest Health Snapshot ({escape(latest['metric_date'])})
          </h3>
          <div style="font-size:12px; color:#94a3b8; margin-top:2px;">
            Source: {escape(latest['source'])} · Last synced: {last_sync} UTC
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          {status_pill}
          <span style="padding:6px 13px; border-radius:999px; background:{readiness_col}; color:#ffffff; font-size:12px; font-weight:800;">
            Readiness {readiness}% · {escape(readiness_lbl)}
          </span>
        </div>
      </div>

      <!-- 4 Apple Watch Metric Cards -->
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(235px, 1fr)); gap:12px;">
        <!-- Steps & Walking -->
        <div style="background:#1e293b; border:1px solid #334155; border-radius:16px; padding:14px; display:flex; align-items:center; gap:14px;">
          {_ring_svg(step_pct, '#10b981', '#0f172a', f'{int(round(step_pct))}%', 'STEPS')}
          <div>
            <div style="font-size:11px; font-weight:800; color:#34d399; text-transform:uppercase;">👟 Steps &amp; Walking</div>
            <div style="font-size:24px; font-weight:900; color:#ffffff; line-height:1.15;">{steps:,}</div>
            <div style="font-size:12px; color:#cbd5e1; margin-top:3px;">Goal: {step_goal:,} steps</div>
            <div style="font-size:12px; color:#94a3b8; margin-top:2px;">🚶 {walk_km:.2f} km · {walk_min:.0f} min walk</div>
          </div>
        </div>

        <!-- Heart Rate -->
        <div style="background:#1e293b; border:1px solid #334155; border-radius:16px; padding:14px; display:flex; align-items:center; gap:14px;">
          {_ring_svg(min(100.0, (float(avg_hr or 72) / 180.0) * 100.0), '#f43f5e', '#0f172a', hr_avg_txt, 'AVG BPM')}
          <div>
            <div style="font-size:11px; font-weight:800; color:#fb7185; text-transform:uppercase;">❤️ Heart Rate</div>
            <div style="font-size:24px; font-weight:900; color:#ffffff; line-height:1.15;">{hr_avg_txt} <span style="font-size:13px; color:#94a3b8;">bpm</span></div>
            <div style="font-size:12px; color:#cbd5e1; margin-top:3px;">Resting: <strong style="color:#34d399;">{hr_rest_txt} bpm</strong></div>
            <div style="font-size:12px; color:#94a3b8; margin-top:2px;">Peak workout HR: <strong style="color:#fbbf24;">{hr_max_txt} bpm</strong></div>
          </div>
        </div>

        <!-- Sleep Analysis -->
        <div style="background:#1e293b; border:1px solid #334155; border-radius:16px; padding:14px; display:flex; align-items:center; gap:14px;">
          {_ring_svg(sleep_pct, '#818cf8', '#0f172a', f'{sleep_h:.1f}h', 'SLEEP')}
          <div style="flex:1;">
            <div style="font-size:11px; font-weight:800; color:#a5b4fc; text-transform:uppercase;">🌙 Sleep Tracking</div>
            <div style="font-size:24px; font-weight:900; color:#ffffff; line-height:1.15;">{sleep_h:.1f} <span style="font-size:13px; color:#94a3b8;">/ {sleep_goal:g}h</span></div>
            <div style="display:flex; height:8px; border-radius:999px; overflow:hidden; background:#0f172a; margin:6px 0;">
              <div style="width:{deep_w}%; background:#4f46e5;"></div>
              <div style="width:{rem_w}%; background:#c084fc;"></div>
              <div style="width:{core_w}%; background:#38bdf8;"></div>
            </div>
            <div style="font-size:11px; color:#cbd5e1;">Deep {deep_h:.1f}h · REM {rem_h:.1f}h · Core {core_h:.1f}h</div>
          </div>
        </div>

        <!-- Active Energy & Readiness -->
        <div style="background:#1e293b; border:1px solid #334155; border-radius:16px; padding:14px; display:flex; align-items:center; gap:14px;">
          {_ring_svg(readiness, '#f97316', '#0f172a', f'{readiness}%', 'READY')}
          <div>
            <div style="font-size:11px; font-weight:800; color:#fb923c; text-transform:uppercase;">🔥 Move &amp; Recovery</div>
            <div style="font-size:24px; font-weight:900; color:#ffffff; line-height:1.15;">{active_kcal:,.0f} <span style="font-size:13px; color:#94a3b8;">kcal</span></div>
            <div style="font-size:12px; color:#cbd5e1; margin-top:3px;">Active Energy Burned</div>
            <div style="font-size:12px; color:#a3e635; margin-top:2px; font-weight:700;">{escape(readiness_lbl)}</div>
          </div>
        </div>
      </div>

      {_seven_day_svg_charts(history, step_goal)}
    </div>
    """


def build_watch_history_rows(history: List[Dict[str, Any]]) -> List[List[str]]:
    rows: List[List[str]] = []
    for m in history:
        hr_str = (
            f"{m['avg_heart_rate']:.0f} / {m['resting_heart_rate']:.0f} / {m['max_heart_rate']:.0f}"
            if m["avg_heart_rate"] is not None and m["resting_heart_rate"] is not None and m["max_heart_rate"] is not None
            else (f"{m['avg_heart_rate']:.0f} bpm" if m["avg_heart_rate"] is not None else "—")
        )
        rows.append(
            [
                m["metric_date"],
                f"{int(m['steps']):,}",
                f"{m['walking_distance_km']:.2f} km ({m['walking_minutes']:.0f}m)",
                hr_str,
                f"{m['sleep_hours']:.1f}h (D:{m['sleep_deep_hrs']:.1f} R:{m['sleep_rem_hrs']:.1f})",
                f"{m['active_calories']:.0f} kcal",
                m["source"],
            ]
        )
    return rows


def render_watch_connection_banner_html(
    conn: Dict[str, Any], watch_token: str = "", base_url: str = ""
) -> str:
    """Render an unmistakable top Connection Status + Live Bluetooth & Wi-Fi Sync card."""
    connected = bool(conn.get("connected"))
    device = escape(conn.get("device_name") or "Apple Watch Series 10")
    method = escape(conn.get("sync_method") or "Apple Shortcuts Live Sync (Recommended)")
    last_sync = escape((conn.get("last_synced_at") or "Not synced yet").replace("T", " ")[:19])
    endpoint = escape((base_url.rstrip("/") if base_url else "") + "/gradio_api/call/apple_watch_sync")

    if connected:
        badge = (
            '<span style="display:inline-flex;align-items:center;gap:7px;padding:7px 14px;border-radius:999px;'
            'background:rgba(16,185,129,0.22);border:1.5px solid #34d399;color:#6ee7b7;font-size:13px;font-weight:900;">'
            '<span style="width:10px;height:10px;border-radius:50%;background:#34d399;box-shadow:0 0 10px #34d399;"></span>'
            'APPLE WATCH CONNECTED</span>'
        )
        border_col = "#10b981"
        sub_txt = f"Device: <strong style='color:#ffffff;'>{device}</strong> · Mode: <strong style='color:#e2e8f0;'>{method}</strong> · Last Sync: <strong style='color:#6ee7b7;'>{last_sync} UTC</strong>"
    else:
        badge = (
            '<span style="display:inline-flex;align-items:center;gap:7px;padding:7px 14px;border-radius:999px;'
            'background:rgba(245,158,11,0.20);border:1.5px solid #fbbf24;color:#fde68a;font-size:13px;font-weight:900;">'
            '<span style="width:10px;height:10px;border-radius:50%;background:#fbbf24;"></span>'
            'WATCH NOT CONNECTED YET</span>'
        )
        border_col = "#f59e0b"
        sub_txt = (
            "Choose a connection method below: <strong style='color:#ffffff;'>🔵 Live Bluetooth Heartbeat</strong> (Chrome + HeartCast/BLE Strap), "
            "<strong style='color:#ffffff;'>📡 Wi-Fi iPhone Shortcut</strong> (Auto Sleep/Steps/HR), or "
            "<strong style='color:#ffffff;'>📥 Apple Health Upload</strong>."
        )

    return f"""
    <div style="border-radius:18px; padding:18px 20px; margin-bottom:12px;
                background:linear-gradient(135deg,#0f172a 0%,#172554 55%,#0f172a 100%);
                border:1.5px solid {border_col}; color:#f8fafc;
                font-family:'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;">
        <div>
          <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:6px;">
            {badge}
            <span style="padding:5px 11px; border-radius:999px; background:rgba(56,189,248,0.16); border:1px solid rgba(56,189,248,0.45); color:#7dd3fc; font-size:11.5px; font-weight:700;">
              📡 Wi-Fi Endpoint Ready
            </span>
            <span style="padding:5px 11px; border-radius:999px; background:rgba(99,102,241,0.2); border:1px solid rgba(129,140,248,0.5); color:#c7d2fe; font-size:11.5px; font-weight:700;">
              🔵 Web Bluetooth HR Ready (Chrome)
            </span>
          </div>
          <div style="font-size:13.5px; color:#cbd5e1; line-height:1.5;">{sub_txt}</div>
        </div>

        <!-- Live Bluetooth BPM Telemetry Tile (updated directly by Web Bluetooth in Chrome) -->
        <div id="mf-ble-status-box" style="min-width:255px; padding:12px 16px; border-radius:14px;
                    background:#0b1120; border:1px solid #334155;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
            <span style="font-size:11px; font-weight:800; color:#94a3b8; text-transform:uppercase;">🔵 Bluetooth Live HR</span>
            <span id="mf-ble-state-pill" style="font-size:11px; font-weight:800; color:#fbbf24;">Standby</span>
          </div>
          <div style="display:flex; align-items:baseline; gap:6px; margin-top:4px;">
            <span id="mf-ble-bpm-value" style="font-size:30px; font-weight:900; color:#fb7185; line-height:1;">--</span>
            <span style="font-size:13px; font-weight:700; color:#94a3b8;">BPM</span>
          </div>
          <div id="mf-ble-device-name" style="font-size:11.5px; color:#cbd5e1; margin-top:2px;">Click "Pair Bluetooth Heart Rate" below</div>
          <div id="mf-ble-stats" style="font-size:11px; color:#64748b; margin-top:2px;">Works with Apple Watch (HeartCast) &amp; BLE straps</div>
        </div>
      </div>

      <div style="margin-top:12px; padding:9px 12px; border-radius:10px; background:rgba(15,23,42,0.75); border:1px solid #334155;
                  display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; font-size:12px;">
        <span style="color:#94a3b8;">📡 <strong style="color:#ffffff;">iPhone Wi-Fi Sync URL:</strong>
          <code style="color:#a3e635; background:#1e293b; padding:2px 6px; border-radius:5px;">{endpoint}</code>
        </span>
        <span style="color:#94a3b8;">🔑 <strong style="color:#ffffff;">Token:</strong>
          <code style="color:#6ee7b7; background:#1e293b; padding:2px 6px; border-radius:5px;">{escape(watch_token or 'Sign in to view')}</code>
        </span>
      </div>
    </div>
    """


def build_shortcut_setup_html(watch_token: str, base_url: str = "") -> str:
    """Render the iPhone Apple Shortcuts live sync instructions & personal token."""
    tok = escape(watch_token or "Sign in to generate token")
    full_endpoint = escape(
        (base_url.rstrip("/") if base_url else "https://<your-live-mfitness-url>") + "/gradio_api/call/apple_watch_sync"
    )
    sample_json = (
        '{"data": ["'
        + (watch_token or "YOUR_TOKEN")
        + '", "{\\"date\\": \\"2026-12-31\\", \\"steps\\": 9850, \\"walking_distance_km\\": 7.4, '
        '\\"walking_minutes\\": 72, \\"avg_heart_rate\\": 75, \\"resting_heart_rate\\": 57, '
        '\\"max_heart_rate\\": 148, \\"sleep_hours\\": 7.8, \\"sleep_deep_hrs\\": 1.7, '
        '\\"sleep_rem_hrs\\": 1.9, \\"sleep_core_hrs\\": 4.2, \\"active_calories\\": 580, '
        '\\"device_name\\": \\"Apple Watch Series 10\\"}"]}'
    )
    return f"""
    <div style="border-radius:16px; padding:16px; background:#0f172a; border:1px solid #334155;
                color:#e2e8f0; font-family:'Plus Jakarta Sans', system-ui, sans-serif; font-size:13px; line-height:1.55;">
      <div style="font-size:14px; font-weight:800; color:#38bdf8; margin-bottom:6px;">
        📱 How Real Apple Watch Sync Works Over Wi-Fi &amp; Bluetooth
      </div>
      <p style="margin:0 0 10px; color:#cbd5e1;">
        Apple keeps HealthKit on-device (browsers cannot pair directly with Apple Watch HealthKit). M-fitness gives you
        <strong style="color:#ffffff;">three real ways</strong> to connect your Apple Watch:
      </p>
      <ol style="margin:0 0 12px; padding-left:20px; color:#e2e8f0;">
        <li style="color:#e2e8f0; margin-bottom:6px;"><strong style="color:#ffffff;">🔵 Live Bluetooth Heartbeat (Real-Time BPM in Chrome):</strong> Install the free <em style="color:#f8fafc;">HeartCast</em> or <em style="color:#f8fafc;">ECHO</em> app on Apple Watch (or wear any Bluetooth HR strap), then click <strong style="color:#ffffff;">Pair Bluetooth Heart Rate</strong> above to stream live BPM right into M-fitness.</li>
        <li style="color:#e2e8f0; margin-bottom:6px;"><strong style="color:#ffffff;">📡 Automatic iPhone Shortcut over Wi-Fi/5G (Daily Sleep, Steps, Walking &amp; HR):</strong> Open the Apple <em style="color:#f8fafc;">Shortcuts</em> app on iPhone → create a daily automation → read <em style="color:#f8fafc;">Steps, Walking Distance, Heart Rate, Resting HR, Active Energy &amp; Sleep</em> → POST JSON to <code style="color:#a3e635; background:#1e293b; padding:1px 5px; border-radius:4px;">{full_endpoint}</code>.</li>
        <li style="color:#e2e8f0;"><strong style="color:#ffffff;">📥 Apple Health Export Upload:</strong> On iPhone open <em style="color:#f8fafc;">Health App → Profile → Export All Health Data</em>, then upload <code style="color:#a3e635; background:#1e293b; padding:1px 5px; border-radius:4px;">export.zip</code> / <code style="color:#a3e635; background:#1e293b; padding:1px 5px; border-radius:4px;">export.xml</code> (or <code style="color:#a3e635; background:#1e293b; padding:1px 5px; border-radius:4px;">.json</code> / <code style="color:#a3e635; background:#1e293b; padding:1px 5px; border-radius:4px;">.csv</code>) directly here.</li>
      </ol>
      <div style="background:#1e293b; border:1px solid #475569; border-radius:10px; padding:10px 12px; margin-bottom:8px;">
        <div style="font-size:11px; font-weight:700; color:#94a3b8; text-transform:uppercase;">Your Private Apple Watch Sync Token</div>
        <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; color:#6ee7b7; word-break:break-all; margin-top:3px;">{tok}</div>
      </div>
      <div style="background:#1e293b; border:1px solid #475569; border-radius:10px; padding:10px 12px;">
        <div style="font-size:11px; font-weight:700; color:#94a3b8; text-transform:uppercase;">POST Body for iPhone Shortcuts ({full_endpoint})</div>
        <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; color:#cbd5e1; word-break:break-all; margin-top:3px;">{escape(sample_json)}</div>
      </div>
    </div>
    """


def sync_latest_watch_to_personal_guide(user_id: Optional[str] = None) -> str:
    """Copy the latest Apple Watch sleep hours & walking minutes into today's Personal Guide check-in."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    set_current_user_id(uid)
    latest = get_latest_health_metric(uid)
    if not latest:
        return "No Apple Watch metrics found yet. Sync or log Apple Watch data first."
    plan = get_active_training_plan(uid)
    if not plan:
        return (
            f"Latest Apple Watch data ready ({latest['sleep_hours']:.1f}h sleep, {latest['walking_minutes']:.0f} min walking). "
            "Generate a plan in **Personal Guide Training** first to auto-sync into your nightly report."
        )

    today_iso = date.today().isoformat()
    day_num = 1
    for d in plan["days"]:
        if d["date"] == today_iso:
            day_num = int(d["day_number"])
            break
    day_obj = plan["days"][day_num - 1]
    checkins = get_plan_checkins(int(plan["id"]))
    ci = checkins.get(day_num) or {}

    note_prefix = (ci.get("notes") or "").strip()
    watch_note = (
        f"[Apple Watch {latest['metric_date']}: {int(latest['steps']):,} steps, "
        f"{latest['walking_distance_km']:.1f} km, {latest['sleep_hours']:.1f}h sleep, "
        f"RHR {latest['resting_heart_rate'] or '--'} bpm]"
    )
    merged_note = f"{note_prefix} {watch_note}".strip() if watch_note not in note_prefix else note_prefix

    upsert_daily_checkin(
        plan_id=int(plan["id"]),
        day_number=day_num,
        checkin_date=day_obj["date"],
        completed_exercises=list(ci.get("completed_exercises") or []),
        completed_meals=list(ci.get("completed_meals") or []),
        actual_protein_g=ci.get("actual_protein_g") if ci.get("actual_protein_g") is not None else float(day_obj["target_protein_g"]),
        actual_calories=ci.get("actual_calories") if ci.get("actual_calories") is not None else float(day_obj["target_calories"]),
        actual_water_l=ci.get("actual_water_l") if ci.get("actual_water_l") is not None else float(day_obj["target_water_l"]),
        sleep_hours=float(latest["sleep_hours"]),
        cardio_minutes=float(latest["walking_minutes"]),
        notes=merged_note,
    )
    return (
        f"✅ Synced Apple Watch (**{latest['sleep_hours']:.1f}h sleep**, **{latest['walking_minutes']:.0f} min walking**, "
        f"**{int(latest['steps']):,} steps**) into **Personal Guide Day {day_num}**!"
    )
