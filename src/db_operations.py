from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
import sqlite3
import tempfile
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = os.environ.get("FITNESS_DB_PATH", "fitness.db")

_CURRENT_USER_ID: ContextVar[str] = ContextVar("mfitness_user_id", default="default")


def set_current_user_id(user_id: Optional[str]) -> str:
    """Bind the active request's private user_id (defaults to 'default')."""
    cleaned = (user_id or "").strip()[:64] or "default"
    _CURRENT_USER_ID.set(cleaned)
    return cleaned


def get_current_user_id() -> str:
    return _CURRENT_USER_ID.get()


def _resolve_db_path() -> str:
    """Return a writable SQLite path (falls back to temp dir if configured path isn't writable)."""
    global DB_PATH
    target = os.environ.get("FITNESS_DB_PATH") or DB_PATH or "fitness.db"
    parent = os.path.dirname(target)
    try:
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Quick writability check if file/dir exists
        if parent and not os.access(parent, os.W_OK):
            raise PermissionError(parent)
        DB_PATH = target
        return DB_PATH
    except OSError:
        fallback = os.path.join(tempfile.gettempdir(), "mfitness_data", "fitness.db")
        os.makedirs(os.path.dirname(fallback), exist_ok=True)
        DB_PATH = fallback
        return DB_PATH


@contextmanager
def get_conn():
    """Get a database connection."""
    db_file = _resolve_db_path()
    conn = sqlite3.connect(db_file)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, col: str, ddl: str) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def init_db():
    """Initialize the database and apply backward-compatible multi-user migrations."""
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                workout_date TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workout_id INTEGER NOT NULL,
                exercise_name TEXT NOT NULL,
                set_number INTEGER NOT NULL,
                reps INTEGER,
                weight REAL,
                duration_minutes REAL,
                distance_km REAL,
                notes TEXT,
                FOREIGN KEY(workout_id) REFERENCES workouts(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                goal TEXT NOT NULL,
                diet_type TEXT NOT NULL,
                duration_days INTEGER NOT NULL,
                weight_kg REAL NOT NULL,
                height_cm REAL NOT NULL,
                age INTEGER NOT NULL,
                level TEXT NOT NULL,
                focus_area TEXT NOT NULL,
                report_time TEXT NOT NULL,
                start_date TEXT NOT NULL,
                target_calories INTEGER NOT NULL,
                target_protein_g INTEGER NOT NULL,
                target_carbs_g INTEGER NOT NULL,
                target_fats_g INTEGER NOT NULL,
                target_water_l REAL NOT NULL,
                plan_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id INTEGER NOT NULL,
                day_number INTEGER NOT NULL,
                checkin_date TEXT NOT NULL,
                completed_exercises_json TEXT NOT NULL,
                completed_meals_json TEXT NOT NULL,
                actual_protein_g REAL,
                actual_calories REAL,
                actual_water_l REAL,
                sleep_hours REAL,
                cardio_minutes REAL,
                notes TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(plan_id, day_number),
                FOREIGN KEY(plan_id) REFERENCES training_plans(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                session_token TEXT,
                watch_sync_token TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watch_connections (
                user_id TEXT PRIMARY KEY,
                connected INTEGER NOT NULL DEFAULT 0,
                device_name TEXT NOT NULL DEFAULT 'Apple Watch Series 10',
                sync_method TEXT NOT NULL DEFAULT 'Apple Shortcuts Live Sync (Recommended)',
                step_goal INTEGER NOT NULL DEFAULT 10000,
                sleep_goal_hrs REAL NOT NULL DEFAULT 7.5,
                last_synced_at TEXT,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS health_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                metric_date TEXT NOT NULL,
                steps INTEGER NOT NULL DEFAULT 0,
                walking_distance_km REAL NOT NULL DEFAULT 0.0,
                walking_minutes REAL NOT NULL DEFAULT 0.0,
                active_calories REAL NOT NULL DEFAULT 0.0,
                avg_heart_rate REAL,
                resting_heart_rate REAL,
                max_heart_rate REAL,
                sleep_hours REAL NOT NULL DEFAULT 0.0,
                sleep_deep_hrs REAL NOT NULL DEFAULT 0.0,
                sleep_rem_hrs REAL NOT NULL DEFAULT 0.0,
                sleep_core_hrs REAL NOT NULL DEFAULT 0.0,
                source TEXT NOT NULL DEFAULT 'Apple Watch',
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, metric_date)
            )
        """)
        # Backward-compatible migration for existing local fitness.db files
        _ensure_column(conn, "workouts", "user_id", "TEXT NOT NULL DEFAULT 'default'")
        _ensure_column(conn, "training_plans", "user_id", "TEXT NOT NULL DEFAULT 'default'")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_workouts_user ON workouts(user_id, id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plans_user ON training_plans(user_id, id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_health_user_date ON health_metrics(user_id, metric_date DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_session ON users(session_token)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_watch_token ON users(watch_sync_token)")


def create_workout(
    workout_date: str, notes: str = "", user_id: Optional[str] = None
) -> int:
    """Create a new workout scoped to the active user."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO workouts (user_id, workout_date, notes, created_at) VALUES (?, ?, ?, ?)",
            (uid, workout_date, notes or None, created_at),
        )
        return int(cur.lastrowid)


def add_sets(
    workout_id: int, exercise_name: str, set_rows: List[Dict[str, Any]]
) -> None:
    """Add sets to a workout.

    Args:
        workout_id (int): The workout id.
        exercise_name (str): The name of the exercise.
        set_rows (List[Dict[str, Any]]): The list of sets to add to the workout.

    Returns:
        None
    """
    with get_conn() as conn:
        for i, s in enumerate(set_rows, start=1):
            conn.execute(
                """
                INSERT INTO sets (
                    workout_id, exercise_name, set_number, reps, weight, duration_minutes, distance_km, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workout_id,
                    exercise_name,
                    int(s.get("set_number", i)),
                    s.get("reps"),
                    s.get("weight"),
                    s.get("duration_minutes"),
                    s.get("distance_km"),
                    s.get("notes"),
                ),
            )


def get_exercise_series(
    exercise_name: str, limit: int = 200, user_id: Optional[str] = None
) -> list:
    """Get an exercise series for a given exercise scoped to the active user."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT w.workout_date, s.reps, s.weight, s.duration_minutes, s.distance_km
            FROM sets s
            JOIN workouts w ON w.id = s.workout_id
            WHERE w.user_id = ? AND lower(s.exercise_name) = lower(?)
            ORDER BY w.workout_date ASC, s.set_number ASC
            LIMIT ?
            """,
            (uid, exercise_name, limit),
        ).fetchall()
    return rows


def get_last_workout_with_sets(
    user_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Get the last workout with its sets scoped to the active user."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        workout_row = conn.execute(
            """
            SELECT id, workout_date, notes, created_at
            FROM workouts
            WHERE user_id = ?
            ORDER BY id DESC, created_at DESC
            LIMIT 1
            """,
            (uid,),
        ).fetchone()

        if not workout_row:
            return None, []

        workout = {
            "id": workout_row[0],
            "workout_date": workout_row[1],
            "notes": workout_row[2],
            "created_at": workout_row[3],
        }

        sets_rows = conn.execute(
            """
            SELECT exercise_name, set_number, reps, weight, duration_minutes, distance_km, notes
            FROM sets
            WHERE workout_id = ?
            ORDER BY id ASC
            """,
            (workout["id"],),
        ).fetchall()

    sets = [
        {
            "exercise_name": row[0],
            "set_number": row[1],
            "reps": row[2],
            "weight": row[3],
            "duration_minutes": row[4],
            "distance_km": row[5],
            "notes": row[6],
        }
        for row in sets_rows
    ]
    return workout, sets


def delete_last_workout_with_sets(
    user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Delete the active user's most recent workout and its sets."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        workout_row = conn.execute(
            """
            SELECT id, workout_date, notes, created_at
            FROM workouts
            WHERE user_id = ?
            ORDER BY id DESC, created_at DESC
            LIMIT 1
            """,
            (uid,),
        ).fetchone()

        if not workout_row:
            return None

        workout_id = int(workout_row[0])
        set_count_row = conn.execute(
            "SELECT COUNT(*) FROM sets WHERE workout_id = ?",
            (workout_id,),
        ).fetchone()
        set_count = int(set_count_row[0]) if set_count_row else 0

        conn.execute("DELETE FROM workouts WHERE id = ?", (workout_id,))

    return {
        "id": workout_id,
        "workout_date": workout_row[1],
        "notes": workout_row[2],
        "created_at": workout_row[3],
        "deleted_sets": set_count,
    }


def save_training_plan(
    plan_record: Dict[str, Any], user_id: Optional[str] = None
) -> int:
    """Persist a generated personal training & diet plan for the active user."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_plans (
                user_id, goal, diet_type, duration_days, weight_kg, height_cm, age,
                level, focus_area, report_time, start_date,
                target_calories, target_protein_g, target_carbs_g,
                target_fats_g, target_water_l, plan_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                plan_record["goal"],
                plan_record["diet_type"],
                int(plan_record["duration_days"]),
                float(plan_record["weight_kg"]),
                float(plan_record["height_cm"]),
                int(plan_record["age"]),
                plan_record["level"],
                plan_record["focus_area"],
                plan_record["report_time"],
                plan_record["start_date"],
                int(plan_record["target_calories"]),
                int(plan_record["target_protein_g"]),
                int(plan_record["target_carbs_g"]),
                int(plan_record["target_fats_g"]),
                float(plan_record["target_water_l"]),
                json.dumps(plan_record["days"]),
                created_at,
            ),
        )
        return int(cur.lastrowid)


def get_active_training_plan(
    user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the active user's most recently created personal training plan."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, goal, diet_type, duration_days, weight_kg, height_cm, age,
                   level, focus_area, report_time, start_date,
                   target_calories, target_protein_g, target_carbs_g,
                   target_fats_g, target_water_l, plan_json, created_at
            FROM training_plans
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (uid,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "goal": row[1],
        "diet_type": row[2],
        "duration_days": row[3],
        "weight_kg": row[4],
        "height_cm": row[5],
        "age": row[6],
        "level": row[7],
        "focus_area": row[8],
        "report_time": row[9],
        "start_date": row[10],
        "target_calories": row[11],
        "target_protein_g": row[12],
        "target_carbs_g": row[13],
        "target_fats_g": row[14],
        "target_water_l": row[15],
        "days": json.loads(row[16]),
        "created_at": row[17],
    }


def upsert_daily_checkin(
    plan_id: int,
    day_number: int,
    checkin_date: str,
    completed_exercises: List[str],
    completed_meals: List[str],
    actual_protein_g: Optional[float],
    actual_calories: Optional[float],
    actual_water_l: Optional[float],
    sleep_hours: Optional[float],
    cardio_minutes: Optional[float],
    notes: str = "",
) -> None:
    """Create or update the daily workout & diet check-in for a plan day."""
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO daily_checkins (
                plan_id, day_number, checkin_date,
                completed_exercises_json, completed_meals_json,
                actual_protein_g, actual_calories, actual_water_l,
                sleep_hours, cardio_minutes, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id, day_number) DO UPDATE SET
                checkin_date = excluded.checkin_date,
                completed_exercises_json = excluded.completed_exercises_json,
                completed_meals_json = excluded.completed_meals_json,
                actual_protein_g = excluded.actual_protein_g,
                actual_calories = excluded.actual_calories,
                actual_water_l = excluded.actual_water_l,
                sleep_hours = excluded.sleep_hours,
                cardio_minutes = excluded.cardio_minutes,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (
                int(plan_id),
                int(day_number),
                checkin_date,
                json.dumps(completed_exercises or []),
                json.dumps(completed_meals or []),
                actual_protein_g,
                actual_calories,
                actual_water_l,
                sleep_hours,
                cardio_minutes,
                (notes or "").strip() or None,
                updated_at,
            ),
        )


def get_plan_checkins(plan_id: int) -> Dict[int, Dict[str, Any]]:
    """Return all saved daily check-ins for a plan keyed by day_number."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT day_number, checkin_date, completed_exercises_json, completed_meals_json,
                   actual_protein_g, actual_calories, actual_water_l,
                   sleep_hours, cardio_minutes, notes, updated_at
            FROM daily_checkins
            WHERE plan_id = ?
            ORDER BY day_number ASC
            """,
            (int(plan_id),),
        ).fetchall()
    result: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        result[int(row[0])] = {
            "day_number": int(row[0]),
            "checkin_date": row[1],
            "completed_exercises": json.loads(row[2] or "[]"),
            "completed_meals": json.loads(row[3] or "[]"),
            "actual_protein_g": row[4],
            "actual_calories": row[5],
            "actual_water_l": row[6],
            "sleep_hours": row[7],
            "cardio_minutes": row[8],
            "notes": row[9] or "",
            "updated_at": row[10],
        }
    return result


def upsert_watch_connection(
    connected: bool,
    device_name: str = "Apple Watch Series 10",
    sync_method: str = "Apple Shortcuts Live Sync (Recommended)",
    step_goal: int = 10000,
    sleep_goal_hrs: float = 7.5,
    last_synced_at: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update the active user's Apple Watch connection state."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sync_ts = last_synced_at or (now_iso if connected else None)
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT last_synced_at FROM watch_connections WHERE user_id = ?", (uid,)
        ).fetchone()
        if sync_ts is None and existing:
            sync_ts = existing[0]
        conn.execute(
            """
            INSERT INTO watch_connections (
                user_id, connected, device_name, sync_method,
                step_goal, sleep_goal_hrs, last_synced_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                connected = excluded.connected,
                device_name = excluded.device_name,
                sync_method = excluded.sync_method,
                step_goal = excluded.step_goal,
                sleep_goal_hrs = excluded.sleep_goal_hrs,
                last_synced_at = COALESCE(excluded.last_synced_at, watch_connections.last_synced_at),
                updated_at = excluded.updated_at
            """,
            (
                uid,
                1 if connected else 0,
                (device_name or "Apple Watch Series 10").strip()[:80],
                (sync_method or "Apple Shortcuts Live Sync (Recommended)").strip()[:80],
                max(1000, min(50000, int(step_goal or 10000))),
                max(4.0, min(12.0, float(sleep_goal_hrs or 7.5))),
                sync_ts,
                now_iso,
            ),
        )
    return get_watch_connection(uid)


def get_watch_connection(user_id: Optional[str] = None) -> Dict[str, Any]:
    """Return the active user's Apple Watch connection settings."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT connected, device_name, sync_method, step_goal, sleep_goal_hrs, last_synced_at, updated_at
            FROM watch_connections
            WHERE user_id = ?
            """,
            (uid,),
        ).fetchone()
    if not row:
        return {
            "user_id": uid,
            "connected": False,
            "device_name": "Apple Watch Series 10",
            "sync_method": "Apple Shortcuts Live Sync (Recommended)",
            "step_goal": 10000,
            "sleep_goal_hrs": 7.5,
            "last_synced_at": None,
            "updated_at": None,
        }
    return {
        "user_id": uid,
        "connected": bool(row[0]),
        "device_name": row[1],
        "sync_method": row[2],
        "step_goal": int(row[3]),
        "sleep_goal_hrs": float(row[4]),
        "last_synced_at": row[5],
        "updated_at": row[6],
    }


def upsert_health_metric(
    metric_date: str,
    steps: int = 0,
    walking_distance_km: float = 0.0,
    walking_minutes: float = 0.0,
    active_calories: float = 0.0,
    avg_heart_rate: Optional[float] = None,
    resting_heart_rate: Optional[float] = None,
    max_heart_rate: Optional[float] = None,
    sleep_hours: float = 0.0,
    sleep_deep_hrs: float = 0.0,
    sleep_rem_hrs: float = 0.0,
    sleep_core_hrs: float = 0.0,
    source: str = "Apple Watch",
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update one day's Apple Watch health telemetry for the active user."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO health_metrics (
                user_id, metric_date, steps, walking_distance_km, walking_minutes,
                active_calories, avg_heart_rate, resting_heart_rate, max_heart_rate,
                sleep_hours, sleep_deep_hrs, sleep_rem_hrs, sleep_core_hrs,
                source, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, metric_date) DO UPDATE SET
                steps = excluded.steps,
                walking_distance_km = excluded.walking_distance_km,
                walking_minutes = excluded.walking_minutes,
                active_calories = excluded.active_calories,
                avg_heart_rate = excluded.avg_heart_rate,
                resting_heart_rate = excluded.resting_heart_rate,
                max_heart_rate = excluded.max_heart_rate,
                sleep_hours = excluded.sleep_hours,
                sleep_deep_hrs = excluded.sleep_deep_hrs,
                sleep_rem_hrs = excluded.sleep_rem_hrs,
                sleep_core_hrs = excluded.sleep_core_hrs,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (
                uid,
                metric_date,
                max(0, int(round(steps or 0))),
                round(max(0.0, float(walking_distance_km or 0.0)), 2),
                round(max(0.0, float(walking_minutes or 0.0)), 1),
                round(max(0.0, float(active_calories or 0.0)), 1),
                round(float(avg_heart_rate), 1) if avg_heart_rate is not None else None,
                round(float(resting_heart_rate), 1) if resting_heart_rate is not None else None,
                round(float(max_heart_rate), 1) if max_heart_rate is not None else None,
                round(max(0.0, float(sleep_hours or 0.0)), 2),
                round(max(0.0, float(sleep_deep_hrs or 0.0)), 2),
                round(max(0.0, float(sleep_rem_hrs or 0.0)), 2),
                round(max(0.0, float(sleep_core_hrs or 0.0)), 2),
                (source or "Apple Watch").strip()[:60],
                updated_at,
            ),
        )
    rows = get_health_metrics(limit=1, user_id=uid)
    for r in rows:
        if r["metric_date"] == metric_date:
            return r
    return {"metric_date": metric_date, "steps": steps}


def get_health_metrics(
    limit: int = 14, user_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Return recent Apple Watch daily health records sorted newest first."""
    uid = (user_id or get_current_user_id()).strip() or "default"
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT metric_date, steps, walking_distance_km, walking_minutes,
                   active_calories, avg_heart_rate, resting_heart_rate, max_heart_rate,
                   sleep_hours, sleep_deep_hrs, sleep_rem_hrs, sleep_core_hrs,
                   source, updated_at
            FROM health_metrics
            WHERE user_id = ?
            ORDER BY metric_date DESC
            LIMIT ?
            """,
            (uid, int(limit)),
        ).fetchall()
    return [
        {
            "metric_date": r[0],
            "steps": int(r[1] or 0),
            "walking_distance_km": float(r[2] or 0.0),
            "walking_minutes": float(r[3] or 0.0),
            "active_calories": float(r[4] or 0.0),
            "avg_heart_rate": float(r[5]) if r[5] is not None else None,
            "resting_heart_rate": float(r[6]) if r[6] is not None else None,
            "max_heart_rate": float(r[7]) if r[7] is not None else None,
            "sleep_hours": float(r[8] or 0.0),
            "sleep_deep_hrs": float(r[9] or 0.0),
            "sleep_rem_hrs": float(r[10] or 0.0),
            "sleep_core_hrs": float(r[11] or 0.0),
            "source": r[12] or "Apple Watch",
            "updated_at": r[13],
        }
        for r in rows
    ]


def get_latest_health_metric(user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    rows = get_health_metrics(limit=1, user_id=user_id)
    return rows[0] if rows else None


init_db()
