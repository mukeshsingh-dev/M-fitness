import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = os.environ.get("FITNESS_DB_PATH", "fitness.db")


@contextmanager
def get_conn():
    """Get a database connection."""
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Initialize the database."""
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workouts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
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


def create_workout(workout_date: str, notes: str = "") -> int:
    """Create a new workout with a given date and notes.

    Args:
        workout_date (str): The date of the workout.
        notes (str): The notes to add to the workout.

    Returns:
        int: The new workout id.
    """
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO workouts (workout_date, notes, created_at) VALUES (?, ?, ?)",
            (workout_date, notes or None, created_at),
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


def get_exercise_series(exercise_name: str, limit: int = 200) -> list:
    """Get an exercise series for a given exercise.

    Args:
        exercise_name (str): The name of the exercise.
        limit (int): The number of exercise series to get at most.

    Returns:
        list: The exercise series.
    """
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT w.workout_date, s.reps, s.weight, s.duration_minutes, s.distance_km
            FROM sets s
            JOIN workouts w ON w.id = s.workout_id
            WHERE lower(s.exercise_name) = lower(?)
            ORDER BY w.workout_date ASC, s.set_number ASC
            LIMIT ?
            """,
            (exercise_name, limit),
        ).fetchall()
    return rows


def get_last_workout_with_sets() -> Tuple[
    Optional[Dict[str, Any]], List[Dict[str, Any]]
]:
    """Get the last workout with the sets in it.

    Returns:
        Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]: The last workout with the sets in it.
    """
    with get_conn() as conn:
        workout_row = conn.execute(
            """
            SELECT id, workout_date, notes, created_at
            FROM workouts
            ORDER BY id DESC, created_at DESC
            LIMIT 1
            """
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


def delete_last_workout_with_sets() -> Optional[Dict[str, Any]]:
    """Delete the last workout with the sets in it.

    Returns:
        Optional[Dict[str, Any]]: Info about the last workout with the sets in it.
    """
    with get_conn() as conn:
        workout_row = conn.execute(
            """
            SELECT id, workout_date, notes, created_at
            FROM workouts
            ORDER BY id DESC, created_at DESC
            LIMIT 1
            """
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


def save_training_plan(plan_record: Dict[str, Any]) -> int:
    """Persist a generated personal training & diet plan and return its ID."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_plans (
                goal, diet_type, duration_days, weight_kg, height_cm, age,
                level, focus_area, report_time, start_date,
                target_calories, target_protein_g, target_carbs_g,
                target_fats_g, target_water_l, plan_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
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


def get_active_training_plan() -> Optional[Dict[str, Any]]:
    """Return the most recently created personal training plan, if any."""
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, goal, diet_type, duration_days, weight_kg, height_cm, age,
                   level, focus_area, report_time, start_date,
                   target_calories, target_protein_g, target_carbs_g,
                   target_fats_g, target_water_l, plan_json, created_at
            FROM training_plans
            ORDER BY id DESC
            LIMIT 1
            """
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


init_db()
