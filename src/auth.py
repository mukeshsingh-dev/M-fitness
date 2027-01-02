"""User authentication, secure password hashing, and session management for M-fitness."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timezone
from html import escape
from typing import Any, Dict, Optional, Tuple

from db_operations import get_conn, init_db

_PBKDF2_ITERS = 200_000
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

DEMO_EMAIL = "demo@mfitness.app"
DEMO_PASSWORD = "mfitness123"
DEMO_NAME = "Demo Athlete"


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERS,
    )
    return dk.hex()


def _normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def _row_to_user(row: Tuple[Any, ...]) -> Dict[str, Any]:
    return {
        "id": int(row[0]),
        "user_id": f"acct_{int(row[0])}",
        "email": row[1],
        "full_name": row[2],
        "session_token": row[3] or "",
        "watch_sync_token": row[4] or "",
        "created_at": row[5],
        "last_login_at": row[6],
    }


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Create a new M-fitness user account with salted PBKDF2-SHA256 credentials."""
    init_db()
    clean_name = (full_name or "").strip()
    clean_email = _normalize_email(email)
    pwd = password or ""

    if len(clean_name) < 2:
        return None, "Please enter your full name (at least 2 characters)."
    if not _EMAIL_RE.match(clean_email):
        return None, "Please enter a valid email address (for example: alex@example.com)."
    if len(pwd) < 6:
        return None, "Password must be at least 6 characters long."
    if confirm_password is not None and pwd != confirm_password:
        return None, "Passwords do not match. Please re-enter your password."

    salt = secrets.token_hex(16)
    pwd_hash = _hash_password(pwd, salt)
    session_token = f"mfs_{secrets.token_urlsafe(32)}"
    watch_token = f"mfw_{secrets.token_urlsafe(24)}"
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with get_conn() as conn:
        exists = conn.execute(
            "SELECT id FROM users WHERE email = ?", (clean_email,)
        ).fetchone()
        if exists:
            return None, "An account with this email already exists. Please sign in instead."

        cur = conn.execute(
            """
            INSERT INTO users (
                email, full_name, password_hash, salt,
                session_token, watch_sync_token, created_at, last_login_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_email,
                clean_name[:80],
                pwd_hash,
                salt,
                session_token,
                watch_token,
                now_iso,
                now_iso,
            ),
        )
        uid = int(cur.lastrowid)
        row = conn.execute(
            """
            SELECT id, email, full_name, session_token, watch_sync_token, created_at, last_login_at
            FROM users WHERE id = ?
            """,
            (uid,),
        ).fetchone()

    return (_row_to_user(row), None) if row else (None, "Could not create account.")


def authenticate_user(
    email: str, password: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Authenticate an existing M-fitness user and issue a fresh session token."""
    init_db()
    clean_email = _normalize_email(email)
    pwd = password or ""

    if not clean_email or not pwd:
        return None, "Please enter both your email and password."

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, password_hash, salt, watch_sync_token, created_at
            FROM users WHERE email = ?
            """,
            (clean_email,),
        ).fetchone()

        if not row:
            return None, "Invalid email or password. Need an account? Switch to Create Account."

        expected_hash = row[3]
        salt = row[4]
        actual_hash = _hash_password(pwd, salt)
        if not hmac.compare_digest(expected_hash, actual_hash):
            return None, "Invalid email or password."

        session_token = f"mfs_{secrets.token_urlsafe(32)}"
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn.execute(
            "UPDATE users SET session_token = ?, last_login_at = ? WHERE id = ?",
            (session_token, now_iso, int(row[0])),
        )
        updated = conn.execute(
            """
            SELECT id, email, full_name, session_token, watch_sync_token, created_at, last_login_at
            FROM users WHERE id = ?
            """,
            (int(row[0]),),
        ).fetchone()

    return (_row_to_user(updated), None) if updated else (None, "Authentication failed.")


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Look up an active authenticated user from a stored browser session token."""
    tok = (token or "").strip()
    if not tok or not tok.startswith("mfs_"):
        return None
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, session_token, watch_sync_token, created_at, last_login_at
            FROM users WHERE session_token = ?
            """,
            (tok,),
        ).fetchone()
    return _row_to_user(row) if row else None


def logout_session(token: Optional[str]) -> None:
    """Invalidate a user's session token in SQLite."""
    tok = (token or "").strip()
    if not tok:
        return
    init_db()
    with get_conn() as conn:
        conn.execute("UPDATE users SET session_token = NULL WHERE session_token = ?", (tok,))


def get_user_by_watch_token(watch_token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Resolve an authenticated user from their personal Apple Watch sync token."""
    tok = (watch_token or "").strip()
    if not tok or not tok.startswith("mfw_"):
        return None
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, session_token, watch_sync_token, created_at, last_login_at
            FROM users WHERE watch_sync_token = ?
            """,
            (tok,),
        ).fetchone()
    return _row_to_user(row) if row else None


def regenerate_watch_sync_token(user_db_id: int) -> str:
    """Rotate a user's Apple Watch webhook sync token."""
    init_db()
    new_tok = f"mfw_{secrets.token_urlsafe(24)}"
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET watch_sync_token = ? WHERE id = ?",
            (new_tok, int(user_db_id)),
        )
    return new_tok


def ensure_demo_user() -> Dict[str, Any]:
    """Ensure the built-in Demo Athlete account exists and return a fresh session."""
    init_db()
    user, err = authenticate_user(DEMO_EMAIL, DEMO_PASSWORD)
    if user:
        return user
    created, _ = register_user(DEMO_NAME, DEMO_EMAIL, DEMO_PASSWORD, DEMO_PASSWORD)
    if created:
        return created
    # Fallback: authenticate again if created concurrently
    user2, _ = authenticate_user(DEMO_EMAIL, DEMO_PASSWORD)
    assert user2 is not None
    return user2


def render_login_hero_html() -> str:
    """Render the dark athletic welcome banner shown on the M-fitness login page."""
    return """
    <div style="border-radius:22px; padding:26px 28px; margin-bottom:14px;
                background:linear-gradient(135deg, #0f172a 0%, #1e1b4b 48%, #064e3b 100%);
                border:1px solid rgba(148,163,184,0.28);
                box-shadow:0 18px 44px rgba(15,23,42,0.28);
                color:#f8fafc; font-family:'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;">
      <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px;">
        <div>
          <div style="display:inline-flex; align-items:center; gap:8px; padding:4px 12px; border-radius:999px;
                      background:rgba(249,115,22,0.22); border:1px solid rgba(251,146,60,0.55);
                      color:#fdba74; font-size:11.5px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase;">
            🔒 Private Member Studio · M-fitness
          </div>
          <h1 style="margin:10px 0 6px; font-size:30px; font-weight:900; color:#ffffff; letter-spacing:-0.02em;">
            Sign in to Your Personal Fitness &amp; Watch Hub
          </h1>
          <p style="margin:0; font-size:14px; color:#cbd5e1; max-width:720px; line-height:1.5;">
            Your Gemini AI coaching history, 51 slow-motion studio exercises, personalized Veg/Non-Veg plans,
            nightly reports, and <strong style="color:#ffffff;">Apple Watch sleep, heart rate &amp; step metrics</strong> are saved privately to your account.
          </p>
        </div>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:16px;">
        <span style="padding:6px 12px; border-radius:999px; background:rgba(255,255,255,0.09); border:1px solid rgba(255,255,255,0.16); color:#f1f5f9; font-size:12px; font-weight:700;">🤖 Gemini AI + Photo/PDF Upload</span>
        <span style="padding:6px 12px; border-radius:999px; background:rgba(255,255,255,0.09); border:1px solid rgba(255,255,255,0.16); color:#f1f5f9; font-size:12px; font-weight:700;">🏋️ 51 Slow-Motion Exercises</span>
        <span style="padding:6px 12px; border-radius:999px; background:rgba(255,255,255,0.09); border:1px solid rgba(255,255,255,0.16); color:#f1f5f9; font-size:12px; font-weight:700;">🎯 15–90 Day Personal Guide</span>
        <span style="padding:6px 12px; border-radius:999px; background:rgba(16,185,129,0.22); border:1px solid rgba(52,211,153,0.5); color:#6ee7b7; font-size:12px; font-weight:700;">⌚ Apple Watch Sleep, HR &amp; Steps</span>
      </div>
    </div>
    """


def render_account_bar_html(
    user: Optional[Dict[str, Any]], watch_conn: Optional[Dict[str, Any]] = None
) -> str:
    """Render the signed-in member bar shown at the top of the unlocked app."""
    if not user:
        return ""
    name = escape(user.get("full_name", "Athlete"))
    email = escape(user.get("email", ""))
    connected = bool((watch_conn or {}).get("connected"))
    device = escape((watch_conn or {}).get("device_name", "Apple Watch"))
    if connected:
        watch_badge = (
            f'<span style="padding:5px 12px; border-radius:999px; background:rgba(16,185,129,0.24); '
            f'border:1px solid rgba(52,211,153,0.65); color:#6ee7b7; font-size:12px; font-weight:800;">'
            f'⌚ {device} Connected</span>'
        )
    else:
        watch_badge = (
            '<span style="padding:5px 12px; border-radius:999px; background:rgba(148,163,184,0.22); '
            'border:1px solid rgba(148,163,184,0.55); color:#e2e8f0; font-size:12px; font-weight:700;">'
            '⌚ Apple Watch Not Connected</span>'
        )

    return f"""
    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px;
                padding:10px 16px; border-radius:14px; background:#0f172a; border:1px solid #334155;
                color:#f8fafc; font-family:'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;">
      <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
        <span style="display:inline-flex; align-items:center; justify-content:center; width:32px; height:32px;
                     border-radius:50%; background:linear-gradient(135deg,#f97316,#ea580c);
                     color:#ffffff; font-weight:800; font-size:14px;">{escape(name[:1].upper())}</span>
        <div>
          <div style="font-size:13.5px; font-weight:800; color:#ffffff;">Welcome, {name}</div>
          <div style="font-size:11.5px; color:#94a3b8;">{email} · Private Account Active</div>
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        {watch_badge}
      </div>
    </div>
    """
