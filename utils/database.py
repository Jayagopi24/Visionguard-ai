
import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "screening.db")

def _get_conn() -> sqlite3.Connection:
    """Get database connection, creating tables if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # Row objects (access by column name)
    _create_tables(conn)
    return conn

def _create_tables(conn: sqlite3.Connection):
    """Create all tables on first run."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS screenings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id  TEXT NOT NULL,
            name        TEXT NOT NULL,
            filename    TEXT NOT NULL,
            grade       INTEGER NOT NULL,
            label       TEXT NOT NULL,
            confidence  REAL NOT NULL,
            urgency     TEXT NOT NULL,
            action      TEXT NOT NULL,
            verified    INTEGER,          -- NULL=pending, 1=confirmed, 0=overridden
            doctor_grade INTEGER,         -- Doctor's corrected grade (if overridden)
            doctor_note TEXT,
            camp_date   TEXT NOT NULL,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS camps (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            camp_name   TEXT NOT NULL,
            location    TEXT,
            date        TEXT NOT NULL,
            total_screened INTEGER DEFAULT 0
        );
    """)
    conn.commit()

def save_screening(
    patient_id: str,
    name:       str,
    filename:   str,
    grade:      int,
    label:      str,
    confidence: float,
    urgency:    str,
    action:     str,
    camp_date:  str = None,
) -> int:
    """Save a new screening result. Returns the row ID."""
    conn = _get_conn()
    camp_date = camp_date or datetime.now().strftime("%Y-%m-%d")
    cursor = conn.execute(
        """INSERT INTO screenings
           (patient_id, name, filename, grade, label, confidence,
            urgency, action, verified, camp_date, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
        (patient_id, name, filename, grade, label, confidence,
         urgency, action, camp_date, datetime.now().isoformat())
    )
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()
    return row_id

def save_verification(
    patient_id:   str,
    verified:     bool,
    doctor_grade: int  = None,
    doctor_note:  str  = None,
):
    """Save doctor's verification decision for a patient."""
    conn = _get_conn()
    conn.execute(
        """UPDATE screenings
           SET verified=?, doctor_grade=?, doctor_note=?
           WHERE patient_id=? AND camp_date=?""",
        (1 if verified else 0, doctor_grade, doctor_note,
         patient_id, datetime.now().strftime("%Y-%m-%d"))
    )
    conn.commit()
    conn.close()

def get_patient_history(patient_id: str) -> list:
    """
    Get all past screenings for a patient.
    Used to show DR progression over time.
    """
    conn  = _get_conn()
    rows  = conn.execute(
        """SELECT grade, label, confidence, camp_date, verified
           FROM screenings
           WHERE patient_id = ?
           ORDER BY camp_date ASC""",
        (patient_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_today_summary() -> dict:
    """Get statistics for today's camp."""
    conn  = _get_conn()
    today = datetime.now().strftime("%Y-%m-%d")
    rows  = conn.execute(
        "SELECT grade, verified FROM screenings WHERE camp_date = ?", (today,)
    ).fetchall()
    conn.close()

    total    = len(rows)
    urgent   = sum(1 for r in rows if r["grade"] >= 3)
    review   = sum(1 for r in rows if r["grade"] in (1, 2))
    clear    = sum(1 for r in rows if r["grade"] == 0)
    verified = sum(1 for r in rows if r["verified"] is not None)

    return {
        "total":    total,
        "urgent":   urgent,
        "review":   review,
        "clear":    clear,
        "verified": verified,
        "pending":  total - verified,
    }

def export_training_data(verified_only: bool = True) -> list:
    """
    Export verified screenings as training data JSON.
    Used to retrain the model with doctor corrections.
    """
    conn  = _get_conn()
    query = """SELECT patient_id, filename, grade as ai_grade,
                      doctor_grade, verified, doctor_note, camp_date
               FROM screenings"""
    if verified_only:
        query += " WHERE verified IS NOT NULL"
    rows = conn.execute(query).fetchall()
    conn.close()
    return [dict(r) for r in rows]
