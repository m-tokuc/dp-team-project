import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "logs.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, hospital_size TEXT, model_type TEXT, response_mode TEXT,
            input_json TEXT, prediction INTEGER, probability REAL, response_label TEXT)""")


def log_query(hospital_size, model_type, response_mode, input_data, prediction,
              probability=None, response_label=None):
    with _conn() as c:
        c.execute(
            "INSERT INTO query_logs (timestamp, hospital_size, model_type, response_mode,"
            " input_json, prediction, probability, response_label) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), hospital_size, model_type,
             response_mode, json.dumps(input_data, ensure_ascii=False), prediction,
             probability, response_label))


def get_recent_logs(limit=100):
    with _conn() as c:
        rows = c.execute("SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
