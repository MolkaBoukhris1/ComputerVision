"""Historique des analyses (SQLite). On ne stocke PAS l'image, seulement son empreinte SHA-256."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses_v2 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT,
    image_sha256 TEXT,
    ensemble_label TEXT,
    ensemble_probability REAL,
    ensemble_threshold REAL,
    resnet50_probability REAL,
    efficientnetb0_probability REAL,
    densenet121_probability REAL,
    models_used TEXT
)
"""
PROB_COLS = {"resnet50": "resnet50_probability", "efficientnetb0": "efficientnetb0_probability",
             "densenet121": "densenet121_probability"}


class History:
    def __init__(self, db_path: str | Path = "history/analyses.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def add(self, filename: str, image_sha256: str, probabilities: dict[str, float],
            ensemble_label: str | None, ensemble_probability: float | None, ensemble_threshold: float | None,
            created_at: datetime | None = None) -> int:
        probs = {col: (float(probabilities[n]) if n in probabilities else None) for n, col in PROB_COLS.items()}
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO analyses_v2 (created_at, filename, image_sha256, ensemble_label, ensemble_probability,"
                " ensemble_threshold, resnet50_probability, efficientnetb0_probability, densenet121_probability,"
                " models_used) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ((created_at or datetime.now()).isoformat(timespec="seconds"), filename, image_sha256,
                 ensemble_label, ensemble_probability, ensemble_threshold,
                 probs["resnet50_probability"], probs["efficientnetb0_probability"],
                 probs["densenet121_probability"], ",".join(probabilities)))
            return int(cur.lastrowid)

    def to_dataframe(self, limit: int | None = None) -> pd.DataFrame:
        q = "SELECT * FROM analyses_v2 ORDER BY id DESC" + (f" LIMIT {int(limit)}" if limit else "")
        with self._conn() as c:
            return pd.read_sql_query(q, c)

    def clear(self):
        with self._conn() as c:
            c.execute("DELETE FROM analyses_v2")
