"""Historique des analyses (SQLite). On ne stocke PAS l'image, seulement son empreinte SHA-256.

Chaque analyse appartient à un utilisateur (`user_id`) : chacun ne voit que son propre historique.
`patient_ref` est une référence libre et facultative (jamais le nom du patient).
"""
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
# Colonnes ajoutées après coup (migration douce des bases existantes)
EXTRA_COLUMNS = {"user_id": "INTEGER", "patient_ref": "TEXT", "votes": "INTEGER", "n_models": "INTEGER"}
PROB_COLS = {"resnet50": "resnet50_probability", "efficientnetb0": "efficientnetb0_probability",
             "densenet121": "densenet121_probability"}


class History:
    def __init__(self, db_path: str | Path = "history/analyses.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)
            existing = {row[1] for row in c.execute("PRAGMA table_info(analyses_v2)")}
            for col, typ in EXTRA_COLUMNS.items():
                if col not in existing:
                    c.execute(f"ALTER TABLE analyses_v2 ADD COLUMN {col} {typ}")

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def add(self, filename: str, image_sha256: str, probabilities: dict[str, float],
            ensemble_label: str | None, ensemble_probability: float | None, ensemble_threshold: float | None,
            created_at: datetime | None = None, user_id: int | None = None, patient_ref: str | None = None,
            votes: int | None = None) -> int:
        probs = {col: (float(probabilities[n]) if n in probabilities else None) for n, col in PROB_COLS.items()}
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO analyses_v2 (created_at, filename, image_sha256, ensemble_label, ensemble_probability,"
                " ensemble_threshold, resnet50_probability, efficientnetb0_probability, densenet121_probability,"
                " models_used, user_id, patient_ref, votes, n_models) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ((created_at or datetime.now()).isoformat(timespec="seconds"), filename, image_sha256,
                 ensemble_label, ensemble_probability, ensemble_threshold,
                 probs["resnet50_probability"], probs["efficientnetb0_probability"],
                 probs["densenet121_probability"], ",".join(probabilities), user_id,
                 (patient_ref or "").strip() or None, votes, len(probabilities)))
            return int(cur.lastrowid)

    def to_dataframe(self, user_id: int | None = None, limit: int | None = None) -> pd.DataFrame:
        """Analyses de `user_id` (toutes si None), les plus récentes d'abord."""
        q, params = "SELECT * FROM analyses_v2", ()
        if user_id is not None:
            q, params = q + " WHERE user_id = ?", (user_id,)
        q += " ORDER BY id DESC" + (f" LIMIT {int(limit)}" if limit else "")
        with self._conn() as c:
            return pd.read_sql_query(q, c, params=params)

    def stats(self, user_id: int) -> dict:
        with self._conn() as c:
            row = c.execute(
                "SELECT COUNT(*), SUM(ensemble_label = 'Pneumonie'), SUM(ensemble_label = 'Normal'),"
                " SUM(votes IS NOT NULL AND ((ensemble_label = 'Pneumonie' AND votes < n_models)"
                " OR (ensemble_label = 'Normal' AND votes > 0))), MAX(created_at)"
                " FROM analyses_v2 WHERE user_id = ?", (user_id,)).fetchone()
        return {"total": row[0] or 0, "pneumonie": row[1] or 0, "normal": row[2] or 0,
                "desaccords": row[3] or 0, "last": row[4]}

    def delete(self, analysis_id: int, user_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM analyses_v2 WHERE id = ? AND user_id = ?", (analysis_id, user_id))

    def clear(self, user_id: int | None = None):
        with self._conn() as c:
            if user_id is None:
                c.execute("DELETE FROM analyses_v2")
            else:
                c.execute("DELETE FROM analyses_v2 WHERE user_id = ?", (user_id,))
