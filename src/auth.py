"""Comptes utilisateurs de l'application (SQLite locale).

Les mots de passe ne sont jamais stockés en clair : PBKDF2-HMAC-SHA256, sel aléatoire de 16 octets,
600 000 itérations (recommandation OWASP), comparaison en temps constant.
Base : la même que l'historique (history/analyses.db), table `users`.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ITERATIONS = 600_000
MIN_PASSWORD = 8
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ROLES = ["Médecin", "Interne / résident", "Manipulateur radio", "Étudiant", "Autre"]
# Profils cliniques : les détails techniques (noms des modèles, seuils, Grad-CAM par modèle) sont masqués
# par défaut ; chacun peut les afficher dans « Mon compte ».
CLINICAL_ROLES = {"Médecin", "Interne / résident", "Manipulateur radio"}
# Explication de chaque profil (affichée à l'inscription et dans « Mon compte »)
ROLE_INFO = {
    "Médecin": ("🩺", "Médecin thésé (urgentiste, pneumologue, radiologue, généraliste…). Vue clinique : résultat "
                     "en langage médical, sans détails techniques. Salutation « Dr ».",),
    "Interne / résident": ("🧑‍⚕️", "Médecin en formation. Même vue clinique que le médecin : utile pour un second "
                                  "regard pendant la garde, toujours avec validation par un senior.",),
    "Manipulateur radio": ("🩻", "Réalise les radiographies. Vue clinique : permet de repérer tôt les clichés à "
                                "faire relire en priorité par un médecin (tri, pas diagnostic).",),
    "Étudiant": ("🎓", "Étudiant en médecine, en informatique ou en IA. Vue technique : noms des 3 modèles, "
                      "probabilités, seuils, cartes par modèle et page « Performances des modèles ».",),
    "Autre": ("🔬", "Enseignant, chercheur, membre du jury, développeur… Vue technique complète, comme l'étudiant.",),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    role TEXT,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login TEXT
)
"""
COLS = "id, email, full_name, role, created_at, last_login, show_technical"


class AuthError(ValueError):
    """Erreur affichable telle quelle à l'utilisateur."""


@dataclass(frozen=True)
class User:
    id: int
    email: str
    full_name: str
    role: str | None
    created_at: str
    last_login: str | None
    show_technical: int | None = None   # None = selon le profil

    @property
    def display_name(self) -> str:
        """Nom avec majuscules : « molka boukhris » -> « Molka Boukhris »."""
        return " ".join("-".join(w[:1].upper() + w[1:] for w in part.split("-")) for part in self.full_name.split())

    @property
    def greeting_name(self) -> str:
        """Comment saluer : « Dr Boukhris » / « Dr Ben Ali » pour un médecin (tout sauf le prénom), sinon le prénom."""
        words = self.display_name.split()
        if words and words[0].lower().rstrip(".") in {"dr", "docteur", "pr", "professeur"}:
            title, words = ("Pr" if words[0].lower().startswith("p") else "Dr"), words[1:]
        else:
            title = "Dr" if self.role == "Médecin" else None
        if not words:
            return title or self.email
        if not title:
            return words[0]
        return f"{title} {' '.join(words[1:]) if len(words) > 1 else words[0]}"

    @property
    def technical(self) -> bool:
        """Afficher les détails techniques (modèles, seuils, performances) ?"""
        if self.show_technical is not None:
            return bool(self.show_technical)
        return self.role not in CLINICAL_ROLES

    @property
    def first_name(self) -> str:
        return self.display_name.split()[0] if self.full_name.strip() else self.email


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def password_problems(password: str) -> list[str]:
    """Règles du mot de passe : liste vide = mot de passe accepté."""
    problems = []
    if len(password) < MIN_PASSWORD:
        problems.append(f"au moins {MIN_PASSWORD} caractères")
    if not re.search(r"[A-Za-zÀ-ÿ]", password):
        problems.append("au moins une lettre")
    if not re.search(r"\d", password):
        problems.append("au moins un chiffre")
    return problems


def nice_name(name: str) -> str:
    """Majuscules si le nom est saisi tout en minuscules ou tout en majuscules : « molka boukhris » -> « Molka Boukhris »."""
    name = " ".join(name.split())
    if name == name.lower() or name == name.upper():
        name = " ".join("-".join(w[:1].upper() + w[1:].lower() for w in part.split("-")) for part in name.split())
    return name


def normalize_email(email: str) -> str:
    return email.strip().lower()


class UserStore:
    def __init__(self, db_path: str | Path = "history/analyses.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(users)")}
            if "show_technical" not in cols:
                c.execute("ALTER TABLE users ADD COLUMN show_technical INTEGER")

    def _conn(self):
        return sqlite3.connect(self.db_path)

    @staticmethod
    def _row_to_user(row) -> User:
        return User(id=row[0], email=row[1], full_name=row[2], role=row[3], created_at=row[4], last_login=row[5],
                    show_technical=row[6])

    def get(self, user_id: int) -> User | None:
        with self._conn() as c:
            row = c.execute(f"SELECT {COLS} FROM users WHERE id = ?",
                            (user_id,)).fetchone()
        return self._row_to_user(row) if row else None

    def count(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def register(self, full_name: str, email: str, password: str, password_confirm: str,
                 role: str | None = None) -> User:
        full_name, email = nice_name(full_name), normalize_email(email)
        if len(full_name) < 2:
            raise AuthError("Indiquez votre nom complet.")
        if not EMAIL_RE.match(email):
            raise AuthError("Adresse e-mail invalide.")
        problems = password_problems(password)
        if problems:
            raise AuthError("Le mot de passe doit contenir " + ", ".join(problems) + ".")
        if password != password_confirm:
            raise AuthError("Les deux mots de passe ne sont pas identiques.")
        try:
            with self._conn() as c:
                cur = c.execute(
                    "INSERT INTO users (email, full_name, role, password_hash, created_at) VALUES (?,?,?,?,?)",
                    (email, full_name, role, hash_password(password), datetime.now().isoformat(timespec="seconds")))
                user_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            raise AuthError("Un compte existe déjà avec cette adresse e-mail.") from None
        return self.get(user_id)

    def authenticate(self, email: str, password: str) -> User:
        email = normalize_email(email)
        with self._conn() as c:
            row = c.execute("SELECT id, password_hash FROM users WHERE email = ?", (email,)).fetchone()
        # Même message (et même coût de calcul) que l'e-mail existe ou non
        stored = row[1] if row else hash_password("leurre", b"0" * 16)
        if not (verify_password(password, stored) and row):
            raise AuthError("E-mail ou mot de passe incorrect.")
        with self._conn() as c:
            c.execute("UPDATE users SET last_login = ? WHERE id = ?",
                      (datetime.now().isoformat(timespec="seconds"), row[0]))
        return self.get(row[0])

    def update_profile(self, user_id: int, full_name: str, role: str | None) -> User:
        full_name = nice_name(full_name)
        if len(full_name) < 2:
            raise AuthError("Indiquez votre nom complet.")
        with self._conn() as c:
            c.execute("UPDATE users SET full_name = ?, role = ? WHERE id = ?", (full_name, role, user_id))
        return self.get(user_id)

    def set_technical(self, user_id: int, value: bool | None) -> User:
        with self._conn() as c:
            c.execute("UPDATE users SET show_technical = ? WHERE id = ?",
                      (None if value is None else int(value), user_id))
        return self.get(user_id)

    def change_password(self, user_id: int, current: str, new: str, confirm: str) -> None:
        with self._conn() as c:
            row = c.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row or not verify_password(current, row[0]):
            raise AuthError("Mot de passe actuel incorrect.")
        problems = password_problems(new)
        if problems:
            raise AuthError("Le nouveau mot de passe doit contenir " + ", ".join(problems) + ".")
        if new != confirm:
            raise AuthError("Les deux nouveaux mots de passe ne sont pas identiques.")
        with self._conn() as c:
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))

    def delete(self, user_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM users WHERE id = ?", (user_id,))
