"""Crée un compte de démonstration par profil dans la base locale de l'application.

Usage :  .venv\\Scripts\\python.exe tools\\creer_comptes_demo.py
         (option --db pour une autre base ; par défaut history/analyses.db, ou PNEUMO_HISTORY_DB)

Les comptes et le mot de passe commun sont écrits dans COMPTES_DEMO.md (non versionné).
Relancer le script remet simplement le mot de passe et le profil de ces comptes à jour.
Ces comptes sont fictifs et réservés aux démonstrations sur cet ordinateur.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import ROLE_INFO, AuthError, UserStore, hash_password  # noqa: E402

DEMO_PASSWORD = "demo12345"
ACCOUNTS = [  # (profil, nom fictif, e-mail)
    ("Médecin", "Sami Trabelsi", "medecin@pneumoscan.demo"),
    ("Interne / résident", "Yasmine Gharbi", "interne@pneumoscan.demo"),
    ("Manipulateur radio", "Hedi Jaziri", "manipulateur@pneumoscan.demo"),
    ("Étudiant", "Nour Ayari", "etudiant@pneumoscan.demo"),
    ("Autre", "Jury Démonstration", "jury@pneumoscan.demo"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("PNEUMO_HISTORY_DB", ROOT / "history" / "analyses.db"))
    args = ap.parse_args()
    store = UserStore(args.db)
    lines = ["# Comptes de démonstration (fictifs, base locale uniquement)", "",
             f"Mot de passe commun : `{DEMO_PASSWORD}`", "",
             "| Profil | Nom | E-mail | Vue |", "|---|---|---|---|"]
    for role, name, email in ACCOUNTS:
        try:
            user = store.register(name, email, DEMO_PASSWORD, DEMO_PASSWORD, role)
            state = "créé"
        except AuthError:  # existe déjà : on remet mot de passe, nom et profil d'origine
            with store._conn() as c:
                c.execute("UPDATE users SET password_hash = ?, full_name = ?, role = ?, show_technical = NULL "
                          "WHERE email = ?", (hash_password(DEMO_PASSWORD), name, role, email))
            user = store.authenticate(email, DEMO_PASSWORD)
            state = "mis à jour"
        view = "technique" if user.technical else "clinique"
        print(f"{state:10s} {role:20s} {email:30s} vue {view:9s} salutation : {user.greeting_name}")
        lines.append(f"| {ROLE_INFO[role][0]} {role} | {name} | `{email}` | {view} |")
    (ROOT / "COMPTES_DEMO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nBase : {Path(args.db).resolve()}\nListe écrite dans COMPTES_DEMO.md")


if __name__ == "__main__":
    main()
