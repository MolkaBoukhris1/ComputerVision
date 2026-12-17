"""Remplit l'historique des comptes de démonstration avec de VRAIES analyses.

Des radios du jeu de test officiel (jamais vues à l'entraînement) passent dans les 3 modèles, exactement
comme dans l'application ; seules la date (répartie sur les 30 derniers jours) et la référence de dossier
sont inventées. Le tableau de bord, l'historique et l'accueil des comptes de démo sont ainsi remplis avec
des résultats réalistes (y compris les fausses alertes et les cas discordants).

Usage :  .venv\\Scripts\\python.exe tools\\remplir_demo.py            (efface puis remplit les comptes de démo)
         options : --db, --data (dossier chest_xray), --jours 30, --seed 42, --part-pneumonie 0.4
Par défaut 40 % de radios de pneumonie et 60 % de normales (le dossier de test a 62 % de pneumonies).
Le résultat affiché reste celui des modèles : beaucoup de radios normales sortent en fausse alerte.
Ne touche qu'aux comptes créés par tools/creer_comptes_demo.py, jamais aux autres comptes.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import UserStore  # noqa: E402
from src.history import History  # noqa: E402
from tools.creer_comptes_demo import ACCOUNTS  # noqa: E402

# Nombre d'analyses par compte (e-mail) : le médecin est le plus actif
VOLUME = {"medecin@pneumoscan.demo": 45, "interne@pneumoscan.demo": 30, "manipulateur@pneumoscan.demo": 35,
          "etudiant@pneumoscan.demo": 25, "jury@pneumoscan.demo": 10}
KAGGLE = Path.home() / ".cache/kagglehub/datasets/paultimothymooney/chest-xray-pneumonia/versions/2/chest_xray"


def random_date(rng: random.Random, days: int) -> datetime:
    """Jour ouvré plutôt récent, entre 8 h et 19 h."""
    while True:
        d = datetime.now() - timedelta(days=int(rng.triangular(0, days, 0)))
        if d.weekday() < 6 or rng.random() < 0.2:   # peu d'analyses le dimanche
            break
    return d.replace(hour=rng.randint(8, 18), minute=rng.randint(0, 59), second=0, microsecond=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.environ.get("PNEUMO_HISTORY_DB", ROOT / "history" / "analyses.db"))
    ap.add_argument("--data", default=os.environ.get("PNEUMO_DATA_DIR", KAGGLE))
    ap.add_argument("--jours", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--part-pneumonie", type=float, default=0.4,
                    help="part de radios PNEUMONIA tirées (le dossier de test en a 62 %%, un service bien moins)")
    args = ap.parse_args()

    test_dir = Path(args.data) / "test"
    if not test_dir.exists():
        sys.exit(f"Dossier de test introuvable : {test_dir} (option --data)")
    users, history = UserStore(args.db), History(args.db)
    demo = {}
    with users._conn() as c:
        for _, _, email in ACCOUNTS:
            row = c.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if row:
                demo[email] = row[0]
    if not demo:
        sys.exit("Aucun compte de démo : lancez d'abord tools/creer_comptes_demo.py")

    from src.inference import Predictor, analyse
    from src.models import MODEL_NAMES
    predictors = {n: Predictor(n, ROOT / "models", ROOT / "results") for n in MODEL_NAMES}

    rng = random.Random(args.seed)
    pneu, norm = sorted((test_dir / "PNEUMONIA").glob("*.jpeg")), sorted((test_dir / "NORMAL").glob("*.jpeg"))
    rng.shuffle(pneu)
    rng.shuffle(norm)
    total = sum(VOLUME.get(e, 0) for e in demo)
    k = round(total * args.part_pneumonie)
    chosen = pneu[:k] + norm[:total - k]
    rng.shuffle(chosen)
    pool = iter(chosen)
    ref = 1000
    for email, uid in demo.items():
        history.clear(uid)
        n = VOLUME.get(email, 0)
        rows = []
        for _ in range(n):
            f = next(pool)
            _, results, ens, sha = analyse(f.read_bytes(), predictors, ROOT / "results")
            ref += 1
            rows.append((random_date(rng, args.jours), f.name, sha, results, ens,
                         f"DOSSIER-{ref}" if rng.random() < 0.85 else None))
        for date, name, sha, results, ens, pref in sorted(rows, key=lambda r: r[0]):   # ordre chronologique
            history.add(name, sha, {r.name: r.probability for r in results}, ens.label, ens.probability,
                        ens.threshold, created_at=date, user_id=uid, patient_ref=pref, votes=ens.votes)
        s = history.stats(uid)
        print(f"{email:30s} {s['total']:3d} analyses · {s['pneumonie']:3d} pneumonie · {s['normal']:3d} normal "
              f"· {s['desaccords']:2d} discordants")
    print(f"\nBase : {Path(args.db).resolve()}")


if __name__ == "__main__":
    main()
