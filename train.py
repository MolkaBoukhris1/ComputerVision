"""Entraînement en ligne de commande (alternative aux notebooks Colab, mêmes fonctions de src/).

Exemples :
    python train.py --models densenet121              # un seul modèle
    python train.py                                   # les 3 modèles + ensemble + comparaison
    python train.py --data-dir /chemin/chest_xray     # dataset déjà présent
    python train.py --quick                           # test du code en 2 minutes (PAS un vrai entraînement)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src import data as D
from src import models as M
from src.training import compare_all, run_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="dossier chest_xray (sinon /kaggle/input, API Kaggle ou kagglehub)")
    ap.add_argument("--models", nargs="+", default=M.MODEL_NAMES, choices=M.ALL_MODELS)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fn-cost", type=float, default=1.0, help="poids supplémentaire de la classe PNEUMONIA")
    ap.add_argument("--quick", action="store_true", help="sous-échantillon + 1 époque + sans poids ImageNet")
    ap.add_argument("--verbose", type=int, default=1)
    args = ap.parse_args()

    data_dir = D.resolve_data_dir(args.data_dir)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    splits_csv = Path(args.results_dir) / "splits.csv"
    df = D.load_splits(data_dir, splits_csv)
    if not splits_csv.exists():
        df.drop(columns=["path"]).to_csv(splits_csv, index=False)
    print(df.groupby(["split", "label"]).size().unstack())
    print("Empreinte du découpage :", D.splits_fingerprint(df))

    for name in args.models:
        print(f"\n===== {M.DISPLAY_NAMES[name]} =====")
        s = run_model(name, df, args.models_dir, args.results_dir, args.quick, args.fn_cost,
                      args.batch_size, verbose=args.verbose)
        print({k: round(v, 4) for k, v in s["test"].items() if isinstance(v, float)})

    if sum((Path(args.results_dir) / n / "metrics.json").exists() for n in M.MODEL_NAMES) >= 2:
        table, best, reason = compare_all(args.results_dir, args.models_dir)
        print("\n", table.round(4).to_string())
        print("\nModèle recommandé :", reason)


if __name__ == "__main__":
    main()
