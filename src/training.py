"""Enchaînement complet pour un modèle : données -> entraînement -> évaluation -> sauvegarde.

Utilisé par train.py (ligne de commande). Les notebooks étudiants font les mêmes étapes
cellule par cellule, pour pouvoir commenter les résultats.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import data as D
from . import evaluate as E
from . import models as M

QUICK_HPARAMS = {"epochs": 1, "epochs_head": 1, "epochs_fine": 1, "patience": 1}


def subsample(df: pd.DataFrame, n_per_class: int, seed: int = D.SEED) -> pd.DataFrame:
    return pd.concat([g.sample(min(len(g), n_per_class), random_state=seed)
                      for _, g in df.groupby("label")], ignore_index=True)


def get_frames(df: pd.DataFrame, quick: bool = False):
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if quick:   # test rapide du code, PAS un vrai entraînement
        tr, va, te = subsample(tr, 32), subsample(va, 16), subsample(te, 16)
    return tr, va, te


def run_model(name: str, df: pd.DataFrame, models_dir="models", results_dir="results", quick: bool = False,
              fn_cost: float = 1.0, batch_size: int = 32, hparams: dict | None = None, verbose: int = 1):
    tr, va, te = get_frames(df, quick)
    train_ds = D.make_dataset(tr, training=True, batch_size=batch_size)
    val_ds = D.make_dataset(va, batch_size=batch_size)
    test_ds = D.make_dataset(te, batch_size=batch_size)
    cw = D.class_weights(tr.label.values, fn_cost)
    hp = {**(hparams or {}), **(QUICK_HPARAMS if quick else {})}
    model, history, secs = M.train_model(name, train_ds, val_ds, cw, models_dir, hp,
                                         weights=None if quick else "imagenet", verbose=verbose)
    return E.evaluate_and_save(name, model, val_ds, test_ds, va, te, results_dir, models_dir, history, secs,
                               D.splits_fingerprint(df))


def compare_all(results_dir="results", models_dir="models"):
    """Ensemble + tableau comparatif + figures (même chose que le notebook 04)."""
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        E.build_ensemble(results_dir, models_dir=models_dir)
    except ValueError as exc:
        print("Ensemble non calculé :", exc)
    metrics = E.load_metrics(results_dir)
    table = E.comparison_table(metrics)
    table.to_csv(results_dir / "comparison.csv")
    E.plot_comparison(metrics, fig_dir / "comparison.png")
    E.plot_roc_all(results_dir, path=fig_dir / "roc_all.png")
    E.plot_confusions(results_dir, metrics, fig_dir / "confusions_all.png")
    best, reason = E.select_best(metrics)
    return table, best, reason
