"""Évaluation commune aux 3 modèles (et à l'ensemble).

- choix du seuil sur la VALIDATION uniquement (rappel prioritaire : limiter les faux négatifs) ;
- métriques sur le test : accuracy, précision, rappel, spécificité, F1, ROC-AUC, matrice de confusion ;
- sauvegarde dans results/<modele>/ : metrics.json, model_card.json, predictions_val.csv,
  predictions_test.csv, figures (courbes d'apprentissage, matrice de confusion + ROC).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

TARGET_RECALL = 0.98   # sensibilité visée sur la validation (contexte médical : limiter les faux négatifs)
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Précision", "recall": "Rappel",
                 "specificity": "Spécificité", "f1": "F1", "roc_auc": "ROC-AUC"}


def predict_proba(model, ds) -> np.ndarray:
    return model.predict(ds, verbose=0).ravel().astype(float)


def threshold_for_recall(y, p, target: float = TARGET_RECALL) -> float:
    """Plus GRAND seuil dont la sensibilité (sur ces données) reste >= target.

    Plus grand seuil = moins de faux positifs, tout en gardant la sensibilité visée.
    À appeler UNIQUEMENT sur la validation : le test ne sert qu'à mesurer.
    """
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.isfinite(thr) & (tpr >= target)
    return float(min(thr[ok].max(), 1.0)) if ok.any() else 0.5


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.isfinite(thr)
    return float(thr[ok][np.argmax((tpr - fpr)[ok])])


def compute_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalle de confiance exact d'une proportion (ex. sensibilité = tp / (tp + fn))."""
    from scipy.stats import beta

    if n == 0:
        return 0.0, 1.0
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_history(history: dict, title: str, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    metrics = [m for m in ["loss", "auc", "recall"] if m in history]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.5))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        ax.plot(history[m], label="train")
        if "val_" + m in history:
            ax.plot(history["val_" + m], label="validation")
        for b in history.get("phase_boundary", []):
            ax.axvline(b - 0.5, color="grey", ls="--", lw=1, label="début du fine-tuning")
        ax.set_title(f"{title} : {m}")
        ax.set_xlabel("époque")
        ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_confusion(ax, y, p, threshold: float, title: str):
    from sklearn.metrics import ConfusionMatrixDisplay

    pred = (np.asarray(p) >= threshold).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=[0, 1]),
                           display_labels=["Normal", "Pneumonie"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{title}\n(seuil {threshold:.3f})", fontsize=10)


def plot_confusion_roc(y, p, threshold: float, title: str, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    plot_confusion(axes[0], y, p, threshold, f"{title} : matrice de confusion")
    fpr, tpr, _ = roc_curve(y, p)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, p):.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    m = compute_metrics(y, p, threshold)
    axes[1].scatter([1 - m["specificity"]], [m["recall"]], color="red", zorder=3,
                    label=f"seuil retenu ({threshold:.3f})")
    axes[1].set_xlabel("Taux de faux positifs (1 - spécificité)")
    axes[1].set_ylabel("Sensibilité (rappel)")
    axes[1].set_title(f"{title} : courbe ROC")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
# Évaluation complète d'un modèle (notebooks étudiants)
# --------------------------------------------------------------------------
def _save_outputs(name: str, display_name: str, y_val, p_val, y_test, p_test, out: Path,
                  val_paths=None, test_paths=None, target_recall: float = TARGET_RECALL,
                  extra_summary: dict | None = None):
    """Seuil (validation) -> métriques (test) -> fichiers dans `out`. Renvoie (summary, val_m, test_m, test_05)."""
    out.mkdir(parents=True, exist_ok=True)
    thr = threshold_for_recall(y_val, p_val, target_recall)
    val_m = compute_metrics(y_val, p_val, thr)
    test_m = compute_metrics(y_test, p_test, thr)
    test_05 = compute_metrics(y_test, p_test, 0.5)
    lo, hi = clopper_pearson(test_m["tp"], test_m["tp"] + test_m["fn"])

    for split, y, p, paths in [("val", y_val, p_val, val_paths), ("test", y_test, p_test, test_paths)]:
        d = pd.DataFrame({"y": np.asarray(y).astype(int), "p": p})
        if paths is not None:
            d.insert(0, "relpath", list(paths))
        d.to_csv(out / f"predictions_{split}.csv", index=False)
    plot_confusion_roc(y_test, p_test, thr, f"{display_name} (test)", out / "test_cm_roc.png")

    summary = {
        "model": name, "display_name": display_name, "threshold": thr,
        "threshold_rule": f"plus grand seuil avec sensibilité >= {target_recall:.0%} sur la validation",
        "validation": val_m, "test": {**test_m, "recall_ci95": [lo, hi]}, "test_at_0.5": test_05,
        "youden_threshold_val": youden_threshold(y_val, p_val),
        "n_val": int(len(y_val)), "n_test": int(len(y_test)),
        **(extra_summary or {}),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def evaluate_and_save(name: str, model, val_ds, test_ds, val_df: pd.DataFrame, test_df: pd.DataFrame,
                      results_dir="results", models_dir="models", history: dict | None = None,
                      train_seconds: float | None = None, splits_fingerprint: str | None = None,
                      target_recall: float = TARGET_RECALL):
    """Évalue un modèle entraîné et écrit tout dans results/<name>/ (+ fiche models/<name>.json).

    Renvoie le résumé (dict, même contenu que results/<name>/metrics.json).
    """
    from . import models as M

    out = Path(results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    title = M.DISPLAY_NAMES[name]
    p_val = predict_proba(model, val_ds)
    p_test = predict_proba(model, test_ds)
    if history:
        plot_history(history, title, out / "history.png")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    summary = _save_outputs(
        name, title, val_df.label.values, p_val, test_df.label.values, p_test, out,
        val_df.relpath.values, test_df.relpath.values, target_recall,
        {"train_minutes": round(train_seconds / 60, 1) if train_seconds else None,
         "splits_fingerprint": splits_fingerprint})
    card = M.save_model_card(name, models_dir, summary["threshold"], summary["threshold_rule"],
                             summary["validation"], summary["test"],
                             extra={"splits_fingerprint": splits_fingerprint})
    # Copie versionnée de la fiche : l'app la retrouve même si seul le .keras est partagé hors Git
    (out / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------
# Intégration : lecture des 3 modèles, ensemble, comparaison
# --------------------------------------------------------------------------
def load_metrics(results_dir="results", names=None) -> dict[str, dict]:
    """{name: metrics.json} pour les modèles (et l'ensemble) présents dans results/."""
    from . import models as M

    out = {}
    for name in names or [*M.MODEL_NAMES, "ensemble"]:
        p = Path(results_dir) / name / "metrics.json"
        if p.exists():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def comparison_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """Tableau comparatif (une ligne par modèle) : métriques du test au seuil choisi sur la validation."""
    rows = []
    for name, m in metrics.items():
        t, v = m["test"], m["validation"]
        rows.append({"modèle": m["display_name"], "seuil": m["threshold"],
                     **{METRIC_LABELS[k]: t[k] for k in METRIC_LABELS},
                     "FN": t["fn"], "FP": t["fp"],
                     "rappel val": v["recall"], "spécificité val": v["specificity"], "AUC val": v["roc_auc"],
                     "durée (min)": m.get("train_minutes")})
    return pd.DataFrame(rows).set_index("modèle") if rows else pd.DataFrame()


def load_predictions(results_dir, name: str, split: str) -> pd.DataFrame:
    return pd.read_csv(Path(results_dir) / name / f"predictions_{split}.csv")


def build_ensemble(results_dir="results", names=None, models_dir="models",
                   target_recall: float = TARGET_RECALL):
    """Ensemble = moyenne des probabilités des modèles disponibles.

    Les prédictions sont alignées image par image (colonne relpath) ; le seuil de l'ensemble est
    choisi sur la validation avec la même règle que les modèles seuls. Écrit results/ensemble/.
    """
    from . import models as M

    names = [n for n in (names or M.MODEL_NAMES)
             if (Path(results_dir) / n / "predictions_test.csv").exists()]
    if len(names) < 2:
        raise ValueError(f"Il faut au moins 2 modèles évalués pour un ensemble (trouvés : {names})")
    merged = {}
    for split in ("val", "test"):
        d = None
        for n in names:
            pr = load_predictions(results_dir, n, split).rename(columns={"p": n})
            d = pr if d is None else d.merge(pr[["relpath", n]], on="relpath", how="inner")
        if d is None or len(d) != len(load_predictions(results_dir, names[0], split)):
            raise ValueError(f"Les prédictions {split} des modèles ne portent pas sur les mêmes images "
                             "(splits différents ?)")
        d["p"] = d[names].mean(axis=1)
        merged[split] = d
    v, t = merged["val"], merged["test"]
    summary = _save_outputs("ensemble", M.DISPLAY_NAMES["ensemble"], v.y.values, v.p.values, t.y.values,
                            t.p.values, Path(results_dir) / "ensemble", v.relpath.values, t.relpath.values,
                            target_recall, {"members": names})
    card = {"name": "ensemble", "display_name": M.DISPLAY_NAMES["ensemble"], "members": names,
            "combination": "moyenne des probabilités", "threshold": summary["threshold"],
            "threshold_rule": summary["threshold_rule"], "test_metrics": summary["test"]}
    (Path(results_dir) / "ensemble" / "model_card.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, merged


def select_best(metrics: dict[str, dict], target_recall: float = TARGET_RECALL) -> tuple[str, str]:
    """Choix du modèle recommandé SUR LA VALIDATION (le test ne sert pas à choisir).

    Règle : parmi les candidats dont la sensibilité de validation atteint la cible, la meilleure
    spécificité de validation (le moins de fausses alertes), puis la meilleure AUC de validation.
    """
    rows = [(n, m["validation"]) for n, m in metrics.items()]
    ok = [r for r in rows if r[1]["recall"] >= target_recall] or rows
    name, v = max(ok, key=lambda r: (r[1]["specificity"], r[1]["roc_auc"]))
    reason = (f"{metrics[name]['display_name']} : sensibilité val = {v['recall']:.3f} (cible {target_recall:.0%}), "
              f"meilleure spécificité val = {v['specificity']:.3f}, AUC val = {v['roc_auc']:.4f}.")
    return name, reason


def plot_comparison(metrics: dict[str, dict], path: str | Path | None = None):
    import matplotlib.pyplot as plt

    keys = list(METRIC_LABELS)
    x = np.arange(len(keys))
    w = 0.8 / max(len(metrics), 1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, m in enumerate(metrics.values()):
        bars = ax.bar(x + i * w - 0.4 + w / 2, [m["test"][k] for k in keys], w, label=m["display_name"])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, [METRIC_LABELS[k] for k in keys])
    ax.set_ylim(0, 1.08)
    ax.set_title("Comparaison sur le test (seuil de chaque modèle choisi sur la validation)")
    ax.legend(ncol=len(metrics), loc="lower center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_roc_all(results_dir="results", names=None, path=None):
    import matplotlib.pyplot as plt

    from . import models as M

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name in names or [*M.MODEL_NAMES, "ensemble"]:
        f = Path(results_dir) / name / "predictions_test.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        fpr, tpr, _ = roc_curve(d.y, d.p)
        ax.plot(fpr, tpr, lw=2.2 if name == "ensemble" else 1.5, ls="--" if name == "ensemble" else "-",
                label=f"{M.DISPLAY_NAMES[name]} (AUC {roc_auc_score(d.y, d.p):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Sensibilité")
    ax.set_title("Courbes ROC superposées (test)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_confusions(results_dir="results", metrics: dict[str, dict] | None = None, path=None):
    import matplotlib.pyplot as plt

    metrics = metrics or load_metrics(results_dir)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4), squeeze=False)
    for ax, (name, m) in zip(axes[0], metrics.items()):
        d = load_predictions(results_dir, name, "test")
        plot_confusion(ax, d.y.values, d.p.values, m["threshold"], m["display_name"])
    fig.suptitle("Matrices de confusion sur le test")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig
