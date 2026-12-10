"""Inférence pour l'application : une image -> les 3 modèles (prédiction + Grad-CAM) -> ensemble."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data as D
from . import models as M
from .gradcam import GradCAM, overlay


def label_of(p: float, threshold: float) -> str:
    return "Pneumonie" if p >= threshold else "Normal"


def confidence_of(p: float, threshold: float) -> float:
    """Score de confiance dans [0,5 ; 1] : distance de la probabilité au seuil de décision.

    Le seuil n'est pas 0,5 (il est réglé pour un rappel élevé), donc « probabilité de la classe prédite »
    donnerait des absurdités (ex. « Normal » avec p = 0,70 et seuil 0,73 -> confiance 30 %).
    Ici : 50 % = exactement sur le seuil, 100 % = probabilité 0 (Normal) ou 1 (Pneumonie).
    """
    margin = (p - threshold) / (1 - threshold) if p >= threshold else (threshold - p) / threshold
    return float(0.5 + 0.5 * min(max(margin, 0.0), 1.0))


@dataclass
class ModelResult:
    name: str
    display_name: str
    probability: float      # probabilité de pneumonie
    threshold: float
    heatmap: np.ndarray     # Grad-CAM (224, 224) dans [0, 1]

    @property
    def label(self) -> str:
        return label_of(self.probability, self.threshold)

    @property
    def confidence(self) -> float:
        return confidence_of(self.probability, self.threshold)


@dataclass
class EnsembleResult:
    members: list[str]
    probability: float      # moyenne des probabilités
    threshold: float
    threshold_source: str   # "validation" (notebook 04) ou "provisoire"
    votes: int              # nombre de modèles qui prédisent « Pneumonie »

    @property
    def label(self) -> str:
        return label_of(self.probability, self.threshold)

    @property
    def confidence(self) -> float:
        return confidence_of(self.probability, self.threshold)


class Predictor:
    """Un modèle chargé + son Grad-CAM."""

    def __init__(self, name: str, models_dir: str | Path = "models", results_dir: str | Path | None = None):
        self.model, self.card = M.load_model(name, models_dir, results_dir)
        self.name = name
        self.threshold = float(self.card["threshold"])
        self.gradcam = GradCAM(self.model, self.card.get("gradcam_layer"))

    def predict_preprocessed(self, x01: np.ndarray) -> ModelResult:
        heat, p = self.gradcam(D.to_model_input(x01)[0], self.threshold)
        return ModelResult(self.name, self.card["display_name"], float(p), self.threshold, heat)


def ensemble_card(results_dir: str | Path) -> dict | None:
    p = Path(results_dir) / "ensemble" / "model_card.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def combine(results: list[ModelResult], card: dict | None) -> EnsembleResult:
    """Moyenne des probabilités. Seuil de l'ensemble = celui choisi sur la validation (notebook 04)
    si les mêmes modèles sont disponibles ; sinon, provisoirement, la moyenne des seuils individuels."""
    members = [r.name for r in results]
    p = float(np.mean([r.probability for r in results]))
    if card and sorted(card.get("members", [])) == sorted(members):
        thr, src = float(card["threshold"]), "validation"
    else:
        thr, src = float(np.mean([r.threshold for r in results])), "provisoire"
    votes = sum(r.label == "Pneumonie" for r in results)
    return EnsembleResult(members, p, thr, src, votes)


def analyse(image_bytes: bytes, predictors: dict[str, Predictor], results_dir: str | Path = "results"):
    """Renvoie (image prétraitée (224,224,1), [ModelResult], EnsembleResult | None, sha256)."""
    x01 = D.preprocess_image(image_bytes)
    results = [pr.predict_preprocessed(x01) for pr in predictors.values()]
    ens = combine(results, ensemble_card(results_dir)) if results else None
    return x01, results, ens, hashlib.sha256(image_bytes).hexdigest()


__all__ = ["Predictor", "ModelResult", "EnsembleResult", "analyse", "combine", "overlay"]
