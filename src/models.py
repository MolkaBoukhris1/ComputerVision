"""Module M2 : construction, entraînement, sauvegarde et chargement des modèles.

Trois modèles de transfer learning, un par étudiant, tous en Keras 3 / TensorFlow :
  - resnet50       : étudiant 1
  - efficientnetb0 : étudiant 2
  - densenet121    : étudiant 3
(Un petit CNN de base, `cnn`, reste disponible comme référence facultative : `python train.py --models cnn`.)

Tous prennent la MÊME entrée : image (224, 224, 3) float32 dans [0, 1] produite par
`src.data.preprocess_image`. La normalisation spécifique à chaque backbone est faite
par des couches DANS le modèle, donc l'application n'a rien à savoir du backbone.

Les modèles sont « à plat » (le backbone n'est pas imbriqué comme une seule couche),
ce qui permet à Grad-CAM d'accéder directement à la dernière couche convolutive.
La sortie finale passe par une couche `logit` (linéaire) puis `proba` (sigmoïde) :
Grad-CAM dérive le logit, ce qui évite les gradients nuls quand p ≈ 0 ou 1.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from . import data as D

MODEL_NAMES = ["resnet50", "efficientnetb0", "densenet121"]   # les 3 modèles du projet (app, comparaison)
TRANSFER_MODELS = MODEL_NAMES
ALL_MODELS = ["cnn", *MODEL_NAMES]
DISPLAY_NAMES = {
    "cnn": "CNN de base",
    "resnet50": "ResNet50",
    "efficientnetb0": "EfficientNetB0",
    "densenet121": "DenseNet121",
    "ensemble": "Ensemble (moyenne des 3)",
}
GRADCAM_LAYERS = {
    "cnn": "last_conv",
    "resnet50": "conv5_block3_out",
    "efficientnetb0": "top_activation",
    "densenet121": "relu",
}
# Nombre de couches du backbone (en partant de la fin) dégelées pendant le fine-tuning.
# Les BatchNormalization restent gelées (petits lots, sinon les statistiques ImageNet sont détruites).
FINE_TUNE_LAYERS = {"resnet50": 40, "efficientnetb0": 60, "densenet121": 60}

# Hyperparamètres par défaut (modifiables dans les notebooks)
DEFAULT_HPARAMS = {
    "cnn": {"epochs": 25, "lr": 1e-3, "patience": 5},
    "transfer": {"epochs_head": 6, "lr_head": 1e-3,
                 "epochs_fine": 12, "lr_fine": 1e-5, "patience": 4},
    "dropout": 0.3,
}


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------
def _head(x, dropout: float):
    from tensorflow.keras import layers

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    x = layers.Dense(1, name="logit")(x)
    return layers.Activation("sigmoid", name="proba", dtype="float32")(x)


def build_cnn(img_size: int = D.IMG_SIZE, dropout: float = 0.3):
    """CNN de base : 4 blocs convolutifs + BatchNorm, GAP, dropout. ~0,4 M paramètres."""
    from tensorflow.keras import layers, models

    inputs = layers.Input((img_size, img_size, 3), name="image")
    x = inputs
    for i, f in enumerate([32, 64, 128]):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i + 1}")(x)
        x = layers.BatchNormalization(name=f"bn{i + 1}")(x)
        x = layers.Activation("relu", name=f"relu{i + 1}")(x)
        x = layers.MaxPooling2D(name=f"pool{i + 1}")(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout1")(x)
    x = layers.Dense(64, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout / 2, name="head_dropout")(x)
    x = layers.Dense(1, name="logit")(x)
    outputs = layers.Activation("sigmoid", name="proba", dtype="float32")(x)
    return models.Model(inputs, outputs, name="cnn"), []


def build_transfer(name: str, img_size: int = D.IMG_SIZE, weights: str | None = "imagenet",
                   dropout: float = 0.3):
    """Backbone ImageNet + tête de classification binaire. Renvoie (modèle, noms des couches du backbone)."""
    from tensorflow.keras import applications, layers, models

    inputs = layers.Input((img_size, img_size, 3), name="image")
    if name == "resnet50":
        # mode « caffe » : 0-255, moins la moyenne ImageNet (BGR ; le gris est identique sur les 3 canaux)
        x = layers.Rescaling(255.0, name="to_255")(inputs)
        x = layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0],
                                 name="imagenet_norm")(x)
        base = applications.ResNet50(include_top=False, weights=weights, input_tensor=x)
    elif name == "efficientnetb0":
        # EfficientNet Keras normalise lui-même une entrée 0-255
        x = layers.Rescaling(255.0, name="to_255")(inputs)
        base = applications.EfficientNetB0(include_top=False, weights=weights, input_tensor=x)
    elif name == "densenet121":
        # mode « torch » : [0, 1] puis (x - moyenne) / écart-type ImageNet
        x = layers.Normalization(mean=[0.485, 0.456, 0.406],
                                 variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
                                 name="imagenet_norm")(inputs)
        base = applications.DenseNet121(include_top=False, weights=weights, input_tensor=x)
    else:
        raise ValueError(f"Modèle inconnu : {name}")

    preprocessing = {"image", "to_255", "imagenet_norm"}
    backbone_layers = [l.name for l in base.layers if l.name not in preprocessing
                       and not l.name.startswith("input")]
    outputs = _head(base.output, dropout)
    return models.Model(inputs, outputs, name=name), backbone_layers


def build_model(name: str, img_size: int = D.IMG_SIZE, weights: str | None = "imagenet",
                dropout: float = 0.3):
    if name == "cnn":
        return build_cnn(img_size, dropout)
    return build_transfer(name, img_size, weights, dropout)


def compile_model(model, lr: float):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.AUC(name="auc")],
    )


def set_backbone_trainable(model, backbone_layers: list[str], n_last: int | None):
    """n_last=None : backbone gelé ; sinon dégèle les n_last dernières couches (sauf BatchNorm)."""
    from tensorflow.keras import layers

    trainable = set(backbone_layers[-n_last:]) if n_last else set()
    for name in backbone_layers:
        layer = model.get_layer(name)
        layer.trainable = name in trainable and not isinstance(layer, layers.BatchNormalization)


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------
def _merge_histories(*hists) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for h in hists:
        if h is None:
            continue
        for k, v in h.history.items():
            out.setdefault(k, []).extend(float(x) for x in v)
    return out


def train_model(name: str, train_ds, val_ds, class_weight: dict, models_dir: str | Path = "models",
                hparams: dict | None = None, weights: str | None = "imagenet", verbose: int = 1):
    """Entraîne un modèle, garde le meilleur (val_loss) et l'enregistre dans models/<name>.keras.

    - CNN : une phase, early stopping.
    - Transfer learning : phase 1 backbone gelé (tête seule), phase 2 fine-tuning des dernières
      couches avec un taux d'apprentissage 100x plus petit. Early stopping dans chaque phase ;
      le checkpoint suit le meilleur val_loss sur les DEUX phases.
    Renvoie (modèle avec les meilleurs poids, historique fusionné, durée en secondes).
    """
    import tensorflow as tf
    from tensorflow.keras import callbacks

    hp = {**DEFAULT_HPARAMS["cnn" if name == "cnn" else "transfer"], **(hparams or {})}
    dropout = hp.get("dropout", DEFAULT_HPARAMS["dropout"])
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{name}.best.weights.h5"

    model, backbone_layers = build_model(name, weights=weights, dropout=dropout)
    t0 = time.time()

    def cbs(initial=None):
        ckpt = callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True,
                                         save_weights_only=True, initial_value_threshold=initial,
                                         verbose=0)
        stop = callbacks.EarlyStopping(monitor="val_loss", patience=hp["patience"],
                                       restore_best_weights=True)
        plateau = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=max(1, hp["patience"] // 2), min_lr=1e-7)
        return ckpt, [ckpt, stop, plateau]

    if name == "cnn":
        compile_model(model, hp["lr"])
        _, cb = cbs()
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=hp["epochs"],
                       class_weight=class_weight, callbacks=cb, verbose=verbose)
        history = _merge_histories(h1)
    else:
        set_backbone_trainable(model, backbone_layers, None)
        compile_model(model, hp["lr_head"])
        ckpt1, cb = cbs()
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=hp["epochs_head"],
                       class_weight=class_weight, callbacks=cb, verbose=verbose)
        n_head = len(h1.history["loss"])
        set_backbone_trainable(model, backbone_layers, FINE_TUNE_LAYERS[name])
        compile_model(model, hp["lr_fine"])
        _, cb = cbs(initial=float(ckpt1.best))
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=hp["epochs_fine"],
                       class_weight=class_weight, callbacks=cb, verbose=verbose)
        history = _merge_histories(h1, h2)
        history["phase_boundary"] = [n_head]

    # Modèle final = meilleurs poids, enregistré sans l'état de l'optimiseur (fichier plus léger)
    final, _ = build_model(name, weights=None, dropout=dropout)
    final.load_weights(str(ckpt_path))
    final.save(models_dir / f"{name}.keras")
    ckpt_path.unlink(missing_ok=True)
    tf.keras.backend.clear_session()
    return final, history, time.time() - t0


# --------------------------------------------------------------------------
# Fiche modèle (JSON à côté des poids) et chargement
# --------------------------------------------------------------------------
def save_model_card(name: str, models_dir: str | Path, threshold: float, threshold_rule: str,
                    val_metrics: dict, test_metrics: dict | None = None, extra: dict | None = None):
    import keras

    card = {
        "name": name,
        "display_name": DISPLAY_NAMES[name],
        "file": f"{name}.keras",
        "gradcam_layer": GRADCAM_LAYERS[name],
        "img_size": D.IMG_SIZE,
        "preprocessing_version": D.PREPROCESSING_VERSION,
        "classes": D.CLASSES,
        "threshold": float(threshold),
        "threshold_rule": threshold_rule,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "keras_version": keras.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    path = Path(models_dir) / f"{name}.json"
    path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return card


def find_card(name: str, models_dir: str | Path = "models", results_dir: str | Path | None = None) -> dict | None:
    """Fiche du modèle : models/<name>.json, sinon results/<name>/model_card.json (versionnée dans Git)."""
    models_dir = Path(models_dir)
    results_dir = Path(results_dir) if results_dir else models_dir.parent / "results"
    for p in (models_dir / f"{name}.json", results_dir / name / "model_card.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def model_status(models_dir: str | Path = "models", results_dir: str | Path | None = None) -> dict[str, dict]:
    """État de chaque modèle pour l'application : {name: {"ok", "card", "message"}}."""
    models_dir = Path(models_dir)
    out = {}
    for name in MODEL_NAMES:
        card = find_card(name, models_dir, results_dir)
        if not (models_dir / f"{name}.keras").exists():
            msg = (f"Poids manquants : placez `{name}.keras` dans `{models_dir}` "
                   "(voir README, section « Poids des modèles »).")
            out[name] = {"ok": False, "card": card, "message": msg}
        elif card is None:
            msg = (f"Fiche manquante : `models/{name}.json` ou `results/{name}/model_card.json` est nécessaire "
                   "(seuil de décision, couche Grad-CAM).")
            out[name] = {"ok": False, "card": None, "message": msg}
        else:
            out[name] = {"ok": True, "card": card, "message": ""}
    return out


def available_models(models_dir: str | Path = "models", results_dir: str | Path | None = None) -> dict[str, dict]:
    """Modèles prêts à l'emploi (poids + fiche présents). {name: card}."""
    return {n: s["card"] for n, s in model_status(models_dir, results_dir).items() if s["ok"]}


def load_model(name: str, models_dir: str | Path = "models", results_dir: str | Path | None = None):
    """Charge le modèle et sa fiche. Renvoie (modèle Keras, fiche dict)."""
    import tensorflow as tf

    models_dir = Path(models_dir)
    card = find_card(name, models_dir, results_dir)
    if card is None:
        raise FileNotFoundError(f"Fiche du modèle {name} introuvable")
    if card.get("preprocessing_version") != D.PREPROCESSING_VERSION:
        raise RuntimeError(
            f"Le modèle {name} a été entraîné avec le prétraitement "
            f"{card.get('preprocessing_version')} mais src/data.py est en {D.PREPROCESSING_VERSION}.")
    model = tf.keras.models.load_model(models_dir / card.get("file", f"{name}.keras"), compile=False)
    return model, card


def download_weights(name: str, url: str, models_dir: str | Path = "models") -> Path | None:
    """Télécharge models/<name>.keras depuis une URL (ex. GitHub Release). Renvoie le chemin ou None."""
    import urllib.request

    dest = Path(models_dir) / f"{name}.keras"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
        return dest
    except Exception as exc:  # 404, pas de réseau…
        dest.unlink(missing_ok=True)
        print(f"Téléchargement impossible pour {name} ({url}) : {exc}")
        return None
