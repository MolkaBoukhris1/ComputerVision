"""Explicabilité : Grad-CAM (Selvaraju et al., ICCV 2017) générique, valable pour les 3 modèles
(et pour tout modèle Keras ayant une couche `logit` ; la couche cible est lue dans la fiche du modèle
ou, à défaut, détectée automatiquement : dernière couche dont la sortie est une carte 4D).

La carte explique la CLASSE PRÉDITE : on dérive le logit (avant sigmoïde) si la prédiction
est « Pneumonie », et -logit si elle est « Normal ». Dériver le logit plutôt que la
probabilité évite les gradients nuls quand le modèle est très confiant (p ≈ 0 ou 1).
"""
from __future__ import annotations

import cv2
import numpy as np


def find_last_conv_layer(model) -> str:
    """Dernière couche dont la sortie est une carte 4D (repli si la fiche modèle n'en donne pas)."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output", None)
        shape = getattr(shape, "shape", None)
        if shape is not None and len(shape) == 4 and layer.name not in ("image",):
            return layer.name
    raise ValueError("Aucune couche convolutive trouvée")


class GradCAM:
    """Construit une fois le sous-modèle (entrée -> [cartes de la couche cible, logit])."""

    def __init__(self, model, layer_name: str | None = None):
        import tensorflow as tf

        self.model = model
        self.layer_name = layer_name or find_last_conv_layer(model)
        try:
            logit = model.get_layer("logit").output
            self.has_logit = True
        except ValueError:          # modèle externe sans couche `logit` : on dérive la probabilité
            logit = model.output
            self.has_logit = False
        self.grad_model = tf.keras.Model(model.inputs,
                                         [model.get_layer(self.layer_name).output, logit])

    def __call__(self, x: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, float]:
        """x : (H, W, 3) ou (1, H, W, 3) dans [0, 1]. Renvoie (carte [0,1] de taille HxW, probabilité)."""
        import tensorflow as tf

        if x.ndim == 3:
            x = x[np.newaxis]
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        with tf.GradientTape() as tape:
            maps, logit = self.grad_model(x, training=False)
            prob = float(tf.sigmoid(logit)[0, 0] if self.has_logit else logit[0, 0])
            score = logit[:, 0] if prob >= threshold else -logit[:, 0]
        grads = tape.gradient(score, maps)
        weights = tf.reduce_mean(grads, axis=(1, 2))                     # importance de chaque canal
        cam = tf.nn.relu(tf.reduce_sum(maps * weights[:, None, None, :], axis=-1))[0].numpy()
        cam = cam / (cam.max() + 1e-8)
        h, w = x.shape[1:3]
        return cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1), prob


def overlay(image01: np.ndarray, heatmap: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    """Superpose la carte (colormap JET) sur la radio. Renvoie une image RGB uint8."""
    img = image01[..., 0] if image01.ndim == 3 else image01
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    heat = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET),
                         cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(color, alpha, img_rgb, 1 - alpha, 0)
