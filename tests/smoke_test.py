"""Tests rapides du code (sans GPU, sans le vrai dataset, sans télécharger les poids ImageNet).

    python tests/smoke_test.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import cv2
import numpy as np

from make_fake_dataset import fake_xray
from src import data as D
from src import models as M
from src.gradcam import GradCAM, overlay
from src.inference import ModelResult, combine
from src.history import History
from src.report import build_pdf_report


def check(cond, msg):
    print(("OK   " if cond else "ÉCHEC ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp())

    # 1. Prétraitement : même résultat depuis un fichier, des bytes ou une image RGB
    gray = fake_xray(rng, True)
    p = tmp / "x.png"
    cv2.imwrite(str(p), gray)
    a = D.preprocess_image(p)
    b = D.preprocess_image(p.read_bytes())
    rgb = tmp / "x_rgb.jpg"
    cv2.imwrite(str(rgb), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
    c = D.preprocess_image(rgb)
    check(a.shape == (224, 224, 1) and a.dtype == np.float32, f"prétraitement : forme {a.shape}")
    check(0.0 <= a.min() and a.max() <= 1.0, "prétraitement : valeurs dans [0, 1]")
    check(np.array_equal(a, b), "prétraitement identique chemin / bytes")
    check(np.abs(a - c).mean() < 0.02, "image RGB convertie en gris correctement")
    check(D.to_model_input(a).shape == (1, 224, 224, 3), "entrée modèle (1, 224, 224, 3)")

    # 2. Découpage par patient
    check(D.patient_id("person12_bacteria_48.jpeg") == "person12", "patient_id person")
    check(D.patient_id("NORMAL2-IM-1427-0001.jpeg") == "NORMAL2-IM-1427", "patient_id NORMAL2")
    cw = D.class_weights([0] * 100 + [1] * 300)
    check(abs(cw[0] - 2.0) < 1e-9 and abs(cw[1] - 2 / 3) < 1e-9, f"poids de classes {cw}")

    # 3. Modèles : construction, Grad-CAM, sauvegarde / rechargement
    x = D.to_model_input(a)
    for name in M.MODEL_NAMES:
        t0 = time.time()
        model, backbone = M.build_model(name, weights=None)
        if backbone:
            M.set_backbone_trainable(model, backbone, M.FINE_TUNE_LAYERS[name])
            n_tr = sum(model.get_layer(n).trainable for n in backbone)
            check(0 < n_tr <= M.FINE_TUNE_LAYERS[name], f"{name} : {n_tr} couches du backbone dégelées")
        p1 = float(model.predict(x, verbose=0)[0, 0])
        cam = GradCAM(model, M.GRADCAM_LAYERS[name])
        heat, prob = cam(x[0])
        check(abs(prob - p1) < 1e-4, f"{name} : proba Grad-CAM = proba modèle ({p1:.4f})")
        check(heat.shape == (224, 224) and 0 <= heat.min() and heat.max() <= 1, f"{name} : carte Grad-CAM {heat.shape}")
        path = tmp / f"{name}.keras"
        model.save(path)
        M.save_model_card(name, tmp, 0.5, "test", {}, None)
        loaded, card = M.load_model(name, tmp)
        p2 = float(loaded.predict(x, verbose=0)[0, 0])
        check(abs(p1 - p2) < 1e-5, f"{name} : sauvegarde / rechargement ({time.time() - t0:.1f} s)")
        GradCAM(loaded, card["gradcam_layer"])(x[0])

    # 4. Superposition, ensemble, rapport PDF, historique
    ov = overlay(a, heat)
    check(ov.shape == (224, 224, 3) and ov.dtype == np.uint8, "superposition Grad-CAM RGB")
    res = [ModelResult("resnet50", "ResNet50", 0.9, 0.4, heat), ModelResult("efficientnetb0", "EfficientNetB0", 0.3, 0.5, heat),
           ModelResult("densenet121", "DenseNet121", 0.7, 0.45, heat)]
    ens = combine(res, None)
    check(abs(ens.probability - 0.6333) < 1e-3 and ens.votes == 2 and ens.threshold_source == "provisoire",
          f"ensemble : p = {ens.probability:.3f}, {ens.votes}/3 votes")
    ens2 = combine(res, {"members": ["densenet121", "resnet50", "efficientnetb0"], "threshold": 0.7})
    check(ens2.threshold == 0.7 and ens2.label == "Normal", "ensemble : seuil de validation utilisé")
    pdf = build_pdf_report(a, [{"display_name": r.display_name, "label": r.label, "probability": r.probability,
                                "confidence": r.confidence, "threshold": r.threshold, "overlay": ov} for r in res],
                           {"label": ens.label, "probability": ens.probability, "confidence": ens.confidence,
                            "threshold": ens.threshold, "threshold_source": ens.threshold_source, "votes": ens.votes,
                            "n_models": 3}, {"filename": "x.png", "analysis_id": 1})
    check(pdf[:4] == b"%PDF" and len(pdf) > 5000, f"rapport PDF ({len(pdf) // 1024} Ko)")
    (tmp / "rapport_test.pdf").write_bytes(pdf)
    from src.auth import AuthError, UserStore
    users = UserStore(tmp / "h.db")
    u = users.register("Test Utilisateur", "Test@Exemple.com", "motdepasse1", "motdepasse1", "Étudiant")
    check(users.authenticate("test@exemple.com", "motdepasse1").id == u.id, "inscription + connexion")
    for args, what in [(("Autre", "test@exemple.com", "motdepasse1", "motdepasse1"), "e-mail en double"),
                       (("Autre", "a@b.fr", "court1", "court1"), "mot de passe trop court"),
                       (("Autre", "a@b.fr", "motdepasse1", "motdepasse2"), "confirmation différente")]:
        try:
            users.register(*args)
            check(False, f"refus : {what}")
        except AuthError:
            check(True, f"refus : {what}")
    try:
        users.authenticate("test@exemple.com", "mauvais1")
        check(False, "refus : mauvais mot de passe")
    except AuthError:
        check(True, "refus : mauvais mot de passe")
    stored = users._conn().execute("SELECT password_hash FROM users").fetchone()[0]
    check("motdepasse1" not in stored and stored.startswith("pbkdf2_sha256$"), "mot de passe haché")
    doc = users.register("Dr Test", "doc@exemple.com", "motdepasse1", "motdepasse1", "Médecin")
    check(u.technical and not doc.technical, "détails techniques selon le profil")
    check(users.set_technical(doc.id, True).technical, "préférence « détails techniques »")
    sb = users.register("sarra ben ali", "sb@exemple.com", "motdepasse1", "motdepasse1", "Médecin")
    check(sb.full_name == "Sarra Ben Ali" and sb.greeting_name == "Dr Ben Ali", "nom en majuscules + salutation « Dr »")

    h = History(tmp / "h.db")
    i = h.add("x.png", "abc", {r.name: r.probability for r in res}, ens.label, ens.probability, ens.threshold,
              user_id=u.id, patient_ref="DOSSIER-1", votes=ens.votes)
    h.add("y.png", "def", {r.name: r.probability for r in res}, ens.label, ens.probability, ens.threshold,
          user_id=u.id + 1)
    df = h.to_dataframe(u.id)
    check(i == 1 and len(df) == 1 and df.densenet121_probability[0] == 0.7, "historique SQLite par utilisateur")
    check(h.stats(u.id)["total"] == 1 and h.stats(u.id)["desaccords"] == 1, "statistiques de l'historique")
    print("\nTous les tests sont passés. Fichiers de test :", tmp)


if __name__ == "__main__":
    main()
