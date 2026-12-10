"""Crée un FAUX dataset (structure chest_xray/train|val|test/NORMAL|PNEUMONIA) pour tester le code
sans télécharger les vraies données. Les images sont synthétiques : AUCUNE valeur médicale.

    python tools/make_fake_dataset.py <dossier_sortie> [n_par_classe]
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def fake_xray(rng, pneumonia: bool, size=(300, 360)):
    h, w = size
    img = np.full((h, w), 40, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 2 - 10, h // 2 - 10), 0, 0, 360, 90, -1)   # thorax
    for cx in (w // 2 - w // 5, w // 2 + w // 5):                                         # poumons sombres
        cv2.ellipse(img, (cx, h // 2), (w // 7, h // 3), 0, 0, 360, 25, -1)
    if pneumonia:                                                                          # opacités
        for _ in range(rng.integers(1, 4)):
            cx = int(rng.choice([w // 2 - w // 5, w // 2 + w // 5]) + rng.integers(-15, 15))
            cy = int(h // 2 + rng.integers(-h // 5, h // 5))
            cv2.circle(img, (cx, cy), int(rng.integers(15, 35)), 120, -1)
    img = cv2.GaussianBlur(img, (9, 9), 0)
    noise = rng.normal(0, 8, img.shape)
    cv2.putText(img, "R", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main(out: Path, n: int = 40):
    rng = np.random.default_rng(0)
    counts = {"train": n, "val": 4, "test": max(n // 3, 8)}
    for split, k in counts.items():
        for cls in ["NORMAL", "PNEUMONIA"]:
            d = out / "chest_xray" / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(k):
                pid = i // 2  # 2 images par « patient » pour tester le découpage par patient
                name = (f"IM-{pid:04d}-{i:04d}.jpeg" if cls == "NORMAL"
                        else f"person{pid}_{'virus' if i % 2 else 'bacteria'}_{i}.jpeg")
                cv2.imwrite(str(d / name), fake_xray(rng, cls == "PNEUMONIA"))
    print("Faux dataset écrit dans", out / "chest_xray")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40)
