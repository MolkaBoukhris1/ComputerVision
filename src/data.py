"""Module M1 : données et prétraitement.

Ce module est la source unique du prétraitement. Les notebooks d'entraînement
ET l'application Streamlit appellent `preprocess_gray` / `preprocess_image`,
ce qui garantit que le modèle voit en production exactement les mêmes images
qu'à l'entraînement.

Prétraitement : niveaux de gris -> recadrage central -> 224x224 -> CLAHE -> [0, 1].
Le modèle reçoit une image 3 canaux (le gris est dupliqué) ; la normalisation
propre à chaque backbone (ImageNet) est faite DANS le modèle (voir models.py).
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# Paramètres du prétraitement (modifier ici = modifier partout)
# --------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
CROP = 0.90            # fraction centrale conservée (retire lettres et bordures)
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
CLASSES = ["NORMAL", "PNEUMONIA"]
CLASSES_FR = {"NORMAL": "Normal", "PNEUMONIA": "Pneumonie"}
EXTENSIONS = {".jpg", ".jpeg", ".png"}
PREPROCESSING_VERSION = "gray-crop0.90-224-clahe2.0x8-01"

KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"


# --------------------------------------------------------------------------
# Prétraitement d'une image
# --------------------------------------------------------------------------
def read_gray(source) -> np.ndarray:
    """Lit une image (chemin, bytes, fichier ouvert ou PIL.Image) en niveaux de gris uint8.

    L'orientation EXIF est appliquée, les images RGB/RGBA sont converties en gris.
    """
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    with img:
        img = ImageOps.exif_transpose(img)
        return np.array(img.convert("L"), dtype=np.uint8)


def center_crop(gray: np.ndarray, crop: float = CROP) -> np.ndarray:
    h, w = gray.shape[:2]
    dh, dw = int(h * (1 - crop) / 2), int(w * (1 - crop) / 2)
    return gray[dh:h - dh, dw:w - dw]


def apply_clahe(gray_uint8: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    return clahe.apply(gray_uint8)


def preprocess_gray(gray: np.ndarray, img_size: int = IMG_SIZE, crop: float = CROP) -> np.ndarray:
    """Image en gris uint8 (H, W) -> float32 (img_size, img_size, 1) dans [0, 1]."""
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    gray = center_crop(gray, crop)
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    gray = apply_clahe(gray)
    return (gray.astype(np.float32) / 255.0)[..., np.newaxis]


def preprocess_image(source, img_size: int = IMG_SIZE) -> np.ndarray:
    """Chemin / bytes / PIL -> float32 (img_size, img_size, 1) dans [0, 1]."""
    return preprocess_gray(read_gray(source), img_size)


def to_model_input(x: np.ndarray) -> np.ndarray:
    """(H, W, 1) ou (N, H, W, 1) dans [0, 1] -> (N, H, W, 3) float32 (gris dupliqué)."""
    if x.ndim == 3:
        x = x[np.newaxis]
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return x.astype(np.float32)


# --------------------------------------------------------------------------
# Dataset : localisation, listing, découpage
# --------------------------------------------------------------------------
def kaggle_credentials_available() -> bool:
    """Vrai si l'API Kaggle est configurée (~/.kaggle/kaggle.json ou variables KAGGLE_USERNAME / KAGGLE_KEY)."""
    import os

    return ((Path.home() / ".kaggle" / "kaggle.json").exists()
            or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def download_dataset(dest: str | Path | None = None, method: str = "auto") -> Path:
    """Télécharge le dataset Kaggle et renvoie le dossier contenant train/ val/ test/.

    method = "api"       : API Kaggle officielle (`kaggle datasets download`), nécessite kaggle.json ;
    method = "kagglehub" : bibliothèque kagglehub (dataset public, fonctionne sans compte) ;
    method = "auto"      : API si les identifiants sont présents, sinon kagglehub.
    Si le dataset est déjà extrait dans `dest`, rien n'est retéléchargé.
    """
    import subprocess

    dest = Path(dest or Path.home() / "data" / "chest_xray_kaggle")
    try:
        return find_data_dir(dest)
    except FileNotFoundError:
        pass
    if method == "api" or (method == "auto" and kaggle_credentials_available()):
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
                       check=True)
        return find_data_dir(dest)
    import kagglehub

    return find_data_dir(Path(kagglehub.dataset_download(KAGGLE_DATASET)))


def find_data_dir(root: str | Path) -> Path:
    """Renvoie le dossier qui contient train/NORMAL, val/ et test/ (cherche en profondeur)."""
    root = Path(root)
    if (root / "train" / "NORMAL").exists():
        return root
    if not root.exists():
        raise FileNotFoundError(root)
    candidates = sorted((p for p in root.rglob("train") if "__MACOSX" not in p.parts),
                        key=lambda p: len(p.parts))
    for p in candidates:
        if (p / "NORMAL").exists() and (p.parent / "test").exists():
            return p.parent
    raise FileNotFoundError(f"Aucun dossier chest_xray (train/NORMAL, test/) trouvé sous {root}")


def resolve_data_dir(data_dir: str | Path | None = None, dest: str | Path | None = None,
                     method: str = "auto") -> Path:
    """`data_dir` explicite > dataset Kaggle attaché (/kaggle/input) > téléchargement (API Kaggle ou kagglehub)."""
    if data_dir:
        return find_data_dir(data_dir)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        try:
            return find_data_dir(kaggle_input)
        except FileNotFoundError:
            pass
    return download_dataset(dest, method)


def patient_id(path: str | Path) -> str:
    """Identifiant patient déduit du nom de fichier (pas de métadonnées dans le dataset).

    person12_bacteria_48.jpeg -> person12 ; IM-0115-0001.jpeg -> IM-0115 ;
    NORMAL2-IM-1427-0001.jpeg -> NORMAL2-IM-1427.
    """
    name = Path(path).stem
    m = re.match(r"(person\d+)_", name)
    if m:
        return m.group(1)
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", name)
    return m.group(1) if m else name


def subtype(path: str | Path) -> str:
    n = Path(path).name.lower()
    return "virus" if "virus" in n else "bacteria" if "bacteria" in n else "normal"


def list_images(data_dir: str | Path) -> pd.DataFrame:
    """Liste toutes les images : colonnes relpath, label (0/1), split d'origine, patient, subtype."""
    data_dir = Path(data_dir)
    rows = []
    for split in ["train", "val", "test"]:
        for label, cls in enumerate(CLASSES):
            folder = data_dir / split / cls
            if not folder.exists():
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in EXTENSIONS:
                    rows.append({"relpath": f.relative_to(data_dir).as_posix(), "label": label,
                                 "orig_split": split})
    df = pd.DataFrame(rows)
    df["patient"] = df["relpath"].map(patient_id)
    df["subtype"] = df["relpath"].map(subtype)
    return df


def make_splits(df: pd.DataFrame, val_fraction: float = 0.20, seed: int = SEED) -> pd.DataFrame:
    """Ajoute une colonne `split` (train / val / test).

    - test : le test d'origine, jamais modifié ;
    - le val d'origine (16 images) est abandonné (trop petit pour régler un seuil) ;
    - val : ~20 % du train d'origine, découpage stratifié PAR PATIENT
      (aucun patient à la fois en train et en val -> pas de fuite).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.copy()
    df["split"] = np.where(df.orig_split == "test", "test", "unused")
    pool_idx = df.index[df.orig_split == "train"]
    pool = df.loc[pool_idx]
    n_splits = int(round(1 / val_fraction))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(splitter.split(pool, pool["label"], groups=pool["patient"]))
    df.loc[pool_idx[tr], "split"] = "train"
    df.loc[pool_idx[va], "split"] = "val"
    assert not set(df[df.split == "train"].patient) & set(df[df.split == "val"].patient), \
        "Fuite : un patient est à la fois en train et en val"
    return df


def load_splits(data_dir: str | Path, splits_csv: str | Path | None = None) -> pd.DataFrame:
    """Charge results/splits.csv s'il existe (découpage figé), sinon le recalcule.

    Ajoute la colonne `path` (chemin absolu sur la machine courante).
    """
    data_dir = Path(data_dir)
    if splits_csv and Path(splits_csv).exists():
        df = pd.read_csv(splits_csv)
    else:
        df = make_splits(list_images(data_dir))
    df["path"] = [str(data_dir / p) for p in df.relpath]
    return df[df.split != "unused"].reset_index(drop=True)


def splits_fingerprint(df: pd.DataFrame) -> str:
    """Empreinte courte du découpage (relpath + split). Identique chez les 3 étudiants = mêmes splits."""
    import hashlib

    lines = sorted(f"{r}|{s}" for r, s in zip(df.relpath, df.split))
    return hashlib.md5("\n".join(lines).encode()).hexdigest()[:12]


def class_weights(labels, fn_cost: float = 1.0) -> dict[int, float]:
    """Poids 'balanced' (n / (2 * n_classe)), multipliés par `fn_cost` pour la classe PNEUMONIA."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    w = len(labels) / (2.0 * counts)
    return {0: float(w[0]), 1: float(w[1] * fn_cost)}


# --------------------------------------------------------------------------
# tf.data (TensorFlow importé ici seulement : l'application n'en a pas besoin pour le prétraitement)
# --------------------------------------------------------------------------
def build_augmenter(seed: int = SEED):
    from tensorflow.keras import layers, models

    # Pas de retournement horizontal : le cœur est à gauche, l'anatomie n'est pas symétrique.
    return models.Sequential([
        layers.RandomRotation(0.03, seed=seed),
        layers.RandomZoom(0.10, seed=seed),
        layers.RandomTranslation(0.05, 0.05, seed=seed),
    ], name="augmentation")


def make_dataset(df: pd.DataFrame, training: bool = False, batch_size: int = 32,
                 img_size: int = IMG_SIZE, cache: bool | str = True, seed: int = SEED):
    """tf.data.Dataset de (image 3 canaux [0,1], label). Augmentation uniquement si training=True."""
    import tensorflow as tf

    def _load(path):
        return preprocess_image(path.decode(), img_size)

    def load(path, label):
        img = tf.numpy_function(_load, [path], tf.float32)
        img.set_shape((img_size, img_size, 1))
        return img, tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label.values))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache() if cache is True else ds.cache(str(cache))
    if training:
        augmenter = build_augmenter(seed)

        def augment(img, label):
            img = augmenter(img, training=True)
            img = tf.image.random_brightness(img, 0.05, seed=seed)
            img = tf.image.random_contrast(img, 0.9, 1.1, seed=seed)
            return tf.clip_by_value(img, 0.0, 1.0), label

        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda img, label: (tf.image.grayscale_to_rgb(img), label),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
