"""Génère les notebooks Colab du projet à partir d'une source unique (évite les copier-coller divergents).

    python tools/build_notebooks.py                         # les 4 notebooks
    python tools/build_notebooks.py --only 2                # seulement le notebook de l'étudiant 2
    python tools/build_notebooks.py --repo compte/depot     # renseigne l'URL du dépôt GitHub (badges, clone)
    python tools/build_notebooks.py --names "Alice" "Bob" "Chloé"   # noms des 3 étudiants

--repo et --names sont mémorisés dans tools/team.json et remplacés aussi dans README.md et CONTRIBUTING.md.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
TEAM_FILE = ROOT / "tools" / "team.json"
REPO_PLACEHOLDER = "VOTRE-COMPTE/ComputerVision"
DEFAULT_NAMES = ["[Nom étudiant 1]", "[Nom étudiant 2]", "[Nom étudiant 3]"]

STUDENTS = [
    {"n": 1, "model": "resnet50", "display": "ResNet50", "branch": "etudiant1-resnet50",
     "file": "etudiant1_resnet50.ipynb", "ft": 40,
     "role": "Responsable du modèle **ResNet50** (entraînement, évaluation, Grad-CAM, analyse des erreurs). "
             "Rôle transverse proposé : **données et prétraitement** (`src/data.py`, relecture du découpage).",
     "about": "ResNet50 (He et al., CVPR 2016) : 50 couches, connexions résiduelles, ~25 M de paramètres. "
              "Architecture de référence, robuste, mais la plus lourde des trois (inférence plus lente sur CPU).",
     "strengths": "architecture éprouvée, fine-tuning stable grâce aux connexions résiduelles ; "
                  "carte Grad-CAM 7×7 (couche `conv5_block3_out`)",
     "limits": "le plus gros modèle (≈ 95 Mo), le plus lent sur CPU ; normalisation « caffe » (BGR) "
               "spécifique ; risque de sur-apprentissage avec ~4 000 images d'entraînement"},
    {"n": 2, "model": "efficientnetb0", "display": "EfficientNetB0", "branch": "etudiant2-efficientnet",
     "file": "etudiant2_efficientnet.ipynb", "ft": 60,
     "role": "Responsable du modèle **EfficientNetB0** (entraînement, évaluation, Grad-CAM, analyse des erreurs). "
             "Rôle transverse proposé : **évaluation et explicabilité** (`src/evaluate.py`, `src/gradcam.py`).",
     "about": "EfficientNetB0 (Tan & Le, ICML 2019) : mise à l'échelle conjointe profondeur / largeur / résolution, "
              "~5 M de paramètres. Le plus léger des trois : idéal pour une application sur CPU.",
     "strengths": "très léger (≈ 20 Mo) et rapide en inférence ; bon rapport performance / coût",
     "limits": "plus sensible aux hyperparamètres du fine-tuning (taux d'apprentissage, BatchNorm) ; "
               "Grad-CAM 7×7 (couche `top_activation`), cartes parfois plus diffuses"},
    {"n": 3, "model": "densenet121", "display": "DenseNet121", "branch": "etudiant3-densenet121",
     "file": "etudiant3_densenet121.ipynb", "ft": 60,
     "role": "Responsable du modèle **DenseNet121** (entraînement, évaluation, Grad-CAM, analyse des erreurs). "
             "Rôle transverse proposé : **interface et rapport** (`app.py`, `src/report.py`, historique).",
     "about": "DenseNet121 (Huang et al., CVPR 2017) : connexions denses, ~8 M de paramètres. C'est l'architecture "
              "de CheXNet (Rajpurkar et al., 2017), référence sur les radiographies thoraciques ; c'est aussi le "
              "modèle du notebook d'origine `pneumonia_detection_audit_FN-1.ipynb`.",
     "strengths": "référence du domaine (CheXNet) ; réutilisation des caractéristiques, bon en petits jeux de données ; "
                  "le notebook d'origine obtenait déjà une sensibilité test de 99,2 %",
     "limits": "mémoire GPU importante pendant l'entraînement (concaténations) ; spécificité faible dans "
               "le notebook d'origine (59 %) : beaucoup de faux positifs à surveiller"},
]

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def fill(text: str, **kw) -> str:
    for k, v in kw.items():
        text = text.replace(f"%%{k}%%", str(v))
    return text


def badge(repo: str, branch: str, file: str) -> str:
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{repo}/blob/{branch}/notebooks/{file})")


# ---------------------------------------------------------------------------
# Cellules communes
# ---------------------------------------------------------------------------
SETUP_MD = """## b. Installation et récupération du code (clone du dépôt GitHub)

Sur Colab : *Exécution > Modifier le type d'exécution > **GPU T4***, puis *Exécution > Tout exécuter*.
La cellule clone le dépôt pour importer `src/` (code commun aux 3 étudiants : même prétraitement, même seed,
mêmes splits, même évaluation). En local, elle détecte simplement le dossier du projet.

> Le dépôt doit être **public** pour un clone sans identifiants (sinon, mettez un jeton dans l'URL :
> `https://<jeton>@github.com/...`)."""

SETUP_CODE = '''# ==== Paramètres (rien à modifier pour un lancement standard) ====
REPO_URL = "https://github.com/%%REPO%%.git"
BRANCH = "%%BRANCH%%"            # branche clonée (si elle n'existe pas encore sur GitHub : main)
SAVE_TO_DRIVE = False            # True = copie aussi les résultats dans Google Drive (MyDrive/ComputerVision_resultats)
ASK_KAGGLE_JSON = False          # True = demande de téléverser kaggle.json si aucun identifiant Kaggle n'est trouvé

import os, subprocess, sys
from pathlib import Path

QUICK = os.environ.get("PNEUMO_QUICK") == "1"     # test du code sur un mini-échantillon (PAS un vrai entraînement)
IN_COLAB = "google.colab" in sys.modules

here = Path.cwd()
local = next((p for p in [here, here.parent] if (p / "src" / "data.py").exists()), None)
if local is not None:
    PROJECT_DIR = local
else:
    PROJECT_DIR = Path("/content/ComputerVision") if IN_COLAB else here / "ComputerVision"
    if not (PROJECT_DIR / "src" / "data.py").exists():
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO_URL, str(PROJECT_DIR)])
        if r.returncode != 0:
            print(f"Branche {BRANCH} introuvable : clone de la branche par défaut")
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, str(PROJECT_DIR)], check=True)
os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from IPython.display import Image as Img, display
from src import data as D, models as M, evaluate as E

tf.keras.utils.set_random_seed(D.SEED)        # même seed pour les 3 étudiants
MODELS_DIR, RESULTS_DIR = Path("models"), Path("results")
MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
print("Projet :", PROJECT_DIR, "| Colab :", IN_COLAB, "| QUICK :", QUICK)
print("TensorFlow", tf.__version__, "| GPU :", tf.config.list_physical_devices("GPU") or "aucun (CPU : entraînement très lent)")'''

DATA_MD = """## c. Téléchargement du dataset (API Kaggle)

Dataset : *Chest X-Ray Images (Pneumonia)*, Kermany et al. — `paultimothymooney/chest-xray-pneumonia` (1,2 Go).

**Identifiants Kaggle (`kaggle.json`)** — une seule fois :
1. kaggle.com → photo de profil → *Settings* → section *API* → **Create New Token** : un fichier `kaggle.json`
   est téléchargé (il contient `username` et `key`).
2. Dans Colab, icône **🔑 Secrets** (barre de gauche) : ajoutez `KAGGLE_USERNAME` et `KAGGLE_KEY` (valeurs du fichier),
   et activez l'accès du notebook. *Ou* mettez `ASK_KAGGLE_JSON = True` dans la cellule précédente pour téléverser
   le fichier.
3. Ne committez **jamais** `kaggle.json` (il est dans `.gitignore`).

Sans identifiants, le notebook se rabat sur `kagglehub` (dataset public, fonctionne sans compte)."""

DATA_CODE = '''DATA_DIR = os.environ.get("PNEUMO_DATA_DIR")            # dossier chest_xray déjà présent (sinon téléchargement)
DATA_DEST = "/content/data" if IN_COLAB else None

if IN_COLAB and not D.kaggle_credentials_available():
    try:
        from google.colab import userdata
        user, key = userdata.get("KAGGLE_USERNAME"), userdata.get("KAGGLE_KEY")
        if user and key:
            os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = user, key
    except Exception as exc:
        print("Secrets Colab KAGGLE_USERNAME / KAGGLE_KEY non disponibles :", type(exc).__name__)
    if ASK_KAGGLE_JSON and not D.kaggle_credentials_available():
        from google.colab import files
        up = files.upload()                       # choisir kaggle.json
        kdir = Path.home() / ".kaggle"; kdir.mkdir(exist_ok=True)
        (kdir / "kaggle.json").write_bytes(up["kaggle.json"]); (kdir / "kaggle.json").chmod(0o600)

print("API Kaggle configurée :", D.kaggle_credentials_available(), "(sinon : kagglehub)")
data_dir = D.resolve_data_dir(DATA_DIR, DATA_DEST)
print("Dataset :", data_dir)'''

EXPLORE_CODE = '''splits_csv = RESULTS_DIR / "splits.csv"
df = D.load_splits(data_dir, splits_csv)         # découpage figé s'il est déjà dans le dépôt, sinon recalculé (seed 42)
if not splits_csv.exists():
    df.drop(columns=["path"]).to_csv(splits_csv, index=False)
FINGERPRINT = D.splits_fingerprint(df)
summary = df.groupby(["split", "label"]).size().unstack().rename(columns=dict(enumerate(D.CLASSES)))
summary["total"] = summary.sum(axis=1)
summary["% pneumonie"] = (100 * summary.PNEUMONIA / summary.total).round(1)
display(summary.loc[["train", "val", "test"]])
print("Empreinte du découpage :", FINGERPRINT, "(doit être IDENTIQUE chez les 3 étudiants)")
assert not set(df[df.split == "train"].patient) & set(df[df.split == "val"].patient), "fuite patient train/val"'''

EXPLORE_FIG = '''import cv2
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for label, cls in enumerate(D.CLASSES):
    r = df[(df.split == "train") & (df.label == label)].sample(1, random_state=D.SEED).iloc[0]
    g = D.read_gray(r.path)
    c = D.center_crop(g)
    s = cv2.resize(c, (D.IMG_SIZE, D.IMG_SIZE), interpolation=cv2.INTER_AREA)
    for ax, (t, im) in zip(axes[label], [("original", g), ("recadrage 90 %", c), ("224×224", s), ("CLAHE (entrée du modèle)", D.apply_clahe(s))]):
        ax.imshow(im, cmap="gray"); ax.set_title(f"{cls} : {t}", fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
x = D.preprocess_image(r.path)
print("Sortie du prétraitement :", x.shape, x.dtype, f"[{x.min():.2f}, {x.max():.2f}]")'''


def student_notebook(s: dict, repo: str, name: str) -> list:
    m = s["model"]
    kw = dict(REPO=repo, BRANCH=s["branch"], MODEL=m, DISPLAY=s["display"])
    cells = [
        md(f"""{badge(repo, s['branch'], s['file'])}

# Étudiant {s['n']} — {s['display']} : aide au diagnostic de la pneumonie

| | |
|---|---|
| **Étudiant** | {name} |
| **Modèle** | {s['display']} (transfer learning ImageNet, TensorFlow / Keras) |
| **Branche Git** | `{s['branch']}` |
| **Rôle dans le projet** | {s['role']} |

{s['about']}

Ce notebook tourne **seul sur Google Colab (GPU)**, de haut en bas, sans modification. Il produit
`models/{m}.keras` (poids, non versionnés) et `results/{m}/` (métriques JSON, prédictions, figures : à committer).

| § | Section |
|---|---|
| b | Installation + clone du dépôt |
| c | Téléchargement du dataset (API Kaggle) |
| d | Exploration rapide et prétraitement (`src/data.py`) |
| e | Modèle et entraînement en 2 phases |
| f | Courbes d'apprentissage |
| g | Évaluation complète sur le test (`src/evaluate.py`) |
| h | Grad-CAM, faux négatifs et faux positifs |
| i | Sauvegarde et téléchargement |
| j | Conclusion |

*Repris des notebooks d'origine (`original/`) : seuil réglé pour limiter les faux négatifs, audit des faux négatifs,
Grad-CAM. Corrigé : la validation n'est plus le dossier `val` de 16 images, le seuil n'est plus choisi sur le test.*"""),
        md(SETUP_MD), code(fill(SETUP_CODE, **kw)),
        md(DATA_MD), code(DATA_CODE),
        md("""## d. Exploration rapide et prétraitement

- **Test** = dossier `test` d'origine (624 images), jamais utilisé pour entraîner ni pour régler le seuil.
- Le `val` d'origine (16 images) est écarté ; la **validation** = ~20 % du train, **découpée par patient**
  (aucun patient à la fois en train et en validation).
- Le découpage dépend uniquement de la seed (42) : l'**empreinte** affichée doit être la même chez les 3 étudiants.
- Prétraitement identique pour tous et dans l'application : gris → recadrage central 90 % → 224×224 → **CLAHE** → [0, 1]."""),
        code(EXPLORE_CODE), code(EXPLORE_FIG),
        md(f"""## e. Modèle et entraînement

- Backbone **{s['display']}** pré-entraîné sur ImageNet (la normalisation ImageNet est faite dans le modèle),
  tête : GlobalAveragePooling → **Dropout** → Dense(1) → sigmoïde.
- **Phase 1** : backbone gelé, seule la tête apprend (lr 1e-3).
- **Phase 2 (fine-tuning)** : les {s['ft']} dernières couches du backbone sont dégelées (BatchNorm toujours gelées),
  lr 1e-5.
- **Early stopping** sur `val_loss` dans chaque phase, réduction du lr sur plateau ; on garde le meilleur `val_loss`
  des deux phases.
- Déséquilibre (≈ 3 pneumonies pour 1 normal) : **poids de classes** + **augmentation** sur le train uniquement
  (rotation, zoom, translation, luminosité, contraste ; pas de retournement : le cœur est à gauche)."""),
        code(fill('''BATCH_SIZE = 32
HPARAMS = {"epochs_head": 6, "lr_head": 1e-3, "epochs_fine": 12, "lr_fine": 1e-5, "patience": 4, "dropout": 0.3}

from src.training import get_frames, QUICK_HPARAMS
train_df, val_df, test_df = get_frames(df, quick=QUICK)
train_ds = D.make_dataset(train_df, training=True, batch_size=BATCH_SIZE)
val_ds = D.make_dataset(val_df, batch_size=BATCH_SIZE)
test_ds = D.make_dataset(test_df, batch_size=BATCH_SIZE)
class_weight = D.class_weights(train_df.label.values)
print({k: len(v) for k, v in [("train", train_df), ("val", val_df), ("test", test_df)]}, "| poids des classes :", class_weight)

preview, _ = M.build_model("%%MODEL%%", weights=None)
print(f"%%DISPLAY%% : {preview.count_params():,} paramètres | couche Grad-CAM : {M.GRADCAM_LAYERS['%%MODEL%%']}")
del preview''', **kw)),
        code(fill('''hp = {**HPARAMS, **(QUICK_HPARAMS if QUICK else {})}
model, history, seconds = M.train_model("%%MODEL%%", train_ds, val_ds, class_weight, MODELS_DIR, hp,
                                        weights=None if QUICK else "imagenet")
print(f"Entraînement terminé en {seconds / 60:.1f} min -> {MODELS_DIR / '%%MODEL%%.keras'}")''', **kw)),
        md("## f. Courbes d'apprentissage\n\nLa ligne pointillée marque le début du fine-tuning (phase 2)."),
        code(fill('''E.plot_history(history, "%%DISPLAY%%"); plt.show()''', **kw)),
        md("""## g. Évaluation complète sur le test

Le **rappel (sensibilité) est prioritaire** : une pneumonie classée « Normal » est l'erreur la plus grave.
Le seuil retenu est le **plus grand seuil qui garde un rappel ≥ 98 % sur la validation** ; le test ne sert qu'à
mesurer. Tout est enregistré dans `results/<modèle>/metrics.json` (format commun aux 3 étudiants)."""),
        code(fill('''summary = E.evaluate_and_save("%%MODEL%%", model, val_ds, test_ds, val_df, test_df, RESULTS_DIR, MODELS_DIR,
                             history, seconds, FINGERPRINT)
cols = ["threshold", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "fn", "fp"]
display(pd.DataFrame({"validation (seuil val)": summary["validation"], "test (seuil val)": summary["test"],
                      "test (seuil 0,5)": summary["test_at_0.5"]}).loc[cols].T.round(4))
print("IC 95 % du rappel sur le test :", np.round(summary["test"]["recall_ci95"], 3))
display(Img(filename=str(RESULTS_DIR / "%%MODEL%%" / "test_cm_roc.png")))''', **kw)),
        md("""## h. Grad-CAM et analyse des erreurs

Grad-CAM (`src/gradcam.py`, générique pour les 3 modèles) montre les zones qui ont le plus pesé dans la décision.
On regarde : un vrai positif et un vrai négatif, puis les **faux négatifs** les plus « sûrs d'eux »
(pneumonies ratées) et les **faux positifs** les plus « sûrs d'eux ».
Questions à se poser : l'attention est-elle dans les poumons ? Sur des artefacts (bords, lettres, électrodes) ?"""),
        code(fill('''from src.gradcam import GradCAM, overlay
cam = GradCAM(model, M.GRADCAM_LAYERS["%%MODEL%%"])
thr = summary["threshold"]
pred_test = E.load_predictions(RESULTS_DIR, "%%MODEL%%", "test")
y, p = pred_test.y.values, pred_test.p.values
pred = (p >= thr).astype(int)

def show(indices, title, fname):
    if len(indices) == 0:
        print(title, ": aucun cas"); return
    fig, axes = plt.subplots(1, len(indices), figsize=(4 * len(indices), 4.4), squeeze=False)
    for ax, i in zip(axes[0], indices):
        x = D.preprocess_image(test_df.path.iloc[i])
        heat, prob = cam(D.to_model_input(x)[0], thr)
        ax.imshow(overlay(x, heat)); ax.axis("off")
        ax.set_title(f"vrai : {D.CLASSES[y[i]]} | prédit : {D.CLASSES[pred[i]]}\\np = {prob:.3f} ({test_df.subtype.iloc[i]})", fontsize=8)
    fig.suptitle(title); plt.tight_layout()
    fig.savefig(RESULTS_DIR / "%%MODEL%%" / fname, dpi=100, bbox_inches="tight"); plt.show()

rng = np.random.default_rng(D.SEED)
tp_i = np.where((y == 1) & (pred == 1))[0]; tn_i = np.where((y == 0) & (pred == 0))[0]
show([rng.choice(a) for a in (tp_i, tn_i) if len(a)], "%%DISPLAY%% : bonnes réponses (VP, VN)", "gradcam_exemples.png")
fn_i = np.where((y == 1) & (pred == 0))[0]; fp_i = np.where((y == 0) & (pred == 1))[0]
show(fn_i[np.argsort(p[fn_i])][:4], f"Faux négatifs ({len(fn_i)} au total) : pneumonies ratées", "faux_negatifs.png")
show(fp_i[np.argsort(-p[fp_i])][:4], f"Faux positifs ({len(fp_i)} au total)", "faux_positifs.png")''', **kw)),
        code('''# Rappel par sous-type (d'après les noms de fichiers) : les pneumonies virales sont-elles plus souvent ratées ?
sub = test_df.assign(pred=pred, y=y)
display(sub[sub.y == 1].groupby("subtype").pred.agg(rappel="mean", n="size").round(3))
print("Probabilités des faux négatifs :", np.round(np.sort(p[fn_i]), 3)[:10])'''),
        md("""**Analyse à rédiger** (2-3 phrases) : où regarde le modèle sur les bonnes réponses ? Les faux négatifs
sont-ils des pneumonies discrètes, virales, mal cadrées ? Les faux positifs ont-ils un point commun (contraste,
position, artefacts) ?"""),
        md(f"""## i. Sauvegarde et téléchargement

- `models/{m}.keras` : poids (≈ 20 à 95 Mo) → **pas dans Git** : à déposer dans le Google Drive partagé ou dans une
  GitHub Release (voir README).
- `results/{m}/` : `metrics.json`, `model_card.json` (seuil, couche Grad-CAM), prédictions, figures → **à committer**.

La cellule crée `{m}_resultats.zip` et le télécharge (Colab)."""),
        code(fill('''import shutil
bundle = Path("export_%%MODEL%%")
shutil.rmtree(bundle, ignore_errors=True)
(bundle / "models").mkdir(parents=True); (bundle / "results").mkdir()
for f in ["%%MODEL%%.keras", "%%MODEL%%.json"]:
    shutil.copy(MODELS_DIR / f, bundle / "models" / f)
shutil.copytree(RESULTS_DIR / "%%MODEL%%", bundle / "results" / "%%MODEL%%")
shutil.copy(RESULTS_DIR / "splits.csv", bundle / "results" / "splits.csv")
archive = shutil.make_archive("%%MODEL%%_resultats", "zip", bundle)
print("Archive :", archive, f"({Path(archive).stat().st_size / 1e6:.0f} Mo)")
if IN_COLAB:
    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        dest = Path("/content/drive/MyDrive/ComputerVision_resultats"); dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(archive, dest); print("Copié dans", dest)
    from google.colab import files
    files.download(archive)''', **kw)),
        md("## j. Conclusion"),
        code(fill('''t, v = summary["test"], summary["validation"]
print(f"""%%DISPLAY%% — seuil {summary['threshold']:.3f} (choisi sur la validation)
  test : rappel {t['recall']:.1%} (IC95 {t['recall_ci95'][0]:.1%}-{t['recall_ci95'][1]:.1%}) | spécificité {t['specificity']:.1%}
         précision {t['precision']:.1%} | F1 {t['f1']:.3f} | accuracy {t['accuracy']:.1%} | ROC-AUC {t['roc_auc']:.3f}
         {t['fn']} faux négatifs / {t['fn'] + t['tp']} pneumonies, {t['fp']} faux positifs / {t['fp'] + t['tn']} normaux
  validation : rappel {v['recall']:.1%} | spécificité {v['specificity']:.1%} | durée {summary['train_minutes']} min""")''', **kw)),
        md(f"""**Forces** : {s['strengths']} ; seuil réglé pour un rappel élevé (peu de pneumonies ratées).

**Limites** : {s['limits']} ; un rappel très élevé se paie en faux positifs (spécificité plus basse) ;
données pédiatriques d'un seul centre, pas de validation externe ; Grad-CAM est un indice visuel, pas une
localisation de lésion.

*À compléter avec vos chiffres : écart validation / test, nombre de faux négatifs, ce que montrent les cartes.*

**Étape suivante** : committer `results/{m}/` et ce notebook sur la branche `{s['branch']}`, déposer
`models/{m}.keras` sur le Drive partagé ou la Release, puis ouvrir une Pull Request (voir `CONTRIBUTING.md`)."""),
    ]
    return cells


def integration_notebook(repo: str, names: list[str]) -> list:
    kw = dict(REPO=repo, BRANCH="main")
    team = "\n".join(f"| {names[i]} | {s['display']} | `{s['branch']}` |" for i, s in enumerate(STUDENTS))
    return [
        md(f"""{badge(repo, 'main', '04_comparaison_integration.ipynb')}

# 04 — Comparaison des 3 modèles et intégration (travail commun)

| Étudiant | Modèle | Branche |
|---|---|---|
{team}

À lancer **après fusion des 3 Pull Requests** : les métriques `results/<modèle>/` des 3 étudiants sont alors
dans `main`.

| § | Section |
|---|---|
| 1 | Métriques des 3 modèles et tableau comparatif |
| 2 | Ensemble (moyenne des probabilités) |
| 3 | Courbes ROC superposées, matrices de confusion côte à côte |
| 4 | Décalage validation → test (spécificité selon le seuil, métriques au seuil 0,5) |
| 5 | Grad-CAM des 3 modèles sur les mêmes images (nécessite les poids) |
| 6 | Désaccords et erreurs communes |
| 7 | Conclusion : modèle recommandé |"""),
        md(SETUP_MD), code(fill(SETUP_CODE, **kw)),
        md("""## 1. Métriques des 3 modèles

Chaque modèle est évalué sur le **même test**, avec **son** seuil choisi sur la validation (rappel ≥ 98 %).
On vérifie d'abord que les 3 étudiants ont bien utilisé **le même découpage** (même empreinte)."""),
        code('''metrics = E.load_metrics(RESULTS_DIR, M.MODEL_NAMES)
missing = [n for n in M.MODEL_NAMES if n not in metrics]
print("Modèles évalués :", list(metrics), "| manquants :", missing or "aucun")
assert len(metrics) >= 2, "Il faut les résultats d'au moins 2 étudiants (results/<modèle>/metrics.json)"
prints = {n: m.get("splits_fingerprint") for n, m in metrics.items()}
print("Empreintes du découpage :", prints)
assert len(set(prints.values())) == 1, "Les étudiants n'ont pas utilisé le même découpage : résultats non comparables"
table = E.comparison_table(metrics)
display(table.round(4))'''),
        md("""## 2. Ensemble : moyenne des probabilités

Les prédictions des 3 modèles sont alignées image par image ; l'ensemble prend la **moyenne des probabilités**.
Son seuil est choisi **sur la validation** avec la même règle (rappel ≥ 98 %), puis il est mesuré sur le test.
Ses fichiers sont écrits dans `results/ensemble/` (l'application les lit pour son seuil)."""),
        code('''ens_summary, merged = E.build_ensemble(RESULTS_DIR, list(metrics))
metrics = E.load_metrics(RESULTS_DIR)            # 3 modèles + ensemble
table = E.comparison_table(metrics)
(RESULTS_DIR / "figures").mkdir(exist_ok=True)
table.to_csv(RESULTS_DIR / "comparison.csv")
display(table.round(4))'''),
        md("## 3. Courbes ROC, matrices de confusion, comparaison des métriques"),
        code('''fig_dir = RESULTS_DIR / "figures"
E.plot_roc_all(RESULTS_DIR, path=fig_dir / "roc_all.png"); plt.show()
E.plot_confusions(RESULTS_DIR, metrics, fig_dir / "confusions_all.png"); plt.show()
E.plot_comparison(metrics, fig_dir / "comparison.png"); plt.show()'''),
        md("""## 4. Décalage validation → test

La validation est tirée du dossier `train` de Kermany (mêmes conditions d'acquisition que l'entraînement), alors que
le dossier `test` officiel provient d'un lot différent. Si les radios **normales** du test sont plus difficiles,
la spécificité mesurée sur la validation sera **trop optimiste**, et le seuil réglé pour un rappel de 98 % sur la
validation produira beaucoup de fausses alertes sur le test.

Cette section **décrit** l'écart ; elle ne sert **pas** à re-choisir le seuil (ce serait régler le modèle sur le
test, donc annoncer une performance gonflée). Elle compare :
- les métriques au **seuil retenu** (choisi sur la validation) et au **seuil naïf 0,5** ;
- la spécificité et le rappel en fonction du seuil, sur la validation et sur le test ;
- la distribution des probabilités prédites pour les radios **normales** (validation vs test)."""),
        code('''rows = {}
for n, m in metrics.items():
    v, te, t05 = m["validation"], m["test"], m.get("test_at_0.5", {})
    rows[m["display_name"]] = {
        "seuil retenu": m["threshold"],
        "rappel val": v["recall"], "rappel test": te["recall"],
        "spécificité val": v["specificity"], "spécificité test": te["specificity"],
        "écart spécificité": te["specificity"] - v["specificity"],
        "AUC val": v["roc_auc"], "AUC test": te["roc_auc"],
        "FP test (seuil retenu)": te["fp"],
        "rappel test @0,5": t05.get("recall", np.nan), "spécificité test @0,5": t05.get("specificity", np.nan),
        "FN test @0,5": t05.get("fn", np.nan), "FP test @0,5": t05.get("fp", np.nan),
    }
shift = pd.DataFrame(rows).T
shift.to_csv(RESULTS_DIR / "decalage_val_test.csv")
display(shift.style.format("{:.3f}", subset=[c for c in shift.columns if not c.startswith(("FP", "FN"))])
                   .format("{:.0f}", subset=[c for c in shift.columns if c.startswith(("FP", "FN"))]))
n_norm = int((merged["test"].y == 0).sum())
print(f"Radios normales dans le test : {n_norm}")
for name, gap in shift["écart spécificité"].items():
    print(f"  {name:28s} écart de spécificité {gap:+.3f}  ->  environ {round(-gap * n_norm) + 0:+d} fausses alertes "
          "par rapport à ce qu'annonçait la validation")'''),
        code('''from sklearn.metrics import roc_curve
cols = [n for n in M.MODEL_NAMES if n in merged["val"].columns] + ["p"]
label = {**{n: M.DISPLAY_NAMES[n] for n in M.MODEL_NAMES}, "p": M.DISPLAY_NAMES["ensemble"]}
thr_of = {**{n: metrics[n]["threshold"] for n in cols if n != "p"}, "p": ens_summary["threshold"]}
fig, axes = plt.subplots(len(cols), 2, figsize=(12, 3.2 * len(cols)), squeeze=False)
grid_t = np.linspace(0, 1, 201)
for (ax_c, ax_h), c in zip(axes, cols):
    for split, ls in [("val", "-"), ("test", "--")]:
        d = merged[split]
        y, p = d.y.to_numpy(), d[c].to_numpy()
        spec = [((p < t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in grid_t]
        rec = [((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in grid_t]
        ax_c.plot(grid_t, spec, ls, color="tab:blue", label=f"spécificité {split}")
        ax_c.plot(grid_t, rec, ls, color="tab:red", label=f"rappel {split}")
        ax_h.hist(p[y == 0], bins=40, range=(0, 1), alpha=0.5, density=True, label=f"normales {split}")
    for ax in (ax_c, ax_h):
        ax.axvline(thr_of[c], color="k", lw=1, label=f"seuil retenu ({thr_of[c]:.2f})")
        ax.axvline(0.5, color="grey", lw=1, ls=":", label="seuil 0,5")
    ax_c.set_title(f"{label[c]} : spécificité / rappel selon le seuil"); ax_c.set_xlabel("seuil")
    ax_c.set_ylim(0, 1.02); ax_c.legend(fontsize=7, loc="lower left")
    ax_h.set_title(f"{label[c]} : probabilité prédite sur les radios NORMALES"); ax_h.set_xlabel("p(pneumonie)")
    ax_h.legend(fontsize=7)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "figures" / "decalage_val_test.png", dpi=100, bbox_inches="tight"); plt.show()'''),
        md("""**Lecture** : si la courbe de spécificité du test (tirets bleus) est nettement sous celle de la validation au
seuil retenu, et si l'histogramme des normales du test est décalé vers la droite, les radios normales du test sont
jugées « plus pneumoniques » que celles de la validation : c'est un **décalage de distribution**, pas une erreur
de code. Les métriques au seuil 0,5 montrent l'autre extrémité du compromis : moins de fausses alertes, mais
plus de pneumonies ratées.

**À rédiger** : ampleur de l'écart pour chaque modèle ; quel modèle (ou l'ensemble) y résiste le mieux ;
conséquence pour un usage réel (un outil réglé sur un hôpital doit être **re-validé** sur les images d'un autre
avant usage, et son seuil ré-ajusté sur une validation **locale**, jamais sur le test)."""),
        md("""## 5. Grad-CAM des 3 modèles sur les mêmes images

Nécessite les poids `models/<modèle>.keras`. Le notebook les cherche dans `models/`, sinon les télécharge depuis la
**GitHub Release** `RELEASE_TAG` du dépôt (voir README). Si un poids manque, ce modèle est simplement ignoré."""),
        code(fill('''RELEASE_TAG = "poids-v1"
for n in metrics:
    if n != "ensemble" and not (MODELS_DIR / f"{n}.keras").exists():
        M.download_weights(n, f"https://github.com/%%REPO%%/releases/download/{RELEASE_TAG}/{n}.keras", MODELS_DIR)
status = M.model_status(MODELS_DIR, RESULTS_DIR)
WITH_WEIGHTS = [n for n in M.MODEL_NAMES if status[n]["ok"]]
print("Modèles avec poids :", WITH_WEIGHTS)
for n, s in status.items():
    if not s["ok"]:
        print(" -", n, ":", s["message"])''', **kw)),
        md("Téléchargement du dataset (seulement si des poids sont disponibles ; identifiants Kaggle : voir les "
           "notebooks étudiants, section c)."),
        code("if WITH_WEIGHTS:\n" + textwrap.indent(DATA_CODE, "    ")),
        code('''from src.gradcam import GradCAM, overlay
if WITH_WEIGHTS:
    loaded = {n: M.load_model(n, MODELS_DIR, RESULTS_DIR) for n in WITH_WEIGHTS}
    cams = {n: GradCAM(m, c["gradcam_layer"]) for n, (m, c) in loaded.items()}
    t = merged["test"]
    ens_thr = ens_summary["threshold"]

    def grid(rows, title, fname):
        fig, axes = plt.subplots(len(rows), len(WITH_WEIGHTS) + 1,
                                 figsize=(3.6 * (len(WITH_WEIGHTS) + 1), 3.8 * len(rows)), squeeze=False)
        for row, i in zip(axes, rows):
            x = D.preprocess_image(Path(data_dir) / t.relpath.iloc[i])
            row[0].imshow(x[..., 0], cmap="gray")
            row[0].set_title(f"vrai : {D.CLASSES[t.y.iloc[i]]}\\nensemble p = {t.p.iloc[i]:.3f} (seuil {ens_thr:.2f})", fontsize=8)
            for ax, n in zip(row[1:], WITH_WEIGHTS):
                thr = loaded[n][1]["threshold"]
                heat, p = cams[n](D.to_model_input(x)[0], thr)
                ax.imshow(overlay(x, heat))
                ax.set_title(f"{M.DISPLAY_NAMES[n]} : {'PNEUMONIA' if p >= thr else 'NORMAL'}\\np = {p:.3f} (seuil {thr:.2f})", fontsize=8)
            for ax in row: ax.axis("off")
        fig.suptitle(title); plt.tight_layout()
        fig.savefig(RESULTS_DIR / "figures" / fname, dpi=100, bbox_inches="tight"); plt.show()

    rng = np.random.default_rng(D.SEED)
    sample = list(rng.choice(np.where(t.y == 1)[0], 2, replace=False)) + list(rng.choice(np.where(t.y == 0)[0], 2, replace=False))
    grid(sample, "Grad-CAM : mêmes radios, 3 modèles", "gradcam_3_modeles.png")
else:
    print("Aucun poids disponible : section ignorée.")'''),
        md("""## 6. Désaccords et erreurs communes

Un ensemble n'apporte quelque chose que si les modèles **ne se trompent pas sur les mêmes images**."""),
        code('''t = merged["test"]
names = [n for n in M.MODEL_NAMES if n in t.columns]
preds = pd.DataFrame({n: (t[n] >= metrics[n]["threshold"]).astype(int) for n in names})
errors = preds.ne(t.y, axis=0)
display(errors.sum().rename("erreurs sur le test").to_frame().T)
print("Images mal classées par TOUS les modèles :", int(errors.all(axis=1).sum()))
print("Images où les modèles ne sont pas d'accord :", int((preds.nunique(axis=1) > 1).sum()), "/", len(t))
fn_ens = ((t.p < ens_summary["threshold"]) & (t.y == 1)).sum()
print("Faux négatifs : ", {n: int(((preds[n] == 0) & (t.y == 1)).sum()) for n in names}, "| ensemble :", int(fn_ens))
if WITH_WEIGHTS:
    dis = np.where(preds.nunique(axis=1) > 1)[0]
    if len(dis):
        grid(list(dis[:3]), "Images où les modèles sont en désaccord", "gradcam_desaccords.png")'''),
        md("""## 7. Conclusion : modèle recommandé

**Règle de choix, fixée à l'avance et appliquée sur la validation** (choisir sur le test reviendrait à tricher) :
parmi les candidats (3 modèles + ensemble) dont le rappel de validation atteint 98 %, celui qui a la **meilleure
spécificité de validation** (le moins de fausses alertes), puis la meilleure AUC. Le test sert ensuite à annoncer
une performance honnête."""),
        code('''best, reason = E.select_best(metrics)
print("Modèle recommandé :", reason)
display(table.loc[[metrics[best]["display_name"]]].round(4))
import json
(RESULTS_DIR / "recommendation.json").write_text(json.dumps({"recommended": best, "reason": reason}, indent=2, ensure_ascii=False), encoding="utf-8")
if IN_COLAB:
    import shutil
    from google.colab import files
    files.download(shutil.make_archive("integration_resultats", "zip", ".", "results"))'''),
        md("""**À rédiger** (avec vos chiffres) :
- quel modèle est recommandé, et pourquoi (rappel, spécificité, AUC, coût d'inférence sur CPU) ;
- l'ensemble apporte-t-il un gain ? (moins de faux négatifs ? meilleure AUC ? au prix de 3× plus de calcul) ;
- les 3 modèles regardent-ils les mêmes zones (Grad-CAM) ? erreurs communes ;
- limites : données pédiatriques d'un seul centre, pas de validation externe, **décalage validation → test**
  (section 4 : spécificité bien plus basse sur le test qu'annoncé par la validation) ;
  **outil d'aide à la décision, ne remplace pas l'avis d'un médecin**."""),
    ]


def write(cells, fname):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"}}
    OUT.mkdir(exist_ok=True)
    nbf.write(nb, OUT / fname)
    print("écrit", OUT / fname)


def load_team() -> dict:
    if TEAM_FILE.exists():
        return json.loads(TEAM_FILE.read_text(encoding="utf-8"))
    return {"repo": REPO_PLACEHOLDER, "names": DEFAULT_NAMES}


def update_docs(old: dict, new: dict):
    """Remplace dépôt et noms dans README.md et CONTRIBUTING.md."""
    for doc in ["README.md", "CONTRIBUTING.md"]:
        p = ROOT / doc
        if not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        s = s.replace(old["repo"], new["repo"])
        for a, b in zip(old["names"], new["names"]):
            s = s.replace(a, b)
        p.write_text(s, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["1", "2", "3", "integration"],
                    help="notebooks à générer (défaut : tous)")
    ap.add_argument("--repo", help="dépôt GitHub au format compte/depot")
    ap.add_argument("--names", nargs=3, help="noms des étudiants 1, 2 et 3")
    args = ap.parse_args()

    team = load_team()
    new = {"repo": args.repo or team["repo"], "names": args.names or team["names"]}
    if new != team:
        update_docs(team, new)
        TEAM_FILE.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        team = new
    only = args.only or ["1", "2", "3", "integration"]
    for i, s in enumerate(STUDENTS):
        if str(s["n"]) in only:
            write(student_notebook(s, team["repo"], team["names"][i]), s["file"])
    if "integration" in only:
        write(integration_notebook(team["repo"], team["names"]), "04_comparaison_integration.ipynb")


if __name__ == "__main__":
    main()
