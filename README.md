# Aide au diagnostic de la pneumonie par radiographie pulmonaire

Projet Computer Vision en groupe de 3 : une radiographie (JPEG/PNG) → prétraitement (CLAHE) → **3 modèles**
(ResNet50, EfficientNetB0, DenseNet121) → **Normal / Pneumonie** avec score de confiance et carte **Grad-CAM** →
**ensemble** (moyenne des 3) → **rapport PDF** → historique. Framework : TensorFlow / Keras.

> ⚠️ **Outil d'aide à la décision à visée pédagogique. Il ne remplace en aucun cas l'avis d'un médecin.**

```
Radio → src/data.py (prétraitement commun) → 3 modèles (src/models.py) → Grad-CAM (src/gradcam.py)
      → ensemble (moyenne) → app.py (Streamlit) → rapport PDF (src/report.py) + historique SQLite (src/history.py)
```

## Équipe

| Étudiant | Module | Modèle | Notebook Colab |
|---|---|---|---|
| Molka Boukhris | M2 – modèle 1 · données et prétraitement | ResNet50 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MolkaBoukhris1/ComputerVision/blob/etudiant1-resnet50/notebooks/etudiant1_resnet50.ipynb) `notebooks/etudiant1_resnet50.ipynb` |
| Tasnim Lammoun | M2 – modèle 2 · évaluation et explicabilité | EfficientNetB0 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MolkaBoukhris1/ComputerVision/blob/etudiant2-efficientnet/notebooks/etudiant2_efficientnet.ipynb) `notebooks/etudiant2_efficientnet.ipynb` |
| Amina Kallel | M2 – modèle 3 · interface et rapport | DenseNet121 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MolkaBoukhris1/ComputerVision/blob/etudiant3-densenet121/notebooks/etudiant3_densenet121.ipynb) `notebooks/etudiant3_densenet121.ipynb` |
| Les 3 | M1 (commun) · intégration · M3 (interface) | Ensemble | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MolkaBoukhris1/ComputerVision/blob/main/notebooks/04_comparaison_integration.ipynb) `notebooks/04_comparaison_integration.ipynb` |

Les badges des notebooks étudiants fonctionnent une fois que chaque étudiant a poussé son notebook sur sa branche
(voir [CONTRIBUTING.md](CONTRIBUTING.md)). Branches : `main` (partie commune), `etudiant1-resnet50`,
`etudiant2-efficientnet`, `etudiant3-densenet121`, `integration-interface`.

## Structure

```
ComputerVision/
├── app.py                     # application Streamlit (3 modèles + ensemble)
├── train.py                   # entraînement en ligne de commande (alternative aux notebooks)
├── requirements.txt           # environnement local
├── requirements-colab.txt     # compléments pour Colab
├── src/                       # code COMMUN aux 3 étudiants
│   ├── data.py                # téléchargement Kaggle, splits (par patient), prétraitement CLAHE, augmentation, poids des classes
│   ├── models.py              # construction des 3 modèles, entraînement en 2 phases, sauvegarde / chargement
│   ├── evaluate.py            # seuil (validation), métriques, figures, ensemble, comparaison
│   ├── gradcam.py             # Grad-CAM générique + superposition
│   ├── training.py            # enchaînement complet d'un modèle (utilisé par train.py)
│   ├── inference.py           # image → 3 prédictions + Grad-CAM → ensemble (application)
│   ├── report.py              # rapport PDF (ReportLab)
│   └── history.py             # historique des analyses (SQLite)
├── notebooks/
│   ├── etudiant1_resnet50.ipynb       # sur la branche etudiant1-resnet50
│   ├── etudiant2_efficientnet.ipynb   # sur la branche etudiant2-efficientnet
│   ├── etudiant3_densenet121.ipynb    # sur la branche etudiant3-densenet121
│   └── 04_comparaison_integration.ipynb
├── models/                    # poids .keras (NON versionnés, voir « Poids des modèles »)
├── results/                   # splits.csv, <modele>/metrics.json, prédictions, figures (versionnés)
├── tests/smoke_test.py        # tests rapides du code
├── tools/                     # génération des notebooks, faux dataset de test
└── original/                  # notebooks d'origine, non modifiés
```

## Installation (local)

Python 3.10 à 3.13.

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\activate
```
```powershell
pip install -r requirements.txt
```
```powershell
python tests/smoke_test.py
```

Sous Windows natif, TensorFlow n'utilise pas le GPU : l'**application** tourne sur CPU (1 à 3 s pour les 3 modèles),
mais l'**entraînement** se fait sur **Google Colab** (notebooks étudiants).

## Entraînement (Google Colab, un notebook par étudiant)

1. Ouvrir son notebook via le badge ci-dessus, *Exécution > Modifier le type d'exécution > GPU T4*.
2. Identifiants Kaggle : créer `kaggle.json` (kaggle.com → *Settings* → *API* → *Create New Token*), puis les
   ajouter dans les **Secrets** Colab (`KAGGLE_USERNAME`, `KAGGLE_KEY`). Sans identifiants, le notebook utilise
   `kagglehub` (dataset public). Ne jamais committer `kaggle.json`.
3. *Exécution > Tout exécuter* (~20 à 40 min sur T4). À la fin, `<modele>_resultats.zip` est téléchargé :
   `models/<modele>.keras` + `results/<modele>/`.

Tous les étudiants utilisent **le même code `src/`** : même seed (42), même taille (224), même prétraitement, mêmes
splits (l'empreinte du découpage est affichée et vérifiée dans le notebook 04), même règle de seuil, mêmes métriques.

En ligne de commande (même code) : `python train.py --models densenet121`.

## Poids des modèles

Les fichiers `.keras` (≈ 20 à 95 Mo) **ne sont pas dans Git** (`.gitignore`). Deux façons de les partager :

- **GitHub Releases** (recommandé) : sur GitHub, *Releases > Draft a new release*, tag **`poids-v1`**, joindre
  `resnet50.keras`, `efficientnetb0.keras`, `densenet121.keras` (limite 2 Go par fichier). Le notebook 04 les télécharge
  automatiquement depuis cette release. Téléchargement manuel :
  `https://github.com/MolkaBoukhris1/ComputerVision/releases/download/poids-v1/<modele>.keras`
- **Google Drive partagé** : un dossier `ComputerVision_poids` partagé entre les 3 étudiants.

**Où les placer** : dans `models/` à la racine du projet :

```
models/resnet50.keras
models/efficientnetb0.keras
models/densenet121.keras
```

La fiche de chaque modèle (seuil de décision, couche Grad-CAM) est versionnée dans `results/<modele>/model_card.json` :
le `.keras` suffit. Un poids manquant n'empêche pas l'application de démarrer : elle l'indique clairement et
fonctionne avec les modèles présents.

## Lancement de l'application

```powershell
streamlit run app.py
```

- Téléversement JPEG/PNG, prétraitement automatique (même code que `src/data.py`).
- Les 3 modèles s'exécutent : résultat, confiance et Grad-CAM **côte à côte** ; résultat de l'**ensemble**
  (moyenne des probabilités, seuil choisi sur la validation par le notebook 04) mis en avant, avec le vote des modèles.
- Onglet **Comparaison des modèles** : métriques du test lues dans `results/`.
- **Rapport PDF** (image, résultats des 3 modèles + ensemble, Grad-CAM, date), **historique** SQLite (export CSV).
- Avertissement permanent ; fonctionne sans GPU.

## Méthode

- **Données** : *Chest X-Ray Images (Pneumonia)*, Kermany et al. (Kaggle `paultimothymooney/chest-xray-pneumonia`),
  5 856 radiographies pédiatriques. **Test d'origine (624) intact.** Le val d'origine (16 images) est écarté ;
  validation = ~20 % du train, **découpée par patient** (`StratifiedGroupKFold`, seed 42).
- **Prétraitement** : gris → recadrage central 90 % → 224×224 → CLAHE (clip 2, grille 8×8) → [0, 1] ;
  normalisation ImageNet propre à chaque backbone faite dans le modèle.
- **Déséquilibre** : poids de classes « balanced » + augmentation sur le train (rotation, zoom, translation,
  luminosité, contraste ; pas de retournement).
- **Modèles** : backbone ImageNet + GAP → Dropout 0,3 → Dense(1). Phase 1 backbone gelé (lr 1e-3), phase 2
  fine-tuning des dernières couches (lr 1e-5, BatchNorm gelées), early stopping, meilleur `val_loss` conservé.
- **Seuil (rappel prioritaire)** : plus grand seuil gardant un **rappel ≥ 98 % sur la validation** ; le test ne sert
  qu'à mesurer (accuracy, précision, rappel + IC 95 %, spécificité, F1, matrice de confusion, ROC-AUC).
- **Ensemble** : moyenne des probabilités des 3 modèles, seuil choisi sur la validation avec la même règle.
- **Choix du modèle recommandé** (notebook 04) : sur la validation, meilleure spécificité parmi les candidats
  atteignant le rappel cible, puis meilleure AUC.
- **Segmentation des poumons** (notebook d'origine `segmentation_poumons-1.ipynb`) : **non intégrée**. Le U-Net
  s'entraîne sur une autre base (radios adultes, masques fournis) car Kermany n'a pas de masques ; appliqué à des
  radios pédiatriques, un masque trop serré peut couper une opacité en bordure de poumon et dégrader le rappel, et
  l'utiliser imposerait de réentraîner les 3 classifieurs sur images masquées. Le gain attendu ne justifie pas ce
  coût dans le temps du projet ; piste d'amélioration (contrôler que l'attention Grad-CAM est dans les poumons).
  Le notebook reste disponible dans `original/`.

## Résultats

Produits sur Colab (pas encore lancés) :
- par modèle : `results/<modele>/metrics.json`, `test_cm_roc.png`, `history.png`, `faux_negatifs.png`, `faux_positifs.png` ;
- comparaison : `results/comparison.csv`, `results/figures/roc_all.png`, `confusions_all.png`, `gradcam_3_modeles.png`,
  `results/recommendation.json`.

| Modèle | Rappel | Spécificité | Précision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| ResNet50 | à compléter | | | | |
| EfficientNetB0 | | | | | |
| DenseNet121 | | | | | |
| Ensemble | | | | | |

Référence : le notebook d'origine (DenseNet121) obtenait sur le test : rappel 99,2 %, spécificité 59,0 %,
accuracy 84,1 %, ROC-AUC 0,955.

## Limites et éthique

- **Aide à la décision uniquement** : le résultat doit toujours être validé par un médecin.
- Données **pédiatriques** d'un seul centre : pas de validation externe ; performances non transposables telles
  quelles aux adultes, à d'autres appareils ou à d'autres pathologies.
- Le test de ce dataset est plus difficile que la validation : la spécificité réelle peut être plus basse.
- Rappel réglé à 98 % : davantage de fausses alertes en contrepartie.
- Identifiant patient déduit des noms de fichiers (pas de métadonnées).
- Grad-CAM est un indice visuel grossier (carte 7×7), pas une localisation de lésion.
- Confidentialité : l'application ne conserve que l'empreinte SHA-256 des images ; un usage réel demanderait
  anonymisation, hébergement conforme (RGPD / HDS), traçabilité et marquage CE (dispositif médical).

## Références
- Kermany D. et al., *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, 2018.
- Selvaraju R. et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017.
- He K. et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Tan M., Le Q., *EfficientNet: Rethinking Model Scaling for CNNs*, ICML 2019.
- Huang G. et al., *Densely Connected Convolutional Networks*, CVPR 2017.
- Rajpurkar P. et al., *CheXNet*, 2017.
