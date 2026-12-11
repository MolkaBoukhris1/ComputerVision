# Travailler à trois sur le dépôt

Règle d'or : **chacun committe depuis son propre compte**, sur **sa** branche, puis ouvre une **Pull Request vers
`main`**. Personne ne committe au nom d'un autre. `main` ne reçoit que des Pull Requests relues par un camarade.

| Étudiant | Branche | Notebook | Modèle |
|---|---|---|---|
| Molka Boukhris | `etudiant1-resnet50` | `notebooks/etudiant1_resnet50.ipynb` | ResNet50 |
| Tasnim Lammoun | `etudiant2-efficientnet` | `notebooks/etudiant2_efficientnet.ipynb` | EfficientNetB0 |
| Amina Kallel | `etudiant3-densenet121` | `notebooks/etudiant3_densenet121.ipynb` | DenseNet121 |
| Les 3 | `integration-interface` | `notebooks/04_comparaison_integration.ipynb`, `app.py` | Ensemble |

Dépôt : `https://github.com/MolkaBoukhris1/ComputerVision`

---

## 0. Une seule fois : la personne qui a créé le dépôt local

La partie commune (`src/`, `app.py`, notebook 04, README…) est déjà committée sur `main`, et les 5 branches existent
en local. Les 3 notebooks étudiants sont **générés mais pas committés** : chaque étudiant les committera lui-même.

1. Sur github.com : *New repository* → nom `ComputerVision`, **Public** (nécessaire pour cloner depuis Colab sans
   jeton), **sans** README ni .gitignore.
2. Renseigner le dépôt et les noms (met à jour les badges Colab, le README et ce fichier), committer sur `main` :
   ```
   python tools/build_notebooks.py --repo MolkaBoukhris1/ComputerVision --names "Prénom Nom 1" "Prénom Nom 2" "Prénom Nom 3"
   git add README.md CONTRIBUTING.md tools/team.json notebooks/04_comparaison_integration.ipynb
   git commit -m "Renseigne le dépôt GitHub et l'équipe"
   ```
3. Remettre les branches à jour sur `main` (elles ne contiennent encore aucun commit propre) et tout pousser :
   ```
   git branch -f etudiant1-resnet50 main
   git branch -f etudiant2-efficientnet main
   git branch -f etudiant3-densenet121 main
   git branch -f integration-interface main
   git remote add origin https://github.com/MolkaBoukhris1/ComputerVision.git
   git push -u origin main etudiant1-resnet50 etudiant2-efficientnet etudiant3-densenet121 integration-interface
   ```
4. Sur GitHub : *Settings > Collaborators* → inviter les 2 autres étudiants (droit *Write*).
   Conseillé : *Settings > Branches* → protéger `main` (Pull Request obligatoire, 1 approbation).

---

## 1. Chaque étudiant : récupérer le dépôt et se placer sur sa branche

Exemple pour l'étudiant 2 (remplacer la branche et le numéro selon le tableau). Python et Git installés.

```
git clone https://github.com/MolkaBoukhris1/ComputerVision.git
cd ComputerVision
git config user.name "Votre Prénom Nom"
git config user.email "adresse-de-votre-compte-github@exemple.com"
git switch etudiant2-efficientnet
```

`git config` (sans `--global`) règle l'identité **pour ce dépôt seulement** : vos commits sont bien à votre nom.

## 2. Générer et committer son notebook

```
pip install nbformat
python tools/build_notebooks.py --only 2
git add notebooks/etudiant2_efficientnet.ipynb
git commit -m "Ajoute le notebook EfficientNetB0 (étudiant 2)"
git push -u origin etudiant2-efficientnet
```

(Si la personne de l'étape 0 vous a transmis le fichier, vous pouvez aussi le copier dans `notebooks/` au lieu de le
générer : c'est le même.)

## 3. Lancer l'entraînement sur Colab

1. Ouvrir le badge **Open in Colab** de votre ligne dans le README (ou
   `https://colab.research.google.com/github/MolkaBoukhris1/ComputerVision/blob/etudiant2-efficientnet/notebooks/etudiant2_efficientnet.ipynb`).
2. *Exécution > Modifier le type d'exécution > GPU T4*.
3. Secrets Colab (icône 🔑) : `KAGGLE_USERNAME` et `KAGGLE_KEY` (depuis votre `kaggle.json`, voir section c du notebook).
4. *Exécution > Tout exécuter* (~20 à 40 min). Gardez l'onglet ouvert.
5. À la fin, `efficientnetb0_resultats.zip` est téléchargé. Gardez aussi le notebook exécuté :
   *Fichier > Télécharger > Télécharger le fichier .ipynb*.

Vérifiez que l'**empreinte du découpage** (section d) est la même que celle de vos camarades.

## 4. Committer ses résultats

Dans le dossier du dépôt, sur votre branche :

1. Dézipper `efficientnetb0_resultats.zip` à la racine du projet (il contient `models/` et `results/`).
2. Remplacer `notebooks/etudiant2_efficientnet.ipynb` par le notebook **exécuté** téléchargé depuis Colab
   (les graphiques restent visibles sur GitHub).
3. Committer (le `.keras` est ignoré par Git, c'est voulu) :
   ```
   git add results/efficientnetb0 results/splits.csv notebooks/etudiant2_efficientnet.ipynb
   git commit -m "Résultats EfficientNetB0 : métriques, figures, notebook exécuté"
   git push
   ```

Variante sans Git local : dans Colab, *Fichier > Enregistrer une copie dans GitHub* → votre dépôt et votre branche
(commit fait depuis votre compte GitHub). Les fichiers `results/` s'ajoutent ensuite via *Add file > Upload files*
sur GitHub, en choisissant votre branche.

## 5. Partager les poids

Sur GitHub : *Releases* → release **`poids-v1`** (la première personne la crée : *Draft a new release*, tag
`poids-v1`, *Publish*) → *Edit* → glisser `models/efficientnetb0.keras` → *Update release*.
Ou avec GitHub CLI : `gh release upload poids-v1 models/efficientnetb0.keras`.
Alternative : le dossier Google Drive partagé `ComputerVision_poids`.

## 6. Ouvrir la Pull Request

Sur GitHub : bandeau *Compare & pull request* (ou *Pull requests > New*) → **base : `main`**, **compare : votre branche**
→ titre « EfficientNetB0 : notebook et résultats » → décrire les chiffres clés (rappel, spécificité, AUC, nb de FN) →
demander la relecture d'un camarade. Avec GitHub CLI :

```
gh pr create --base main --head etudiant2-efficientnet --title "EfficientNetB0 : notebook et résultats" --body "Rappel test ..., spécificité ..., AUC ..."
```

Le relecteur vérifie : notebook exécuté sans erreur, `results/<modèle>/metrics.json` présent, même empreinte de
découpage, pas de `kaggle.json` ni de `.keras` dans les fichiers. Puis *Merge*.

---

## 7. Intégration (ensemble, après fusion des 3 Pull Requests)

```
git switch integration-interface
git pull
git merge origin/main
```

1. Ouvrir `notebooks/04_comparaison_integration.ipynb` dans Colab (badge du README), *Tout exécuter* : il lit les
   métriques des 3 modèles, calcule l'ensemble, trace les figures, télécharge les poids depuis la release `poids-v1`
   pour les Grad-CAM, et télécharge `integration_resultats.zip`.
2. Dézipper dans le projet, puis :
   ```
   git add results/ensemble results/figures results/comparison.csv results/recommendation.json notebooks/04_comparaison_integration.ipynb
   git commit -m "Intégration : ensemble, comparaison des 3 modèles, recommandation"
   git push
   gh pr create --base main --head integration-interface --title "Intégration des 3 modèles"
   ```
3. Tester l'application avec les 3 poids dans `models/` : `streamlit run app.py`.

## Bonnes pratiques

- `git pull` avant de commencer à travailler ; une modification de `src/` (code commun) passe par une Pull Request
  relue par les deux autres, car elle change les résultats de tout le monde.
- Ne jamais committer : `kaggle.json`, `models/*.keras`, `.venv/`, `history/` (déjà dans `.gitignore`).
- Messages de commit courts et explicites, en français.
