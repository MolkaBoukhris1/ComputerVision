"""Aide : utilisation, lecture des résultats, méthode, limites, confidentialité, équipe."""
import streamlit as st

from src import models as M
from src import ui
from src.report import DISCLAIMER

ui.require_user()
ui.header("Aide et limites", "Comment utiliser l'outil, lire ses résultats, et ce qu'il ne fait pas.")

st.warning(f"**Ne remplace pas l'avis d'un médecin.** {DISCLAIMER}", icon=":material/warning:")

with st.expander("Utiliser l'application", expanded=True, icon=":material/radiology:"):
    ui.steps([
        "Ouvrez <b>Nouvelle analyse</b> et déposez une radiographie thoracique <b>de face</b> (JPEG ou PNG).",
        "Ajoutez si besoin une <b>référence de dossier</b> (jamais le nom du patient).",
        "Cliquez sur <b>Lancer l'analyse</b> : le résultat s'affiche en quelques secondes, sans GPU.",
        "Lisez le <b>résultat principal</b>, puis les cartes Grad-CAM de chaque modèle.",
        "Téléchargez le <b>rapport PDF</b> ; retrouvez l'analyse dans <b>Historique</b>.",
    ])

with st.expander("Lire les résultats", icon=":material/fact_check:"):
    st.markdown(f"""
- **Résultat principal (ensemble)** : moyenne des probabilités des 3 modèles, comparée au seuil de l'ensemble.
  C'est le résultat le plus fiable (meilleure AUC sur le test).
- **Seuil de décision** : il n'est pas 0,5. Il est choisi sur la validation pour **détecter au moins 98 % des
  pneumonies** : l'outil préfère une fausse alerte à une pneumonie ratée.
- **Score de confiance** : distance entre la probabilité et le seuil. 50 % = exactement sur le seuil
  (cas limite), 100 % = probabilité 0 (Normal) ou 1 (Pneumonie).
- **Vote** : nombre de modèles qui concluent à une pneumonie. Un **désaccord** signale un cas à relire.
- **Grad-CAM** : en rouge, les zones qui ont le plus pesé dans la décision. Sur une pneumonie, elles devraient
  être dans les poumons ; si elles sont ailleurs (texte, bords, cou), méfiance. Grad-CAM n'est **pas** une
  segmentation de la lésion.
""")

with st.expander("Méthode", icon=":material/science:"):
    st.markdown("""
- **Données** : *Chest X-Ray Images (Pneumonia)*, Kermany et al. (Kaggle) ; radiographies pédiatriques.
  Validation tirée de l'entraînement **par patient** (aucun patient dans deux lots) ; test officiel intact.
- **Prétraitement** identique pour tous : niveaux de gris, recadrage central, 224×224, CLAHE.
- **Modèles** : ResNet50, EfficientNetB0 et DenseNet121 pré-entraînés sur ImageNet, en 2 phases
  (tête seule, puis fine-tuning des dernières couches), poids de classes et augmentation.
- **Ensemble** : moyenne des probabilités, seuil choisi sur la validation avec la même règle.
""")

with st.expander("Limites", icon=":material/report:"):
    st.markdown("""
- Données **pédiatriques** d'un seul centre : les performances sur des adultes ou d'autres appareils sont inconnues.
- **Décalage validation → test** : la spécificité chute d'environ 95 % à 50 % sur le test ; il y a donc beaucoup
  de fausses alertes. L'outil doit être **revalidé localement** avant tout usage réel.
- Deux classes seulement (Normal / Pneumonie) : pas de distinction virale / bactérienne, ni d'autres pathologies.
- Ce n'est **pas un dispositif médical** : aucun marquage, aucune validation clinique.
""")

with st.expander("Confidentialité et sécurité", icon=":material/lock:"):
    st.markdown("""
- Les images ne sont **jamais enregistrées** : seule leur empreinte SHA-256 est conservée dans l'historique.
- Les comptes, l'historique et les mots de passe restent **sur cet ordinateur** (base SQLite locale).
- Les mots de passe sont **hachés** (PBKDF2-SHA256, 600 000 itérations, sel aléatoire), jamais stockés en clair.
- Chaque utilisateur ne voit que **son propre** historique.
""")

with st.expander("Équipe", icon=":material/groups:"):
    team = ui.team_names()
    for n in M.MODEL_NAMES:
        st.markdown(f"- **{M.DISPLAY_NAMES[n]}** : {ui.esc(team.get(n, '-'))}")
    st.caption("Projet de vision par ordinateur : 3 modèles entraînés séparément sur Colab, puis intégrés.")
