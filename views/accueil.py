"""Tableau de bord : résumé de l'activité de l'utilisateur et accès rapide."""
from datetime import datetime

import streamlit as st

from src import models as M
from src import ui

user = ui.require_user()
predictors, status = ui.models_state()

if st.session_state.pop("welcome", False):
    st.toast(f"Bienvenue {user.first_name} ! Votre compte est créé.", icon="🎉")

ui.header(f"Bonjour {ui.esc(user.first_name)}",
          "Analysez une radiographie thoracique avec 3 réseaux de neurones et obtenez un rapport en PDF.")

c_cta, c_help, _ = st.columns([1, 1, 2])
if c_cta.button("Nouvelle analyse", type="primary", icon=":material/radiology:", width="stretch"):
    st.switch_page(ui.PAGES["analyse"])
if c_help.button("Lire les résultats", icon=":material/help:", width="stretch"):
    st.switch_page(ui.PAGES["aide"])

s = ui.history().stats(user.id)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Analyses réalisées", s["total"], border=True)
m2.metric("Résultat « Pneumonie »", s["pneumonie"], border=True)
m3.metric("Résultat « Normal »", s["normal"], border=True)
m4.metric("Modèles en désaccord", s["desaccords"], border=True,
          help="Analyses où les 3 modèles n'ont pas donné le même résultat : cas à relire en priorité.")

left, right = st.columns([1.6, 1])
with left:
    with st.container(border=True):
        st.markdown("#### Dernières analyses")
        df = ui.history().to_dataframe(user.id, limit=6)
        if df.empty:
            st.info("Vous n'avez encore réalisé aucune analyse. Commencez par **Nouvelle analyse**.")
        else:
            view = df.assign(
                Date=df.created_at.map(lambda d: datetime.fromisoformat(d).strftime("%d/%m/%Y %H:%M")),
            )[["id", "Date", "filename", "patient_ref", "ensemble_label", "ensemble_probability"]]
            st.dataframe(view, hide_index=True, width="stretch", column_config={
                "id": st.column_config.NumberColumn("N°", format="%d"),
                "filename": "Fichier", "patient_ref": "Référence",
                "ensemble_label": "Résultat",
                "ensemble_probability": st.column_config.ProgressColumn(
                    "P(pneumonie)", min_value=0.0, max_value=1.0, format="%.2f"),
            })
            st.page_link(ui.PAGES["historique"], label="Voir tout l'historique", icon=":material/history:")

with right:
    with st.container(border=True):
        st.markdown("#### État des modèles")
        for n in M.MODEL_NAMES:
            if n in predictors:
                st.markdown(f":green[●] **{M.DISPLAY_NAMES[n]}** · seuil {predictors[n].threshold:.3f}")
            else:
                st.markdown(f":red[●] **{M.DISPLAY_NAMES[n]}** · indisponible")
                st.caption(status[n]["message"])
        from src.inference import ensemble_card
        card = ensemble_card(ui.RESULTS_DIR)
        if card:
            st.markdown(f":blue[●] **Ensemble (moyenne des 3)** · seuil {card['threshold']:.3f}")
        st.page_link(ui.PAGES["modeles"], label="Performances détaillées", icon=":material/insights:")

with st.container(border=True):
    st.markdown("#### Comment ça marche")
    ui.steps([
        "<b>Téléversez</b> une radiographie thoracique de face (JPEG ou PNG).",
        "L'image est <b>prétraitée</b> automatiquement : niveaux de gris, recadrage, 224×224, contraste (CLAHE).",
        "<b>ResNet50, EfficientNetB0 et DenseNet121</b> l'analysent ; leur moyenne donne le "
        "<b>résultat principal</b>.",
        "Les cartes <b>Grad-CAM</b> montrent les zones qui ont le plus influencé chaque modèle.",
        "Téléchargez le <b>rapport PDF</b> ; l'analyse est ajoutée à votre historique.",
    ])
ui.disclaimer_short()
