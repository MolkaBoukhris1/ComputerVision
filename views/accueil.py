"""Accueil : accès rapide, chiffres clés et dernières analyses."""
from datetime import datetime

import streamlit as st

from src import models as M
from src import ui

user = ui.require_user()
predictors, status = ui.models_state()

if st.session_state.pop("welcome", False):
    st.toast(f"Bienvenue {user.greeting_name} ! Votre compte est créé.", icon="🎉")

s = ui.history().stats(user.id)
_all = ui.history().to_dataframe(user.id)
n_review = int(ui.to_review(_all).sum()) if not _all.empty else 0
chips = [f"🩻 {s['total']} analyse(s) réalisée(s)"]
if n_review:
    chips.append(f"⚠️ {n_review} cas à relire")
st.markdown(
    f"<div class='hero'><div class='hello'>{ui.salutation()} {ui.esc(user.greeting_name)} 👋</div>"
    f"<div class='sub'>Déposez une radiographie thoracique : résultat en quelques secondes, "
    f"avec la carte des zones analysées et un rapport PDF.</div>"
    f"<div class='chips'>{''.join(f'<span class=chip>{c}</span>' for c in chips)}</div></div>",
    unsafe_allow_html=True)

c_cta, c_dash, c_help, _ = st.columns([1, 1, 1, 1.4])
if c_cta.button("Nouvelle analyse", type="primary", icon=":material/radiology:", width="stretch"):
    st.switch_page(ui.PAGES["analyse"])
if c_dash.button("Tableau de bord", icon=":material/dashboard:", width="stretch"):
    st.switch_page(ui.PAGES["tableau_de_bord"])
if c_help.button("Lire les résultats", icon=":material/help:", width="stretch"):
    st.switch_page(ui.PAGES["aide"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("🩻 Analyses", s["total"], border=True)
m2.metric("🔴 Suspicion", s["pneumonie"], border=True)
m3.metric("🟢 Sans signe", s["normal"], border=True)
m4.metric("⚠️ À relire", n_review, border=True,
          help="Résultat discordant ou cas limite (certitude faible) : à relire en priorité.")

left, right = st.columns([1.6, 1])
with left:
    with st.container(border=True):
        st.markdown("#### Dernières analyses")
        df = ui.history().to_dataframe(user.id, limit=6)
        if df.empty:
            st.info("Vous n'avez encore réalisé aucune analyse. Commencez par **Nouvelle analyse**.")
        else:
            cols = ["id", "Date", "patient_ref", "Résultat"] + (["ensemble_probability"] if user.technical else [])
            view = df.assign(
                Date=df.created_at.map(lambda d: datetime.fromisoformat(d).strftime("%d/%m/%Y %H:%M")),
                patient_ref=df.patient_ref.fillna("-"),
                Résultat=df.ensemble_label.map(lambda l: ui.clinical_label(l) if l else "-"),
            )[cols]
            st.dataframe(view, hide_index=True, width="stretch", column_config={
                "id": st.column_config.NumberColumn("N°", format="%d"), "patient_ref": "Référence",
                "ensemble_probability": st.column_config.ProgressColumn(
                    "P(pneumonie)", min_value=0.0, max_value=1.0, format="%.2f"),
            })
            st.page_link(ui.PAGES["historique"], label="Voir tout l'historique", icon=":material/history:")

with right:
    with st.container(border=True):
        if user.technical:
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
        else:
            st.markdown("#### Bon à savoir")
            st.markdown("- Réglé pour détecter **au moins 98 % des pneumonies** : il préfère une fausse alerte "
                        "à une pneumonie manquée.\n"
                        "- Un résultat **discordant** ou **limite** est signalé : à relire en priorité.\n"
                        "- Les **zones rouges** montrent ce qui a guidé l'outil, pas une lésion.")
            st.caption("Les détails techniques peuvent être affichés dans **Mon compte**.")

with st.container(border=True):
    st.markdown("#### Comment ça marche")
    ui.steps([
        "<b>Déposez</b> une radiographie thoracique de face (JPEG ou PNG), avec si besoin une référence de dossier.",
        "L'outil l'analyse <b>trois fois, avec trois réseaux de neurones différents</b>, et combine les résultats.",
        "Lisez le <b>résultat</b>, son <b>niveau de certitude</b> et la carte des zones qui l'ont guidé.",
        "Téléchargez le <b>rapport PDF</b> ; retrouvez l'analyse dans l'<b>historique</b> et le <b>tableau de bord</b>.",
    ])
ui.disclaimer_short()
