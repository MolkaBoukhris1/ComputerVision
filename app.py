"""Application Streamlit : aide au diagnostic de la pneumonie sur radiographie pulmonaire.

Lancement :  streamlit run app.py
Fonctionne sur CPU (aucun GPU requis). Comptes utilisateurs locaux (SQLite) ; chaque utilisateur a son
propre historique. Pages : connexion, inscription, accueil, nouvelle analyse, historique, modèles, aide, compte
(fichiers du dossier views/).
Dossiers modifiables : variables d'environnement PNEUMO_MODELS_DIR, PNEUMO_RESULTS_DIR, PNEUMO_HISTORY_DB.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # moins de messages TensorFlow

import streamlit as st

from src import ui

st.set_page_config(page_title="PneumoScan : aide au diagnostic", page_icon="🫁", layout="wide")
ui.inject_css()

user = ui.current_user()

if user is None:
    # Les pages protégées restent déclarées (une adresse ouverte directement ne donne pas « Page not found ») :
    # chacune appelle ui.require_user(), qui renvoie vers la connexion.
    nav = st.navigation([
        st.Page(ui.PAGES["connexion"], title="Connexion", icon=":material/login:", default=True),
        st.Page(ui.PAGES["inscription"], title="Inscription", icon=":material/person_add:"),
        *[st.Page(ui.PAGES[k]) for k in ["accueil", "tableau_de_bord", "analyse", "historique", "modeles", "aide",
                                         "compte"]],
    ], position="hidden")
else:
    # Le médecin n'a pas besoin de connaître les modèles : la page technique n'apparaît que si
    # « Afficher les détails techniques » est activé (par défaut pour les profils non cliniques).
    infos = [st.Page(ui.PAGES["aide"], title="Aide et limites", icon=":material/help:")]
    if user.technical:
        infos.insert(0, st.Page(ui.PAGES["modeles"], title="Performances des modèles", icon=":material/insights:"))
    nav = st.navigation({
        "": [st.Page(ui.PAGES["accueil"], title="Accueil", icon=":material/home:", default=True),
             st.Page(ui.PAGES["tableau_de_bord"], title="Tableau de bord", icon=":material/dashboard:")],
        "Diagnostic": [
            st.Page(ui.PAGES["analyse"], title="Nouvelle analyse", icon=":material/radiology:"),
            st.Page(ui.PAGES["historique"], title="Historique", icon=":material/history:"),
        ],
        "Informations": infos,
        "Compte": [st.Page(ui.PAGES["compte"], title="Mon compte", icon=":material/account_circle:")],
    })
    with st.sidebar:
        st.markdown(f"**{ui.esc(user.full_name)}**  \n<span class='muted'>{ui.esc(user.role or user.email)}</span>",
                    unsafe_allow_html=True)
        predictors, _ = ui.models_state()
        n_ok = len(predictors)
        if n_ok == 3:
            st.success("3 modèles sur 3 prêts" if user.technical else "Système prêt", icon=":material/check_circle:")
        elif n_ok:
            st.warning(f"{n_ok} modèle(s) sur 3 prêts" if user.technical else "Système en mode dégradé",
                       icon=":material/warning:")
        else:
            st.error("Aucun modèle chargé" if user.technical else "Système indisponible", icon=":material/error:")
        if st.button("Se déconnecter", icon=":material/logout:", width="stretch"):
            ui.log_out()
            st.rerun()
        ui.disclaimer_short()

nav.run()
