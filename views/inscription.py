"""Page d'inscription."""
import streamlit as st

from src import ui
from src.auth import MIN_PASSWORD, ROLE_INFO, ROLES, AuthError

_, mid, _ = st.columns([1, 1.3, 1])
with mid:
    st.markdown("<h1 class='auth-title'>🫁 PneumoScan</h1>"
                "<div class='auth-sub'>Créez votre compte pour analyser des radiographies "
                "et retrouver votre historique</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Inscription")
        with st.form("register"):
            full_name = st.text_input("Nom complet", placeholder="Prénom Nom")
            email = st.text_input("Adresse e-mail", placeholder="nom@exemple.com")
            role = st.selectbox("Profil", ROLES, index=None, placeholder="Choisissez votre profil",
                                format_func=lambda r: f"{ROLE_INFO[r][0]}  {r}",
                                help="Le profil adapte l'affichage : vue clinique ou vue technique.")
            with st.expander("Quel profil choisir ?", icon=":material/info:"):
                ui.role_explanations()
            c1, c2 = st.columns(2)
            password = c1.text_input("Mot de passe", type="password",
                                     help=f"Au moins {MIN_PASSWORD} caractères, avec une lettre et un chiffre.")
            confirm = c2.text_input("Confirmer le mot de passe", type="password")
            accept = st.checkbox("J'ai compris que cet outil est une aide à la décision à visée pédagogique "
                                 "et qu'il ne remplace pas l'avis d'un médecin.")
            submitted = st.form_submit_button("Créer mon compte", type="primary", width="stretch")
        if submitted:
            if not accept:
                st.error("Veuillez cocher la case d'avertissement pour continuer.")
            else:
                try:
                    user = ui.users().register(full_name, email, password, confirm, role)
                except AuthError as exc:
                    st.error(str(exc))
                else:
                    ui.log_in(user)
                    st.session_state.welcome = True
                    st.rerun()
        st.markdown("<div class='muted' style='text-align:center'>Déjà un compte ?</div>",
                    unsafe_allow_html=True)
        st.page_link(ui.PAGES["connexion"], label="Se connecter", icon=":material/login:")
