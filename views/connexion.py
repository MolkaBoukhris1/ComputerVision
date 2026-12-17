"""Page de connexion."""
import time

import streamlit as st

from src import ui
from src.auth import AuthError

MAX_TRIES, LOCK_SECONDS = 5, 30

_, mid, _ = st.columns([1, 1.15, 1])
with mid:
    st.markdown("<h1 class='auth-title'>🫁 PneumoScan</h1>"
                "<div class='auth-sub'>Aide au diagnostic de la pneumonie sur radiographie thoracique</div>",
                unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Connexion")
        locked_until = st.session_state.get("locked_until", 0)
        with st.form("login"):
            email = st.text_input("Adresse e-mail", placeholder="nom@exemple.com")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if submitted:
            if time.time() < locked_until:
                st.error(f"Trop de tentatives. Réessayez dans {int(locked_until - time.time()) + 1} s.")
            elif not email or not password:
                st.error("Saisissez votre e-mail et votre mot de passe.")
            else:
                try:
                    user = ui.users().authenticate(email, password)
                except AuthError as exc:
                    tries = st.session_state.get("login_tries", 0) + 1
                    st.session_state.login_tries = tries
                    if tries >= MAX_TRIES:
                        st.session_state.locked_until = time.time() + LOCK_SECONDS
                        st.session_state.login_tries = 0
                    st.error(str(exc))
                else:
                    ui.log_in(user)
                    st.rerun()
        st.markdown("<div class='muted' style='text-align:center'>Pas encore de compte ?</div>",
                    unsafe_allow_html=True)
        st.page_link(ui.PAGES["inscription"], label="Créer un compte", icon=":material/person_add:")
    st.caption("⚠️ Outil pédagogique d'aide à la décision : il ne remplace pas l'avis d'un médecin. "
               "Les comptes et l'historique sont stockés uniquement sur cet ordinateur.")
