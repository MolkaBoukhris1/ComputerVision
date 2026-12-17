"""Mon compte : profil, mot de passe, suppression du compte."""
from datetime import datetime

import streamlit as st

from src import ui
from src.auth import MIN_PASSWORD, ROLE_INFO, ROLES, AuthError

user = ui.require_user()
ui.header("Mon compte", ui.esc(user.email))


def fmt(d):
    return datetime.fromisoformat(d).strftime("%d/%m/%Y à %H:%M") if d else "-"


s = ui.history().stats(user.id)
c1, c2, c3 = st.columns(3)
c1.metric("Membre depuis", datetime.fromisoformat(user.created_at).strftime("%d/%m/%Y"), border=True)
c2.metric("Analyses réalisées", s["total"], border=True)
c3.metric("Dernière connexion", fmt(user.last_login).split(" à ")[0], border=True)

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown("#### Profil")
        with st.form("profile"):
            name = st.text_input("Nom complet", value=user.full_name)
            role = st.selectbox("Profil", ROLES, index=ROLES.index(user.role) if user.role in ROLES else None,
                                placeholder="Choisissez votre profil",
                                format_func=lambda r: f"{ROLE_INFO[r][0]}  {r}")
            with st.expander("Quel profil choisir ?", icon=":material/info:"):
                ui.role_explanations()
            st.text_input("Adresse e-mail", value=user.email, disabled=True,
                          help="L'adresse e-mail sert d'identifiant et ne peut pas être modifiée.")
            if st.form_submit_button("Enregistrer", type="primary"):
                try:
                    ui.users().update_profile(user.id, name, role)
                except AuthError as exc:
                    st.error(str(exc))
                else:
                    st.toast("Profil mis à jour.")
                    st.rerun()

with right:
    with st.container(border=True):
        st.markdown("#### Changer de mot de passe")
        with st.form("password", clear_on_submit=True):
            current = st.text_input("Mot de passe actuel", type="password")
            new = st.text_input("Nouveau mot de passe", type="password",
                                help=f"Au moins {MIN_PASSWORD} caractères, avec une lettre et un chiffre.")
            confirm = st.text_input("Confirmer le nouveau mot de passe", type="password")
            if st.form_submit_button("Changer le mot de passe", type="primary"):
                try:
                    ui.users().change_password(user.id, current, new, confirm)
                except AuthError as exc:
                    st.error(str(exc))
                else:
                    st.success("Mot de passe modifié.")

with st.container(border=True):
    st.markdown("#### Affichage")
    tech = st.toggle("Afficher les détails techniques", value=user.technical,
                     help="Noms des 3 modèles, probabilités, seuils, cartes par modèle et page « Performances des "
                          "modèles ». Masqués par défaut pour les profils cliniques.")
    if tech != user.technical:
        ui.users().set_technical(user.id, tech)
        st.rerun()

with st.expander("Supprimer mon compte", icon=":material/delete:"):
    st.markdown("Votre compte **et tout votre historique** seront définitivement supprimés.")
    with st.form("delete_account"):
        pwd = st.text_input("Confirmez avec votre mot de passe", type="password")
        sure = st.checkbox("Je comprends que cette action est irréversible.")
        if st.form_submit_button("Supprimer définitivement"):
            try:
                ui.users().authenticate(user.email, pwd)
            except AuthError:
                st.error("Mot de passe incorrect.")
            else:
                if not sure:
                    st.error("Cochez la case de confirmation.")
                else:
                    ui.history().clear(user.id)
                    ui.users().delete(user.id)
                    ui.log_out()
                    st.rerun()
