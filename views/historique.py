"""Historique des analyses de l'utilisateur connecté : filtres, export, suppression."""
from datetime import datetime

import pandas as pd
import streamlit as st

from src import ui

user = ui.require_user()
ui.header("Historique", "Vos analyses passées. Seule une empreinte de l'image est conservée, jamais l'image.")

df = ui.history().to_dataframe(user.id)
if df.empty:
    st.info("Aucune analyse pour l'instant.", icon=":material/info:")
    st.page_link(ui.PAGES["analyse"], label="Lancer une première analyse", icon=":material/radiology:")
    st.stop()

df["date"] = pd.to_datetime(df.created_at)
df["desaccord"] = df.votes.notna() & (df.votes > 0) & (df.votes < df.n_models)

# ---------------------------------------------------------------- Filtres
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.6, 1.2, 1.4, 1])
    search = f1.text_input("Rechercher", placeholder="Fichier ou référence", label_visibility="visible")
    labels = f2.multiselect("Résultat", ["Pneumonie", "Normal"], default=[], placeholder="Tous")
    first = df.date.min().date()
    period = f3.date_input("Période", value=(first, datetime.now().date()), format="DD/MM/YYYY")
    only_dis = f4.toggle("Discordants seulement", help="Analyses dont les résultats internes ne concordent pas")

view = df
if search:
    s = search.lower()
    view = view[view.filename.fillna("").str.lower().str.contains(s, regex=False)
                | view.patient_ref.fillna("").str.lower().str.contains(s, regex=False)]
if labels:
    view = view[view.ensemble_label.isin(labels)]
if isinstance(period, tuple) and len(period) == 2:
    start, end = period
    view = view[(view.date.dt.date >= start) & (view.date.dt.date <= end)]
if only_dis:
    view = view[view.desaccord]

c1, c2, c3 = st.columns(3)
c1.metric("Analyses affichées", len(view), border=True)
c2.metric("dont « Pneumonie »", int((view.ensemble_label == "Pneumonie").sum()), border=True)
c3.metric("dont discordants", int(view.desaccord.sum()), border=True)

table = view.assign(patient_ref=view.patient_ref.fillna("-"), Date=view.date.dt.strftime("%d/%m/%Y %H:%M"),
                    Accord=view.desaccord.map({True: "Discordant", False: "Concordant"}),
                    Résultat=view.ensemble_label.map(lambda l: ui.clinical_label(l) if l else "-"))
cols = ["id", "Date", "filename", "patient_ref", "Résultat", "Accord"]
if user.technical:
    cols += ["ensemble_probability", "ensemble_threshold", "resnet50_probability", "efficientnetb0_probability",
             "densenet121_probability"]
st.dataframe(
    table[cols],
    hide_index=True, width="stretch", height=min(42 + 35 * len(table), 520),
    column_config={
        "id": st.column_config.NumberColumn("N°", format="%d"),
        "filename": "Fichier", "patient_ref": "Référence",
        "ensemble_probability": st.column_config.ProgressColumn("P(ensemble)", min_value=0.0, max_value=1.0,
                                                                format="%.2f"),
        "ensemble_threshold": st.column_config.NumberColumn("Seuil", format="%.2f"),
        "resnet50_probability": st.column_config.NumberColumn("ResNet50", format="%.2f"),
        "efficientnetb0_probability": st.column_config.NumberColumn("EfficientNetB0", format="%.2f"),
        "densenet121_probability": st.column_config.NumberColumn("DenseNet121", format="%.2f"),
    })

export = view.drop(columns=["date", "desaccord", "user_id"]).rename(columns={
    "id": "numero", "created_at": "date", "image_sha256": "empreinte_sha256"})
st.download_button("Exporter en CSV", export.to_csv(index=False).encode("utf-8"),
                   f"historique_{datetime.now():%Y%m%d}.csv", "text/csv", icon=":material/download:")

# ---------------------------------------------------------------- Suppression
with st.expander("Supprimer des analyses"):
    d1, d2 = st.columns([2, 1], vertical_alignment="bottom")
    to_delete = d1.selectbox("Analyse à supprimer", df.id.tolist(), index=None, placeholder="Choisir un numéro",
                             format_func=lambda i: f"N° {i} · {df.set_index('id').filename[i]}")
    if d2.button("Supprimer", disabled=to_delete is None, width="stretch"):
        ui.history().delete(int(to_delete), user.id)
        st.toast(f"Analyse n° {to_delete} supprimée.")
        st.rerun()
    st.divider()
    confirm = st.checkbox("Je confirme vouloir effacer **tout** mon historique (irréversible).")
    if st.button("Effacer tout mon historique", disabled=not confirm, type="primary"):
        ui.history().clear(user.id)
        st.toast("Historique effacé.")
        st.rerun()
