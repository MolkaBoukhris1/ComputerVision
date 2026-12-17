"""Tableau de bord : activité, répartition des résultats, cas à relire."""
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from src import ui
from src.inference import confidence_of

user = ui.require_user()
ui.header("Tableau de bord", "Vue d'ensemble de vos analyses et des cas qui demandent une relecture.")

df = ui.history().to_dataframe(user.id)
if df.empty:
    st.info("Pas encore de données : le tableau de bord se remplit au fil de vos analyses.", icon=":material/info:")
    if st.button("Lancer une première analyse", type="primary", icon=":material/radiology:"):
        st.switch_page(ui.PAGES["analyse"])
    st.stop()

# ---------------------------------------------------------------- Préparation
df["date"] = pd.to_datetime(df.created_at)
df["jour"] = df.date.dt.normalize()
df["confiance"] = [confidence_of(p, t) for p, t in zip(df.ensemble_probability, df.ensemble_threshold)]
df["certitude"] = df.confiance.map(ui.certainty)
df["discordant"] = df.votes.notna() & (df.votes > 0) & (df.votes < df.n_models)
df["limite"] = [ui.is_borderline(p, t) for p, t in zip(df.ensemble_probability, df.ensemble_threshold)]
df["a_relire"] = df.discordant | df.limite
df["resultat"] = df.ensemble_label.map({"Pneumonie": "Pneumonie", "Normal": "Normal"}).fillna("?")

periods = {"7 derniers jours": 7, "30 derniers jours": 30, "Tout": None}
choice = st.segmented_control("Période", list(periods), default="30 derniers jours",
                              label_visibility="collapsed") or "Tout"
days = periods[choice]
view = df if days is None else df[df.date >= datetime.now() - timedelta(days=days)]
if view.empty:
    st.info("Aucune analyse sur cette période.", icon=":material/info:")
    st.stop()

# ---------------------------------------------------------------- Indicateurs
n = len(view)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Analyses", n, border=True)
k2.metric("Signes de pneumonie", f"{(view.resultat == 'Pneumonie').mean():.0%}", border=True,
          help="Part des analyses dont le résultat évoque une pneumonie.")
k3.metric("Cas à relire", int(view.a_relire.sum()), border=True,
          help="Résultat discordant entre les analyses, ou score proche du seuil de décision.")
k4.metric("Certitude élevée", f"{(view.certitude == 'élevée').mean():.0%}", border=True,
          help="Part des analyses dont le score est loin du seuil de décision.")

COLORS = alt.Scale(domain=["Pneumonie", "Normal"], range=[ui.RED, ui.GREEN])

# ---------------------------------------------------------------- Graphiques
left, right = st.columns([1.7, 1])
with left.container(border=True):
    st.markdown("##### Analyses par jour")
    per_day = view.groupby(["jour", "resultat"]).size().reset_index(name="analyses")
    st.altair_chart(
        alt.Chart(per_day).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("yearmonthdate(jour):O", title=None, axis=alt.Axis(format="%d/%m", labelAngle=0)),
            y=alt.Y("analyses:Q", title="Analyses", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("resultat:N", scale=COLORS, title="Résultat", legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("jour:T", title="Jour", format="%d/%m/%Y"),
                     alt.Tooltip("resultat:N", title="Résultat"), alt.Tooltip("analyses:Q", title="Analyses")],
        ).properties(height=260), width="stretch")
with right.container(border=True):
    st.markdown("##### Répartition des résultats")
    split = view.resultat.value_counts().rename_axis("resultat").reset_index(name="analyses")
    st.altair_chart(
        alt.Chart(split).mark_arc(innerRadius=55).encode(
            theta="analyses:Q",
            color=alt.Color("resultat:N", scale=COLORS, title=None, legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("resultat:N", title="Résultat"), alt.Tooltip("analyses:Q", title="Analyses")],
        ).properties(height=260), width="stretch")

left, right = st.columns([1, 1.7])
with left.container(border=True):
    st.markdown("##### Niveau de certitude")
    cert = view.certitude.value_counts().reindex(["élevée", "modérée", "faible"], fill_value=0)
    cert = cert.rename_axis("certitude").reset_index(name="analyses")
    st.altair_chart(
        alt.Chart(cert).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
            y=alt.Y("certitude:N", sort=["élevée", "modérée", "faible"], title=None),
            x=alt.X("analyses:Q", title="Analyses", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("certitude:N", legend=None, scale=alt.Scale(
                domain=["élevée", "modérée", "faible"], range=["#0b6bcb", "#84adea", ui.AMBER])),
            tooltip=["certitude:N", "analyses:Q"],
        ).properties(height=200), width="stretch")
    st.caption("Certitude faible = score proche du seuil : cas limite.")

with right.container(border=True):
    st.markdown("##### Cas à relire")
    todo = view[view.a_relire]
    if todo.empty:
        st.success("Aucun cas à relire sur cette période.", icon=":material/check_circle:")
    else:
        todo = todo.assign(
            patient_ref=todo.patient_ref.fillna("-"),
            Date=todo.date.dt.strftime("%d/%m/%Y %H:%M"),
            Résultat=todo.resultat.map(lambda l: ui.clinical_label(l) if l != "?" else "?"),
            Motif=[("Discordant" if d else "") + (" · " if d and l else "") + ("Cas limite" if l else "")
                   for d, l in zip(todo.discordant, todo.limite)])
        st.dataframe(todo[["id", "Date", "patient_ref", "Résultat", "Motif"]], hide_index=True, width="stretch",
                     height=min(42 + 35 * len(todo), 300),
                     column_config={"id": st.column_config.NumberColumn("N°", format="%d"),
                                    "patient_ref": "Référence"})
    if st.button("Ouvrir l'historique", icon=":material/history:"):
        st.switch_page(ui.PAGES["historique"])

# ---------------------------------------------------------------- Vue technique
if user.technical:
    with st.container(border=True):
        st.markdown("##### Distribution des probabilités (vue technique)")
        thr = float(view.ensemble_threshold.median())
        hist = alt.Chart(view).mark_bar(opacity=0.85).encode(
            x=alt.X("ensemble_probability:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="P(pneumonie), ensemble"),
            y=alt.Y("count():Q", title="Analyses"),
            color=alt.Color("resultat:N", scale=COLORS, title="Résultat"))
        rule = alt.Chart(pd.DataFrame({"seuil": [thr]})).mark_rule(strokeDash=[5, 4], color="#101828").encode(
            x="seuil:Q", tooltip=[alt.Tooltip("seuil:Q", format=".3f")])
        st.altair_chart((hist + rule).properties(height=220), width="stretch")
        st.caption(f"Trait pointillé : seuil de décision de l'ensemble ({thr:.3f}).")
