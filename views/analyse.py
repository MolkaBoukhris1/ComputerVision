"""Nouvelle analyse : téléversement -> 3 modèles + ensemble -> Grad-CAM -> rapport PDF."""
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import models as M
from src import ui
from src.report import DISCLAIMER, build_pdf_report

user = ui.require_user()
predictors, status = ui.models_state()

ui.header("Nouvelle analyse", "Téléversez une radiographie thoracique de face : les 3 modèles l'analysent "
                              "et leur moyenne donne le résultat principal.")

if not predictors:
    st.error(f"Aucun modèle utilisable dans `{ui.MODELS_DIR}`. Placez-y `resnet50.keras`, `efficientnetb0.keras` "
             "et `densenet121.keras` (release GitHub `poids-v1`, voir README).", icon=":material/error:")
    st.stop()
missing = [M.DISPLAY_NAMES[n] for n in M.MODEL_NAMES if n not in predictors]
if missing:
    st.warning(f"Modèle(s) indisponible(s) : {', '.join(missing)}. L'analyse utilise les "
               f"{len(predictors)} modèle(s) disponible(s).", icon=":material/warning:")

left, right = st.columns([1, 2.1], gap="large")

# ---------------------------------------------------------------- Étape 1 et 2 : saisie
with left:
    with st.container(border=True):
        st.markdown("##### 1. Radiographie")
        uploaded = st.file_uploader("Image JPEG ou PNG", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
        if uploaded is not None:
            st.image(uploaded, caption=uploaded.name, width="stretch")
        st.markdown("##### 2. Référence (facultatif)")
        patient_ref = st.text_input("Référence du dossier", max_chars=40, placeholder="ex. DOSSIER-0042",
                                    help="Un identifiant interne pour retrouver l'analyse. "
                                         "N'indiquez jamais le nom du patient.",
                                    label_visibility="collapsed")
        run = st.button("3. Lancer l'analyse", type="primary", width="stretch", icon=":material/play_arrow:",
                        disabled=uploaded is None)
    with st.expander("Options d'affichage"):
        alpha = st.slider("Opacité des cartes Grad-CAM", 0.1, 0.8, 0.4, 0.05)

# Le résultat courant est gardé en session : il ne disparaît pas quand on change une option.
current = st.session_state.get("current")
if uploaded is None or (current and current["sha"] != hashlib.sha256(uploaded.getvalue()).hexdigest()):
    current = st.session_state.current = None

if run and uploaded is not None:
    from src.inference import analyse

    try:
        with st.spinner(f"Analyse par {len(predictors)} modèle(s)… (quelques secondes sur CPU)"):
            x01, results, ens, sha = analyse(uploaded.getvalue(), predictors, ui.RESULTS_DIR)
    except Exception as exc:  # image illisible, format inattendu…
        with right:
            st.error(f"Analyse impossible : {exc}", icon=":material/error:")
        st.stop()
    analysis_id = ui.history().add(uploaded.name, sha, {r.name: r.probability for r in results},
                                   ens.label, ens.probability, ens.threshold, user_id=user.id,
                                   patient_ref=patient_ref, votes=ens.votes)
    current = st.session_state.current = {
        "sha": sha, "filename": uploaded.name, "x01": x01, "results": results, "ens": ens,
        "analysis_id": analysis_id, "patient_ref": patient_ref.strip(), "date": datetime.now()}

# ---------------------------------------------------------------- Résultat
with right:
    if current is None:
        with st.container(border=True):
            st.markdown("#### En attente d'une image")
            ui.steps(["Déposez une radiographie à gauche (glisser-déposer ou <b>Browse files</b>).",
                      "Ajoutez si besoin une référence de dossier (jamais le nom du patient).",
                      "Cliquez sur <b>Lancer l'analyse</b> : le résultat s'affiche ici en quelques secondes."])
            st.caption("L'image n'est jamais enregistrée : seule son empreinte SHA-256 est conservée dans "
                       "votre historique.")
        st.stop()

    from src.inference import overlay

    x01, results, ens = current["x01"], current["results"], current["ens"]
    n = len(results)
    color = ui.label_color(ens.label)
    agree = ens.votes in (0, n)
    borderline = abs(ens.probability - ens.threshold) < 0.1

    st.markdown(
        f"<div class='verdict' style='background:{color}'>"
        f"<div class='lbl'>Résultat principal · ensemble des {n} modèles</div>"
        f"<div class='val'>{ens.label}</div>"
        f"<div class='sub'>Score de confiance {ens.confidence:.0%} · {ens.votes} modèle(s) sur {n} "
        f"en faveur d'une pneumonie</div></div>", unsafe_allow_html=True)

    if not agree:
        st.warning("**Les modèles ne sont pas d'accord** : cas à relire avec attention par un médecin.",
                   icon=":material/report:")
    elif borderline:
        st.info("**Cas limite** : la probabilité est proche du seuil de décision. Relecture recommandée.",
                icon=":material/info:")
    if ens.threshold_source != "validation":
        st.caption("Seuil de l'ensemble provisoire (moyenne des seuils des modèles) : le notebook 04 "
                   "n'a pas encore fixé le seuil validé.")

    k1, k2, k3 = st.columns(3)
    k1.metric("Probabilité moyenne", f"{ens.probability:.3f}", border=True,
              help="Moyenne des probabilités de pneumonie données par les modèles.")
    k2.metric("Seuil de décision", f"{ens.threshold:.3f}", border=True,
              help="Choisi sur la validation pour détecter au moins 98 % des pneumonies.")
    k3.metric("Score de confiance", f"{ens.confidence:.0%}", border=True,
              help="Distance au seuil : 50 % = exactement sur le seuil, 100 % = probabilité 0 ou 1.")

    overlays = {r.name: overlay(x01, r.heatmap, alpha) for r in results}
    tab_cam, tab_detail, tab_img = st.tabs(["Cartes Grad-CAM", "Détail par modèle", "Image prétraitée"])
    with tab_cam:
        cols = st.columns(n)
        for col, r in zip(cols, results):
            with col:
                st.markdown(f"**{r.display_name}** {ui.pill(r.label)}", unsafe_allow_html=True)
                st.image(overlays[r.name], width="stretch")
                st.progress(min(max(r.probability, 0.0), 1.0),
                            text=f"P = {r.probability:.3f} · seuil {r.threshold:.3f}")
        st.caption("Rouge = zones qui ont le plus influencé la prédiction. Grad-CAM montre où le modèle "
                   "regarde, pas une lésion confirmée.")
    with tab_detail:
        st.dataframe(pd.DataFrame([{
            "Modèle": r.display_name, "Résultat": r.label, "P(pneumonie)": r.probability,
            "Seuil": r.threshold, "Confiance": r.confidence} for r in results]),
            hide_index=True, width="stretch", column_config={
                "P(pneumonie)": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                "Seuil": st.column_config.NumberColumn(format="%.3f"),
                "Confiance": st.column_config.NumberColumn(format="percent")})
        st.caption("Chaque modèle a son propre seuil, choisi sur la validation (rappel ≥ 98 %).")
    with tab_img:
        st.image(x01[..., 0], caption="Après prétraitement : recadrage, 224×224, CLAHE", width=320, clamp=True)

    pdf = build_pdf_report(
        x01,
        [{"display_name": r.display_name, "label": r.label, "probability": r.probability,
          "confidence": r.confidence, "threshold": r.threshold, "overlay": overlays[r.name]} for r in results],
        {"label": ens.label, "probability": ens.probability, "confidence": ens.confidence,
         "threshold": ens.threshold, "threshold_source": ens.threshold_source, "votes": ens.votes, "n_models": n},
        {"filename": current["filename"], "date": current["date"], "analysis_id": current["analysis_id"],
         "missing": missing, "user": user.full_name, "patient_ref": current["patient_ref"]})
    with st.container(border=True):
        c1, c2 = st.columns([2, 1], vertical_alignment="center")
        c1.markdown(f"**Analyse n° {current['analysis_id']}** enregistrée dans votre historique"
                    + (f" · référence {ui.esc(current['patient_ref'])}" if current["patient_ref"] else ""))
        c2.download_button("Télécharger le rapport PDF", data=pdf, type="primary", width="stretch",
                           icon=":material/picture_as_pdf:", mime="application/pdf",
                           file_name=f"rapport_{Path(current['filename']).stem}_{current['date']:%Y%m%d_%H%M}.pdf")
    st.caption(f"⚠️ {DISCLAIMER}")
