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

ui.header("Nouvelle analyse", "Téléversez une radiographie thoracique de face : le résultat s'affiche en "
                              "quelques secondes, avec un rapport PDF.")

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
        with st.spinner("Analyse en cours… (quelques secondes)"):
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

    import numpy as np

    from src.inference import overlay

    x01, results, ens = current["x01"], current["results"], current["ens"]
    n = len(results)
    color = ui.label_color(ens.label)
    agree = all(r.label == ens.label for r in results)   # chaque modèle d'accord avec la moyenne
    borderline = ui.is_borderline(ens.probability, ens.threshold)
    tech = user.technical

    # ------------------------------------------------ Verdict, en langage clinique
    level = ui.certainty(ens.confidence)
    sub = (f"Certitude {level} · " + (f"les {n} analyses concordent" if agree
                                      else f"{sum(r.label == ens.label for r in results)} analyse(s) sur {n} en accord avec ce résultat"))
    if tech:
        sub += f" · P = {ens.probability:.3f} (seuil {ens.threshold:.3f})"
    st.markdown(
        f"<div class='verdict' style='background:{color}'>"
        f"<div class='lbl'>Résultat de l'analyse automatique</div>"
        f"<div class='val'>{ui.clinical_label(ens.label)}</div>"
        f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)

    if not agree:
        st.warning("**Résultat discordant** : les analyses ne donnent pas toutes le même résultat. "
                   "Cas à relire attentivement.", icon=":material/report:")
    elif borderline:
        st.info("**Cas limite** : le score est proche du seuil de décision. Relecture recommandée.",
                icon=":material/info:")
    elif ens.label == "Pneumonie":
        st.info("À confronter aux données cliniques et à l'interprétation de la radiographie par un médecin.",
                icon=":material/stethoscope:")
    else:
        st.success("Aucun signe de pneumonie détecté par l'outil. Cela n'exclut pas une pathologie : "
                   "l'outil est réglé pour détecter au moins 98 % des pneumonies, pas 100 %.",
                   icon=":material/check_circle:")

    # ------------------------------------------------ Image et zones d'intérêt
    mean_map = np.mean([r.heatmap for r in results], axis=0)
    i1, i2 = st.columns(2)
    i1.image(x01[..., 0], caption="Radiographie (après prétraitement)", width="stretch", clamp=True)
    i2.image(overlay(x01, mean_map, alpha), caption="Zones qui ont le plus influencé l'analyse (en rouge)",
             width="stretch")
    st.caption("La carte de chaleur montre où l'outil a « regardé » ; ce n'est pas une délimitation de lésion. "
               "Si les zones rouges sont hors des poumons, le résultat est moins fiable.")

    overlays = {r.name: overlay(x01, r.heatmap, alpha) for r in results}
    with st.expander("Détails techniques (par modèle)", expanded=tech, icon=":material/tune:"):
        st.caption(f"L'outil combine {n} réseaux de neurones entraînés séparément ; le résultat ci-dessus est la "
                   "moyenne de leurs probabilités, comparée à un seuil choisi pour détecter au moins 98 % des "
                   "pneumonies.")
        if ens.threshold_source != "validation":
            st.caption("Seuil de l'ensemble provisoire (moyenne des seuils des modèles).")
        cols = st.columns(n)
        for col, r in zip(cols, results):
            with col:
                st.markdown(f"**{r.display_name}** {ui.pill(r.label)}", unsafe_allow_html=True)
                st.image(overlays[r.name], width="stretch")
                st.progress(min(max(r.probability, 0.0), 1.0),
                            text=f"P = {r.probability:.3f} · seuil {r.threshold:.3f}")
        st.dataframe(pd.DataFrame([{
            "Modèle": r.display_name, "Résultat": r.label, "P(pneumonie)": r.probability,
            "Seuil": r.threshold, "Confiance": r.confidence} for r in results]
            + [{"Modèle": "Ensemble (moyenne)", "Résultat": ens.label, "P(pneumonie)": ens.probability,
                "Seuil": ens.threshold, "Confiance": ens.confidence}]),
            hide_index=True, width="stretch", column_config={
                "P(pneumonie)": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                "Seuil": st.column_config.NumberColumn(format="%.3f"),
                "Confiance": st.column_config.NumberColumn(format="percent")})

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
