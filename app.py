"""Application Streamlit : aide au diagnostic de la pneumonie sur radiographie pulmonaire.

Lancement :  streamlit run app.py
Fonctionne sur CPU (aucun GPU requis). Les 3 modèles (ResNet50, EfficientNetB0, DenseNet121)
s'exécutent sur chaque image ; leur moyenne (ensemble) est le résultat principal.
Dossiers modifiables : variables d'environnement PNEUMO_MODELS_DIR, PNEUMO_RESULTS_DIR, PNEUMO_HISTORY_DB.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # moins de messages TensorFlow

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import evaluate as E
from src import models as M
from src.history import History
from src.report import DISCLAIMER, build_pdf_report

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("PNEUMO_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("PNEUMO_RESULTS_DIR", ROOT / "results"))
HISTORY_DB = Path(os.environ.get("PNEUMO_HISTORY_DB", ROOT / "history" / "analyses.db"))

st.set_page_config(page_title="Aide au diagnostic : pneumonie", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Chargement des modèles…")
def get_predictors(names: tuple[str, ...]):
    """Charge les modèles disponibles. Renvoie ({name: Predictor}, {name: message d'erreur})."""
    from src.inference import Predictor

    ok, errors = {}, {}
    for n in names:
        try:
            ok[n] = Predictor(n, MODELS_DIR, RESULTS_DIR)
        except Exception as exc:  # fichier corrompu, version de Keras incompatible…
            errors[n] = f"Chargement impossible : {exc}"
    return ok, errors


@st.cache_resource
def get_history():
    return History(HISTORY_DB)


def color(label: str) -> str:
    return "#b42318" if label == "Pneumonie" else "#067647"


# --------------------------------------------------------------------------
st.title("🫁 Aide au diagnostic de la pneumonie")
st.caption("Radiographie pulmonaire → prétraitement (CLAHE) → 3 réseaux de neurones → Grad-CAM → ensemble → rapport PDF")
st.warning(f"**Ne remplace pas l'avis d'un médecin.** {DISCLAIMER}", icon="⚠️")

status = M.model_status(MODELS_DIR, RESULTS_DIR)
ready = tuple(n for n, s in status.items() if s["ok"])
predictors, load_errors = get_predictors(ready) if ready else ({}, {})
for n, msg in load_errors.items():
    status[n] = {**status[n], "ok": False, "message": msg}

with st.sidebar:
    st.header("Modèles")
    for n, s in status.items():
        if n in predictors:
            st.success(f"{M.DISPLAY_NAMES[n]} : chargé (seuil {predictors[n].threshold:.3f})", icon="✅")
        else:
            st.error(f"**{M.DISPLAY_NAMES[n]}** : {s['message']}", icon="❌")
    alpha = st.slider("Opacité des cartes Grad-CAM", 0.1, 0.8, 0.4, 0.05)
    st.caption(f"Modèles : `{MODELS_DIR}`  \nRésultats : `{RESULTS_DIR}`")

tab_analyse, tab_compare, tab_hist = st.tabs(["Analyse", "Comparaison des modèles", "Historique"])

# --------------------------------------------------------------------------
with tab_analyse:
    if not predictors:
        st.error(
            f"Aucun modèle utilisable dans `{MODELS_DIR}`. Placez-y les fichiers `resnet50.keras`, "
            "`efficientnetb0.keras` et `densenet121.keras` produits par les notebooks Colab "
            "(voir README, section « Poids des modèles »).")
    else:
        missing = [M.DISPLAY_NAMES[n] for n in M.MODEL_NAMES if n not in predictors]
        if missing:
            st.info(f"Modèle(s) absent(s) : {', '.join(missing)}. L'analyse et l'ensemble utilisent les "
                    f"{len(predictors)} modèle(s) disponible(s).")
        uploaded = st.file_uploader("Téléverser une radiographie pulmonaire (JPEG ou PNG)",
                                    type=["jpg", "jpeg", "png"])
        if uploaded is None:
            st.info("Déposez une image pour lancer l'analyse.")
        else:
            from src.inference import analyse, overlay

            image_bytes = uploaded.getvalue()
            try:
                with st.spinner(f"Analyse par {len(predictors)} modèle(s)…"):
                    x01, results, ens, sha = analyse(image_bytes, predictors, RESULTS_DIR)
            except Exception as exc:  # image illisible…
                st.error(f"Analyse impossible : {exc}")
                st.stop()

            # Une seule entrée d'historique par image et par jeu de modèles pendant la session
            key = f"{sha}:{','.join(r.name for r in results)}"
            logged = st.session_state.setdefault("logged", {})
            if key not in logged:
                logged[key] = get_history().add(uploaded.name, sha, {r.name: r.probability for r in results},
                                                ens.label, ens.probability, ens.threshold)
            analysis_id = logged[key]

            # ---- Résultat de l'ensemble, mis en avant
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.3, 1, 1])
                c1.markdown(f"#### Résultat de l'ensemble ({len(results)} modèle(s))\n"
                            f"## <span style='color:{color(ens.label)}'>{ens.label}</span>",
                            unsafe_allow_html=True)
                c2.metric("Score de confiance", f"{ens.confidence:.1%}",
                          help="50 % = probabilité exactement sur le seuil ; 100 % = probabilité 0 (Normal) ou 1 (Pneumonie).")
                c2.caption(f"Moyenne des probabilités : {ens.probability:.3f} · seuil {ens.threshold:.3f}")
                c3.metric("Vote des modèles", f"{ens.votes} / {len(results)} « Pneumonie »")
                if ens.threshold_source != "validation":
                    c3.caption("Seuil provisoire (moyenne des seuils individuels) : lancez le notebook 04 "
                               "pour le seuil de l'ensemble choisi sur la validation.")
                if 0 < ens.votes < len(results):
                    st.warning("Les modèles ne sont pas d'accord : cas à relire avec attention.")
                elif abs(ens.probability - ens.threshold) < 0.1:
                    st.info("Probabilité proche du seuil : cas limite, relecture recommandée.")

            # ---- Les 3 modèles côte à côte
            cols = st.columns(1 + len(M.MODEL_NAMES))
            cols[0].image(x01[..., 0], caption="Image prétraitée (recadrage, 224×224, CLAHE)",
                          width="stretch", clamp=True)
            by_name = {r.name: r for r in results}
            overlays = {}
            for col, n in zip(cols[1:], M.MODEL_NAMES):
                with col:
                    st.markdown(f"**{M.DISPLAY_NAMES[n]}**")
                    r = by_name.get(n)
                    if r is None:
                        st.error(status[n]["message"] or "Modèle non disponible.")
                        continue
                    overlays[n] = overlay(x01, r.heatmap, alpha)
                    st.image(overlays[n], caption="Grad-CAM (rouge = zones les plus influentes)", width="stretch")
                    st.markdown(f"<span style='color:{color(r.label)};font-size:1.25em'><b>{r.label}</b></span>",
                                unsafe_allow_html=True)
                    st.metric("Confiance", f"{r.confidence:.1%}", help="Distance de la probabilité au seuil : 50 % = sur le seuil.")
                    st.progress(min(max(r.probability, 0.0), 1.0),
                                text=f"P(pneumonie) = {r.probability:.3f} · seuil {r.threshold:.3f}")

            pdf = build_pdf_report(
                x01,
                [{"display_name": r.display_name, "label": r.label, "probability": r.probability,
                  "confidence": r.confidence, "threshold": r.threshold, "overlay": overlays[r.name]}
                 for r in results],
                {"label": ens.label, "probability": ens.probability, "confidence": ens.confidence,
                 "threshold": ens.threshold, "threshold_source": ens.threshold_source, "votes": ens.votes,
                 "n_models": len(results)},
                {"filename": uploaded.name, "date": datetime.now(), "analysis_id": analysis_id,
                 "missing": missing})
            st.download_button("📄 Télécharger le rapport PDF", data=pdf,
                               file_name=f"rapport_{Path(uploaded.name).stem}_{datetime.now():%Y%m%d_%H%M}.pdf",
                               mime="application/pdf", type="primary")
            st.caption(f"Analyse n° {analysis_id} enregistrée dans l'historique.")

# --------------------------------------------------------------------------
with tab_compare:
    metrics = E.load_metrics(RESULTS_DIR)
    if not metrics:
        st.info(f"Aucune métrique trouvée dans `{RESULTS_DIR}/<modele>/metrics.json`. Elles sont produites par "
                "les notebooks des étudiants (et `04_comparaison_integration.ipynb` pour l'ensemble).")
    else:
        st.markdown("Métriques mesurées sur le **jeu de test** (624 radios jamais vues), avec le seuil de chaque "
                    "modèle choisi sur la **validation** (sensibilité ≥ 98 %).")
        table = E.comparison_table(metrics)
        pct = ["Accuracy", "Précision", "Rappel", "Spécificité", "F1", "rappel val", "spécificité val"]
        st.dataframe(table.style.format({**{c: "{:.1%}" for c in pct},
                                         "ROC-AUC": "{:.3f}", "AUC val": "{:.3f}", "seuil": "{:.3f}",
                                         "durée (min)": "{:.0f}"}, na_rep="-"), width="stretch")
        candidates = {n: m for n, m in metrics.items()}
        best, reason = E.select_best(candidates)
        st.success(f"**Modèle recommandé (choix sur la validation)** : {reason}")
        fig_dir = RESULTS_DIR / "figures"
        figs = [(fig_dir / "roc_all.png", "Courbes ROC superposées"),
                (fig_dir / "confusions_all.png", "Matrices de confusion"),
                (fig_dir / "comparison.png", "Comparaison des métriques"),
                (fig_dir / "gradcam_3_modeles.png", "Grad-CAM des 3 modèles sur les mêmes radios")]
        shown = [(p, c) for p, c in figs if p.exists()]
        if shown:
            for p, c in shown:
                st.image(str(p), caption=c)
        else:
            import matplotlib.pyplot as plt

            c1, c2 = st.columns([1, 2])
            c1.pyplot(E.plot_roc_all(RESULTS_DIR))
            c2.pyplot(E.plot_confusions(RESULTS_DIR, metrics))
            plt.close("all")

# --------------------------------------------------------------------------
with tab_hist:
    df = get_history().to_dataframe()
    if df.empty:
        st.info("Aucune analyse enregistrée pour l'instant.")
    else:
        df = df[[c for c in df.columns if c != "image_sha256"] + ["image_sha256"]]
        st.dataframe(df.rename(columns={
            "id": "N°", "created_at": "Date", "filename": "Fichier", "ensemble_label": "Résultat (ensemble)",
            "ensemble_probability": "Proba. ensemble", "ensemble_threshold": "Seuil ensemble",
            "resnet50_probability": "ResNet50", "efficientnetb0_probability": "EfficientNetB0",
            "densenet121_probability": "DenseNet121", "models_used": "Modèles", "image_sha256": "SHA-256"}),
            width="stretch", hide_index=True)
        st.download_button("Exporter l'historique (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "historique_analyses.csv", "text/csv")
        st.caption("Seule une empreinte SHA-256 de l'image est conservée, jamais l'image elle-même.")
