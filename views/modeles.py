"""Performances des 3 modèles et de l'ensemble (lu dans results/)."""
import streamlit as st

from src import evaluate as E
from src import ui

user = ui.require_user()
if not user.technical:
    st.switch_page(ui.PAGES["tableau_de_bord"])
ui.header("Performances des modèles",
          "Mesurées sur 624 radiographies de test jamais vues pendant l'entraînement.")

metrics = E.load_metrics(ui.RESULTS_DIR)
if not metrics:
    st.info(f"Aucune métrique dans `{ui.RESULTS_DIR}`. Elles sont produites par les notebooks des étudiantes "
            "et par `04_comparaison_integration.ipynb`.", icon=":material/info:")
    st.stop()

best, reason = E.select_best(metrics)
with st.container(border=True):
    st.markdown(f"#### Modèle recommandé : {metrics[best]['display_name']}")
    st.markdown(reason)
    st.caption("Règle fixée à l'avance et appliquée sur la validation : parmi les modèles qui détectent au moins "
               "98 % des pneumonies, celui qui fait le moins de fausses alertes, puis la meilleure AUC.")

# ---------------------------------------------------------------- Cartes par modèle
team = ui.team_names()
cols = st.columns(len(metrics))
for col, (n, m) in zip(cols, metrics.items()):
    t = m["test"]
    with col.container(border=True):
        st.markdown(f"**{m['display_name']}**" + (" ⭐" if n == best else ""))
        if n in team:
            st.caption(f"Entraîné par {ui.esc(team[n])}")
        elif n == "ensemble":
            st.caption("Moyenne des probabilités des 3 modèles")
        st.metric("Rappel (sensibilité)", f"{t['recall']:.1%}",
                  help="Part des pneumonies détectées.")
        st.metric("Spécificité", f"{t['specificity']:.1%}", help="Part des radios normales reconnues.")
        st.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        st.caption(f"{t['fn']} pneumonie(s) ratée(s) · {t['fp']} fausse(s) alerte(s) · seuil {m['threshold']:.3f}")

# ---------------------------------------------------------------- Détails
fig = ui.RESULTS_DIR / "figures"
tab_table, tab_curves, tab_cam, tab_shift = st.tabs(
    ["Tableau complet", "Courbes ROC et matrices", "Grad-CAM comparés", "Validation vs test"])
with tab_table:
    table = E.comparison_table(metrics)
    pct = ["Accuracy", "Précision", "Rappel", "Spécificité", "F1", "rappel val", "spécificité val"]
    st.dataframe(table.style.format({**{c: "{:.1%}" for c in pct}, "ROC-AUC": "{:.3f}", "AUC val": "{:.3f}",
                                     "seuil": "{:.3f}", "durée (min)": "{:.0f}"}, na_rep="-"), width="stretch")
    st.caption("Colonnes « val » : mesurées sur la validation (1 083 radios), qui a servi à choisir le seuil.")
with tab_curves:
    for p, cap in [(fig / "roc_all.png", "Courbes ROC superposées (test)"),
                   (fig / "confusions_all.png", "Matrices de confusion (test)"),
                   (fig / "comparison.png", "Comparaison des métriques")]:
        if p.exists():
            st.image(str(p), caption=cap)
with tab_cam:
    for p, cap in [(fig / "gradcam_3_modeles.png", "Mêmes radios, 3 modèles"),
                   (fig / "gradcam_desaccords.png", "Radios sur lesquelles les modèles ne sont pas d'accord")]:
        if p.exists():
            st.image(str(p), caption=cap)
with tab_shift:
    st.markdown(
        "Sur le **test**, la spécificité est bien plus basse que sur la **validation** (environ 45-50 % contre "
        "94-98 %) : les radios normales du dossier de test de Kermany ressemblent davantage à des pneumonies "
        "pour les modèles. C'est un **décalage de distribution** entre les deux lots d'images, pas une erreur : "
        "un tel outil doit être revalidé sur les images de chaque hôpital avant usage.")
    if (fig / "decalage_val_test.png").exists():
        st.image(str(fig / "decalage_val_test.png"),
                 caption="À gauche : spécificité et rappel selon le seuil. À droite : probabilités prédites "
                         "sur les radios normales (validation en bleu, test en orange).")
rec = ui.RESULTS_DIR / "recommendation.json"
if rec.exists():
    st.caption("Source : `results/` (notebooks des étudiantes et notebook d'intégration 04).")
