"""Éléments communs de l'interface Streamlit : chemins, ressources en cache, session, styles."""
from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from . import models as M
from .auth import User, UserStore
from .history import History

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("PNEUMO_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("PNEUMO_RESULTS_DIR", ROOT / "results"))
DB_PATH = Path(os.environ.get("PNEUMO_HISTORY_DB", ROOT / "history" / "analyses.db"))

RED, GREEN, AMBER = "#b42318", "#067647", "#b54708"

PAGES = {  # chemins des pages, pour st.page_link / st.switch_page
    "connexion": "views/connexion.py", "inscription": "views/inscription.py",
    "accueil": "views/accueil.py", "tableau_de_bord": "views/tableau_de_bord.py", "analyse": "views/analyse.py", "historique": "views/historique.py",
    "modeles": "views/modeles.py", "aide": "views/aide.py", "compte": "views/compte.py",
}


# --------------------------------------------------------------------------
# Ressources partagées
# --------------------------------------------------------------------------
@st.cache_resource
def users() -> UserStore:
    return UserStore(DB_PATH)


@st.cache_resource
def history() -> History:
    return History(DB_PATH)


@st.cache_resource(show_spinner="Chargement des modèles…")
def _load_predictors(names: tuple[str, ...]):
    from .inference import Predictor

    ok, errors = {}, {}
    for n in names:
        try:
            ok[n] = Predictor(n, MODELS_DIR, RESULTS_DIR)
        except Exception as exc:  # fichier corrompu, version de Keras incompatible…
            errors[n] = f"Chargement impossible : {exc}"
    return ok, errors


def models_state():
    """({name: Predictor}, {name: {ok, message}}) pour les 3 modèles."""
    status = M.model_status(MODELS_DIR, RESULTS_DIR)
    ready = tuple(n for n, s in status.items() if s["ok"])
    predictors, errors = _load_predictors(ready) if ready else ({}, {})
    for n, msg in errors.items():
        status[n] = {**status[n], "ok": False, "message": msg}
    return predictors, status


def team_names() -> dict[str, str]:
    """Qui a entraîné quel modèle (tools/team.json)."""
    try:
        names = json.loads((ROOT / "tools" / "team.json").read_text(encoding="utf-8"))["names"]
        return dict(zip(M.MODEL_NAMES, names))
    except (OSError, KeyError, ValueError):
        return {}


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------
def current_user() -> User | None:
    uid = st.session_state.get("user_id")
    return users().get(uid) if uid else None


def log_in(user: User):
    st.session_state.clear()
    st.session_state.user_id = user.id


def log_out():
    st.session_state.clear()


def require_user() -> User:
    user = current_user()
    if user is None:
        st.switch_page(PAGES["connexion"])
    return user


# --------------------------------------------------------------------------
# Présentation
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
h1 {font-size: 1.9rem !important;}
.page-sub {color: #667085; margin-top: -0.6rem; margin-bottom: 1.2rem;}
.verdict {border-radius: 14px; padding: 1.1rem 1.3rem; color: white; margin-bottom: 0.6rem;}
.verdict .lbl {font-size: 0.85rem; opacity: 0.9; text-transform: uppercase; letter-spacing: 0.04em;}
.verdict .val {font-size: 2.1rem; font-weight: 700; line-height: 1.2;}
.verdict .sub {font-size: 0.92rem; opacity: 0.95;}
.pill {display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-weight: 600;
       font-size: 0.85rem; color: white;}
.step {display:flex; gap:0.7rem; align-items:flex-start; margin-bottom:0.55rem;}
.step .n {flex:0 0 1.7rem; height:1.7rem; border-radius:50%; background:#0b6bcb; color:white;
          display:flex; align-items:center; justify-content:center; font-weight:700; font-size:0.9rem;}
.auth-title {text-align:center; margin-bottom:0.2rem;}
.auth-sub {text-align:center; color:#667085; margin-bottom:1.2rem;}
.muted {color:#667085; font-size:0.9rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str | None = None):
    st.title(title)
    if subtitle:
        st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)


def esc(text) -> str:
    """Échappe un texte saisi par l'utilisateur avant de l'insérer dans du HTML ou du Markdown."""
    import html
    s = html.escape(str(text))
    for ch in "*_`[]#|~":
        s = s.replace(ch, "\\" + ch)
    return s


def clinical_label(label: str) -> str:
    return "Signes évocateurs de pneumonie" if label == "Pneumonie" else "Pas de signe de pneumonie détecté"


HIGH, LOW = 0.85, 0.65   # seuils de certitude sur le score de confiance (0,5 = sur le seuil, 1 = loin)


def certainty(confidence: float) -> str:
    """Score de confiance (0,5 à 1) traduit en mots."""
    return "élevée" if confidence >= HIGH else "modérée" if confidence >= LOW else "faible"


def is_borderline(probability: float, threshold: float) -> bool:
    """Cas limite = certitude faible (même règle partout : analyse, historique, tableau de bord)."""
    from .inference import confidence_of
    return confidence_of(probability, threshold) < LOW


def label_color(label: str) -> str:
    return RED if label == "Pneumonie" else GREEN


def pill(label: str) -> str:
    return f"<span class='pill' style='background:{label_color(label)}'>{label}</span>"


def steps(items: list[str]):
    html = "".join(f"<div class='step'><div class='n'>{i}</div><div>{t}</div></div>"
                   for i, t in enumerate(items, 1))
    st.markdown(html, unsafe_allow_html=True)


def disclaimer_short():
    st.caption("⚠️ Outil d'aide à la décision à visée pédagogique : il **ne remplace pas l'avis d'un médecin**.")
