"""Éléments communs de l'interface Streamlit : chemins, ressources en cache, session, styles."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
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
/* ---------- mise en page générale ---------- */
.block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1250px;}
header[data-testid="stHeader"] {background: transparent;}
h1 {font-size: 1.8rem !important; font-weight: 700 !important; letter-spacing: -0.01em;}
h4, h5 {font-weight: 650 !important;}
.page-sub {color: #667085; margin-top: -0.7rem; margin-bottom: 1.3rem;}
.muted {color:#667085; font-size:0.9rem;}

/* ---------- cartes blanches et douces sur fond gris clair ---------- */
[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stVerticalBlock"].st-key-card,
[data-testid="stMetric"] {background: #ffffff; border-radius: 14px;}
[data-testid="stVerticalBlockBorderWrapper"] {box-shadow: 0 1px 2px rgba(16,24,40,.05), 0 1px 3px rgba(16,24,40,.06);}
[data-testid="stMetric"] {padding: 0.9rem 1rem !important; box-shadow: 0 1px 2px rgba(16,24,40,.05);}
[data-testid="stMetricValue"] {font-weight: 700; color: #0b3d75;}
[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e4e7ec;}
.stButton button, .stDownloadButton button {border-radius: 10px; font-weight: 600;}

/* ---------- barre du haut ---------- */
.topbar {display:flex; align-items:center; justify-content:space-between; gap:1rem; background:#ffffff;
         border:1px solid #e4e7ec; border-radius:14px; padding:0.55rem 1rem; margin-bottom:1.4rem;
         box-shadow: 0 1px 2px rgba(16,24,40,.05);}
.topbar .brand {display:flex; align-items:center; gap:0.55rem; font-weight:700; color:#0b3d75; font-size:1.05rem;}
.topbar .brand .logo {width:2rem; height:2rem; border-radius:9px; display:flex; align-items:center;
         justify-content:center; background:linear-gradient(135deg,#0b6bcb,#36b3e6); font-size:1.05rem;}
.topbar .brand small {display:block; font-weight:500; color:#667085; font-size:0.75rem; margin-top:-0.15rem;}
.topbar .right {display:flex; align-items:center; gap:1rem; color:#475467; font-size:0.88rem;}
.topbar .date {white-space:nowrap;}
.topbar .who {display:flex; align-items:center; gap:0.55rem;}
.topbar .avatar {width:2.1rem; height:2.1rem; border-radius:50%; background:#e0edfb; color:#0b6bcb;
         display:flex; align-items:center; justify-content:center; font-weight:700; font-size:0.85rem;}
.topbar .name {font-weight:600; color:#101828; line-height:1.1;}
.role {display:inline-block; padding:0.05rem 0.5rem; border-radius:999px; font-size:0.72rem; font-weight:600;
       background:#ecfdf3; color:#067647;}
.role.tech {background:#f4f3ff; color:#5925dc;}

/* ---------- bandeau d'accueil ---------- */
.hero {border-radius:18px; padding:1.6rem 1.8rem; color:white; margin-bottom:1.1rem;
       background: radial-gradient(circle at 85% 20%, rgba(255,255,255,.18) 0, transparent 40%),
                   linear-gradient(120deg,#0b4f9c 0%,#0b6bcb 55%,#36a3e6 100%);}
.hero .hello {font-size:1.9rem; font-weight:750; line-height:1.2;}
.hero .sub {opacity:.92; margin-top:0.35rem; font-size:1rem;}
.hero .chips {margin-top:0.9rem; display:flex; gap:0.5rem; flex-wrap:wrap;}
.hero .chip {background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.25); border-radius:999px;
             padding:0.2rem 0.75rem; font-size:0.85rem;}

/* ---------- éléments existants ---------- */
.verdict {border-radius: 16px; padding: 1.1rem 1.3rem; color: white; margin-bottom: 0.6rem;
          box-shadow: 0 4px 14px rgba(16,24,40,.12);}
.verdict .lbl {font-size: 0.8rem; opacity: 0.9; text-transform: uppercase; letter-spacing: 0.05em;}
.verdict .val {font-size: 2rem; font-weight: 700; line-height: 1.2;}
.verdict .sub {font-size: 0.92rem; opacity: 0.95;}
.pill {display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-weight: 600;
       font-size: 0.85rem; color: white;}
.step {display:flex; gap:0.7rem; align-items:flex-start; margin-bottom:0.55rem;}
.step .n {flex:0 0 1.7rem; height:1.7rem; border-radius:50%; background:#e0edfb; color:#0b6bcb;
          display:flex; align-items:center; justify-content:center; font-weight:700; font-size:0.9rem;}
.auth-title {text-align:center; margin-bottom:0.2rem;}
.auth-sub {text-align:center; color:#667085; margin-bottom:1.2rem;}
.role-card {display:flex; gap:0.6rem; padding:0.45rem 0; border-bottom:1px solid #f2f4f7; font-size:0.88rem;}
.role-card:last-child {border-bottom:none;}
.role-card .ic {font-size:1.25rem; line-height:1.3;}
</style>
"""

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]


def date_fr(d=None) -> str:
    from datetime import datetime
    d = d or datetime.now()
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]} {d.year}"


def salutation() -> str:
    from datetime import datetime
    return "Bonsoir" if datetime.now().hour >= 18 else "Bonjour"


def initials(user) -> str:
    words = [w for w in user.display_name.split() if w.lower().rstrip(".") not in {"dr", "pr", "docteur"}]
    return "".join(w[0] for w in words[:2]).upper() or "?"


def role_badge(user) -> str:
    if not user.role:
        return ""
    cls = "role tech" if user.technical else "role"
    return f"<span class='{cls}'>{esc(user.role)}</span>"


def topbar(user):
    """Barre du haut, affichée sur toutes les pages une fois connecté."""
    st.markdown(
        f"<div class='topbar'><div class='brand'><div class='logo'>🫁</div>"
        f"<div>PneumoScan<small>Aide au diagnostic de la pneumonie</small></div></div>"
        f"<div class='right'><span class='date'>📅 {date_fr().capitalize()}</span>"
        f"<div class='who'><div class='avatar'>{initials(user)}</div>"
        f"<div><div class='name'>{esc(user.display_name)}</div>{role_badge(user)}</div></div></div></div>",
        unsafe_allow_html=True)


def role_explanations():
    """Liste des profils avec leur explication (inscription, Mon compte)."""
    from .auth import ROLE_INFO
    st.markdown("".join(
        f"<div class='role-card'><div class='ic'>{icon}</div><div><b>{role}</b><br>"
        f"<span class='muted'>{text}</span></div></div>" for role, (icon, text) in ROLE_INFO.items()),
        unsafe_allow_html=True)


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


def discordant(df):
    """Discordant = au moins un modèle ne donne pas le même résultat que la moyenne (l'ensemble).

    Attention : 3 votes « pneumonie » avec une moyenne sous le seuil de l'ensemble est discordant aussi.
    """
    votes_for_label = df.votes.where(df.ensemble_label == "Pneumonie", df.n_models - df.votes)
    return df.votes.notna() & (votes_for_label < df.n_models)


def to_review(df):
    """Masque des analyses « à relire » : résultat discordant ou cas limite (même règle partout)."""
    discordant_ = discordant(df)
    limite = [is_borderline(p, t) for p, t in zip(df.ensemble_probability, df.ensemble_threshold)]
    return discordant_ | pd.Series(limite, index=df.index, dtype=bool)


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
