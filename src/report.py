"""Module M3 : génération du rapport PDF (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

DISCLAIMER = ("Outil d'aide à la décision développé dans un cadre pédagogique. Ce résultat ne constitue "
              "pas un diagnostic et ne remplace en aucun cas l'avis d'un médecin. Les performances "
              "mesurées sur un jeu de données public (radiographies pédiatriques) ne garantissent pas "
              "les mêmes résultats en conditions cliniques réelles.")


def _rl_image(img: np.ndarray | Image.Image, width_cm: float) -> RLImage:
    pil = img if isinstance(img, Image.Image) else Image.fromarray(
        (img * 255).astype(np.uint8) if img.dtype != np.uint8 else img)
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    w, h = pil.size
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def _color(label: str) -> str:
    return "#b42318" if label == "Pneumonie" else "#067647"


def build_pdf_report(image01: np.ndarray, models: list[dict], ensemble: dict | None, meta: dict) -> bytes:
    """Rapport PDF (bytes) : image, résultats des 3 modèles + ensemble, cartes Grad-CAM, date.

    models   : liste de dicts {display_name, label, probability, confidence, threshold, overlay (RGB uint8)}
    ensemble : {label, probability, confidence, threshold, threshold_source, votes, n_models} ou None
    meta     : {filename, date (datetime), analysis_id, missing (liste de noms de modèles absents)}
    """
    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontSize=17, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, spaceBefore=6, spaceAfter=4)
    normal = styles["Normal"]
    small = ParagraphStyle("s", parent=normal, fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"))
    caption = ParagraphStyle("c", parent=small, alignment=TA_CENTER)
    big = ParagraphStyle("b", parent=normal, fontSize=13, leading=17)
    warn = ParagraphStyle("w", parent=normal, fontSize=9, leading=12,
                          textColor=colors.HexColor("#7a4b00"), backColor=colors.HexColor("#fff4dc"),
                          borderColor=colors.HexColor("#e0b252"), borderWidth=0.6, borderPadding=6)
    grid = TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f4f7")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])

    date = meta.get("date") or datetime.now()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title="Rapport d'analyse radiographique", author="Aide au diagnostic pneumonie")
    from xml.sax.saxutils import escape
    info = f"Généré le {date:%d/%m/%Y à %H:%M} · fichier : {escape(str(meta.get('filename', '-')))}"
    if meta.get("analysis_id") is not None:
        info += f" · analyse n° {meta['analysis_id']}"
    if meta.get("user"):
        info += f"<br/>Demandée par : {escape(str(meta['user']))}"
    if meta.get("patient_ref"):
        info += f" · référence : {escape(str(meta['patient_ref']))}"
    story = [Paragraph("Rapport d'analyse : radiographie pulmonaire", title), Paragraph(info, small),
             Spacer(1, 0.3 * cm)]

    if ensemble:
        src = ("seuil choisi sur la validation" if ensemble.get("threshold_source") == "validation"
               else "seuil provisoire (moyenne des seuils des modèles)")
        story += [Paragraph("Résultat principal : ensemble des modèles", h2),
                  Paragraph(f'<font color="{_color(ensemble["label"])}"><b>{ensemble["label"]}</b></font> '
                            f'· confiance {ensemble["confidence"]:.1%} · probabilité moyenne '
                            f'{ensemble["probability"]:.3f} (seuil {ensemble["threshold"]:.3f}, {src}) · '
                            f'{ensemble["votes"]}/{ensemble["n_models"]} modèle(s) en faveur de « Pneumonie »',
                            big)]

    rows = [["Modèle", "Résultat", "Confiance", "Probabilité pneumonie", "Seuil"]]
    for m in models:
        rows.append([m["display_name"],
                     Paragraph(f'<font color="{_color(m["label"])}"><b>{m["label"]}</b></font>', normal),
                     f'{m["confidence"]:.1%}', f'{m["probability"]:.3f}', f'{m["threshold"]:.3f}'])
    for name in meta.get("missing", []):
        rows.append([name, "non disponible (poids manquants)", "-", "-", "-"])
    t = Table(rows, colWidths=[4.0 * cm, 4.4 * cm, 2.6 * cm, 4.0 * cm, 2.8 * cm])
    t.setStyle(grid)
    story += [Paragraph("Résultats par modèle", h2), t, Spacer(1, 0.4 * cm)]

    # Images : radio prétraitée + une carte Grad-CAM par modèle (2 par ligne)
    cells = [(_rl_image(image01[..., 0] if image01.ndim == 3 else image01, 6.2),
              Paragraph("Radiographie prétraitée (CLAHE, 224x224)", caption))]
    cells += [(_rl_image(m["overlay"], 6.2), Paragraph(f'Grad-CAM : {m["display_name"]} ({m["label"]})', caption))
              for m in models]
    img_rows = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2] + [("", "")] * (2 - len(cells[i:i + 2]))
        img_rows += [[pair[0][0], pair[1][0]], [pair[0][1], pair[1][1]]]
    imgs = Table(img_rows, colWidths=[8.9 * cm, 8.9 * cm])
    imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [Paragraph("Explicabilité (Grad-CAM)", h2), imgs, Spacer(1, 0.2 * cm),
              Paragraph("Rouge = zones ayant le plus influencé la décision, bleu = faible influence. "
                        "Grad-CAM est un indice visuel de ce que le modèle a regardé, pas une localisation de lésion.",
                        small),
              Paragraph("Score de confiance : distance de la probabilité au seuil de décision (50 % = sur le seuil, "
                        "100 % = probabilité 0 ou 1).", small),
              Spacer(1, 0.4 * cm), Paragraph(f"<b>Avertissement.</b> {DISCLAIMER}", warn)]
    doc.build(story)
    return buf.getvalue()
