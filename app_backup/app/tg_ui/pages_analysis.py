from __future__ import annotations

import streamlit as st

from . import components as C
from .workspace import render_results_area, render_workspace


def page() -> None:
    C.page_header("Image analysis", "Run the configured pipeline on one image and inspect predictions, model agreement, uncertainty and explanation maps.")
    C.html(C.callout("warn", "Do not upload identifiable patient data.", "This is an experimental research tool. Images are processed on this computer, held in memory for the session, and not stored by the app."))
    C.html('<div style="height:1.2rem"></div>')
    render_workspace(advanced=True)
    render_results_area()
    if "tg_outcome" not in st.session_state:
        C.html(C.section_head("What the report contains"))
        items = [("Primary result", "Predicted class exactly as returned, calibrated confidence, review status, domain and models used."),
                 ("Model comparison", "Each model's own prediction, its probability for the ensemble class, adaptive weight and agreement."),
                 ("Explainability", "Grad-CAM or attention-rollout maps with an overlay control, when the selected model supports them."),
                 ("Image quality", "Blur, brightness, contrast and size measurements reported by the pipeline.")]
        C.html('<div class="tg-grid c2">' + "".join(f'<div class="tg-panel" style="padding:1rem 1.1rem"><div class="tg-label">{t}</div><div class="tg-note">{d}</div></div>' for t, d in items) + '</div>')
