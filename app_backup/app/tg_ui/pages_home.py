from __future__ import annotations

import streamlit as st

from src.utils import readiness

from . import components as C
from . import data, nav
from .sections import pipeline_flow
from .workspace import render_results_area, render_workspace


def page() -> None:
    pls = data.pipelines()
    n_models = len(readiness.registered_models())
    n_domains = len(pls)
    left, right = st.columns([1.02, 1], gap="large", vertical_alignment="center")
    with left:
        C.html(f'''<div style="padding:2.6rem 0 0"><div class="tg-hero-badge">{C.icon("shield", 15)}Research prototype, not a diagnostic device</div>
            <h1 style="font-size:clamp(2.3rem,4.8vw,3.6rem);line-height:1.04;letter-spacing:-.04em;font-weight:680;margin:0 0 1.1rem">See the image.<br>Understand the evidence.</h1>
            <p style="font-size:1.08rem;color:var(--text-2);max-width:52ch;margin:0 0 1.6rem;line-height:1.62">An adaptive multi-model research framework for oral, laryngeal and histopathology image analysis, uncertainty estimation and visual explainability.</p></div>''')
        with st.container(horizontal=True, key="tg_hero_cta", vertical_alignment="center", gap="small"):
            C.html(f'<a class="tg-btn tg-btn-primary" href="#workspace">{C.icon("scan", 18)}Analyze an Image</a>')
            st.page_link(nav.PAGES["lab"], label="Explore the Models", icon=":material/arrow_forward:")
        C.html(f'<div class="tg-facts"><span>{C.icon("layers", 16)}<b>{n_models}</b> backbone models</span>'
               f'<span>{C.icon("image", 16)}<b>{n_domains}</b> imaging domains</span><span>{C.icon("lock", 16)}Runs on this computer</span></div>')
    with right:
        C.html(C.hero_schematic())

    C.html('<div style="height:2.2rem"></div>')
    render_workspace(advanced=False)
    render_results_area()

    C.html(C.section_head("How a result is produced", "Each stage is checked against the code in this repository. Stages that depend on trained weights are flagged until those exist on this machine."))
    C.html(pipeline_flow(show_detail=False))
    st.page_link(nav.PAGES["lab"], label="See the full pipeline and model details", icon=":material/arrow_forward:")

    models, dsets = data.models(), data.datasets()
    n_ck = sum(1 for m in models for d in m["domains"] if d["checkpoint_present"])
    n_ck_total = sum(len(m["domains"]) for m in models)
    n_local = sum(1 for d in dsets if d["available_locally"])
    n_eval = sum(1 for d in dsets if d["evaluation"])
    C.html(C.section_head("What is installed on this computer", "Counted from files on disk. Nothing here is estimated."))
    C.html(f'<div class="tg-grid c3">{C.stat("Trained checkpoints", f"{n_ck} of {n_ck_total}", "Model weights found across all domain pipelines")}'
           f'{C.stat("Datasets available locally", f"{n_local} of {len(dsets)}", "Configured datasets with files in data/raw")}'
           f'{C.stat("Evaluation results", f"{n_eval} of {len(dsets)}", "Datasets with a test metrics file")}</div>')
    if n_ck == 0:
        C.html(f'<div class="tg-mt">{C.callout("warn", "No trained checkpoints yet.", "The interface and upload flow work, but real inference starts once models are trained. No sample predictions or accuracy figures are shown in their place.")}</div>')
    with st.container(horizontal=True, gap="small"):
        st.page_link(nav.PAGES["lab"], label="Model Lab", icon=":material/science:")
        st.page_link(nav.PAGES["data"], label="Datasets & Evaluation", icon=":material/database:")
