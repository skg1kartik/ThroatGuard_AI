from __future__ import annotations

import streamlit as st
import pandas as pd

from src.utils import readiness

from . import components as C
from . import data, nav
from .sections import pipeline_flow
from .workspace import render_results_area, render_workspace

ROOT = readiness.ROOT


def _research_kpis():
    test_path = ROOT / 'results' / 'metrics' / 'laryngeal_test_model_comparison.csv'
    cv_path = ROOT / 'results' / 'laryngeal_cv' / 'combined' / 'cross_validation_mean_std.csv'
    test_acc = cv_acc = None
    try:
        df = pd.read_csv(test_path)
        row = df[df['Model'].astype(str).str.lower().eq('adaptive ensemble')]
        if not row.empty:
            test_acc = float(row.iloc[0]['Accuracy'])
    except Exception:
        pass
    try:
        df = pd.read_csv(cv_path)
        row = df[df['Model'].astype(str).str.lower().eq('equal-weight soft voting')]
        if not row.empty:
            cv_acc = float(row.iloc[0]['accuracy_mean'])
    except Exception:
        pass
    return test_acc, cv_acc


def page() -> None:
    pls = data.pipelines()
    n_models = len(readiness.registered_models())
    n_domains = len(pls)
    left, right = st.columns([1.02, 1], gap="large", vertical_alignment="center")
    with left:
        C.html(f'''<div style="padding:2.6rem 0 0"><div class="tg-hero-badge">{C.icon("shield", 15)}Research prototype, not a diagnostic device</div>
            <h1 style="font-size:clamp(2.3rem,4.8vw,3.6rem);line-height:1.04;letter-spacing:-.04em;font-weight:680;margin:0 0 1.1rem">See the image.<br>Understand the evidence.</h1>
            <p style="font-size:1.08rem;color:var(--text-2);max-width:52ch;margin:0 0 1.6rem;line-height:1.62">A multi-model research platform for laryngeal tissue image-patch classification, model comparison, uncertainty analysis and visual explainability.</p></div>''')
        with st.container(horizontal=True, key="tg_hero_cta", vertical_alignment="center", gap="small"):
            C.html(f'<a class="tg-btn tg-btn-primary" href="#workspace">{C.icon("scan", 18)}Analyze an Image</a>')
            st.page_link(nav.PAGES["lab"], label="Explore the Models", icon=":material/arrow_forward:")
        C.html(f'<div class="tg-facts"><span>{C.icon("layers", 16)}<b>{n_models}</b> registered backbones</span>'
               f'<span>{C.icon("image", 16)}<b>1,320</b> laryngeal patches</span><span>{C.icon("lock", 16)}Runs on this computer</span></div>')
    with right:
        C.html(C.hero_schematic())

    test_acc, cv_acc = _research_kpis()
    C.html(C.section_head('Completed laryngeal experiments', 'Reported results from the original held-out test and the separate follow-up three-fold evaluation.'))
    tiles = [C.stat('Original Adaptive Ensemble test accuracy', f'{test_acc:.2%}' if test_acc is not None else 'Not available', 'Original held-out test split'),
             C.stat('Three-fold soft-voting mean accuracy', f'{cv_acc:.2%}' if cv_acc is not None else 'Not available', 'Mean across three held-out folds'),
             C.stat('Patients in source dataset', '33', '1,320 patches across four classes'),
             C.stat('Original folds', '3', '440 patches per fold')]
    C.html('<div class="tg-grid c4">' + ''.join(tiles) + '</div>')
    with st.container(horizontal=True, gap='small'):
        st.page_link(nav.PAGES['research'], label='Open Research Results', icon=':material/analytics:')
        st.page_link(nav.PAGES['data'], label='Datasets & Evaluation', icon=':material/database:')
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
    C.html(f'<div class="tg-grid c3">{C.stat("Trained checkpoints", f"{n_ck} of {n_ck_total}", "Model weights found in the laryngeal pipeline")}'
           f'{C.stat("Datasets available locally", f"{n_local} of {len(dsets)}", "Laryngeal dataset files found in data/raw")}'
           f'{C.stat("Evaluation results", f"{n_eval} of {len(dsets)}", "Laryngeal dataset with a test metrics file")}</div>')
    if n_ck == 0:
        C.html(f'<div class="tg-mt">{C.callout("warn", "No trained checkpoints yet.", "The interface and upload flow work, but real inference starts once models are trained. No sample predictions or accuracy figures are shown in their place.")}</div>')
    with st.container(horizontal=True, gap="small"):
        st.page_link(nav.PAGES["lab"], label="Model Lab", icon=":material/science:")
        st.page_link(nav.PAGES["data"], label="Datasets & Evaluation", icon=":material/database:")
        st.page_link(nav.PAGES["research"], label="Research Results", icon=":material/analytics:")
