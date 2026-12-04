"""ThroatGuard AI - research dashboard entry point.

Run from the project root:   streamlit run app/app.py
RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE. Outputs are experimental and are not a clinical diagnosis.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)            # configs, checkpoints and results use project-relative paths

import streamlit as st

st.set_page_config(page_title="ThroatGuard AI", page_icon=":material/biotech:", layout="wide", initial_sidebar_state="collapsed")

from tg_ui import components as C                      # noqa: E402
from tg_ui import data, nav, theme                     # noqa: E402
from tg_ui.workspace import init_state                 # noqa: E402
from tg_ui import pages_about, pages_analysis, pages_datasets, pages_home, pages_lab, pages_research  # noqa: E402


def build_pages() -> list:
    nav.PAGES.update({
        "home": st.Page(pages_home.page, title="Home", icon=":material/home:", default=True),
        "analysis": st.Page(pages_analysis.page, title="Image Analysis", icon=":material/biotech:", url_path="image-analysis"),
        "lab": st.Page(pages_lab.page, title="Model Lab", icon=":material/science:", url_path="model-lab"),
        "data": st.Page(pages_datasets.page, title="Datasets & Evaluation", icon=":material/database:", url_path="datasets-evaluation"),
        "research": st.Page(pages_research.page, title="Research Results", icon=":material/analytics:", url_path="research-results"),
        "about": st.Page(pages_about.page, title="About", icon=":material/info:", url_path="about"),
    })
    return list(nav.PAGES.values())


def header() -> None:
    s = data.system_status()
    with st.container(key="tg_header"):
        brand_col, nav_col, right_col = st.columns([2.1, 6, 2.4], vertical_alignment="center", gap="small")
        with brand_col:
            C.html(C.brand())
        with nav_col:
            with st.container(horizontal=True, key="tg_nav_desktop", gap="small", vertical_alignment="center"):
                for page in nav.PAGES.values():
                    st.page_link(page)
        with right_col:
            with st.container(horizontal=True, key="tg_hdr_right", horizontal_alignment="right", vertical_alignment="center", gap="small"):
                C.html(C.status_pill(s.level, s.label, s.detail))
                with st.container(key="tg_nav_mobile"):
                    with st.popover("Menu", icon=":material/menu:"):
                        for page in nav.PAGES.values():
                            st.page_link(page)


theme.inject()
init_state()
pages = build_pages()
current = st.navigation(pages, position="hidden")
header()
current.run()
C.html(f'<div class="tg-footer"><span>ThroatGuard AI, an academic research prototype.</span><span>{C.RESEARCH_NOTICE}</span></div>')
