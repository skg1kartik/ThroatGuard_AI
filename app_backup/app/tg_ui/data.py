"""Short-lived cached views of repository status (cheap file reads; 3 s TTL keeps the UI responsive but current)."""
from __future__ import annotations

import streamlit as st

from src.utils import readiness


@st.cache_data(ttl=3, show_spinner=False)
def system_status():
    return readiness.system_status()


@st.cache_data(ttl=3, show_spinner=False)
def pipelines():
    return readiness.pipeline_table()


@st.cache_data(ttl=3, show_spinner=False)
def domain_readiness(domain: str):
    return readiness.domain_readiness(domain)


@st.cache_data(ttl=3, show_spinner=False)
def models():
    return readiness.all_model_status()


@st.cache_data(ttl=3, show_spinner=False)
def stages():
    return readiness.pipeline_stages()


@st.cache_data(ttl=3, show_spinner=False)
def datasets():
    return readiness.dataset_status()
