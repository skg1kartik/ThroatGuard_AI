"""Short-lived cached views of repository status (cheap file reads; 3 s TTL keeps the UI responsive but current)."""
from __future__ import annotations

import streamlit as st

from src.utils import readiness


@st.cache_data(ttl=3, show_spinner=False)
def system_status():
    # The web app intentionally exposes only the trained laryngeal research pipeline.
    rd = readiness.domain_readiness("laryngeal")
    missing = rd.get("missing_dependencies", [])
    count = sum(1 for m in rd.get("models", []) if m.get("present"))
    if missing:
        return readiness.SystemStatus("not_ready", "Dependencies missing",
            "Missing Python packages: " + ", ".join(missing), [], count, missing)
    if rd.get("ready"):
        return readiness.SystemStatus("ready", "Laryngeal inference ready",
            "The laryngeal pipeline has its required checkpoints and fitted ensemble.", ["laryngeal"], count)
    return readiness.SystemStatus("not_ready", "Laryngeal checkpoints incomplete",
        "The laryngeal pipeline is selected, but one or more required artifacts are missing.", [], count)


@st.cache_data(ttl=3, show_spinner=False)
def pipelines():
    table = readiness.pipeline_table()
    return {k: v for k, v in table.items() if k == "laryngeal"}


@st.cache_data(ttl=3, show_spinner=False)
def domain_readiness(domain: str):
    if domain != "laryngeal":
        return {"domain": domain, "ready": False, "configured": False, "models": [],
                "missing_files": [], "missing_dependencies": [], "dataset": None}
    return readiness.domain_readiness(domain)


@st.cache_data(ttl=3, show_spinner=False)
def models():
    result = []
    for model in readiness.all_model_status():
        domains = [d for d in model["domains"] if d["domain"] == "laryngeal"]
        model = dict(model)
        model["domains"] = domains
        model["configured"] = bool(domains)
        model["overall"] = domains[0]["state"] if domains else "Not in laryngeal pipeline"
        result.append(model)
    return result


@st.cache_data(ttl=3, show_spinner=False)
def stages():
    return readiness.pipeline_stages()


@st.cache_data(ttl=3, show_spinner=False)
def datasets():
    return [d for d in readiness.dataset_status() if d["domain"] == "laryngeal"]
