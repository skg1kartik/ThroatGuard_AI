"""The image-analysis workspace: domain selector, upload, preview, controls and the Analyze action."""
from __future__ import annotations

from html import escape as esc

import streamlit as st

from src.utils import readiness
from src.utils.uploads import ALLOWED_EXTENSIONS, MAX_BYTES, UploadError, validate_image_bytes

from . import components as C
from . import data
from .inference import analyse
from .results import METHOD_LABEL, domain_name, model_name, render_outcome

TYPES = [e.lstrip(".") for e in ALLOWED_EXTENSIONS]
DEFAULTS = {"tg_domain": "laryngeal", "tg_threshold": 0.70, "tg_explain": True, "tg_method": "gating", "tg_up_n": 0}
SHARED_KEYS = ("tg_domain", "tg_threshold", "tg_explain", "tg_method")


def init_state() -> None:
    """Seed defaults and keep widget values alive when the user moves between pages."""
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    for k in SHARED_KEYS:                       # re-assigning a widget key keeps its value across page switches
        st.session_state[k] = st.session_state[k]


def _domain_blurb(pl: dict) -> str:
    cls = pl.get("class_names")
    if cls:
        return f"Classes: {', '.join(cls)}."
    if pl.get("tasks"):
        return f"Classes are defined when models are trained (primary task: {pl.get('label_column')}; tasks: {', '.join(pl['tasks'])})."
    return "Classes are defined when models are trained."


def _remove_image() -> None:
    st.session_state["tg_up_n"] += 1
    st.session_state.pop("tg_valid", None)
    st.toast("Image removed", icon=":material/delete:")


def _clear_results() -> None:
    st.session_state.pop("tg_outcome", None)
    st.session_state.pop("tg_overlay", None)


def _pipeline_panel(domain: str) -> str:
    rd = data.domain_readiness(domain)
    pl = data.pipelines().get(domain, {})
    if not rd.get("configured"):
        return C.callout("err", "Pipeline not configured", f"No pipeline configuration was found for {domain_name(domain)}.")
    chips = "".join(
        f'<span class="tg-pill {"ok" if m["present"] else "muted"}" title="{esc(m["checkpoint"])}: {"present" if m["present"] else "missing"}">'
        f'{C.icon("check" if m["present"] else "x", 12)}{esc(model_name(m["model"]))}</span>' for m in rd["models"])
    if rd["ready"]:
        badge = C.pill("Ready for inference", "ok", "check")
    elif rd["missing_dependencies"]:
        badge = C.pill("Packages missing", "err", "alert")
    else:
        badge = C.pill("Checkpoints not installed", "warn", "alert")
    n_missing = len(rd["missing_files"])
    detail = ("" if rd["ready"] else
              f'<p class="tg-note" style="margin:.7rem 0 0">{"Missing: " + esc(", ".join(rd["missing_dependencies"])) if rd["missing_dependencies"] and not n_missing else f"{n_missing} required file(s) missing."} '
              'You can still run the analysis to see exactly what is needed.</p>')
    return (f'<div class="tg-panel" style="padding:1rem 1.1rem"><div class="tg-split" style="align-items:center"><div class="tg-label" style="margin:0">Pipeline used</div>{badge}</div>'
            f'<div class="tg-row" style="margin-top:.7rem;gap:.4rem">{chips}</div>'
            f'<p class="tg-note" style="margin:.7rem 0 0">Trained on <b style="color:var(--text)">{esc(str(rd.get("dataset", "—")))}</b> via <span class="tg-code">{esc(pl.get("config", ""))}</span>. '
            'Member models are calibrated, then fused into one result.</p>{detail}</div>')


def render_workspace(advanced: bool = False) -> None:
    """Upload and run. `advanced=True` (Image Analysis page) also exposes the ensemble method."""
    ss = st.session_state
    pls = data.pipelines()
    domains = ["laryngeal"] if "laryngeal" in pls else list(pls)
    if not domains:
        C.html(C.callout("err", "Laryngeal pipeline unavailable", "No laryngeal pipeline configuration was found."))
        return

    with st.container(key="tg_workspace"):
        C.html(f'<div id="workspace" style="scroll-margin-top:90px"><div class="tg-row" style="gap:.7rem">{C.icon("scan", 22)}'
               '<h2 class="tg-h" style="font-size:1.4rem">Analyze an image</h2></div>'
               '<p class="tg-sub">Choose the imaging domain, add an image, and run the configured research pipeline on this computer.</p></div>')
        left, right = st.columns([1.18, 1], gap="large")

        # ------------------------------------------------------------- left: domain + upload + preview
        with left:
            C.html('<div class="tg-label" style="margin-top:.9rem">Image domain</div>')
            kwargs = dict(options=domains, format_func=domain_name, key="tg_domain", label_visibility="collapsed",
                          help="Each domain uses its own models and training data. Choose the one that matches the image.")
            try:
                sel = st.segmented_control("Image domain", required=True, **kwargs)
            except TypeError:                     # older Streamlit without `required`
                sel = st.segmented_control("Image domain", **kwargs)
            domain = sel or ss["tg_domain"] or domains[0]
            C.html(f'<p class="tg-note" style="margin:.4rem 0 1rem">{esc(_domain_blurb(pls.get(domain, {})))}</p>')

            C.html('<div class="tg-label">Image</div>')
            up = st.file_uploader("Upload an image", type=TYPES, key=f"tg_up_{ss['tg_up_n']}", label_visibility="collapsed",
                                  help="Drag a file onto this area or click Browse files. Upload another file to replace the current one.")
            C.html(f'<p class="tg-note" style="margin:.35rem 0 0">Accepted: JPG, JPEG, PNG, BMP, TIFF. Up to {MAX_BYTES // 1024 // 1024} MB. '
                   'The image is processed locally and is not sent anywhere.</p>')

            info, error = None, None
            if up is not None:
                cached = ss.get("tg_valid")
                if not cached or cached[0] != up.file_id:
                    try:
                        cached = (up.file_id, validate_image_bytes(up.name, up.getvalue()), None)
                        st.toast(f"{up.name} is ready", icon=":material/check_circle:")
                    except UploadError as exc:
                        cached = (up.file_id, None, str(exc))
                    ss["tg_valid"] = cached
                info, error = cached[1], cached[2]
            else:
                ss.pop("tg_valid", None)

            if error:
                C.html(f'<div class="tg-mt">{C.callout("err", "This file cannot be used.", error)}</div>')
            elif info:
                st.image(info.preview, width="stretch")
                C.html(f'<div class="tg-file"><div><div class="nm">{esc(info.name)}</div>'
                       f'<div class="meta">{info.width} x {info.height} px, {info.megapixels:.1f} MP, {esc(info.format)}, {esc(info.size_label)}</div></div></div>')
                for w in info.warnings:
                    C.html(f'<div style="margin:.4rem 0">{C.callout("warn", "Note:", w)}</div>')
                st.button("Remove image", icon=":material/close:", on_click=_remove_image, key="tg_remove")

        # ------------------------------------------------------------- right: pipeline + controls + run
        with right:
            C.html('<div style="height:.9rem"></div>')
            C.html(_pipeline_panel(domain))
            C.html('<div style="height:.9rem"></div>')
            threshold = st.slider("Uncertainty review threshold", 0.30, 0.99, step=0.01, key="tg_threshold",
                                  help="Results with confidence below this value are flagged for expert review. It is a research review flag, not a clinical decision threshold.")
            explain = st.toggle("Generate an explanation map", key="tg_explain",
                                help="Adds a Grad-CAM or attention-rollout map (for the highest-weighted model). Slightly slower.")
            method = None
            if advanced:
                method = st.selectbox("Ensemble method", ["gating", "weighted", "stacking"], key="tg_method", format_func=lambda m: METHOD_LABEL[m],
                                      help="If the chosen method was not fitted for this domain, the pipeline falls back to validation-weighted fusion and the result states the method actually used.")
            valid = info is not None
            clicked = st.button("Analyze image", type="primary", width="stretch", disabled=not valid, key="tg_analyze",
                                icon=":material/play_arrow:")
            if not valid:
                hint = "Fix the file above to continue." if error else "Add an image to enable analysis."
                C.html(f'<p class="tg-note" style="margin:.5rem 0 0;text-align:center">{hint}</p>')
            if clicked and valid:
                with st.spinner("Running the pipeline. The first run loads model weights and can take a minute."):
                    oc = analyse(up.name, up.getvalue(), domain, threshold=threshold, explain=explain, method=method)
                ss["tg_outcome"] = oc
                ss.pop("tg_overlay", None)
                if oc.kind == "ok":
                    st.toast("Analysis complete", icon=":material/check_circle:")
                elif oc.kind == "unavailable":
                    st.toast("Model checkpoints are not installed", icon=":material/warning:")
                else:
                    st.toast("Analysis could not be completed", icon=":material/error:")


def render_results_area() -> None:
    oc = st.session_state.get("tg_outcome")
    if oc is None:
        return
    C.html(f'<div id="results" style="scroll-margin-top:90px"></div>{C.section_head("Results", f"{oc.filename} analysed with the {domain_name(oc.domain)} pipeline.")}')
    render_outcome(oc)
    st.button("Clear results", icon=":material/delete:", on_click=_clear_results, key="tg_clear")
