"""Rendering of analysis outcomes. Every number shown here comes from the pipeline's actual return value."""
from __future__ import annotations

from html import escape as esc
from typing import Any, Dict, List

import numpy as np
import streamlit as st
from PIL import Image

from src.utils import readiness

from . import components as C
from .inference import Outcome

METHOD_LABEL = {"gating": "Adaptive Ensemble (input-dependent gating)", "weighted": "Validation-weighted ensemble", "stacking": "Stacking ensemble"}
WEIGHT_HEADER = {"gating": "Adaptive weight (this image)", "weighted": "Validation-score weight (fixed)",
                 "stacking": "Static weight (not used by stacking)"}
EXPLAIN_LABEL = {"grad_cam": "Grad-CAM", "attention_rollout": "Attention rollout"}
EXPLAIN_TEXT = {
    "grad_cam": "Grad-CAM highlights the image regions that most increased the selected model's score for the predicted class.",
    "attention_rollout": "Attention rollout traces how the transformer's self-attention flows from image patches to the classification token.",
}


def model_name(key: str) -> str:
    return readiness.MODEL_INFO.get(key, {}).get("display", key)


def domain_name(key: str) -> str:
    return readiness.DOMAIN_LABEL.get(key, str(key).title())


# ------------------------------------------------------------------ non-success states
def _commands(rd: Dict[str, Any]) -> str:
    cfg, ds, dom = rd.get("config", "configs/<domain>.yaml"), rd.get("dataset", "<dataset>"), rd.get("domain")
    py = r".\.venv\Scripts\python.exe"
    lines = [f"# 1. Train each member model for the {dom} pipeline (needs the dataset prepared first)"]
    lines += [f"{py} scripts\\train_model.py --model {m['model']} --dataset {ds} --config {str(cfg).replace('/', chr(92))}" for m in rd.get("models", [])]
    lines += ["", "# 2. Calibrate and fit the ensemble on validation data", f"{py} scripts\\fit_ensemble.py --pipeline {dom}"]
    return "\n".join(lines)


def unavailable_state(oc: Outcome) -> None:
    rd = oc.readiness
    rows = []
    for m in rd.get("models", []):
        rows.append(f'<tr><td class="mname">{esc(model_name(m["model"]))}</td><td><span class="tg-code">{esc(m["checkpoint"])}</span></td>'
                    f'<td>{C.state_pill("Present", "check") if m["present"] else C.pill("Missing", "warn", "alert")}</td></tr>')
    if rd.get("ensemble_artifact"):
        rows.append(f'<tr><td class="mname">Fitted ensemble</td><td><span class="tg-code">{esc(rd["ensemble_artifact"])}</span></td>'
                    f'<td>{C.state_pill("Present", "check") if rd.get("ensemble_present") else C.pill("Missing", "warn", "alert")}</td></tr>')
    table = ('<div class="tg-scroll"><table class="tg-mtable"><thead><tr><th>Required item</th><th>Expected location</th><th>Status</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>') if rows else ""
    C.html(f'''<div class="tg-panel warn" role="alert">
      <div class="tg-row" style="gap:.8rem;align-items:flex-start">{C.icon("alert", 22)}
      <div style="flex:1;min-width:0"><h3 class="tg-h" style="font-size:1.2rem">Model checkpoints not installed</h3>
      <p class="tg-sub" style="max-width:70ch;color:var(--text-2)">Your image was received and validated, but real inference for the <b>{esc(domain_name(oc.domain))}</b> pipeline
      needs trained weights. This repository ships none, and no placeholder prediction is substituted.</p></div></div>
      <div class="tg-mt">{table}</div></div>''')
    with st.expander("How to enable real inference for this pipeline", expanded=False):
        C.html(f'<p class="tg-note" style="max-width:70ch">Prepare the dataset, train the member models, then fit the ensemble. See <span class="tg-code">README.md</span> for the data preparation steps.</p>{C.code_block(_commands(rd))}')


def dependencies_state(oc: Outcome) -> None:
    C.html(f'''<div class="tg-panel warn" role="alert"><div class="tg-row" style="gap:.8rem;align-items:flex-start">{C.icon("cpu", 22)}
      <div><h3 class="tg-h" style="font-size:1.2rem">Machine-learning packages are not installed</h3>
      <p class="tg-sub" style="color:var(--text-2)">{esc(oc.message)}</p>
      {C.code_block(r".\.venv\Scripts\python.exe -m pip install -r requirements.txt")}</div></div></div>''')


def error_state(oc: Outcome) -> None:
    C.html(f'''<div class="tg-panel err" role="alert"><div class="tg-row" style="gap:.8rem;align-items:flex-start">{C.icon("alert", 22)}
      <div style="min-width:0"><h3 class="tg-h" style="font-size:1.2rem">The analysis could not be completed</h3>
      <p class="tg-sub" style="color:var(--text-2)">{esc(oc.message)}</p>
      <ul class="tg-note" style="margin:.7rem 0 0;padding-left:1.1rem">
        <li>Check that the checkpoints in <span class="tg-code">checkpoints/{esc(str(oc.readiness.get("dataset", "")))}/</span> were produced by this version of the code.</li>
        <li>Make sure the selected domain matches the image type, and that the image opens in a normal viewer.</li>
        <li>Re-run from a terminal for a full traceback: <span class="tg-code">scripts\\infer.py --image &lt;file&gt; --domain {esc(oc.domain)}</span></li></ul></div></div></div>''')


# ------------------------------------------------------------------ success view
def _primary(oc: Outcome) -> None:
    r = oc.result
    uncertain, conf, thr = bool(r.get("uncertain")), float(r.get("confidence", 0.0)), float(r.get("uncertainty_threshold", 0.0))
    probs = r.get("class_probabilities") or {}
    top = r.get("top_class", r.get("prediction", "—"))
    rows = "".join(f'<div class="tg-prob-row{" top" if c == top else ""}"><span>{esc(str(c))}</span>{C.bar(p, "" if c == top else "dim")}<span class="p">{p * 100:.1f}%</span></div>'
                   for c, p in sorted(probs.items(), key=lambda kv: -kv[1]))
    if uncertain:
        sub = (f'Highest-probability class: <b style="color:var(--text)">{esc(str(top))}</b> at {conf * 100:.1f}%, below the review threshold of {thr * 100:.0f}%.')
        flag = C.pill("Below threshold: refer for expert review", "warn", "alert")
    else:
        sub = f'Calibrated confidence <b style="color:var(--text)">{conf * 100:.1f}%</b>. A model estimate, not a clinical probability.'
        flag = C.pill(f"At or above the {thr * 100:.0f}% review threshold", "ok", "check")
    method = r.get("ensemble_method", "")
    names = list((r.get("models") or {}).keys())
    meta = C.kv([("Domain analysed", domain_name(r.get("domain", oc.domain))),
                 ("Model or ensemble", METHOD_LABEL.get(method, method or "—")),
                 ("Member models", f"{len(names)}: " + ", ".join(model_name(n) for n in names)),
                 ("Review threshold", f"{thr * 100:.0f}%"),
                 ("Analysed at", oc.analysed_at or "—"),
                 ("Wall time", f"{oc.seconds:.1f} s (includes first-run model loading)")])
    C.html(f'''<div class="tg-panel accent"><div class="tg-result-head"><div>
        <div class="tg-note" style="font-weight:600">Model output</div>
        <div class="tg-pred">{esc(str(r.get("prediction", "—")))}</div>
        <div class="tg-conf">{sub}</div>
        <div style="margin:.8rem 0 .7rem;max-width:420px">{C.bar(conf, "", threshold=thr)}</div>{flag}</div>
        <div><div class="tg-note" style="font-weight:600;margin-bottom:.3rem">Fused class probabilities</div>{rows}</div></div>
        <div style="border-top:1px solid var(--line);margin-top:1.2rem;padding-top:1.1rem">{meta}</div></div>''')
    C.html(f'<div style="margin-top:.8rem">{C.disclaimer()}</div>')
    if r.get("display_text"):
        C.html(f'<p class="tg-note" style="margin:.7rem .2rem 0">{esc(r["display_text"])}</p>')


def _comparison(oc: Outcome) -> None:
    r = oc.result
    preds, weights, top_p = r.get("model_predictions") or {}, r.get("model_weights") or {}, r.get("models") or {}
    if not preds:
        C.html(C.empty_state("No per-model outputs were returned", "The pipeline did not report individual model predictions for this run.", "layers"))
        return
    top, method = r.get("top_class"), r.get("ensemble_method", "")
    agree_n = sum(1 for p in preds.values() if p["class"] == top)
    total = len(preds)
    all_agree = agree_n == total
    summary = (C.pill(f"All {total} models predict {top}", "ok", "check") if all_agree else
               C.pill(f"{agree_n} of {total} models agree with the ensemble class", "warn", "alert"))
    rows = []
    for n, p in preds.items():
        agrees = p["class"] == top
        w = weights.get(n)
        wcell = (f'<div class="tg-cell-bar">{C.bar(w, "violet")}<span class="n">{w * 100:.1f}%</span></div>' if w is not None else "—")
        rows.append(f'<tr><td class="mname">{esc(model_name(n))}</td><td>{esc(str(p["class"]))}</td>'
                    f'<td><div class="tg-cell-bar">{C.bar(p["confidence"])}<span class="n">{p["confidence"] * 100:.1f}%</span></div></td>'
                    f'<td class="n">{top_p.get(n, 0) * 100:.1f}%</td><td>{wcell}</td>'
                    f'<td>{C.pill("Agrees", "ok") if agrees else C.pill("Differs", "warn")}</td></tr>')
    rows.append(f'<tr class="ens"><td class="mname">Ensemble output</td><td>{esc(str(top))}</td>'
                f'<td><div class="tg-cell-bar">{C.bar(float(r.get("confidence", 0)))}<span class="n">{float(r.get("confidence", 0)) * 100:.1f}%</span></div></td>'
                f'<td class="n">{float(r.get("confidence", 0)) * 100:.1f}%</td><td class="n">{sum(weights.values()) * 100:.0f}% total</td><td>{summary}</td></tr>')
    C.html(f'''<div class="tg-panel"><div class="tg-split"><div>{C.panel_head("Model comparison", "Each model's calibrated prediction beside the fused result.")}</div></div>
        <div class="tg-scroll tg-mt"><table class="tg-mtable"><thead><tr><th>Model</th><th>Predicted class</th><th>Confidence</th>
        <th>Probability of ensemble class</th><th>{esc(WEIGHT_HEADER.get(method, "Weight"))}</th><th>Agreement</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
        <p class="tg-note" style="margin:.8rem 0 0;max-width:80ch">Weights show how much each model contributed to the fused probability. They are not accuracy scores.
        Agreement compares each model's top class with the ensemble's top class.</p></div>''')


def _heat_rgb(cam: np.ndarray) -> np.ndarray:
    import cv2
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def _up(arr: np.ndarray, side: int = 448) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8)).resize((side, side), Image.BICUBIC)


@st.fragment
def _explain_panel(oc: Outcome) -> None:
    r = oc.result
    C.html(C.panel_head("Visual explainability", "Where the selected model looked when scoring this image."))
    if not oc.arrays:
        why = ("Explanation maps were switched off for this run." if not oc.settings.get("explain")
               else "The pipeline did not return an explanation map for this run.")
        C.html(f'<div class="tg-mt">{C.empty_state("No explanation available", why + " Turn on explanation maps in the workspace and analyse again.", "eye")}</div>')
        return
    rgb, cam = oc.arrays["rgb"], oc.arrays["cam"]
    heat = _heat_rgb(cam)
    method, em = r.get("explanation_method", ""), r.get("explanation_model", "")
    C.html(f'<div class="tg-row tg-mt">{C.pill(EXPLAIN_LABEL.get(method, method), "violet", "eye")}{C.pill(model_name(em), "muted", "cpu")}</div>')
    tab_a, tab_b = st.tabs(["Overlay blend", "Side by side"])
    with tab_a:
        alpha = st.slider("Heatmap overlay strength", 0, 100, 40, 5, key="tg_overlay", format="%d%%",
                          help="0% shows the original image, 100% shows only the heatmap.")
        blend = (1 - alpha / 100) * rgb.astype(float) + (alpha / 100) * heat.astype(float)
        st.image(_up(blend), width="stretch", caption=f"{alpha}% heatmap over the original image")
    with tab_b:
        c1, c2, c3 = st.columns(3)
        c1.image(_up(rgb), caption="Original", width="stretch")
        c2.image(_up(heat), caption="Heatmap", width="stretch")
        c3.image(_up(0.6 * rgb.astype(float) + 0.4 * heat.astype(float)), caption="Overlay", width="stretch")
    C.html(f'<p class="tg-note" style="max-width:62ch">{esc(EXPLAIN_TEXT.get(method, ""))} Images are shown at the model input size ({rgb.shape[1]} px). '
           'Warmer colours mean stronger influence on the model. This is a visual aid: it is not evidence of disease, is not a causal explanation, '
           'and may highlight irrelevant regions.</p>')


def _quality(oc: Outcome) -> None:
    q = oc.result.get("quality") or {}
    if not q:
        C.html(C.empty_state("No image-quality report", "The pipeline did not return quality measurements.", "image"))
        return
    ok = bool(q.get("ok"))
    badge = C.pill("No quality concerns flagged", "ok", "check") if ok else C.pill("Quality concerns flagged", "warn", "alert")
    issues = "".join(f"<li>{esc(str(i))}</li>" for i in q.get("issues", []))
    iss = f'<ul class="tg-note" style="margin:.8rem 0 0;padding-left:1.1rem">{issues}</ul>' if issues else ""
    grid = "".join(C.stat(l, v) for l, v in [("Resolution", f'{q.get("width", "—")} x {q.get("height", "—")}'), ("Blur score", f'{q.get("blur_score", 0):.1f}'),
                                              ("Brightness", f'{q.get("brightness", 0):.1f}'), ("Contrast", f'{q.get("contrast", 0):.1f}')])
    C.html(f'''<div>{C.panel_head("Image quality", "Measured by the pipeline before inference.")}<div class="tg-row tg-mt">{badge}</div>
        <div class="tg-grid c2 tg-mt">{grid}</div>{iss}
        <p class="tg-note" style="margin:.8rem 0 0">Heuristic checks (blur, brightness, contrast, size). They are not clinically validated and do not block analysis.</p></div>''')


def render_outcome(oc: Outcome) -> None:
    if oc.kind == "unavailable":
        unavailable_state(oc)
    elif oc.kind == "dependencies":
        dependencies_state(oc)
    elif oc.kind == "error":
        error_state(oc)
    else:
        _primary(oc)
        C.html('<div class="tg-mt"></div>')
        _comparison(oc)
        C.html('<div class="tg-mt"></div>')
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            _explain_panel(oc)
        with right:
            _quality(oc)
        with st.expander("Raw model output (JSON)"):
            st.json({k: v for k, v in oc.result.items() if k not in ("disclaimer",)})
