from __future__ import annotations

from html import escape as esc

import streamlit as st

from src.utils import readiness

from . import components as C
from . import data
from .sections import pipeline_flow

ENSEMBLE_STRATEGIES = [
    ("Validation-weighted", "src/ensemble/ensemble.py", "Fixed weights per model from validation negative log-likelihood: better calibrated models get more weight."),
    ("Adaptive gating", "src/ensemble/gating.py", "A small network reads each image's calibrated member probabilities and returns image-specific weights."),
    ("Stacking", "src/ensemble/ensemble.py", "A logistic-regression meta-model combines the members' log-probabilities (optional, off by default)."),
]


def _model_row(m: dict, pls: dict) -> str:
    sizes = sorted({str(pls[d["domain"]].get("image_size")) for d in m["domains"] if pls.get(d["domain"])})
    size = " / ".join(f"{s} x {s} RGB" for s in sizes) if sizes else "Not configured"
    used = ", ".join(readiness.DOMAIN_LABEL.get(d["domain"], d["domain"]) for d in m["domains"]) or "No pipeline"
    n_ck, n_dom = sum(1 for d in m["domains"] if d["checkpoint_present"]), len(m["domains"])
    code = C.state_pill("Present", "check") if m["code_exists"] else C.state_pill("Not implemented", "x")
    cfg = C.state_pill("Configured", "check") if m["configured"] else C.pill("Not in any pipeline", "muted")
    rows = "".join(f'<tr><td>{esc(readiness.DOMAIN_LABEL.get(d["domain"], d["domain"]))}</td><td><span class="tg-code">{esc(d["checkpoint"] or "—")}</span></td>'
                   f'<td>{C.state_pill(d["state"])}</td></tr>' for d in m["domains"])
    details = (f'<details style="margin-top:.8rem"><summary>Checkpoint locations</summary><div class="tg-scroll"><table class="tg-mtable"><thead><tr><th>Pipeline</th><th>Expected file</th><th>State</th></tr></thead>'
               f'<tbody>{rows}</tbody></table></div></details>') if rows else ""
    return f'''<div class="tg-model"><div><div class="nm">{esc(m["display"])}</div><div class="fam">{esc(m["family"])}</div>
        <div class="rl">{esc(m["role"])}</div><p class="tg-note" style="margin:.5rem 0 0">{esc(m["summary"])}</p></div>
        <dl class="tg-spec"><dt>Input</dt><dd>{esc(size)}, normalised with the checkpoint's statistics</dd><dt>Architecture</dt><dd><span class="tg-code">{esc(str(m["timm_name"] or "—"))}</span> (timm)</dd>
        <dt>Used in</dt><dd>{esc(used)}</dd><dt>Source</dt><dd><span class="tg-code">{esc(str(m["source"] or "—"))}</span></dd></dl>
        <div><div class="tg-label">Status</div><div class="tg-row" style="gap:.4rem;margin-bottom:.55rem">{C.state_pill(m["overall"])}</div>
        <dl class="tg-spec"><dt>Code</dt><dd>{code}</dd><dt>Configuration</dt><dd>{cfg}</dd><dt>Checkpoints</dt><dd>{n_ck} of {n_dom} present</dd></dl>{details}</div></div>'''


def page() -> None:
    C.page_header("Model Lab", "The backbones, how their outputs are calibrated and fused, and what is installed on this machine. Statuses are read from the repository, not assumed.")
    pls = data.pipelines()

    C.html(C.section_head("Adaptive ensemble flow", "Each stage is verified against the source tree. A stage can be implemented in code and still wait for trained artifacts."))
    C.html(pipeline_flow(show_detail=True))
    C.html('<p class="tg-note" style="margin-top:.8rem">Domain routing is manual by default: the domain is never guessed. Automatic routing needs a separately trained domain classifier, and low-confidence routing is reported as unknown.</p>')

    C.html(C.section_head("Backbone models", "Five architectures spanning convolutional and transformer families."))
    C.html(f'<div class="tg-panel" style="padding:.3rem 1.4rem">{"".join(_model_row(m, pls) for m in data.models())}</div>')
    C.html('<p class="tg-note" style="margin-top:.8rem">A listed architecture is not evidence of trained weights or measured performance. Checkpoints and results are tracked separately.</p>')

    C.html(C.section_head("Domain pipelines", "Which models run for each imaging domain, and whether that pipeline can run inference now."))
    rows = []
    for dom in readiness.DOMAINS:
        rd = data.domain_readiness(dom)
        if not rd.get("configured"):
            rows.append(f'<tr><td class="mname">{esc(readiness.DOMAIN_LABEL[dom])}</td><td colspan="3">{C.pill("Not configured", "err")}</td></tr>')
            continue
        have = sum(1 for m in rd["models"] if m["present"])
        status = C.state_pill("Ready for inference", "check") if rd["ready"] else (C.pill("Packages missing", "err", "alert") if rd["missing_dependencies"] and not rd["missing_files"] else C.pill("Checkpoints missing", "warn", "alert"))
        rows.append(f'<tr><td class="mname">{esc(readiness.DOMAIN_LABEL[dom])}</td><td>{esc(", ".join(readiness.MODEL_INFO.get(m["model"], {}).get("display", m["model"]) for m in rd["models"]))}</td>'
                    f'<td>{esc(str(rd["dataset"]))}</td><td>{have} of {len(rd["models"])} models, ensemble {"fitted" if rd["ensemble_present"] else "not fitted"}</td><td>{status}</td></tr>')
    C.html('<div class="tg-panel" style="padding:.6rem 1rem"><div class="tg-scroll"><table class="tg-mtable"><thead><tr><th>Domain</th><th>Models</th><th>Training dataset</th><th>Artifacts</th><th>Inference</th></tr></thead>'
           f'<tbody>{"".join(rows)}</tbody></table></div></div>')

    C.html(C.section_head("How the ensemble combines models", "Each backbone predicts independently. Their calibrated probabilities are fused at the output layer; models do not share internal features."))
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        with st.container(border=True, key="tg_fusion_box"):
            C.html('<div class="tg-label">Fused probability</div>')
            st.latex(r"P_{\mathrm{final}} = \sum_{i=1}^{M} w_i \, P_i^{\mathrm{cal}}, \qquad \sum_{i} w_i = 1")
            C.html('<p class="tg-note">Each member probability is first temperature-scaled on validation data only. With gating, the weights w<sub>i</sub> differ for every image.</p>')
    with right:
        rows = "".join(f'<tr><td class="mname">{esc(n)}</td><td>{esc(d)}</td><td><span class="tg-code">{esc(f)}</span></td><td>{C.state_pill("Implemented", "check") if (readiness.ROOT / f).is_file() else C.state_pill("Not implemented", "x")}</td></tr>' for n, f, d in ENSEMBLE_STRATEGIES)
        C.html(f'<div class="tg-panel" style="padding:.6rem 1rem"><div class="tg-scroll"><table class="tg-mtable"><thead><tr><th>Strategy</th><th>What it does</th><th>Code</th><th>State</th></tr></thead><tbody>{rows}</tbody></table></div></div>')
