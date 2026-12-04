from __future__ import annotations

from html import escape as esc

from . import components as C

BLOCKS = [
    ("branch", "Why this project exists",
     ["Oral, laryngeal and oral-cancer imaging problems share a difficulty: appearances vary widely, labelled data is scarce, and a single model can be confidently wrong on unfamiliar images.",
      "ThroatGuard AI is a research framework for studying whether combining several architectures, calibrating their confidence and exposing their uncertainty gives a more honest and more inspectable analysis than any one model alone."]),
    ("layers", "Why both CNNs and transformers",
     ["Convolutional networks (EfficientNetV2-S, ConvNeXt-Tiny) build strong local texture and edge features and tend to work well with limited data.",
      "Transformers (Swin, ViT-B/16, BEiT) model longer-range relations between image regions. Using both families lets the experiments test which inductive bias suits each imaging domain, rather than assuming one."]),
    ("activity", "Adaptive ensemble weighting",
     ["Instead of averaging models equally, the ensemble can weight them by validation performance or, with a gating network, by the specific image in front of it.",
      "The aim is to let a model that is reliable for one kind of image contribute more there, while remaining measurable: weights are reported with each result and evaluated against fixed-weight baselines."]),
    ("clock", "Confidence calibration and uncertainty",
     ["Raw network scores are often over-confident. Each model gets a temperature fitted on validation data only, so that its probabilities better match how often it is right.",
      "If the fused confidence falls below a configurable threshold, the result is labelled for expert review instead of presenting a class. The threshold is a research flag, not a clinical decision rule."]),
    ("eye", "Visual explainability",
     ["Grad-CAM (convolutional models and Swin) and attention rollout (ViT, BEiT) show which regions influenced a prediction.",
      "These maps are interpretation aids. They can highlight irrelevant regions, they are not causal explanations, and they are not evidence of disease."]),
]
LIMITS = [
    "No trained clinical weights are distributed with this repository, and no performance figures are claimed. Every number must be produced by training and evaluating on your own copy of the data.",
    "Dataset adapters are configuration-driven and must be verified against the exact dataset release downloaded.",
    "Small, single-centre datasets and acquisition artefacts can inflate apparent performance. External validation is required before any conclusion.",
    "If patient identifiers are unavailable, splits are image-level and patient leakage cannot be excluded.",
    "Image-quality checks are heuristics, and temperature scaling can still be miscalibrated under distribution shift.",
    "The optional automatic domain classifier may learn dataset-specific artefacts, so manual domain selection is the default.",
]
FUTURE = [
    "External, multi-centre validation and subgroup performance reporting.",
    "Prospective evaluation with clinician review, before any discussion of clinical use.",
    "Stronger uncertainty estimation, for example conformal prediction or deep ensembles, compared against temperature scaling.",
    "Using the optional cell and tissue annotations (OCELOT) as an auxiliary module rather than a cancer-classification source.",
    "Robustness testing across devices, lighting, stains and image quality.",
]


def page() -> None:
    C.page_header("About ThroatGuard AI", "An adaptive multi-model deep learning framework for throat, laryngeal and oral cancer detection and characterization, built as a research prototype.")
    C.html(f'<div class="tg-panel warn" role="note"><div class="tg-row" style="gap:.8rem;align-items:flex-start">{C.icon("alert", 22)}<div>'
           '<h3 class="tg-h" style="font-size:1.1rem">An experimental research prototype</h3>'
           '<p class="tg-sub" style="color:var(--text-2);max-width:72ch">ThroatGuard AI is not a clinically validated diagnostic system, is not a medical device, and must not be used to make or inform clinical decisions. '
           'Every output is an experimental model prediction that requires assessment by a qualified clinician or pathologist.</p></div></div></div>')
    C.html('<div style="height:2rem"></div>')
    for ic, title, paras in BLOCKS:
        C.html(f'<div class="tg-prose" style="display:grid;grid-template-columns:minmax(0,.8fr) minmax(0,2fr);gap:2rem;padding:1.6rem 0;border-top:1px solid var(--line)">'
               f'<div class="tg-row" style="align-items:flex-start;gap:.7rem;color:var(--teal)">{C.icon(ic, 22)}<h3 style="color:var(--text);margin:0">{esc(title)}</h3></div>'
               f'<div>{"".join(f"<p>{esc(p)}</p>" for p in paras)}</div></div>')
    C.html(C.section_head("Current limitations", "What this prototype does not do, and where results should be treated with caution."))
    C.html(f'<div class="tg-panel"><ul class="tg-prose" style="margin:0;padding-left:1.1rem;color:var(--text-2)">{"".join(f"<li>{esc(t)}</li>" for t in LIMITS)}</ul></div>')
    C.html(C.section_head("Future work", "Directions that would be needed to move from prototype toward scientific evidence."))
    C.html(f'<div class="tg-panel"><ul class="tg-prose" style="margin:0;padding-left:1.1rem">{"".join(f"<li>{esc(t)}</li>" for t in FUTURE)}</ul></div>')
    C.html(C.section_head("Privacy and responsible use"))
    C.html('<div class="tg-grid c2">' + "".join(f'<div class="tg-panel" style="padding:1rem 1.1rem"><div class="tg-label">{t}</div><div class="tg-note">{d}</div></div>' for t, d in [
        ("Local processing", "Uploaded images are analysed on the computer running the app. The app does not transmit them and does not write them to the project folder."),
        ("No compliance claims", "This project makes no claim of HIPAA, GDPR or any other regulatory compliance, and it has had no clinical validation."),
        ("Respect dataset terms", "Follow each dataset's licence, consent and citation requirements, and never commit patient data. data/, checkpoints/ and results/ are git-ignored."),
        ("Do not upload identifiable data", "Remove names, dates and other identifiers from images before using them with this tool.")]) + '</div>')
