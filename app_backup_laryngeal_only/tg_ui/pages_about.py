from __future__ import annotations

from html import escape as esc

from . import components as C

BLOCKS = [
    ("branch", "Why this project exists",
     ["Laryngeal image-patch classification is challenging because tissue appearance varies, labelled datasets are limited, and a model can be confidently wrong on unfamiliar images.",
      "ThroatGuard AI is a research framework for studying whether combining several architectures, calibrating their confidence and exposing their uncertainty gives a more honest and more inspectable analysis than any one model alone."]),
    ("layers", "Why both CNNs and transformers",
     ["Convolutional networks (EfficientNet and ConvNeXt) learn local texture and edge features from image patches.",
      "Transformers (Swin, ViT and BEiT) model relationships between image regions. Comparing both families lets the experiments measure which architecture performs best under the defined evaluation protocol."]),
    ("activity", "Adaptive ensemble weighting",
     ["Instead of averaging models equally, the ensemble can weight them by validation performance or, with a gating network, by the specific image in front of it.",
      "The original evaluation includes validation-weighted and adaptive-gating ensemble outputs. The separate three-fold follow-up also evaluates an uncalibrated equal-weight soft-voting baseline; these protocols are reported separately."]),
    ("clock", "Confidence calibration and uncertainty",
     ["In the original ensemble experiment, member-model temperatures were fitted on validation data only. The separate three-fold follow-up used uncalibrated softmax probabilities for its equal-weight voting baseline.",
      "If the fused confidence falls below a configurable threshold, the result is labelled for expert review instead of presenting a class. The threshold is a research flag, not a clinical decision rule."]),
    ("eye", "Visual explainability",
     ["Grad-CAM (convolutional models and Swin) and attention rollout (ViT, BEiT) show which regions influenced a prediction.",
      "These maps are interpretation aids. They can highlight irrelevant regions, they are not causal explanations, and they are not evidence of disease."]),
]
LIMITS = [
    "The laryngeal dataset contains 1,320 patches from 33 patients. Multiple patches from one patient are correlated observations, not independent clinical subjects.",
    "The reported metrics are patch-level. They do not establish patient-level diagnostic performance or clinical utility.",
    "The original FOLD 3 test results had been inspected before the follow-up three-fold CV. The CV is not a fully untouched or preregistered confirmatory evaluation.",
    "No independent external validation cohort or prospective clinical study is reported.",
    "The original manifest patient_id fields are blank; individual patient IDs must not be inferred from patch filenames.",
    "Image-quality checks and explanation maps are technical aids, not clinically validated decision rules or causal explanations.",
    "The system is a research prototype only and must not be used to diagnose, screen, triage or guide patient management.",
]
FUTURE = [
    "External, multi-centre validation and subgroup performance reporting.",
    "Prospective evaluation with clinician review, before any discussion of clinical use.",
    "Stronger uncertainty estimation, for example conformal prediction or deep ensembles, compared against temperature scaling.",
    "Using the optional cell and tissue annotations (OCELOT) as an auxiliary module rather than a cancer-classification source.",
    "Robustness testing across devices, lighting, stains and image quality.",
]


def page() -> None:
    C.page_header("About ThroatGuard AI", "A deep-learning research prototype for laryngeal tissue image-patch classification, model comparison and uncertainty analysis.")
    C.html(f'<div class="tg-panel warn" role="note"><div class="tg-row" style="gap:.8rem;align-items:flex-start">{C.icon("alert", 22)}<div>'
           '<h3 class="tg-h" style="font-size:1.1rem">An experimental research prototype</h3>'
           '<p class="tg-sub" style="color:var(--text-2);max-width:72ch">ThroatGuard AI is not a clinically validated diagnostic system, is not a medical device, and must not be used to make or inform clinical decisions. '
           'Every output is an experimental dataset-class prediction. It is not a patient diagnosis and must not be used for clinical decisions.</p></div></div></div>')
    C.html('<div style="height:2rem"></div>')
    for ic, title, paras in BLOCKS:
        C.html(f'<div class="tg-prose" style="display:grid;grid-template-columns:minmax(0,.8fr) minmax(0,2fr);gap:2rem;padding:1.6rem 0;border-top:1px solid var(--line)">'
               f'<div class="tg-row" style="align-items:flex-start;gap:.7rem;color:var(--teal)">{C.icon(ic, 22)}<h3 style="color:var(--text);margin:0">{esc(title)}</h3></div>'
               f'<div>{"".join(f"<p>{esc(p)}</p>" for p in paras)}</div></div>')
    C.html(C.section_head("Completed laryngeal study", "Dataset and evaluation facts recorded in the project materials."))
    C.html('<div class="tg-grid c4">' + "".join(C.stat(label, value, note) for label, value, note in [
        ("Image patches", "1,320", "100 × 100 pixels"),
        ("Patients", "33", "Source publication cohort"),
        ("Dataset classes", "4", "Le, He, HBv, IPCL"),
        ("Original folds", "3", "440 patches per fold")]) + '</div>')
    C.html('<p class="tg-note" style="margin-top:.7rem">The source publication describes the three original folds as patient groups (11 patients per fold). The CSV patient_id fields are blank; individual patient-to-patch identifiers were not reconstructed.</p>')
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
