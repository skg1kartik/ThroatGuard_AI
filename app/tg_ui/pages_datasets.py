from __future__ import annotations

from html import escape as esc

import pandas as pd
import streamlit as st
import sys

from src.utils import jobs, readiness

from . import components as C
from . import data

ROOT = readiness.ROOT
PY = f'"{sys.executable}"'
LOWER_BETTER = {"Brier Score", "ECE"}


def _dataset_card(d: dict) -> str:
    sc = d["split_counts"]
    splits = ", ".join(f"{k} {v}" for k, v in sc.items()) if d["splits_ready"] else "Not created"
    members = f'{len(d["members_present"])} of {len(d["pipeline_models"])} trained'
    if d["class_names"]:
        classes = "Classes: " + ", ".join(d["class_names"])
    elif d.get("tasks"):
        classes = "Tasks: " + ", ".join(d["tasks"])
    else:
        classes = "Classes defined at training time"
    rows = [("Configuration", C.pill("Configured", "info", "check") if d["configured"] else C.pill("Not configured", "err")),
            ("Local data", f'<span class="tg-code">{esc(str(d["data_root"]))}</span> ' + (C.pill("Found", "ok") if d["available_locally"] else C.pill("Not found", "warn"))),
            ("Manifest", f'{d["manifest_rows"]} images' if d["manifest_present"] else "Not built"),
            ("Patient-level splits", esc(splits)),
            ("Member models", members), ("Fitted ensemble", "Yes" if d["ensemble_present"] else "No"),
            ("Evaluation", C.pill("Results available", "ok") if d["evaluation"] else C.pill("Not yet completed", "warn"))]
    ladder = "".join(f'<div class="rw"><span>{k}</span><span class="v">{v}</span></div>' for k, v in rows)
    return f'''<div class="tg-ds"><div class="tg-split"><div><h3>{esc(d["name"])}</h3><div class="tg-note">{esc(d["kind"])}</div></div>{C.state_pill(d["primary_status"])}</div>
        <p class="tg-note" style="margin:.7rem 0 0">{esc(classes)}.<br>Source: {esc(d["reference"])}</p><div class="tg-ladder">{ladder}</div></div>'''


def _metric_tiles(row: pd.Series) -> str:
    tiles = []
    for col in readiness.METRIC_COLUMNS:
        if col in row.index and pd.notna(row[col]):
            note = "lower is better" if col in LOWER_BETTER else ""
            tiles.append(C.stat(col, f"{float(row[col]):.3f}", note))
    return f'<div class="tg-grid c4">{"".join(tiles)}</div>' if tiles else ""


def _results(dset: dict) -> None:
    ds = dset["id"]
    test, val = readiness.load_metrics(ROOT, ds, "test"), readiness.load_metrics(ROOT, ds, "val")
    if test is None:
        C.html(C.empty_state("Evaluation not yet completed",
                             f"No test metrics file exists for {dset['name']}. Results appear here once the models are trained and evaluate.py has been run. No placeholder values are shown.",
                             "activity"))
        return
    best = readiness.load_best_validated(ROOT, ds)
    names = list(test["Model"])
    default = best["best_validated_model"] if best and best.get("best_validated_model") in names else names[0]
    tab_t, tab_v = st.tabs(["Held-out test set", "Validation set"])
    with tab_t:
        pick = st.selectbox("Model or ensemble", names, index=names.index(default), key=f"tg_ev_model_{ds}")
        row = test[test["Model"] == pick].iloc[0]
        n_label = "n = %d test images" % int(row["n"]) if "n" in row.index and pd.notna(row["n"]) else ""
        n_pill = C.pill(n_label, "muted") if n_label else ""
        best_pill = C.pill("Best on validation", "info", "check") if pick == default else ""
        C.html(f'<div class="tg-row" style="margin:.4rem 0 .9rem">{n_pill}{best_pill}</div>{_metric_tiles(row)}')
        C.html('<p class="tg-note" style="margin-top:.8rem;max-width:80ch">Binary tasks report positive-class values; multi-class tasks report macro averages over classes present. '
               'The test set is for reporting only and was not used to choose models or fit calibration.</p>')
        st.dataframe(test, hide_index=True, width="stretch")
    with tab_v:
        if val is None:
            C.html(C.empty_state("No validation table", "The validation comparison file was not found.", "file"))
        else:
            C.html(C.callout("info", "Validation scores are optimistic for ensembles.", (best or {}).get("note", "Ensembles are fitted on the validation split; confirm on the test table."), raw_body=False))
            st.dataframe(val, hide_index=True, width="stretch")
    plots = readiness.evaluation_plots(ROOT, ds)
    if plots:
        with st.expander("Diagnostic plots written by the evaluation run"):
            for label, files in plots.items():
                st.markdown(f"**{label}**")
                cols = st.columns(min(3, len(files)))
                for i, f in enumerate(files):
                    cols[i % len(cols)].image(str(f), caption=f.stem.replace(f"{ds}_", "").replace("_", " "), width="stretch")


def _cmd(*parts: str) -> str:
    return " ".join(parts)


def _workflow(dset_by_dom: dict, domain: str) -> None:
    d = dset_by_dom[domain]
    cfg = d["config"].replace("/", "\\")
    steps = [
        ("Prepare dataset and manifest", "Place the dataset under its data root, inspect its layout, then build the manifest.", d["manifest_present"],
         f'{PY} scripts\\prepare_datasets.py inspect {str(d["data_root"]).replace("/", chr(92))}\n{PY} scripts\\prepare_datasets.py build --config {cfg}', "Manifest built" if d["manifest_present"] else "Pending"),
        ("Create patient-level splits", "Keeps all images of one patient in a single split to reduce leakage.", d["splits_ready"],
         f'{PY} scripts\\make_splits.py --config {cfg}\n{PY} scripts\\check_data_leakage.py --check-hashes', "Splits ready" if d["splits_ready"] else "Pending"),
        ("Train member models", "Trains every backbone listed for this pipeline.", len(d["members_present"]) == len(d["pipeline_models"]),
         "\n".join(f"{PY} scripts\\train_model.py --model {m} --dataset {d['id']} --config {cfg}" for m in d["pipeline_models"]), f'{len(d["members_present"])} of {len(d["pipeline_models"])} trained'),
        ("Fit calibration and ensemble", "Temperature scaling, validation weights and gating, using validation data only.", d["ensemble_present"],
         f"{PY} scripts\\fit_ensemble.py --pipeline {domain}", "Fitted" if d["ensemble_present"] else "Pending"),
        ("Evaluate on the held-out test set", "Writes metrics, confusion matrices, ROC/PR and calibration plots to results/.", d["evaluation"],
         f"{PY} scripts\\evaluate.py --pipeline {domain}", "Results available" if d["evaluation"] else "Pending"),
    ]
    cells = []
    for t, desc, done, cmd, state in steps:
        cells.append(f'<div class="tg-step {"done" if done else ""}"><div><div class="t">{esc(t)}</div><div class="d">{esc(desc)}</div>'
                     f'<details style="margin-top:.5rem"><summary>PowerShell command</summary>{C.code_block(cmd)}</details></div>{C.pill(state, "ok" if done else "muted", "check" if done else None)}</div>')
    C.html(f'<div class="tg-steps">{"".join(cells)}</div>')

    scripts = readiness.available_scripts()
    C.html('<div style="height:1rem"></div>')
    st.markdown("**Run from here**")
    st.caption("These buttons run the repository's own scripts on this computer. They are enabled only when their prerequisites exist.")
    c1, c2 = st.columns(2, gap="medium")
    members_ok = len(d["members_present"]) == len(d["pipeline_models"])
    with c1:
        can_fit = scripts["fit_ensemble"] and members_ok and d["splits_ready"]
        overwrite_ok = True
        if d["ensemble_present"]:
            overwrite_ok = st.checkbox("Replace the existing fitted ensemble", key=f"tg_ow_{domain}",
                                       help=f"This rewrites checkpoints/{d['id']}/ensemble.pt. Member checkpoints are not modified.")
        run_fit = st.button("Fit ensemble", icon=":material/tune:", key=f"tg_fit_{domain}", width="stretch", disabled=not (can_fit and overwrite_ok))
        if not can_fit:
            st.caption("Needs trained member models and created splits.")
    with c2:
        can_eval = scripts["evaluate"] and d["ensemble_present"] and d["splits_ready"]
        run_eval = st.button("Run evaluation", icon=":material/analytics:", key=f"tg_eval_{domain}", width="stretch", disabled=not can_eval)
        if not can_eval:
            st.caption("Needs a fitted ensemble and created splits.")
    for flag, script in ((run_fit, "fit_ensemble"), (run_eval, "evaluate")):
        if flag:
            with st.spinner(f"Running {script}.py for the {domain} pipeline. This can take a while."):
                res = jobs.run_pipeline_script(script, domain)
            st.cache_data.clear()
            (st.success if res.ok else st.error)(f"{script}.py finished in {res.seconds:.0f} s" if res.ok else f"{script}.py failed (exit code {res.returncode})")
            with st.expander("Script output", expanded=not res.ok):
                st.code(res.output or "(no output)", language="text")
            if res.ok:
                st.toast(f"{script} completed", icon=":material/check_circle:")


def page() -> None:
    C.page_header("Datasets & Evaluation", "Which datasets are configured and present, how the evaluation is meant to be run, and the measured results that exist so far.")
    dsets = data.datasets()
    by_dom = {d["domain"]: d for d in dsets}

    C.html(C.section_head("Laryngeal dataset", "The single dataset used by this laryngeal research application. Status is read from the file system."))
    cards = [_dataset_card(d) for d in dsets]
    for o in []:  # Other dataset/pipeline options are intentionally hidden in this laryngeal-only app.
        cards.append(f'''<div class="tg-ds"><div class="tg-split"><div><h3>{esc(o["name"])}</h3><div class="tg-note">{esc(o["kind"])}</div></div>{C.pill("Not configured", "muted")}</div>
            <p class="tg-note" style="margin:.7rem 0 0">Source: {esc(o["reference"])}<br>{esc(o["note"])} A dataset adapter exists in the code: {"yes" if o["adapter_present"] else "no"}. No pipeline configuration or local data was found.</p></div>''')
    C.html(f'<div class="tg-grid c2">{"".join(cards)}</div>')

    C.html(C.section_head("Evaluation results", "Measured values from results/metrics, shown exactly as written by the evaluation script."))
    ids = [d["domain"] for d in dsets]
    dom = st.segmented_control("Dataset", ids, format_func=lambda x: by_dom[x]["name"], default=ids[0], key="tg_res_dom", label_visibility="collapsed") or ids[0]
    _results(by_dom[dom])

    C.html(C.section_head("Laryngeal evaluation workflow", "From raw data to reported metrics. Original source folds are patient-grouped; see Research Results for the follow-up CV prior-exposure disclosure."))
    wf = st.segmented_control("Pipeline", ids, format_func=lambda x: readiness.DOMAIN_LABEL[x], default=ids[0], key="tg_wf_dom", label_visibility="collapsed") or ids[0]
    _workflow(by_dom, wf)

    C.html(C.section_head("Metrics reported by the evaluation script"))
    items = [("Classification", "Accuracy, balanced accuracy, precision, recall, specificity, F1, MCC"), ("Ranking", "ROC-AUC and PR-AUC"),
             ("Calibration", "Brier score and expected calibration error (ECE)"), ("Speed", "Inference time per image")]
    C.html('<div class="tg-grid c4">' + "".join(f'<div class="tg-panel" style="padding:1rem"><div class="tg-label">{t}</div><div class="tg-note">{d}</div></div>' for t, d in items) + '</div>')
