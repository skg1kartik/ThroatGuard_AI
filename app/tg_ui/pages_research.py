"""Research-results dashboard for the completed laryngeal experiments."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.utils import readiness
from . import components as C

ROOT = readiness.ROOT
CV_DIR = ROOT / "results" / "laryngeal_cv" / "combined"
METRICS_DIR = ROOT / "results" / "metrics"

CV_METRICS = {
    "Accuracy": ("accuracy_mean", "accuracy_std"),
    "F1-score": ("f1_mean", "f1_std"),
    "ROC-AUC": ("roc_auc_mean", "roc_auc_std"),
    "PR-AUC": ("pr_auc_mean", "pr_auc_std"),
    "MCC": ("mcc_mean", "mcc_std"),
    "ECE (lower is better)": ("ece_mean", "ece_std"),
    "Brier score (lower is better)": ("brier_mean", "brier_std"),
}


@st.cache_data(ttl=10, show_spinner=False)
def _csv(path_text: str):
    path = Path(path_text)
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def _json(path_text: str):
    path = Path(path_text)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt_pct(value):
    return f"{float(value):.2%}"


def _metric_card(label: str, value, note: str = ""):
    if pd.isna(value):
        return C.stat(label, "—", note)
    return C.stat(label, _fmt_pct(value), note)


def _original_experiment():
    test_path = METRICS_DIR / "laryngeal_test_model_comparison.csv"
    val_path = METRICS_DIR / "laryngeal_val_model_comparison.csv"
    best_path = METRICS_DIR / "laryngeal_best_validated.json"
    test, val, best = _csv(str(test_path)), _csv(str(val_path)), _json(str(best_path))

    if test is None:
        C.html(C.empty_state(
            "Original evaluation CSV not found",
            "Expected results/metrics/laryngeal_test_model_comparison.csv. Run the existing evaluation command to regenerate the tables.",
            "file"))
        return

    adaptive = test[test["Model"].astype(str).str.lower().eq("adaptive ensemble")]
    selected = adaptive.iloc[0] if not adaptive.empty else test.iloc[0]
    best_name = (best or {}).get("best_validated_model", "Not recorded")
    best_note = (best or {}).get("note", "Model selection must be based on validation data, not test scores.")

    st.markdown("**Original experiment — held-out test split**")
    st.caption("These values come from the original evaluation pipeline. They are separate from the three-fold follow-up experiment below.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Adaptive Ensemble accuracy", _fmt_pct(selected["Accuracy"]))
    c2.metric("Adaptive Ensemble F1", _fmt_pct(selected["F1"]))
    c3.metric("Adaptive Ensemble ROC-AUC", _fmt_pct(selected["ROC-AUC"]))
    c4.metric("Adaptive Ensemble ECE", f'{float(selected["ECE"]):.4f}', help="Lower is better.")
    st.caption(f"Best model selected on validation balanced accuracy: **{best_name}**. {best_note}")

    with st.expander("Original held-out test metrics", expanded=True):
        st.dataframe(test, hide_index=True, use_container_width=True)
        st.download_button("Download original test metrics CSV", test.to_csv(index=False).encode("utf-8"),
                           "laryngeal_original_test_metrics.csv", "text/csv", key="tg_dl_original_test")
    if val is not None:
        with st.expander("Original validation metrics (model selection)", expanded=False):
            st.dataframe(val, hide_index=True, use_container_width=True)
            st.download_button("Download validation metrics CSV", val.to_csv(index=False).encode("utf-8"),
                               "laryngeal_original_validation_metrics.csv", "text/csv", key="tg_dl_original_val")


def _cross_validation():
    summary_path = CV_DIR / "cross_validation_mean_std.csv"
    folds_path = CV_DIR / "all_fold_results.csv"
    protocol_path = CV_DIR / "protocol.json"
    summary, folds, protocol = _csv(str(summary_path)), _csv(str(folds_path)), _json(str(protocol_path))

    if summary is None:
        C.html(C.empty_state(
            "Three-fold summary not found",
            "Expected results/laryngeal_cv/combined/cross_validation_mean_std.csv. The CV results section will populate when that file is present.",
            "file"))
        return

    st.markdown("**Follow-up three-fold evaluation**")
    st.caption("Values are mean ± sample standard deviation across three held-out folds. They are not pooled out-of-fold metrics.")
    preferred = summary[summary["Model"].astype(str).str.lower().eq("equal-weight soft voting")]
    bei = summary[summary["Model"].astype(str).str.lower().eq("beit")]
    if not preferred.empty and not bei.empty:
        a, b, c = st.columns(3)
        a.metric("Soft-voting mean accuracy", _fmt_pct(preferred.iloc[0]["accuracy_mean"]),
                 f'± {_fmt_pct(preferred.iloc[0]["accuracy_std"])}')
        b.metric("BEiT mean accuracy", _fmt_pct(bei.iloc[0]["accuracy_mean"]),
                 f'± {_fmt_pct(bei.iloc[0]["accuracy_std"])}')
        brier = float(bei.iloc[0]["ece_mean"])
        c.metric("BEiT mean ECE", f"{brier:.4f}", help="Lower is better; this is expected calibration error.")

    metric_label = st.selectbox("Metric to visualise", list(CV_METRICS), key="tg_cv_metric")
    mean_col, std_col = CV_METRICS[metric_label]
    plot_df = summary[["Model", mean_col, std_col]].copy()
    plot_df = plot_df.sort_values(mean_col, ascending=metric_label.startswith(("ECE", "Brier")))
    plot_df = plot_df.set_index("Model")
    chart_df = plot_df[[mean_col]].rename(columns={mean_col: metric_label})
    st.bar_chart(chart_df, use_container_width=True)
    st.caption("Bars show fold-wise means. The adjacent table reports the corresponding fold-wise sample standard deviations.")
    display = summary[["Model", mean_col, std_col]].copy()
    display[metric_label + " (mean ± SD)"] = display.apply(
        lambda r: f'{r[mean_col]:.4f} ± {r[std_col]:.4f}', axis=1)
    st.dataframe(display[["Model", metric_label + " (mean ± SD)"]], hide_index=True, use_container_width=True)

    if folds is not None:
        st.markdown("**Fold-by-fold results**")
        fold_metric = st.selectbox(
            "Fold metric",
            ["accuracy", "f1", "roc_auc", "pr_auc", "mcc", "ece", "brier"],
            format_func=lambda x: {"accuracy":"Accuracy","f1":"F1","roc_auc":"ROC-AUC","pr_auc":"PR-AUC",
                                   "mcc":"MCC","ece":"ECE","brier":"Brier score"}[x],
            key="tg_fold_metric")
        pivot = folds.pivot(index="held_out_fold", columns="Model", values=fold_metric)
        st.line_chart(pivot, use_container_width=True)
        with st.expander("All fold-level metric rows"):
            st.dataframe(folds, hide_index=True, use_container_width=True)
            st.download_button("Download all fold results CSV", folds.to_csv(index=False).encode("utf-8"),
                               "laryngeal_cv_all_fold_results.csv", "text/csv", key="tg_dl_cv_folds")
    st.download_button("Download CV mean ± SD CSV", summary.to_csv(index=False).encode("utf-8"),
                       "laryngeal_cv_mean_std.csv", "text/csv", key="tg_dl_cv_summary")

    if protocol:
        with st.expander("CV protocol details"):
            st.json(protocol)


def _diagnostic_plots():
    st.markdown("**Plots generated by the original evaluation script**")
    groups = [
        ("Confusion matrices", ROOT / "results" / "confusion_matrices"),
        ("ROC and precision–recall curves", ROOT / "results" / "roc_curves"),
        ("Calibration diagrams", ROOT / "results" / "calibration"),
    ]
    for label, folder in groups:
        files = sorted(folder.glob("laryngeal_*.png")) if folder.is_dir() else []
        if not files:
            st.info(f"{label}: no saved laryngeal plot files found in `{folder.relative_to(ROOT)}`.")
            continue
        with st.expander(f"{label} ({len(files)} files)", expanded=(label == "Confusion matrices")):
            options = ["All"] + [p.name for p in files]
            choice = st.selectbox(f"Choose {label.lower()} file", options, key="tg_plot_" + label)
            chosen = files if choice == "All" else [folder / choice]
            for start in range(0, len(chosen), 2):
                cols = st.columns(2)
                for col, image_path in zip(cols, chosen[start:start+2]):
                    col.image(str(image_path), caption=image_path.stem.replace("laryngeal_", "").replace("_", " "),
                              use_container_width=True)


def page() -> None:
    C.page_header("Research Results", "A transparent view of the original held-out evaluation and the separate three-fold follow-up experiment.")
    C.html(C.disclaimer())
    tabs = st.tabs(["Original evaluation", "Three-fold CV", "Diagnostic plots", "Interpretation"])
    with tabs[0]:
        _original_experiment()
    with tabs[1]:
        _cross_validation()
    with tabs[2]:
        _diagnostic_plots()
    with tabs[3]:
        st.markdown("### What the results mean")
        st.markdown(
            "- The original experiment's **Adaptive Ensemble** was selected using validation balanced accuracy. "
            "Its held-out test results are reporting results, not the selection criterion.\n"
            "- In the follow-up CV summary, **equal-weight soft voting** has the highest mean accuracy, F1 and MCC. "
            "**BEiT** is the strongest individual backbone by mean accuracy and has the highest mean ROC-AUC and PR-AUC.\n"
            "- BEiT has lower mean ECE than the soft-voting ensemble. Discrimination and calibration are different properties."
        )
        st.warning(
            "The original FOLD 3 test results had already been inspected before the follow-up three-fold CV. "
            "The CV should therefore be described as a follow-up analysis, not a fully untouched or preregistered confirmatory evaluation."
        )
        st.markdown(
            "### Dataset and interpretation limits\n"
            "- Dataset: 1,320 patches from 33 patients, four supplied classes (Le, He, HBv, IPCL), "
            "100 × 100 pixels, arranged in three original folds of 440 patches each.\n"
            "- The source publication describes the original folds as patient groups. The CSV `patient_id` fields "
            "are blank; individual patient IDs are not inferred from filenames.\n"
            "- Metrics displayed here are patch-level. Multiple patches from one patient are correlated and must not "
            "be treated as 1,320 independent clinical subjects.\n"
            "- No external validation cohort or prospective clinical study is reported. These results do not establish "
            "patient-level diagnostic performance or clinical readiness."
        )
        st.markdown("### Reproducibility files")
        st.code(
            "results/metrics/laryngeal_test_model_comparison.csv\n"
            "results/metrics/laryngeal_val_model_comparison.csv\n"
            "results/laryngeal_cv/combined/all_fold_results.csv\n"
            "results/laryngeal_cv/combined/cross_validation_mean_std.csv\n"
            "results/laryngeal_cv/combined/protocol.json",
            language="text")


if __name__ == "__main__":
    pass
