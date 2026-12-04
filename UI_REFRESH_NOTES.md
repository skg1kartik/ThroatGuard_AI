# ThroatGuard AI: dashboard rebuild notes

Rebuilt the Streamlit UI (kept Streamlit; no framework migration). New code: `app/tg_ui/` (UI), `src/utils/readiness.py`
(repository inspection), `src/utils/uploads.py` (upload validation), `src/utils/jobs.py` (whitelisted script runner),
`.streamlit/config.toml` (theme). `src/inference/pipeline.py` received small additive changes: per-call
`uncertainty_threshold` / `ensemble_method`, `ensemble_method` in the result, opt-in `return_arrays`.

Verified in a headless browser: all five pages render without exceptions or horizontal overflow, upload validation,
preview, remove, mobile menu and navigation, and the "packages missing" state. Results rendering was checked with
synthetic data in a throwaway harness only. **Not verified:** real inference (PyTorch could not be installed in the
test environment) and the pre-existing pytest suite.
