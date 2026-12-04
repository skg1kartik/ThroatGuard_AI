# ThroatGuard AI — local execution report

This report records checks performed in the ChatGPT execution container on 2026-10-29. It is not a claim that models have been trained.

## Repository inspection
- Extracted and inspected the uploaded `throatguard_redesign.zip`.
- The repository already contains model wrappers for EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16, and BEiT; training/evaluation/ensemble code; a Streamlit UI; configs; and tests.
- Added `scripts/download_datasets.py` for official Zenodo API downloads, access-right checks, partial-download retry, optional safe extraction, and checksum verification when supplied.
- Updated dataset preparation instructions and added a research protocol/dataset documentation/paper draft/results template/limitations set under `research/`.

## Tests and checks
- `python -m compileall -q src app scripts tests`: passed.
- `pytest -q tests/test_data.py tests/test_splits_leakage.py tests/test_losses.py tests/test_readiness.py`: 26 passed, 1 warning.
- `pytest -q` full suite: blocked during test collection because `timm` is not installed in the execution environment.
- `python scripts/smoke_test.py`: blocked for the same missing `timm` dependency.
- Attempted dependency installation and official Zenodo API access; network DNS is unavailable in this execution environment, so dependencies and datasets could not be fetched here.

## Not completed
- No dataset was downloaded in this run.
- No pretrained weights were downloaded.
- No model was fully trained and no performance metrics were measured.
- Oral-cavity access restrictions and large Multi-OSCC storage needs must be checked from the user's network before downloading.

## Next steps on a computer with internet access
1. Create/activate a Python environment supported by the project and run `pip install -r requirements.txt`.
2. Run `python scripts/download_datasets.py --dataset laryngeal --extract`.
3. Inspect the extracted folder and license/terms; validate class labels and fold/patient split semantics before training.
4. Build the manifest and leakage-safe split protocol. Do not treat random patch-level splits as patient-independent.
5. Run smoke tests, train one model, then train and compare all five architectures on the same task and splits.
