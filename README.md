# THROATGUARD-AI

**ThroatGuard AI: Adaptive Multi-Model Deep Learning Framework for Throat, Laryngeal and Oral Cancer Detection, Classification and Explainability**

> ⚠️ **Research / educational prototype - NOT a medical diagnostic device.** Results must not be used as a substitute for evaluation by qualified healthcare professionals. Every prediction is experimental and requires evaluation by a qualified clinician/pathologist. No pretrained clinical weights are shipped, and **no performance numbers are claimed**: *results will be generated after training.*

## Overview
A multi-stage image-analysis framework: quality check → domain selection → specialist model pipeline → calibrated predictions from several backbones → learned **gating network** weights them → fused prediction → uncertainty check → explanation heatmap.

```mermaid
flowchart TD
  A[Uploaded image] --> B[Quality checks: blur / brightness / corruption]
  B --> C{Domain<br/>manual or trained classifier}
  C -->|oral| O[EfficientNetV2-S · ConvNeXt-T · Swin-T]
  C -->|laryngeal| L[ConvNeXt-T · Swin-T · ViT-B/16]
  C -->|histopathology| H[ConvNeXt-T · Swin-T · ViT-B/16 · BEiT]
  O & L & H --> T[Temperature scaling per model<br/>fitted on validation only]
  T --> G[Gating network → softmax weights]
  T --> F[Weighted fusion  Σ wᵢ·pᵢ]
  G --> F
  F --> U{max prob ≥ threshold?}
  U -->|yes| P[Model prediction + confidence]
  U -->|no| R[UNCERTAIN / REFER FOR EXPERT REVIEW]
  P & R --> X[Grad-CAM / attention heatmap]
```

## Features
- Five backbones with one interface (`model(x) → logits`, `model.forward_features(x) → embedding`): EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16, BEiT (timm, ImageNet-pretrained when available).
- Configurable dataset adapters that **never invent labels** (unmapped labels raise errors; missing task labels stay missing).
- **Patient-level splits** (70/15/15, seeded) + `scripts/check_data_leakage.py` that fails on overlap.
- Temperature scaling, ECE, Brier score, reliability diagrams - fitted on validation only (the API refuses `split="test"`).
- Validation-score weighting, learned gating network, optional stacking ensemble.
- Shared-encoder multi-task learning with masked loss for partially labelled data (Multi-OSCC).
- Grad-CAM (EfficientNet, ConvNeXt, Swin last stage) and attention rollout (ViT, BEiT).
- Uncertainty abstention, Streamlit UI, reproducibility metadata per run, pytest suite.

## Supported datasets
| ID | Dataset | Use | Notes |
|---|---|---|---|
| A | [Laryngeal dataset](https://github.com/Hafizrna/laryngeal-dataset) | laryngeal pipeline | classes **Le, He, HBv, IPCL** only |
| B | [Annotated Oral Cavity Images (Zenodo)](https://zenodo.org/doi/10.5281/zenodo.10664056) | oral pipeline | healthy / benign / OPMD / cancer; folder or CSV adapter |
| C | [Multi-OSCC](https://github.com/guanjinquan/OSCC-PathologyImageDataset) | histopathology pipeline | tasks REC, LNM, TD (WD/MD/PD), TI, CE, PI via CSV adapter |
| D | [OCELOT](https://zenodo.org/records/8417503) | optional cell/tissue module | **not** a cancer-classification dataset; classification training is refused |
| E | [OSCC weights/embeddings](https://zenodo.org/records/19551358) | optional | `src/models/external_weights.py` loads local files only if architecture matches |

Dataset layouts differ between releases. The downloader uses the official Zenodo record API, checks supplied checksums, preserves partial downloads for retry, and refuses records marked restricted. For large files over 2 GB, explicitly pass `--allow-large`. The downloader does not bypass access controls. The adapters are configurable and **must be verified against your download** (`prepare_datasets.py inspect`). If a dataset only supports a task, restrict training to that task.

## Installation
```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
pytest                                  # verify the installation (uses synthetic data, no downloads)
```

## Dataset preparation
```bash
python scripts/prepare_datasets.py info                       # dataset sources and layout guidance
python scripts/download_datasets.py --dataset laryngeal       # public Zenodo record, resumable download
python scripts/download_datasets.py --dataset oral_cavity      # checks whether official access is restricted
python scripts/download_datasets.py --dataset ocelot            # optional; not a cancer-classification dataset
python scripts/download_datasets.py --dataset multi_oscc --allow-large  # large archive: check disk space first
python scripts/prepare_datasets.py inspect data/raw/oral_cavity   # summarise folder/annotation layout
# edit data.root / label_map / csv columns in configs/{oral,laryngeal,oscc}.yaml, set data.dataset_version, then:
python scripts/prepare_datasets.py build --config configs/oral.yaml
python scripts/make_splits.py --config configs/oral.yaml      # patient-level splits -> data/splits/<dataset>/{train,val,test}.csv
python scripts/check_data_leakage.py --check-hashes           # exits 1 on any patient/file overlap
```
Patient IDs: set `data.patient_id_regex` (file names) or the CSV `patient_column`. Without IDs the split is image-level and **leakage cannot be excluded** (a warning is printed; `--strict` makes the checker fail). The laryngeal collection has only 33 source patients and is distributed in three fold folders; do not assume fold folders are patient IDs. Inspect the original release and use its documented cross-validation grouping where possible before reporting test metrics.

## Training
```bash
python scripts/train_all.py --config configs/base.yaml --full          # all pipelines whose data exist; --full = fit ensemble + evaluate
python scripts/train_model.py --model convnext --dataset multi_oscc --config configs/oscc.yaml
python scripts/train_model.py --model swin --dataset multi_oscc --config configs/oscc.yaml --multitask
python scripts/train_model.py --model convnext --dataset domain --config configs/base.yaml   # optional domain classifier
```
Mixed precision (CUDA), early stopping, cosine/plateau scheduler, gradient clipping + accumulation, best/last checkpoints, CPU fallback. Class weights come from the **training split only**. Each run saves `run_metadata.json` (Python/PyTorch/CUDA versions, git commit, config, seed, dataset version, manifest hash).

## Evaluation
```bash
python scripts/fit_ensemble.py --pipeline oral        # temperatures, validation scores, gating, stacking (validation data only)
python scripts/evaluate.py --pipeline oral
```
Outputs: `results/metrics/` (val + test comparison CSVs, per-class CSVs, `*_best_validated.json`), `results/confusion_matrices/`, `results/roc_curves/` (ROC + PR), `results/calibration/`.
Metrics: accuracy, balanced accuracy, precision, recall, sensitivity, specificity, F1, ROC-AUC, PR-AUC, MCC, Brier, ECE, inference time. Binary tasks report positive-class (index 1) values; multi-class report macro averages over classes present.
The **best validated model** is chosen from the *validation* table only (`ensemble.selection_metric`). Ensembles are fitted on the validation split, so their validation scores are optimistic - confirm on the untouched test table.

## Inference
```bash
python scripts/infer.py --image path/to/image.jpg --domain oral     # oral | laryngeal | histopathology | auto
```
Returns `domain, prediction, confidence, uncertain, models, model_weights, model_agreement, explanation_path, display_text, disclaimer`.
Output wording is deliberately cautious ("Model prediction: cancer-associated class. Requires evaluation by a qualified clinician/pathologist."). Below `inference.uncertainty_threshold` (default 0.70): **UNCERTAIN / REFER FOR EXPERT REVIEW**.
`--domain auto` needs a trained domain classifier; otherwise the domain is reported as `unknown` (never guessed). A domain classifier trained on dataset origin may learn acquisition artefacts - treat it with caution.

## Streamlit demo

Run commands from the project root. On Windows PowerShell, the `py` launcher is often more reliable than `python` when PATH aliases are misconfigured:

```powershell
# Create an isolated environment
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

If `py` is not recognized, install Python 3.10 or 3.11 from python.org and enable the Python Launcher during setup. If `python` fails with “The system cannot find the path specified,” check `py --version` and `py -0p` rather than repeatedly invoking the broken alias. On macOS/Linux, create a virtual environment with `python3 -m venv .venv`, install requirements using `.venv/bin/python -m pip install -r requirements.txt`, and launch with `.venv/bin/python -m streamlit run app/app.py`.

The refreshed dashboard includes a dark navigation rail, research status indicators based on files actually present, a guided image-analysis workspace, ensemble contribution charts, per-model outputs, image-quality details, supported explainability views, dataset/evaluation panels and explicit warnings about missing checkpoints or metrics. It does not fabricate predictions or performance figures.

## Model architecture & ensemble strategy
1. Each backbone → pooled embedding → linear head (multi-task: one head per task with labels, shared encoder).
2. **Calibration**: one temperature per model, LBFGS on validation NLL.
3. **Validation scoring** → static weights `softmax(−NLL/τ)` (training accuracy is never used).
4. **Gating network** (`src/ensemble/gating.py`): MLP on image-derived features (default: calibrated member probabilities, entropies and disagreement; optional: backbone embedding) → `softmax` weights per image. Trained on validation outputs by minimising the NLL of `Σ wᵢ pᵢ` with a KL-to-uniform regulariser; early-stopped on a group-aware internal hold-out.
5. **Fusion** `p = Σ wᵢ · calibrated_pᵢ` (sums to 1); optional **stacking** (logistic regression on log-probabilities).

```mermaid
flowchart LR
  I[image] --> M1[EfficientNet] & M2[ConvNeXt] & M3[Swin] & M4[ViT] & M5[BEiT]
  M1 & M2 & M3 & M4 & M5 --> C[temperature scaling]
  C --> GF[gating features] --> GN[gating MLP + softmax] --> W[weights wᵢ]
  C --> S[Σ wᵢ·pᵢ]
  W --> S --> OUT[final probability]
```

## Explainability
Grad-CAM for CNN backbones (and Swin's last-stage token map); attention rollout for ViT/BEiT. Each explanation saves original / heatmap / overlay to `results/gradcam/`. Heatmaps are visual hints, **not** causal explanations and may highlight irrelevant regions.

## Limitations
- No pretrained clinical weights, no reported accuracy; all performance must be measured by you after training.
- Dataset adapters are configuration-driven; verify them against your exact dataset release.
- Small datasets, single-centre data and dataset-specific artefacts can inflate apparent performance; external validation is needed.
- Image-level splits (when patient IDs are absent) can leak patient information.
- Quality thresholds are heuristics; temperature scaling can still be miscalibrated under distribution shift.
- Swin/ViT/BEiT at non-224 sizes rely on timm position-embedding interpolation.

## Ethical considerations
Medical images are sensitive: respect dataset licences, consent and privacy rules; never commit patient data (`.gitignore` excludes `data/` and `checkpoints/`). The system must not be used for clinical decisions, screening or patient communication. Report subgroup performance and failure modes honestly.

## Reproducibility
Seeds set for Python/NumPy/PyTorch (`seed`, `deterministic` in config); per-run `run_metadata.json`; ensemble artefacts record the seed and fitted split (`val`).

## Repository layout
`configs/` YAML · `src/{data,models,training,ensemble,explainability,evaluation,inference,utils}` · `scripts/` CLIs · `app/app.py` UI · `tests/` pytest · `data/`, `checkpoints/`, `results/` (git-ignored contents).

## Citation
If you use this code, please cite this repository and the original dataset papers/DOIs linked above (follow each dataset's own citation requirements).
```bibtex
@misc{throatguard_ai,
  title  = {ThroatGuard AI: Adaptive Multi-Model Deep Learning Framework for Throat, Laryngeal and Oral Cancer Detection, Classification and Explainability},
  note   = {Research prototype, not a medical device},
  year   = {2026}
}
```

## Streamlit research dashboard

`app/app.py` is the entry point; the UI lives in `app/tg_ui/` and is kept separate from the ML code in `src/`.

| Page | What it does |
| --- | --- |
| **Home** | Landing page plus the image-analysis workspace (domain, upload, preview, threshold, explanation toggle, Analyze) |
| **Image Analysis** | Same workspace with the ensemble method selector; results include model comparison, explainability and image quality |
| **Model Lab** | Pipeline stages, the five backbones and domain pipelines, with statuses read from the repository and checkpoint folders |
| **Datasets & Evaluation** | Dataset status, measured metrics from `results/metrics`, the evaluation workflow, and buttons that run `fit_ensemble.py` / `evaluate.py` |
| **About** | Motivation, limitations, future work, privacy |

Run from the project root (Windows PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Open `http://localhost:8501`.

Behaviour you should know about:

- **No fabricated output.** Every prediction, weight, quality value and metric shown comes from the pipeline or from files in `results/`. Without trained weights the app shows a "Model checkpoints not installed" state listing the exact files required.
- **Status is computed, not assumed** (`src/utils/readiness.py`): code present, checkpoint file present, ensemble artifact present. Presence is checked on disk; compatibility is verified when the models are loaded.
- **Privacy.** Uploads are validated (type, size up to 50 MB, pixel count) and written to a temporary directory only for the duration of inference, then deleted. Explanation figures are redrawn from in-memory arrays. The app sets `gatherUsageStats = false`. The page loads the Inter font from Google Fonts when online and falls back to system fonts offline.
- **Per-request settings.** `ThroatGuardPipeline.predict` accepts `uncertainty_threshold` and `ensemble_method` overrides, so the shared cached pipeline is never mutated. The result now reports the ensemble method actually used.

Tests that do not need PyTorch: `python -m pytest tests/test_readiness.py`.

This is a research prototype, not a clinically validated diagnostic system.


## Laryngeal five-model experiment: individual + adaptive comparison

The laryngeal pipeline is configured to use all five registered backbones: EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16 and BEiT. After all five checkpoints exist, the validation-only ensemble fitting step calibrates each model and fits an input-dependent gating network (the **Adaptive Ensemble**). The evaluation step reports every individual model separately alongside Soft Voting, validation-weighted fusion, Adaptive Ensemble, and Stacking (when fitted).

### Train on an RTX 3050 (conservative starting settings)

The laryngeal config uses 224-pixel inputs, batch size 2, AMP, and gradient accumulation of 8 (effective batch size 16). If CUDA out-of-memory occurs, set `training.batch_size: 1` in `configs/laryngeal.yaml`; retain AMP. The 30 epochs are a maximum and early stopping may stop sooner.

Train the five models one at a time:

```powershell
python scripts/train_model.py --model efficientnet --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model convnext --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model swin --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model vit --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model beit --dataset laryngeal --config configs/laryngeal.yaml
```

Or run the complete sequence, then fit and evaluate automatically:

```powershell
python scripts/train_all.py --config configs/ensemble.yaml --only laryngeal --full
```

The complete laryngeal ensemble refuses to fit if any of the five checkpoints is missing. This prevents a partial ensemble from being mistaken for the five-model experiment.

### Outputs

- `results/metrics/laryngeal_val_model_comparison.csv` — validation comparison.
- `results/metrics/laryngeal_test_model_comparison.csv` — held-out test comparison.
- `results/comparison/laryngeal_individual_vs_ensemble_test.csv` — compact comparison export.
- `results/comparison/laryngeal_test_metrics_comparison.png` — Accuracy, Balanced Accuracy and F1 comparison chart.
- `results/confusion_matrices/` and `results/metrics/*_per_class.csv` — per-model and per-ensemble diagnostics.

The **Adaptive Ensemble** row is the learned gating network and uses input-dependent weights. Soft Voting and Weighted Ensemble are baselines, not adaptive methods. Use the untouched test split for final reporting; do not tune the gate or hyperparameters against test results. The dataset's supplied folds should not be described as patient-independent unless patient-level separation is verified from source metadata.


## Five-model experiments on all three classification datasets

The project is configured to run **five individual backbones per dataset** (EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16, BEiT), followed by a separate validation-fitted ensemble and a held-out test comparison for each dataset. The three datasets are deliberately kept as separate experiments because their image domains and label taxonomies differ. Do not concatenate their labels into one classifier.

### Dataset locations

Place the downloaded data under these paths (or edit the matching `data.root` in each YAML):

- Laryngeal: `data/raw/laryngeal-dataset` (`configs/laryngeal.yaml`)
- Annotated Oral Cavity: `data/raw/oral_cavity` (`configs/oral.yaml`)
- Multi-OSCC: `data/raw/OSCC-PathologyImageDataset` (`configs/oscc.yaml`)

### Inspect and configure before building manifests

Run these commands from the repository root after extracting each authorized dataset:

```powershell
python scripts/prepare_datasets.py inspect data/raw/oral_cavity
python scripts/prepare_datasets.py inspect data/raw/OSCC-PathologyImageDataset
```

For Oral Cavity, confirm whether the release is arranged in class folders or has an annotation table. The supplied `configs/oral.yaml` expects class folders whose names map explicitly to `healthy`, `benign`, `OPMD`, and `cancer`. Edit `label_map`, `exclude_dirs`, and/or the adapter if the actual release differs. Unknown folders intentionally raise an error rather than being guessed.

For Multi-OSCC, inspect the actual annotation CSV filename and column headers. Edit `configs/oscc.yaml` fields `csv.file`, `csv.path_column`, `csv.patient_column`, and `csv.label_column` to match the downloaded release. The default primary target `TD` is only a proposed task mapping and must be verified against the annotation documentation. Do not assume every task has a compatible label or that missing labels mean negative. If using the multi-task option, verify all configured task columns and their allowed values first.

Set a verified patient ID source for each dataset. If the release does not provide patient IDs or a documented patient grouping, the split utility may fall back to image-level splitting; do not describe that as patient-independent and do not claim leakage-free generalization.

Build manifests and splits separately:

```powershell
python scripts/prepare_datasets.py build --config configs/laryngeal.yaml
python scripts/make_splits.py --config configs/laryngeal.yaml
python scripts/prepare_datasets.py build --config configs/oral.yaml
python scripts/make_splits.py --config configs/oral.yaml
python scripts/prepare_datasets.py build --config configs/oscc.yaml
python scripts/make_splits.py --config configs/oscc.yaml
```

Review the generated manifests and split summaries before training. For the laryngeal dataset, preserve the source's documented folds/patient grouping where available; do not infer patient IDs from fold names.

### Train and evaluate all five models on every available dataset

The RTX 3050-oriented defaults use 224-pixel inputs, mixed precision, and conservative batch sizes (oral/laryngeal 2 with accumulation 8; OSCC 1 with accumulation 16). They are starting points; lower batch size if CUDA runs out of memory. Run sequentially, not concurrently:

```powershell
python scripts/train_all.py --config configs/base.yaml --only oral laryngeal histopathology --full
```

Pipelines whose configured dataset root is absent are skipped. A pipeline whose model training fails is marked incomplete and its ensemble/evaluation is skipped; it will not silently report a partial five-model ensemble. Successful outputs are stored per dataset under `checkpoints/<dataset>/` and `results/`. For each dataset, inspect `results/comparison/<dataset>_individual_vs_ensemble_test.csv` and the matching comparison chart. Test results are for final reporting only; fit calibration, gating, weights, and other choices on validation data.

**Important:** OCELOT is not one of these three classification experiments. It is a cell/tissue detection/segmentation dataset and is intentionally not fed into the cancer-classification training pipeline.
