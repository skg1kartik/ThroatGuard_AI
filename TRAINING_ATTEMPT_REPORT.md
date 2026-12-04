# ThroatGuard AI — Dataset Integration & Training Attempt Report

## Dataset received and integrated
- Archive: `laryngeal-dataset-main.zip` (user supplied)
- Extracted under: `data/raw/laryngeal-dataset/`
- Dataset README describes 1,320 image patches (100×100 pixels) from 33 patients, organized into `FOLD 1`, `FOLD 2`, and `FOLD 3`, with four tissue classes.
- Detected and retained for modeling: **1,320 images**
- Excluded documentation-only images (`Name.png`, `Introduction.png`, `Terms.png`, `Table.png`) into `data/raw/laryngeal-dataset/docs_support/`.
- Manifest generated at `data/metadata/laryngeal_manifest.csv`.
- Config updated to exclude `docs_support`.
- Class balance in the image manifest: 330 images per class:
  - `Le`: 330
  - `He`: 330
  - `HBv`: 330
  - `IPCL`: 330

## Split setup and important caveat
Prepared a fold-based split:
- Train: `FOLD 1` — 440 images (110/class)
- Validation: `FOLD 2` — 440 images (110/class)
- Test: `FOLD 3` — 440 images (110/class)

The dataset README mentions 33 patients and three folds, but this repository copy does not provide explicit patient IDs for each patch. Therefore the project cannot independently verify patient-level separation from filenames alone. This is documented in `data/splits/laryngeal/split_info.json`. The leakage checker found no repeated file paths or byte-identical images across these splits, but it warned that patient-level leakage is unverifiable. Before making research-grade claims, confirm how the supplied folds were constructed or obtain patient metadata.

## Checks executed
- Dataset inspection: passed; 1,320 correctly labeled class images found.
- Image integrity: all 1,320 class images opened and verified successfully; no corrupt PNGs found. Most patches are 101×101 pixels (some are 98×101, 101×100, or 102×102), despite the README's approximate 100×100 description.
- Manifest generation: passed; 1,320 rows and four mapped classes.
- Fold-based split creation: passed; 440 images each in train/validation/test, balanced by class.
- Split leakage check with image hashes: no cross-split path or byte-identical-image overlap detected; patient IDs are missing.
- Focused tests: **37 passed** (`test_data.py`, `test_download_datasets.py`, `test_losses.py`, `test_splits_leakage.py`, `test_ensemble.py`, `test_readiness.py`).
- Full test suite: blocked at collection by `ModuleNotFoundError: No module named 'timm'` in model/inference-related tests.
- Actual training launch (`train_model.py`, ConvNeXt, one epoch, no pretrained weights): stopped before model creation with the same missing-`timm` error.

## Why model training has not run
- Current environment is CPU-only; CUDA is unavailable.
- The project uses `timm` for all five configured backbones (EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16, BEiT-Base). `timm` is missing.
- Package installation was attempted earlier but failed because package-index/network DNS was unavailable.
- No model checkpoints, measured accuracy, F1, AUC, calibration results, or ensemble results were produced. **No model training has been claimed.**

## Next steps in an environment with internet/package access
1. Create a Python environment supported by the project's dependencies (prefer Python 3.11 or 3.12 if Python 3.13 dependency wheels are an issue).
2. Install requirements, including `timm`; verify torchvision/PyTorch compatibility.
3. Confirm fold semantics and patient independence before finalizing the evaluation protocol.
4. Run a one-model smoke training run, then train all five backbones with documented seeds and settings.
5. Fit ensembles only from validation predictions and report final results once the held-out test evaluation has actually run.
6. Keep medical wording research-only; these results are not clinical validation or a diagnostic device.
