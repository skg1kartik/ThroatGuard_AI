# ThroatGuard AI — Five Individual Models + Adaptive Ensemble Update

## What changed

1. The laryngeal pipeline now configures all five backbones: EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny, ViT-B/16 and BEiT.
2. The laryngeal configuration uses conservative RTX 3050 starting settings: 224px inputs, batch size 2, AMP, gradient accumulation 8, 30 maximum epochs, early stopping patience 7, and 2 data workers.
3. Ensemble fitting now checks for all five trained checkpoints when `require_all_models` is enabled. It fails with a clear missing-checkpoint message rather than silently creating a partial five-model experiment.
4. Evaluation reports each model separately, plus Soft Voting, Weighted Ensemble, Adaptive Ensemble (input-dependent gating), and Stacking if enabled in the fitted artifact.
5. Evaluation exports comparison CSVs and an Accuracy / Balanced Accuracy / F1 comparison chart under `results/comparison/`.
6. The Streamlit per-image comparison labels the gating method as Adaptive Ensemble and presents individual model predictions beside the fused result.
7. README contains the exact commands for training all five and running the full fit/evaluate sequence.

## Commands

Train individually:

```powershell
python scripts/train_model.py --model efficientnet --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model convnext --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model swin --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model vit --dataset laryngeal --config configs/laryngeal.yaml
python scripts/train_model.py --model beit --dataset laryngeal --config configs/laryngeal.yaml
```

Or run all configured laryngeal models, fit the ensemble and evaluate:

```powershell
python scripts/train_all.py --config configs/ensemble.yaml --only laryngeal --full
```

## Outputs after successful training

- `results/metrics/laryngeal_val_model_comparison.csv`
- `results/metrics/laryngeal_test_model_comparison.csv`
- `results/comparison/laryngeal_individual_vs_ensemble_test.csv`
- `results/comparison/laryngeal_individual_vs_ensemble_validation.csv`
- `results/comparison/laryngeal_test_metrics_comparison.png`
- Individual per-class metrics and confusion matrices for all models and ensemble variants.

## Validation performed in this environment

- Python compile check passed for scripts, source modules and app modules.
- Configuration load check confirmed all five models and RTX 3050 training settings.
- Focused tests: 37 passed.
- No deep-learning models were trained in this environment. The local environment previously lacked `timm` and could not access package downloads; model checkpoints and measured accuracy results are therefore not included.

## Research integrity note

The adaptive gate is fitted using validation predictions only. Final model comparison must use the held-out test split. The dataset's supplied folds should not be described as patient-independent unless patient-level separation is verified from source metadata. This is a research prototype, not a clinical diagnostic device.
