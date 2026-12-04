# Experimental protocol

1. Pin environment versions and record hardware, OS, CUDA availability, and random seeds.
2. Verify dataset terms and record provenance/checksums.
3. Inspect archive structure; build and manually validate the manifest and class mapping.
4. Deduplicate exact/near-identical images where feasible and enforce patient-level separation. Respect official splits when appropriate.
5. Freeze train/validation/test manifests before model comparison. Test data must not be used for hyperparameter, threshold, calibration, or gate selection.
6. Train all five architectures with comparable data splits, documented augmentation, optimizer settings, and stopping rules. Record failures and resource limits.
7. Fit temperature scaling and ensemble/gating parameters on validation predictions only.
8. Compare individual models, fixed probability averaging, and adaptive gating on the untouched test split.
9. Save predictions, confusion matrices, per-class metrics, calibration plots, run metadata, and exact configurations.
10. Repeat seeds or compute uncertainty intervals when feasible; discuss small sample sizes and external-validity limitations.
