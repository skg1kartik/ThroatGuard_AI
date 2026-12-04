# Limitations and intended use

- This repository is a research prototype and is not validated for diagnosis, screening, treatment decisions, or patient communication.
- The laryngeal dataset is small (reported 33 patients / 1,320 patches); patch-level splitting can cause severe leakage and overoptimistic metrics.
- Dataset domains and tasks differ. Metrics across laryngeal, oral-cavity, and histopathology datasets are not directly comparable unless the task and evaluation design justify it.
- Access restrictions, licensing, dataset release changes, incomplete patient identifiers, and annotation schemas can limit reproducibility.
- Pretrained model weights and architectures may have different resource needs; full training may require a compatible GPU and substantial storage.
- Explainability heatmaps do not prove model correctness or clinical reasoning.
- Independent external validation, expert review, and appropriate ethical/regulatory review are needed before any clinical use could be considered.
