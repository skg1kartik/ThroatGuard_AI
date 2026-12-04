# Methodology (protocol draft)

## Research question
Can an input-dependent ensemble of EfficientNetV2-S, ConvNeXt-Tiny, Swin Transformer-Tiny, ViT-B/16, and BEiT improve classification performance and calibration relative to each individual model and a fixed-probability ensemble on a clearly defined, dataset-specific task?

## Task boundaries
Do not merge laryngeal tissue classes, oral-cavity categories, and histopathology labels into one classification task. Each dataset/domain requires its own task definition, labels, split protocol, and evaluation. OCELOT is a detection/segmentation resource and is not treated as a cancer classification dataset.

## Models and ensembles
Train each supported architecture with the same training/validation/test manifest and documented preprocessing for a given task. Compare individual models, a fixed mean of predicted probabilities, and an input-dependent gating model. The gating model receives validation-derived model probabilities (or a separately specified embedding) and must be fitted without access to test labels. Any temperature-scaling calibration parameters must be fitted on validation data only.

## Data leakage controls
Prefer patient-level separation. Never split patches from the same patient across partitions. Store patient identifiers, dataset version, manifest hash, split manifests, random seed, and software versions. If patient identities cannot be recovered, explicitly mark the experiment as image-level and do not claim patient-independent generalization. Preserve and follow official folds when documented.

## Reporting
Report the metrics implemented by the evaluation pipeline, class-wise results, confidence intervals or repeated-seed variation when feasible, failure cases, calibration, and compute requirements. Report all completed runs, including negative or inconclusive results. Do not select the final method using test performance.

## Clinical scope
This is a research prototype, not a diagnostic device. No clinical performance or clinical utility claim is permitted without appropriate independent validation, governance, and expert review.
