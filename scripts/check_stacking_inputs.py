import numpy as np
from src.utils.config import load_config, get_device
from src.data.loaders import build_data_bundle
from src.ensemble.fit import load_member_models
from src.evaluation.predict import collect_outputs
from src.ensemble.calibration import fit_temperature, softmax_np

cfg = load_config("configs/laryngeal.yaml")
device = get_device(cfg.get("device", "auto"))
names = ["efficientnet", "convnext", "swin", "vit", "beit"]

bundle = build_data_bundle(cfg, multitask=False, for_training=False)
models = load_member_models(cfg, names, device)

all_probs = []
labels_ref = None

for name in names:
    out = collect_outputs(
        models[name], bundle.loaders["val"], device,
        bundle.primary_task, want_features=False
    )
    logits = np.asarray(out["logits"])
    labels = np.asarray(out["labels"])

    if labels_ref is None:
        labels_ref = labels
    else:
        print(name, "labels match first model:", np.array_equal(labels_ref, labels))

    temp = fit_temperature(logits, labels, split="val")
    all_probs.append(softmax_np(logits, temp))

cal = np.stack(all_probs, axis=1)
X = np.log(np.clip(cal, 1e-6, 1)).reshape(len(cal), -1)

print("\n--- Combined stacking input ---")
print("Probability shape:", cal.shape)
print("Probability finite:", np.isfinite(cal).all())
print("Stacking X shape:", X.shape)
print("Stacking X finite:", np.isfinite(X).all())
print("Stacking X NaN count:", np.isnan(X).sum())
print("Label dtype:", labels_ref.dtype)
print("Labels finite:", np.isfinite(labels_ref).all())
print("Unique labels:", np.unique(labels_ref))
print("Label count:", len(labels_ref))
print("Expected class IDs:", list(range(len(bundle.class_names))))
print("Class names:", bundle.class_names)
