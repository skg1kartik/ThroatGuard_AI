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

labels = None
for name in names:
    print(f"\n--- {name} ---")
    out = collect_outputs(
        models[name], bundle.loaders["val"], device,
        bundle.primary_task, want_features=False
    )
    logits = np.asarray(out["logits"])
    labels = np.asarray(out["labels"])

    print("Logits shape:", logits.shape)
    print("Logits all finite:", np.isfinite(logits).all())
    print("NaN count:", np.isnan(logits).sum())
    print("Inf count:", np.isinf(logits).sum())

    if not np.isfinite(logits).all():
        print("First bad positions:", np.argwhere(~np.isfinite(logits))[:10])
        continue

    temp = fit_temperature(logits, labels, split="val")
    probs = softmax_np(logits, temp)
    print("Temperature:", temp)
    print("Probabilities all finite:", np.isfinite(probs).all())
    print("Probability NaN count:", np.isnan(probs).sum())

print("\nDiagnostic finished. No model files were modified.")
