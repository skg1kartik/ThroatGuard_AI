"""End-to-end inference: quality check -> domain -> specialist ensemble -> calibrated fusion -> uncertainty -> explanation.

RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE. Outputs are experimental model predictions only.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from ..data.domain import DOMAINS, DomainClassifier
from ..data.preprocessing import build_eval_transform, check_image_quality, is_corrupted
from ..ensemble.calibration import softmax_np
from ..ensemble.ensemble import gated_fusion, stacking_predict, weighted_fusion
from ..ensemble.gating import GatingNetwork
from ..explainability.visualize import explain, save_explanation_figure
from ..models.model_factory import load_checkpoint_model
from ..utils.config import get_device, load_config

DISCLAIMER = ("This system is a research/educational prototype and is NOT a medical diagnostic device. Results must not be "
              "used as a substitute for evaluation by qualified healthcare professionals.")
UNCERTAIN_LABEL = "UNCERTAIN / REFER FOR EXPERT REVIEW"


class CheckpointNotFoundError(FileNotFoundError):
    pass


@dataclass
class DomainBundle:
    domain: str
    class_names: List[str]
    models: "OrderedDict[str, torch.nn.Module]"
    temperatures: Dict[str, float]
    static_weights: Dict[str, float]
    preprocessing: Dict[str, Any]
    gating: Optional[GatingNetwork] = None
    feature_mode: str = "probs"
    embedding_model: Optional[str] = None
    stacking: Optional[Dict[str, np.ndarray]] = None


class ThroatGuardPipeline:
    def __init__(self, cfg: Dict[str, Any], device: Optional[str] = None):
        self.cfg = cfg
        self.inf = cfg.get("inference", {})
        self.device = get_device(device or cfg.get("device", "auto"))
        self.bundles: Dict[str, DomainBundle] = {}
        dc = self.inf.get("domain_classifier", {})
        self.domain_clf = DomainClassifier(dc.get("mode", "manual"), dc.get("checkpoint"), dc.get("threshold", 0.8), str(self.device))

    @classmethod
    def from_config(cls, path: str = "configs/ensemble.yaml", device: Optional[str] = None) -> "ThroatGuardPipeline":
        return cls(load_config(path), device)

    # ------------------------------------------------------------------ loading
    def register_bundle(self, bundle: DomainBundle) -> None:
        self.bundles[bundle.domain] = bundle

    def load_domain(self, domain: str) -> DomainBundle:
        if domain in self.bundles:
            return self.bundles[domain]
        pl = self.cfg.get("pipelines", {}).get(domain)
        if pl is None:
            raise KeyError(f"No pipeline configured for domain '{domain}'")
        ds = pl.get("dataset") or load_config(pl["config"])["data"]["dataset"]
        root = Path(self.cfg.get("paths", {}).get("checkpoints", "checkpoints")) / ds
        art_path = root / "ensemble.pt"
        if not art_path.exists():
            raise CheckpointNotFoundError(
                f"No trained ensemble for domain '{domain}' at {art_path}. Train models and run scripts/fit_ensemble.py first "
                f"(no pretrained clinical weights are shipped with this repository).")
        art = torch.load(art_path, map_location="cpu", weights_only=False)
        models = OrderedDict()
        spec = None
        for n in art["model_names"]:
            m, meta = load_checkpoint_model(root / n / "best.pt", self.device)
            models[n], spec = m, spec or meta["preprocessing"]
        gating = None
        if "gating" in art:
            g = art["gating"]
            gating = GatingNetwork(g["in_dim"], g["n_models"], g["hidden"])
            gating.load_state_dict(g["state"])
            gating.eval()
        b = DomainBundle(domain, art["class_names"], models, art["temperatures"], art["static_weights"], spec, gating,
                         art["feature_mode"], art.get("embedding_model"), art.get("stacking"))
        self.bundles[domain] = b
        return b

    # ------------------------------------------------------------------ inference
    def _display_text(self, label: str, uncertain: bool) -> str:
        if uncertain:
            return "Model confidence is insufficient for reliable classification. Requires evaluation by a qualified clinician/pathologist."
        cancer_like = {c.lower() for c in self.inf.get("cancer_associated_classes", [])}
        txt = "Model prediction: cancer-associated class" if label.lower() in cancer_like else f"Model prediction: {label}"
        return f"{txt}. Requires evaluation by a qualified clinician/pathologist."

    @torch.no_grad()
    def _run(self, b: DomainBundle, x: torch.Tensor, method: Optional[str] = None):
        names = list(b.models)
        logits, emb = {}, None
        for n, m in b.models.items():
            lg, f = m.forward_with_features(x)
            logits[n] = lg[0].float().cpu().numpy()
            if n == b.embedding_model:
                emb = f.float().cpu().numpy()
        cal = np.stack([softmax_np(logits[n][None], b.temperatures[n])[0] for n in names])[None]   # (1, M, C)
        method = method or self.inf.get("ensemble_method", "gating")
        if method == "gating" and b.gating is not None:
            fused, w = gated_fusion(b.gating, cal, emb, b.feature_mode)
            weights, used = w[0], "gating"
        elif method == "stacking" and b.stacking is not None:
            fused, weights = stacking_predict(b.stacking, cal), np.array([b.static_weights[n] for n in names])
            used = "stacking"
        else:
            weights = np.array([b.static_weights[n] for n in names])
            fused = weighted_fusion(cal, weights)
            used = "weighted"          # also the fallback when the requested method is not fitted
        return names, cal[0], fused[0], weights, used

    def predict(self, image_path: str, domain: Optional[str] = None, explain_result: Optional[bool] = None,
                output_dir: Optional[str] = None, uncertainty_threshold: Optional[float] = None,
                ensemble_method: Optional[str] = None, return_arrays: bool = False) -> Dict[str, Any]:
        """Run inference. The optional keyword arguments override the config for this call only, so a shared
        (cached) pipeline is never mutated. `return_arrays=True` adds a private `_explanation` entry holding the
        raw RGB array and heatmap (numpy) so a UI can draw its own views; it is not JSON-serialisable."""
        image_path = str(image_path)
        bad, err = is_corrupted(image_path)
        if bad:
            raise ValueError(f"Corrupted or unreadable image: {err}")
        img = Image.open(image_path).convert("RGB")
        q = self.cfg.get("preprocessing", {}).get("quality", {})
        quality = check_image_quality(img, **q).to_dict()
        result: Dict[str, Any] = {"quality": quality, "disclaimer": DISCLAIMER, "image": image_path}

        domain_conf = None
        if domain in (None, "auto"):
            domain, domain_conf = self.domain_clf.predict(img)
            if domain == "unknown":
                result.update({"domain": "unknown", "domain_confidence": domain_conf, "prediction": "UNKNOWN DOMAIN - select domain manually",
                               "confidence": 0.0, "uncertain": True, "models": {}, "model_weights": {}, "explanation_path": None,
                               "display_text": "Image domain could not be determined reliably. " + self.domain_clf.reason})
                return result
        if domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}")
        b = self.load_domain(domain)
        x = build_eval_transform(b.preprocessing)(img).unsqueeze(0).to(self.device)
        names, cal, fused, weights, method_used = self._run(b, x, ensemble_method)
        k = int(fused.argmax())
        conf = float(fused[k])
        thr = float(self.inf.get("uncertainty_threshold", 0.70) if uncertainty_threshold is None else uncertainty_threshold)
        uncertain = conf < thr
        label = b.class_names[k]
        agree = float(np.mean([int(cal[i].argmax()) == k for i in range(len(names))]))
        result.update({
            "domain": domain, "domain_confidence": domain_conf,
            "prediction": UNCERTAIN_LABEL if uncertain else label,
            "top_class": label, "confidence": conf, "uncertain": uncertain,
            "class_probabilities": {c: float(p) for c, p in zip(b.class_names, fused)},
            "models": {n: float(cal[i][k]) for i, n in enumerate(names)},
            "model_predictions": {n: {"class": b.class_names[int(cal[i].argmax())], "confidence": float(cal[i].max())} for i, n in enumerate(names)},
            "model_weights": {n: float(w) for n, w in zip(names, weights)},
            "model_agreement": agree, "uncertainty_threshold": thr, "ensemble_method": method_used,
            "display_text": self._display_text(label, uncertain), "explanation_path": None, "explanation_method": None,
        })
        if self.inf.get("explain", True) if explain_result is None else explain_result:
            em = self.inf.get("explain_model") or names[int(np.argmax(weights))]
            em = em if em in b.models else names[0]
            cam, _, method = explain(b.models[em], x, k)
            size = int(b.preprocessing["image_size"])
            rgb = np.asarray(img.resize((size, size)))
            out_dir = Path(output_dir or Path(self.inf.get("results_dir", "results")) / "gradcam")
            result["explanation_path"] = save_explanation_figure(rgb, cam, out_dir / f"{Path(image_path).stem}_{domain}_{em}.png", f"{em} {method}")
            result["explanation_method"], result["explanation_model"] = method, em
            if return_arrays:
                result["_explanation"] = {"rgb": rgb, "cam": cam}
        return result
