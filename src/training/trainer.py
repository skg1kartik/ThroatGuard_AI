"""Training loop: AMP, grad accumulation/clipping, scheduler, early stopping, checkpointing."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

from ..models.model_factory import save_checkpoint


class Trainer:
    def __init__(self, model: nn.Module, loss_fn: nn.Module, device: torch.device, tcfg: Dict[str, Any],
                 out_dir: str | Path, model_name: str, task_classes: Dict[str, List[str]], primary_task: str,
                 preprocessing: Dict[str, Any], multitask: bool = False, extra_meta: Optional[Dict[str, Any]] = None,
                 verbose: bool = True):
        self.model, self.loss_fn, self.device = model.to(device), loss_fn.to(device), device
        self.cfg, self.out_dir = tcfg, Path(out_dir)
        self.model_name, self.task_classes, self.primary = model_name, task_classes, primary_task
        self.pre, self.multitask, self.extra, self.verbose = preprocessing, multitask, extra_meta or {}, verbose
        self.use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("learning_rate", 1e-4)),
                                     weight_decay=float(tcfg.get("weight_decay", 1e-4)))
        self.epochs = int(tcfg.get("epochs", 30))
        self.sched_name = tcfg.get("scheduler", "cosine")
        warm = int(tcfg.get("warmup_epochs", 1))
        if self.sched_name == "cosine":
            f = lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, self.epochs - warm)))
            self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, f)
        elif self.sched_name == "plateau":
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, factor=0.5, patience=2)
        else:
            self.sched = None
        self.monitor = tcfg.get("monitor", "val_loss")
        self.accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
        self.clip = float(tcfg.get("grad_clip", 1.0))

    # ------------------------------------------------------------------ steps
    def _forward_loss(self, x: torch.Tensor, targets: Dict[str, torch.Tensor]):
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
            if self.multitask:
                outs = self.model.forward_all(x)
                loss, _ = self.loss_fn(outs, targets)
                logits = outs[self.primary]
            else:
                logits = self.model(x)
                t = targets[self.primary]
                m = t >= 0
                loss = self.loss_fn(logits[m], t[m]) if m.any() else logits.sum() * 0.0
        return loss, logits

    def _to_dev(self, targets):
        return {k: v.to(self.device) for k, v in targets.items()}

    def train_epoch(self, loader) -> float:
        self.model.train()
        total, n = 0.0, 0
        self.opt.zero_grad(set_to_none=True)
        for i, (x, tg) in enumerate(loader):
            x, tg = x.to(self.device), self._to_dev(tg)
            loss, _ = self._forward_loss(x, tg)
            self.scaler.scale(loss / self.accum).backward()
            if (i + 1) % self.accum == 0 or (i + 1) == len(loader):
                if self.clip > 0:
                    self.scaler.unscale_(self.opt)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
            total += float(loss.detach()) * x.size(0)
            n += x.size(0)
        return total / max(n, 1)

    @torch.no_grad()
    def validate(self, loader) -> Dict[str, float]:
        self.model.eval()
        total, n, ys, ps = 0.0, 0, [], []
        for x, tg in loader:
            x, tg = x.to(self.device), self._to_dev(tg)
            loss, logits = self._forward_loss(x, tg)
            total += float(loss) * x.size(0)
            n += x.size(0)
            t = tg[self.primary]
            m = t >= 0
            ys.append(t[m].cpu().numpy())
            ps.append(logits[m].argmax(1).cpu().numpy())
        y, p = np.concatenate(ys), np.concatenate(ps)
        return {"val_loss": total / max(n, 1), "val_accuracy": float((y == p).mean()) if len(y) else float("nan"),
                "val_balanced_accuracy": float(balanced_accuracy_score(y, p)) if len(y) else float("nan")}

    # ------------------------------------------------------------------ fit
    def fit(self, train_loader, val_loader) -> pd.DataFrame:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        minimise = self.monitor.endswith("loss")
        best, bad, patience = (math.inf if minimise else -math.inf), 0, int(self.cfg.get("early_stopping_patience", 7))
        delta, hist = float(self.cfg.get("min_delta", 0.0)), []
        for ep in range(1, self.epochs + 1):
            t0 = time.time()
            tl = self.train_epoch(train_loader)
            vm = self.validate(val_loader)
            lr = self.opt.param_groups[0]["lr"]
            if self.sched is not None:
                self.sched.step(vm["val_loss"]) if self.sched_name == "plateau" else self.sched.step()
            row = {"epoch": ep, "train_loss": tl, **vm, "lr": lr, "seconds": time.time() - t0}
            hist.append(row)
            if self.verbose:
                print(f"[{self.model_name}] ep {ep:03d} train_loss {tl:.4f} val_loss {vm['val_loss']:.4f} "
                      f"val_bal_acc {vm['val_balanced_accuracy']:.4f}")
            score = vm[self.monitor]
            improved = (score < best - delta) if minimise else (score > best + delta)
            if improved:
                best, bad = score, 0
                self._save(self.out_dir / "best.pt", ep, vm)
            else:
                bad += 1
            self._save(self.out_dir / "last.pt", ep, vm)
            if bad >= patience:
                if self.verbose:
                    print(f"[{self.model_name}] early stopping at epoch {ep}")
                break
        df = pd.DataFrame(hist)
        df.to_csv(self.out_dir / "history.csv", index=False)
        return df

    def _save(self, path, epoch, metrics):
        save_checkpoint(path, self.model, self.model_name, self.task_classes[self.primary], self.pre,
                        extra={"epoch": epoch, "val_metrics": metrics, **self.extra},
                        task_classes=self.task_classes if self.multitask else None, primary_task=self.primary)
