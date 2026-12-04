"""Fail (exit 1) if any patient (or file) appears in more than one split.

Usage: python scripts/check_data_leakage.py [--splits-dir data/splits] [--check-hashes] [--strict]
Scans --splits-dir and its sub-directories for folders containing train.csv/val.csv/test.csv.
"""
import argparse
import hashlib
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import SPLIT_NAMES  # noqa: E402


def find_leakage(splits: dict, check_hashes: bool = False) -> dict:
    """splits: name -> DataFrame. Returns dict of problems (empty lists = clean)."""
    res = {"patient_overlap": {}, "path_overlap": {}, "hash_overlap": {}, "missing_patient_ids": {}}
    pid = {k: set(d["patient_id"].fillna("").astype(str).str.strip()) - {""} for k, d in splits.items() if "patient_id" in d}
    for k, d in splits.items():
        n_missing = int((d["patient_id"].fillna("").astype(str).str.strip() == "").sum()) if "patient_id" in d else len(d)
        if n_missing:
            res["missing_patient_ids"][k] = n_missing
    for a, b in combinations(splits, 2):
        if a in pid and b in pid and pid[a] & pid[b]:
            res["patient_overlap"][f"{a}&{b}"] = sorted(pid[a] & pid[b])
        pa, pb = set(splits[a]["path"]), set(splits[b]["path"])
        if pa & pb:
            res["path_overlap"][f"{a}&{b}"] = sorted(pa & pb)
    if check_hashes:
        hashes = {k: {hashlib.md5(Path(p).read_bytes()).hexdigest() for p in d["path"] if Path(p).exists()} for k, d in splits.items()}
        for a, b in combinations(splits, 2):
            if hashes[a] & hashes[b]:
                res["hash_overlap"][f"{a}&{b}"] = len(hashes[a] & hashes[b])
    return res


def has_failure(res: dict, strict: bool = False) -> bool:
    bad = bool(res["patient_overlap"] or res["path_overlap"] or res["hash_overlap"])
    return bad or (strict and bool(res["missing_patient_ids"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--check-hashes", action="store_true", help="also detect byte-identical images across splits")
    ap.add_argument("--strict", action="store_true", help="also fail when patient ids are missing (leakage unverifiable)")
    a = ap.parse_args()
    root = Path(a.splits_dir)
    dirs = [d for d in [root, *sorted(p for p in root.glob("*") if p.is_dir())] if all((d / f"{s}.csv").exists() for s in SPLIT_NAMES)]
    if not dirs:
        print(f"No split manifests found under {root}. Run scripts/make_splits.py first.")
        sys.exit(2)
    failed = False
    for d in dirs:
        splits = {s: pd.read_csv(d / f"{s}.csv", dtype=str, keep_default_na=False) for s in SPLIT_NAMES}
        res = find_leakage(splits, a.check_hashes)
        bad = has_failure(res, a.strict)
        failed |= bad
        print(f"[{'FAIL' if bad else 'OK'}] {d}  sizes={ {k: len(v) for k, v in splits.items()} }")
        for key in ("patient_overlap", "path_overlap", "hash_overlap"):
            for pair, v in res[key].items():
                print(f"   LEAK {key} {pair}: {v if not isinstance(v, list) else v[:10]}")
        if res["missing_patient_ids"]:
            print(f"   WARNING rows without patient id (image-level split, leakage unverifiable): {res['missing_patient_ids']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
