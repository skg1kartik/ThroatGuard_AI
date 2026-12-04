"""Dataset preparation helper (no scraping / auto-download).

  python scripts/prepare_datasets.py info                       # where to obtain each dataset (terms apply)
  python scripts/prepare_datasets.py inspect <root>             # summarise a downloaded dataset's layout
  python scripts/prepare_datasets.py build --config configs/oral.yaml   # build manifest from the adapter
"""
import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

INFO = """\
Dataset sources and access requirements (verify current terms before use).

A  Laryngeal dataset (Le, He, HBv, IPCL) https://github.com/Hafizrna/laryngeal-dataset
   Public Zenodo record/API: https://zenodo.org/records/1003200
B  Annotated Oral Cavity Images https://zenodo.org/records/10664056
   May require access approval; downloader will not bypass restrictions.
C  Multi-OSCC https://github.com/guanjinquan/OSCC-PathologyImageDataset
   Zenodo record: https://zenodo.org/records/16842637 (large; check disk space)
D  OCELOT (optional cell/tissue module) https://zenodo.org/records/8417503

Use `python scripts/download_datasets.py --dataset laryngeal` for public Zenodo downloads.
Use `--allow-large` only after checking available disk space. Add `--extract` to extract
archives safely. The script records download metadata and verifies checksums when supplied.
After download: `python scripts/prepare_datasets.py inspect <root>`, edit configs/*.yaml,
then build the manifest and splits. Do not assume image-level splits are patient-independent.
"""


def inspect(root: Path):
    if not root.exists():
        raise SystemExit(f"{root} does not exist")
    exts, dirs, tables = Counter(), Counter(), []
    for p in root.rglob("*"):
        if p.is_file():
            exts[p.suffix.lower()] += 1
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
                dirs[str(p.parent.relative_to(root))] += 1
            if p.suffix.lower() in {".csv", ".json", ".xlsx", ".txt"} and len(tables) < 15:
                tables.append(p)
    print("File extensions:", dict(exts.most_common(10)))
    print("\nImage folders (images per folder, top 25):")
    for d, n in dirs.most_common(25):
        print(f"  {n:6d}  {d}")
    print("\nAnnotation-like files:")
    for t in tables:
        print(" ", t.relative_to(root))
        if t.suffix == ".csv":
            print("     header:", t.open(encoding="utf-8", errors="ignore").readline().strip()[:200])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("inspect").add_argument("root")
    b = sub.add_parser("build")
    b.add_argument("--config", required=True)
    a = ap.parse_args()
    if a.cmd == "info":
        print(INFO)
    elif a.cmd == "inspect":
        inspect(Path(a.root))
    else:
        from src.data.datasets import build_and_save_manifest, default_manifest_path
        from src.utils.config import load_config
        cfg = load_config(a.config)
        df = build_and_save_manifest(cfg["data"], cfg["preprocessing"].get("drop_corrupted", True))
        print(f"Manifest: {default_manifest_path(cfg['data'])}  ({len(df)} images)")
        print(df.drop(columns="path").describe(include="all").T.head(15))
