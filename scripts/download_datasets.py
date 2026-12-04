"""Download datasets from their official Zenodo records when public and accessible.

Examples:
  python scripts/download_datasets.py --dataset laryngeal
  python scripts/download_datasets.py --dataset ocelot
  python scripts/download_datasets.py --dataset oral_cavity  # reports access restrictions if present
  python scripts/download_datasets.py --dataset multi_oscc --allow-large

The script does not bypass restricted access. It downloads files only from Zenodo's
record API, verifies checksums when supplied, and leaves archives intact by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

RECORDS = {
    "laryngeal": {"record_id": "1003200", "dest": "data/raw/laryngeal-dataset", "max_bytes": 2_000_000_000},
    "oral_cavity": {"record_id": "10664056", "dest": "data/raw/oral_cavity", "max_bytes": 2_000_000_000},
    "multi_oscc": {"record_id": "16842637", "dest": "data/raw/multi_oscc", "max_bytes": 2_000_000_000},
    "ocelot": {"record_id": "8417503", "dest": "data/raw/ocelot", "max_bytes": 2_000_000_000},
}
USER_AGENT = "ThroatGuardAI-Research-DatasetDownloader/1.0 (academic reproducibility)"


def request(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_record(record_id: str) -> dict[str, Any]:
    url = f"https://zenodo.org/api/records/{record_id}"
    try:
        with request(url) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(f"Zenodo record {record_id} requires authorization or is restricted (HTTP {e.code}).") from e
        raise RuntimeError(f"Could not read Zenodo record {record_id}: HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"Network error reading Zenodo record {record_id}: {e}") from e


def hash_file(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, target: Path, expected_size: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Download failed for {target.name}: HTTP {e.code}") from e
    with resp:
        # If server ignored Range, restart rather than appending a duplicate response.
        append = offset > 0 and getattr(resp, "status", 200) == 206
        mode = "ab" if append else "wb"
        received = offset if append else 0
        total = expected_size or 0
        length = resp.headers.get("Content-Length")
        if length and not total:
            total = received + int(length)
        last_report = time.time()
        with part.open(mode) as f:
            while True:
                block = resp.read(1024 * 1024)
                if not block:
                    break
                f.write(block)
                received += len(block)
                if time.time() - last_report > 2:
                    suffix = f"/{total:,} bytes" if total else " bytes"
                    print(f"  {target.name}: {received:,}{suffix}", flush=True)
                    last_report = time.time()
    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {target.name}: expected {expected_size}, got {part.stat().st_size} bytes. Re-run to resume.")
    part.replace(target)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(RECORDS), required=True)
    ap.add_argument("--output", help="Override output directory (default follows project convention)")
    ap.add_argument("--allow-large", action="store_true", help="Permit a single file larger than 2 GB")
    ap.add_argument("--extract", action="store_true", help="Extract downloaded .zip/.tar/.tar.gz/.tgz archives")
    args = ap.parse_args()

    spec = RECORDS[args.dataset]
    out = Path(args.output or spec["dest"])
    try:
        record = fetch_record(spec["record_id"])
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if args.dataset == "oral_cavity":
            print("If access is restricted, request it from the dataset owners using the official Zenodo page; do not bypass restrictions.", file=sys.stderr)
        return 2

    access = record.get("access", {}) or {}
    access_right = access.get("right", "unknown")
    metadata = record.get("metadata", {})
    if access_right == "restricted":
        print(f"Dataset '{args.dataset}' is marked restricted by Zenodo. No download attempted.")
        print(f"Request authorized access at https://zenodo.org/records/{spec['record_id']}")
        return 3

    files = record.get("files", [])
    if not files:
        print("No downloadable files were listed by the official record API.", file=sys.stderr)
        return 4

    out.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": args.dataset,
        "record_id": spec["record_id"],
        "record_url": f"https://zenodo.org/records/{spec['record_id']}",
        "title": metadata.get("title", ""),
        "version": metadata.get("version", "unspecified"),
        "access_right": access_right,
        "downloaded_files": [],
        "downloaded_at_unix": int(time.time()),
    }
    for item in files:
        name = Path(item.get("key", "download.bin")).name
        size = int(item.get("size") or 0)
        if size > spec["max_bytes"] and not args.allow_large:
            print(f"SKIP {name}: {size:,} bytes exceeds 2 GB guard. Re-run with --allow-large if you have checked disk space.")
            continue
        links = item.get("links", {}) or {}
        url = links.get("self") or links.get("download")
        if not url:
            print(f"SKIP {name}: official API did not provide a download URL")
            continue
        target = out / name
        if target.exists() and size and target.stat().st_size == size:
            print(f"Already downloaded: {target}")
        else:
            print(f"Downloading {name} ({size:,} bytes) from official Zenodo record...")
            try:
                download_file(url, target, size or None)
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR downloading {name}: {exc}", file=sys.stderr)
                print("Partial .part files are kept when possible so the command can be retried.", file=sys.stderr)
                return 5
        checksum = item.get("checksum", "") or ""
        verified = None
        if ":" in checksum:
            algo, expected = checksum.split(":", 1)
            try:
                actual = hash_file(target, algo)
                verified = actual.lower() == expected.lower()
                if not verified:
                    print(f"ERROR checksum mismatch for {name}: expected {expected}, got {actual}", file=sys.stderr)
                    return 6
                print(f"Checksum verified ({algo})")
            except ValueError:
                print(f"Checksum algorithm {algo} not supported by Python; checksum not verified.")
        report["downloaded_files"].append({"name": name, "size_bytes": target.stat().st_size, "checksum": checksum, "checksum_verified": verified})
        if args.extract and target.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}:
            import tarfile
            import zipfile
            extract_to = out / (target.name.removesuffix(".tar.gz").removesuffix(".tgz").removesuffix(".tar").removesuffix(".zip").removesuffix(".gz"))
            extract_to.mkdir(parents=True, exist_ok=True)
            if zipfile.is_zipfile(target):
                with zipfile.ZipFile(target) as zf:
                    # Reject path traversal before extraction.
                    root = extract_to.resolve()
                    if any(not (root / m.filename).resolve().is_relative_to(root) for m in zf.infolist()):
                        raise RuntimeError(f"Unsafe path in archive {target.name}")
                    zf.extractall(extract_to)
            elif tarfile.is_tarfile(target):
                with tarfile.open(target) as tf:
                    root = extract_to.resolve()
                    if any(not (root / m.name).resolve().is_relative_to(root) for m in tf.getmembers()):
                        raise RuntimeError(f"Unsafe path in archive {target.name}")
                    tf.extractall(extract_to, filter="data")
            print(f"Extracted to {extract_to}")
    report_path = out / "download_metadata.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Download report: {report_path}")
    if not report["downloaded_files"]:
        print("No files downloaded. Check the size guard or access status.")
        return 7
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
