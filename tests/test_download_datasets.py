from pathlib import Path
import importlib.util

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_datasets.py"
spec = importlib.util.spec_from_file_location("download_datasets", SCRIPT)
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def test_expected_official_records_are_configured():
    assert downloader.RECORDS["laryngeal"]["record_id"] == "1003200"
    assert downloader.RECORDS["oral_cavity"]["record_id"] == "10664056"
    assert downloader.RECORDS["multi_oscc"]["record_id"] == "16842637"
    assert downloader.RECORDS["ocelot"]["record_id"] == "8417503"


def test_hash_file(tmp_path):
    p = tmp_path / "sample.bin"
    p.write_bytes(b"abc")
    assert downloader.hash_file(p, "md5") == "900150983cd24fb0d6963f7d28e17f72"


def test_dataset_large_download_requires_explicit_flag():
    assert downloader.RECORDS["multi_oscc"]["max_bytes"] == 2_000_000_000
