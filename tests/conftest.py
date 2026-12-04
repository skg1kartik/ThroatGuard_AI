import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.utils.synthetic import make_synthetic_cfg, make_synthetic_folder_dataset  # noqa: E402


@pytest.fixture()
def synth(tmp_path, monkeypatch):
    """Synthetic folder dataset + cfg; cwd moved to tmp so manifests/results never touch the repo."""
    monkeypatch.chdir(tmp_path)
    img_root = make_synthetic_folder_dataset(tmp_path / "raw")
    return img_root, make_synthetic_cfg(img_root, str(tmp_path))
