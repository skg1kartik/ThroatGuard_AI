"""Run the repository's own CLI scripts from the UI, safely.

Only whitelisted scripts and validated arguments are accepted, no shell is used, and the working directory is the
project root so relative paths in configs resolve exactly as they do on the command line. This never touches or
overwrites checkpoints by itself: the scripts decide what they write, and the UI only offers a script when its
prerequisites exist.
"""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
ALLOWED_SCRIPTS = {"fit_ensemble", "evaluate"}
ALLOWED_PIPELINES = {"oral", "laryngeal", "histopathology"}
OUTPUT_TAIL_CHARS = 20_000


@dataclass
class JobResult:
    command: List[str]
    returncode: int
    output: str
    seconds: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def printable_command(self) -> str:
        return "python " + " ".join(self.command[1:])


def run_pipeline_script(script: str, pipeline: str, timeout: int = 6 * 3600) -> JobResult:
    if script not in ALLOWED_SCRIPTS:
        raise ValueError(f"script must be one of {sorted(ALLOWED_SCRIPTS)}")
    if pipeline not in ALLOWED_PIPELINES:
        raise ValueError(f"pipeline must be one of {sorted(ALLOWED_PIPELINES)}")
    cmd = [sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--pipeline", pipeline]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        out, code = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else ""), proc.returncode
    except subprocess.TimeoutExpired as exc:
        out, code = f"Timed out after {timeout} s.\n{(exc.stdout or '')}", 124
    return JobResult(cmd, code, out[-OUTPUT_TAIL_CHARS:], time.time() - t0)
