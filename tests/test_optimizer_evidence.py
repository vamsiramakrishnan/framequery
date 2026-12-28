"""Check investigation receipts without codecs, media, models or downloads."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
VERIFY = ROOT / "benchmarks" / "verify_optimizer.py"


def test_regenerate_report():
    report = subprocess.check_output([sys.executable, "-I", "-S", VERIFY], text=True)
    assert report == (EVIDENCE / "optimizer.md").read_text()


@pytest.mark.parametrize("change", ["answer", "sha256", "source", "seconds", "decoded"])
def test_reject_changed_receipt(tmp_path, change):
    for path in EVIDENCE.glob("optimizer*.json*"):
        shutil.copy(path, tmp_path)
    shutil.copytree(EVIDENCE / "confirmation", tmp_path / "confirmation")
    path = tmp_path / "confirmation" / "optimizer_robot.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = rows[1]
    first[change] = {
        "answer": {},
        "sha256": "0" * 64,
        "source": "changed",
        "seconds": -1,
        "decoded": -1,
    }[change]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = subprocess.run(
        [sys.executable, "-I", "-S", VERIFY, tmp_path],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Inconsistent optimizer evidence" in result.stderr
