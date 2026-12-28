"""Check recorded benchmark evidence offline, including negative controls."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
VERIFY = ROOT / "benchmarks" / "verify_investigations.py"


def test_report_rebuilds_without_model_or_media():
    report = subprocess.check_output([sys.executable, "-I", "-S", VERIFY], text=True)
    assert report == (EVIDENCE / "investigations.md").read_text()


@pytest.mark.parametrize(
    ("filename", "fault"),
    [
        ("investigations", "gold IDs"),
        ("investigations", "session total"),
        ("receiving_rcnn", "report parity"),
        ("event_replay", "event times"),
        ("routed_reverse", "executed path"),
    ],
)
def test_rejects_corrupt_evidence(tmp_path, filename, fault):
    for name in (
        "investigations",
        "gripper",
        "receiving_rcnn",
        "event_replay",
        "routed",
        "routed_reverse",
    ):
        shutil.copy(EVIDENCE / f"{name}.jsonl", tmp_path)
    path = tmp_path / f"{filename}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = rows[0]
    if fault == "gold IDs":
        first["truth"].pop()
    elif fault == "session total":
        first["total_s"] *= 2
    elif fault == "report parity":
        first["report_sha256"] = "0" * 64
    elif fault == "event times":
        first["events_us"][0][0] += 20_000
    else:
        first["routes"][0]["result"]["case"] = "robotics"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = subprocess.run(
        [sys.executable, "-I", "-S", VERIFY, tmp_path],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert f"Invalid {fault}" in result.stderr
