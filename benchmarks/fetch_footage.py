"""Fetch the pinned public benchmark inputs or check existing files against their hashes."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--include-yard",
        action="store_true",
        help="Also include the third-party night demo after reviewing rights",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    for record in json.loads(Path(__file__).with_name("footage.json").read_text()):
        if record["license"] == "NOASSERTION" and not args.include_yard:
            continue
        for prefix in ("", "parquet_"):
            if prefix + "path" not in record:
                continue
            path = (root / record[prefix + "path"]).resolve()
            url = record[prefix + "url"]
            expected = record[prefix + "sha256"]
            if not path.is_relative_to(root) or not url.startswith("https://"):
                raise ValueError("Invalid input location")
            if not path.exists() and not args.verify_only:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent) as f:
                    with urlopen(url, timeout=120) as response:
                        shutil.copyfileobj(response, f)
                    f.flush()
                    verify(Path(f.name), expected)
                    os.link(f.name, path)
            verify(path, expected)
            print(path.relative_to(root), expected)


if __name__ == "__main__":
    main()
