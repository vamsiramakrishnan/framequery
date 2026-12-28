"""Verify held-out optimizer inputs. Only --fetch downloads missing files."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


def _entries(root, confirm):
    root = Path(root).resolve()
    folder = Path(__file__).resolve().parent
    if confirm:
        folder /= "confirmation"
    for domain in ("warehouse", "robot"):
        manifest = folder / f"optimizer_{domain}.json"
        for clip in json.loads(manifest.read_text())["clips"]:
            name = Path(clip["video"]["path"]).with_suffix("").as_posix()
            row = {
                "id": f"{domain}/{name}",
                "domain": domain,
                "split": clip["split"],
                "frames": clip["frames"],
            }
            files = []
            for key in ("video", "telemetry"):
                if key not in clip:
                    continue
                source = clip[key]
                path = (root / f"new{domain}" / source["path"]).resolve()
                if not path.is_relative_to(root) or not source["url"].startswith(
                    "https://"
                ):
                    raise ValueError(f"Invalid input location for {name}")
                row[key] = path
                row["sha256" if key == "video" else "telemetry_sha256"] = source[
                    "sha256"
                ]
                files.append((path, source))
            yield row, files


def load(root, *, confirm=False):
    """Return metadata only. Leave hashing and opening media to the timed run."""
    return [row for row, _ in _entries(root, confirm)]


def _verify(path, source, fetch):
    download = fetch and not path.exists()
    size = source["bytes"]
    with urlopen(source["url"], timeout=120) if download else path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path}")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            os.link(tmp.name, path)  # Publish verified bytes without clobbering a peer.


def verify(root, fetch=False, *, confirm=False):
    for _, files in _entries(root, confirm):
        for path, source in files:
            _verify(path, source, fetch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing files after reviewing source terms, including the shrimp dataset with no listed license",
    )
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.fetch, confirm=args.confirm)
    print("Verified all optimizer inputs.")
