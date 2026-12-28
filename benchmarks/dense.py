"""Time the dense model with batched, exact TorchCodec inputs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from common import NAMES, Detector, baseline, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    configure()
    model = Detector()
    expected = {}
    for t in range(3):
        for name in NAMES[t:] + NAMES[:t]:
            path = args.inputs / f"{name}.mp4"
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            start = time.perf_counter()
            rows = baseline(path, model)
            wall = time.perf_counter() - start
            if name in expected:
                assert expected[name] == rows
            expected[name] = rows
            print(
                json.dumps(
                    {
                        "name": name,
                        "trial": t + 1,
                        "source": sha,
                        "identity": model.identity(),
                        "wall_s": wall,
                        "rows": rows,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
