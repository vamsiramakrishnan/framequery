"""Build CFR clips from distinct camera videos, with one input frame per output frame."""

import argparse
import hashlib
import json
import subprocess as sp
from pathlib import Path

DATA = {
    "test1": (
        "people-detection.mp4",
        "18ffe8672d741e3e29c9d891d22c59d453720b086c25b35c88b393d55f92f693",
    ),
    "test2": (
        "car-detection.mp4",
        "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34",
    ),
    "test3": (
        "person-bicycle-car-detection.mp4",
        "452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef",
    ),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(folder):
    for name, (file, expected) in DATA.items():
        src = folder / "sources" / file
        assert sha(src) == expected
        out = folder / (name + ".mp4")
        sp.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-an",
                "-map_metadata",
                "-1",
                "-vf",
                "settb=1/15,setpts=N,scale=640:360:flags=lanczos:out_range=tv,setsar=1,format=yuv420p",
                "-fps_mode",
                "cfr",
                "-r",
                "15",
                "-frames:v",
                "240",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-g",
                "48",
                "-bf",
                "3",
                "-x264-params",
                "open-gop=0:scenecut=0",
                "-threads",
                "2",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
        stream = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,r_frame_rate,time_base,width,height,codec_name",
                    "-of",
                    "json",
                    str(out),
                ]
            )
        )["streams"][0]
        assert stream["nb_frames"] == "240" and stream["r_frame_rate"] == "15/1"
        print(
            json.dumps(
                {
                    "name": name,
                    "file": file,
                    "source_sha256": expected,
                    "bytes": out.stat().st_size,
                    "sha256": sha(out),
                    "stream": stream,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path)
    build(p.parse_args().dir)
