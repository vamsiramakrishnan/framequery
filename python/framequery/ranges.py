"""Plan exact TorchCodec reads for single-track, non-reordered H.264 video in MP4."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .remote import GCSReader, RangeError, _gcs_url

if TYPE_CHECKING:
    from google.auth.credentials import Credentials


def _layout(path: Path, size: int) -> tuple[int, int]:
    """Require a front-loaded MP4 index and exactly one unfragmented media box."""
    with path.open("rb") as f:
        boxes = []
        while f.tell() < size:
            pos = f.tell()
            if size - pos < 8:
                raise ValueError("Truncated MP4 box")
            length, kind = struct.unpack(">I4s", f.read(8))
            if length < 8 or pos + length > size:
                raise ValueError("Unsupported MP4 box size")
            if kind == b"ftyp" and (
                length < 12
                or f.read(4)
                not in {
                    b"isom",
                    b"iso2",
                    b"mp41",
                    b"mp42",
                    b"avc1",
                }
            ):
                raise ValueError("Unsupported MP4 brand")
            if kind not in (b"free", b"skip", b"wide"):
                boxes.append(kind)
            if kind == b"mdat":
                media = pos + 8, pos + length
            f.seek(pos + length)
        if boxes != [b"ftyp", b"moov", b"mdat"]:
            raise ValueError("Expected a front-indexed, unfragmented MP4")
        return media


@dataclass(frozen=True, slots=True)
class PacketMap:
    """Bind local packet metadata to a caller-supplied, trusted GCS version receipt."""

    uri: str
    generation: str
    source_sha256: str
    size: int
    mapping: bytes = field(repr=False)
    _windows: tuple[tuple[int, int], ...] = field(repr=False)
    _prefix_sha256: bytes = field(repr=False)

    @classmethod
    def from_local(
        cls, path: str | Path, *, uri: str, generation: str | int, source_sha256: str
    ) -> PacketMap:
        """Validate the local copy. The caller attests the URI/generation/digest binding."""
        _gcs_url(uri)
        if not re.fullmatch(r"[1-9][0-9]{0,19}", str(generation)):
            raise ValueError("Invalid generation")
        path = Path(path).resolve(strict=True)
        before = path.stat()
        size = before.st_size
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024**2), b""):
                digest.update(chunk)
        if digest.hexdigest() != source_sha256:
            raise ValueError("Local copy does not match the supplied SHA-256")
        lo, hi = _layout(path, size)
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v",
                    "-show_packets",
                    "-show_entries",
                    "stream=codec_name,nb_frames,has_b_frames:packet=pts,dts,duration,flags,pos,size",
                    "-of",
                    "json",
                    path,
                ]
            )
        )
        streams = probe.get("streams", [])
        packets = probe.get("packets", [])
        if (
            len(streams) != 1
            or streams[0].get("codec_name") != "h264"
            or streams[0].get("has_b_frames") != 0
            or not packets
            or streams[0].get("nb_frames") != str(len(packets))
        ):
            raise ValueError("Expected one H.264 video track without reordered frames")
        table = []
        windows = []
        key = None
        prev_pts = -1
        end = lo
        for packet in packets:
            pts = packet.get("pts", -1)
            duration = packet.get("duration", 0)
            pos = int(packet.get("pos", -1))
            length = int(packet.get("size", 0))
            is_key = "K" in packet.get("flags", "")
            if is_key:
                key = pos
            if (
                key is None
                or pts <= prev_pts
                or pts != packet.get("dts")
                or duration <= 0
                or pos < end
                or length <= 0
                or pos + length > hi
                or not table
                and pts != 0
            ):
                raise ValueError("Unsupported packet timestamps or offsets")
            prev_pts = pts
            end = pos + length
            table.append({"pts": pts, "duration": duration, "key_frame": int(is_key)})
            windows.append((key, end))
        with path.open("rb") as f:
            prefix = hashlib.sha256(f.read(min(size, 65536))).digest()
        after = path.stat()
        if (
            before.st_ino != after.st_ino
            or before.st_ctime_ns != after.st_ctime_ns
            or size != after.st_size
        ):
            raise RuntimeError("Local source changed while building packet map")
        return cls(
            uri,
            str(generation),
            source_sha256,
            size,
            json.dumps({"frames": table}).encode(),
            tuple(windows),
            prefix,
        )

    def __len__(self) -> int:
        return len(self._windows)

    def windows(self, indices: Iterable[int]) -> list[tuple[int, int]]:
        """Return (offset, length) windows including startup and 64 KiB AVIO padding."""
        limits = {0: self._windows[0][1]}
        for i in indices:
            if type(i) is not int or not 0 <= i < len(self):
                raise IndexError("Frame index out of range")
            start, end = self._windows[i]
            limits[start] = max(limits.get(start, 0), end)
        return [(a, min(self.size, b + 65536) - a) for a, b in sorted(limits.items())]

    def reader(
        self,
        indices: Iterable[int],
        *,
        cache_bytes: int = 24 * 1024**2,
        block_size: int = 65536,
        workers: int = 4,
        credentials: Credentials | Literal["adc"] | None = None,
    ) -> GCSReader:
        """Open a generation-pinned reader. The caller must close the returned cursor."""
        reader = GCSReader(
            self.uri,
            generation=self.generation,
            initial_ranges=self.windows(indices),
            cache_bytes=cache_bytes,
            block_size=block_size,
            read_ahead=0,
            workers=workers,
            credentials=credentials,
        )
        try:
            if (
                reader.size != self.size
                or hashlib.sha256(reader.read(65536)).digest() != self._prefix_sha256
            ):
                raise RangeError("Remote source disagrees with local packet map")
            reader.seek(0)
            return reader
        except BaseException:
            reader.close()
            raise
