"""Read-only MCP tools over local stdio.

Without a catalog, open video files under the allowed folders. With a catalog,
serve a preconfigured archive.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .errors import RequestError

# Default longest side of a picture. Enough to read most interface text at 1080p.
MAX_SIDE = 1280


def _serve(fn, *args, **kwargs):
    # Source paths and underlying exceptions can include private storage details.
    try:
        return fn(*args, **kwargs)
    except RequestError as exc:
        reason = str(exc)
    except Exception:  # noqa: BLE001 - sanitize all exceptions at the tool boundary.
        reason = "The server could not read or verify the source"
    raise ValueError(f"Evidence unavailable. {reason}.")


def _picture(images, crop, max_side):
    """Pass options that change the native picture, or that lack pictures to change."""
    options = {}
    if crop is not None:
        options["crop"] = crop
    if max_side != 0 and (images or max_side != MAX_SIDE):
        options["max_side"] = max_side
    return options


def _reply(body, caption):
    """Move pictures out of the JSON into image blocks.

    Repeated pictures are sent once. Replies with pictures omit
    structuredContent, because some clients show only that field when present.
    """
    from mcp.types import CallToolResult, ImageContent, TextContent

    blocks, seen = [], {}

    def strip(value):
        if isinstance(value, list):
            return [strip(v) for v in value]
        if not isinstance(value, dict):
            return value
        data = value.get("png_base64")
        row = {k: strip(v) for k, v in value.items() if k != "png_base64"}
        if data is not None:
            size = {"width": row["width"], "height": row["height"]}
            if data not in seen:
                seen[data] = len(seen) + 1
                text = f"Image {seen[data]}: {caption(row)}"
                blocks.append(TextContent(type="text", text=text))
                blocks.append(
                    ImageContent(type="image", data=data, mimeType="image/png")
                )
            row["image"] = {"index": seen[data], **(row.get("image") or size)}
        return row

    body = strip(body)
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return CallToolResult(
        content=[TextContent(type="text", text=text), *blocks],
        structuredContent=None if blocks else body,
    )


def create_local_server(videos):
    """Expose files under the folders chosen by the operator."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP(
        "FrameQuery",
        log_level="WARNING",
        instructions=(
            "Look inside video files. Start with overview, which shows what changes "
            "and when. Repeat it on a shorter range for detail. Use find_text to find "
            "when an error message or other words are on screen. Then use look for full "
            "pictures at those times, and crop to read small text."
        ),
    )

    @server.tool(structured_output=False)
    def open(path: str):
        """Describe a video file: duration, frame count, frame rate, size, codec, audio.
        Accepts MP4, MOV, WebM, MKV, AVI and GIF. Relative paths start at the server folder.
        """
        return _reply(_serve(videos.open, path), None)

    @server.tool(structured_output=False)
    def overview(
        path: str,
        start_s: float | None = None,
        end_s: float | None = None,
        tiles: int = 12,
    ):
        """Summarize a video, or a range of it, with one contact sheet of distinct pictures.
        changes lists moments that stand out from the motion around them, with the share of
        the picture that changed. until_s ends a longer one, such as a fade. moving lists
        longer stretches that kept changing, and still those with no visible change.
        Tiles are numbered, with times.
        Check examined. If every_frame is false, brief events may be missing: each change lies
        after after_s and by time_s, so repeat with that range. If stopped_at_s is present,
        nothing later was read, so continue with start_s at that time. Changes are relative to
        the picture at start_s. Small ones, such as a few typed letters, are often not listed.
        One beside constant motion, such as a playing video, may only be part of moving, so
        check the tiles there.
        """
        body = _serve(videos.overview, path, start_s=start_s, end_s=end_s, tiles=tiles)
        name, count = Path(body["path"]).name, len(body["tiles"])
        text = f"contact sheet of {name}, {count} tiles, read left to right"
        return _reply(body, lambda _: text)

    @server.tool(structured_output=False)
    def find_text(
        path: str,
        text: str,
        start_s: float | None = None,
        end_s: float | None = None,
    ):
        """Find when and where words are on screen, such as an error message.
        text is part of one line. Case and spacing do not matter. Each match has the line
        as read, when it is on screen, and box, which fits crop in look. Check it with look
        at seen_s. also lists other lines read at that place meanwhile.
        If nothing matches exactly, similar lines are returned with exact false.
        One call reads for about half a minute. If complete is false, unread lists times and
        boxes not read yet, so no match does not mean the text is absent. Repeat the same
        call to continue, or give a shorter range. Stop if only damaged times are left, or
        boxes that only show moving video. Text shown for under half a second can be missed.
        """
        body = _serve(videos.find_text, path, text, start_s=start_s, end_s=end_s)
        return _reply(body, None)

    @server.tool(structured_output=False)
    def look(
        path: str,
        times_s: list[float] | None = None,
        frames: list[int] | None = None,
        crop: list[int] | None = None,
        max_side: int = MAX_SIDE,
    ):
        """See up to eight frames of a video file as images.
        Give times_s in seconds from the start, or zero-based frame numbers, not both.
        crop is [left, top, right, bottom] in source pixels, and the width and height
        in each row are the source size. Crop to read small text. Images shrink so the
        longest side fits max_side. Use 0 for native pixels.
        """
        body = _serve(
            videos.look,
            path,
            times_s=times_s,
            frames=frames,
            **_picture(True, crop, max_side),
        )
        name = Path(body["path"]).name
        return _reply(
            body, lambda r: f"{name} frame {r['frame']} at {r['time_s']:.3f} s"
        )

    return server


def _archive_caption(row):
    return f"{row['source_id']} ({row['camera']}) at {row['time_us']} us"


def create_server(investigator):
    """Expose capabilities bound by the operator. No URI, credential or SQL input."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("FrameQuery", log_level="WARNING")

    @server.tool()
    def recordings(start_us: int, end_us: int) -> dict[str, Any]:
        """List permitted recordings overlapping a half-open interval in microseconds."""
        return {"segments": _serve(investigator.segments, start_us, end_us)}

    @server.tool(structured_output=False)
    def evidence(
        start_us: int,
        end_us: int,
        frames: dict[str, list[int]],
        detect: bool = False,
        images: bool = False,
        crop: list[int] | None = None,
        max_side: int = MAX_SIDE,
    ):
        """Fetch exact zero-based frame IDs per recording with PTS and RGB hashes.
        Set detect for the configured detector, images to see up to eight frames.
        crop is [left, top, right, bottom] in source pixels. Images shrink so the longest
        side fits max_side. Use 0 for native pixels. Hashes cover the full source frame.
        """
        rows = _serve(
            investigator.inspect,
            start_us,
            end_us,
            frames,
            detect=detect,
            images=images,
            **_picture(images, crop, max_side),
        )
        return _reply({"rows": rows}, _archive_caption)

    if hasattr(investigator, "at_times"):

        @server.tool(structured_output=False)
        def views_at(
            times_us: list[int],
            cameras: list[str] | None = None,
            detect: bool = False,
            images: bool = False,
            crop: list[int] | None = None,
            max_side: int = MAX_SIDE,
        ):
            """Request synchronized views by global microsecond time. Empty lists indicate uncovered cameras.
            images, crop and max_side work as in evidence.
            """
            views = _serve(
                investigator.at_times,
                times_us,
                cameras=cameras,
                detect=detect,
                images=images,
                **_picture(images, crop, max_side),
            )
            return _reply({"views": views}, _archive_caption)

    if getattr(investigator, "event_log", None) is not None:

        @server.tool()
        def events(start_us: int, end_us: int, kind: str) -> dict[str, Any]:
            """Find indexed telemetry events by exact kind. Pass their times to views_at."""
            return {"events": _serve(investigator.events, start_us, end_us, kind)}

    if getattr(investigator, "hot_indexes", None) is not None:

        @server.tool()
        def nearest_frames(
            start_us: int,
            end_us: int,
            source_id: str,
            query: int,
            k: int = 5,
            radius: int = 0,
        ) -> dict[str, Any]:
            """Search a complete indexed recording by frame number. Exclude the inclusive radius."""
            return {
                "matches": _serve(
                    investigator.nearest,
                    start_us,
                    end_us,
                    source_id,
                    query,
                    k=k,
                    radius=radius,
                )
            }

    if investigator.tracks is not None:

        @server.tool()
        def related_views(
            start_us: int, end_us: int, track_id: str, max_gap_us: int, min_score: float
        ) -> dict[str, Any]:
            """Return tentative cross-camera associations for a visible track, preserving ambiguity."""
            return {
                "links": _serve(
                    investigator.related_views,
                    start_us,
                    end_us,
                    track_id,
                    max_gap_us=max_gap_us,
                    min_score=min_score,
                )
            }

        @server.tool()
        def search_tracks(
            start_us: int,
            end_us: int,
            embedding: list[float],
            k: int = 5,
            label: str | None = None,
        ) -> dict[str, Any]:
            """Retrieve candidate moments with vectors from the configured encoder. Inspect the cited frames."""
            return {
                "model": investigator.tracks.model,
                "candidates": _serve(
                    investigator.search_tracks,
                    start_us,
                    end_us,
                    embedding,
                    k=k,
                    label=label,
                ),
            }

    return server


def _local(roots):
    from .local import LocalVideos

    with LocalVideos(roots or ["."]) as videos:
        create_local_server(videos).run(transport="stdio")


def main():
    from .corpus import Corpus
    from .evidence_cache import EvidenceCache
    from .investigate import Investigator
    from .models import SSDLite
    from .promotion import HotIndexPool
    from .tracks import TrackIndex

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", nargs="?", help="Omit to open files directly")
    p.add_argument(
        "--root",
        action="append",
        help="Without a catalog, a folder whose videos may be opened. "
        "Repeatable. Defaults to the working directory",
    )
    p.add_argument("--site", help="Required with a catalog")
    p.add_argument("--camera", action="append", help="Required with a catalog")
    p.add_argument("--cache", help="Optional local SQLite file for this access scope")
    p.add_argument(
        "--adc", action="store_true", help="Use Google application default credentials"
    )
    p.add_argument(
        "--detect", action="store_true", help="Load pretrained SSDLite weights"
    )
    p.add_argument("--tracks", nargs=2, metavar=("DATABASE", "MODEL_ID"))
    p.add_argument("--events", help="Trusted Parquet file with recording-bound events")
    p.add_argument(
        "--index-dir", help="Enable synchronous local search index promotion"
    )
    p.add_argument("--index-bytes", type=int, default=256 << 20)
    a = p.parse_args()
    if a.catalog is None:
        archive = (a.site, a.camera, a.cache, a.adc, a.detect, a.tracks, a.events)
        if any(archive) or a.index_dir:
            p.error("archive options need a catalog")
        if missing := [r for r in a.root or [] if not Path(r).is_dir()]:
            p.error(f"--root is not a folder: {missing[0]}")
        return _local(a.root)
    if not a.site or not a.camera:
        p.error("a catalog needs --site and --camera")
    if a.root:
        p.error("--root does not apply to a catalog")
    with ExitStack() as stack:
        cache = EvidenceCache(a.cache) if a.cache else None
        if cache is not None:
            stack.callback(cache.close)
        inspector = stack.enter_context(
            Investigator(
                Corpus(a.catalog),
                site=a.site,
                cameras=a.camera,
                cache=cache,
                event_log=a.events,
                hot_indexes=HotIndexPool(a.index_dir, max_bytes=a.index_bytes)
                if a.index_dir
                else None,
                detector=SSDLite() if a.detect else None,
                credentials="adc" if a.adc else None,
                tracks=TrackIndex(a.tracks[0], model=a.tracks[1]) if a.tracks else None,
            )
        )
        create_server(inspector).run(transport="stdio")


if __name__ == "__main__":
    main()
