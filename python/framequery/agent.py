"""Read-only MCP tools for a preconfigured archive. Run over local stdio."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from typing import Any


def _serve(fn, *args, **kwargs):
    # Source paths and underlying exceptions can include private storage details.
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - sanitize all exceptions at the tool boundary.
        raise ValueError(
            "Evidence unavailable. Check scope, interval, source version and limits."
        ) from None


def create_server(investigator):
    """Expose capabilities bound by the operator. No URI, credential or SQL input."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("FrameQuery", log_level="WARNING")

    @server.tool()
    def recordings(start_us: int, end_us: int) -> dict[str, Any]:
        """List permitted recordings overlapping a half-open interval in microseconds."""
        return {"segments": _serve(investigator.segments, start_us, end_us)}

    @server.tool()
    def evidence(
        start_us: int,
        end_us: int,
        frames: dict[str, list[int]],
        detect: bool = False,
        images: bool = False,
    ) -> dict[str, Any]:
        """Fetch exact zero-based frame IDs per recording with PTS and RGB hashes.
        Set detect for the configured detector, images for up to eight lossless PNGs.
        """
        return {
            "rows": _serve(
                investigator.inspect,
                start_us,
                end_us,
                frames,
                detect=detect,
                images=images,
            )
        }

    if hasattr(investigator, "at_times"):

        @server.tool()
        def views_at(
            times_us: list[int],
            cameras: list[str] | None = None,
            detect: bool = False,
            images: bool = False,
        ) -> dict[str, Any]:
            """Request synchronized views by global microsecond time. Empty lists indicate uncovered cameras."""
            return {
                "views": _serve(
                    investigator.at_times,
                    times_us,
                    cameras=cameras,
                    detect=detect,
                    images=images,
                )
            }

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


def main():
    from .corpus import Corpus
    from .evidence_cache import EvidenceCache
    from .investigate import Investigator
    from .models import SSDLite
    from .promotion import HotIndexPool
    from .tracks import TrackIndex

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog")
    p.add_argument("--site", required=True)
    p.add_argument("--camera", action="append", required=True)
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
