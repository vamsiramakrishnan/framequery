"""FrameQuery, exact video queries with Rust planning and TorchCodec execution."""

from ._native import Index, IndexBuilder, fingerprint, plan_batches
from .catalog import Catalog, pipeline_fingerprint
from .clips import ClipStore
from .engine import Plan, Query, Session
from .execution import BatchResult, Consumer, iter_shared, run_shared
from .index import IndexCache, build_index
from .models import SSDLite
from .ranges import PacketMap
from .reader import VideoReader
from .remote import GCSReader, RangeError

__all__ = [
    "BatchResult",
    "Catalog",
    "ClipStore",
    "Consumer",
    "GCSReader",
    "Index",
    "IndexBuilder",
    "IndexCache",
    "PacketMap",
    "Plan",
    "Query",
    "RangeError",
    "SSDLite",
    "Session",
    "VideoReader",
    "build_index",
    "fingerprint",
    "iter_shared",
    "pipeline_fingerprint",
    "plan_batches",
    "run_shared",
]
