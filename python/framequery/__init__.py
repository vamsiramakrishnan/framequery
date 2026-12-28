"""FrameQuery, exact video queries with Rust planning and TorchCodec execution."""

from ._native import Index, IndexBuilder, PyramidIndex, fingerprint, plan_batches
from .adaptive import AdaptiveReader
from .catalog import Catalog, pipeline_fingerprint
from .clips import ClipStore
from .engine import Plan, Query, Session
from .execution import BatchResult, Consumer, iter_shared, run_shared
from .index import IndexCache, build_index
from .models import SSDLite
from .multicam import CameraWindow, MultiCameraPlan
from .ranges import PacketMap
from .reader import VideoReader
from .remote import GCSReader, RangeError
from .search import SearchIndex

__all__ = [
    "AdaptiveReader",
    "BatchResult",
    "CameraWindow",
    "Catalog",
    "ClipStore",
    "Consumer",
    "GCSReader",
    "Index",
    "IndexBuilder",
    "IndexCache",
    "MultiCameraPlan",
    "PacketMap",
    "Plan",
    "PyramidIndex",
    "Query",
    "RangeError",
    "SSDLite",
    "SearchIndex",
    "Session",
    "VideoReader",
    "build_index",
    "fingerprint",
    "iter_shared",
    "pipeline_fingerprint",
    "plan_batches",
    "run_shared",
]
