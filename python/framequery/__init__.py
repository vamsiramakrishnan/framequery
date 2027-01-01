"""FrameQuery, exact video queries with Rust planning and TorchCodec execution."""

from ._native import Index, IndexBuilder, PyramidIndex, fingerprint, plan_batches
from .adaptive import AdaptiveReader
from .catalog import Catalog, pipeline_fingerprint
from .clips import ClipStore
from .corpus import Corpus, Segment
from .engine import Plan, Query, Session
from .errors import RequestError
from .evidence_cache import EvidenceCache
from .execution import BatchResult, Consumer, iter_shared, run_shared
from .index import IndexCache, build_index
from .investigate import Investigator
from .local import LocalVideos
from .models import FasterRCNN, SSDLite
from .multicam import CameraWindow, MultiCameraPlan
from .optimizer import Condition, Optimizer, Outcome, Signal, sequences
from .promotion import HotIndexPool
from .ranges import PacketMap
from .reader import VideoReader
from .remote import GCSReader, RangeError
from .search import SearchIndex
from .tracks import Observation, TrackIndex

__all__ = [
    "AdaptiveReader",
    "BatchResult",
    "CameraWindow",
    "Catalog",
    "ClipStore",
    "Condition",
    "Consumer",
    "Corpus",
    "EvidenceCache",
    "FasterRCNN",
    "GCSReader",
    "HotIndexPool",
    "Index",
    "IndexBuilder",
    "IndexCache",
    "Investigator",
    "LocalVideos",
    "MultiCameraPlan",
    "Observation",
    "Optimizer",
    "Outcome",
    "PacketMap",
    "Plan",
    "PyramidIndex",
    "Query",
    "RangeError",
    "RequestError",
    "SSDLite",
    "SearchIndex",
    "Segment",
    "Session",
    "Signal",
    "TrackIndex",
    "VideoReader",
    "build_index",
    "fingerprint",
    "iter_shared",
    "pipeline_fingerprint",
    "plan_batches",
    "run_shared",
    "sequences",
]
