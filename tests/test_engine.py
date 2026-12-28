"""Exercise the local query API with a lossless, irregularly timed two-zone video."""

import shutil
import subprocess
from dataclasses import FrozenInstanceError

import pytest
from framequery import Session, build_index
from framequery.catalog import CorruptSnapshotError

IDENTITY = {
    "model": "pixel",
    "version": "1",
    "pipeline": {"format": "rgb8", "stride": 1},
}
PTS = [(i + 2 * (i // 3)) / 8 for i in range(12)]


def video(path, *, still=False):
    # Left half cycles through 16, 64, 112, 160. Right half stays at 128.
    luma = "64" if still else "if(lt(X,40),16+48*mod(floor(N/2),4),128)"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=size=80x72:rate=8",
            "-vf",
            f"geq=lum='{luma}':cb=128:cr=128,setpts='N+2*floor(N/3)'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-frames:v",
            "12",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required to generate the lossless test clip")
    return video(tmp_path_factory.mktemp("engine") / "vfr.mkv")


class PixelDetector:
    """Recover four intensity levels from RGB and emit ordered, overlapping labels."""

    def __init__(self):
        self.calls = []

    def __call__(self, batch):
        assert tuple(batch.shape[1:]) == (3, 72, 80)
        levels = [round(p / 56) for p in batch[:, 0, 0, 0].tolist()]
        self.calls.append(levels)
        return [
            [
                {
                    "label": "vehicle",
                    "confidence": (i + 1) / 4,
                    "bbox": [10, 8, 30, 28],
                },
                {"label": "vehicle", "confidence": 1.0, "bbox": [30, 26, 50, 46]},
                {"label": "sign", "confidence": 0.9, "bbox": [12, 10, 28, 26]},
            ]
            for i in levels
        ]


def session(tmp_path, detector=None, **options):
    return Session(
        tmp_path,
        detector=detector,
        identity=options.pop("identity", IDENTITY),
        batch_size=options.pop("batch_size", 3),
        **options,
    )


def test_lossless_variable_rate_index_and_threshold_edges(clip, tmp_path):
    idx = build_index(clip)
    assert idx.timestamps == PTS and idx.size == (80, 72)
    q = session(tmp_path).scan(clip)
    assert q.frame_indices() == list(range(12))
    # A box filter alone must not eliminate any frame, even beyond the image boundary.
    assert q.between(0.25, 1.875).region(21, 19, 201, 111).frame_indices() == list(
        range(2, 9)
    )
    with pytest.raises(ValueError):
        q.region(21, 19, 201, 111).changed(1).frame_indices()
    assert q.changed(0).frame_indices() == list(range(1, 12))
    assert q.changed(24).frame_indices() == [2, 4, 6, 8, 10]
    assert q.changed(24.000001).frame_indices() == [8]
    left = q.region(0, 0, 40, 72)
    assert left.changed(48).frame_indices() == [2, 4, 6, 8, 10]
    assert left.changed(48.000001).frame_indices() == [8]
    assert q.region(40, 0, 80, 72).changed(1).frame_indices() == []
    with pytest.raises(ValueError):
        q.region(0, 0, 39, 72).changed(1).frame_indices()


def test_query_reuse_and_ordered_batches(clip, tmp_path):
    model = PixelDetector()
    base = session(tmp_path, model).scan(clip)
    reduced = (
        base.between(0.25, 1.875)
        .region(0, 0, 40, 72)
        .changed(48)
        .detect("vehicle", confidence=0.5)
    )
    with pytest.raises(FrozenInstanceError):
        base.label = "vehicle"
    assert base.explain().strategy == "scan"
    plan = reduced.explain()
    assert (plan.strategy, plan.index, plan.frames, plan.eligible, plan.batches) == (
        "indexed",
        "built",
        12,
        4,
        2,
    )
    assert [(ids, fb.pts_seconds.tolist()) for ids, fb in reduced.batches()] == [
        ([2, 4, 6], [0.25, 0.75, 1.25]),
        ([8], [1.5]),
    ]
    assert model.calls == []
    out = reduced.select("timestamp", "confidence", "frame").collect()
    assert out == [
        {"timestamp": PTS[i], "confidence": p, "frame": i}
        for i, p in [(2, 0.5), (4, 0.75), (6, 1.0)]
    ]
    assert list(out[0]) == ["timestamp", "confidence", "frame"]
    assert model.calls == [[1, 2, 3], [0]]
    assert len(base.collect()) == 36
    assert base.region(40, 0, 80, 72).changed(1).collect() == []
    assert len(model.calls) == 6


def test_arrow_snapshot_and_live_paths_agree(clip, tmp_path):
    pytest.importorskip("pyarrow")
    model = PixelDetector()
    s = session(tmp_path, model)
    q = s.scan(clip)
    static = q.region(40, 0, 80, 72).changed(1)
    queries = [
        q,
        q.between(0.25, 1.875)
        .region(0, 0, 40, 72)
        .changed(48)
        .detect("vehicle", confidence=0.5),
        q.between(0.25, 1.875).region(20, 18, 40, 36).select("frame", "label"),
        q.between(0.25, 1.875).region(21, 19, 201, 111).select("frame", "bbox"),
        static,
        q.detect("absent"),
    ]
    with pytest.raises(FileNotFoundError):
        s.snapshot(clip)
    expected = [v.collect(use_catalog=False) for v in queries]
    with s.snapshot(clip, build=True) as snap:
        assert snap.table.to_pylist() == expected[0]
    assert expected[2] == [
        {"frame": i, "label": label}
        for i in range(2, 9)
        for label in ("vehicle", "sign")
    ]
    assert expected[3] == [{"frame": i, "bbox": [30, 26, 50, 46]} for i in range(2, 9)]
    model.calls.clear()
    for view, ref in zip(queries, expected, strict=True):
        # The static half has no changes, so planning can return empty before reading any boxes.
        assert view.explain().strategy == ("empty" if view is static else "snapshot")
        assert view.collect() == ref
    assert not model.calls
    assert session(tmp_path).scan(clip).collect() == expected[0]
    for other in [
        session(tmp_path, batch_size=4),
        session(tmp_path, identity=dict(IDENTITY, version="2")),
    ]:
        with pytest.raises(FileNotFoundError):
            other.snapshot(clip)
    snapshot_plan = q.explain()
    assert snapshot_plan.batches == 0 and snapshot_plan.frames is None


def test_same_path_replacement_invalidates_both_caches(clip, tmp_path):
    pytest.importorskip("pyarrow")
    target = tmp_path / "input.mkv"
    shutil.copyfile(clip, target)
    s = session(tmp_path, PixelDetector())
    q = s.scan(target).changed(1)
    assert q.explain().index == "built"
    assert q.explain().index == "memory"
    assert session(tmp_path).scan(target).changed(1).explain().index == "disk"
    s.snapshot(target, build=True).close()
    assert len(q.collect()) == 15
    video(tmp_path / "new.mkv", still=True).replace(target)
    with pytest.raises(FileNotFoundError):
        s.snapshot(target)
    assert q.explain().index == "built"
    assert q.frame_indices() == [] and q.collect() == []
    target.unlink()
    with pytest.raises(FileNotFoundError):
        q.collect()


def test_corrupt_artifacts_do_not_trigger_silent_fallback(clip, tmp_path):
    pytest.importorskip("pyarrow")
    s = session(tmp_path, PixelDetector())
    s.scan(clip).changed(1).frame_indices()
    sidecar = s.indexes.path_for(s.indexes.digest(clip))
    sidecar.write_bytes(sidecar.read_bytes()[:-1])
    with pytest.raises((OSError, ValueError)):
        session(tmp_path).scan(clip).changed(1).frame_indices()
    snap = s.snapshot(clip, build=True)
    snap.path.write_bytes(b"truncated")
    snap.close()
    with pytest.raises(CorruptSnapshotError):
        session(tmp_path, PixelDetector()).scan(clip).collect()


def test_replacement_during_model_execution_publishes_nothing(clip, tmp_path):
    pytest.importorskip("pyarrow")
    target = tmp_path / "input.mkv"
    shutil.copyfile(clip, target)
    alt = video(tmp_path / "new.mkv", still=True)
    model = PixelDetector()

    def replacing_detector(frames):
        if alt.exists():
            alt.replace(target)
        return model(frames)

    s = session(tmp_path, replacing_detector)
    with pytest.raises(RuntimeError, match="changed"):
        s.snapshot(target, build=True)
    with pytest.raises(FileNotFoundError):
        s.snapshot(target)
    with pytest.raises(FileNotFoundError):
        s.snapshot(clip)


@pytest.mark.parametrize("bad", ["length", "nan"])
def test_invalid_detector_fails_before_publication(clip, tmp_path, bad):
    def broken(frames):
        if bad == "length":
            return []
        return [
            [{"label": "x", "confidence": float("nan"), "bbox": [0, 0, 1, 1]}]
            for _ in frames
        ]

    s = session(tmp_path, broken)
    with pytest.raises(ValueError):
        s.scan(clip).collect(use_catalog=False)
    with pytest.raises(ValueError):
        s.snapshot(clip, build=True)
    with pytest.raises(FileNotFoundError):
        s.snapshot(clip)


def test_missing_invalid_and_unidentified_inputs(clip, tmp_path):
    session_without_identity = Session(tmp_path)
    with pytest.raises(FileNotFoundError):
        session_without_identity.scan(tmp_path / "missing.mkv")
    with pytest.raises(ValueError):
        session_without_identity.snapshot(clip, build=True)
    with pytest.raises(ValueError):
        session_without_identity.scan(clip).collect()
    damaged = tmp_path / "damaged.mkv"
    damaged.write_bytes(clip.read_bytes()[:16])
    with pytest.raises((ValueError, OSError)):
        session_without_identity.scan(damaged).changed(1).frame_indices()
    assert not list(tmp_path.rglob("*.fqi"))


def test_confidence_contract_is_independent_of_cache_state(clip, tmp_path):
    pytest.importorskip("pyarrow")
    model = PixelDetector()
    s = session(tmp_path, model)
    for cached in (False, True):
        if cached:
            s.snapshot(clip, build=True).close()
            model.calls.clear()
        with pytest.raises(ValueError):
            s.scan(clip).detect("vehicle", confidence=True).collect()
        assert not model.calls
