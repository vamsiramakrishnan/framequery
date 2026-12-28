import hashlib
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest
from framequery.catalog import Catalog, CorruptSnapshotError, pipeline_fingerprint

pa = pytest.importorskip("pyarrow")
KEY = {"source_sha256": "a" * 64, "pipeline_sha256": "b" * 64}
ROWS = [
    {
        "frame": 6,
        "timestamp": 0.25,
        "label": "person",
        "bbox": [10, 20, 30, 40],
        "confidence": 0.75,
    },
    {
        "frame": 1,
        "timestamp": 0.04,
        "label": "car",
        "bbox": [25, 25, 35, 35],
        "confidence": 0.8,
    },
    {
        "frame": 6,
        "timestamp": 0.25,
        "label": "person",
        "bbox": [15, 35, 25, 45],
        "confidence": 0.9,
    },
    {
        "frame": 5,
        "timestamp": 0.21,
        "label": "person",
        "bbox": [10, 20, 32, 42],
        "confidence": 0.5,
    },
]


def test_open_preserves_precision_order_and_duplicates(tmp_path):
    catalog = Catalog(tmp_path)
    rows = [
        *ROWS,
        ROWS[0],
        dict(ROWS[2], frame=2**54 + 1, timestamp=2.0, confidence=0.500000000000001),
    ]
    snap = catalog.write(iter(rows), **KEY)
    assert snap.table.to_pylist() == rows
    assert snap.table.schema.field("bbox").type.list_size == 4
    assert (
        snap.table.schema.metadata[b"pipeline_sha256"]
        == KEY["pipeline_sha256"].encode()
    )
    assert catalog.open(**KEY).table.equals(snap.table, check_metadata=True)
    assert snap.query().to_pylist() == rows
    assert snap.query(
        label="person", frame_range=(5, 7), min_confidence=0.75
    ).to_pylist() == [rows[0], rows[2], rows[4]]
    assert snap.query(frame_range=(2**54 + 1, 2**54 + 2)).to_pylist() == rows[-1:]
    assert snap.query(time_range=(0.04, 0.25)).to_pylist() == [rows[1], rows[3]]
    assert snap.query(frame_range=(3, 3)).num_rows == 0
    assert snap.query(min_confidence=0.500000000000001).num_rows == 5


def test_bbox_center_half_open_both_axes(tmp_path):
    snap = Catalog(tmp_path).write(ROWS, **KEY)
    # The first center is exactly on both lower limits. Other boxes hit each excluded edge.
    assert snap.query(region=(20, 30, 30, 40)).to_pylist() == [ROWS[0], ROWS[3]]
    assert snap.query(region=(30, 30, 31, 31)).to_pylist() == [ROWS[1]]
    assert snap.query(region=(20, 40, 21, 41)).to_pylist() == [ROWS[2]]
    assert snap.query(region=(0, 0, 20, 30)).num_rows == 0
    assert snap.query(
        frame_range=(0, 6),
        time_range=(0.2, 0.25),
        label="person",
        region=(20, 30, 30, 40),
        min_confidence=0.5,
    ).to_pylist() == [ROWS[3]]


def test_empty_hit_distinct_from_miss(tmp_path):
    c = Catalog(tmp_path)
    with pytest.raises(FileNotFoundError):
        c.open(**KEY)
    snap = c.write([], **KEY)
    assert snap.table.num_rows == 0 and snap.table.column_names == [
        "frame",
        "timestamp",
        "label",
        "bbox",
        "confidence",
    ]
    assert c.open(**KEY).query(region=(1, 1, 2, 2), label="person").num_rows == 0
    assert c.write([], **KEY).path == snap.path
    with pytest.raises(FileExistsError):
        c.write(ROWS, **KEY)


def test_sql_on_arrow_is_read_only_and_parameterized(tmp_path):
    pytest.importorskip("duckdb")
    with Catalog(tmp_path).write(ROWS, **KEY) as snap:
        assert snap.sql(
            "select label, count(*) as n from detections group by label order by label"
        ).to_pylist() == [{"label": "car", "n": 1}, {"label": "person", "n": 3}]
        assert snap.sql(
            "select * from detections where label = ? order by confidence", ["person"]
        ).to_pylist() == [ROWS[3], ROWS[0], ROWS[2]]
        assert (
            snap.sql(
                "select frame from detections where label = ?", ["person' OR TRUE --"]
            ).num_rows
            == 0
        )
        for command in (
            "select 1; select 2",
            "delete from detections",
            "create table a as select 42",
        ):
            with pytest.raises(ValueError):
                snap.sql(command)
        assert snap.sql("select sum(frame) as total from detections").to_pylist() == [
            {"total": 18}
        ]
    assert snap.table.to_pylist() == ROWS
    with Catalog(tmp_path).write(
        [], source_sha256="f" * 64, pipeline_sha256=KEY["pipeline_sha256"]
    ) as empty:
        assert empty.sql("select count(*) n from detections").to_pylist() == [{"n": 0}]


def test_fingerprints_and_versioning(tmp_path):
    def key(version="1", model="abc", threshold=0.5):
        return pipeline_fingerprint(
            model=model,
            version=version,
            pipeline={"weights": "sha256:abc", "postprocess": {"threshold": threshold}},
        )

    h = key()
    assert len(h) == 64 and h == pipeline_fingerprint(
        model="abc",
        version="1",
        pipeline={"postprocess": {"threshold": 0.5}, "weights": "sha256:abc"},
    )
    assert len({key(), key("2"), key(model="def"), key(threshold=0.6)}) == 4
    for dep in [{}, {"x": float("nan")}, {"x": {1: 2}}]:
        with pytest.raises((TypeError, ValueError)):
            pipeline_fingerprint(model="m", version="1", pipeline=dep)
    c = Catalog(tmp_path)
    c.write([], **KEY)
    for field in KEY:
        with pytest.raises(FileNotFoundError):
            c.open(**{**KEY, field: "c" * 64})
        for val in ("../other", "a" * 63, "z" * 64, "", None):
            with pytest.raises(ValueError):
                c.write(ROWS, **{**KEY, field: val})


@pytest.mark.parametrize(
    "change",
    [
        {"frame": -1},
        {"frame": True},
        {"frame": 1.9},
        {"frame": 2**63},
        {"timestamp": None},
        {"timestamp": float("nan")},
        {"timestamp": float("inf")},
        {"label": " "},
        {"confidence": 1.1},
        {"confidence": -0.1},
        {"confidence": True},
        {"confidence": float("nan")},
        {"bbox": [0, 0, 2]},
        {"bbox": [1, 2, 1, 4]},
        {"bbox": [0, 0, 1, float("inf")]},
        {"bbox": [0, 2, 1, 1]},
        {"other": 1},
    ],
)
def test_invalid_detection_never_published(tmp_path, change):
    with pytest.raises(ValueError):
        Catalog(tmp_path).write([dict(ROWS[0], **change)], **KEY)
    assert not list(tmp_path.iterdir())


def test_conflicting_time_and_missing_field(tmp_path):
    with pytest.raises(ValueError):
        Catalog(tmp_path).write([ROWS[0], dict(ROWS[0], timestamp=1)], **KEY)
    with pytest.raises(ValueError):
        Catalog(tmp_path).write([{"frame": 0}], **KEY)


@pytest.mark.parametrize(
    "arg",
    [
        {"label": ""},
        {"time_range": (0, float("nan"))},
        {"frame_range": (-1, 1)},
        {"frame_range": (3, 2)},
        {"time_range": [0]},
        {"min_confidence": 1.01},
        {"region": (0, 0, 0, 1)},
    ],
)
def test_invalid_filter_rejected(tmp_path, arg):
    with pytest.raises(ValueError):
        Catalog(tmp_path).write([], **KEY).query(**arg)


@pytest.mark.parametrize(
    "damage",
    ["truncate", "flip", "missing", "extra", "wrong-key", "bad-ipc", "invalid-value"],
)
def test_integrity_failure_is_never_a_hit_or_replaced(tmp_path, damage):
    c = Catalog(tmp_path)
    original = c.write(ROWS, **KEY)
    path = original.path
    data = path.read_bytes()
    if damage == "truncate":
        path.write_bytes(data[:5])
    elif damage == "flip":
        path.write_bytes(data[:100] + bytes([data[100] ^ 1]) + data[101:])
    elif damage == "missing":
        path.unlink()
    elif damage == "extra":
        (path.parent / "partial").touch()
    elif damage == "wrong-key":
        other = c.write(
            ROWS, source_sha256="c" * 64, pipeline_sha256=KEY["pipeline_sha256"]
        )
        path.unlink()
        shutil.copy(other.path, path.parent / other.path.name)
    else:
        data = b"bad IPC"
        if damage == "invalid-value":
            invalid = pa.Table.from_pylist(
                [dict(ROWS[0], confidence=1.5)], schema=original.table.schema
            )
            buf = pa.BufferOutputStream()
            with pa.ipc.new_file(buf, invalid.schema) as writer:
                writer.write_table(invalid)
            data = buf.getvalue().to_pybytes()
        path.unlink()
        (path.parent / (hashlib.sha256(data).hexdigest() + ".arrow")).write_bytes(data)
    with pytest.raises(CorruptSnapshotError):
        c.open(**KEY)
    with pytest.raises(CorruptSnapshotError):
        c.write(ROWS, **KEY)
    assert original.table.to_pylist() == ROWS


def test_concurrent_same_and_conflicting_writers(tmp_path):
    c = Catalog(tmp_path)

    def save(rows):
        try:
            return c.write(rows, **KEY).table.to_pylist()
        except FileExistsError:
            return None

    choices = [ROWS, ROWS[::-1]] * 10
    with ThreadPoolExecutor(4) as pool:
        outcomes = list(pool.map(save, choices))
    winner = c.open(**KEY).table.to_pylist()
    assert winner in choices
    assert outcomes == [winner if rows == winner else None for rows in choices]
    assert len(list(tmp_path.iterdir())) == 1


def test_interrupted_publish_leaves_no_entry(tmp_path, monkeypatch):
    def fail(fd):
        raise OSError("injected sync failure")

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", fail)
        with pytest.raises(OSError):
            Catalog(tmp_path).write(ROWS, **KEY)
    assert not list(tmp_path.iterdir())
    assert Catalog(tmp_path).write(ROWS, **KEY).table.to_pylist() == ROWS
