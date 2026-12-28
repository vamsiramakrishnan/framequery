"""Cross-video planning contracts for immutable source versions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from random import Random

import pytest
from framequery.corpus import Corpus, Segment

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

DAY = 86_400_000_000
ROW = Segment("s", "gs://media/s.mp4", "34", "hub", "left", DAY - 1, DAY + 1, 100)


def test_cross_midnight_and_incremental_reopen(tmp_path):
    corpus = Corpus(tmp_path)
    assert corpus.publish([]) == 0
    assert corpus.find("hub", 0, 1) == []
    assert corpus.publish([ROW]) == 1
    [first] = corpus.shards("hub", DAY, 2 * DAY)
    before = first.read_bytes()
    other = replace(
        ROW, source_id="other", generation="35", start_us=DAY, end_us=DAY + 4
    )
    second = replace(other, source_id="second", camera="right")
    assert Corpus(tmp_path).publish(iter([second, other])) == 2
    assert first.read_bytes() == before
    assert corpus.find("hub", DAY, DAY + 1) == [ROW, other, second]
    assert corpus.find("hub", DAY, DAY + 1, ["left", "left"]) == [ROW, other]
    assert corpus.find("hub", DAY + 1, DAY + 2, ["right"]) == [second]
    assert corpus.find("hub", 0, DAY) == [ROW]
    assert not corpus.find("hub", 0, DAY - 1)
    assert not corpus.find("hub", DAY + 4, DAY + 10)
    assert not corpus.find("hub", DAY, DAY + 1, [])


def test_filter_isolation_and_long_overlap(tmp_path):
    corpus = Corpus(tmp_path)
    name = "' OR 1=1 --"
    cross_day = replace(ROW, camera=name, start_us=-1, end_us=DAY * 15)
    extra = replace(cross_day, source_id="b", site=name)
    corpus.publish([extra, cross_day])
    assert corpus.find("hub", DAY * 12, DAY * 14, [name]) == [cross_day]
    assert corpus.find(name, 0, 1) == [extra]
    assert not corpus.find(name, 0, 1, ["left"])
    assert len(corpus.shards(name, 0, 1)) == 1
    with pytest.raises(TypeError):
        corpus.find(name, 0, 1, "right")


def test_predicates_against_bruteforce(tmp_path):
    rng = Random(7281)
    rows = []
    for i in range(800):
        start = rng.randrange(2**54, 2**54 + DAY * 5)
        rows.append(
            replace(
                ROW,
                source_id=str(i),
                site=rng.choice(["a", "b"]),
                camera=rng.choice(["x", "y", "z"]),
                start_us=start,
                end_us=start + rng.randrange(1, DAY * 2),
            )
        )
    corpus = Corpus(tmp_path)
    corpus.publish(rows)
    for _ in range(48):
        start = rng.choice(rows).start_us
        end = start + rng.randint(1, DAY)
        site = rng.choice(["a", "b"])
        cameras = rng.choice([None, ["x"], ["z", "y"], []])
        expected = [
            r
            for r in rows
            if r.site == site
            and (cameras is None or r.camera in cameras)
            and r.start_us < end
            and r.end_us > start
        ]
        assert corpus.find(site, start, end, cameras) == sorted(
            expected, key=lambda r: (r.start_us, r.camera, r.source_id)
        )


def test_duplicate_rolls_back_entire_publication(tmp_path):
    corpus = Corpus(tmp_path)
    corpus.publish([ROW])
    other = replace(ROW, source_id="other")
    with pytest.raises(ValueError, match="Duplicate"):
        corpus.publish([other, replace(ROW, generation="35")])
    with pytest.raises(ValueError, match="Duplicate"):
        corpus.publish([other, other])
    assert corpus.find("hub", 0, DAY) == [ROW]
    assert corpus.publish([other]) == 1


def test_write_failure_releases_ids_and_leaves_no_partial_shards(tmp_path, monkeypatch):
    import framequery.corpus as module

    corpus = Corpus(tmp_path)
    other = replace(ROW, source_id="other", site="z")
    write = module._write

    def fail_after_one(path, rows):
        if rows == [other]:
            raise OSError("out of space")
        return write(path, rows)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_write", fail_after_one)
        with pytest.raises(OSError):
            corpus.publish([ROW, other])
    assert not list(tmp_path.rglob("*.parquet"))
    assert not corpus.find("hub", DAY, DAY + 1)
    assert corpus.publish([ROW, other]) == 2


def test_competing_publishers_have_a_single_winner(tmp_path):
    corpus = Corpus(tmp_path)

    def publish(i):
        try:
            return corpus.publish([replace(ROW, generation=str(i))])
        except ValueError:
            return 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(publish, range(8))) == 1
        result = list(pool.map(lambda _: corpus.find("hub", DAY, DAY + 1), range(4)))
    assert len(result[0]) == 1 and all(r == result[0] for r in result)


def test_missing_or_truncated_part_fails_closed(tmp_path):
    corpus = Corpus(tmp_path)
    corpus.publish([ROW, replace(ROW, site="west", source_id="west")])
    [path] = corpus.shards("west", DAY, DAY + 1)
    path.write_bytes(b"")
    assert corpus.find("hub", DAY, DAY + 1) == [ROW]
    with pytest.raises(ValueError):
        corpus.find("west", DAY, DAY + 1)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        corpus.find("west", DAY, DAY + 1)


@pytest.mark.parametrize(
    "fields",
    [
        {"start_us": DAY + 1},
        {"site": ""},
        {"generation": ""},
        {"uri": None},
        {"end_us": 2**63},
        {"start_us": False},
        {"size_bytes": -1},
    ],
)
def test_reject_invalid_manifest_fields(fields):
    with pytest.raises(ValueError):
        replace(ROW, **fields)


def test_executor_preserves_global_order_and_filters(tmp_path):
    corpus = Corpus(tmp_path)
    rows = [
        replace(ROW, source_id="first", start_us=0),
        replace(ROW, source_id="hidden", camera="right"),
        replace(ROW, source_id="y", start_us=DAY),
        replace(ROW, source_id="x", start_us=DAY),
    ]
    for row in rows:
        corpus.publish([row])
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = corpus.find("hub", DAY, DAY + 1, ["left"], executor=pool)
    assert actual == [rows[0], rows[3], rows[2]]


def test_result_cap_rejects_partial_answers_including_across_workers(tmp_path):
    corpus = Corpus(tmp_path)
    corpus.publish([ROW, replace(ROW, source_id="other")])
    corpus.publish([replace(ROW, source_id="later", camera="right")])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for worker in (None, pool):
            for limit in (1, 2):
                with pytest.raises(ValueError, match="Narrow"):
                    corpus.find("hub", DAY, DAY + 1, executor=worker, max_results=limit)
            assert (
                len(
                    corpus.find(
                        "hub", DAY, DAY + 1, ["left"], executor=worker, max_results=2
                    )
                )
                == 2
            )
        with pytest.raises(ValueError, match="max_results"):
            corpus.find("hub", DAY, DAY + 1, max_results=False)
