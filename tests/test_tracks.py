"""Persistence, ranking and association checks independent of model inference."""

import json

import numpy as np
import pytest
from framequery.tracks import Observation, TrackIndex


def obs(frame=0, vector=(1, 0), *, x=0, label="tote", time=None):
    return Observation(
        frame, frame * 20 if time is None else time, label, (x, 0, x + 10, 10), vector
    )


@pytest.fixture
def index(tmp_path):
    return TrackIndex(tmp_path / "index.db", model="camera-v1")


def test_atomic_replay_is_independent_of_input_order(index):
    rows = [obs(), obs(1, x=1), obs(2, x=2), obs(21, x=2)]
    index.publish("a", "cam", rows, max_gap_us=30)
    db = TrackIndex(index.path, model=index.model)
    db.publish("a", "cam", reversed(rows), max_gap_us=30)
    found = db.search([1, 0])
    assert [r["frame"] for r in found] == [0, 21]
    assert [r["frame"] for r in index.observations(found[0]["track_id"])] == [0, 1, 2]
    assert db.observations(found[0]["track_id"], source_ids=[]) == []
    with pytest.raises(ValueError, match="already published"):
        db.publish("a", "cam", rows, max_gap_us=40)
    assert json.loads(json.dumps(index.search([1, 0]))) == found


def test_rejects_bad_times_without_half_written_tracks(index):
    for rows in [[obs(), obs(1, time=0)], [obs(), obs(1), obs(1, time=21)]]:
        with pytest.raises(ValueError, match="timestamp"):
            index.publish("a", "cam", rows)
    index.publish("a", "cam", [obs(2)])
    assert [r["frame"] for r in index.search([1, 0])] == [2]


def test_camera_and_class_boundaries(index):
    index.publish("a", "cam", [obs(), obs(1, label="bin"), obs(2, x=8)])
    index.publish("b", "cam", [obs(1)])
    assert len(index.search([1, 0])) == 4
    assert len(index.search([1, 0], label="tote", source_ids=["a"])) == 2
    assert index.search([1, 0], source_ids=[]) == []
    assert (
        index.search([1, 0], start_us=20, end_us=40, label="tote")[0]["source_id"]
        == "b"
    )
    assert index.search([1, 0], start_us=41) == []
    assert (
        index.links(index.search([1, 0])[0]["track_id"], max_gap_us=100, min_score=0)
        == []
    )


def test_mutual_best_abstains_on_iou_ties(index):
    index.publish("a", "cam", [obs(x=0), obs(x=2), obs(1, x=1)])
    index.publish("b", "cam", [obs(x=1), obs(1, x=0), obs(1, x=2)])
    assert len(index.search([1, 0], k=10)) == 6


def test_ambiguity_scope_and_clock(index):
    index.publish("high", "cam", [obs()])
    index.publish(
        "wrist", "left", [obs(1), obs(1, (1, 0.1), x=20), obs(1, label="bin")]
    )
    index.publish("third", "right", [obs(1, (0, 1))])
    track_id = index.search([1, 0], source_ids=["high"])[0]["track_id"]

    def links(**kwargs):
        return index.links(track_id, max_gap_us=20, min_score=0.9, **kwargs)

    assert index.links(track_id, max_gap_us=19, min_score=0.8) == []
    assert links(source_ids=["wrist"]) == []
    assert links(source_ids=["high"]) == []
    above = links()
    assert len(above) == 2 and all(h["status"] == "ambiguous" for h in above)
    assert above[0]["score"] == 1 and above[0]["camera"] == "left"
    assert above[0]["time_us"] - above[0]["anchor_time_us"] == 20
    separated = links(margin=0.001)
    assert len(separated) == 1 and separated[0]["status"] == "candidate"


def test_verify_precedes_top_k_and_can_retry_same_track(index):
    index.publish("a", "cam", [obs(), obs(1, (0.9, 0.1)), obs(2, (0, 1), x=40)])

    def verify(hit):
        hit["bbox"].clear()
        return hit["frame"] > 0

    hits = index.search([1, 0], k=1, verify=verify)
    assert hits[0]["frame"] == 1 and hits[0]["bbox"] == [0, 0, 10, 10]
    assert index.search([1, 0], verify=lambda h: False) == []


def test_exact_cosine_against_numpy(index):
    rng = np.random.default_rng(385)
    matrix = rng.normal(size=(33, 17))
    index.publish(
        "source", "cam", [obs(i, v) for i, v in enumerate(matrix)], max_gap_us=0
    )
    for q in rng.normal(size=(9, 17)):
        expected = matrix @ q / (np.linalg.norm(q) * np.linalg.norm(matrix, axis=1))
        ids = np.argsort(-expected)[:7]
        rows = index.search(q, k=7)
        assert [r["frame"] for r in rows] == list(ids)
        np.testing.assert_allclose(
            [r["score"] for r in rows], expected[ids], atol=1e-14
        )


def test_model_and_vector_width_isolation(index):
    index.publish("a", "cam", [obs()])
    with pytest.raises(ValueError, match="dimensions"):
        index.publish("b", "cam", [obs(0, (0, 1, 2))])
    with pytest.raises(ValueError, match="dimensions"):
        index.search([1, 0, 0])
    other = TrackIndex(index.path, model="other")
    assert other.search([1, 0, 0]) == []
    other.publish("a", "cam", [obs(0, (0, 1, 2))])
    assert other.observations(index.search([1, 0])[0]["track_id"]) == []


@pytest.mark.parametrize(
    "bad", [[], [0, 0], [1, float("inf")], [float("nan"), 0], [1, False]]
)
def test_reject_invalid_embedding(index, bad):
    with pytest.raises(ValueError):
        index.publish("a", "cam", [obs(0, bad)])
    with pytest.raises(ValueError):
        index.search(bad)


def test_invalid_parameters(index):
    for kwargs in ({"k": 0}, {"start_us": 2, "end_us": 2}, {"start_us": -1}):
        with pytest.raises(ValueError):
            index.search([1, 0], **kwargs)
    with pytest.raises(ValueError):
        index.publish("a", "cam", [obs()], min_iou=0)
    with pytest.raises(ValueError):
        index.links("x", max_gap_us=10, min_score=3)
    with pytest.raises(TypeError):
        index.search([1, 0], source_ids="unscoped")


def test_extreme_vector_magnitudes(index):
    index.publish("a", "cam", [obs(vector=(5e-324, 5e-324))])
    assert index.search([1.5e308, 0])[0]["score"] == pytest.approx(2**-0.5)
    assert index.search([1.5e308, 1.5e308])[0]["score"] == pytest.approx(1.0)


def test_temporal_scope_applies_to_anchor_and_candidate(index):
    index.publish("north", "cam1", [obs()])
    index.publish("east", "cam2", [obs(1)])
    track = index.search([1, 0], source_ids=["north"])[0]["track_id"]
    assert index.observations(track, start_us=1) == []
    assert index.observations(track, source_ids=["north"], end_us=1)[0]["time_us"] == 0
    config = {"max_gap_us": 20, "min_score": 0.9, "source_ids": ["north", "east"]}
    assert index.links(track, **config, end_us=20) == []
    assert index.links(track, **config, start_us=1) == []
    assert index.links(track, **config, start_us=0, end_us=21)[0]["time_us"] == 20
