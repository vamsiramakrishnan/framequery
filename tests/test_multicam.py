"""Use irregular PTS to distinguish nearest alignment from positional sampling."""

import pytest
import torch
from framequery.multicam import CameraWindow, MultiCameraPlan
from torchcodec import FrameBatch


class Camera:
    def __init__(self, clock, value):
        self.clock = clock
        self.value = value
        self.calls = []

    def __len__(self):
        return len(self.clock)

    def get_frames_at(self, ids):
        self.calls.append(ids)
        t = torch.tensor(self.clock, dtype=torch.float64)[ids]
        return FrameBatch(
            (torch.tensor(ids, dtype=torch.uint8) + self.value)
            .reshape(-1, 1, 1, 1)
            .expand(-1, 2, 2, 3),
            t,
            torch.full_like(t, 0.25),
        )


@pytest.mark.parametrize("budget", [1, 2, 16])
def test_paired_windows_route_by_identity_and_preserve_time_order(budget):
    clocks = {
        ("a", "high"): [0, 0.25, 0.75, 1],
        ("a", "left"): [0, 0.5, 0.75],
        ("b", "high"): [0.125, 0.375, 0.75],
    }
    readers = {
        key: Camera(clock, i * 10) for i, (key, clock) in enumerate(clocks.items())
    }
    q = CameraWindow("a", ["left", "high"], [1, 0.375, 0.25, 1])
    plan = MultiCameraPlan(
        clocks,
        [
            q,
            CameraWindow("b", ["high"], [0.75]),
            CameraWindow("a", ["high", "left"], [0.75]),
            q,
        ],
        tolerance=0.125,
        batch_size=budget,
        offsets={("a", "left"): 0.25},
    )
    assert plan.requested_frames == 19
    assert plan.unique_frames == 7
    out = plan.read(readers)
    assert [list(r) for r in out] == [
        ["left", "high"],
        ["high"],
        ["high", "left"],
        ["left", "high"],
    ]
    assert out[0]["left"].pts_seconds.tolist() == [0.75, 0, 0, 0.75]
    assert out[0]["high"].data[:, 0, 0, 0].tolist() == [3, 1, 1, 3]
    assert out[1]["high"].data[0, 0, 0, 0].item() == 22
    assert out[2]["left"].data[0, 0, 0, 0] == 11
    assert all(
        len(ids) <= budget for camera in readers.values() for ids in camera.calls
    )
    assert [[i for ids in r.calls for i in ids] for r in readers.values()] == [
        [1, 2, 3],
        [0, 1, 2],
        [2],
    ]
    out[0]["left"].data[0].fill_(0)
    out[0]["left"].pts_seconds[0] = 99
    assert out[0]["left"].data[3, 0, 0, 0] == 12
    assert out[-1]["left"].data[0, 0, 0, 0] == 12
    assert out[-1]["left"].pts_seconds[0] == 0.75
    assert plan.read(readers)[0]["left"].pts_seconds[0] == 0.75


@pytest.mark.parametrize(
    "clock,t,eps",
    [
        ([], 0, 0),
        ([0, 0], 0, 0),
        ([0, float("nan")], 0, 0),
        ([0, -1], 0, 0),
        ([0, 1], 0.5, 0.49),
        ([0, 1], -1, 0),
        ([0, 1], float("inf"), 0),
        ([0, 1], 0, -1),
        ([0, 1], 0, float("nan")),
    ],
)
def test_reject_unalignable_inputs(clock, t, eps):
    with pytest.raises(ValueError):
        MultiCameraPlan(
            {("e", "c"): clock}, [CameraWindow("e", ["c"], [t])], tolerance=eps
        )


def test_ties_drift_and_missing_sources():
    q = CameraWindow("e", ["c"], [0.5])
    plan = MultiCameraPlan({("e", "c"): [0, 1]}, [q], tolerance=0.5)
    assert plan.read({("e", "c"): Camera([0, 1], 0)})[0]["c"].pts_seconds.tolist() == [
        0
    ]
    with pytest.raises(ValueError, match="drift"):
        plan.read({("e", "c"): Camera([0.125, 1], 0)})
    with pytest.raises(ValueError, match="length"):
        plan.read({("e", "c"): Camera([0, 1, 2], 0)})
    with pytest.raises(KeyError):
        plan.read({})
    with pytest.raises(KeyError):
        MultiCameraPlan({}, [q], tolerance=0)
    with pytest.raises(ValueError):
        MultiCameraPlan({}, [CameraWindow("e", ["x", "x"], [0])], tolerance=0)
    assert MultiCameraPlan({}, [], tolerance=0).read({}) == []


@pytest.mark.parametrize("budget", [1, 64])
def test_shared_projection_and_materialization(budget):
    key = ("ep", "camera")
    window = CameraWindow("ep", ["camera"], [0.25, 0.5, 0.25])
    cam = Camera([0, 0.25, 0.5], 2)
    seen = []

    def project(k, data):
        assert k == key
        seen.extend(data[:, 0, 0, 0].tolist())
        return data.permute(0, 3, 1, 2).float() / 2

    plan = MultiCameraPlan(
        {key: cam.clock}, [window, window], tolerance=0, batch_size=budget
    )
    replay = plan.materialize({key: cam}, transform=project)
    result = replay()
    assert result[0]["camera"].data[:, 0, 0, 0].tolist() == [1.5, 2, 1.5]
    result[0]["camera"].data.zero_()
    assert result[1]["camera"].data[:, 0, 0, 0].tolist() == [1.5, 2, 1.5]
    assert replay()[0]["camera"].data[:, 0, 0, 0].tolist() == [1.5, 2, 1.5]
    assert seen == [3, 4] and sum(map(len, cam.calls)) == 2
    with pytest.raises(ValueError, match="Transform"):
        plan.read({key: cam}, transform=lambda k, x: x[:0])
