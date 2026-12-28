"""Check native routing, tensor sharing, conservative device gates and real decoder I/O."""

import functools
import io
import operator
import random
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch
from framequery.execution import (
    Consumer,
    _verify_device,
    decode_batch,
    iter_shared,
    open_decoder,
    run_shared,
)


class Source:
    def __init__(self, n=20):
        self.n = n
        self.calls = []

    def __len__(self):
        return self.n

    def get_frames_at(self, ids):
        self.calls.append(ids)
        rgb = (
            torch.tensor(ids, dtype=torch.uint8)[:, None, None, None]
            .expand(-1, 2, 5, 3)
            .contiguous()
        )
        return SimpleNamespace(
            data=rgb.permute(0, 3, 1, 2), pts_seconds=torch.tensor(ids) / 4
        )


def px(x):
    return x[:, 0, 0, 0]


def test_request_order_duplicates_transform_scope_and_no_global_state():
    decoder = Source()
    calls = []

    def preprocess(x):
        assert torch.is_inference_mode_enabled()
        assert x.is_contiguous(memory_format=torch.channels_last)
        calls.extend(px(x).tolist())
        return px(x).float() + 1

    jobs = {
        "a": Consumer([6, 0, 2, 0, 6], lambda x: x + 1, preprocess),
        "b": Consumer([1, 2, 6, 1], lambda x: list(x * 2), preprocess),
        "c": Consumer([3], lambda x: {"p": px(x), "q": px(x) + 1}),
        "empty": Consumer([], px),
    }
    got = run_shared(decoder, jobs, batch_size=3)
    assert decoder.calls == [[0, 1, 2], [3, 6]]
    assert calls == [0, 1, 2, 6]
    assert got == {
        "a": [8, 2, 4, 2, 8],
        "b": [4, 6, 14, 4],
        "c": [{"p": 3, "q": 4}],
        "empty": [],
    }
    run_shared(decoder, jobs, batch_size=3)
    assert calls == [0, 1, 2, 6] * 2


def test_no_mutation_leaks_across_models_or_transforms():
    def inplace(x):
        return x.add_(5)

    jobs = {
        "first": Consumer([1, 2], lambda x: px(x.zero_()), inplace),
        "second": Consumer([2, 1], px, inplace),
        "third": Consumer([2, 1], px),
    }
    assert run_shared(Source(), jobs) == {
        "first": [0, 0],
        "second": [7, 6],
        "third": [2, 1],
    }


def test_transform_identity_not_equality():
    class Transform:
        __hash__ = None

        def __init__(self, v):
            self.v = v

        def __eq__(self, other):
            return True

        def __call__(self, x):
            return x + self.v

    jobs = {str(k): Consumer([0, 1], px, Transform(k)) for k in [1, 2]}
    assert run_shared(Source(), jobs) == {"1": [1, 2], "2": [2, 3]}


@pytest.mark.parametrize("batch_size", [1, 2, 5, 20])
def test_stream_bounded_random_duplicate_routes(batch_size):
    rng = random.Random(200)
    decoder = Source()
    jobs = {"many": Consumer([4] * 45, px)}
    for k in range(3):
        jobs[str(k)] = Consumer([rng.randrange(20) for _ in range(31)], px)
    seen = set()
    assert not torch.is_inference_mode_enabled()
    for b in iter_shared(decoder, jobs, batch_size=batch_size):
        assert not torch.is_inference_mode_enabled()
        assert 0 < len(b.data) <= batch_size
        assert b.data.tolist() == list(b.indices)
        assert (b.pts_seconds * 4).tolist() == list(b.indices)
        for pos, idx in zip(b.positions, b.indices, strict=True):
            assert jobs[b.name].indices[pos] == idx
            assert (b.name, pos) not in seen
            seen.add((b.name, pos))
    assert len(seen) == sum(len(c.indices) for c in jobs.values())
    assert all(0 < len(call) <= batch_size for call in decoder.calls)
    assert functools.reduce(operator.iadd, decoder.calls, []) == sorted(
        {i for job in jobs.values() for i in job.indices}
    )


def test_empty_plan_does_not_open_missing_source():
    assert run_shared("/missing", {}) == {}
    assert run_shared("/missing", {"empty": Consumer([], px)}) == {"empty": []}


@pytest.mark.parametrize(
    ("ids", "limit", "error"),
    [
        ([0, 20], 1, IndexError),
        ([-1], 1, IndexError),
        ([False], 1, TypeError),
        ([1.25], 1, TypeError),
        ([1], 0, ValueError),
        ([0], True, TypeError),
        ([1], 1.2, TypeError),
    ],
)
def test_invalid_requests_do_no_decode(ids, limit, error):
    source = Source()
    with pytest.raises(error):
        run_shared(source, {"x": Consumer(ids, px)}, batch_size=limit)
    assert not source.calls


@pytest.mark.parametrize(
    "model",
    [lambda x: x[0, 0, 0, 0], lambda x: x[:1], lambda x: {"bad": x[:1]}, lambda x: [1]],
)
def test_reject_truncation(model):
    with pytest.raises(ValueError, match="Model"):
        run_shared(Source(), {"a": Consumer([0, 1], model)})


def test_check_input_contract():
    with pytest.raises(ValueError, match="Transform"):
        run_shared(Source(), {"a": Consumer([1, 2], px, lambda x: x[:1])})
    with pytest.raises(ValueError, match="NCHW"):
        decode_batch(
            SimpleNamespace(
                get_frames_at=lambda _: SimpleNamespace(data=torch.ones(1, 2, 5, 3))
            ),
            [1],
        )
    with pytest.raises(ValueError, match="timestamp"):
        decode_batch(
            SimpleNamespace(
                get_frames_at=lambda _: SimpleNamespace(
                    data=torch.ones(1, 3, 2, 5), pts_seconds=torch.ones(2)
                )
            ),
            [1],
        )


def test_no_silent_gpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        run_shared(Source(), {"m": Consumer([1], px)}, device="cuda")
    with pytest.raises(ValueError, match="device"):
        open_decoder(Source(), device="meta")


def test_fallback_status_must_be_known_and_negative():
    class Status:
        def __init__(self, known, fallback):
            self.status_known = known
            self.fallback = fallback

        def __bool__(self):
            return self.fallback

    target = torch.device("cuda:0")
    for flag in (None, Status(False, False), Status(True, True)):
        with pytest.raises(RuntimeError, match="Hardware decoding"):
            _verify_device(SimpleNamespace(cpu_fallback=flag), target, target)
    with pytest.raises(RuntimeError, match="expected"):
        _verify_device(Source(), torch.device("cpu"), target)
    _verify_device(SimpleNamespace(cpu_fallback=Status(True, False)), target, target)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_torchcodec_io_and_detections(tmp_path):
    pytest.importorskip("torchcodec")
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=80x64:rate=5",
            "-frames:v",
            "12",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )
    ids = [11, 1, 0, 1, 9]

    def detect(x):
        return [{"first": row[0], "last": row[2]} for row in x]

    for src in (
        path,
        path.read_bytes(),
        io.BytesIO(path.read_bytes()),
        open_decoder(path),
    ):
        got = run_shared(
            src,
            {
                "pixels": Consumer(ids, lambda x: x),
                "objects": Consumer(ids[::-1], detect),
            },
            batch_size=3,
        )
        direct = open_decoder(path).get_frames_at(ids).data
        assert torch.equal(torch.stack(got["pixels"]), direct)
        for i, det in enumerate(reversed(got["objects"])):
            assert torch.equal(det["first"], direct[i, 0]) and torch.equal(
                det["last"], direct[i, 2]
            )
