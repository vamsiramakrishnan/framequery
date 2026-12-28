"""Optimizer contracts checked against exhaustive display-frame searches."""

import itertools
import random
import shutil

import pytest
import torch
from framequery import Condition, Session, Signal, sequences
from test_engine import PTS, video
from torchcodec.decoders import VideoDecoder


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires ffmpeg")
    return video(tmp_path_factory.mktemp("optimizer") / "vfr.mkv")


@pytest.fixture
def opt(clip, tmp_path):
    return Session(tmp_path / "cache", batch_size=3).optimize(clip)


def levels(batch):
    assert tuple(batch.shape[1:]) == (3, 72, 80)
    return [round(v / 56) for v in batch[:, 0, 0, 0].tolist()]


def test_matches_exhaustive_across_batch_boundaries(opt, clip):
    rgb = VideoDecoder(clip, dimension_order="NHWC", num_ffmpeg_threads=1)
    reference = rgb.get_frames_in_range(0, len(PTS))
    for ids in ([9, 6, 9, 0, 11], [6, 11, 3, 9]):
        fb = opt.reader.get_frames_at(ids)
        assert torch.equal(fb.data, reference.data[ids])
        assert fb.pts_seconds.tolist() == [PTS[i] for i in ids]
        assert torch.equal(fb.duration_seconds, reference.duration_seconds[ids])
        fb.data.zero_()
    rng = random.Random(901)
    brightness = Signal("level", levels)
    position = Signal("position", lambda ids: ids, pixels=False)
    for _ in range(30):
        windows = [rng.choices(range(12), k=rng.randrange(20)) for _ in range(6)]
        a, b = rng.randrange(5), rng.randrange(13)
        filters = (
            brightness.at_least(a, pass_rate=0.0),
            position.below(b, pass_rate=1.0),
        )
        for rule, combine in (("and", all), ("or", any)):
            expected = tuple(
                tuple(i for i in sorted(set(w)) if combine((i // 2 % 4 >= a, i < b)))
                for w in windows
            )
            for mode in ("first", "all", "any"):
                result = opt.find(windows, *filters, mode=mode, combine=rule)
                assert result.complete and not any(result.unresolved)
                for hits, truth in zip(result.matches, expected, strict=True):
                    if mode == "any":
                        assert len(hits) == int(bool(truth)) and set(hits) <= set(truth)
                    else:
                        assert hits == (truth[:1] if mode == "first" else truth)


def test_rank_ties_prefer_shared_then_earlier_and_skip_rest(opt):
    group = [[1, 1, 4, 6], [2, 6, 4]]
    hit = Signal("level", levels).at_least(0)
    result = opt.find(group, hit, mode="any", priority={6: 1, 4: 1, 1: 1})
    assert result.matches == ((4,), (4,)) and result.pixel_frames == 1
    # A cached witness resolves any, even if it loses a new ranking.
    reuse = opt.find(group, hit, mode="any", priority={6: 2}, max_frames=0)
    assert reuse.complete and reuse.matches == result.matches
    assert opt.find(group, hit, mode="first").matches == ((1,), (2,))


def test_reuse_only_scores_of_same_signal_and_filter_before_decoding(opt):
    seen = []

    def expensive(batch):
        values = levels(batch)
        seen.extend(values)
        return values

    source = Signal("pixels", expensive, cost=100)
    early = Signal("early", lambda ids: ids, pixels=False).below(4)
    query = [[1, 2, 2, 4], [3, 4, 6]]
    assert opt.find(query, source.at_least(1), early, mode="all").matches == (
        (2,),
        (3,),
    )
    assert sorted(seen) == [0, 1, 1]
    result = opt.find(query, source.below(1), early, mode="all", max_frames=0)
    assert result.complete and result.matches == ((1,), ()) and len(seen) == 3
    other = Signal("pixels", expensive, cost=100)
    assert opt.find([[1]], other.below(1)).pixel_frames == 1
    assert seen[-1] == 0 and len(seen) == 4


@pytest.mark.parametrize("limit", [0, 1])
def test_lru_limits_retained_scores_but_not_per_call_sharing(clip, tmp_path, limit):
    opt = Session(tmp_path).optimize(clip, cache_bytes=0, max_scores=limit)
    value = Signal("level", levels)
    windows = [[0, 0, 1], [1, 0]]
    args = value.at_least(0), value.below(2)
    for expected in (2, 2 - limit):
        result = opt.find(windows, *args, mode="all")
        assert result.matches == ((0, 1), (0, 1))
        assert result.pixel_frames == expected
        assert result.evaluated == (("level", expected),)


def test_cost_order_and_shared_pixel_budget(opt):
    common = Signal("common", levels).at_least(0, pass_rate=0.9)
    rare = Signal("rare", levels).at_least(0, pass_rate=0.1)
    assert opt.explain(common, rare, common) == ("rare", "common")
    assert opt.explain(rare, common, combine="or") == ("common", "rare")
    result = opt.find([[1]], common, rare, max_frames=1)
    assert result.complete and result.matches == ((1,),)
    assert result.evaluated == (("rare", 1), ("common", 1))
    assert result.pixel_frames == 1


def test_unknown_precedence_and_retry(opt):
    missing = {1, 3}
    gate = Signal(
        "maybe", lambda ids: [None if i in missing else 1 for i in ids], pixels=False
    ).at_least(1)
    group = [[3, 2, 1, 1], [2, 3]]
    first = opt.find(group, gate, mode="first")
    assert not first.complete and first.matches == ((), (2,))
    assert first.unresolved[0] and not first.unresolved[1]
    witness = opt.find(group, gate, mode="any")
    assert witness.complete and witness.matches == ((2,), (2,))
    result = opt.find(group, gate, mode="all")
    assert result.unresolved == ((1, 3), (3,)) and not result.complete
    fixed = Signal("fixed", lambda ids: ids, pixels=False)
    veto = opt.find(group, gate, fixed.at_least(10), combine="and", mode="all")
    assert veto.complete and veto.matches == ((), ())
    accept = opt.find(group, gate, fixed.below(10), combine="or", mode="all")
    assert accept.complete and accept.matches == ((1, 2, 3), (2, 3))
    missing.clear()
    assert opt.find(group, gate, mode="first").matches == ((1,), (2,))


def test_per_call_budget_refines_overlapping_windows(opt):
    windows = [[0, 0], [0, 1], [1]]
    positive = Signal("brightness", levels).at_least(0)
    zero = opt.find(windows, positive, mode="all", max_frames=0)
    assert not zero.complete and zero.unresolved == ((0,), (0, 1), (1,))
    one = opt.find(windows, positive, mode="all", max_frames=1)
    assert not one.complete and sum(map(len, one.unresolved)) == 2
    both = opt.find(windows, positive, mode="all", max_frames=1)
    assert both.complete and both.matches == zero.unresolved


@pytest.mark.parametrize("during", [False, True])
def test_replaced_source_invalidates_even_cached_answers(clip, tmp_path, during):
    path = tmp_path / "source.mkv"
    shutil.copyfile(clip, path)
    new = video(tmp_path / "replacement.mkv", still=True)
    opt = Session(tmp_path / "cache").optimize(path)

    def evaluate(batch):
        if during:
            new.replace(path)
        return levels(batch)

    positive = Signal("brightness", evaluate).at_least(0)
    if not during:
        opt.find([[0]], positive)
        new.replace(path)
    with pytest.raises(RuntimeError):
        opt.find([[0]], positive)


@pytest.mark.parametrize("bad", [[], [0, 1], [float("nan")], [float("inf")], ["1"]])
def test_invalid_signal_batch(opt, bad):
    with pytest.raises((ValueError, TypeError)):
        opt.find([[0]], Signal("broken", lambda batch: bad).at_least(0))


def test_invalid_batch_cannot_publish_partial_scores(opt):
    stream = iter(([0, float("nan")], [1, 1]))
    gate = Signal("retry", lambda batch: next(stream)).at_least(1)
    with pytest.raises(ValueError):
        opt.find([[1, 2]], gate, mode="all")
    assert opt.find([[1, 2]], gate, mode="all").matches == ((1, 2),)


def test_reject_invalid_queries_before_scoring(opt):
    hit = Signal("unreachable", lambda batch: pytest.fail("unexpected call")).below(1)
    for args in (
        {"mode": "last"},
        {"combine": "xor"},
        {"max_frames": -1},
        {"priority": {0: 1.0}, "mode": "first"},
        {"priority": {0: float("nan")}, "mode": "any"},
    ):
        with pytest.raises(ValueError):
            opt.find([[0]], hit, **args)
    for i in (-1, 12, True):
        with pytest.raises((IndexError, ValueError, TypeError)):
            opt.find([[i]], hit)


def test_sequences_against_cartesian_oracle():
    rng = random.Random(41)
    for _ in range(120):
        stages = [
            sorted(rng.sample(range(12), rng.randrange(6)))
            for _ in range(rng.randrange(1, 6))
        ]
        gap = rng.randrange(1, 6)
        best = {}
        for path in itertools.product(*stages):
            if all(0 < b - a <= gap for a, b in itertools.pairwise(path)):
                best.setdefault(path[0], list(path))
        assert sequences(stages, gap) == list(best.values())
    for stages, gap in (([], 1), ([[1, 1]], 1), ([[2, 1]], 1), ([[1], [2]], 0)):
        with pytest.raises(ValueError):
            sequences(stages, gap)


def test_vector_scores_and_mixed_filters(opt):
    import numpy as np

    raw = np.arange(12, dtype=np.int8)
    observed = Signal.series("sensor", raw)
    raw[:] = -1
    early = observed.below(4)
    late = observed.at_least(7)
    windows = [range(12), [8, 5, 3, 2], range(4, 7), range(-1, -1)]
    out = opt.find(windows, early, late, combine="or", mode="all")
    assert out.matches == ((0, 1, 2, 3, 7, 8, 9, 10, 11), (2, 3, 8), (), ())
    assert out.complete and not out.pixel_frames
    assert opt.find(windows, early, late).matches == ((),) * 4
    assert opt.reader.stats["decoded_frames"] == 0
    full = opt.find([range(12)], Signal("pixel", levels).at_least(0), early, mode="all")
    assert full.matches == ((0, 1, 2, 3),) and full.pixel_frames == 4
    with pytest.raises(ValueError):
        opt.find([range(12)], Signal.series("partial", [1]).at_least(0))
    for bad in ([1, None], [float("inf")], [[1]]):
        with pytest.raises(ValueError):
            Signal.series("bad", bad)


def test_first_schedule_and_shared_budget(opt):
    groups = [[4, 6, 9], [1, 4, 6], [4, 6], [7, 6, 9]]
    for schedule in ("wave", "auto"):
        outcome = opt.find(
            groups, Signal("pixel", levels).at_least(2), mode="first", schedule=schedule
        )
        assert outcome.complete and outcome.matches == ((4,), (4,), (4,), (6,))
    with pytest.raises(ValueError):
        opt.find(groups, Signal("pixel", levels).at_least(1), schedule="random")


def test_advisory_selectivity_and_zero_cost_hits(opt):
    yes = Signal("yes", lambda x: [1] * len(x), cost=2).at_least(1, pass_rate=1.0)
    no = Signal("no", lambda x: [0] * len(x), cost=1).at_least(1, pass_rate=0.0)
    assert opt.explain(yes, no) == ("no", "yes")
    assert opt.explain(no, yes, combine="or") == ("yes", "no")
    assert opt.find([range(12)], yes, no, mode="all").evaluated == (
        ("no", 12),
        ("yes", 0),
    )
    bad_prior = Condition(no.signal, 1, 1.0, True)
    assert opt.find([range(12)], yes, bad_prior, mode="all", max_frames=0).complete
    assert opt.find([range(12)], yes, no, mode="all", combine="or").matches == (
        tuple(range(12)),
    )


def test_dense_column_preserves_scalar_precision(opt):
    import numpy as np

    for a, b in [
        (np.float64(2**53), 2**53 + 1),
        (np.int64(2**53 + 3), np.float64(2**53 + 4)),
        (np.uint64(2**63 + 1), 2**63 + 2),
        (np.nextafter(np.longdouble(1), np.longdouble(0)), 1),
        (np.float32(1.0), 1.0 + 1.0e-10),
    ]:
        data = np.full(12, a, dtype=type(a))
        column = Signal.series("reading", data)
        for test, expected in [(column.below(b), ((0,),)), (column.at_least(b), ((),))]:
            assert opt.find([[0]], test).matches == expected
            assert (
                opt.find(
                    [[0]],
                    test,
                    Signal("always", lambda ids: ids, pixels=False).at_least(0),
                ).matches
                == expected
            )


@pytest.mark.parametrize(
    "size,stride", [((1, 1), 1), ((5, 6), 2), ((7, 11), 4), ((4, 3), 20)]
)
def test_patch_count_matches_direct_sum(size, stride):
    rng = torch.Generator().manual_seed(137)
    rgb = torch.randint(0, 256, (6, 3, 7, 11), generator=rng, dtype=torch.uint8)
    height, width = size

    def mask(x):
        return x[:, 0] > x[:, 1]

    actual = Signal.patch("contrast", mask, size=size, stride=stride).evaluate(rgb)
    assert actual.tolist() == [
        max(
            int(m[y : y + height, x : x + width].sum())
            for y in range(0, 8 - height, stride)
            for x in range(0, 12 - width, stride)
        )
        for m in mask(rgb)
    ]


def test_patch_validation(opt):
    with pytest.raises(ValueError):
        Signal.patch("missing", lambda x: x[:, 0], size=(4, 0))
    for test in [
        Signal.patch("big", lambda x: x[:, 0] > 1, size=(10, 200)),
        Signal.patch("invalid", lambda x: x[:, 0], size=(1, 1)),
    ]:
        with pytest.raises(ValueError):
            opt.find([[1]], test.at_least(1))


def test_callback_scalar_promotion(opt):
    import numpy as np

    value = Signal("single", lambda ids: [np.float32(1) for i in ids], pixels=False)
    assert opt.find([[0]], value.below(1 + 1e-10)).matches == ((0,),)


def test_unknown_pixel_does_not_certify_later_first(opt):
    score = Signal(
        "missing", lambda pixels: [None if v == 0 else v for v in levels(pixels)]
    )
    out = opt.find([[0, 2]], score.at_least(1), mode="first")
    assert out.matches == ((),) and out.unresolved == ((0,),)
    out = opt.find([[0, 2]], score.at_least(1), mode="any", max_frames=0)
    assert out.matches == ((2,),) and out.complete
