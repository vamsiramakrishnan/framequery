"""Exact, windowed investigations over deterministic frame-local scores."""

from __future__ import annotations

import itertools
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from threading import RLock

from ._native import probe_waves
from ._native import sequences as _sequences
from .adaptive import AdaptiveReader
from .execution import _integer, _take


def _finite(x):
    if isinstance(x, Integral):
        return int(x)
    if not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError("Expected a finite real score")
    # Promote NumPy scalar scores just as ndarray.tolist() would. Otherwise
    # comparing an int to np.float64 can round the int before comparison.
    return x.item() if hasattr(x, "item") else x


@dataclass(frozen=True, eq=False, slots=True)
class Signal:
    """One immutable evaluator. Share this object to reuse scores across thresholds.

    A pixel evaluator takes NCHW uint8 CPU frames. A metadata evaluator takes a
    tuple of display IDs. Both return one number per row, or None for unknown.
    The evaluator must be deterministic, read-only and batch independent.
    """

    name: str
    evaluate: Callable
    pixels: bool = True
    cost: float = 1.0

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not callable(self.evaluate)
        ):
            raise ValueError("Expected a signal name and callable")
        if type(self.pixels) is not bool or _finite(self.cost) <= 0:
            raise ValueError("Invalid signal kind or cost")

    @classmethod
    def series(cls, name, values):
        """Snapshot one finite numeric reading per display ID on an aligned clock.

        For sparse or missing readings use a metadata callback returning None.
        """
        import numpy as np

        data = np.array(values, copy=True)
        if (
            data.ndim != 1
            or data.dtype.kind not in "fiub"
            or not np.isfinite(data).all()
        ):
            raise ValueError("Expected a complete numeric series")
        data.setflags(write=False)
        return cls(name, _Series(data), pixels=False)

    @classmethod
    def patch(cls, name, mask, *, size, stride=1, cost=1.0):
        """Maximum true pixel count in any aligned (height, width) patch.

        The caller supplies a boolean NHW mask function. Test numeric counts,
        including partial coverage, without prescribing a palette or a class.
        Only full patches starting at multiples of stride are considered.
        """
        import torch
        from torch.nn.functional import pad

        height, width = size
        if not callable(mask) or any(
            type(x) is not int or x < 1 for x in (height, width, stride)
        ):
            raise ValueError("Expected a mask callback and positive integer geometry")

        def count(rgb):
            field = mask(rgb)
            if (
                not isinstance(field, torch.Tensor)
                or field.dtype != torch.bool
                or field.shape != (len(rgb), *rgb.shape[-2:])
            ):
                raise ValueError("Expected a boolean mask per image")
            if height > field.shape[1] or width > field.shape[2]:
                raise ValueError("Patch larger than the image")
            # Two 1-D prefix differences. Subsample rows before summing columns.
            rows = pad(field.cumsum(1), (0, 0, 1, 0))
            stripes = rows[:, height::stride] - rows[:, :-height:stride]
            columns = pad(stripes.cumsum(2), (1, 0))
            return (columns[:, :, width::stride] - columns[:, :, :-width:stride]).amax(
                (1, 2)
            )

        return cls(name, count, cost=cost)

    def at_least(self, value, *, pass_rate=0.5):
        return Condition(self, value, pass_rate, True)

    def below(self, value, *, pass_rate=0.5):
        return Condition(self, value, pass_rate, False)


@dataclass(frozen=True, slots=True)
class _Series:
    data: object

    def __call__(self, ids):
        return self.data.take(ids)


@dataclass(frozen=True, slots=True)
class Condition:
    signal: Signal
    threshold: float
    pass_rate: float
    inclusive: bool

    def __post_init__(self):
        if not isinstance(self.signal, Signal) or type(self.inclusive) is not bool:
            raise ValueError("Invalid condition")
        object.__setattr__(self, "threshold", _finite(self.threshold))
        if not 0 <= _finite(self.pass_rate) <= 1:
            raise ValueError("Invalid pass probability")


@dataclass(frozen=True, slots=True)
class Outcome:
    """One tuple per input window, in submission order. Check complete before asserting absence."""

    matches: tuple[tuple[int, ...], ...]
    unresolved: tuple[tuple[int, ...], ...]
    evaluated: tuple[tuple[str, int], ...]
    pixel_frames: int

    @property
    def complete(self):
        return not any(self.unresolved)


def _plan(conditions, combine):
    if not conditions or not all(isinstance(c, Condition) for c in conditions):
        raise ValueError("Supply at least one signal condition")
    if combine not in ("and", "or"):
        raise ValueError("Expected 'and' or 'or'")

    def key(c):
        stop = (1 - c.pass_rate) if combine == "and" else c.pass_rate
        return c.signal.pixels, c.signal.cost / stop if stop else math.inf

    return sorted(dict.fromkeys(conditions), key=key)


def sequences(stages, max_gap):
    """Earliest complete, strictly forward chain per start. Gap in display frames per step."""
    rows = [[_integer(i) for i in stage] for stage in stages]
    if any(i < 0 for row in rows for i in row) or _integer(max_gap) < 1:
        raise ValueError("Expected nonnegative IDs and a positive gap")
    return _sequences(rows, max_gap)


def _lookup(groups, order, accept, mode):
    """Dense columns are already resident. Skip the scalar LRU and Python per-row dispatch."""
    import numpy as np

    mask = None
    for c in order:
        # Compare using the same scalar promotion as a Python numeric callback.
        data = c.signal.evaluate.data
        if abs(c.threshold) >= 2**53 or (
            data.dtype.kind in "iu" and data.dtype.itemsize >= 8
        ):
            data = data.astype(object)
        elif data.dtype.kind == "f" and data.dtype.itemsize < 8:
            data = data.astype(np.float64)
        test = data >= c.threshold if c.inclusive else data < c.threshold
        if mask is None:
            mask = test
        elif accept:
            mask |= test
        else:
            mask &= test
    answers = []
    for window in groups:
        if not window:
            answers.append(())
            continue
        if isinstance(window, range):
            hits = np.flatnonzero(mask[window.start : window.stop]) + window.start
        else:
            ids = np.asarray(window, dtype=np.intp)
            hits = ids[mask[ids]]
        answers.append(tuple((hits if mode == "all" else hits[:1]).tolist()))
    return Outcome(
        tuple(answers),
        ((),) * len(groups),
        tuple((s.name, 0) for s in dict.fromkeys(c.signal for c in order)),
        0,
    )


def _schedule(groups, state, cold, mode, ranks, budget, schedule, batch_size):
    if mode == "all":
        return [[(i, ()) for i in sorted(cold)]]
    candidates = []
    for window in groups:
        pending = []
        for i in window:
            if state[i] is True:
                if mode == "any":
                    pending.clear()
                break
            if i in cold:
                pending.append(i)
        candidates.append(pending)

    waves = probe_waves(candidates, ranks)
    # Scattered rounds can repeatedly seek backwards through the same
    # GOPs. For earliest-match reads without a budget, visit candidates
    # monotonically, stopping finished windows at each batch boundary.
    if (
        mode == "first"
        and budget is None
        and schedule == "auto"
        and any(a[-1][0] > b[0][0] for a, b in itertools.pairwise(waves))
    ):
        linear = sorted(probe for wave in waves for probe in wave)
        waves = [linear[j : j + batch_size] for j in range(0, len(linear), batch_size)]
    return waves


def _results(groups, state, mode):
    matches, unresolved = [], []
    for window in groups:
        yes, missing = [], []
        for i in window:
            if state[i] is None:
                missing.append(i)
            elif state[i]:
                if mode == "any":
                    missing.clear()
                if mode != "first" or not missing:
                    yes.append(i)
                if mode != "all":
                    break
        matches.append(tuple(yes))
        unresolved.append(tuple(missing))
    return tuple(matches), tuple(unresolved)


class Optimizer:
    """One immutable recording and a bounded, in-memory score cache.

    Use Session.optimize to inherit the batch size. Instantiate a fresh
    signal after changing preprocessing, weights, prompts or telemetry.
    """

    def __init__(
        self,
        path,
        *,
        batch_size=12,
        cache_bytes=32 << 20,
        max_scores=65536,
        region=None,
        threads=2,
    ):
        if (
            type(batch_size) is not int
            or batch_size < 1
            or type(max_scores) is not int
            or max_scores < 0
        ):
            raise ValueError("Invalid batch size or score limit")
        self._reader = AdaptiveReader(
            path,
            region=region,
            cache_bytes=cache_bytes,
            threads=threads,
            prefetch=False,
        )
        self._batch = batch_size
        self._capacity = max_scores
        self._scores = OrderedDict()
        self._lock = RLock()

    @property
    def reader(self):
        """Retrieve evidence with exact RGB, PTS and durations in NHWC order."""
        return self._reader

    def explain(self, *conditions, combine="and"):
        """Physical order on cache misses. Metadata precedes decode, then cost per expected stop."""
        return tuple(c.signal.name for c in _plan(conditions, combine))

    def find(
        self,
        windows,
        *conditions,
        mode="any",
        combine="and",
        priority=None,
        max_frames=None,
        schedule="auto",
    ):
        """Find any one, the earliest or all matching IDs in each display-ID set.

        A ranking only changes the order of existential probes. max_frames
        limits fresh pixel evaluations across the entire call. Missing scores
        and unevaluated candidates remain explicit until logically irrelevant.
        schedule="wave" prefers fewer evaluations over monotone first-match reads.
        """
        if schedule not in ("auto", "wave"):
            raise ValueError("Expected auto or wave")
        if mode not in ("any", "first", "all") or (
            priority is not None and mode != "any"
        ):
            raise ValueError("Expected any, first or all. Only any accepts a ranking")
        if max_frames is not None and (type(max_frames) is not int or max_frames < 0):
            raise ValueError("Invalid frame budget")
        order = _plan(conditions, combine)

        def index(x):
            i = _integer(x)
            if not 0 <= i < len(self.reader):
                raise IndexError("Display index outside video")
            return i

        groups = []
        for window in windows:
            if isinstance(window, range) and window.step == 1:
                if window:
                    index(window.start)
                    index(window.stop - 1)
                groups.append(window)
            else:
                groups.append(sorted(set(map(index, window))))
        for c in order:
            if isinstance(c.signal.evaluate, _Series) and len(
                c.signal.evaluate.data
            ) != len(self.reader):
                raise ValueError("Series and recording lengths differ")
        ranks = None
        if mode == "any":
            ranks = (
                {}
                if priority is None
                else {index(i): float(_finite(p)) for i, p in priority.items()}
            )
        with self._lock:
            self.reader._check()
            result = self._search(
                groups, order, combine == "or", mode, ranks, max_frames, schedule
            )
            self.reader._check()
            return result

    def _search(self, groups, order, accept, mode, ranks, budget, schedule):
        if all(isinstance(c.signal.evaluate, _Series) for c in order):
            return _lookup(groups, order, accept, mode)
        ids = sorted({i for window in groups for i in window})
        signals = dict.fromkeys(c.signal for c in order)
        counts = dict.fromkeys(signals, 0)
        # A per-call working set also deduplicates observations when the LRU
        # is disabled or smaller than the input. None never enters the LRU.
        values = {s: {} for s in signals}
        for signal in signals:
            row = values[signal]
            for i in ids:
                key = signal, i
                if key in self._scores:
                    row[i] = self._scores[key]
                    self._scores.move_to_end(key)

        def verdict(i):
            unknown = False
            for c in order:
                score = values[c.signal].get(i)
                if score is None:
                    unknown = True
                else:
                    passes = (
                        score >= c.threshold if c.inclusive else score < c.threshold
                    )
                    if passes == accept:
                        return accept
            return None if unknown else not accept

        def compute(s, todo, batch):
            raw = s.evaluate(batch)
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            scores = [None if x is None else _finite(x) for x in raw]
            if len(scores) != len(todo):
                raise ValueError("Expected one score per input")
            counts[s] += len(todo)
            for i, v in zip(todo, scores, strict=True):
                values[s][i] = v
                if self._capacity and v is not None:
                    self._scores[s, i] = v
                    if len(self._scores) > self._capacity:
                        self._scores.popitem(last=False)

        for s in signals:
            if not s.pixels:
                todo = [i for i in ids if i not in values[s] and verdict(i) is None]
                if todo:
                    compute(s, todo, tuple(todo))

        # Check all reusable facts before picking the next expensive witness.
        state = {i: verdict(i) for i in ids}
        cold = {
            i
            for i in ids
            if state[i] is None
            and any(s.pixels and i not in values[s] for s in signals)
        }
        waves = _schedule(
            groups, state, cold, mode, ranks, budget, schedule, self._batch
        )
        used = 0
        done = set()
        for wave in waves:
            if budget is not None and used == budget:
                break
            remaining = [
                (i, owners)
                for i, owners in wave
                if not owners or not done.issuperset(owners)
            ]
            for start in range(0, len(remaining), self._batch):
                stop = (
                    self._batch if budget is None else min(self._batch, budget - used)
                )
                if not stop:
                    break
                chunk = remaining[start : start + stop]
                selected = [i for i, _ in chunk]
                pixels = self.reader.get_frames_at(selected).data.permute(0, 3, 1, 2)
                used += len(chunk)
                for s in signals:
                    if not s.pixels:
                        continue
                    offsets = [
                        j
                        for j, i in enumerate(selected)
                        if i not in values[s] and verdict(i) is None
                    ]
                    if offsets:
                        compute(
                            s, [selected[j] for j in offsets], _take(pixels, offsets)
                        )
                for i, owners in chunk:
                    state[i] = verdict(i)
                    if state[i] is True:
                        done.update(owners)

        matches, unresolved = _results(groups, state, mode)
        return Outcome(
            matches,
            unresolved,
            tuple((s.name, n) for s, n in counts.items()),
            used,
        )
