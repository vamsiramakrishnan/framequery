"""Independent differential oracle over odd-size RGB, time boundaries and ties."""

import numpy as np
import pytest
from framequery import PyramidIndex


@pytest.mark.parametrize(
    "height,width", [(1, 1), (1, 8), (8, 8), (17, 35), (33, 31), (64, 95)]
)
def test_exact_spatial_bounds(height, width):
    data = np.random.default_rng(height * width).integers(
        256, size=(53, height, width, 3), dtype=np.uint8
    )
    data[10:19] = 255
    data[19:26] = 0
    data[32] = data[52] = data[1]
    index = PyramidIndex(data.tobytes(), width, height)
    assert index.index_bytes > 0
    for i in [0, 1, 14, 16, 17, 23, 30, 34, 52]:
        d = np.abs(data.astype(np.int16) - data[i]).sum(axis=(1, 2, 3))
        for k, radius in [(1, 0), (3, 2), (5, 12), (80, 32), (1, 53)]:
            expected = sorted(
                (int(dist), j) for j, dist in enumerate(d) if abs(i - j) > radius
            )[:k]
            got, verified = index.nearest(i, k=k, radius=radius)
            scan, eligible = index.nearest(i, k=k, radius=radius, scan=True)
            assert expected == got == scan
            assert len(got) <= verified <= eligible
            assert eligible == sum(abs(i - j) > radius for j in range(len(data)))


def test_incomplete_and_bad_queries():
    for pixels, w, h in [
        (b"", 1, 1),
        (b"x", 1, 1),
        (b"abc", 1, 0),
        (b"a", 2**32 - 1, 2**32 - 1),
    ]:
        with pytest.raises((ValueError, OverflowError)):
            PyramidIndex(pixels, w, h)
    idx = PyramidIndex(b"abc", 1, 1)
    for args in [(1, 1), (0, 0)]:
        with pytest.raises(ValueError):
            idx.nearest(*args)
    assert idx.nearest(0) == ([], 0)
