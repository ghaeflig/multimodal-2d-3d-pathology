import numpy as np

from hist3d.registration.dataset import cap_resolution_schedule

SCHEDULE = [(0, 0.1), (250, 0.25), (450, 0.5)]


def test_small_pair_is_left_unchanged():
    # Largest padded pair of a typical block: 855 x 961 x 247 voxels.
    assert cap_resolution_schedule(SCHEDULE, (855, 961, 247), (523, 663, 203), 50_000_000) is SCHEDULE


def test_large_pair_is_capped_under_the_budget():
    # A flat micro-CT slab against an LSFM node imaged on its edge.
    fixed_size, moving_size = (1035, 1229, 279), (968, 888, 979)
    capped = cap_resolution_schedule(SCHEDULE, fixed_size, moving_size, 50_000_000)

    padded_voxels = np.prod(np.maximum(fixed_size, moving_size), dtype=np.float64)
    assert [epoch for epoch, _ in capped] == [0, 250, 450]
    assert capped[:2] == SCHEDULE[:2]
    assert capped[-1][1] < 0.5
    assert padded_voxels * capped[-1][1] ** 3 <= 50_000_000 * (1 + 1e-9)


def test_entries_no_finer_than_the_previous_one_are_dropped():
    capped = cap_resolution_schedule(SCHEDULE, (2000, 2000, 2000), (10, 10, 10), 1_000_000)

    # The cap is 0.05, below the first scale, so every later entry would only repeat it.
    assert len(capped) == 1
    assert capped[0][0] == 0
    assert np.isclose(capped[0][1], 0.05)
