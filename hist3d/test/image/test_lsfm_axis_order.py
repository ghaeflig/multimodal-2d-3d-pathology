import pytest

from hist3d.image.lsfm import LSFMVolume


def make_volume(per_channel_zarr, params=None):
    """Build an LSFMVolume without touching any data, to exercise its axis bookkeeping alone."""
    volume = LSFMVolume.__new__(LSFMVolume)
    volume.per_channel_zarr = per_channel_zarr
    volume.params = params if params is not None else {"registration": {}}
    return volume


@pytest.mark.unit
@pytest.mark.parametrize("per_channel_zarr, expected", [(True, [0, 1, 2]), (False, [0, 1, 2, 3])])
def test_axis_permutation_defaults_to_the_identity_of_the_array(per_channel_zarr, expected):
    # The axes are only permuted when the initial alignment has to permute them, so most volumes
    # have no order in their params and must still get one entry per axis of their arrays.
    volume = make_volume(per_channel_zarr)

    assert volume.get_numpy_order_axis_permutation() == expected


@pytest.mark.unit
def test_axis_permutation_of_a_per_channel_volume_has_no_channel_axis():
    volume = make_volume(True, params={"permutation": {"order": [2, 0, 1], "axis_convention": "XYZ"}})

    order = volume.get_numpy_order_axis_permutation()

    assert sorted(order) == [0, 1, 2]


@pytest.mark.unit
def test_axis_permutation_of_a_multichannel_volume_keeps_the_channel_axis_first():
    volume = make_volume(False, params={"permutation": {"order": [2, 0, 1], "axis_convention": "XYZ"}})

    order = volume.get_numpy_order_axis_permutation()

    assert sorted(order) == [0, 1, 2, 3]
    assert order[0] == 0


@pytest.mark.unit
@pytest.mark.parametrize("per_channel_zarr", [True, False])
@pytest.mark.parametrize("params", [None, {"permutation": {"order": [2, 0, 1], "axis_convention": "XYZ"}}])
def test_axis_permutation_length_matches_the_number_of_axes(per_channel_zarr, params):
    # get_spacing and get_translation index their arrays with this order, so a length that does not
    # match the axes of the volume raises an IndexError on every transposed read.
    volume = make_volume(per_channel_zarr, params=params)

    assert len(volume.get_numpy_order_axis_permutation()) == (3 if per_channel_zarr else 4)
