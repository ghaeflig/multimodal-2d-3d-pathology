import numpy as np
import pytest
import SimpleITK as sitk

from hist3d.helper.utils import MICROCT_PARAFFIN_VALUE
from hist3d.image.microct import MicroCTVolume


def make_volume(surface_z, z_min=40, depth=60):
    """Block volume, air above a surface whose slice is given per column, paraffin below it."""
    height, width = surface_z.shape
    data = np.zeros((depth, height, width), dtype=np.uint16)
    z = np.arange(depth)[:, None, None]
    data[z >= surface_z[None]] = MICROCT_PARAFFIN_VALUE
    volume = MicroCTVolume.__new__(MicroCTVolume)
    volume.data = sitk.GetImageFromArray(data)
    volume.params = {
        "lymph_nodes": {"ln_0": {"bounding_box": {"x_min": 0, "x_max": width, "y_min": 0, "y_max": height, "z_min": z_min, "z_max": depth}}}
    }
    return volume, data


@pytest.mark.unit
def test_surface_tilted_across_the_node_starts_at_its_high_side():
    # The surface rises from slice 35 to slice 15 across x, the H&E plane cut is flat at 40.
    surface = np.tile(np.linspace(35, 15, 64).round().astype(int), (48, 1))
    volume, _ = make_volume(surface)
    z_min = volume.get_block_surface_z_min("ln_0", percentile=1.0, margin=5, xy_step=1)
    assert 9 <= z_min <= 11


@pytest.mark.unit
def test_a_bright_speck_in_the_air_does_not_raise_the_surface():
    volume, data = make_volume(np.full((48, 64), 30))
    data[2, 10, 10] = MICROCT_PARAFFIN_VALUE
    volume.data = sitk.GetImageFromArray(data)
    assert volume.get_block_surface_z_min("ln_0", percentile=1.0, margin=5, xy_step=1) == 25


@pytest.mark.unit
def test_never_starts_below_the_h_and_e_plane():
    # Columns all air above the plane give no surface, and a surface below z_min keeps z_min.
    volume, _ = make_volume(np.full((48, 64), 55), z_min=40)
    assert volume.get_block_surface_z_min("ln_0", xy_step=1) == 40
