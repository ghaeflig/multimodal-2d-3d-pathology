import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from hist3d.registration.deformable_spline import map_fixed_to_moving_voxels


def warp_like_apply_transform(moving, affine_matrix, cp_grid):
    """The warp of DeformableSplineInstanceOptimization.apply_transform, with aligned corners."""
    size = (1, 1) + moving.shape
    dense = F.interpolate(cp_grid.permute(0, 4, 1, 2, 3), size=moving.shape, mode="trilinear", align_corners=True)
    grid = F.affine_grid(affine_matrix, size, align_corners=True) + dense.permute(0, 2, 3, 4, 1)
    return F.grid_sample(torch.from_numpy(moving)[None, None], grid, mode="bilinear", align_corners=True)[0, 0].numpy()


@pytest.mark.unit
def test_mapped_voxels_sample_the_moving_volume_as_the_registration_warps_it():
    generator = torch.Generator().manual_seed(0)
    shape = (12, 14, 10)
    moving = ndimage.gaussian_filter(np.random.default_rng(0).random(shape), 1.5)
    affine_matrix = torch.tensor([[[0.95, 0.05, 0.0, 0.03], [-0.04, 1.02, 0.03, -0.05], [0.0, 0.02, 0.98, 0.02]]], dtype=torch.float64)
    cp_grid = 0.05 * torch.randn((1, 4, 5, 3, 3), generator=generator, dtype=torch.float64)

    expected = warp_like_apply_transform(moving, affine_matrix, cp_grid)
    fixed_voxels = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    moving_voxels = map_fixed_to_moving_voxels(fixed_voxels, shape, affine_matrix, cp_grid, chunk_size=500)
    warped = ndimage.map_coordinates(moving, moving_voxels.T, order=1, mode="constant", cval=0.0).reshape(shape)

    # map_coordinates and grid_sample differ only on the half voxel at the border of the volume.
    inside = np.all((moving_voxels >= 0) & (moving_voxels <= np.array(shape) - 1), axis=1).reshape(shape)
    assert inside.mean() > 0.7
    np.testing.assert_allclose(warped[inside], expected[inside], atol=1e-6)


@pytest.mark.unit
def test_the_affine_alone_maps_the_identity_to_itself():
    shape = (6, 7, 8)
    identity = torch.tensor([[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]])
    voxels = np.array([[0, 0, 0], [5, 6, 7], [2.5, 3.0, 1.25]])
    np.testing.assert_allclose(map_fixed_to_moving_voxels(voxels, shape, identity), voxels, atol=1e-9)
