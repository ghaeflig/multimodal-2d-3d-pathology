import os

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from hist3d.registration.lsfm_evaluation import (
    INPUTS_FILE,
    dense_field_um,
    field_statistics,
    read_padded_shape,
    region_path_of,
    runs_of_folder,
    save_evaluation_inputs,
    save_microct_region,
    save_padded_shape,
)

PADDING = {
    "fixed_input_shape": (1, 1, 8, 10, 12),
    "fixed_pad": [[1, 1], [0, 2], [3, 0]],
    "moving_pad": [[0, 0], [1, 1], [2, 2]],
    "final_shape": (1, 1, 10, 12, 15),
}


def _save_run(pair_dir, name, final_shape, cp_grid):
    """A deformable run as Lightning saves it, with the padded shape the pipeline writes next to it."""
    checkpoints = os.path.join(pair_dir, name, "version_0", "checkpoints")
    os.makedirs(checkpoints)
    torch.save({"state_dict": {"affine_matrix": torch.eye(3, 4)[None], "cp_grid": cp_grid}}, os.path.join(checkpoints, "epoch=349.ckpt"))
    save_padded_shape(os.path.join(pair_dir, name), final_shape)


@pytest.mark.unit
def test_the_saved_inputs_and_runs_are_read_back(tmp_path):
    pair_dir = str(tmp_path / "pipeline" / "lsfm_volume_ln_0_microct_ln_0")
    os.makedirs(pair_dir)
    lsfm = sitk.GetImageFromArray(np.arange(8 * 6 * 4, dtype=np.float32).reshape(8, 6, 4))
    save_evaluation_inputs(os.path.join(pair_dir, INPUTS_FILE), lsfm, lsfm > 10, [5, 6, 7], PADDING, torch.zeros(1, 3, 4), spacing_um=4.25)
    cp_grid = torch.randn(1, 3, 3, 3, 3)
    _save_run(pair_dir, "deformable_a", PADDING["final_shape"], cp_grid)
    _save_run(pair_dir, "deformable_other_crop", (1, 1, 9, 12, 15), cp_grid)

    inputs, runs = runs_of_folder(pair_dir)

    assert [name for name, _, _ in runs] == ["affine", "deformable_a"]
    torch.testing.assert_close(runs[1][2], cp_grid)
    assert inputs["final_shape"].tolist() == [10, 12, 15]
    assert inputs["lsfm"].shape == (4, 3, 2)
    assert read_padded_shape(os.path.join(pair_dir, "deformable_a")) == [10, 12, 15]
    assert read_padded_shape(pair_dir) is None


@pytest.mark.unit
def test_the_microct_region_spans_from_above_the_surface_to_under_the_node(tmp_path):
    block = sitk.GetImageFromArray(np.random.default_rng(0).random((400, 20, 20)).astype(np.float32))
    block.SetSpacing((0.01, 0.01, 0.01))
    bbox = {"x_min": 2, "x_max": 18, "y_min": 4, "y_max": 16, "z_min": 50, "z_max": 100, "z_min_lsfm": 40}
    region_path = region_path_of(str(tmp_path / "pipeline" / "lsfm_volume_ln_0_microct_ln_0"), "ln_0")

    save_microct_region(region_path, block, bbox, shrink=2)

    region = np.load(region_path)
    # 20 slices above the block surface, 1 mm (100 slices at 10 um) under the node
    assert region["origin_zyx"].tolist() == [20, 4, 2]
    assert region["data"].shape == ((200 - 20) // 2, 6, 8)


@pytest.mark.unit
def test_a_pure_translation_has_no_stretch_and_no_fold():
    cp_grid = torch.zeros(1, 4, 4, 4, 3)
    cp_grid[..., 0] = 0.1
    u, half_extent_um = dense_field_um(cp_grid, (20, 20, 20), spacing_um=10.0, scale=0.5)
    stats = field_statistics(u, half_extent_um)
    assert stats["rms_disp_um"] == pytest.approx(0.1 * 9.5 * 10.0)
    assert abs(stats["stretch_x_%"]) < 1e-6 and stats["rms_nonlinear_um"] < 1e-6
    assert stats["folds_%"] == 0 and stats["detJ_p1"] == pytest.approx(1.0)
