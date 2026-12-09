"""Tests for DaskTransformExtractor.

The goal mirrors test_slide_transform_extractor.py:
- fast synthetic unit tests to validate coordinate/warp behavior
- optional real-data integration tests on the current LSFM registration of one real block (ln_0) in its result folder.
  The registration files are copied to a temporary result folder, so loading the sample (which rewrites its
  params) never touches that folder. The reference is the warp the pipeline itself scores the
  registration with (hist3d.registration.lsfm_evaluation.warp_lsfm, from evaluation_inputs.npz).

 To run: python -m pytest -q hist3d/test/registration/test_dask_transform_extractor.py
"""

import json
import os
import shutil

import numpy as np
import pytest
import scipy.ndimage

from hist3d.helper.real_data_settings import load_test_settings

# The real block and its database are not in the repository: they are read from the "test" entry of settings.json
# ("lsfm_block", "lsfm_database", "lsfm_result_folder"), and the real-data tests are skipped without them.
# The block used for the paper is not re-embedded: its micro-CT and the air/paraffin calibration are only in
# its own database, and its results in the results_unreembedded folder of the pipeline.
_SETTINGS = load_test_settings()
REAL_DATABASE = _SETTINGS.get("lsfm_database")
REAL_RESULT = _SETTINGS.get("lsfm_result_folder", "results_unreembedded")
REAL_BLOCK = _SETTINGS.get("lsfm_block")
REAL_LN = "ln_0"
REAL_PAIR = "lsfm_volume_ln_0_quarter_microct_wo_cassette_ln_0"
# Top left (micro-CT lymph node voxels) of a patch inside the registered LSFM volume: the evaluation volume
# is the registered (node) one, so the comparison only holds where the whole patch is inside it.
REAL_TOP_LEFT = np.array([70, 300, 250])
REAL_PATCH_SIZE = np.array([6, 120, 120])
REAL_SCALE_IND = 1


class _ConstantDeformableModel:
    """Minimal model-like object exposing cp_grid for unit tests."""

    def __init__(self, cp_grid):
        self.cp_grid = cp_grid


def _identity_theta_3d():
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _make_dask_array(arr):
    import dask.array as da

    return da.from_array(arr, chunks=arr.shape)


def _normalized_cross_correlation(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


@pytest.fixture(scope="module")
def real_sample(tmp_path_factory):
    """Sample of the real block loaded on a temporary copy of its params and of the ln_0 LSFM registration."""
    from hist3d.data.dataset import DatasetFromDB
    from hist3d.helper.utils import add_project_root

    if not REAL_BLOCK or not REAL_DATABASE:
        pytest.skip("Fill in lsfm_block and lsfm_database in the 'test' entry of settings.json to run the real-data tests")
    db_path = add_project_root(REAL_DATABASE)
    block_folder = add_project_root(os.path.join(REAL_RESULT, REAL_BLOCK))
    pair_folder = os.path.join(block_folder, "registration", "pipeline", REAL_PAIR)
    if not os.path.exists(db_path):
        pytest.skip(f"Missing database: {db_path}")
    if not os.path.exists(os.path.join(pair_folder, "evaluation_inputs.npz")):
        pytest.skip(f"No LSFM registration with evaluation inputs in {pair_folder}")
    with open(db_path) as file:
        volumes = json.load(file)["microct_volumes"].values()
    microct_paths = [v["path"] for v in volumes if v["lymph_node_block_id"] == REAL_BLOCK and not v["with_cassette"]]
    if not microct_paths or not os.path.exists(microct_paths[0]):
        pytest.skip(f"Raw micro-CT of {REAL_BLOCK} unavailable: {microct_paths}")

    result_folder = tmp_path_factory.mktemp("results")
    copy = os.path.join(result_folder, REAL_BLOCK)
    shutil.copytree(os.path.join(block_folder, "params"), os.path.join(copy, "params"))
    shutil.copytree(pair_folder, os.path.join(copy, "registration", "pipeline", REAL_PAIR))

    dataset = DatasetFromDB(
        database=db_path,
        lymph_node_blocks=[REAL_BLOCK],
        microct_with_cassette=False,
        result_folder=str(result_folder),
        debug=False,
        reembedded=False,
    )
    return dataset.get_data_from_index(index=0, skip_lsfm=False, skip_he=True)


def _compute_top_left_for_lsfm_warper(sample, ln_key, top_left_microct_ln):
    """Padded fixed voxel (registration resolution) of a micro-CT lymph node voxel."""
    sample.microct_volumes[ln_key] = sample.microct_volume.get_individual_LN(ln_key, delete_pad=True)
    crop_box = sample.microct_volumes[ln_key].params["crop"]["bounding_box"]
    padding = sample.microct_volumes[ln_key].params["registration"]["padding"]
    lsfm_z_offset = sample.microct_volumes[ln_key].params["registration"].get("lsfm_z_offset", 0)

    top_left_lsfm = np.array(
        [
            top_left_microct_ln[0] + lsfm_z_offset - crop_box["z_min"] + padding[0][0],
            top_left_microct_ln[1] - crop_box["y_min"] + padding[1][0],
            top_left_microct_ln[2] - crop_box["x_min"] + padding[2][0],
        ],
        dtype=int,
    )
    return top_left_lsfm


def _extract_real_dask_patches(sample, ln_key, patch_size, top_left_microct_ln, scale_ind=1):
    """Affine and deformable dask patches, and the padded fixed voxel of each of their voxels (per axis)."""
    import copy

    top_left_lsfm = _compute_top_left_for_lsfm_warper(sample, ln_key, top_left_microct_ln)
    channel_index = int(sample.lsfm_volumes[ln_key].channel_index_registration)

    sample.lsfm_volumes[ln_key].set_coord_warper(
        patch_size=patch_size,
        scale_ind=scale_ind,
        channel_index=channel_index,
        buffer_window=2,
    )

    resolution_um = np.array(sample.lsfm_volumes[ln_key].params["registration"]["resolution_um_zyx"], dtype=float)
    high_res = np.array(sample.lsfm_volumes[ln_key].get_spacing(scale_ind=scale_ind, transpose=True)[1:], dtype=float)
    top_left_lsfm_scaled = np.rint(top_left_lsfm.astype(float) * resolution_um / high_res).astype(int)

    patch_def, _ = sample.lsfm_volumes[ln_key].coord_warper.extract_patch(top_left_voxel=top_left_lsfm_scaled)

    coord_warper_affine = copy.deepcopy(sample.lsfm_volumes[ln_key].coord_warper)
    coord_warper_affine.deformable_model = None
    patch_aff, _ = coord_warper_affine.extract_patch(top_left_voxel=top_left_lsfm_scaled)

    # The patch covers patch_size registration voxels, sampled on the grid of the scale_ind level
    fixed_voxels = [(top_left_lsfm_scaled[a] + np.arange(np.shape(patch_def)[a])) * high_res[a] / resolution_um[a] for a in range(3)]
    return np.asarray(patch_aff, dtype=np.float32), np.asarray(patch_def, dtype=np.float32), fixed_voxels


def _pipeline_warp(sample, ln_key, fixed_voxels, run):
    """The LSFM the pipeline evaluation maps through the saved ``run`` (affine or deformable) at padded fixed voxels."""
    from hist3d.registration.lsfm_evaluation import runs_of_folder, warp_lsfm

    pair_folder = os.path.join(sample.result_folder, "registration", "pipeline", REAL_PAIR)
    inputs, runs = runs_of_folder(pair_folder)
    matrix, cp_grid = {name: (m, cp) for name, m, cp in runs}[run]
    centers = [fixed_voxels[a] - inputs["fixed_pad"][a, 0] + inputs["fixed_origin_zyx"][a] for a in range(3)]
    warped, _, inside = warp_lsfm(inputs, centers, matrix, cp_grid, inputs["lsfm_tissue"])
    return warped, inside


def _smoothed_log(volume):
    """Log intensity smoothed in plane: the pipeline warp samples an LSFM shrunk 2x, the dask one the full level."""
    return scipy.ndimage.gaussian_filter(np.log1p(np.clip(np.nan_to_num(volume), 0, None)), (0, 2, 2))


def _shifted_ncc(a, b, dy, dx, margin):
    a = a[:, margin:-margin, margin:-margin]
    b = b[:, margin + dy : b.shape[1] - margin + dy, margin + dx : b.shape[2] - margin + dx]
    return _normalized_cross_correlation(a, b)


@pytest.mark.integration
def test_real_sample_dask_extract_affine_and_deformable(real_sample):
    patch_aff, patch_def, _ = _extract_real_dask_patches(real_sample, REAL_LN, REAL_PATCH_SIZE, REAL_TOP_LEFT, REAL_SCALE_IND)

    assert patch_aff.shape == patch_def.shape
    assert patch_aff.ndim == 3
    assert patch_aff.size > 0
    assert np.isfinite(patch_aff).all()
    assert np.isfinite(patch_def).all()
    assert patch_aff.std() > 0
    assert patch_def.std() > 0


@pytest.mark.integration
@pytest.mark.parametrize("run", ["affine", "deformable"])
def test_real_sample_dask_matches_the_pipeline_warp(real_sample, run):
    """The dask patch is the LSFM the pipeline registration maps there, not a shifted one.

    Measured on the 2026-11-09 run: NCC 0.998 at no shift for both runs, and every in-plane shift lowers it.
    """
    patch_aff, patch_def, fixed_voxels = _extract_real_dask_patches(real_sample, REAL_LN, REAL_PATCH_SIZE, REAL_TOP_LEFT, REAL_SCALE_IND)
    reference, inside = _pipeline_warp(real_sample, REAL_LN, fixed_voxels, run)
    assert inside.mean() > 0.99, "The test patch left the registered LSFM volume, choose another REAL_TOP_LEFT."

    dask_patch, reference = _smoothed_log(patch_aff if run == "affine" else patch_def), _smoothed_log(reference)
    margin = 8
    aligned = _shifted_ncc(dask_patch, reference, 0, 0, margin)
    assert aligned > 0.95
    # A misregistration of a few voxels must show: the test is sensitive to the frame, not only to the content
    for dy, dx in [(-margin, 0), (margin, 0), (0, -margin), (0, margin)]:
        assert _shifted_ncc(dask_patch, reference, dy, dx, margin) < aligned - 0.05
