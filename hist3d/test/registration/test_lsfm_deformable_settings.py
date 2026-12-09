import glob
import inspect
import os
import re

import pytest
import yaml

from hist3d.helper.real_data_settings import load_test_settings
from hist3d.helper.utils import add_project_root
from hist3d.image.image import ImageData
from hist3d.pipeline.registration import (
    lsfm_deformable_name,
    lsfm_deformable_settings,
    lsfm_initial_guess_method_of,
)

# What the round 8 deformable ran with, read from the code before its settings were gathered in
# LSFM_DEFORMABLE_KWARGS: the old defaults of the pipeline loop replaced by the round 8 settings.
ROUND_8 = {
    "max_epochs": 350,
    "control_point_spacing_um": 5000,
    "apply_blur": False,
    "lr": 1e-3,
    "loss_name": "masked_mi",
    "loss_args": {"num_bins": 23},
    "reg_loss_name": "diffusion",
    "reg_loss_args": {"normalize": True},
    "reg_loss_coeff": 5e4,
    "add_lncc_loss": False,
    "outside_overlap_penalty_coeff": 0.0,
    "overlap_mask_mode": "intersection",
    "shape_loss_coeff": 1.0,
    "name": "deformable",
}


def _with_registration_defaults(kwargs):
    """The arguments deformable_registration_instance_optimization runs with, its defaults included."""
    signature = inspect.signature(ImageData.deformable_registration_instance_optimization)
    full = {name: p.default for name, p in signature.parameters.items() if p.default is not inspect.Parameter.empty}
    full.update(kwargs)
    if not full["apply_blur"]:
        full.pop("blur_sigma_um")
    return full


@pytest.mark.unit
def test_the_default_is_what_round_8_ran_with():
    kwargs, segmented, node_only = lsfm_deformable_settings()
    assert _with_registration_defaults(kwargs) == _with_registration_defaults(ROUND_8)
    assert segmented and node_only


@pytest.mark.unit
def test_an_override_changes_the_folder_of_the_run():
    kwargs, _, _ = lsfm_deformable_settings({"control_point_spacing_um": 2500})
    assert kwargs["name"] == "deformable_diffusion50000_cp2500_lr0.001_masked_mi_e350_dice1_node_seg"
    assert lsfm_deformable_settings({"name": "mine"})[0]["name"] == "mine_seg"


@pytest.mark.unit
def test_node_only_needs_the_segmented_volumes():
    with pytest.raises(ValueError):
        lsfm_deformable_settings({"segmented": False})
    kwargs, segmented, node_only = lsfm_deformable_settings({"segmented": False, "node_only": False})
    assert not segmented and not node_only and not kwargs["name"].endswith("_seg")


@pytest.mark.unit
def test_the_name_holds_every_setting_that_changes_the_run():
    base = dict(ROUND_8, segmented=True, node_only=True)
    base.pop("name")
    names = {
        lsfm_deformable_name(base),
        lsfm_deformable_name(dict(base, control_point_spacing_um=2500)),
        lsfm_deformable_name(dict(base, overlap_mask_mode="union")),
        lsfm_deformable_name(dict(base, apply_blur=True, blur_sigma_um=10)),
        lsfm_deformable_name(dict(base, outside_overlap_penalty_coeff=10, outside_overlap_directional_axes="z")),
        lsfm_deformable_name(dict(base, shape_loss_coeff=0.5)),
        lsfm_deformable_name(dict(base, node_only=False)),
        lsfm_deformable_name(dict(base, segmented=False, node_only=False)),
    }
    assert len(names) == 8


@pytest.mark.unit
def test_the_initial_guess_method_is_chosen_per_volume_or_for_all():
    assert lsfm_initial_guess_method_of("sign_search", "block_b_ln_0") == "sign_search"
    per_volume = {"block_a_ln_0": "sign_search"}
    assert lsfm_initial_guess_method_of(per_volume, "block_a_ln_0") == "sign_search"
    assert lsfm_initial_guess_method_of(per_volume, "block_a_ln_1") == "principal_frames"


def _lsfm_runs():
    """(result_folder, block) pairs of "lsfm_runs" in the "test" entry of settings.json.

    The block ids are not in the repository: the test is skipped without them. The non-re-embedded block
    keeps its own result folder, the other blocks are in the November 2026 rerun.
    """
    runs = [(run["result_folder"], run["block"]) for run in load_test_settings().get("lsfm_runs", [])]
    if not runs:
        return [pytest.param(None, None, marks=pytest.mark.skip(reason="Fill in lsfm_runs in the 'test' entry of settings.json to run this test"))]
    return runs


@pytest.mark.parametrize("result_folder,block", _lsfm_runs())
def test_the_default_folders_hold_the_default_run(result_folder, block):
    """The folders the default run and the LSFM patch extraction read hold one affine and the round 8 deformable."""
    pipeline_dir = add_project_root(result_folder, block, "registration", "pipeline")
    # Folders from before the crop options were removed end with the crop, e.g. _surface_z_crop_s0_m50_zx500
    pairs = glob.glob(os.path.join(pipeline_dir, "lsfm_volume_*_microct_*"))
    pairs = [d for d in pairs if re.fullmatch(r"lsfm_volume_.*_ln_\d+", os.path.basename(d))]
    if not pairs:
        pytest.skip("No LSFM registration of {} in {}".format(block, result_folder))
    for pair_dir in pairs:
        assert len(glob.glob(os.path.join(pair_dir, "affine", "*", "checkpoints", "*.ckpt"))) == 1, pair_dir
        assert len(glob.glob(os.path.join(pair_dir, "deformable", "*", "checkpoints", "*.ckpt"))) == 1, pair_dir
        with open(glob.glob(os.path.join(pair_dir, "deformable", "*", "hparams.yaml"))[0]) as file:
            hparams = yaml.unsafe_load(file)
        assert hparams["reg_loss_name"] == ROUND_8["reg_loss_name"], pair_dir
        assert hparams["control_point_spacing_um"] == ROUND_8["control_point_spacing_um"], pair_dir
        assert hparams["shape_loss_coeff"] == ROUND_8["shape_loss_coeff"], pair_dir
