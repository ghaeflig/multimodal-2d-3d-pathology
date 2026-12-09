import os
import types

import pandas as pd
import pytest

from hist3d.pipeline.patch_extraction import PatchExtractionPipeline
from hist3d.registration.stage_qc import DEFORMATION_FLAG, QC_DIR, QC_PER_LN_FILE


def pipeline_for(result_folder, **kwargs):
    pipeline = object.__new__(PatchExtractionPipeline)
    pipeline.sample = types.SimpleNamespace(result_folder=str(result_folder), sample_name="S")
    pipeline.exclude_implausible_deformation = kwargs.get("exclude_implausible_deformation", True)
    return pipeline


@pytest.mark.unit
def test_patch_extraction_excludes_the_lymph_nodes_flagged_by_the_qc(tmp_path):
    qc_dir = tmp_path / "registration" / QC_DIR
    qc_dir.mkdir(parents=True)
    pd.DataFrame({"sample": ["S"] * 3, "ln": ["ln_0", "ln_1", "ln_2"], DEFORMATION_FLAG: [True, False, True]}).to_csv(
        qc_dir / QC_PER_LN_FILE, index=False
    )
    assert sorted(pipeline_for(tmp_path).lymph_nodes_to_exclude()) == ["ln_0", "ln_2"]
    assert pipeline_for(tmp_path, exclude_implausible_deformation=False).lymph_nodes_to_exclude() == {}


@pytest.mark.unit
def test_patch_extraction_stops_without_the_qc_unless_told_otherwise(tmp_path):
    with pytest.raises(RuntimeError, match="no registration QC table"):
        pipeline_for(tmp_path).lymph_nodes_to_exclude()
    assert pipeline_for(tmp_path, exclude_implausible_deformation=False).lymph_nodes_to_exclude() == {}


def write_qc_table(block_folder, lymph_nodes, modified):
    qc_dir = block_folder / "registration" / QC_DIR
    qc_dir.mkdir(parents=True)
    table = qc_dir / QC_PER_LN_FILE
    pd.DataFrame({"ln": lymph_nodes, DEFORMATION_FLAG: [False] * len(lymph_nodes)}).to_csv(table, index=False)
    os.utime(table, (modified, modified))


def write_deformable_checkpoint(block_folder, folder_suffix, modified):
    checkpoints = block_folder / "registration" / "pipeline" / folder_suffix / "deformable" / "version_0" / "checkpoints"
    checkpoints.mkdir(parents=True)
    checkpoint = checkpoints / "epoch=1.ckpt"
    checkpoint.touch()
    os.utime(checkpoint, (modified, modified))


@pytest.mark.unit
def test_patch_extraction_stops_on_a_qc_older_than_the_registration(tmp_path):
    """The QC of a rerun fails, and the previous table is still there."""
    write_qc_table(tmp_path, ["ln_0"], modified=1000)
    write_deformable_checkpoint(tmp_path, "he_slide_ln_0_microct_wo_cassette_ln_0", modified=2000)
    with pytest.raises(RuntimeError, match="older than 1 deformable"):
        pipeline_for(tmp_path).lymph_nodes_to_exclude()


@pytest.mark.unit
def test_patch_extraction_stops_when_a_lymph_node_is_not_in_the_qc(tmp_path):
    write_qc_table(tmp_path, ["ln_0"], modified=2000)
    write_deformable_checkpoint(tmp_path, "he_slide_ln_0_microct_wo_cassette_ln_0", modified=1000)
    write_deformable_checkpoint(tmp_path, "he_slide_ln_1_microct_wo_cassette_ln_1", modified=1000)
    with pytest.raises(RuntimeError, match=r"no row for \['ln_1'\]"):
        pipeline_for(tmp_path).lymph_nodes_to_exclude()


@pytest.mark.unit
def test_patch_extraction_accepts_an_up_to_date_qc(tmp_path):
    write_qc_table(tmp_path, ["ln_0"], modified=2000)
    write_deformable_checkpoint(tmp_path, "he_slide_ln_0_microct_wo_cassette_ln_0", modified=1000)
    assert pipeline_for(tmp_path).lymph_nodes_to_exclude() == {}
