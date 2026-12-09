import os

import pandas as pd
import pytest

from hist3d.pipeline.registration_qc import aggregate_registration_qc


def write_block(result_folder, block, dice):
    qc_dir = os.path.join(result_folder, block, "registration", "qc")
    os.makedirs(qc_dir)
    pd.DataFrame({"sample": block, "ln": "ln_0", "stage": ["block_affine", "ln_affine"], "tissue_dice": dice, "ngf": [0.12, 0.13]}).to_csv(
        os.path.join(qc_dir, "he_similarity_per_stage.csv"), index=False
    )
    pd.DataFrame({"sample": [block], "ln": ["ln_0"], "stage": ["ln_affine"], "metric": ["plane_tissue_dice"], "value": [dice[1]]}).to_csv(
        os.path.join(result_folder, block, "registration", "metrics.csv"), index=False
    )


@pytest.mark.unit
def test_aggregate_gathers_every_block_and_orders_stages(tmp_path):
    write_block(str(tmp_path), "B1", [0.8, 0.9])
    write_block(str(tmp_path), "B2", [0.6, 0.7])
    os.makedirs(tmp_path / "B3" / "registration")  # a block without QC is ignored

    tables = aggregate_registration_qc(str(tmp_path))

    assert len(tables["he_similarity_per_stage.csv"]) == 4
    assert len(tables["metrics.csv"]) == 2
    medians = tables["he_similarity_medians.csv"].set_index("stage")
    assert list(medians.index) == ["block_affine", "ln_affine"]
    assert medians.loc["ln_affine", "tissue_dice"] == pytest.approx(0.8)
    assert medians.loc["ln_affine", "n_ln"] == 2
    assert "lsfm_qc_per_stage.csv" not in tables
    assert os.path.exists(tmp_path / "registration_qc_summary" / "he_similarity_medians.csv")
