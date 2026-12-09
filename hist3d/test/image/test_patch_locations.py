"""Micro-CT patch-location computation, and the lymph node that yields no H&E patch at all.

A small lymph node can produce zero H&E patches at the pipeline's patch size and background ratio.
``no_overlap_patches_extractor`` already treats that as a legitimate outcome and returns an empty
table, but the filtering step ahead of it used a row-wise ``apply`` as a boolean mask, and on an
empty frame that returns a DataFrame rather than a Series -- indexing with it dropped every column,
so the empty case died with ``KeyError('patch_coord')`` before reaching the branch written for it.

The z-refinement block further down carries the same trap in its other form: a row-wise ``apply``
whose function raises on the dummy row pandas probes an empty frame with also returns the frame,
and iterating *that* yields column names, so reading ``tf["refined_z"]`` off it died with
``TypeError: string indices must be integers``.
"""

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from hist3d.image.microct import MicroCTVolumeLn

CT_SIZE = (300, 300, 40)


def _lymph_node_volume(tmp_path):
    """A MicroCTVolumeLn with just enough state for `set_patch_locations_from_he` to run.

    Built by hand rather than through the pipeline: reaching this method for real needs a registered
    H&E slide and a whole block, which is exactly the setup this regression does not depend on.
    """
    volume = MicroCTVolumeLn.__new__(MicroCTVolumeLn)
    volume.data = sitk.GetImageFromArray(np.zeros(CT_SIZE[::-1], dtype=np.uint16))
    volume.ln_key = "ln_2"
    volume.name = "test_ln_2"
    volume.debug = False
    volume.params = {"registration": {"padding_he": [[0, 0], [0, 0], [0, 0]]}}
    volume.params_path = str(tmp_path / "params.json")
    volume.result_folder = str(tmp_path)
    volume.patches_info = {}
    volume.patch_locations = None
    volume.patch_locations_saving_path = None
    volume.patch_z_refinement = None
    volume.current_slide = type("Slide", (), {"params": {"registration": {"padding": [[0, 0], [0, 0]]}}})()
    # No cached csv, so the method computes the locations instead of loading them.
    volume.load_patch_locations = lambda: (_ for _ in ()).throw(FileNotFoundError)
    volume.get_slide_range_to_keep = lambda: (0, CT_SIZE[2])
    volume.update_params = lambda *args, **kwargs: None
    volume.save_patch_locations = lambda: None
    return volume


def _he_patches(n_rows):
    return pd.DataFrame(
        {
            "x": np.arange(n_rows, dtype=float) * 100.0,
            "y": np.arange(n_rows, dtype=float) * 100.0,
            "annotation": [{"Metastasis": 0.0}] * n_rows,
        }
    )


#: The columns `no_overlap_patches_extractor` promises whether or not it found anything.
EXPECTED_COLUMNS = {"patch_coord", "he_patches_coord", "he_patches_number", "x_ct", "y_ct", "x", "y"}


@pytest.mark.parametrize("n_he_patches", [0, 3])
def test_patch_locations_are_computed_whether_or_not_the_lymph_node_has_he_patches(tmp_path, n_he_patches):
    volume = _lymph_node_volume(tmp_path)

    volume.set_patch_locations_from_he(
        _he_patches(n_he_patches),
        downsampling_factor=10.0,
        he_patch_size=2500,
        he_patches_number_in_one_ct_patch_length=1,
        no_overlap=True,
        full_size_z=True,
    )

    assert volume.patch_locations is not None
    # The empty case must still carry the columns, since the whole-block coordinate conversion and
    # the csv written afterwards address them by name.
    assert EXPECTED_COLUMNS.issubset(volume.patch_locations.columns)
    assert len(volume.patch_locations) == (0 if n_he_patches == 0 else 1)


def test_a_lymph_node_without_he_patches_warns(tmp_path):
    """The empty table is legitimate, but silent is the wrong kind of legitimate."""
    volume = _lymph_node_volume(tmp_path)

    with pytest.warns(RuntimeWarning, match="No H&E patch available"):
        volume.set_patch_locations_from_he(
            _he_patches(0),
            downsampling_factor=10.0,
            he_patch_size=2500,
            he_patches_number_in_one_ct_patch_length=1,
            no_overlap=True,
            full_size_z=True,
        )


class _StubZRefinement:
    """Stands in for PatchZRefinement, which needs a trained model to answer.

    It has to refuse non-finite coordinates like the real one does: the interpolation behind
    ``get_refined_transform_at_location`` falls back to ``griddata(method="nearest")``, which raises
    ``ValueError: 'x' must be finite``. That refusal is what makes pandas hand back the frame when
    it probes an empty input, so a stub that answered NaN happily would not see the regression.
    """

    def get_refined_transform_at_location(self, x, y):
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("'x' must be finite, check for nan or inf values")
        return {"refined_z": 12.0, "tx": 0.5, "ty": -0.5, "rz_deg": 1.0, "scale": 1.01}


#: The columns the z-refinement block promises whether or not there is a patch to refine.
REFINEMENT_COLUMNS = ["z_refinement", "tx_refinement", "ty_refinement", "rz_refinement_deg", "scale_refinement"]


@pytest.mark.parametrize("n_he_patches", [0, 3])
def test_z_refinement_columns_survive_a_lymph_node_without_patches(tmp_path, n_he_patches):
    volume = _lymph_node_volume(tmp_path)
    volume.patch_z_refinement = _StubZRefinement()

    volume.set_patch_locations_from_he(
        _he_patches(n_he_patches),
        downsampling_factor=10.0,
        he_patch_size=2500,
        he_patches_number_in_one_ct_patch_length=1,
        no_overlap=True,
        full_size_z=True,
    )

    assert set(REFINEMENT_COLUMNS).issubset(volume.patch_locations.columns)
    if n_he_patches == 0:
        assert len(volume.patch_locations) == 0
    else:
        assert volume.patch_locations["z_refinement"].tolist() == [12.0]
        assert volume.patch_locations["scale_refinement"].tolist() == [1.01]


def test_a_reducing_apply_iterates_to_transforms_on_an_empty_input():
    """The invariant the z-refinement block depends on.

    Left to infer, pandas probes the function with a dummy row to decide whether the apply reduces,
    and hands back the frame itself when it cannot tell -- iterating that yields column names rather
    than transforms. Whether the probe succeeds varies by pandas version (it does not raise on 2.2,
    it does on 3.0), so what is pinned here is the outcome that must hold either way.
    """
    empty = pd.DataFrame({"x_ct": pd.Series([], dtype=float), "y_ct": pd.Series([], dtype=float)})

    reduced = empty.apply(lambda row: {"refined_z": row["x_ct"]}, axis=1, result_type="reduce")

    assert isinstance(reduced, pd.Series)
    assert [tf["refined_z"] for tf in reduced] == []


def test_the_out_of_bounds_filter_keeps_its_columns_on_an_empty_frame(tmp_path):
    """The mechanism behind the regression, pinned directly.

    ``df[df.apply(..., axis=1)]`` silently returns a column-less frame when ``df`` is empty, so the
    filter has to stay vectorised.
    """
    empty = _he_patches(0).assign(x_ct=[], y_ct=[], patch_coord=[])

    by_apply = empty[empty.apply(lambda row: row["x_ct"] <= 1, axis=1)]
    by_mask = empty[empty["x_ct"] <= 1]

    assert list(by_apply.columns) == []  # the trap
    assert "patch_coord" in by_mask.columns
