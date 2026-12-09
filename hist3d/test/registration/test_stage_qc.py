import numpy as np
import pandas as pd
import pytest

from hist3d.registration.stage_qc import patch_refinement_qc, similarity_qc


def disk(shape=(120, 120), centre=(60, 60), radius=35):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return ((y - centre[0]) ** 2 + (x - centre[1]) ** 2 <= radius**2).astype(float)


@pytest.mark.unit
def test_patch_refinement_qc_flags_a_depth_outlier():
    x, y = np.meshgrid(np.arange(0.0, 500.0, 50.0), np.arange(0.0, 500.0, 50.0))
    z = 80.0 + 0.01 * x.ravel()
    patches = pd.DataFrame(
        {
            "x_ct": x.ravel(),
            "y_ct": y.ravel(),
            "z_refined": z,
            "delta_z": z - 83.0,
            "tx": 1.0,
            "ty": 0.0,
            "psr": 2.0,
            "low_confidence": False,
        }
    )
    smooth = patch_refinement_qc(patches, ct_spacing_um=5.0)
    patches.loc[37, "z_refined"] += 10.0
    rough = patch_refinement_qc(patches, ct_spacing_um=5.0)

    assert smooth["patch_depth_surface_residual_rms_um"] == pytest.approx(0.0, abs=1e-9)
    assert rough["patch_depth_surface_residual_max_um"] > 30.0
    assert smooth["patch_inplane_translation_mean_um"] == pytest.approx(5.0)


@pytest.mark.unit
def test_similarity_qc_prefers_the_aligned_pair():
    rng = np.random.default_rng(0)
    ct = 1000.0 * disk() + 50.0 * rng.standard_normal((120, 120))
    he = disk() * (0.6 + 0.05 * rng.standard_normal((120, 120)))

    aligned = similarity_qc(ct, he, spacing_um=5.0)
    shifted = similarity_qc(ct, np.roll(he, 15, axis=1), spacing_um=5.0)

    assert aligned["tissue_dice"] > 0.95 > shifted["tissue_dice"]
    assert aligned["ngf"] > shifted["ngf"]
    assert aligned["tissue_assd_um"] < shifted["tissue_assd_um"]


@pytest.mark.unit
def test_robust_otsu_ignores_a_few_extreme_voxels():
    from hist3d.registration.stage_qc import robust_otsu

    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(100, 5, 5000), rng.normal(200, 5, 5000), np.full(20, 30000.0)])

    # The threshold separates the two tissue classes instead of isolating the 20 extreme voxels.
    assert np.mean(values > robust_otsu(values)) == pytest.approx(0.5, abs=0.01)


class _FakeEvaluator:
    """Identity H&E mapping and a given displacement field, in place of a LandmarkRegistrationEvaluator."""

    ct_spacing_um = 5.0

    def __init__(self, displacement):
        self.displacement = displacement

    def deformable_displacement(self, ln_key, step=1):
        return self.displacement

    def _ln_to_raw_he(self, plane_yx, ln_key, apply_ln_affine, apply_deformable):
        return np.asarray(plane_yx, dtype=np.float64)


def square(x0, y0, x1, y1):
    from matplotlib.path import Path

    return Path(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))


def folding_field(shape=(40, 40), centre=(10, 10), amplitude=12.0, sigma=3.0):
    """Displacement that folds around ``centre`` (a strong local contraction along x) and is ~0 elsewhere."""
    y, x = np.mgrid[: shape[0], : shape[1]].astype(np.float64)
    bump = amplitude * np.exp(-((y - centre[0]) ** 2 + (x - centre[1]) ** 2) / (2 * sigma**2))
    displacement = np.zeros(shape + (2,))
    displacement[..., 1] = -bump * (x - centre[1]) / sigma
    return displacement


@pytest.mark.unit
def test_deformable_qc_flags_a_fold_inside_the_lymph_node_only():
    from hist3d.registration.stage_qc import DEFORMATION_FLAG, deformable_qc

    evaluator = _FakeEvaluator(folding_field())
    # The fold (around y=x=10) lies inside this lymph node: flagged
    inside = deformable_qc(evaluator, "ln_0", step=1, ln_polygons=[square(0, 0, 20, 20)])
    assert inside["jac_folding_fraction"] > 0
    assert inside["ln_jac_folding_fraction"] > 0
    assert inside[DEFORMATION_FLAG] is True
    # The same fold outside the lymph node, e.g. in the paraffin around it: not flagged
    outside = deformable_qc(evaluator, "ln_0", step=1, ln_polygons=[square(25, 25, 39, 39)])
    assert outside["jac_folding_fraction"] > 0
    assert outside["ln_jac_folding_fraction"] == 0
    assert outside[DEFORMATION_FLAG] is False
    # Without the annotation, whole-plane metrics only
    assert DEFORMATION_FLAG not in deformable_qc(evaluator, "ln_0", step=1)


@pytest.mark.unit
def test_lymph_node_mask_takes_the_contour_covering_the_plane():
    from hist3d.registration.stage_qc import lymph_node_mask

    evaluator = _FakeEvaluator(None)
    mask = lymph_node_mask(evaluator, "ln_0", [square(100, 100, 110, 110), square(-0.5, -0.5, 9.5, 19.5)], (40, 40), step=1)
    assert mask.sum() == 10 * 20
    assert not lymph_node_mask(evaluator, "ln_0", [], (40, 40), step=1).any()


@pytest.mark.unit
def test_lymph_node_polygons_reads_the_lymph_node_contours(tmp_path):
    import json

    from hist3d.registration.stage_qc import lymph_node_polygons

    ring = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"classification": {"name": "Lymph node"}},
        },
        {
            "type": "Feature",
            "geometry": {"type": "MultiPolygon", "coordinates": [[ring], [ring]]},
            "properties": {"classification": {"name": "Lymph node"}},
        },
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"classification": {"name": "Metastasis"}},
        },
    ]
    path = tmp_path / "slide.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    polygons = lymph_node_polygons(str(path), np.array([100.0, 200.0]))
    assert len(polygons) == 3
    assert polygons[0].contains_point((105, 205)) and not polygons[0].contains_point((5, 5))


@pytest.mark.unit
def test_implausibly_deformed_lymph_nodes_reads_the_qc_table(tmp_path):
    from hist3d.registration.stage_qc import (
        DEFORMATION_FLAG,
        QC_DIR,
        QC_PER_LN_FILE,
        implausibly_deformed_lymph_nodes,
    )

    assert implausibly_deformed_lymph_nodes(str(tmp_path)) is None
    qc_dir = tmp_path / "registration" / QC_DIR
    qc_dir.mkdir(parents=True)
    pd.DataFrame({"sample": ["S"] * 3, "ln": ["ln_0", "ln_1", "ln_2"]}).to_csv(qc_dir / QC_PER_LN_FILE, index=False)
    assert implausibly_deformed_lymph_nodes(str(tmp_path)) is None  # QC from before the flag
    pd.DataFrame({"sample": ["S"] * 3, "ln": ["ln_0", "ln_1", "ln_2"], DEFORMATION_FLAG: [True, False, None]}).to_csv(
        qc_dir / QC_PER_LN_FILE, index=False
    )
    assert implausibly_deformed_lymph_nodes(str(tmp_path)) == ["ln_0"]
