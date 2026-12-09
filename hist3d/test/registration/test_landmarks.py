import numpy as np
import pandas as pd
import pytest

from hist3d.registration.landmarks import (
    fit_point_transform,
    leave_one_out_prediction,
    load_landmark_pair,
    plane_affine,
    project_onto_plane,
    refined_plane_points,
    summarize_landmark_errors,
)
from hist3d.registration.plane_to_volume import PlaneCoordinateMapper


def mapper(rotation_angles_rad=(0.0, 0.0), z_translation_norm=0.0):
    return PlaneCoordinateMapper(
        rotation_angles_rad=rotation_angles_rad,
        z_translation_norm=z_translation_norm,
        plane_shape_hw=(41, 61),
        volume_shape_dhw=(21, 41, 61),
    )


@pytest.mark.unit
def test_plane_affine_reproduces_the_mapper():
    plane_mapper = mapper(rotation_angles_rad=(0.1, -0.05), z_translation_norm=0.2)
    A, b = plane_affine(plane_mapper)
    points_yx = np.array([[3.0, 7.0], [20.0, 55.0], [40.0, 0.0]])

    np.testing.assert_allclose(points_yx @ A.T + b, plane_mapper.map_points_plane_to_volume(points_yx), atol=1e-9)


@pytest.mark.unit
def test_projection_onto_the_axial_plane():
    # Untilted plane through the middle slice of the volume: z = 10.
    A, b = plane_affine(mapper())
    plane_yx, distance = project_onto_plane(np.array([[30.0, 12.0, 4.0], [5.0, 40.0, 10.0]]), A, b)

    np.testing.assert_allclose(plane_yx, [[12.0, 30.0], [40.0, 5.0]], atol=1e-9)
    np.testing.assert_allclose(distance, [-6.0, 0.0], atol=1e-9)


@pytest.mark.unit
def test_projection_of_a_point_of_a_tilted_plane_is_itself():
    A, b = plane_affine(mapper(rotation_angles_rad=(0.2, 0.1), z_translation_norm=-0.3))
    on_plane = np.array([[17.0, 23.0]]) @ A.T + b
    normal = np.cross(A[:, 0], A[:, 1])
    normal = normal / np.linalg.norm(normal) * np.sign(normal[2])

    plane_yx, distance = project_onto_plane(on_plane + 2.5 * normal, A, b)

    np.testing.assert_allclose(plane_yx, [[17.0, 23.0]], atol=1e-9)
    np.testing.assert_allclose(distance, [2.5], atol=1e-9)


@pytest.mark.unit
def test_refined_plane_points_invert_a_uniform_shift():
    x, y = np.meshgrid(np.arange(0.0, 100.0, 20.0), np.arange(0.0, 100.0, 20.0))
    patches = pd.DataFrame({"x_ct": x.ravel(), "y_ct": y.ravel(), "tx": 3.0, "ty": -2.0, "z_refined": 50.0 + 0.1 * x.ravel()})
    ct_points = np.array([[40.0, 50.0], [65.0, 30.0]])

    plane_xy, refined_z = refined_plane_points(ct_points, patches, ct_patch_size=20)

    np.testing.assert_allclose(plane_xy, ct_points - [3.0, -2.0])
    # z_refined is linear in x between the patch centres, which sit at x_ct + 10.
    np.testing.assert_allclose(refined_z, 50.0 + 0.1 * (plane_xy[:, 0] - 10.0))


@pytest.mark.unit
def test_load_landmark_pair(tmp_path):
    ct_file, he_file = tmp_path / "ct.csv", tmp_path / "he.tsv"
    ct_file.write_text("index,axis-0,axis-1,axis-2\n0.0,72.0,2013.1,1517.2\n1.0,71.0,1955.3,1490.4\n")
    # QuPath writes a trailing tab after the header.
    he_file.write_text("x\ty\t\n134829.0\t96488.7\n135918.8\t100273.1\n")

    ct, he = load_landmark_pair(str(ct_file), str(he_file))

    np.testing.assert_allclose(ct, [[72.0, 2013.1, 1517.2], [71.0, 1955.3, 1490.4]])
    np.testing.assert_allclose(he, [[134829.0, 96488.7], [135918.8, 100273.1]])


def random_points(n=12, seed=0):
    return np.random.default_rng(seed).uniform(0, 1000, size=(n, 2))


@pytest.mark.unit
@pytest.mark.parametrize("reflect", [False, True])
def test_similarity_fit_recovers_rotation_scale_and_reflection(reflect):
    angle, scale = 0.4, 13.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    if reflect:
        rotation = rotation @ np.diag([1.0, -1.0])
    source = random_points()
    target = scale * source @ rotation.T + [500.0, -200.0]

    matrix = fit_point_transform(source, target, "similarity")

    np.testing.assert_allclose(matrix[:, :2], scale * rotation, atol=1e-9)
    np.testing.assert_allclose(leave_one_out_prediction(source, target, "similarity"), target, atol=1e-6)


@pytest.mark.unit
def test_leave_one_out_affine_is_exact_on_affine_points_and_not_on_noisy_ones():
    source = random_points()
    target = source @ np.array([[1.2, 0.1], [-0.3, 0.9]]).T + [10.0, 20.0]
    np.testing.assert_allclose(leave_one_out_prediction(source, target, "affine"), target, atol=1e-6)

    noisy = target + np.random.default_rng(1).normal(0, 5, size=target.shape)
    fitted = fit_point_transform(source, noisy, "affine")
    in_sample = np.linalg.norm(source @ fitted[:, :2].T + fitted[:, 2] - noisy, axis=1).mean()
    out_of_sample = np.linalg.norm(leave_one_out_prediction(source, noisy, "affine") - noisy, axis=1).mean()
    assert out_of_sample > in_sample


@pytest.mark.unit
def test_summary_fractions_and_patch_percentage():
    errors = pd.DataFrame(
        {
            "sample": "B1",
            "ln": "ln_0",
            "stage": "ln_affine",
            "in_plane_um": [10.0, 60.0, 150.0, 300.0],
            "out_of_plane_um": [0.0, -10.0, 10.0, 0.0],
            "tre_3d_um": [10.0, 61.0, 151.0, 300.0],
            "ct_spacing_um": 5.0,
        }
    )

    row = summarize_landmark_errors(errors, thresholds_um=(50, 100), patch_extent_um=1000).iloc[0]

    assert row["in_plane_fraction_below_50um"] == 0.25
    assert row["in_plane_fraction_below_100um"] == 0.5
    assert row["in_plane_median_ct_voxels"] == pytest.approx(105.0 / 5.0)
    assert row["in_plane_median_percent_of_patch"] == pytest.approx(10.5)


def test_z_flipped_volume_maps_raw_and_block_voxels_both_ways():
    import numpy as np

    from hist3d.registration.landmarks import LandmarkRegistrationEvaluator

    evaluator = object.__new__(LandmarkRegistrationEvaluator)
    evaluator.raw_to_block_offset = np.array([0.0, 5.0, -3.0])
    evaluator.n_raw_slices = 100
    raw = np.array([[0.0, 10.0, 20.0], [99.0, 1.0, 2.0], [40.5, 7.0, 8.0]])

    evaluator.z_flip = True
    block = evaluator.raw_to_block_zyx(raw)
    np.testing.assert_allclose(block[:, 0], [99.0, 0.0, 58.5])
    np.testing.assert_allclose(block[:, 1:], raw[:, 1:] + [5.0, -3.0])
    np.testing.assert_allclose(evaluator.block_to_raw_zyx(block), raw)

    evaluator.z_flip = False
    np.testing.assert_allclose(evaluator.raw_to_block_zyx(raw)[:, 0], raw[:, 0])
