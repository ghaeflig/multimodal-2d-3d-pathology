import numpy as np
import pytest

from hist3d.registration.metrics import (
    append_metrics,
    dice,
    gradient_correlation,
    jacobian_determinant,
    jacobian_metrics,
    mask_overlap_metrics,
    metrics_to_records,
    normalized_gradient_field,
    normalized_mutual_information,
    surface_fit_residuals,
    target_registration_error,
)


def disk(shape=(80, 80), centre=(40, 40), radius=20):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (y - centre[0]) ** 2 + (x - centre[1]) ** 2 <= radius**2


@pytest.mark.unit
def test_identical_masks_are_perfect():
    metrics = mask_overlap_metrics(disk(), disk(), spacing_um=5.0)

    assert metrics["dice"] == 1.0
    assert metrics["hd95_um"] == 0.0
    assert metrics["assd_um"] == 0.0


@pytest.mark.unit
def test_shift_is_reported_in_micrometres():
    shift_px = 4
    metrics = mask_overlap_metrics(disk(), disk(centre=(40, 40 + shift_px)), spacing_um=5.0)

    assert metrics["dice"] < 1.0
    assert metrics["hd_um"] == pytest.approx(shift_px * 5.0)


@pytest.mark.unit
def test_anisotropic_spacing_is_applied_per_axis():
    mask_a = np.zeros((10, 30, 30), dtype=bool)
    mask_a[3:7, 5:25, 5:25] = True
    mask_b = np.roll(mask_a, 2, axis=0)

    metrics = mask_overlap_metrics(mask_a, mask_b, spacing_um=(10.0, 1.0, 1.0))

    assert metrics["hd_um"] == pytest.approx(20.0)


@pytest.mark.unit
def test_empty_masks_give_nan():
    empty = np.zeros((10, 10), dtype=bool)

    assert np.isnan(dice(empty, empty))
    assert np.isnan(mask_overlap_metrics(empty, disk((10, 10), (5, 5), 3))["hd95_um"])


@pytest.mark.unit
def test_tre_uses_spacing():
    fixed = np.array([[0.0, 0.0], [10.0, 10.0]])
    warped = np.array([[3.0, 4.0], [10.0, 10.0]])

    np.testing.assert_allclose(target_registration_error(fixed, warped, spacing_um=2.0), [10.0, 0.0])


@pytest.mark.unit
def test_similarities_drop_when_images_are_misaligned():
    rng = np.random.default_rng(0)
    image = disk().astype(float) + 0.1 * rng.standard_normal((80, 80))
    shifted = np.roll(image, 15, axis=1)

    assert normalized_mutual_information(image, image) > normalized_mutual_information(image, shifted)
    assert gradient_correlation(image, image) == pytest.approx(1.0)
    assert gradient_correlation(image, shifted) < 0.5


@pytest.mark.unit
def test_jacobian_folding_fraction():
    jacobian = np.ones((10, 10))
    jacobian[0, :5] = -0.1

    assert jacobian_metrics(jacobian)["jac_folding_fraction"] == pytest.approx(0.05)


@pytest.mark.unit
def test_surface_fit_flags_the_outlier_patch():
    x, y = np.meshgrid(np.arange(6.0), np.arange(6.0))
    x, y = x.ravel(), y.ravel()
    dz = 0.5 * x - 0.2 * y + 0.05 * x * y
    dz[10] += 5.0

    residuals, _ = surface_fit_residuals(x, y, dz, degree=2)

    assert np.argmax(np.abs(residuals)) == 10


@pytest.mark.unit
def test_append_metrics_replaces_rows_on_replay(tmp_path):
    csv_path = str(tmp_path / "metrics.csv")
    append_metrics(csv_path, metrics_to_records({"dice": 0.8, "assd_um": 50.0}, "B1", "ln_0", "affine"))
    append_metrics(csv_path, metrics_to_records({"dice": 0.7}, "B1", "ln_1", "affine"))

    table = append_metrics(csv_path, metrics_to_records({"dice": 0.9}, "B1", "ln_0", "affine"))

    assert len(table) == 3
    assert table.query("ln == 'ln_0' and metric == 'dice'")["value"].item() == 0.9


@pytest.mark.unit
def test_jacobian_determinant_of_a_uniform_stretch_and_a_fold():
    y, x = np.meshgrid(np.arange(20.0), np.arange(30.0), indexing="ij")
    stretch = np.stack([0.5 * y, np.zeros_like(x)], axis=-1)
    np.testing.assert_allclose(jacobian_determinant(stretch), 1.5)
    np.testing.assert_allclose(jacobian_determinant(stretch, spacing=2.0), 1.25)

    fold = np.stack([np.zeros_like(y), -2.0 * x], axis=-1)
    assert jacobian_metrics(jacobian_determinant(fold))["jac_folding_fraction"] == 1.0


@pytest.mark.unit
def test_ngf_ignores_contrast_inversion_and_drops_with_misalignment():
    rng = np.random.default_rng(0)
    image = disk().astype(float) + 0.05 * rng.standard_normal((80, 80))

    assert normalized_gradient_field(image, -image) == pytest.approx(normalized_gradient_field(image, image))
    assert normalized_gradient_field(image, np.roll(image, 10, axis=1)) < 0.5 * normalized_gradient_field(image, image)
