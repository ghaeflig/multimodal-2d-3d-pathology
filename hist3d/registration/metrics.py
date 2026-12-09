"""Quantitative registration metrics, comparable across lymph nodes and samples.

Every distance is returned in micrometres: the micro-CT voxel size differs between blocks, so a metric
in voxels cannot be aggregated across samples. Functions work on 2D and 3D arrays alike; ``spacing_um``
gives the physical size of one pixel/voxel along each array axis, in the array's axis order.
"""

import os

import numpy as np
import pandas as pd
from scipy import ndimage

METRIC_KEYS = ["sample", "ln", "stage", "metric"]


def _as_spacing(spacing_um, ndim):
    spacing = np.broadcast_to(np.asarray(spacing_um, dtype=np.float64), (ndim,))
    if np.any(spacing <= 0):
        raise ValueError("spacing_um must be strictly positive, got {}.".format(spacing_um))
    return spacing


def dice(mask_a, mask_b):
    """Dice coefficient between two binary masks. NaN when both masks are empty."""
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    if mask_a.shape != mask_b.shape:
        raise ValueError("Mask shapes differ: {} vs {}.".format(mask_a.shape, mask_b.shape))
    total = mask_a.sum() + mask_b.sum()
    if total == 0:
        return float("nan")
    return float(2.0 * np.logical_and(mask_a, mask_b).sum() / total)


def _boundary(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def directed_surface_distances(mask_a, mask_b, spacing_um=1.0):
    """Distance in µm from every boundary pixel of ``mask_a`` to the closest boundary pixel of ``mask_b``."""
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    spacing = _as_spacing(spacing_um, mask_a.ndim)
    boundary_a = _boundary(mask_a)
    boundary_b = _boundary(mask_b)
    if not boundary_a.any() or not boundary_b.any():
        return np.array([], dtype=np.float64)
    distance_to_b = ndimage.distance_transform_edt(~boundary_b, sampling=spacing)
    return distance_to_b[boundary_a]


def surface_distance_metrics(mask_a, mask_b, spacing_um=1.0, percentile=95):
    """Symmetric boundary distances between two masks, in µm.

    Returns:
        dict: ``hd{percentile}_um`` (max of the two directed percentiles, as in MONAI), ``assd_um``
            (average symmetric surface distance) and ``hd_um`` (maximum). NaN when a mask is empty.
    """
    a_to_b = directed_surface_distances(mask_a, mask_b, spacing_um)
    b_to_a = directed_surface_distances(mask_b, mask_a, spacing_um)
    if len(a_to_b) == 0 or len(b_to_a) == 0:
        return {"hd{}_um".format(percentile): float("nan"), "assd_um": float("nan"), "hd_um": float("nan")}
    return {
        "hd{}_um".format(percentile): float(max(np.percentile(a_to_b, percentile), np.percentile(b_to_a, percentile))),
        "assd_um": float(np.concatenate([a_to_b, b_to_a]).mean()),
        "hd_um": float(max(a_to_b.max(), b_to_a.max())),
    }


def mask_overlap_metrics(fixed_mask, warped_moving_mask, spacing_um=1.0):
    """Dice and boundary distances between the fixed mask and the warped moving mask."""
    metrics = {"dice": dice(fixed_mask, warped_moving_mask)}
    metrics.update(surface_distance_metrics(fixed_mask, warped_moving_mask, spacing_um))
    return metrics


def target_registration_error(fixed_points, warped_moving_points, spacing_um=1.0):
    """Per-landmark Euclidean error in µm.

    Args:
        fixed_points (array-like): (N, D) landmark positions in the fixed image, in pixel/voxel units.
        warped_moving_points (array-like): (N, D) corresponding moving landmarks mapped into the fixed
            image by the transform under evaluation, same units and axis order.
        spacing_um: Pixel/voxel size per axis in µm.
    """
    fixed_points = np.asarray(fixed_points, dtype=np.float64)
    warped_moving_points = np.asarray(warped_moving_points, dtype=np.float64)
    if fixed_points.shape != warped_moving_points.shape:
        raise ValueError("Landmark arrays differ in shape: {} vs {}.".format(fixed_points.shape, warped_moving_points.shape))
    spacing = _as_spacing(spacing_um, fixed_points.shape[1])
    return np.linalg.norm((fixed_points - warped_moving_points) * spacing, axis=1)


def normalized_mutual_information(image_a, image_b, mask=None, bins=32):
    """Studholme NMI, (H(A) + H(B)) / H(A, B), in [1, 2]. Less sensitive than MI to the overlap size.

    Args:
        mask (array-like, optional): Restrict the histogram to these pixels, e.g. the union of both
            tissue masks, so that the background does not dominate the score.
    """
    image_a = np.asarray(image_a, dtype=np.float64)
    image_b = np.asarray(image_b, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        image_a, image_b = image_a[mask], image_b[mask]
    joint, _, _ = np.histogram2d(image_a.ravel(), image_b.ravel(), bins=bins)
    joint = joint / max(joint.sum(), 1.0)

    def entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    joint_entropy = entropy(joint)
    if joint_entropy == 0:
        return float("nan")
    return float((entropy(joint.sum(axis=1)) + entropy(joint.sum(axis=0))) / joint_entropy)


def gradient_correlation(image_a, image_b, mask=None):
    """Mean over axes of the normalized cross-correlation of the image gradients (Penney et al., 1998).

    Meant as a held-out score: none of the registration losses optimises it, so its change between
    stages is not a by-product of the optimisation.
    """
    image_a = np.asarray(image_a, dtype=np.float64)
    image_b = np.asarray(image_b, dtype=np.float64)
    mask = np.ones(image_a.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    correlations = []
    for grad_a, grad_b in zip(np.gradient(image_a), np.gradient(image_b)):
        grad_a, grad_b = grad_a[mask], grad_b[mask]
        grad_a = grad_a - grad_a.mean()
        grad_b = grad_b - grad_b.mean()
        denominator = np.sqrt(np.sum(grad_a**2) * np.sum(grad_b**2))
        if denominator > 0:
            correlations.append(np.sum(grad_a * grad_b) / denominator)
    return float(np.mean(correlations)) if correlations else float("nan")


def normalized_gradient_field(image_a, image_b, mask=None, eps_a=None, eps_b=None):
    """Mean squared cosine between the image gradients (normalized gradient field, Haber & Modersitzki 2006).

    Unlike :func:`gradient_correlation` it ignores the sign of each edge, which flips between modalities
    (tissue dark on H&E, bright on micro-CT), and it is local. In [0, 1), 1 when every edge is aligned.

    Args:
        eps_a, eps_b (float, optional): Gradient magnitude below which an image counts as flat, so that
            noise does not count as edges. Defaults to the median gradient magnitude inside the mask.
    """
    image_a = np.asarray(image_a, dtype=np.float64)
    image_b = np.asarray(image_b, dtype=np.float64)
    mask = np.ones(image_a.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    grad_a = np.stack(np.gradient(image_a), axis=-1)[mask]
    grad_b = np.stack(np.gradient(image_b), axis=-1)[mask]
    if len(grad_a) == 0:
        return float("nan")
    norm_a = np.sum(grad_a**2, axis=1)
    norm_b = np.sum(grad_b**2, axis=1)
    eps_a = np.median(np.sqrt(norm_a)) if eps_a is None else eps_a
    eps_b = np.median(np.sqrt(norm_b)) if eps_b is None else eps_b
    alignment = np.sum(grad_a * grad_b, axis=1) ** 2 / ((norm_a + eps_a**2) * (norm_b + eps_b**2))
    return float(alignment.mean())


def jacobian_determinant(displacement, spacing=1.0):
    """Jacobian determinant of x -> x + u(x) for a displacement field u.

    Args:
        displacement (np.ndarray): (*spatial, D) displacement, components in the order of the spatial axes,
            in the same units as ``spacing``.
        spacing (float or sequence): Sampling step of the field along each spatial axis.
    """
    displacement = np.asarray(displacement, dtype=np.float64)
    ndim = displacement.shape[-1]
    spacing = _as_spacing(spacing, ndim)
    jacobian = np.empty(displacement.shape[:-1] + (ndim, ndim))
    for i in range(ndim):
        for j, gradient in enumerate(np.gradient(displacement[..., i], *spacing)):
            jacobian[..., i, j] = gradient + (i == j)
    return np.linalg.det(jacobian)


def jacobian_metrics(jacobian_determinant, mask=None):
    """Regularity of a deformation field from its Jacobian determinant.

    Returns:
        dict: fraction of folding pixels (det <= 0), mean, std and 1st/99th percentiles of the determinant.
    """
    jacobian_determinant = np.asarray(jacobian_determinant, dtype=np.float64)
    if mask is not None:
        jacobian_determinant = jacobian_determinant[np.asarray(mask, dtype=bool)]
    jacobian_determinant = jacobian_determinant.ravel()
    return {
        "jac_folding_fraction": float(np.mean(jacobian_determinant <= 0)),
        "jac_mean": float(jacobian_determinant.mean()),
        "jac_std": float(jacobian_determinant.std()),
        "jac_p01": float(np.percentile(jacobian_determinant, 1)),
        "jac_p99": float(np.percentile(jacobian_determinant, 99)),
    }


def surface_fit_residuals(x, y, values, degree=2):
    """Residuals of a least-squares polynomial surface fitted to a per-patch field, e.g. Δz.

    The H&E section is a smooth, slightly bent surface, so patch displacements far from the fitted
    surface flag implausible refinements independently of the image similarity.

    Returns:
        tuple: (residuals in the units of ``values``, root-mean-square residual).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terms = [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    design = np.stack(terms, axis=1)
    if len(values) < design.shape[1]:
        raise ValueError("Need at least {} patches to fit a degree {} surface, got {}.".format(design.shape[1], degree, len(values)))
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residuals = values - design @ coefficients
    return residuals, float(np.sqrt(np.mean(residuals**2)))


def metrics_to_records(metrics, sample, ln, stage):
    """Turn a ``{metric: value}`` dict into long-format rows (sample, ln, stage, metric, value)."""
    return [{"sample": sample, "ln": ln, "stage": stage, "metric": name, "value": value} for name, value in metrics.items()]


def append_metrics(csv_path, records):
    """Append long-format metric rows to a CSV, replacing rows with the same (sample, ln, stage, metric).

    Replacing rather than duplicating keeps the table correct when the pipeline is replayed.
    """
    new = pd.DataFrame(records, columns=METRIC_KEYS + ["value"])
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path, dtype={"sample": str, "ln": str, "stage": str, "metric": str})
        new_keys = pd.MultiIndex.from_frame(new[METRIC_KEYS].astype(str))
        old = old[~pd.MultiIndex.from_frame(old[METRIC_KEYS].astype(str)).isin(new_keys)]
        new = pd.concat([old, new], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    new.to_csv(csv_path, index=False)
    return new
