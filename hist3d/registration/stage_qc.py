"""Landmark-free quality metrics of the H&E–micro-CT registration, for every lymph node.

Computed offline from what the pipeline saved, through a LandmarkRegistrationEvaluator:

- regularity of the lymph node deformable field (Jacobian determinant, displacement), also inside the lymph
  node annotated on the H&E: a field that folds there is physically impossible and flags the lymph node
  (``deformation_implausible``), which the patch extraction then skips;
- consistency of the patch refinement (peak-to-sidelobe ratio, low-confidence patches, smoothness of Δz);
- per stage, agreement between the micro-CT plane and the H&E resampled onto it: tissue-mask Dice and
  boundary distance, normalized mutual information and normalized gradient field. The pipeline optimises
  mutual information on the plane, so NMI is not independent of it; NGF and the tissue masks are.

:func:`he_microct_block_qc` runs all of it, and the landmark errors when the block has landmark files, on every
lymph node of a block: the registration pipeline calls it after each sample, scripts/registration/registration_qc.py
on a whole result folder.
"""

import glob
import json
import os
import traceback

import numpy as np
import openslide
import pandas as pd
import SimpleITK as sitk
from matplotlib.path import Path
from scipy import ndimage
from skimage.filters import threshold_otsu

from hist3d.helper.utils import microct_intensity
from hist3d.registration.landmarks import (
    STAGES,
    LandmarkRegistrationEvaluator,
    evaluate_landmark_pair,
    find_landmark_pairs,
    landmark_metric_records,
)
from hist3d.registration.metrics import (
    append_metrics,
    jacobian_determinant,
    jacobian_metrics,
    mask_overlap_metrics,
    metrics_to_records,
    normalized_gradient_field,
    normalized_mutual_information,
    surface_fit_residuals,
)

#: Column of the QC table flagging a lymph node whose deformable field folds inside the lymph node.
DEFORMATION_FLAG = "deformation_implausible"


def lymph_node_polygons(annotation_file, qupath_offset_xy):
    """Outer contours of the "Lymph node" annotations of an H&E GeoJSON, in raw level-0 slide pixels (x, y).

    Args:
        annotation_file (str): QuPath GeoJSON of the raw slide.
        qupath_offset_xy (np.ndarray): Offset of the QuPath frame in the raw slide, see
            LandmarkRegistrationEvaluator.qupath_offset_xy.

    Returns:
        list: One matplotlib Path per lymph node contour.
    """
    with open(annotation_file) as file:
        features = json.load(file)["features"]
    polygons = []
    for feature in features:
        properties = feature.get("properties", {})
        name = properties.get("classification", {}).get("name", properties.get("type"))
        if name != "Lymph node" or not feature.get("geometry"):
            continue
        geometry = feature["geometry"]
        # Outer ring of each polygon; holes are ignored, a lymph node is filled
        rings = [geometry["coordinates"][0]] if geometry["type"] == "Polygon" else [part[0] for part in geometry["coordinates"]]
        for ring in rings:
            ring = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
            if len(ring) > 3:
                polygons.append(Path(ring + qupath_offset_xy))
    return polygons


def lymph_node_mask(evaluator, ln_key, polygons, shape, step):
    """Mask of the lymph node on its micro-CT plane, from the H&E annotation carried through its registration.

    Each plane point is mapped to the raw H&E with the lymph node affine and deformable transforms and tested
    against the annotation. The annotation numbering may differ from the pipeline's, so the contour covering
    the most points is taken.

    Args:
        shape (tuple): (H', W') plane grid sampled every ``step`` voxels.

    Returns:
        np.ndarray: (H', W') boolean mask, all False without a matching contour.
    """
    if not polygons:
        return np.zeros(shape, dtype=bool)
    yy, xx = np.meshgrid(np.arange(shape[0], dtype=np.float64) * step, np.arange(shape[1], dtype=np.float64) * step, indexing="ij")
    he_xy = evaluator._ln_to_raw_he(np.column_stack([yy.ravel(), xx.ravel()]), ln_key, True, True)[:, ::-1]
    inside = [polygon.contains_points(he_xy) for polygon in polygons]
    return inside[int(np.argmax([mask.sum() for mask in inside]))].reshape(shape)


def deformable_qc(evaluator, ln_key, step=4, ln_polygons=None):
    """Regularity and size of the lymph node deformable field, over its whole plane and inside the lymph node.

    Over the whole plane the Jacobian also covers paraffin and the tissue around the lymph node, where a
    strong compression has no physical meaning, and it grows with the size of the plane. Inside the lymph
    node annotated on the H&E (``ln_polygons``), any folding (determinant <= 0) is physically impossible: the
    deformable step has stretched a section that does not match the micro-CT, typically because part of the
    lymph node was lost at microtomy. Such a lymph node is flagged in :data:`DEFORMATION_FLAG`.

    Args:
        ln_polygons (list, optional): Lymph node contours from :func:`lymph_node_polygons`. Defaults to None:
            whole-plane metrics only, and no flag.

    Returns:
        dict: Jacobian determinant statistics (``jac_*`` over the plane, ``ln_jac_*`` inside the lymph node),
            displacement magnitude in µm and the flag; empty without a deformable field.
    """
    displacement = evaluator.deformable_displacement(ln_key, step=step)
    if displacement is None:
        return {}
    jacobian = jacobian_determinant(displacement, spacing=step)
    metrics = jacobian_metrics(jacobian)
    magnitude_um = np.linalg.norm(displacement, axis=-1) * evaluator.ct_spacing_um
    metrics.update(
        {
            "deformable_displacement_median_um": float(np.median(magnitude_um)),
            "deformable_displacement_p95_um": float(np.percentile(magnitude_um, 95)),
            "deformable_displacement_max_um": float(magnitude_um.max()),
        }
    )
    if ln_polygons is not None:
        mask = lymph_node_mask(evaluator, ln_key, ln_polygons, jacobian.shape, step)
        if mask.any():
            metrics.update({"ln_" + key: value for key, value in jacobian_metrics(jacobian, mask=mask).items()})
            metrics[DEFORMATION_FLAG] = bool(metrics["ln_jac_folding_fraction"] > 0)
        else:
            print("No lymph node annotation on the plane of {}: the deformation is not checked.".format(ln_key))
    return metrics


def implausibly_deformed_lymph_nodes(block_folder):
    """Lymph nodes of a block flagged by :func:`deformable_qc`, from its saved QC table.

    Returns:
        list or None: The flagged lymph node keys, None when the QC table or its flag column is missing
            (QC not run, or run before the flag existed).
    """
    path = os.path.join(block_folder, "registration", QC_DIR, QC_PER_LN_FILE)
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    if DEFORMATION_FLAG not in table.columns:
        return None
    flagged = table[table[DEFORMATION_FLAG].astype(str).str.lower() == "true"]
    return sorted(flagged["ln"].astype(str))


def deformation_qc_problem(block_folder):
    """Why the saved deformation flags of a block cannot be trusted, if so.

    A QC that fails is only reported, so that the registration stands, and leaves the table of the previous run
    in place, if any: reading its flags would apply them to a registration they were not computed on.

    Returns:
        str or None: What is wrong with the QC table (missing, without the flag, older than a deformable
            registration, or without a registered lymph node), None if it is up to date.
    """
    if implausibly_deformed_lymph_nodes(block_folder) is None:
        return "no registration QC table with the {} flag".format(DEFORMATION_FLAG)
    path = os.path.join(block_folder, "registration", QC_DIR, QC_PER_LN_FILE)
    not_in_table = sorted(set(registered_lymph_nodes(block_folder)) - set(pd.read_csv(path)["ln"].astype(str)))
    if not_in_table:
        return "the registration QC table has no row for {}".format(not_in_table)
    checkpoints = glob.glob(
        os.path.join(block_folder, "registration", "pipeline", "he_slide_ln_*_microct_wo_cassette_ln_*", "deformable", "**", "*.ckpt"),
        recursive=True,
    )
    newer = sorted(checkpoint for checkpoint in checkpoints if os.path.getmtime(checkpoint) > os.path.getmtime(path))
    if newer:
        return "the registration QC table is older than {} deformable registration(s), e.g. {}".format(len(newer), newer[0])
    return None


def patch_refinement_qc(refined_patches, ct_spacing_um, degree=2):
    """Consistency of the per-patch refinement of one lymph node.

    The refined depth of the section should vary smoothly across the node: the residual of a smooth
    surface fitted to it flags patches whose depth is implausible, whatever their similarity score.
    """
    x = refined_patches["x_ct"].to_numpy(dtype=np.float64)
    y = refined_patches["y_ct"].to_numpy(dtype=np.float64)
    residuals, rms = surface_fit_residuals(x, y, refined_patches["z_refined"].to_numpy(dtype=np.float64), degree=degree)
    translation = np.hypot(refined_patches["tx"], refined_patches["ty"])
    return {
        "patch_n": int(len(refined_patches)),
        "patch_low_confidence_fraction": float(refined_patches["low_confidence"].mean()),
        "patch_psr_median": float(refined_patches["psr"].median()),
        "patch_psr_p10": float(refined_patches["psr"].quantile(0.1)),
        "patch_abs_delta_z_mean_um": float(refined_patches["delta_z"].abs().mean() * ct_spacing_um),
        "patch_inplane_translation_mean_um": float(translation.mean() * ct_spacing_um),
        "patch_depth_surface_residual_rms_um": rms * ct_spacing_um,
        "patch_depth_surface_residual_max_um": float(np.abs(residuals).max() * ct_spacing_um),
    }


def count_raw_slices(ct_path):
    """Number of slices of a raw micro-CT volume stored as a folder of .tif slices."""
    return len(glob.glob(os.path.join(ct_path, "*.tif")))


def read_ct_region(ct_path, zyx_min, zyx_max):
    """Raw micro-CT voxels in [zyx_min, zyx_max] from a folder of slices, and the region's origin."""
    slices = sorted(glob.glob(os.path.join(ct_path, "*.tif")))
    z0, y0, x0 = np.maximum(np.floor(zyx_min).astype(int), 0)
    z1, y1, x1 = np.ceil(zyx_max).astype(int) + 1
    z1 = min(z1, len(slices))
    region = np.stack([sitk.GetArrayFromImage(sitk.ReadImage(slices[z]))[y0:y1, x0:x1] for z in range(z0, z1)])
    return region.astype(np.float32), np.array([z0, y0, x0])


def read_he_region(he_path, yx_min, yx_max, pixel_um):
    """Grayscale raw H&E in [yx_min, yx_max] (level-0 pixels) at the level closest to ``pixel_um``.

    Tissue is bright (1 - mean RGB), the background and anything outside the slide are 0.

    Returns:
        tuple: (image, origin (y, x) in level-0 pixels, level-0 pixels per image pixel).
    """
    slide = openslide.OpenSlide(he_path)
    level = slide.get_best_level_for_downsample(pixel_um / float(slide.properties[openslide.PROPERTY_NAME_MPP_X]))
    downsample = slide.level_downsamples[level]
    y0, x0 = np.floor(yx_min).astype(int)
    size = (int(np.ceil((yx_max[1] - x0) / downsample)) + 1, int(np.ceil((yx_max[0] - y0) / downsample)) + 1)
    rgba = np.asarray(slide.read_region((int(x0), int(y0)), level, size), dtype=np.float32)
    gray = 1.0 - rgba[..., :3].mean(axis=-1) / 255.0
    gray[rgba[..., 3] == 0] = 0.0
    return gray, np.array([y0, x0], dtype=np.float64), downsample


def resample_stage_images(evaluator, ln_key, ct_path, he_path, stages=STAGES, step=1):
    """Micro-CT and H&E resampled on the lymph node plane as each stage pairs them.

    Returns:
        tuple: dict stage -> (CT image on the calibrated scale (air 0, paraffin 4000), H&E image), both (H, W)
            on the plane grid sampled every ``step`` voxels,
            and the (H, W) region every stage is defined on: the refined patches when the lymph node has a
            patch refinement (outside them its depth is extrapolated), else the whole plane.
    """
    height, width = evaluator.ln_plane_shape(ln_key)
    yy, xx = np.meshgrid(np.arange(0, height, step, dtype=np.float64), np.arange(0, width, step, dtype=np.float64), indexing="ij")
    plane_yx = np.column_stack([yy.ravel(), xx.ravel()])

    region = np.ones(yy.shape, dtype=bool)
    refinement = evaluator.patch_refinement(ln_key)
    if refinement is not None:
        refined_patches, ct_patch_size = refinement
        region[:] = False
        for x0, y0 in refined_patches[["x_ct", "y_ct"]].to_numpy():
            region |= (xx >= x0) & (xx < x0 + ct_patch_size) & (yy >= y0) & (yy < y0 + ct_patch_size)

    coordinates = {}
    for stage in stages:
        if stage == "patch_refinement" and evaluator.patch_refinement(ln_key) is None:
            continue
        coordinates[stage] = evaluator.map_plane_points(plane_yx, ln_key, stage)

    all_ct = np.concatenate([ct for ct, _ in coordinates.values()])
    all_he = np.concatenate([he for _, he in coordinates.values()])
    ct_region, ct_origin = read_ct_region(ct_path, all_ct.min(axis=0), all_ct.max(axis=0))
    he_region, he_origin, he_downsample = read_he_region(he_path, all_he.min(axis=0), all_he.max(axis=0), evaluator.ct_spacing_um)
    # One H&E pixel at that level can be finer than a CT voxel: blur it down to the CT resolution.
    sigma = max(evaluator.ct_spacing_um / (evaluator.he_mpp_um * he_downsample) / 2.0, 0.0)
    if sigma > 0.5:
        he_region = ndimage.gaussian_filter(he_region, sigma)

    # Same air/paraffin calibration as the pipeline, so that its tissue threshold applies.
    calibration = evaluator.ct_params["paraffin_normalization"]
    ct_region = np.clip(ct_region * calibration["scale"] + calibration["offset"], 0, calibration["output_max"])

    images = {}
    for stage, (ct_zyx, he_yx) in coordinates.items():
        ct = ndimage.map_coordinates(ct_region, (ct_zyx - ct_origin).T, order=1, mode="constant", cval=0.0)
        he = ndimage.map_coordinates(he_region, ((he_yx - he_origin) / he_downsample).T, order=1, mode="constant", cval=0.0)
        images[stage] = (ct.reshape(yy.shape), he.reshape(yy.shape))
    return images, region


def robust_otsu(values, percentiles=(0.5, 99.5)):
    """Otsu threshold of values clipped to percentiles, so that a few extreme voxels (e.g. calcifications,
    bright on micro-CT) do not become one of the two classes."""
    low, high = np.percentile(values, percentiles)
    return threshold_otsu(np.clip(values, low, high)) if high > low else float(low)


def tissue_mask(image, threshold=None):
    """Foreground above ``threshold`` (robust Otsu of the image by default), with small specks and holes removed."""
    if threshold is None:
        if image.min() == image.max():
            return np.zeros(image.shape, dtype=bool)
        threshold = robust_otsu(image)
    mask = ndimage.binary_opening(image > threshold, iterations=2)
    return ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=2))


def similarity_qc(ct_image, he_image, spacing_um, step=1, region=None, ct_threshold=None, he_threshold=None):
    """Agreement of one stage's micro-CT plane and resampled H&E.

    The masks are tissue masks of each image, cut to ``region``; NMI and NGF are computed inside their
    union. Give every stage of a lymph node the same region and thresholds (see :func:`stage_similarities`),
    so that only the alignment differs between stages.
    """
    region = np.ones(ct_image.shape, dtype=bool) if region is None else region
    ct_mask, he_mask = tissue_mask(ct_image, ct_threshold) & region, tissue_mask(he_image, he_threshold) & region
    metrics = {"tissue_" + name: value for name, value in mask_overlap_metrics(ct_mask, he_mask, spacing_um * step).items()}
    union = ct_mask | he_mask
    # Smooth to a few voxels so that NGF compares structures, not acquisition noise.
    ct_smooth, he_smooth = ndimage.gaussian_filter(ct_image, 1.0), ndimage.gaussian_filter(he_image, 1.0)
    metrics["nmi"] = normalized_mutual_information(ct_image, he_image, mask=union)
    metrics["ngf"] = normalized_gradient_field(ct_smooth, he_smooth, mask=union)
    return metrics


def stage_similarities(images, region, spacing_um, step=1, ct_threshold=microct_intensity(115.0)):
    """:func:`similarity_qc` of every stage of one lymph node, on a common region and common thresholds.

    The micro-CT tissue threshold is the pipeline's, on the calibrated scale: fixed, it is the same for
    every sample and stage, and calcifications cannot capture it as an Otsu threshold can. The H&E one is
    the robust Otsu threshold inside the region, pooled over the stages: a threshold fitted per stage would
    move with what the stage happens to sample and change the masks independently of the alignment.

    Args:
        images (dict): stage -> (CT image, H&E image), from :func:`resample_stage_images`.
        region (np.ndarray): Region every stage is defined on, from :func:`resample_stage_images`.

    Returns:
        dict: stage -> metrics.
    """
    he_threshold = robust_otsu(np.concatenate([he[region] for _, he in images.values()]))
    return {
        stage: similarity_qc(ct, he, spacing_um, step=step, region=region, ct_threshold=ct_threshold, he_threshold=he_threshold)
        for stage, (ct, he) in images.items()
    }


# ------------------------------------------------------------------------------- one block ----

QC_DIR = "qc"
QC_PER_LN_FILE = "he_qc_per_ln.csv"
SIMILARITY_FILE = "he_similarity_per_stage.csv"
LANDMARK_FILE = "landmark_errors.csv"


def registered_lymph_nodes(block_folder):
    """Lymph nodes with an LN-level H&E–micro-CT registration, from the saved pipeline folders."""
    folders = glob.glob(os.path.join(block_folder, "registration", "pipeline", "he_slide_ln_*_microct_wo_cassette_ln_*"))
    keys = [os.path.basename(folder).split("_microct_wo_cassette_")[1] for folder in folders]
    return sorted(keys, key=lambda key: int(key.split("_")[1]))


def he_microct_block_qc(
    block_folder,
    he_path,
    ct_path,
    ct_spacing_um,
    sample=None,
    similarity=True,
    landmark_dirs=None,
    landmark_pairs=None,
    annotation_file=None,
    save=True,
):
    """Quality control of the H&E–micro-CT registration of every lymph node of a block, from what it saved.

    Per lymph node: :func:`deformable_qc`, :func:`patch_refinement_qc` and, with ``similarity``, the per-stage
    :func:`stage_similarities` (reads micro-CT slices and an H&E level, ~20 s per lymph node). With
    ``landmark_dirs``, the landmark errors of the lymph nodes of this block that have landmark files. A lymph
    node that fails is reported and skipped.

    With ``save``, the tables are written in ``<block_folder>/registration/qc`` and the metrics added to
    ``<block_folder>/registration/metrics.csv``.

    Args:
        block_folder (str): Result folder of the block.
        he_path (str): Raw H&E slide the registration ran on.
        ct_path (str): Folder of the raw micro-CT slices.
        ct_spacing_um (float): Raw micro-CT voxel size.
        sample (str, optional): Name of the block in the tables. Defaults to the folder name.
        landmark_dirs (tuple, optional): (H&E landmark folder, micro-CT landmark folder), see
            hist3d.registration.landmarks.find_landmark_pairs. Defaults to None.
        landmark_pairs (list, optional): (block, ln, micro-CT file, H&E file) of the lymph nodes to evaluate, e.g.
            from the database, used when ``landmark_dirs`` is None. Defaults to None: no landmarks.
        annotation_file (str, optional): H&E GeoJSON of the raw slide, to check the deformable field inside each
            lymph node (see :func:`deformable_qc`). Defaults to None: not checked.

    Returns:
        dict: "qc" (one row per lymph node), "similarity" (one row per lymph node and stage) and "landmarks"
            (one row per landmark and stage) tables; empty tables for what was not computed.
    """
    # Imported here: hist3d.image.he imports the registration modules
    from hist3d.image.he import HESlide

    sample = sample or os.path.basename(os.path.normpath(block_folder))
    he_slide = HESlide(path=he_path, result_folder=block_folder)
    evaluator = LandmarkRegistrationEvaluator(he_slide, ct_spacing_um=ct_spacing_um, n_raw_slices=count_raw_slices(ct_path))

    ln_polygons = lymph_node_polygons(annotation_file, evaluator.qupath_offset_xy) if annotation_file else None

    qc_rows, similarity_rows = [], []
    for ln_key in registered_lymph_nodes(block_folder):
        print("QC {} {}.".format(sample, ln_key), flush=True)
        try:
            row = {"sample": sample, "ln": ln_key, "ct_spacing_um": evaluator.ct_spacing_um}
            row.update(deformable_qc(evaluator, ln_key, ln_polygons=ln_polygons))
            refinement = evaluator.patch_refinement(ln_key)
            if refinement is not None:
                row.update(patch_refinement_qc(refinement[0], evaluator.ct_spacing_um))
            qc_rows.append(row)
            deformable_metrics = {
                k: float(v) for k, v in row.items() if k.startswith(("jac_", "ln_jac_", "deformable_")) or k == DEFORMATION_FLAG
            }
            records = metrics_to_records(deformable_metrics, sample, ln_key, "ln_deformable")
            records += metrics_to_records({k: v for k, v in row.items() if k.startswith("patch_")}, sample, ln_key, "patch_refinement")

            if similarity:
                images, region = resample_stage_images(evaluator, ln_key, ct_path, he_path)
                for stage, metrics in stage_similarities(images, region, evaluator.ct_spacing_um).items():
                    similarity_rows.append({"sample": sample, "ln": ln_key, "stage": stage, **metrics})
                    records += metrics_to_records({"plane_" + k: v for k, v in metrics.items()}, sample, ln_key, stage)
            if save:
                append_metrics(os.path.join(block_folder, "registration", "metrics.csv"), records)
        except Exception:
            print("Failed {} {}:\n{}".format(sample, ln_key, traceback.format_exc()))

    landmark_errors = []
    if landmark_dirs is not None:
        landmark_pairs = find_landmark_pairs(*landmark_dirs, block=sample)
    if landmark_pairs:
        for _, ln_key, ct_file, he_file in landmark_pairs:
            print("Landmarks {} {}.".format(sample, ln_key), flush=True)
            try:
                errors = evaluate_landmark_pair(evaluator, sample, ln_key, ct_file, he_file)
            except Exception:
                print("Failed landmarks {} {}:\n{}".format(sample, ln_key, traceback.format_exc()))
                continue
            if errors is None:
                continue
            landmark_errors.append(errors)
            if save:
                append_metrics(os.path.join(block_folder, "registration", "metrics.csv"), landmark_metric_records(errors, sample, ln_key))

    tables = {
        "qc": pd.DataFrame(qc_rows),
        "similarity": pd.DataFrame(similarity_rows),
        "landmarks": pd.concat(landmark_errors, ignore_index=True) if landmark_errors else pd.DataFrame(),
    }
    if save:
        qc_dir = os.path.join(block_folder, "registration", QC_DIR)
        os.makedirs(qc_dir, exist_ok=True)
        for key, file_name in [("qc", QC_PER_LN_FILE), ("similarity", SIMILARITY_FILE), ("landmarks", LANDMARK_FILE)]:
            if len(tables[key]):
                tables[key].to_csv(os.path.join(qc_dir, file_name), index=False)
    return tables
