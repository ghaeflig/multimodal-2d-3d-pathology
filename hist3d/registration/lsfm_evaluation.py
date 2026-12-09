"""Files the LSFM registration saves to be scored, and how they are read back.

Runs on different crops of the micro-CT cannot be compared on their own fixed volumes or losses, so each
lymph node gets one micro-CT region, the same for every run, which scripts/registration/evaluate_lsfm_registration.py
maps through the transform of each run. The pipeline writes, next to the affine and deformable runs of a lymph node:
  - lsfm_evaluation/microct_<ln>.npz, one folder up: the micro-CT region, from above the block surface to 1 mm
    under the node, whatever the crop of a run;
  - evaluation_inputs.npz: the LSFM volume the transforms apply to, its tissue mask, the padding, where the
    cropped micro-CT sits in the whole block and the affine;
  - <deformable run>/padded_shape.json: the padded shape the field of the run is expressed in.

It also holds the landmark-free quality control of one lymph node (:func:`lsfm_lymph_node_qc`) and of all the
lymph nodes of a block (:func:`lsfm_block_qc`), which the registration pipeline runs after each sample and
scripts/registration/lsfm_registration_qc.py runs on a whole result folder.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.filters import threshold_otsu

from hist3d.helper.utils import MICROCT_AIR_VALUE, MICROCT_PARAFFIN_VALUE, save_json
from hist3d.registration.deformable_spline import map_fixed_to_moving_voxels
from hist3d.registration.metrics import (
    append_metrics,
    dice,
    gradient_correlation,
    mask_overlap_metrics,
    metrics_to_records,
    normalized_gradient_field,
    normalized_mutual_information,
)

EVALUATION_DIR = "lsfm_evaluation"
INPUTS_FILE = "evaluation_inputs.npz"
PADDED_SHAPE_FILE = "padded_shape.json"


def region_path_of(saving_dir, key):
    """Micro-CT region of a lymph node, shared by the folders of all its crops."""
    return os.path.join(os.path.dirname(saving_dir), EVALUATION_DIR, "microct_{}.npz".format(key))


def save_microct_region(region_path, microct_data, bbox, shrink=2):
    """Save the micro-CT region a lymph node is scored on, from above the block surface to 1 mm under the node.

    Args:
        region_path (str): Where to save it, see region_path_of.
        microct_data (sitk.Image): The whole block micro-CT volume.
        bbox (dict): The bounding box of the lymph node in the block.
        shrink (int, optional): Shrink factor of the saved region. Defaults to 2.
    """
    spacing_um = microct_data.GetSpacing()[2] * 1e3
    z0 = max(0, min(bbox["z_min"], bbox.get("z_min_lsfm", bbox["z_min"])) - 20)
    z1 = min(microct_data.GetSize()[2], bbox["z_max"] + int(round(1000 / spacing_um)))
    region = sitk.BinShrink(microct_data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], z0:z1], [shrink] * 3)
    os.makedirs(os.path.dirname(region_path), exist_ok=True)
    np.savez_compressed(
        region_path,
        data=sitk.GetArrayFromImage(region),
        origin_zyx=np.array([z0, bbox["y_min"], bbox["x_min"]]),
        shrink=shrink,
        spacing_um=spacing_um,
    )


def save_evaluation_inputs(inputs_path, lsfm_data, lsfm_tissue, fixed_origin_zyx, padding_info, affine_matrix, spacing_um, shrink=2):
    """Save what the transforms of the runs of a folder apply to.

    Args:
        inputs_path (str): Where to save them, evaluation_inputs.npz in the folder of the runs.
        lsfm_data (sitk.Image): The LSFM volume, permuted like the moving volume of the registration.
        lsfm_tissue (sitk.Image): Its segmentation, the LSFM node set to 0 outside.
        fixed_origin_zyx (sequence): Voxel of the whole block micro-CT the cropped micro-CT lymph node starts at.
        padding_info (dict): The padding of the registration.
        affine_matrix (torch.Tensor): The affine, (1, 3, 4) in the normalized coordinates of the padding.
        spacing_um (float): Voxel size of the micro-CT.
        shrink (int, optional): Shrink factor of the saved volumes. Defaults to 2.
    """
    tissue = sitk.BinShrink(sitk.Cast(lsfm_tissue > 0, sitk.sitkFloat32), [shrink] * 3) > 0.5
    np.savez_compressed(
        inputs_path,
        lsfm=sitk.GetArrayFromImage(sitk.BinShrink(sitk.Cast(lsfm_data, sitk.sitkFloat32), [shrink] * 3)).astype(np.float16),
        lsfm_tissue=sitk.GetArrayFromImage(tissue).astype(bool),
        lsfm_shape_zyx=np.array(lsfm_data.GetSize()[::-1]),
        fixed_origin_zyx=np.array(fixed_origin_zyx),
        fixed_shape_zyx=np.array(padding_info["fixed_input_shape"][-3:]),
        fixed_pad=np.array(padding_info["fixed_pad"]),
        moving_pad=np.array(padding_info["moving_pad"]),
        final_shape=np.array(padding_info["final_shape"][-3:]),
        affine_matrix=affine_matrix.detach().cpu().numpy(),
        shrink=shrink,
        spacing_um=spacing_um,
    )


def save_padded_shape(run_dir, final_shape):
    """Save the padded shape the field of a deformable run is expressed in, which the params only keep for the last run."""
    save_json({"final_shape": list(final_shape)}, os.path.join(run_dir, PADDED_SHAPE_FILE))


def read_padded_shape(run_dir):
    """Padded shape (z, y, x) of a deformable run, None for a run saved before it was written."""
    shape_path = os.path.join(run_dir, PADDED_SHAPE_FILE)
    if not os.path.exists(shape_path):
        return None
    with open(shape_path) as file:
        return list(json.load(file)["final_shape"][-3:])


def runs_of_folder(pair_dir):
    """The evaluation inputs of a folder and (name, affine matrix, control points) of its affine and of each deformable."""
    inputs = np.load(os.path.join(pair_dir, INPUTS_FILE))
    runs = [("affine", inputs["affine_matrix"], None)]
    for run_dir in sorted(glob.glob(os.path.join(pair_dir, "deformable*"))):
        checkpoints = sorted(glob.glob(os.path.join(run_dir, "version_*", "checkpoints", "*.ckpt")))
        if not checkpoints:
            continue
        # The inputs of an older folder are saved by a later run, whose crop must be the one it was trained on.
        trained_shape = read_padded_shape(run_dir)
        if trained_shape is not None and trained_shape != inputs["final_shape"].tolist():
            print("  {}: trained on a padded shape {}, the inputs are {}, skipped.".format(run_dir, trained_shape, inputs["final_shape"]))
            continue
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)["state_dict"]
        runs.append((os.path.basename(run_dir), state["affine_matrix"], state["cp_grid"]))
    return inputs, runs


def dense_field_um(cp_grid, padded_shape, spacing_um, scale):
    """Displacement field of the control points at a fraction of the padded shape, in um, as (3, D, H, W) x, y, z."""
    size = tuple(max(8, int(round(n * scale))) for n in padded_shape)
    dense = F.interpolate(torch.as_tensor(cp_grid).permute(0, 4, 1, 2, 3), size=size, mode="trilinear", align_corners=True)[0].numpy()
    depth, height, width = padded_shape
    # The field is in the normalized coordinates of F.grid_sample, which span the padded volume.
    half_extent_um = np.array([(width - 1) / 2, (height - 1) / 2, (depth - 1) / 2]) * spacing_um
    return dense * half_extent_um[:, None, None, None], half_extent_um


def field_statistics(u, half_extent_um):
    """Affine part, residual and Jacobian determinant of a displacement field in um."""
    size = u.shape[1:]
    zz, yy, xx = np.meshgrid(*[np.linspace(-1, 1, n) for n in size], indexing="ij")
    coords = np.stack([xx * half_extent_um[0], yy * half_extent_um[1], zz * half_extent_um[2], np.ones_like(xx)], -1).reshape(-1, 4)
    displacement = u.reshape(3, -1).T
    coef, *_ = np.linalg.lstsq(coords, displacement, rcond=None)
    linear = coef[:3].T  # du_i / dx_j
    residual = displacement - coords @ coef

    voxel_um = [2 * half_extent_um[2] / (size[0] - 1), 2 * half_extent_um[1] / (size[1] - 1), 2 * half_extent_um[0] / (size[2] - 1)]
    jacobian = np.empty(size + (3, 3))
    for i in range(3):
        grad_z, grad_y, grad_x = np.gradient(u[i], *voxel_um)
        for j, grad in enumerate([grad_x, grad_y, grad_z]):
            jacobian[..., i, j] = grad + (i == j)
    det = np.linalg.det(jacobian)

    stretch = np.diag(linear) * 100
    return {
        "stretch_x_%": stretch[0],
        "stretch_y_%": stretch[1],
        "stretch_z_%": stretch[2],
        "max_shear_%": np.abs(linear - np.diag(np.diag(linear))).max() * 100,
        "rms_disp_um": np.sqrt((displacement**2).sum(1).mean()),
        "rms_nonlinear_um": np.sqrt((residual**2).sum(1).mean()),
        "detJ_p1": np.percentile(det, 1),
        "detJ_p99": np.percentile(det, 99),
        "folds_%": (det <= 0).mean() * 100,
    }


# ----------------------------------------------------------------------- scoring a run on the region ----


def block_mean(volume, factor):
    """Mean over factor^3 blocks, the trailing voxels that do not fill a block dropped."""
    if factor == 1:
        return volume.astype(np.float32)
    shape = [n // factor for n in volume.shape]
    volume = volume[: shape[0] * factor, : shape[1] * factor, : shape[2] * factor].astype(np.float32)
    return volume.reshape(shape[0], factor, shape[1], factor, shape[2], factor).mean(axis=(1, 3, 5))


def largest_component(mask, closing_radius):
    """Mask closed, filled and reduced to its largest connected component."""
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3)), iterations=closing_radius)
    mask = ndimage.binary_fill_holes(mask)
    labels, number = ndimage.label(mask)
    if number == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, number + 1))
    return labels == (np.argmax(sizes) + 1)


def microct_node_mask(microct, closing_radius=2):
    """Lymph node of the micro-CT region: Otsu between paraffin and tissue under the block surface, unsmoothed.

    Otsu rather than the pipeline's fixed calibrated threshold (microct_intensity(115)): over a whole 3D block a
    few calcifications cannot capture it, while the fixed threshold drops the dim half of low-density nodes
    (Dice 0.29 between the two masks in one node).
    """
    smoothed = ndimage.median_filter(microct, size=3)
    block = smoothed > (MICROCT_AIR_VALUE + MICROCT_PARAFFIN_VALUE) / 2
    threshold = threshold_otsu(smoothed[block])
    return largest_component(smoothed > threshold, closing_radius), threshold


def load_region(region_path, eval_shrink):
    """Micro-CT region at eval_shrink of the full resolution, and the whole block voxel of each of its voxels."""
    region = np.load(region_path)
    factor = eval_shrink // int(region["shrink"])
    microct = block_mean(region["data"], factor)
    # A voxel shrunk by s covers the full resolution voxels s * i to s * i + s - 1.
    centers = [origin + np.arange(n) * eval_shrink + (eval_shrink - 1) / 2 for origin, n in zip(region["origin_zyx"], microct.shape)]
    return microct, centers, float(region["spacing_um"]) * eval_shrink


def warp_lsfm(inputs, centers, affine_matrix, cp_grid, lsfm_node):
    """LSFM intensity and node mask sampled at the micro-CT region voxels, NaN / False outside the LSFM volume."""
    grid = np.stack(np.meshgrid(*centers, indexing="ij"), -1).reshape(-1, 3)
    fixed_voxels = grid - inputs["fixed_origin_zyx"] + inputs["fixed_pad"][:, 0]
    moving_voxels = map_fixed_to_moving_voxels(fixed_voxels, inputs["final_shape"], affine_matrix, cp_grid)
    moving_voxels -= inputs["moving_pad"][:, 0]
    shrink = int(inputs["shrink"])
    sampled = (moving_voxels - (shrink - 1) / 2) / shrink
    shape = tuple(len(c) for c in centers)
    lsfm = inputs["lsfm"].astype(np.float32)
    inside = np.all((sampled >= 0) & (sampled <= np.array(lsfm.shape) - 1), axis=1).reshape(shape)
    warped = ndimage.map_coordinates(lsfm, sampled.T, order=1, mode="constant", cval=np.nan).reshape(shape)
    warped_node = ndimage.map_coordinates(lsfm_node.astype(np.float32), sampled.T, order=1, mode="constant", cval=0).reshape(shape) > 0.5
    return np.where(inside, warped, np.nan), warped_node, inside


# No transform: the LSFM, at the micro-CT voxel size, centred on the micro-CT volume in its own axes
IDENTITY = np.array([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]], dtype=np.float32)


def initial_guess_run(pair_dir):
    """("initial", affine matrix, None) of the initial alignment of a pair folder, None without one."""
    path = os.path.join(pair_dir, "initial_guesser", "final_parameters.pth")
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return "initial", state["affine_matrix"], None


# ------------------------------------------------------------------------------ quality control ----

QC_DIR = "qc"
QC_STAGES = ["raw", "initial", "affine", "deformable"]
QC_PER_STAGE_FILE = "lsfm_qc_per_stage.csv"
QC_FIELD_FILE = "lsfm_qc_deformable_field.csv"


def default_pair_dir(pipeline_dir, ln_key):
    """Folder of the default run of a lymph node: no crop suffix, the full or the quarter LSFM volume."""
    for name in ["lsfm_volume_{0}_microct_wo_cassette_{0}", "lsfm_volume_{0}_quarter_microct_wo_cassette_{0}"]:
        path = os.path.join(pipeline_dir, name.format(ln_key))
        if os.path.exists(os.path.join(path, INPUTS_FILE)):
            return path
    return None


def eval_shrink_of(region_path, target_um):
    """Shrink factor of the full resolution closest to target_um, a multiple of the shrink the region was saved at."""
    region = np.load(region_path)
    saved = int(region["shrink"])
    return saved * max(1, int(round(target_um / (float(region["spacing_um"]) * saved))))


def stage_metrics(microct, node, inputs, centers, matrix, cp_grid, lsfm_node, spacing_um):
    """Metrics of one stage in the part of the micro-CT node the LSFM volume covers.

    ``dice`` / ``assd_um`` / ``hd95_um`` compare the node masks (the deformable optimises a soft Dice of them);
    ``ngf`` / ``grad_corr`` compare the gradients inside the eroded node, which no loss optimises; ``nmi`` is
    given for reference (the losses optimise mutual information). ``coverage`` is the fraction of the micro-CT
    node inside the LSFM volume.
    """
    warped, warped_node, inside = warp_lsfm(inputs, centers, matrix, cp_grid, lsfm_node)
    valid = inside & np.isfinite(warped)
    covered = node & valid
    metrics = {"coverage": float(covered.sum() / node.sum()), "dice_whole_node": dice(node, warped_node)}
    if not covered.any():
        return metrics
    metrics.update(mask_overlap_metrics(covered, warped_node & valid, spacing_um=spacing_um))
    # LSFM on a log scale (its dynamic range spans decades), the voxels outside the volume at its node median
    log_lsfm = np.log1p(np.clip(np.nan_to_num(warped, nan=0.0), 0, None))
    log_lsfm[~valid] = np.median(log_lsfm[covered])
    ct_smooth, lsfm_smooth = ndimage.gaussian_filter(microct, 1.0), ndimage.gaussian_filter(log_lsfm, 1.0)
    inner = ndimage.binary_erosion(node, iterations=2) & valid
    metrics["ngf"] = normalized_gradient_field(ct_smooth, lsfm_smooth, mask=inner)
    metrics["grad_corr"] = gradient_correlation(ct_smooth, lsfm_smooth, mask=inner)
    metrics["nmi"] = normalized_mutual_information(microct, log_lsfm, mask=covered)
    return metrics


def lsfm_lymph_node_qc(pipeline_dir, ln_key, pair_dir, deformable_run="deformable", target_um=20.0, field_scale=0.15):
    """Quality of the LSFM / micro-CT registration of one lymph node at each stage, on its saved micro-CT region.

    Stages: raw (no transform), initial (initial alignment), affine and the deformable run ``deformable_run``.

    Returns:
        tuple: (list of one dict per stage, dict of the regularity of the deformable field).
    """
    region_path = os.path.join(pipeline_dir, "lsfm_evaluation", "microct_{}.npz".format(ln_key))
    microct, centers, spacing_um = load_region(region_path, eval_shrink_of(region_path, target_um))
    node, threshold = microct_node_mask(microct)
    inputs, runs = runs_of_folder(pair_dir)
    runs = {name: (matrix, cp) for name, matrix, cp in runs}
    if deformable_run not in runs:
        raise FileNotFoundError("no {} run in {}".format(deformable_run, pair_dir))
    initial = initial_guess_run(pair_dir)
    transforms = {"raw": (IDENTITY, None), "affine": runs["affine"], "deformable": runs[deformable_run]}
    if initial is not None:
        transforms["initial"] = initial[1:]
    lsfm_node = largest_component(inputs["lsfm_tissue"], closing_radius=2)

    rows = []
    for stage in [s for s in QC_STAGES if s in transforms]:
        matrix, cp_grid = transforms[stage]
        row = {"ln": ln_key, "stage": stage, "pair": os.path.basename(pair_dir), "spacing_um": spacing_um, "ct_threshold": threshold}
        row.update(stage_metrics(microct, node, inputs, centers, matrix, cp_grid, lsfm_node, spacing_um))
        rows.append(row)
        print(
            "  {} {:10s} coverage {:.2f} dice {:.3f} assd {:6.1f} um ngf {:.3f}".format(
                ln_key, stage, row["coverage"], row.get("dice", np.nan), row.get("assd_um", np.nan), row.get("ngf", np.nan)
            ),
            flush=True,
        )

    shape, voxel_um = inputs["final_shape"].tolist(), float(inputs["spacing_um"])
    field = {"ln": ln_key}
    field.update(field_statistics(*dense_field_um(runs[deformable_run][1], shape, voxel_um, field_scale)))
    return rows, field


def lsfm_block_qc(block_folder, sample=None, exclude=(), deformable_run="deformable", target_um=20.0, field_scale=0.15, save=True):
    """:func:`lsfm_lymph_node_qc` of every lymph node of a block with a saved region and a default run.

    A lymph node that fails is reported and skipped. With ``save``, the tables are written in
    ``<block_folder>/registration/qc`` and the metrics added to ``<block_folder>/registration/metrics.csv``
    (metric names prefixed with ``lsfm_``, stages raw / initial / affine / deformable).

    Args:
        block_folder (str): Result folder of the block.
        sample (str, optional): Name of the block in the tables. Defaults to the folder name.
        exclude (iterable, optional): Lymph nodes to leave out, as "<sample>:<ln>". Defaults to none.

    Returns:
        tuple: (per stage table, deformable field table), empty without a scored lymph node.
    """
    sample = sample or os.path.basename(os.path.normpath(block_folder))
    pipeline_dir = os.path.join(block_folder, "registration", "pipeline")
    rows, fields = [], []
    for region_path in sorted(glob.glob(os.path.join(pipeline_dir, "lsfm_evaluation", "microct_*.npz"))):
        ln_key = os.path.basename(region_path)[len("microct_") : -len(".npz")]
        if "{}:{}".format(sample, ln_key) in exclude:
            print("{} {}: excluded from the cohort.".format(sample, ln_key))
            continue
        pair_dir = default_pair_dir(pipeline_dir, ln_key)
        if pair_dir is None:
            print("{} {}: no default run with {}, skipped.".format(sample, ln_key, INPUTS_FILE))
            continue
        print("{} {} ({})".format(sample, ln_key, os.path.basename(pair_dir)), flush=True)
        try:
            stage_rows, field = lsfm_lymph_node_qc(pipeline_dir, ln_key, pair_dir, deformable_run, target_um, field_scale)
        except Exception as error:
            print("{} {}: failed, skipped ({}: {}).".format(sample, ln_key, type(error).__name__, error))
            continue
        rows += [{"sample": sample, **row} for row in stage_rows]
        fields.append({"sample": sample, **field})

    table, fields = pd.DataFrame(rows), pd.DataFrame(fields)
    if save and len(table):
        qc_dir = os.path.join(block_folder, "registration", QC_DIR)
        os.makedirs(qc_dir, exist_ok=True)
        table.to_csv(os.path.join(qc_dir, QC_PER_STAGE_FILE), index=False)
        fields.to_csv(os.path.join(qc_dir, QC_FIELD_FILE), index=False)
        records = []
        for _, row in table.iterrows():
            metrics = {"lsfm_" + k: v for k, v in row.items() if k not in ("sample", "ln", "stage", "pair") and pd.notna(v)}
            records += metrics_to_records(metrics, sample, row["ln"], row["stage"])
        for _, row in fields.iterrows():
            metrics = {"lsfm_field_" + k: v for k, v in row.items() if k not in ("sample", "ln")}
            records += metrics_to_records(metrics, sample, row["ln"], "deformable")
        append_metrics(os.path.join(block_folder, "registration", "metrics.csv"), records)
    return table, fields
