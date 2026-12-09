"""Landmark-based evaluation of the H&E–micro-CT registration, after each step of the pipeline.

Landmarks are placed on the raw data: the micro-CT ones in napari on the raw slice stack, as
``(axis-0, axis-1, axis-2) = (z, y, x)`` voxels, and the H&E ones in QuPath on the ``.mrxs`` slide, as
``(x, y)`` level-0 pixels relative to the slide bounds QuPath displays.

The registration transforms all go from the fixed micro-CT space to the moving H&E space, so every
micro-CT landmark is carried to the raw H&E slide by the transforms of a given stage and compared
with its H&E counterpart. The H&E is a section, a plane, while the micro-CT landmark is a 3D point, so
each stage gives two errors:

- in-plane: the micro-CT landmark is projected onto the plane that stage matched to the H&E, mapped
  to the raw H&E, and its distance to the H&E landmark is measured, in µm;
- out-of-plane: the distance between the micro-CT landmark and that plane, in µm.

Stages, in pipeline order:

- ``block_affine``: whole-block affine, on the axial micro-CT slice ``matched_z``;
- ``plane_to_volume``: oblique plane of each lymph node; the in-plane part is still the block affine,
  as the pipeline discards the in-plane parameters of this step;
- ``ln_affine``: + lymph node affine;
- ``ln_deformable``: + lymph node B-spline deformation;
- ``patch_refinement``: + per-patch depth and in-plane refinement, interpolated at the landmark.

Two reference rows are added, ``best_similarity`` and ``best_affine`` (see REFERENCE_STAGES).
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import griddata

from hist3d.helper.utils import load_json
from hist3d.registration.metrics import metrics_to_records, target_registration_error
from hist3d.registration.plane_to_volume import PlaneCoordinateMapper

STAGES = ["block_affine", "plane_to_volume", "ln_affine", "ln_deformable", "patch_refinement"]
# Not pipeline steps: the best similarity and affine transforms fitted on the landmarks themselves
# (leave-one-out). The gap from ln_affine to best_affine is what the affine optimisation leaves; the
# error left by best_affine is non-linear tissue deformation, the share a deformable model can win.
REFERENCE_STAGES = ["best_similarity", "best_affine"]

# Saved plane-to-volume params that define the plane, as read by MicroCTVolume.get_plane_coordinate_mapper.
_MAPPER_KEYS = [
    "rotation_angles_rad",
    "z_translation_norm",
    "plane_shape_hw",
    "volume_shape_dhw",
    "inplane_rotation_rad",
    "inplane_translation_norm",
    "inplane_scale",
    "scale_factor_grid_sampling",
    "align_corners",
]


def load_landmark_pair(ct_landmarks_file, he_landmarks_file):
    """Load the paired landmarks of one lymph node. Rows are paired by order.

    Args:
        ct_landmarks_file (str): napari CSV with ``axis-0, axis-1, axis-2`` columns (z, y, x voxels).
        he_landmarks_file (str): QuPath TSV with ``x, y`` columns (level-0 pixels relative to the slide bounds).

    Returns:
        tuple: (N, 3) micro-CT landmarks (z, y, x) and (N, 2) H&E landmarks (x, y).
    """
    ct = pd.read_csv(ct_landmarks_file)[["axis-0", "axis-1", "axis-2"]].to_numpy(dtype=np.float64)
    he = pd.read_csv(he_landmarks_file, sep="\t")[["x", "y"]].to_numpy(dtype=np.float64)
    if len(ct) != len(he):
        raise ValueError("{} micro-CT landmarks but {} H&E landmarks.".format(len(ct), len(he)))
    return ct, he


def find_landmark_pairs(he_dir, ct_dir, block=None):
    """(block, ln, micro-CT file, H&E file) of every H&E landmark file ``<block>_<ln>.tsv`` of ``he_dir`` with a
    micro-CT file ``<block>_<ln>.csv`` in ``ct_dir``, of one block only when ``block`` is given. Files without
    a counterpart are reported."""
    pairs = []
    for he_file in sorted(glob.glob(os.path.join(he_dir, "*.tsv"))):
        name = os.path.splitext(os.path.basename(he_file))[0]
        match = re.match(r"(.+)_(ln_\d+)$", name)
        if match is None or (block is not None and match.group(1) != block):
            continue
        ct_file = os.path.join(ct_dir, name + ".csv")
        if not os.path.exists(ct_file):
            print("Skip {}: no micro-CT landmark file.".format(name))
            continue
        pairs.append((match.group(1), match.group(2), ct_file, he_file))
    for ct_file in sorted(glob.glob(os.path.join(ct_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(ct_file))[0]
        match = re.match(r"(.+)_(ln_\d+)$", name)
        if match is None or (block is not None and match.group(1) != block):
            continue
        if not os.path.exists(os.path.join(he_dir, name + ".tsv")):
            print("Skip {}: no H&E landmark file.".format(name))
    return pairs


def evaluate_landmark_pair(evaluator, block, ln_key, ct_file, he_file):
    """Landmark errors of one lymph node at every stage, None if its landmarks are not in that lymph node.

    A landmark set mapped through another lymph node's transforms is extrapolated far outside it and gives
    hundreds of µm of error that are not the registration's: the pair is skipped when most of its micro-CT
    landmarks lie outside the bounding box of ``ln_key``.

    Returns:
        pd.DataFrame or None: :meth:`LandmarkRegistrationEvaluator.evaluate` rows, with a ``sample`` column.
    """
    ct_zyx, he_xy = load_landmark_pair(ct_file, he_file)
    per_ln = evaluator.landmarks_per_ln(ct_zyx)
    if per_ln.get(ln_key, 0) <= len(ct_zyx) / 2:
        print(
            "Skip {} {}: only {} of {} landmarks lie in its bounding box ({} per lymph node). "
            "Rename the landmark files to the pipeline's lymph node number.".format(
                block, ln_key, per_ln.get(ln_key, 0), len(ct_zyx), per_ln
            )
        )
        return None
    return evaluator.evaluate(ct_zyx, he_xy, ln_key).assign(sample=block)


def landmark_metric_records(errors, block, ln_key):
    """Long-format metric rows (see hist3d.registration.metrics) of the per-stage medians of one lymph node."""
    records = []
    for _, row in summarize_landmark_errors(errors).iterrows():
        metrics = {
            "landmark_in_plane_median_um": row["in_plane_um_median"],
            "landmark_out_of_plane_median_um": row["abs_out_of_plane_um_median"],
            "landmark_tre_3d_median_um": row["tre_3d_um_median"],
        }
        records += metrics_to_records(metrics, block, ln_key, row["stage"])
    return records


def plane_affine(mapper):
    """Affine form of a PlaneCoordinateMapper: volume (x, y, z) = A @ plane (y, x) + b."""
    origin, step_y, step_x = mapper.map_points_plane_to_volume(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    return np.stack([step_y - origin, step_x - origin], axis=1), origin


def project_onto_plane(points_xyz, A, b):
    """Orthogonal projection of volume points onto the plane ``A @ (y, x) + b``, isotropic voxels.

    Returns:
        tuple: (N, 2) plane coordinates (y, x) and (N,) signed distances, positive towards +z.
    """
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    plane_yx, *_ = np.linalg.lstsq(A, (points_xyz - b).T, rcond=None)
    plane_yx = plane_yx.T
    normal = np.cross(A[:, 0], A[:, 1])
    normal = normal / np.linalg.norm(normal) * np.sign(normal[2])
    return plane_yx, (points_xyz - (plane_yx @ A.T + b)) @ normal


def _interpolate_patch_field(patch_centres, values, query):
    # Same interpolation as PatchPlaneToVolRefinement._interpolate_field_at: linear between patch
    # centres, nearest outside their convex hull.
    interpolated = griddata(patch_centres, values, query, method="linear")
    outside = np.isnan(interpolated)
    if outside.any():
        interpolated[outside] = griddata(patch_centres, values, query[outside], method="nearest")
    return interpolated


def refined_patch_fields(plane_xy, refined_patches, ct_patch_size):
    """In-plane translation (x, y) and absolute depth z of the patch refinement at plane points (x, y)."""
    centres = refined_patches[["x_ct", "y_ct"]].to_numpy(dtype=np.float64) + ct_patch_size / 2
    plane_xy = np.asarray(plane_xy, dtype=np.float64)
    translation = np.stack(
        [_interpolate_patch_field(centres, refined_patches[column].to_numpy(dtype=np.float64), plane_xy) for column in ["tx", "ty"]],
        axis=1,
    )
    return translation, _interpolate_patch_field(centres, refined_patches["z_refined"].to_numpy(dtype=np.float64), plane_xy)


def refined_plane_points(points_xy, refined_patches, ct_patch_size, n_iterations=10):
    """Plane points whose refined CT sample falls on the given CT points, and the refined depth there.

    The patch refinement samples the CT for the plane point p at ``p + t(p)`` and depth ``z(p)``, with
    t and z interpolated from the patch centres (``PatchPlaneToVolRefinement.get_refined_transform_at_location``;
    the rotation and scale act about p itself). The plane point of a CT point q solves ``p + t(p) = q``,
    by fixed-point iteration since t is smooth and a few voxels at most.

    Args:
        points_xy (np.ndarray): (N, 2) CT points (x, y) in the lymph node volume.
        refined_patches (pd.DataFrame): ``refined_patch_locations.csv`` of the lymph node.
        ct_patch_size (int): Patch size in CT voxels.

    Returns:
        tuple: (N, 2) plane points (x, y) and (N,) refined absolute depths z.
    """
    points_xy = np.asarray(points_xy, dtype=np.float64)
    plane_xy = points_xy.copy()
    for _ in range(n_iterations):
        translation, refined_z = refined_patch_fields(plane_xy, refined_patches, ct_patch_size)
        plane_xy = points_xy - translation
    return plane_xy, refined_patch_fields(plane_xy, refined_patches, ct_patch_size)[1]


class LandmarkRegistrationEvaluator:
    """Landmark errors of the H&E–micro-CT registration of one block, after each pipeline step.

    Built from what the pipeline saved (params, checkpoints, refined patch locations): nothing is
    re-optimised and the volumes are not loaded.

    Args:
        he_slide (HESlide): The raw H&E slide, with ``result_folder`` set to the block's result folder.
        ct_spacing_um (float): Isotropic micro-CT voxel size in µm.
        n_raw_slices (int, optional): Number of slices of the raw micro-CT volume. Required when the
            pipeline flipped the volume along z (block z = n_raw_slices - 1 - raw z).
    """

    def __init__(self, he_slide, ct_spacing_um, n_raw_slices=None):
        self.he_slide = he_slide
        self.result_folder = he_slide.result_folder
        self.ct_spacing_um = float(ct_spacing_um)
        self.he_mpp_um = float(np.mean(he_slide.slide.info.mpp[:2]))
        self.ct_params = load_json(os.path.join(self.result_folder, "params", "microct_wo_cassette.json"))

        crop = self.ct_params["crop"]["bounding_box"]
        padding = self.ct_params["registration"].get("padding", [[0, 0], [0, 0], [0, 0]])
        if crop["z_min"] != 0 or padding[0][0] != 0:
            raise NotImplementedError("A z crop or z padding of the micro-CT block is not supported.")
        # The pipeline reverses the slice order of a z-flipped volume when it loads it.
        self.z_flip = bool(self.ct_params["z"].get("orientation", {}).get("flip", False))
        if self.z_flip and n_raw_slices is None:
            raise ValueError("The micro-CT volume was flipped along z: pass n_raw_slices.")
        self.n_raw_slices = n_raw_slices
        # Raw (z, y, x) voxel -> padded block voxel, the fixed space of the block registration.
        self.raw_to_block_offset = np.array(
            [0.0, padding[1][0] - crop["y_min"], padding[2][0] - crop["x_min"]],
        )

        he_registration = he_slide.params["registration"]
        # Registered H&E pixels per micro-CT voxel: registered coordinates are in the saved pyramid level.
        self.he_per_ct = self.ct_spacing_um / (self.he_mpp_um * 2 ** int(he_registration["save_from_pyramid_level"]))
        self.matched_z = float(he_slide.params["preprocessing"]["matched_z"])

        he_slide.set_coord_warper(patch_size=np.array([1, 1]))
        self.coord_warper = he_slide.coord_warper
        bounds_x, bounds_y, _, _ = he_slide.get_bounds_mrxs()
        self.qupath_offset_xy = np.array([bounds_x, bounds_y], dtype=np.float64)

    def raw_to_block_zyx(self, raw_zyx):
        """Raw micro-CT voxels (z, y, x) -> block voxels, the fixed space of the block registration."""
        block_zyx = np.asarray(raw_zyx, dtype=np.float64) + self.raw_to_block_offset
        if self.z_flip:
            block_zyx[:, 0] = self.n_raw_slices - 1 - block_zyx[:, 0]
        return block_zyx

    def block_to_raw_zyx(self, block_zyx):
        """Block voxels (z, y, x) -> raw micro-CT voxels, the inverse of :meth:`raw_to_block_zyx`."""
        raw_zyx = np.asarray(block_zyx, dtype=np.float64) - self.raw_to_block_offset
        if self.z_flip:
            raw_zyx[:, 0] = self.n_raw_slices - 1 - raw_zyx[:, 0]
        return raw_zyx

    def he_landmarks_to_raw_yx(self, he_xy):
        """QuPath (x, y) -> raw slide level-0 (y, x)."""
        return (np.asarray(he_xy, dtype=np.float64) + self.qupath_offset_xy)[:, ::-1]

    def landmarks_per_ln(self, ct_zyx):
        """Number of raw micro-CT landmarks inside the bounding box of each lymph node of the block.

        The lymph node numbering of a landmark file has to match the pipeline's: a landmark carried
        by another lymph node's transforms is extrapolated far outside it and its error is meaningless.
        """
        block_zyx = self.raw_to_block_zyx(ct_zyx)
        counts = {}
        for ln_key, ln in self.ct_params["lymph_nodes"].items():
            bbox = ln["bounding_box"]
            inside = (
                (block_zyx[:, 1] >= bbox["y_min"])
                & (block_zyx[:, 1] < bbox["y_max"])
                & (block_zyx[:, 2] >= bbox["x_min"])
                & (block_zyx[:, 2] < bbox["x_max"])
            )
            counts[ln_key] = int(inside.sum())
        return counts

    def _ln_params(self, ln_key):
        return load_json(os.path.join(self.result_folder, "params", "microct_wo_cassette_{}.json".format(ln_key)))

    def _ln_to_raw_he(self, plane_yx, ln_key, apply_ln_affine, apply_deformable):
        return self.coord_warper.map_points_from_registered_ln_to_raw_slide(
            plane_yx * self.he_per_ct, ln_key, apply_ln_affine=apply_ln_affine, apply_deformable=apply_deformable
        )

    def map_ct_landmarks(self, ct_zyx, ln_key):
        """Carry raw micro-CT landmarks to the raw H&E slide with the transforms of every stage.

        Args:
            ct_zyx (np.ndarray): (N, 3) raw micro-CT landmarks (z, y, x).
            ln_key (str): The lymph node the landmarks belong to.

        Returns:
            dict: stage -> ((N, 2) raw H&E points (y, x), (N,) signed out-of-plane distances in voxels,
                (N, 2) points (y, x) of that stage's micro-CT plane, in voxels).
        """
        block_zyx = self.raw_to_block_zyx(ct_zyx)
        ln_bbox = self.ct_params["lymph_nodes"][ln_key]["bounding_box"]
        ln_xyz = np.stack([block_zyx[:, 2] - ln_bbox["x_min"], block_zyx[:, 1] - ln_bbox["y_min"], block_zyx[:, 0]], axis=1)

        mapped = {
            "block_affine": (
                self.coord_warper.coord_from_registered_block_to_raw_slide(block_zyx[:, 1:] * self.he_per_ct),
                block_zyx[:, 0] - self.matched_z,
                block_zyx[:, 1:] - np.array([ln_bbox["y_min"], ln_bbox["x_min"]]),
            )
        }

        A, b, z_offset = self.ln_plane(ln_key)
        plane_yx, distance = project_onto_plane(ln_xyz - np.array([0.0, 0.0, z_offset]), A, b)
        mapped["plane_to_volume"] = (self._ln_to_raw_he(plane_yx, ln_key, False, False), distance, plane_yx)
        mapped["ln_affine"] = (self._ln_to_raw_he(plane_yx, ln_key, True, False), distance, plane_yx)
        mapped["ln_deformable"] = (self._ln_to_raw_he(plane_yx, ln_key, True, True), distance, plane_yx)

        refinement = self.patch_refinement(ln_key)
        if refinement is not None:
            plane_xy, refined_z = refined_plane_points(ln_xyz[:, :2], *refinement)
            mapped["patch_refinement"] = (
                self._ln_to_raw_he(plane_xy[:, ::-1], ln_key, True, True),
                ln_xyz[:, 2] - refined_z,
                plane_xy[:, ::-1],
            )
        return mapped

    def ln_plane(self, ln_key):
        """Oblique plane of a lymph node: LN volume (x, y, z - z_offset) = A @ plane (y, x) + b, and z_offset."""
        plane_params = self._ln_params(ln_key)["registration"]["plane_to_volume"]
        A, b = plane_affine(PlaneCoordinateMapper(**{k: plane_params[k] for k in _MAPPER_KEYS if k in plane_params}))
        return A, b, plane_params["crop_z_range"][0]

    def ln_plane_shape(self, ln_key):
        """(H, W) of the lymph node plane, the fixed image of its 2D registration, in voxels."""
        return tuple(self._ln_params(ln_key)["registration"]["plane_to_volume"]["plane_shape_hw"])

    def patch_refinement(self, ln_key):
        """(refined patch locations, CT patch size) of a lymph node, or None if it was not refined."""
        refinement_dir = os.path.join(
            self.result_folder, "registration", "pipeline", "he_slide_{0}_microct_wo_cassette_{0}".format(ln_key), "patch_z_refinement"
        )
        refined_file = os.path.join(refinement_dir, "refined_patch_locations.csv")
        checkpoints = glob.glob(os.path.join(refinement_dir, "version_0", "checkpoints", "*.ckpt"))
        if not os.path.exists(refined_file) or len(checkpoints) != 1:
            return None
        # From the checkpoint rather than the params, which a later pipeline run can rewrite without it.
        ct_patch_size = torch.load(checkpoints[0], map_location="cpu", weights_only=False)["hyper_parameters"]["ct_patch_size"]
        return pd.read_csv(refined_file), ct_patch_size

    def map_plane_points(self, plane_yx, ln_key, stage):
        """Where a stage pairs each point of the lymph node plane: its raw micro-CT voxel and raw H&E pixel.

        The reverse of :meth:`map_ct_landmarks`, used to resample both images on the plane of each stage.

        Args:
            plane_yx (np.ndarray): (N, 2) points (y, x) of the lymph node plane, in voxels.
            ln_key (str): The lymph node.
            stage (str): One of STAGES.

        Returns:
            tuple: (N, 3) raw micro-CT points (z, y, x) and (N, 2) raw H&E points (y, x).
        """
        plane_yx = np.asarray(plane_yx, dtype=np.float64)
        ln_bbox = self.ct_params["lymph_nodes"][ln_key]["bounding_box"]
        ln_offset_yx = np.array([ln_bbox["y_min"], ln_bbox["x_min"]], dtype=np.float64)

        if stage == "block_affine":
            block_yx = plane_yx + ln_offset_yx
            he_yx = self.coord_warper.coord_from_registered_block_to_raw_slide(block_yx * self.he_per_ct)
            block_zyx = np.column_stack([np.full(len(plane_yx), self.matched_z), block_yx])
        elif stage in ("plane_to_volume", "ln_affine", "ln_deformable"):
            A, b, z_offset = self.ln_plane(ln_key)
            ln_xyz = plane_yx @ A.T + b
            block_zyx = np.column_stack([ln_xyz[:, 2] + z_offset, ln_xyz[:, 1] + ln_offset_yx[0], ln_xyz[:, 0] + ln_offset_yx[1]])
            he_yx = self._ln_to_raw_he(plane_yx, ln_key, stage != "plane_to_volume", stage == "ln_deformable")
        elif stage == "patch_refinement":
            refined_patches, ct_patch_size = self.patch_refinement(ln_key)
            translation, refined_z = refined_patch_fields(plane_yx[:, ::-1], refined_patches, ct_patch_size)
            ct_xy = plane_yx[:, ::-1] + translation
            block_zyx = np.column_stack([refined_z, ct_xy[:, 1] + ln_offset_yx[0], ct_xy[:, 0] + ln_offset_yx[1]])
            he_yx = self._ln_to_raw_he(plane_yx, ln_key, True, True)
        else:
            raise ValueError("Unknown stage '{}'.".format(stage))
        return self.block_to_raw_zyx(block_zyx), he_yx

    def deformable_displacement(self, ln_key, step=1):
        """B-spline displacement of the lymph node deformable registration on its plane, in voxels.

        Returns:
            np.ndarray or None: (H', W', 2) displacement (y, x) on the plane grid sampled every ``step`` voxels,
                None if the lymph node has no deformable registration.
        """
        if ln_key not in self.coord_warper.deformable_models_dict:
            return None
        height, width = self.ln_plane_shape(ln_key)
        yy, xx = np.meshgrid(np.arange(0, height, step, dtype=np.float64), np.arange(0, width, step, dtype=np.float64), indexing="ij")
        registered = np.column_stack([yy.ravel(), xx.ravel()]) * self.he_per_ct
        displaced = self.coord_warper._apply_deformable_displacement(registered, ln_key, grid_shape=yy.shape)
        return ((displaced - registered) / self.he_per_ct).reshape(yy.shape + (2,))

    def evaluate(self, ct_zyx, he_xy, ln_key):
        """Per-landmark errors after every stage, in µm, and of the best 2D transforms (see REFERENCE_STAGES).

        Returns:
            pd.DataFrame: One row per landmark and stage, with the in-plane, out-of-plane and 3D errors, the
                mapped and annotated H&E positions (raw level-0 pixels) and the micro-CT plane point (voxels).
        """
        he_yx = self.he_landmarks_to_raw_yx(he_xy)
        mapped = self.map_ct_landmarks(ct_zyx, ln_key)
        # The best transforms map the CT plane the LN 2D registration ran on onto the raw H&E, leaving one
        # landmark out at a time, so they show what an ideal transform of that family would reach.
        reference_plane_yx, reference_distance = mapped["ln_affine"][2], mapped["ln_affine"][1]
        for stage, model in zip(REFERENCE_STAGES, ["similarity", "affine"]):
            mapped[stage] = (leave_one_out_prediction(reference_plane_yx, he_yx, model), reference_distance, reference_plane_yx)

        rows = []
        for stage, (mapped_yx, out_of_plane_vox, plane_yx) in mapped.items():
            in_plane_um = target_registration_error(he_yx, mapped_yx, spacing_um=self.he_mpp_um)
            out_of_plane_um = out_of_plane_vox * self.ct_spacing_um
            for i in range(len(he_yx)):
                rows.append(
                    {
                        "ln": ln_key,
                        "landmark": i,
                        "stage": stage,
                        "in_plane_um": in_plane_um[i],
                        "out_of_plane_um": out_of_plane_um[i],
                        "tre_3d_um": float(np.hypot(in_plane_um[i], out_of_plane_um[i])),
                        "he_y": he_yx[i, 0],
                        "he_x": he_yx[i, 1],
                        "mapped_y": mapped_yx[i, 0],
                        "mapped_x": mapped_yx[i, 1],
                        "ct_plane_y": plane_yx[i, 0],
                        "ct_plane_x": plane_yx[i, 1],
                        "ct_spacing_um": self.ct_spacing_um,
                    }
                )
        return pd.DataFrame(rows)


def fit_point_transform(source, target, model="affine"):
    """Least-squares 2D transform from source to target points, as a (2, 3) matrix.

    Args:
        model (str): ``"affine"`` (6 parameters) or ``"similarity"`` (rotation, isotropic scale and
            translation; a reflection is allowed, as the two frames can be mirrored).
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if model == "affine":
        solution, *_ = np.linalg.lstsq(np.column_stack([source, np.ones(len(source))]), target, rcond=None)
        return solution.T
    if model == "similarity":
        # Umeyama (1991) without the determinant correction, which is what forbids a reflection.
        source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
        source_c, target_c = source - source_mean, target - target_mean
        U, S, Vt = np.linalg.svd(target_c.T @ source_c / len(source))
        rotation = U @ Vt
        scale = S.sum() / source_c.var(axis=0).sum()
        return np.column_stack([scale * rotation, target_mean - scale * rotation @ source_mean])
    raise ValueError("Unknown model '{}'.".format(model))


def leave_one_out_prediction(source, target, model="affine"):
    """Predicted target of each point by the transform fitted on all the other points."""
    source = np.asarray(source, dtype=np.float64)
    predictions = np.zeros((len(source), 2))
    for i in range(len(source)):
        others = np.arange(len(source)) != i
        matrix = fit_point_transform(source[others], np.asarray(target)[others], model)
        predictions[i] = matrix[:, :2] @ source[i] + matrix[:, 2]
    return predictions


def summarize_landmark_errors(errors, thresholds_um=(50, 100, 200), patch_extent_um=None):
    """Per lymph node and stage: median and mean of each error, the signed out-of-plane median and N.

    Args:
        thresholds_um (tuple): Report the fraction of landmarks whose in-plane and 3D errors are below each.
        patch_extent_um (float, optional): Also report the median in-plane error as a percentage of it.
    """
    errors = errors.assign(abs_out_of_plane_um=errors["out_of_plane_um"].abs())
    grouped = errors.groupby(["sample", "ln", "stage"], sort=False)
    summary = grouped[["in_plane_um", "abs_out_of_plane_um", "tre_3d_um"]].agg(["median", "mean"])
    summary.columns = ["{}_{}".format(name, stat) for name, stat in summary.columns]
    summary["out_of_plane_signed_median_um"] = grouped["out_of_plane_um"].median()
    summary["n_landmarks"] = grouped.size()
    summary["in_plane_median_ct_voxels"] = summary["in_plane_um_median"] / grouped["ct_spacing_um"].first()
    if patch_extent_um is not None:
        summary["in_plane_median_percent_of_patch"] = 100 * summary["in_plane_um_median"] / patch_extent_um
    for threshold in thresholds_um:
        summary["in_plane_fraction_below_{}um".format(threshold)] = grouped["in_plane_um"].apply(lambda e: float((e < threshold).mean()))
        summary["tre_3d_fraction_below_{}um".format(threshold)] = grouped["tre_3d_um"].apply(lambda e: float((e < threshold).mean()))
    return summary.reset_index()
