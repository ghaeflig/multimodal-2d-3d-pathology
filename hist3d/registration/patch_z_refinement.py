"""
Patch-level local refinement between 2D H&E and 3D micro-CT.

Corrects the out-of-plane undulation that a single per-LN oblique plane cannot capture: the
paraffin block bends, so the CT depth matching the H&E varies across the lymph node. Each patch
gets its own transform, optimised jointly over

    tz          out-of-plane depth (voxels)
    tx, ty      in-plane translation (voxels)
    rz          in-plane rotation
    s           isotropic in-plane scale

in a **single** loss rather than in sequence — z and in-plane are coupled, because sampling the
wrong depth shows different anatomy that an in-plane transform would then try to absorb. There is
deliberately no deformable component at the patch level: bounded rigid + isotropic scale only.
Bounds are enforced the same way as the LN-level ``Rigid2DTo3DRegistration`` — a soft barrier
penalty by default, hard clamping otherwise.

The CT is cropped once to a shared z-slab (full x/y) that every patch samples, rather than cached
as one fixed-size cube per patch. That is what lets an in-plane transform read real CT beyond the
patch footprint instead of running off the edge of its cube.

Every patch is scored after refinement and flagged — never dropped — when the alignment looks
untrustworthy, so downstream training can exclude it by choice. See :meth:`compute_patch_quality`.

Primary interface (integrated with RegistrationPipeline):
    1. Call ``build_patch_locations_from_he()`` to tile the segmented H&E image into
       patches and compute per-corner z-coordinates via the PlaneCoordinateMapper.
    2. Pass the resulting numpy arrays directly to ``PatchPlaneToVolRefinement``.
    3. Run ``PatchPlaneToVolRefinement.run()`` to optimise the per-patch transforms.

This interface is exposed through
``RegistrationPipeline.he_microct_ln_patch_z_refinement_pipeline()``, which reuses
the preprocessed H&E and PlaneCoordinateMapper from previous registration steps.

Standalone usage example::

    import SimpleITK as sitk
    from hist3d.registration.patch_z_refinement import (
        build_patch_locations_from_he,
        PatchPlaneToVolRefinement,
    )

    # he_np: (H, W) grayscale at CT resolution (from sample.he_slides[key].data)
    he_np = sitk.GetArrayFromImage(sample.he_slides[key].data).astype("float32")
    mask_np = (he_np > 0).astype("float32")

    crop_z_range = sample.microct_volumes[key].params["registration"]["plane_to_volume"]["crop_z_range"]
    plane_mapper = sample.microct_volumes[key].get_plane_coordinate_mapper()

    patch_df = build_patch_locations_from_he(
        he_np=he_np,
        mask_np=mask_np,
        plane_mapper=plane_mapper,
        ct_patch_size=64,
        tissue_threshold=0.3,
        z_offset=crop_z_range[0],
    )

    # Reload CT with full LN z-range
    sample.microct_volumes[key], _, _ = sample.microct_volume.get_individual_LN(key, crop_z_range=False)
    ct_np = sitk.GetArrayFromImage(sample.microct_volumes[key].data).astype("float32")

    refinement = PatchPlaneToVolRefinement(
        he_np=he_np, ct_np=ct_np,
        patch_locations_df=patch_df,
        ct_patch_size=64,
        z_search_below=15,
        z_search_above=1,
        smoothness_weight=0.01,
        transform_model=("tz", "tx", "ty", "rz", "s"),
        inplane_translation_bounds_fraction=0.1,
    )
    refinement.run(max_epochs=100)

    # delta_z, tx, ty, rz_deg, scale, quality_score and low_confidence per patch
    refined_df = refinement.get_refined_patch_locations()

    # Visual QC: H&E tissue-mask contour on the CT, identity vs refined
    refinement.visualize_mask_on_ct_overlay(patch_idx=42)

    # Extract refined CT slice at full H&E resolution
    ct_slice_refined = refinement.extract_full_ct_slice_at_refined_z(
        ct_np=ct_np,
        he_shape=he_np.shape,
    )
"""

import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import (
    GlobalMutualInformationLoss,
    LocalNormalizedCrossCorrelationLoss,
)
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from torch.utils.data import DataLoader, Dataset

from hist3d.helper.utils import microct_intensity
from hist3d.registration.losses import DINOv3FeatureLoss

# ---------------------------------------------------------------------------
# Patch location builder
# ---------------------------------------------------------------------------


def build_patch_locations_from_he(
    he_np: np.ndarray,
    mask_np: np.ndarray,
    plane_mapper,
    ct_patch_size: int,
    tissue_threshold: float = 0.3,
    z_offset: float = 0.0,
    step: Optional[int] = None,
) -> pd.DataFrame:
    """Build a patch-locations DataFrame from a segmented H&E image and a PlaneCoordinateMapper.

    Tiles the H&E image (at CT resolution) with a regular grid, filters patches by
    tissue fraction, and computes z-corner coordinates via the oblique plane mapper.

    The H&E pixel coordinate system must match the mapper's plane coordinate system
    (guaranteed when the H&E was processed through
    ``he_microct_ln_2d_to_3d_registration_preprocessing`` and the same CT resolution).

    Args:
        he_np: (H, W) grayscale array at CT resolution.
            Typically ``sitk.GetArrayFromImage(sample.he_slides[key].data)``.
        mask_np: (H, W) float or bool array where nonzero means tissue.
            Use ``he_np > 0`` when the H&E has been Otsu-segmented.
        plane_mapper: ``PlaneCoordinateMapper`` from the plane-to-volume registration.
            Call ``sample.microct_volumes[key].get_plane_coordinate_mapper()``.
        ct_patch_size: Patch size in CT voxels (square patches).
        tissue_threshold: Minimum fraction of tissue pixels required to keep a patch.
            Default 0.3.
        z_offset: Added to all mapper z-coordinates to convert from the cropped-volume
            coordinate frame to the full individual-LN coordinate frame.
            Use ``crop_z_range[0]`` from
            ``sample.microct_volumes[key].params["registration"]["plane_to_volume"]``.
        step: Grid stride in pixels. Defaults to ``ct_patch_size`` (non-overlapping).

    Returns:
        pd.DataFrame with columns:
            x_ct, y_ct — top-left corner of the patch in CT pixel space.
            z_plane_tl, z_plane_tr, z_plane_br, z_plane_bl — z-coordinate in full
                LN volume space at each corner of the oblique CT plane.
            tissue_fraction — fraction of tissue pixels in the H&E patch.
    """
    H, W = he_np.shape[:2]
    step = step or ct_patch_size
    mask_f = mask_np.astype(np.float32)

    records = []
    for y0 in range(0, H - ct_patch_size + 1, step):
        for x0 in range(0, W - ct_patch_size + 1, step):
            tissue_frac = float(mask_f[y0 : y0 + ct_patch_size, x0 : x0 + ct_patch_size].mean())
            if tissue_frac < tissue_threshold:
                continue

            # Corners in (y, x) plane-pixel order: TL, TR, BR, BL
            corners_yx = np.array(
                [
                    [y0, x0],
                    [y0, x0 + ct_patch_size - 1],
                    [y0 + ct_patch_size - 1, x0 + ct_patch_size - 1],
                    [y0 + ct_patch_size - 1, x0],
                ],
                dtype=np.float64,
            )

            # map_points_plane_to_volume returns (N, 3) with columns (x_vol, y_vol, z_vol)
            vol_coords = plane_mapper.map_points_plane_to_volume(corners_yx)
            z_tl = float(vol_coords[0, 2]) + z_offset
            z_tr = float(vol_coords[1, 2]) + z_offset
            z_br = float(vol_coords[2, 2]) + z_offset
            z_bl = float(vol_coords[3, 2]) + z_offset

            records.append(
                {
                    "x_ct": int(x0),
                    "y_ct": int(y0),
                    "z_plane_tl": z_tl,
                    "z_plane_tr": z_tr,
                    "z_plane_br": z_br,
                    "z_plane_bl": z_bl,
                    "tissue_fraction": tissue_frac,
                }
            )

    df = pd.DataFrame(records)
    print(f"Built {len(df)} patches with tissue_fraction >= {tissue_threshold} (ct_patch_size={ct_patch_size}).")
    return df


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class PatchZRefinementDataset(Dataset):
    """Dataset for per-patch local refinement between H&E and micro-CT.

    Takes preprocessed numpy arrays directly. Rather than caching one CT cube per patch, the CT
    is cropped **once** to a single z-slab spanning every patch's search range, keeping the full
    x/y extent. Patches then sample that shared slab (see
    :meth:`PatchPlaneToVolRefinement._sample_ct_slice`), which:

    - lets an in-plane transform read real CT outside the patch footprint, instead of running
      off the edge of a fixed-size cube;
    - stores each voxel once instead of once per overlapping patch;
    - makes the z search range an explicit bound rather than an array dimension.

    With ``use_global_z_reference=True`` every patch anchors at the same z, so the slab is exactly
    ``z_search_below + z_search_above + 1`` deep. In legacy mode the anchors differ and the slab
    spans their union; the sampling path is otherwise identical.

    Args:
        he_np: (H, W) grayscale H&E at CT resolution.
        ct_np: (Z, Y, X) CT volume — full individual-LN z-range.
        patch_locations_df: DataFrame with x_ct, y_ct, z_plane_tl/tr/br/bl.
            Build with :func:`build_patch_locations_from_he`.
        ct_patch_size: CT patch size in voxels (square).
        z_search_below: Number of CT slices BELOW (earlier indices) the z-anchor. Default 15.
        z_search_above: Number of CT slices ABOVE (later indices) the z-anchor. Default 1.
        normalize: Normalise each patch to [0, 1] using per-patch min/max.
        use_global_z_reference: If True (default), all patches anchor at one global z-reference.
            If False, each patch anchors at its own plane z (legacy, NOT RECOMMENDED).
        ct_tissue_threshold: If not None, precompute ``ct_occupancy`` — a (n_patches, stack_depth)
            array giving, for every candidate z of every patch, the fraction of voxels whose **raw**
            intensity exceeds this threshold (i.e. tissue rather than air/paraffin). Used by the
            occupancy penalty of :class:`PatchPlaneToVolRefinement`. Typical values: 50–100.

    Attributes:
        ct_slab: (Ds, Y, X) the shared z-slab.
        z_anchor: (n_patches,) per-patch z anchor in full-LN volume coordinates.
        z_slab_origin: z index in the volume that maps to slab index 0.
    """

    def __init__(
        self,
        he_np: np.ndarray,
        ct_np: np.ndarray,
        patch_locations_df: pd.DataFrame,
        ct_patch_size: int,
        z_search_below: int = 15,
        z_search_above: int = 1,
        normalize: bool = True,
        use_global_z_reference: bool = True,
        ct_tissue_threshold: Optional[float] = None,
    ):
        self.he_np = he_np.astype(np.float32)
        self.patch_locations_df = patch_locations_df.reset_index(drop=True)
        self.ct_patch_size = ct_patch_size
        self.z_search_below = z_search_below
        self.z_search_above = z_search_above
        self.stack_depth = z_search_below + z_search_above + 1
        self.normalize = normalize
        self.use_global_z_reference = use_global_z_reference
        self.ct_tissue_threshold = ct_tissue_threshold

        corner_z = self.patch_locations_df[["z_plane_tl", "z_plane_tr", "z_plane_br", "z_plane_bl"]].values

        if use_global_z_reference:
            self.z_reference = int(np.max(corner_z))
            self.z_anchor = np.full(len(self.patch_locations_df), float(self.z_reference), dtype=np.float32)
            print(f"Global z-reference: {self.z_reference} (int(max(z_plane_*)) across all {len(self.z_anchor)} patches)")
        else:
            self.z_reference = None
            self.z_anchor = np.round(corner_z.mean(axis=1)).astype(np.float32)
            print(
                f"WARNING: Using per-patch z-reference (legacy mode, not recommended). "
                f"z_anchor range=[{self.z_anchor.min():.0f}, {self.z_anchor.max():.0f}]"
            )

        # A single z-slab covers every patch's search range: all sampling happens between
        # min(z_anchor) - z_search_below and max(z_anchor) + z_search_above. With a global
        # z-reference the anchors are identical and the slab is exactly stack_depth deep.
        self.z_slab_origin = int(np.floor(self.z_anchor.min())) - z_search_below
        z_slab_end = int(np.ceil(self.z_anchor.max())) + z_search_above + 1
        self.ct_slab = self._extract_slab(ct_np.astype(np.float32), self.z_slab_origin, z_slab_end)

        slab_mb = self.ct_slab.nbytes / 1e6
        print(
            f"Extracted CT z-slab [{self.z_slab_origin}, {z_slab_end}) for {len(self.patch_locations_df)} patches: "
            f"shape={self.ct_slab.shape} ({slab_mb:.0f} MB)."
        )

        # Per-patch min-max stats are taken over the same zero-padded (stack_depth, ps, ps)
        # cube the previous implementation normalised over, so the metric is unchanged.
        # Min-max is affine and therefore commutes with the bilinear grid_sample: normalising
        # the sampled slice with these stats is identical to normalising the cube then sampling.
        self.ct_norm_min, self.ct_norm_range = self._compute_patch_norm_stats()

        # Occupancy curves are computed on the RAW slab — the threshold is in native CT
        # intensity units.
        self.ct_occupancy = self._compute_ct_occupancy() if ct_tissue_threshold is not None else None

    @staticmethod
    def _extract_slab(ct_np: np.ndarray, z0: int, z1: int) -> np.ndarray:
        """Crop the CT volume to ``[z0, z1)`` in z, keeping the full x/y extent.

        Out-of-volume z is zero-filled, matching the zero-padding the per-patch extraction
        used to apply.

        Returns:
            np.ndarray of shape (z1 - z0, Y, X).
        """
        D, H_vol, W_vol = ct_np.shape
        slab = np.zeros((z1 - z0, H_vol, W_vol), dtype=np.float32)
        z0_c, z1_c = max(0, z0), min(D, z1)
        if z1_c > z0_c:
            slab[z0_c - z0 : z1_c - z0] = ct_np[z0_c:z1_c]
        return slab

    def _patch_cube(self, idx: int) -> np.ndarray:
        """The zero-padded (stack_depth, ps, ps) cube for patch ``idx``, read from the slab.

        Only used to derive normalisation and occupancy statistics — the optimiser samples the
        slab directly.
        """
        row = self.patch_locations_df.iloc[idx]
        _, H_vol, W_vol = self.ct_slab.shape
        ps = self.ct_patch_size

        z0 = int(round(self.z_anchor[idx])) - self.z_search_below - self.z_slab_origin
        x0, y0 = int(row["x_ct"]), int(row["y_ct"])

        cube = np.zeros((self.stack_depth, ps, ps), dtype=np.float32)
        y0_c, y1_c = max(0, y0), min(H_vol, y0 + ps)
        x0_c, x1_c = max(0, x0), min(W_vol, x0 + ps)
        if y1_c > y0_c and x1_c > x0_c:
            cube[:, y0_c - y0 : y1_c - y0, x0_c - x0 : x1_c - x0] = self.ct_slab[z0 : z0 + self.stack_depth, y0_c:y1_c, x0_c:x1_c]
        return cube

    def _compute_patch_norm_stats(self) -> tuple:
        """Per-patch min and (max - min) of the CT cube, for [0, 1] normalisation.

        Returns:
            (min, range) — two float32 arrays of shape (n_patches,). ``range`` is 1.0 where the
            cube is constant, so normalisation is a no-op there (as before).
        """
        n = len(self.patch_locations_df)
        c_min = np.zeros(n, dtype=np.float32)
        c_range = np.ones(n, dtype=np.float32)
        if not self.normalize:
            return c_min, c_range

        for i in range(n):
            cube = self._patch_cube(i)
            lo, hi = float(cube.min()), float(cube.max())
            c_min[i] = lo
            c_range[i] = (hi - lo) if hi > lo else 1.0
        return c_min, c_range

    def _compute_ct_occupancy(self) -> np.ndarray:
        """Fraction of tissue voxels in each slice of each patch's CT cube.

        Returns:
            np.ndarray of shape (n_patches, stack_depth), values in [0, 1].
            Entry [i, d] is the fraction of voxels in slice ``d`` of patch ``i``'s cube
            whose raw intensity exceeds ``ct_tissue_threshold``.

        Note:
            The curve is a function of z only — it is measured on the patch's nominal, axis-aligned
            footprint and therefore ignores the in-plane transform. The occupancy term exists to
            reject z-positions that land in air or paraffin, and the in-plane parameters are bounded
            to a small fraction of the patch, so the approximation is intentional.
        """
        occupancy = np.stack(
            [(self._patch_cube(i) > self.ct_tissue_threshold).mean(axis=(1, 2)) for i in range(len(self.patch_locations_df))]
        )
        occupancy = occupancy.astype(np.float32)
        print(
            f"Computed CT occupancy (threshold={self.ct_tissue_threshold}): shape={occupancy.shape}, "
            f"range=[{occupancy.min():.3f}, {occupancy.max():.3f}], mean={occupancy.mean():.3f}"
        )
        return occupancy

    def __len__(self) -> int:
        return len(self.patch_locations_df)

    def __getitem__(self, idx: int) -> dict:
        row = self.patch_locations_df.iloc[idx]
        x0, y0 = int(row["x_ct"]), int(row["y_ct"])

        # H&E patch at CT resolution (same pixel coordinates)
        he_patch = self.he_np[y0 : y0 + self.ct_patch_size, x0 : x0 + self.ct_patch_size].copy()
        if self.normalize:
            h_min, h_max = he_patch.min(), he_patch.max()
            if h_max > h_min:
                he_patch = (he_patch - h_min) / (h_max - h_min)

        # No CT here: the model samples the shared slab with the patch's current transform.
        return {
            "he_patch": torch.from_numpy(he_patch).unsqueeze(0),  # (1, H, W)
            "patch_idx": torch.tensor(idx, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class PatchPlaneToVolRefinement(pl.LightningModule):
    """Joint per-patch local refinement between 2D H&E and 3D micro-CT.

    For each patch, estimates an out-of-plane depth Δz (CT voxels) **together with** an in-plane
    rigid + isotropic-scale transform (tx, ty, rz, s), by maximising image similarity between the
    H&E patch and the CT slice sampled under that transform. All parameters share one loss and one
    ``grid_sample``: optimising z first and the in-plane transform afterwards converges to a worse
    optimum, because a wrong depth shows different anatomy that the in-plane transform then tries
    to absorb.

    **Global z-reference.** By default all patches anchor at the same z (the max plane z across
    patches), so Δz is directly comparable between them — which is what makes the cross-patch
    smoothness term meaningful and the reconstruction a single global plane plus a Δz field.

    **Slab sampling.** The CT is cropped once to a shared z-slab keeping the full x/y extent, and
    every patch samples that slab (see :meth:`_sample_ct_slice`). A per-patch cube of the patch's
    own footprint would leave in-plane translation nothing real to translate onto.

    **Constrained, not deformable.** There is no B-spline at the patch level. Every parameter is
    bounded, using the same convention as the LN-level ``Rigid2DTo3DRegistration``: a soft barrier
    penalty that starts within 10% of each bound (``use_soft_constraints=True``, the default), or
    hard clamping in ``on_before_zero_grad``. Note that interpolating the per-patch transforms
    across the LN already yields a displacement field whose effective control-point spacing is the
    patch step — finer than the LN-level B-spline, but far better conditioned.

    **Assumptions:**
    - The global oblique plane alignment is encoded in the z_plane_* columns of
      ``patch_locations_df`` (built by :func:`build_patch_locations_from_he`).
    - The H&E–CT x–y alignment is already close (affine + deformable at the LN level); the
      in-plane parameters here are a bounded correction, not a second registration.
    - Locally, the correct CT slice is parallel to the global oblique plane
      (no additional tilt is estimated).

    **Integration with RegistrationPipeline:**
    Pass the preprocessed H&E from ``sample.he_slides[key].data`` and the full-range
    CT from ``sample.microct_volumes[key].data`` (after reloading with
    ``get_individual_LN(crop_z_range=False)``).
    The ``patch_locations_df`` should be built with :func:`build_patch_locations_from_he`.

    Args:
        he_np: (H, W) grayscale H&E at CT resolution.
        ct_np: (Z, Y, X) CT volume — full individual-LN z-range.
        patch_locations_df: DataFrame with x_ct, y_ct, z_plane_tl/tr/br/bl.
        ct_patch_size: Patch size in CT voxels.
        z_search_below: Number of CT slices BELOW (earlier indices) the expected z. Default 15.
        z_search_above: Number of CT slices ABOVE (later indices) the expected z. Default 1.
        lr: Adam learning rate. Default 1e-2.
        loss_name: ``"lncc"`` (Local Normalised Cross-Correlation, default) or
            ``"mse"`` or ``"mi"`` or ``"mi_lncc"``.
        lncc_kernel_size: Kernel size for the LNCC loss, in **voxels**. Default 9. Ignored when
            ``lncc_kernel_size_um`` is set.
        lncc_kernel_size_um: Kernel size for the LNCC loss in **micrometres**, converted to voxels
            with ``ct_spacing_um``. Prefer this: CT spacing varies across the database (roughly
            9–15.5 um), so a kernel fixed in voxels measures structure at a physical scale that
            differs by ~1.7x between samples, and the resulting metric is not comparable between
            them. Requires ``ct_spacing_um``. Default None (use ``lncc_kernel_size``).
        ct_spacing_um: CT voxel spacing in micrometres. Only needed for ``lncc_kernel_size_um``.
        smoothness_weight: Weight for L2 penalty on Δz differences between
            spatially adjacent patches. 0 disables it. Default 0.
        occupancy_weight: Weight for the tissue-occupancy penalty. 0 (default) disables it.
            When > 0, a CT slice whose tissue-voxel fraction disagrees with the H&E patch's
            ``tissue_fraction`` by more than ``occupancy_tolerance`` is penalised. This steers
            the optimiser away from slices that contain only part of the tissue and are
            otherwise air or paraffin artefacts — such slices can score well on intensity
            similarity while being anatomically wrong.
            Scale note: the penalty is ``(mismatch - tolerance)**2``, bounded by ~0.8 and in
            practice ~0.01–0.1, whereas LNCC/MI data losses are O(1). Weights of order 10–50
            are therefore needed for the term to influence the solution; 1.0 is near-negligible.
        ct_tissue_threshold: CT intensity above which a voxel counts as tissue, on the stored
            calibrated scale (air=0, paraffin=4000). Default is 115 on the legacy 0-255 scale, i.e.
            1.15x paraffin. Only used when ``occupancy_weight > 0``.
        occupancy_tolerance: Allowed difference between the CT slice's tissue fraction
            and the H&E patch's ``tissue_fraction`` before any penalty applies. Default 0.1
            (10 percentage points). Only used when ``occupancy_weight > 0``.
        occupancy_penalty_mode: Direction of the occupancy penalty. ``"deficit"`` (default)
            penalises only CT slices with *more background* than the H&E patch (a tissue
            deficit) and never penalises slices with more tissue than the H&E — appropriate
            here because the H&E section is cut outside the CT block and may legitimately
            show less tissue than nearby CT slices. ``"symmetric"`` penalises both directions.
            Only used when ``occupancy_weight > 0``.
        inplane_smoothness_weights: Cross-patch consistency weights for the in-plane parameters,
            with keys ``txy``, ``rz`` and ``s``. ``txy=None`` (default) reuses
            ``smoothness_weight``, since both are in voxels. Beware the units: ``rz`` differences
            are in rad^2 and ``s`` differences dimensionless, so for a comparable fraction of
            their bounds they are ~1e4 smaller than ``tz``/``txy`` and need proportionally larger
            weights. With overlapping patches the ``txy`` term is not a light prior — neighbours
            share content, so it is what keeps the implied displacement field single-valued.
        transform_model: Which parameters to optimise, any subset of
            ``("tz", "tx", "ty", "rz", "s")``. Defaults to all of them. Excluded parameters are
            frozen at identity and dropped from the optimiser; the state_dict shape is unaffected.
        inplane_translation_bounds: Explicit in-plane translation bounds in voxels. Default None,
            i.e. derived from ``inplane_translation_bounds_fraction``.
        inplane_translation_bounds_fraction: In-plane translation bound as a fraction of the patch
            size, used when ``inplane_translation_bounds`` is None. Default 0.1 (±10%).
        inplane_rotation_bounds_deg: In-plane rotation bounds in degrees. Default (-10, 10).
            None disables the bound.
        inplane_scale_bounds: Isotropic in-plane scale bounds. Default (0.95, 1.05), matching the
            LN level. None disables the bound.
        z_translation_bounds: Δz bounds in voxels. Default None → ``(-z_search_below,
            z_search_above)``, i.e. the search range.
        use_soft_constraints: Penalise parameters approaching their bounds instead of hard
            clamping, as at the LN level. Default True.
        constraint_penalty_weight: Weight of the soft bound penalty. Default 0.1.
        inplane_lr_scale: Per-parameter learning-rate multipliers relative to ``lr``, with keys
            ``txy``, ``rz`` and ``s``. ``tz``/``txy`` are in voxels while ``rz`` is in radians and
            ``s`` is bounded to ~±0.05, so a shared rate would move scale across its whole
            admissible range in one step. Default {"txy": 1.0, "rz": 0.02, "s": 0.02}.
        psr_threshold: Flag patches whose peak-to-sidelobe ratio falls **below** this value.
            The PSR is dimensionless and comparable across samples, so unlike a raw-metric cut
            this threshold can be calibrated once and reused. Default None (disabled) until you
            have looked at a PSR distribution. See :meth:`compute_patch_quality`.
        psr_exclusion_radius: Half-width, in voxels, of the region around the chosen depth
            excluded from the PSR sidelobe statistics. Default 2.0.
        quality_robust_k: Flag patches whose raw metric is worse than median + k·MAD **within the
            LN**. Default 3.0. None disables it. Complements ``psr_threshold``: this one is
            relative and cannot see a uniformly misregistered LN, that one is absolute.
        bound_saturation_tolerance: How close to a bound counts as saturated, as a fraction of the
            bound range. Default 0.02.
        batch_size: Patches per training step. Default 8.
        num_workers: DataLoader workers. Default 0.
        normalize: Normalise patches to [0, 1]. Default True.
        use_global_z_reference: If True (default), all patches anchor at the same global
            z-reference. If False, each patch anchors at its own plane z (legacy, NOT RECOMMENDED).
        loss_weights: Dict with keys 'mi' and 'lncc' for weighted combination in 'mi_lncc' mode.
    """

    #: Every parameter the joint refinement can optimise, in canonical order.
    TRANSFORM_PARAMS = ("tz", "tx", "ty", "rz", "s")

    @staticmethod
    def _resolve_lncc_kernel_size(kernel_size: int, kernel_size_um: Optional[float], ct_spacing_um: Optional[float]) -> int:
        """LNCC kernel size in voxels, optionally converted from micrometres.

        A kernel fixed in voxels spans a different physical extent in every sample, because CT
        spacing varies across the database — which makes the metric incomparable between samples
        before any other consideration. Specifying it in micrometres fixes the physical scale.

        The match cannot be exact: a convolution kernel must be an odd integer number of voxels,
        so the requested size is rounded to the nearest odd value (minimum 3). The residual error
        is at most one voxel, versus the ~1.7x spread a voxel-fixed kernel produces.
        """
        if kernel_size_um is None:
            return int(kernel_size)

        if ct_spacing_um is None or ct_spacing_um <= 0:
            raise ValueError(f"lncc_kernel_size_um={kernel_size_um} requires a positive ct_spacing_um (got {ct_spacing_um}).")

        resolved = int(round(kernel_size_um / ct_spacing_um))
        resolved = max(3, resolved)
        if resolved % 2 == 0:
            resolved += 1

        achieved_um = resolved * ct_spacing_um
        print(
            f"LNCC kernel: requested {kernel_size_um:.1f} um at {ct_spacing_um:.2f} um/voxel -> {resolved} voxels "
            f"({achieved_um:.1f} um, {100 * (achieved_um - kernel_size_um) / kernel_size_um:+.1f}% — odd-integer rounding)."
        )
        return resolved

    def __init__(
        self,
        he_np: np.ndarray,
        ct_np: np.ndarray,
        patch_locations_df: pd.DataFrame,
        ct_patch_size: int,
        z_search_below: int = 15,
        z_search_above: int = 1,
        lr: float = 1e-2,
        loss_name: str = "lncc",
        lncc_kernel_size: int = 9,
        lncc_kernel_size_um: Optional[float] = None,
        ct_spacing_um: Optional[float] = None,
        smoothness_weight: float = 0.0,
        inplane_smoothness_weights: dict = {"txy": None, "rz": 0.0, "s": 0.0},
        occupancy_weight: float = 0.0,
        ct_tissue_threshold: float = microct_intensity(115.0),
        occupancy_tolerance: float = 0.2,
        occupancy_penalty_mode: str = "deficit",
        transform_model: tuple = ("tz", "tx", "ty", "rz", "s"),
        inplane_translation_bounds: Optional[tuple] = None,
        inplane_translation_bounds_fraction: float = 0.1,
        inplane_rotation_bounds_deg: Optional[tuple] = (-10.0, 10.0),
        inplane_scale_bounds: Optional[tuple] = (0.95, 1.05),
        z_translation_bounds: Optional[tuple] = None,
        use_soft_constraints: bool = True,
        constraint_penalty_weight: float = 0.1,
        inplane_lr_scale: dict = {"txy": 1.0, "rz": 0.02, "s": 0.02},
        psr_threshold: Optional[float] = None,
        psr_exclusion_radius: float = 2.0,
        quality_robust_k: Optional[float] = 3.0,
        bound_saturation_tolerance: float = 0.02,
        batch_size: int = 8,
        num_workers: int = 0,
        normalize: bool = True,
        use_global_z_reference: bool = True,
        loss_weights: dict = {"mi": 1.0, "lncc": 1.0},
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["he_np", "ct_np", "patch_locations_df"])

        self.patch_locations_df = patch_locations_df.reset_index(drop=True)
        self.ct_patch_size = ct_patch_size
        self.lr = lr
        self.loss_name = loss_name.lower()
        self.smoothness_weight = smoothness_weight
        self.occupancy_weight = occupancy_weight
        self.occupancy_tolerance = occupancy_tolerance
        self.occupancy_penalty_mode = occupancy_penalty_mode.lower()
        self.z_search_below = z_search_below
        self.z_search_above = z_search_above
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_soft_constraints = use_soft_constraints
        self.constraint_penalty_weight = constraint_penalty_weight
        self.inplane_lr_scale = dict(inplane_lr_scale)
        self.psr_threshold = psr_threshold
        self.psr_exclusion_radius = psr_exclusion_radius
        self.quality_robust_k = quality_robust_k
        self.bound_saturation_tolerance = bound_saturation_tolerance
        self.lncc_kernel_size = self._resolve_lncc_kernel_size(lncc_kernel_size, lncc_kernel_size_um, ct_spacing_um)

        unknown = set(transform_model) - set(self.TRANSFORM_PARAMS)
        if unknown:
            raise ValueError(f"Unknown transform_model entries {sorted(unknown)}. Choose from {self.TRANSFORM_PARAMS}.")
        if not transform_model:
            raise ValueError("transform_model must enable at least one parameter.")
        self.transform_model = tuple(p for p in self.TRANSFORM_PARAMS if p in transform_model)

        self.smoothness_weights = {
            "tz": smoothness_weight,
            # txy shares tz's units (voxels), so it defaults to the same weight.
            "txy": smoothness_weight if inplane_smoothness_weights.get("txy") is None else inplane_smoothness_weights["txy"],
            "rz": inplane_smoothness_weights.get("rz", 0.0) or 0.0,
            "s": inplane_smoothness_weights.get("s", 0.0) or 0.0,
        }

        if self.occupancy_penalty_mode not in ("deficit", "symmetric"):
            raise ValueError(f"Unknown occupancy_penalty_mode '{occupancy_penalty_mode}'. Choose 'deficit' or 'symmetric'.")

        if occupancy_weight > 0 and "tissue_fraction" not in self.patch_locations_df.columns:
            raise ValueError(
                "occupancy_weight > 0 requires a 'tissue_fraction' column in patch_locations_df. "
                "Build the DataFrame with build_patch_locations_from_he()."
            )

        # ---- Parameter bounds (LN-level convention: degrees in, radians stored) ----
        if inplane_translation_bounds is None:
            t_max = inplane_translation_bounds_fraction * ct_patch_size
            inplane_translation_bounds = (-t_max, t_max)
        self.inplane_translation_bounds = tuple(inplane_translation_bounds)

        self.inplane_rotation_bounds = (
            tuple(r * np.pi / 180 for r in inplane_rotation_bounds_deg) if inplane_rotation_bounds_deg is not None else None
        )
        self.inplane_scale_bounds = tuple(inplane_scale_bounds) if inplane_scale_bounds is not None else None
        # The z bound used to be implicit in the extracted stack depth; with slab sampling it is
        # an explicit bound, penalised and clamped like every other parameter.
        self.z_translation_bounds = tuple(z_translation_bounds) if z_translation_bounds is not None else (-z_search_below, z_search_above)

        n_patches = len(self.patch_locations_df)
        # Per-patch transform, initialised at identity. Inactive parameters stay at identity and
        # are excluded from the optimiser, so the state_dict shape never depends on transform_model.
        self.delta_z = nn.Parameter(torch.zeros(n_patches, dtype=torch.float32))
        self.inplane_translation = nn.Parameter(torch.zeros(n_patches, 2, dtype=torch.float32))
        self.inplane_rotation = nn.Parameter(torch.zeros(n_patches, 1, dtype=torch.float32))
        self.inplane_scale = nn.Parameter(torch.ones(n_patches, 1, dtype=torch.float32))

        # Excluding an inactive parameter from the optimiser is not enough: it would still be a
        # registered Parameter that never reaches the loss, which DDP rejects as unused. Freezing
        # it here keeps the state_dict shape constant and keeps DDP happy.
        self.delta_z.requires_grad_(self._active("tz"))
        self.inplane_translation.requires_grad_(self._active("tx") or self._active("ty"))
        self.inplane_rotation.requires_grad_(self._active("rz"))
        self.inplane_scale.requires_grad_(self._active("s"))

        print(
            f"Transform model: {self.transform_model} | translation bounds {self.inplane_translation_bounds} vox "
            f"({inplane_translation_bounds_fraction:.0%} of {ct_patch_size}) | rotation bounds {inplane_rotation_bounds_deg} deg | "
            f"scale bounds {self.inplane_scale_bounds} | z bounds {self.z_translation_bounds} vox"
        )

        self._set_step_between_patches()  # for smoothness regularisation

        self._dataset = PatchZRefinementDataset(
            he_np=he_np,
            ct_np=ct_np,
            patch_locations_df=self.patch_locations_df,
            ct_patch_size=ct_patch_size,
            z_search_below=z_search_below,
            z_search_above=z_search_above,
            normalize=normalize,
            use_global_z_reference=use_global_z_reference,
            ct_tissue_threshold=ct_tissue_threshold if occupancy_weight > 0 else None,
        )

        # Slab + geometry as buffers so they follow the module across devices.
        self.register_buffer("_ct_slab", torch.from_numpy(self._dataset.ct_slab), persistent=False)
        self.register_buffer("_z_anchor", torch.from_numpy(self._dataset.z_anchor), persistent=False)
        self.register_buffer("_ct_norm_min", torch.from_numpy(self._dataset.ct_norm_min), persistent=False)
        self.register_buffer("_ct_norm_range", torch.from_numpy(self._dataset.ct_norm_range), persistent=False)
        self._z_slab_origin = float(self._dataset.z_slab_origin)
        self._normalize_ct = normalize

        half = (ct_patch_size - 1) / 2.0
        self.register_buffer(
            "_patch_centre",
            torch.from_numpy(
                np.stack(
                    [
                        self.patch_locations_df["x_ct"].values.astype(np.float32) + half,
                        self.patch_locations_df["y_ct"].values.astype(np.float32) + half,
                    ],
                    axis=1,
                )
            ),  # (N, 2) in (x, y)
            persistent=False,
        )

        if occupancy_weight > 0:
            self.register_buffer("_ct_occupancy", torch.from_numpy(self._dataset.ct_occupancy))  # (N, D)
            self.register_buffer(
                "_he_tissue_fraction",
                torch.from_numpy(self.patch_locations_df["tissue_fraction"].values.astype(np.float32)),  # (N,)
            )

        if self.loss_name == "lncc":
            self._loss_fn = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=self.lncc_kernel_size, reduction="mean")
        elif self.loss_name == "mse":
            self._loss_fn = nn.MSELoss()
        elif self.loss_name == "mi":
            self._loss_fn = GlobalMutualInformationLoss()
        elif self.loss_name == "mi_lncc":
            lncc = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=self.lncc_kernel_size, reduction="mean")
            mi = GlobalMutualInformationLoss()
            self._loss_fn = lambda x, y: loss_weights["lncc"] * lncc(x, y) + loss_weights["mi"] * mi(x, y)
        elif self.loss_name == "dino":
            self._loss_fn = DINOv3FeatureLoss(resize_size_img1=224, resize_size_img2=224, layer="cls", metric="cosine", device=self.device)
        else:
            raise ValueError(f"Unknown loss_name '{loss_name}'. Choose 'lncc', 'mse', 'mi', 'mi_lncc'.")

        if any(w > 0 for w in self.smoothness_weights.values()):
            self._build_neighbor_structure()

    def get_z_global_reference(self) -> int:
        """Return the global z-reference (mean z across all patches)."""
        return self._dataset.z_reference

    def _all_he_patches(self, device) -> torch.Tensor:
        """Every normalised H&E patch as one (N, 1, ps, ps) tensor on ``device``."""
        ps = self.ct_patch_size
        n = len(self.patch_locations_df)
        xs = self.patch_locations_df["x_ct"].values.astype(np.int32)
        ys = self.patch_locations_df["y_ct"].values.astype(np.int32)

        patches = np.stack([self._dataset.he_np[ys[i] : ys[i] + ps, xs[i] : xs[i] + ps] for i in range(n)])
        flat = patches.reshape(n, -1).astype(np.float32)
        lo = flat.min(1, keepdims=True)
        rng = flat.max(1, keepdims=True) - lo
        rng[rng == 0] = 1.0
        flat = (flat - lo) / rng
        return torch.from_numpy(flat.reshape(n, ps, ps)).unsqueeze(1).to(device)

    def _initialize_delta_z_from_grid_search(self):
        """Pre-initialize delta_z by grid-searching all z values across ALL patches simultaneously.

        Evaluated at an identity in-plane transform, so this stays a pure z search: it fixes the
        out-of-plane depth that the joint optimisation then refines together with the in-plane
        parameters. Sampling goes through :meth:`_sample_ct_slice`, so the candidate slices are
        produced by exactly the same code path as training.
        """
        self.eval()
        print("Pre-initializing delta_z via grid search (fully vectorized across all patches)...")

        device = self.delta_z.device
        z_values = self.z_values()
        z_values_torch = torch.from_numpy(z_values).float().to(device)  # (num_z,)
        num_z = len(z_values_torch)
        num_patches = len(self.patch_locations_df)

        start_load = time.time()

        with torch.no_grad():
            all_he_patches = self._all_he_patches(device)  # (N, 1, ps, ps)
            all_idx = torch.arange(num_patches, device=device)
            identity = {
                "txy": torch.zeros(num_patches, 2, device=device),
                "rz": torch.zeros(num_patches, 1, device=device),
                "s": torch.ones(num_patches, 1, device=device),
            }

            load_time = time.time() - start_load
            print(f"  H&E patches prepared in {load_time:.2f}s")

            losses_matrix = torch.zeros(num_patches, num_z, device=device)

            print(f"Computing losses for all z-values ({num_z} values)...")
            search_start = time.time()
            for z_idx in range(num_z):
                if (z_idx + 1) % max(1, num_z // 4) == 0 or z_idx == num_z - 1:
                    print(f"  Processing z-value {z_idx + 1}/{num_z} (z={z_values_torch[z_idx]:.2f})")

                dz = z_values_torch[z_idx].expand(num_patches)
                ct_slices_all = self._sample_ct_slice(all_idx, override={"tz": dz, **identity})  # (N, 1, ps, ps)

                # Compute losses for all patches at once — NO Python loop
                losses_all = self._compute_per_sample_losses(all_he_patches, ct_slices_all)  # (num_patches,)

                if self.occupancy_weight > 0:
                    # Penalise this candidate slice per patch, so argmin cannot land on a
                    # z where the CT patch is mostly air/artefact despite a good similarity score.
                    occ_z = self._occupancy_at_z(all_idx, dz)  # (num_patches,)
                    penalty = self._occupancy_penalty_per_patch(occ_z, self._he_tissue_fraction)
                    losses_all = losses_all + self.occupancy_weight * penalty

                losses_matrix[:, z_idx] = losses_all

            search_time = time.time() - search_start
            print(f"  Loss computation completed in {search_time:.2f}s")

            # Find best z for each patch using argmin across z-axis
            best_z_idx = torch.argmin(losses_matrix, dim=1)  # (num_patches,)
            best_z_values = z_values_torch[best_z_idx]  # (num_patches,)

        best_deltas = best_z_values.cpu().numpy()

        # Update model parameter
        self.delta_z.data = torch.from_numpy(best_deltas).to(device)
        total_time = time.time() - start_load
        print(
            f"  delta_z initialized: mean={best_deltas.mean():.2f}, std={best_deltas.std():.2f}, "
            f"range=[{best_deltas.min():.2f}, {best_deltas.max():.2f}]"
        )
        print(f"  Total initialization time: {total_time:.2f}s (load: {load_time:.2f}s, search: {search_time:.2f}s)")
        self.patch_locations_df["delta_z_init"] = best_deltas  # Add to DataFrame for reference

    # ------------------------------------------------------------------
    # Spatial neighbour graph for smoothness regularisation
    # ------------------------------------------------------------------
    def _set_step_between_patches(self):
        self._step_between_patches = self.ct_patch_size
        # Auto-detect the grid step from patch coordinates
        # Works for both overlapping (step < ct_patch_size) and non-overlapping patches
        df = self.patch_locations_df
        x_coords = sorted(df["x_ct"].unique())
        y_coords = sorted(df["y_ct"].unique())

        # Find the grid step as the minimum difference between consecutive unique coordinates
        step = self.ct_patch_size  # fallback if only 1 row/column
        if len(x_coords) > 1:
            x_diffs = np.diff(x_coords)
            step = int(x_diffs.min())
        elif len(y_coords) > 1:
            y_diffs = np.diff(y_coords)
            step = int(y_diffs.min())

        self._step_between_patches = step

    def _build_neighbor_structure(self):
        """Build adjacent patch-index pairs for the smoothness regularisation term.

        Two patches are neighbours when their (x_ct, y_ct) differ by exactly
        the grid step in one axis (directly adjacent on the grid, whether
        overlapping or non-overlapping).
        """
        df = self.patch_locations_df

        coord_to_idx: dict = {}
        for i, row in df.iterrows():
            coord_to_idx[(int(row["x_ct"]), int(row["y_ct"]))] = i

        pairs = []
        for i, row in df.iterrows():
            x, y = int(row["x_ct"]), int(row["y_ct"])
            for dx, dy in [(self._step_between_patches, 0), (0, self._step_between_patches)]:
                nb = (x + dx, y + dy)
                if nb in coord_to_idx:
                    pairs.append((i, coord_to_idx[nb]))

        self._neighbor_pairs = torch.tensor(pairs, dtype=torch.long) if pairs else None

    # ------------------------------------------------------------------
    # Core: differentiable CT slice sampling
    # ------------------------------------------------------------------

    def _active(self, name: str) -> bool:
        """Whether ``name`` is an optimised parameter of the current transform model."""
        return name in self.transform_model

    def _transform_params(self, patch_idx: torch.Tensor, override: Optional[dict] = None) -> dict:
        """Gather the per-patch transform parameters for a batch.

        Inactive parameters are detached at identity so they can never receive a gradient,
        whatever the optimiser is configured with.

        Args:
            patch_idx: (B,) positional indices into ``patch_locations_df``.
            override: Optional dict of {name: tensor} forcing a value (used by the grid search,
                which evaluates candidate tz at an identity in-plane transform).

        Returns:
            dict with keys tz (B,), txy (B, 2), rz (B, 1), s (B, 1).
        """
        override = override or {}
        B = patch_idx.shape[0]
        device = patch_idx.device

        tz = override.get("tz", self.delta_z[patch_idx] if self._active("tz") else torch.zeros(B, device=device))
        rz = override.get("rz", self.inplane_rotation[patch_idx] if self._active("rz") else torch.zeros(B, 1, device=device))
        s = override.get("s", self.inplane_scale[patch_idx] if self._active("s") else torch.ones(B, 1, device=device))

        if "txy" in override:
            txy = override["txy"]
        else:
            txy = self.inplane_translation[patch_idx]  # (B, 2)
            mask = torch.tensor(
                [float(self._active("tx")), float(self._active("ty"))],
                device=txy.device,
                dtype=txy.dtype,
            )
            txy = txy * mask

        return {"tz": tz, "txy": txy, "rz": rz, "s": s}

    def _sample_ct_slice(self, patch_idx: torch.Tensor, override: Optional[dict] = None) -> torch.Tensor:
        """Sample each patch's 2D CT slice out of the shared z-slab under its current transform.

        A single ``F.grid_sample`` applies the whole joint transform — out-of-plane depth ``tz``,
        in-plane translation ``(tx, ty)``, in-plane rotation ``rz`` and isotropic scale ``s`` —
        so all five parameters receive gradient from the same forward pass. Because the slab
        keeps the volume's full x/y extent, an in-plane shift reads real CT rather than
        replicated border, which is what makes the joint optimisation well-posed.

        Geometry (per patch i), for output pixel offsets (u, v) about the patch centre:

            X = s_i · (cos r_i · u − sin r_i · v) + cx_i + tx_i
            Y = s_i · (sin r_i · u + cos r_i · v) + cy_i + ty_i
            Z = z_anchor_i + tz_i − z_slab_origin

        Args:
            patch_idx: (B,) positional indices into ``patch_locations_df``.
            override: Optional {name: tensor} forcing parameter values (see ``_transform_params``).

        Returns:
            (B, 1, ps, ps) CT slice, min-max normalised per patch when ``normalize=True``.
        """
        slab = self._ct_slab
        Ds, Hs, Ws = slab.shape
        B = patch_idx.shape[0]
        ps = self.ct_patch_size
        device = slab.device

        p = self._transform_params(patch_idx, override)
        r = p["rz"].view(B, 1, 1)
        s = p["s"].view(B, 1, 1)
        tx = p["txy"][:, 0].view(B, 1, 1)
        ty = p["txy"][:, 1].view(B, 1, 1)

        # Output lattice, centred on the patch so rotation and scale act about its centre.
        lin = torch.arange(ps, device=device, dtype=torch.float32) - (ps - 1) / 2.0
        v, u = torch.meshgrid(lin, lin, indexing="ij")  # v -> row (y), u -> column (x)
        u, v = u[None], v[None]

        centre = self._patch_centre[patch_idx]  # (B, 2) in (x, y)
        cos_r, sin_r = torch.cos(r), torch.sin(r)

        X = s * (cos_r * u - sin_r * v) + centre[:, 0].view(B, 1, 1) + tx
        Y = s * (sin_r * u + cos_r * v) + centre[:, 1].view(B, 1, 1) + ty
        Z = (self._z_anchor[patch_idx] + p["tz"] - self._z_slab_origin).view(B, 1, 1).expand(B, ps, ps)

        # Normalise to [-1, 1] against the SLAB dimensions (align_corners=True).
        x_n = 2.0 * X / (Ws - 1) - 1.0
        y_n = 2.0 * Y / (Hs - 1) - 1.0
        z_n = 2.0 * Z / (Ds - 1) - 1.0 if Ds > 1 else torch.zeros_like(Z)

        grid = torch.stack([x_n, y_n, z_n], dim=-1).view(B, 1, ps, ps, 3)
        # expand() is a stride-0 view: the slab is never copied per batch element.
        slab_b = slab.view(1, 1, Ds, Hs, Ws).expand(B, 1, Ds, Hs, Ws)

        # padding_mode="zeros" reproduces the zero-padding the per-patch extraction applied at
        # the volume border. "border" would silently replicate edge voxels under translation.
        ct_slice = F.grid_sample(slab_b, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        ct_slice = ct_slice.squeeze(2)  # (B, 1, ps, ps)

        if self._normalize_ct:
            lo = self._ct_norm_min[patch_idx].view(B, 1, 1, 1)
            rng = self._ct_norm_range[patch_idx].view(B, 1, 1, 1)
            ct_slice = (ct_slice - lo) / rng

        return ct_slice

    # ------------------------------------------------------------------
    # Smoothness loss
    # ------------------------------------------------------------------

    def _compute_per_sample_losses(self, he_patches: torch.Tensor, ct_slices: torch.Tensor) -> torch.Tensor:
        """Compute per-sample losses with NO Python loop — fully GPU-vectorized.

        Uses custom batched implementations that reduce over spatial dims only,
        keeping the batch dimension intact to return one loss value per patch.

        Args:
            he_patches: (N, 1, H, W)
            ct_slices:  (N, 1, H, W)

        Returns:
            (N,) per-sample loss values.
        """
        if self.loss_name == "lncc":
            kernel_size = self.lncc_kernel_size
            return self._batched_lncc(he_patches, ct_slices, kernel_size)
        elif self.loss_name == "mi_lncc":
            kernel_size = self.lncc_kernel_size
            loss_weights = self.hparams.get("loss_weights", {"mi": 1.0, "lncc": 1.0})
            lncc_loss = self._batched_lncc(he_patches, ct_slices, kernel_size)
            mi_loss = self._batched_mi(he_patches, ct_slices)
            return loss_weights["lncc"] * lncc_loss + loss_weights["mi"] * mi_loss
        elif self.loss_name == "mi":
            return self._batched_mi(he_patches, ct_slices)
        elif self.loss_name == "mse":
            # MSE is trivially vectorized: mean over spatial dims, keep batch dim
            return (he_patches - ct_slices).pow(2).mean(dim=[1, 2, 3])
        else:
            losses = torch.zeros(len(he_patches), device=he_patches.device)
            for i in range(len(he_patches)):
                losses[i] = self._loss_fn(he_patches[i : i + 1], ct_slices[i : i + 1])
            return losses

    @staticmethod
    def _batched_lncc(he_patches: torch.Tensor, ct_slices: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
        """Batched LNCC returning one loss value per sample — no Python loop.

        Replicates MONAI's LocalNormalizedCrossCorrelationLoss but reduces only over
        spatial dimensions, preserving the batch dimension.

        Args:
            he_patches: (N, 1, H, W)
            ct_slices:  (N, 1, H, W)
            kernel_size: Size of the local window.

        Returns:
            (N,) LNCC loss per sample (lower = better match).
        """
        N, C, H, W = he_patches.shape
        padding = kernel_size // 2
        weight = torch.ones(C, 1, kernel_size, kernel_size, device=he_patches.device) / (kernel_size**2)

        u_i = F.conv2d(he_patches, weight, padding=padding, groups=C)
        u_j = F.conv2d(ct_slices, weight, padding=padding, groups=C)

        I_i = he_patches - u_i
        I_j = ct_slices - u_j

        cross = F.conv2d(I_i * I_j, weight, padding=padding, groups=C)
        I_i_sq = F.conv2d(I_i * I_i, weight, padding=padding, groups=C)
        I_j_sq = F.conv2d(I_j * I_j, weight, padding=padding, groups=C)

        cc = cross * cross / (I_i_sq * I_j_sq + 1e-5)  # (N, 1, H, W)
        # Return negative mean NCC (lower = better, consistent with MONAI sign convention)
        return -cc.mean(dim=[1, 2, 3])  # (N,)

    @staticmethod
    def _batched_mi(
        he_patches: torch.Tensor,
        ct_slices: torch.Tensor,
        num_bins: int = 32,
    ) -> torch.Tensor:
        """Fast batched Mutual Information returning one loss value per sample.

        Builds a hard joint histogram per sample with ``scatter_add`` instead of a
        differentiable Parzen-window estimate. This avoids materialising the large
        ``(N, n_pixels, num_bins)`` soft-assignment tensors (and the associated
        ``exp`` evaluations), which made the grid-search initialisation explode in
        time/memory when called once per z-value.

        **Non-differentiable** — intended only for ``_initialize_delta_z_from_grid_search``,
        which runs under ``torch.no_grad()``. Differentiable MI for training is still
        provided by MONAI's ``GlobalMutualInformationLoss`` via ``self._loss_fn``.

        Args:
            he_patches: (N, 1, H, W) — values expected in [0, 1].
            ct_slices:  (N, 1, H, W) — values expected in [0, 1].
            num_bins:   Number of histogram bins. Default 32.

        Returns:
            (N,) negative MI per sample (lower = better match, consistent with
            MONAI sign convention).
        """
        N = he_patches.shape[0]
        x = he_patches.reshape(N, -1)
        y = ct_slices.reshape(N, -1)
        n_pixels = x.shape[1]

        # Quantise intensities (assumed in [0, 1]) to bin indices 0..num_bins-1
        x_idx = (x.clamp(0.0, 1.0) * (num_bins - 1)).round().long()
        y_idx = (y.clamp(0.0, 1.0) * (num_bins - 1)).round().long()

        # Flattened joint index -> scatter into a per-sample joint histogram
        joint_idx = x_idx * num_bins + y_idx  # (N, n_pixels)
        p_xy = torch.zeros(N, num_bins * num_bins, device=he_patches.device, dtype=he_patches.dtype)
        p_xy.scatter_add_(1, joint_idx, torch.ones_like(joint_idx, dtype=he_patches.dtype))
        p_xy = p_xy.view(N, num_bins, num_bins) / n_pixels  # normalised joint pmf

        # Marginals
        p_x = p_xy.sum(dim=2)  # (N, num_bins)
        p_y = p_xy.sum(dim=1)  # (N, num_bins)

        # MI = sum_ij p_xy * log(p_xy / (p_x * p_y)); empty bins (p_xy=0) contribute 0
        p_independent = p_x.unsqueeze(2) * p_y.unsqueeze(1)  # (N, num_bins, num_bins)
        ratio = torch.where(p_xy > 0, p_xy / (p_independent + 1e-10), torch.ones_like(p_xy))
        mi = (p_xy * torch.log(ratio)).sum(dim=[1, 2])  # (N,)

        return -mi  # Negative MI for minimisation (lower = better)

    def _occupancy_at_z(self, patch_idx: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        """Tissue-voxel fraction of the CT slice sampled at ``z_search_below + Δz``.

        Linearly interpolates the precomputed per-slice occupancy curve along z, mirroring
        the bilinear z-interpolation of :meth:`_sample_ct_slice` so that the penalty and the
        data term describe the same slice. Differentiable in ``delta_z`` through the
        interpolation weight.

        Args:
            patch_idx: (B,) positional indices into ``patch_locations_df``.
            delta_z: (B,) Δz in voxels, relative to the global z-reference.

        Returns:
            (B,) tissue fraction in [0, 1].
        """
        occ = self._ct_occupancy[patch_idx]  # (B, D)
        D = occ.shape[1]
        center = float(self.z_search_below)

        z = (center + delta_z).clamp(0.0, D - 1.0)  # (B,)
        z_lo = z.floor().long().clamp(0, D - 1)
        z_hi = (z_lo + 1).clamp(max=D - 1)
        w = z - z_lo.float()  # (B,) in [0, 1)

        occ_lo = occ.gather(1, z_lo.unsqueeze(1)).squeeze(1)
        occ_hi = occ.gather(1, z_hi.unsqueeze(1)).squeeze(1)
        return (1.0 - w) * occ_lo + w * occ_hi

    def _occupancy_penalty_per_patch(self, occ_z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Hinge penalty on the CT/H&E tissue-fraction mismatch, per patch.

        Shared by the grid-search initialisation and the training step so the two can never
        disagree about what a given (patch, z) costs.

        With ``occupancy_penalty_mode="deficit"`` (default) only a *tissue deficit* is
        penalised: the CT slice holding less tissue — i.e. more background — than the H&E
        patch. A CT slice with more tissue than the H&E is left free, since the H&E section
        sits outside the CT block and legitimately shows less tissue than nearby CT slices.
        With ``"symmetric"`` both directions are penalised.

        Args:
            occ_z: (B,) CT tissue fraction of the sampled slice, in [0, 1].
            target: (B,) H&E ``tissue_fraction`` of the same patch, in [0, 1].

        Returns:
            (B,) per-patch penalty, zero inside the tolerance band.
        """
        if self.occupancy_penalty_mode == "deficit":
            # target - occ_z > 0  <=>  CT has more background than the H&E patch.
            signed = target - occ_z
        else:
            signed = torch.abs(occ_z - target)
        excess = (signed - self.occupancy_tolerance).clamp(min=0.0)
        return excess**2

    def _occupancy_penalty(self, patch_idx: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        """Batch-mean occupancy penalty for the slice sampled at ``z_search_below + Δz``.

        Suppresses z-positions where the CT slice has drifted off the tissue and is mostly
        air or paraffin artefact, which intensity similarity alone does not reject.

        Args:
            patch_idx: (B,) positional indices into ``patch_locations_df``.
            delta_z: (B,) Δz in voxels.

        Returns:
            Scalar penalty (mean over the batch).
        """
        occ_z = self._occupancy_at_z(patch_idx, delta_z)  # (B,)
        target = self._he_tissue_fraction[patch_idx]  # (B,)
        return self._occupancy_penalty_per_patch(occ_z, target).mean()

    def _absolute_z(self) -> torch.Tensor:
        """Per-patch absolute z in full-LN volume coordinates: ``z_anchor + Δz``. (N,)

        Smoothness is measured on this rather than on ``delta_z`` directly. With a global
        z-reference the anchor is constant and the two are equivalent; with a per-patch anchor
        only the absolute z difference between neighbours is a physical quantity.
        """
        return self._z_anchor + self.delta_z

    def _smoothness_loss(self) -> dict:
        """L2 penalty on parameter differences between spatially adjacent patches.

        Returns:
            dict of {name: scalar} for the active parameters, each the mean squared difference
            over neighbouring patch pairs. ``tz`` is in voxels^2, ``txy`` in voxels^2, ``rz`` in
            rad^2 and ``s`` dimensionless — so ``rz``/``s`` differences are numerically ~1e4
            smaller than ``tz``/``txy`` for a comparable fraction of their bounds, and their
            weights must be scaled accordingly (see ``inplane_smoothness_weights``).
        """
        zero = torch.tensor(0.0, device=self.delta_z.device)
        if getattr(self, "_neighbor_pairs", None) is None:
            return {}

        pairs = self._neighbor_pairs.to(self.delta_z.device)
        i, j = pairs[:, 0], pairs[:, 1]
        terms = {}

        if self._active("tz"):
            z_abs = self._absolute_z()
            terms["tz"] = ((z_abs[i] - z_abs[j]) ** 2).mean()

        if self._active("tx") or self._active("ty"):
            t = self.inplane_translation
            # With 50% overlap, neighbouring patches share half their content: this term is what
            # keeps the implied displacement field single-valued, not a light prior.
            terms["txy"] = ((t[i] - t[j]) ** 2).sum(dim=1).mean()

        if self._active("rz"):
            terms["rz"] = ((self.inplane_rotation[i] - self.inplane_rotation[j]) ** 2).mean()

        if self._active("s"):
            terms["s"] = ((self.inplane_scale[i] - self.inplane_scale[j]) ** 2).mean()

        return {k: v for k, v in terms.items() if v is not zero}

    # ------------------------------------------------------------------
    # Bound constraints (mirrors Rigid2DTo3DRegistration)
    # ------------------------------------------------------------------

    def _bound_specs(self) -> list:
        """(name, parameter, bounds) for every active, bounded parameter."""
        specs = []
        if self._active("tz") and self.z_translation_bounds is not None:
            specs.append(("tz", self.delta_z, self.z_translation_bounds))
        if (self._active("tx") or self._active("ty")) and self.inplane_translation_bounds is not None:
            specs.append(("txy", self.inplane_translation, self.inplane_translation_bounds))
        if self._active("rz") and self.inplane_rotation_bounds is not None:
            specs.append(("rz", self.inplane_rotation, self.inplane_rotation_bounds))
        if self._active("s") and self.inplane_scale_bounds is not None:
            specs.append(("s", self.inplane_scale, self.inplane_scale_bounds))
        return specs

    def compute_soft_constraint_penalty(self, patch_idx: torch.Tensor) -> torch.Tensor:
        """Soft penalty for the batch's parameters approaching their bounds.

        Same smooth barrier as the LN-level ``Rigid2DTo3DRegistration``: penalisation starts
        within a 10% margin of each bound rather than at the bound itself. Reduced as a mean
        over the batch (the LN level sums over a single parameter set), so the weight means the
        same thing at any batch size.

        Args:
            patch_idx: (B,) positional indices into ``patch_locations_df``.

        Returns:
            Scalar penalty.
        """
        penalty = torch.zeros((), device=self.delta_z.device)
        margin = 0.1  # Start penalizing when within 10% of bounds

        for _name, param, (lower, upper) in self._bound_specs():
            values = param[patch_idx]
            margin_abs = margin * (upper - lower)

            lower_violation = torch.relu(lower + margin_abs - values)
            upper_violation = torch.relu(values - (upper - margin_abs))

            penalty = penalty + (lower_violation**2).sum() + (upper_violation**2).sum()

        return penalty / max(1, patch_idx.shape[0])

    def clamp_parameters(self):
        """Clamp parameters to their valid ranges.

        Only used when use_soft_constraints=False or as a safety measure.
        """
        with torch.no_grad():
            for _name, param, (lower, upper) in self._bound_specs():
                param.data.clamp_(lower, upper)

    def on_before_zero_grad(self, optimizer):
        """Called after optimizer.step and before zero_grad.

        For hard constraints, clamp here so the next forward pass always starts
        from parameters that are inside bounds.
        """
        if not self.use_soft_constraints:
            self.clamp_parameters()

    def _bound_saturation(self) -> torch.Tensor:
        """Per-patch flag: any active parameter sitting on the edge of its bound. (N,) bool.

        A saturated parameter means the optimiser wanted to leave the admissible range and was
        stopped — the reported optimum is a boundary artefact rather than a converged match.
        """
        n = len(self.patch_locations_df)
        saturated = torch.zeros(n, dtype=torch.bool, device=self.delta_z.device)

        for _name, param, (lower, upper) in self._bound_specs():
            tol = self.bound_saturation_tolerance * (upper - lower)
            values = param.detach()
            if values.dim() == 1:
                values = values.unsqueeze(1)
            hit = ((values <= lower + tol) | (values >= upper - tol)).any(dim=1)
            saturated = saturated | hit

        return saturated

    # ------------------------------------------------------------------
    # PyTorch Lightning interface
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        he_patch = batch["he_patch"].float()  # (B, 1, H, W)
        patch_idx = batch["patch_idx"]  # (B,)

        # One forward pass carries tz, tx, ty, rz and s together — z and in-plane are coupled,
        # so they are optimised in a single loss rather than in sequence.
        ct_slice = self._sample_ct_slice(patch_idx)  # (B, 1, ps, ps)
        delta_z = self.delta_z[patch_idx]  # (B,)

        # Resize H&E to CT patch size if shapes differ
        if he_patch.shape[-2:] != ct_slice.shape[-2:]:
            he_patch = F.interpolate(he_patch, size=ct_slice.shape[-2:], mode="bilinear", align_corners=False)

        # Compute per-patch loss (not batch-averaged) so gradients flow patch-by-patch.
        # NOTE: uses self._loss_fn (MONAI, differentiable) rather than
        # _compute_per_sample_losses, whose _batched_mi path is non-differentiable
        # and intended only for the no_grad grid-search initialisation.
        B = len(patch_idx)
        loss_per_patch = torch.zeros(B, device=he_patch.device)
        for i in range(B):
            patch_i = he_patch[i : i + 1]  # (1, 1, H, W)
            slice_i = ct_slice[i : i + 1]  # (1, 1, H, W)
            loss_per_patch[i] = self._loss_fn(patch_i, slice_i)

        data_loss = loss_per_patch.mean()
        loss = data_loss
        self.log("train/data_loss", data_loss, on_step=True, on_epoch=True, prog_bar=True)

        if self.occupancy_weight > 0:
            # Unlike smoothness, this term is local to the batch's patches, so it is applied
            # exactly once per patch per epoch and needs no batch-fraction rescaling.
            occupancy_loss = self._occupancy_penalty(patch_idx, delta_z)
            loss = loss + self.occupancy_weight * occupancy_loss
            self.log("train/occupancy_loss", occupancy_loss, on_step=False, on_epoch=True)

        if self.use_soft_constraints:
            # Also local to the batch's patches, so no batch-fraction rescaling.
            constraint_penalty = self.compute_soft_constraint_penalty(patch_idx)
            loss = loss + self.constraint_penalty_weight * constraint_penalty
            self.log("train/constraint_penalty", constraint_penalty, on_step=False, on_epoch=True)

        # The smoothness term is evaluated over the FULL parameter field on every
        # step, while each patch contributes its data loss only once per epoch
        # (it lives in a single batch). With B < N this applies smoothness N/B
        # times per epoch, so the *effective* weight is (N/B)·smoothness_weight
        # — i.e. smaller batches silently regularise much harder.
        #
        # Scaling by batch_fraction = B/N makes the per-epoch smoothness
        # contribution equal to exactly one application of smoothness_weight,
        # so the coefficient means the same thing at any batch size (including
        # full batch).
        smoothness_terms = self._smoothness_loss()
        batch_fraction = len(patch_idx) / len(self.patch_locations_df)
        for name, term in smoothness_terms.items():
            weight = self.smoothness_weights.get(name, 0.0)
            if weight > 0:
                loss = loss + weight * batch_fraction * term
                self.log(f"train/smoothness_loss_{name}", term, on_step=False, on_epoch=True)

        self.log("train/loss_per_batch", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/delta_z_abs_mean", self.delta_z.abs().mean(), on_step=False, on_epoch=True)
        self.log("train/delta_z_std", self.delta_z.std(), on_step=False, on_epoch=True)
        if self._active("tx") or self._active("ty"):
            self.log("train/inplane_translation_abs_mean", self.inplane_translation.abs().mean(), on_step=False, on_epoch=True)
        if self._active("rz"):
            self.log(
                "train/inplane_rotation_abs_mean_deg", self.inplane_rotation.abs().mean() * 180.0 / np.pi, on_step=False, on_epoch=True
            )
        if self._active("s"):
            self.log("train/inplane_scale_mean", self.inplane_scale.mean(), on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        """Adam over the active parameters, one group per parameter.

        ``tz`` and ``txy`` are in voxels, whereas ``rz`` is in radians and ``s`` is a ratio
        bounded to ~±0.05 — a shared learning rate would move scale across its entire admissible
        range in a single step. ``inplane_lr_scale`` sets each group's rate relative to ``lr``.
        """
        groups = []
        if self._active("tz"):
            groups.append({"params": [self.delta_z], "lr": self.lr})
        if self._active("tx") or self._active("ty"):
            groups.append({"params": [self.inplane_translation], "lr": self.lr * self.inplane_lr_scale.get("txy", 1.0)})
        if self._active("rz"):
            groups.append({"params": [self.inplane_rotation], "lr": self.lr * self.inplane_lr_scale.get("rz", 0.02)})
        if self._active("s"):
            groups.append({"params": [self.inplane_scale], "lr": self.lr * self.inplane_lr_scale.get("s", 0.02)})
        return torch.optim.Adam(groups)

    def train_dataloader(self):
        return DataLoader(
            self._dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    # ------------------------------------------------------------------
    # Convenience API
    # ------------------------------------------------------------------

    def run(
        self,
        max_epochs: int = 100,
        log_every_n_steps: int = 1,
        saving_dir: str = "./lightning_logs",
        exp_name: Optional[str] = None,
        **trainer_kwargs,
    ) -> "PatchPlaneToVolRefinement":
        """Run the z-refinement optimisation.

        Args:
            max_epochs: Training epochs. Default 100.
            log_every_n_steps: Logging frequency. Default 1.
            saving_dir: Directory to save Lightning logs. Default "./lightning_logs".
            **trainer_kwargs: Extra arguments forwarded to ``pytorch_lightning.Trainer``.

        Returns:
            self (for method chaining).
        """
        start_time = time.time()
        self._initialize_delta_z_from_grid_search()
        end_time = time.time()
        print(f"Grid search initialization completed in {end_time - start_time:.2f} seconds.")

        tb_logger = pl_loggers.TensorBoardLogger(save_dir=saving_dir, name=exp_name)

        trainer = Trainer(
            max_epochs=max_epochs,
            logger=tb_logger,
            accelerator="auto",
            log_every_n_steps=log_every_n_steps,
            enable_progress_bar=True,
            **trainer_kwargs,
        )
        trainer.fit(self)

        if not self.use_soft_constraints:
            # on_before_zero_grad is not guaranteed to run after the final optimizer.step(), so a
            # hard-constrained fit can end a fraction of a step outside its bounds. Clamp once more
            # so the returned parameters — and every CSV, flag and figure derived from them — are
            # inside the admissible range.
            self.clamp_parameters()

        return self

    # ------------------------------------------------------------------
    # Per-patch alignment quality
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _all_patch_losses(self, he_patches: torch.Tensor, override: Optional[dict] = None) -> np.ndarray:
        """Per-patch metric for every patch, batched. (N,) — lower is better."""
        n = len(self.patch_locations_df)
        device = he_patches.device
        all_idx = torch.arange(n, device=device)
        scores = torch.zeros(n, device=device)

        for start in range(0, n, self.batch_size):
            idx = all_idx[start : start + self.batch_size]
            batch_override = None if override is None else {k: v[idx] for k, v in override.items()}
            ct_slices = self._sample_ct_slice(idx, override=batch_override)
            he = he_patches[idx]
            if he.shape[-2:] != ct_slices.shape[-2:]:
                he = F.interpolate(he, size=ct_slices.shape[-2:], mode="bilinear", align_corners=False)
            scores[idx] = self._compute_per_sample_losses(he, ct_slices)

        return scores.cpu().numpy()

    @torch.no_grad()
    def compute_z_profile(self) -> np.ndarray:
        """Metric as a function of candidate depth, at each patch's **final** in-plane transform.

        Sweeps tz across the search range while holding tx, ty, rz and s at their refined values,
        so the curve answers "given the in-plane fit I settled on, how does the metric vary with
        depth?". This is the profile the PSR is measured on. Distinct from the grid-search
        matrix, which is computed before refinement at an identity in-plane transform.

        Returns:
            (n_patches, n_z) array. Column j is the metric at ``z_values()[j]``. Lower is better.
        """
        self.eval()
        device = self.delta_z.device
        n = len(self.patch_locations_df)
        he_patches = self._all_he_patches(device)

        z_values = self.z_values()
        profile = np.zeros((n, len(z_values)), dtype=np.float32)

        # Hold the refined in-plane transform fixed; only tz sweeps.
        inplane = {
            "txy": self.inplane_translation.detach(),
            "rz": self.inplane_rotation.detach(),
            "s": self.inplane_scale.detach(),
        }
        for j, z in enumerate(z_values):
            override = dict(inplane)
            override["tz"] = torch.full((n,), float(z), device=device)
            profile[:, j] = self._all_patch_losses(he_patches, override=override)

        return profile

    def z_values(self) -> np.ndarray:
        """The candidate depths the z search covers, in voxels relative to the z-anchor."""
        return np.linspace(-self.z_search_below, self.z_search_above, int(self.z_search_below + self.z_search_above + 1))

    def compute_psr(self, profile: Optional[np.ndarray] = None, scores: Optional[np.ndarray] = None) -> np.ndarray:
        """Peak-to-sidelobe ratio of each patch's depth profile. (N,) — **higher is better**.

        Answers "how much better is the depth I chose than a typical wrong depth?", rather than
        "how good is the metric here?". That ratio is what makes the number comparable **across
        samples**: a patch's texture, tissue content and intensity range scale the peak and the
        sidelobe together, so they largely divide out. A raw metric cannot do this — it conflates
        being well aligned with having content to align.

        The failure mode this catches is the one an absolute metric cut inverts: a textureless
        patch has a flat profile, so every depth scores alike, the chosen depth is arbitrary, and
        the PSR is ~0. A patch locked onto real structure has a sharp trough and a high PSR.

        Following the correlation-filter convention, adapted to our lower-is-better sign::

            PSR = (mean(sidelobe) - peak) / std(sidelobe)

        where ``peak`` is the metric at the refined transform and ``sidelobe`` is every candidate
        depth further than ``psr_exclusion_radius`` voxels from it.

        Args:
            profile: (N, n_z) from :meth:`compute_z_profile`. Computed if None.
            scores: (N,) metric at the refined transform. Computed if None.

        Returns:
            (N,) PSR. Zero where it is undefined — a flat sidelobe, or too few sidelobe samples
            to estimate a spread — which is the conservative direction, since zero reads as
            "no confidence".
        """
        if profile is None:
            profile = self.compute_z_profile()
        if scores is None:
            scores = self._all_patch_losses(self._all_he_patches(self.delta_z.device))

        z_values = self.z_values()
        refined_tz = self.delta_z.detach().cpu().numpy()

        # Exclude the trough itself: it has width, and including its flanks would deflate the
        # apparent contrast between the peak and the background.
        distance = np.abs(z_values[None, :] - refined_tz[:, None])  # (N, n_z)
        sidelobe_mask = distance > self.psr_exclusion_radius

        psr = np.zeros(len(profile), dtype=np.float32)
        for i in range(len(profile)):
            sidelobe = profile[i][sidelobe_mask[i]]
            if len(sidelobe) < 3:
                continue  # not enough background to characterise; leave at 0
            spread = float(sidelobe.std())
            if spread <= 0:
                continue  # perfectly flat: the chosen depth is not distinguishable
            psr[i] = (float(sidelobe.mean()) - float(scores[i])) / spread

        return psr

    @torch.no_grad()
    def compute_patch_quality(self) -> pd.DataFrame:
        """Score every patch's final alignment and flag the untrustworthy ones.

        Patches are **flagged, never dropped** — the caller decides what to exclude.

        Three independent signals feed ``low_confidence``:

        - ``low_psr``: the peak-to-sidelobe ratio is below ``psr_threshold`` — the chosen depth is
          not meaningfully better than a wrong one. Dimensionless and comparable **across
          samples**, so this threshold can be calibrated once and reused. See :meth:`compute_psr`.
        - ``outlier``: the raw metric is worse than ``median + quality_robust_k · MAD`` across
          this LN's patches. Relative by construction, so it is blind to a uniformly
          misregistered LN — the median moves with it. That is exactly the case ``low_psr``
          catches, which is why both exist.
        - ``bound_saturated``: some parameter converged onto its bound, i.e. the optimiser wanted
          to leave the admissible range. The reported optimum is a boundary artefact.

        Note:
            ``quality_score`` is produced by :meth:`_compute_per_sample_losses` — the same
            estimator the grid-search initialisation uses. For the ``mi``/``mi_lncc`` losses that
            is the hard-histogram MI, **not** the Parzen-window MI that MONAI computes during
            training, so this number is not the training loss. It is a **loss**: lower is better,
            following the MONAI sign convention. ``psr`` runs the other way — higher is better.

        Returns:
            pd.DataFrame with columns quality_score, psr, low_psr, outlier, bound_saturated,
            low_confidence — indexed like ``patch_locations_df``.
        """
        self.eval()
        n = len(self.patch_locations_df)

        scores_np = self._all_patch_losses(self._all_he_patches(self.delta_z.device))
        psr = self.compute_psr(scores=scores_np)
        saturated = self._bound_saturation().cpu().numpy()

        # PSR is higher-is-better, so the comparison runs the opposite way to the raw metric.
        low_psr = np.zeros(n, dtype=bool) if self.psr_threshold is None else psr < float(self.psr_threshold)

        if self.quality_robust_k is None:
            outlier = np.zeros(n, dtype=bool)
        else:
            median = float(np.median(scores_np))
            mad = float(np.median(np.abs(scores_np - median)))
            # 1.4826 * MAD estimates sigma for a normal distribution.
            sigma = 1.4826 * mad
            outlier = scores_np > median + self.quality_robust_k * sigma if sigma > 0 else np.zeros(n, dtype=bool)

        low_confidence = low_psr | outlier | saturated

        quality = pd.DataFrame(
            {
                "quality_score": scores_np,
                "psr": psr,
                "low_psr": low_psr,
                "outlier": outlier,
                "bound_saturated": saturated,
                "low_confidence": low_confidence,
            },
            index=self.patch_locations_df.index,
        )

        print(
            f"Patch quality: metric median={np.median(scores_np):.4f} [{scores_np.min():.4f}, {scores_np.max():.4f}] (lower better) | "
            f"PSR median={np.median(psr):.2f} [{psr.min():.2f}, {psr.max():.2f}] (higher better) | "
            f"low_confidence={int(low_confidence.sum())}/{n} "
            f"(low_psr={int(low_psr.sum())}, outlier={int(outlier.sum())}, saturated={int(saturated.sum())})"
        )
        return quality

    def get_refined_patch_locations(self) -> pd.DataFrame:
        """Return an updated DataFrame with the refined per-patch transform and quality flags.

        Adds ``delta_z`` to all four corner-z columns
        (``z_plane_tl``, ``z_plane_tr``, ``z_plane_br``, ``z_plane_bl``) and appends:

            delta_z, z_refined — out-of-plane correction (voxels) and the resulting absolute z.
            tx, ty — in-plane translation (voxels).
            rz_deg — in-plane rotation (degrees).
            scale — isotropic in-plane scale.
            quality_score, psr, low_psr, outlier, bound_saturated, low_confidence
                — see :meth:`compute_patch_quality`. Mind the two sign conventions:
                ``quality_score`` is a loss (lower is better), ``psr`` is a ratio (higher is
                better).

        Returns:
            pd.DataFrame: Updated patch locations.
        """
        df = self.patch_locations_df.copy()
        dz = self.delta_z.detach().cpu().numpy()

        for col in ("z_plane_tl", "z_plane_tr", "z_plane_br", "z_plane_bl"):
            if col in df.columns:
                df[col] = df[col].values + dz

        df["delta_z"] = dz
        df["z_refined"] = self._absolute_z().detach().cpu().numpy()

        t = self.inplane_translation.detach().cpu().numpy()
        df["tx"] = t[:, 0] if self._active("tx") else 0.0
        df["ty"] = t[:, 1] if self._active("ty") else 0.0
        df["rz_deg"] = (self.inplane_rotation.detach().cpu().numpy()[:, 0] * 180.0 / np.pi) if self._active("rz") else 0.0
        df["scale"] = self.inplane_scale.detach().cpu().numpy()[:, 0] if self._active("s") else 1.0

        return df.join(self.compute_patch_quality())

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _patch_before_after(self, patch_idx: int) -> tuple:
        """H&E patch plus the CT slice at identity and at the refined transform.

        Returns:
            (he_img, ct_before, ct_after) — three (ps, ps) float arrays.
        """
        self.eval()
        device = self.delta_z.device
        idx = torch.tensor([patch_idx], dtype=torch.long, device=device)

        he_img = self._dataset[patch_idx]["he_patch"][0].cpu().numpy()

        identity = {
            "tz": torch.zeros(1, device=device),
            "txy": torch.zeros(1, 2, device=device),
            "rz": torch.zeros(1, 1, device=device),
            "s": torch.ones(1, 1, device=device),
        }
        ct_before = self._sample_ct_slice(idx, override=identity)[0, 0].cpu().numpy()
        ct_after = self._sample_ct_slice(idx)[0, 0].cpu().numpy()
        return he_img, ct_before, ct_after

    def _patch_title(self, patch_idx: int) -> str:
        """One-line description of a patch's refined transform, for figure titles."""
        row = self.patch_locations_df.iloc[patch_idx]
        parts = [f"Δz={float(self.delta_z[patch_idx]):+.2f} vox"]
        if self._active("tx") or self._active("ty"):
            t = self.inplane_translation[patch_idx].detach().cpu().numpy()
            parts.append(f"t=({t[0]:+.2f}, {t[1]:+.2f}) vox")
        if self._active("rz"):
            parts.append(f"rz={float(self.inplane_rotation[patch_idx, 0]) * 180.0 / np.pi:+.2f}°")
        if self._active("s"):
            parts.append(f"s={float(self.inplane_scale[patch_idx, 0]):.4f}")
        return f"patch {patch_idx} (x_ct={row['x_ct']}, y_ct={row['y_ct']}) — " + ", ".join(parts)

    def visualize_refinement(self, patch_idx: int, figsize: tuple = (15, 5), save_path=None):
        """Show H&E patch alongside CT slice before and after the joint refinement.

        Args:
            patch_idx: Positional index in patch_locations_df.
            figsize: Figure size.
            save_path: Optional path to save the figure.
        """
        he_img, ct_before_img, ct_after_img = self._patch_before_after(patch_idx)

        fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
        axes[0].imshow(he_img, cmap="gray")
        axes[0].set_title("H&E patch")
        axes[0].axis("off")
        axes[1].imshow(ct_before_img, cmap="gray")
        axes[1].set_title("CT slice — identity (before)")
        axes[1].axis("off")
        axes[2].imshow(ct_after_img, cmap="gray")
        axes[2].set_title("CT slice — refined (after)")
        axes[2].axis("off")

        fig.suptitle("Joint refinement — " + self._patch_title(patch_idx))

        if save_path:
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()

    def visualize_mask_on_ct_overlay(
        self,
        patch_idx: int,
        mask_threshold: float = 0.0,
        figsize: tuple = (11, 5.5),
        save_path=None,
    ):
        """Overlay the H&E tissue-mask contour on the CT slice, before vs after refinement.

        This is the primary visual QC: if the refinement is working, the contour should sit on
        the same structures in the "after" panel that it misses in the "before" panel. Comparing
        two grayscale images side by side (as ``visualize_refinement`` does) makes small
        misalignments very hard to judge; a contour makes them obvious.

        Args:
            patch_idx: Positional index in patch_locations_df.
            mask_threshold: H&E intensity above which a pixel counts as tissue. The pipeline
                feeds an Otsu-segmented H&E, so the default of 0 is the segmentation itself.
            figsize: Figure size.
            save_path: Optional path to save the figure.
        """
        he_img, ct_before_img, ct_after_img = self._patch_before_after(patch_idx)
        mask = (he_img > mask_threshold).astype(np.float32)

        fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained")
        for ax, ct_img, title in (
            (axes[0], ct_before_img, "CT — identity (before)"),
            (axes[1], ct_after_img, "CT — refined (after)"),
        ):
            ax.imshow(ct_img, cmap="gray")
            if mask.any() and not mask.all():
                ax.contour(mask, levels=[0.5], colors="#e5644f", linewidths=1.2)
            ax.set_title(title)
            ax.axis("off")

        flag = ""
        if "low_confidence" in self.patch_locations_df.columns:
            flag = "  [LOW CONFIDENCE]" if bool(self.patch_locations_df.iloc[patch_idx]["low_confidence"]) else ""
        fig.suptitle("H&E mask on CT — " + self._patch_title(patch_idx) + flag)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    def plot_delta_z_field(self, figsize: tuple = (8, 6), vmax: Optional[float] = None, save_path=None):
        """Scatter plot of the estimated Δz field on the CT grid.

        Args:
            figsize: Figure size.
            vmax: Colour scale maximum. Defaults to ``z_search_above``.
        """
        dz = self.delta_z.detach().cpu().numpy()

        fig, ax = plt.subplots(figsize=figsize)
        sc = ax.scatter(
            self.patch_locations_df["x_ct"],
            self.patch_locations_df["y_ct"],
            c=dz,
            cmap="RdBu_r",
            s=60,
            vmin=np.floor(dz.min() - 1),
            vmax=np.ceil(dz.max() + 1),
            edgecolors="none",
        )
        plt.colorbar(sc, ax=ax, label="Δz (voxels)")
        ax.set_xlabel("x_ct (voxels)")
        ax.set_ylabel("y_ct (voxels)")
        ax.set_title("Estimated local Δz corrections")
        ax.invert_yaxis()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()

    def plot_delta_z_histogram(self, figsize: tuple = (6, 4), save_path=None):
        """Histogram of the estimated Δz values.

        Args:
            figsize: Figure size.
        """
        dz = self.delta_z.detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=figsize)
        ax.hist(dz, bins=30, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color="red", linestyle="--", linewidth=1, label="Δz=0")
        ax.set_xlabel("Δz (voxels)")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of estimated local z corrections")
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def load_from_checkpoint_and_eval(self, checkpoint_path: str, map_location=None) -> "PatchPlaneToVolRefinement":
        """Load a trained model from a PyTorch Lightning checkpoint and put it in eval mode.

        Loads the model state from a checkpoint file, including all hyperparameters
        and the trained delta_z parameters.

        Args:
            checkpoint_path: Path to the checkpoint file (typically from
                ``lightning_logs/*/checkpoints/*.ckpt``).
            map_location: Device mapping (e.g., 'cpu', 'cuda:0'). Defaults to current device.

        Returns:
            PatchPlaneToVolRefinement: Loaded model in eval mode.

        Example::

            model = PatchPlaneToVolRefinement(...)
            model.load_from_checkpoint_and_eval("lightning_logs/exp_name/checkpoints/epoch=99.ckpt")
            refined_df = model.get_refined_patch_locations()

        Note:
            Alternatively, use PyTorch Lightning's built-in method directly::

                model = PatchPlaneToVolRefinement.load_from_checkpoint(
                    "lightning_logs/exp_name/checkpoints/epoch=99.ckpt"
                )
                model.eval()
        """
        # Load checkpoint via PyTorch Lightning
        checkpoint = torch.load(checkpoint_path, map_location=map_location)

        # Extract state dict - handle both direct state dict and Lightning checkpoint format
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        self.load_state_dict(state_dict)
        self.eval()
        print(f"Loaded model from checkpoint: {checkpoint_path}")
        return self

    # ------------------------------------------------------------------
    # Full-slide z-field extraction
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Inference: Extract patches at arbitrary locations
    # ------------------------------------------------------------------

    def get_refined_z_at_location(
        self,
        x: float,
        y: float,
        method: str = "linear",
    ) -> float:
        """Get the refined z-coordinate at an arbitrary (x, y) location.

        **Key point with global z-reference:**
        When trained with `use_global_z_reference=True`, all patches use the SAME
        fixed z-reference. The delta_z values are refinements relative to this fixed z,
        NOT relative to the oblique plane's varying z-values.

        This function returns: global_z_reference + interpolated_delta_z(x, y)

        **Inference use case**: Apply the learned refinement to new, arbitrary locations.

        The Delta z field is interpolated from nodes placed at the **centre** of every training
        patch. Callers holding a patch top-left corner must therefore add half a patch size to
        both coordinates before querying, otherwise the field is sampled half a patch away and
        the returned z belongs to a neighbouring patch.

        Args:
            x: x-coordinate (pixel index) in H&E space, at the **centre** of the region of interest.
            y: y-coordinate (pixel index) in H&E space, at the **centre** of the region of interest.
            method: Interpolation method for delta_z field. Options: 'linear', 'cubic', 'nearest'.
                Default 'linear'.

        Returns:
            float: The refined z-coordinate at (x, y). This is relative to the global
            z-reference used during training (stored in self._dataset.z_reference).

        Example::

            # Get refined z at the centre of a patch whose top-left corner is (x0, y0)
            z_refined = model.get_refined_z_at_location(
                x=x0 + patch_size / 2, y=y0 + patch_size / 2,
                method="linear",
            )
            # z_refined is a float: e.g., 145.3
            # This is: global_z_reference + delta_z(x, y)
        """
        # Interpolating the ABSOLUTE z (z_anchor + Δz) rather than Δz keeps this correct when
        # anchors differ per patch; with a global z-reference the two are equivalent.
        return float(self._interpolate_field_at(self._absolute_z().detach().cpu().numpy(), x, y, method))

    def _interpolate_field_at(self, values: np.ndarray, x: float, y: float, method: str = "linear") -> float:
        """Interpolate a per-patch scalar field at an arbitrary (x, y), from patch centres.

        Falls back to nearest-neighbour outside the convex hull of the patch centres.
        """
        try:
            from scipy.interpolate import griddata
        except ImportError:
            raise ImportError("scipy is required. Install with: pip install scipy")

        df = self.patch_locations_df
        patch_points = np.column_stack(
            [
                (df["x_ct"] + self.ct_patch_size / 2).values,
                (df["y_ct"] + self.ct_patch_size / 2).values,
            ]
        )
        query = np.array([[x, y]])

        value = griddata(patch_points, values, query, method=method)[0]
        if np.isnan(value):
            value = griddata(patch_points, values, query, method="nearest")[0]
        return float(value)

    def get_refined_transform_at_location(
        self,
        x: float,
        y: float,
        method: str = "linear",
    ) -> dict:
        """Get the full refined transform at an arbitrary (x, y) location.

        The z counterpart of :meth:`get_refined_z_at_location`, extended to the in-plane
        parameters. Each parameter field is interpolated independently from the patch centres;
        for the small rotations and near-unit scales these bounds allow, that is equivalent to
        blending the transforms themselves.

        The caller applies the returned in-plane transform **about (x, y)**, which is how each
        training patch's transform is defined (rotation and scale act about the patch centre).
        So (x, y) must be the centre of the region being extracted, not its top-left corner.

        Args:
            x: x-coordinate at the **centre** of the region of interest, in H&E pixel space.
            y: y-coordinate at the **centre** of the region of interest, in H&E pixel space.
            method: Interpolation method. Options: 'linear', 'cubic', 'nearest'. Default 'linear'.

        Returns:
            dict with keys:
                - 'refined_z': absolute z-coordinate (full individual-LN volume space)
                - 'tx', 'ty': in-plane translation in voxels
                - 'rz_deg': in-plane rotation in degrees
                - 'scale': isotropic in-plane scale
                - 'low_confidence': True if the surrounding patches are flagged (nearest patch)

        Example::

            tf = model.get_refined_transform_at_location(x=x0 + ps / 2, y=y0 + ps / 2)
            # tf == {'refined_z': 145.3, 'tx': -1.8, 'ty': 0.4, 'rz_deg': 0.7, 'scale': 1.002, ...}
        """
        t = self.inplane_translation.detach().cpu().numpy()
        rz = self.inplane_rotation.detach().cpu().numpy()[:, 0]
        s = self.inplane_scale.detach().cpu().numpy()[:, 0]

        result = {
            "refined_z": self.get_refined_z_at_location(x=x, y=y, method=method),
            "tx": self._interpolate_field_at(t[:, 0], x, y, method) if self._active("tx") else 0.0,
            "ty": self._interpolate_field_at(t[:, 1], x, y, method) if self._active("ty") else 0.0,
            "rz_deg": self._interpolate_field_at(rz * 180.0 / np.pi, x, y, method) if self._active("rz") else 0.0,
            "scale": self._interpolate_field_at(s, x, y, method) if self._active("s") else 1.0,
        }

        if "low_confidence" in self.patch_locations_df.columns:
            flags = self.patch_locations_df["low_confidence"].values.astype(np.float32)
            # Nearest, not linear: a confidence flag is categorical, not a quantity to average.
            result["low_confidence"] = bool(self._interpolate_field_at(flags, x, y, method="nearest") > 0.5)

        return result
