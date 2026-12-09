import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import (
    BendingEnergyLoss,
    DiffusionLoss,
    LocalNormalizedCrossCorrelationLoss,
    MaskedLoss,
)
from torchvision.transforms.functional import gaussian_blur

from hist3d.helper.utils import plot_to_image
from hist3d.registration.base import BaseMultiscaleRegistration


def map_fixed_to_moving_voxels(fixed_voxels_zyx, final_shape_zyx, affine_matrix, cp_grid=None, chunk_size=2**22):
    """Map voxels of the padded fixed volume to the padded moving volume, as apply_transform samples it.

    apply_transform samples the moving volume at affine_grid + dense field, the field being the control
    point grid interpolated trilinearly with aligned corners, so sampling the grid at the normalized
    coordinates of any point gives the same value as the dense field at a voxel. The points can be
    anywhere in the padded volume, e.g. a region of the fixed volume larger than its crop.

    Args:
        fixed_voxels_zyx (np.ndarray): (N, 3) voxel coordinates in the padded fixed volume, (z, y, x).
        final_shape_zyx (sequence): Padded shape shared by both volumes, (z, y, x).
        affine_matrix (torch.Tensor or np.ndarray): (1, 3, 4) affine in normalized (x, y, z) coordinates.
        cp_grid (torch.Tensor, optional): (1, D, H, W, 3) control point displacements in normalized
            coordinates. None for the affine alone. Defaults to None.
        chunk_size (int, optional): Points mapped at once. Defaults to 2**22.

    Returns:
        np.ndarray: (N, 3) voxel coordinates in the padded moving volume, (z, y, x).
    """
    shape = np.asarray(final_shape_zyx, dtype=np.float64)
    matrix = torch.as_tensor(np.asarray(affine_matrix), dtype=torch.float64).reshape(3, 4)
    cp = None if cp_grid is None else torch.as_tensor(cp_grid, dtype=torch.float64).permute(0, 4, 1, 2, 3)
    fixed_voxels_zyx = np.asarray(fixed_voxels_zyx, dtype=np.float64)
    moving = np.empty_like(fixed_voxels_zyx)
    for start in range(0, len(fixed_voxels_zyx), chunk_size):
        normalized_xyz = torch.from_numpy((2 * fixed_voxels_zyx[start : start + chunk_size] / (shape - 1) - 1)[:, ::-1].copy())
        mapped = normalized_xyz @ matrix[:, :3].T + matrix[:, 3]
        if cp is not None:
            grid = normalized_xyz.view(1, -1, 1, 1, 3)
            mapped += F.grid_sample(cp, grid, mode="bilinear", align_corners=True).view(3, -1).T
        moving[start : start + chunk_size] = (mapped.numpy()[:, ::-1] + 1) / 2 * (shape - 1)
    return moving


class DeformableSplineInstanceOptimization(BaseMultiscaleRegistration):
    def __init__(
        self,
        fixed_img,
        moving_img,
        pixel_spacing_um,
        lr=1e-3,
        loss_name="mi",
        loss_args={"num_bins": 23},
        optimizer_name="adam",
        add_scheduler=True,
        scheduler_patience=10,
        scheduler_factor=0.8,
        resolution_schedule=[0.25, 0.5, 0.75, 1.0],
        interpolation_mode=None,
        random_noise_factor_param_init=0,
        transition_steps=5,
        step_plot_tensorboard=25,
        save_hyperparameters=True,
        num_workers=0,
        affine_matrix=None,
        reg_loss_name="bending",
        reg_loss_args={"normalize": True},
        reg_loss_coeff=0.5,
        freeze_affine=True,
        freeze_epochs=np.inf,
        control_point_spacing_um=4000.0,
        checkpoints_path=None,
        enable_validation_on_full_resolution=True,
        is_3d=False,
        random_contrast=False,
        align_corners=True,
        padding=np.min,
        apply_blur=False,
        blur_sigma_um=10.0,  # 10 µm is a reasonable default to suppress nuclear texture without over-blurring at the cell level because MI can be sensitive to small misalignments of high-frequency features (microct does not show strong nuclear texture, so less blur is needed; for histology, more blur helps focus on cell-level structures and ignore nuclear details that are not consistently captured across stains)
        add_lncc_loss=False,
        lncc_coefficient=1e-5,
        adaptive_lncc=True,
        target_lncc_contribution=0.1,
        adaptive_lncc_momentum=0.97,
        adaptive_lncc_min_coeff=1e-6,
        adaptive_lncc_max_coeff=1e2,
        adaptive_lncc_eps=1e-8,
        overlap_mask_dilation_px=0,
        outside_overlap_penalty_coeff=0.0,
        outside_overlap_directional_band_px=3,
        outside_overlap_directional_axes="all",
        outside_overlap_directional_side="both",
        overlap_mask_mode="intersection",
        shape_loss_coeff=0.0,
    ):
        """Deformable registration using B-spline control points for multiscale registration.

        Control point spacing is defined ONCE at full resolution and NEVER changes during
        multiscale training. At each scale, the same cp_grid is interpolated fresh to the
        current image size. This guarantees:
          - Consistent physical deformation magnitude across all scales.
          - No adaptation of the grid is needed as scale_factor increases.
          - Nuclear structures (< spacing_um) are never individually deformed.

        Args:
            pixel_spacing_um (float | array-like): Physical pixel size in µm at full
                resolution (scale_factor=1). Can be a scalar or (H, W) / (D, H, W) array
                for anisotropic data. Used to convert control_point_spacing_um → pixels.
                Defaults to 1.0.
            reg_loss_name (str): Regularization loss type. Options: "diffusion", "bending". Defaults to "bending".
            reg_loss_args (dict): Arguments for the regularization loss. Defaults to {"normalize": True}.
            reg_loss_coeff (float): Coefficient for the regularization loss. Defaults to 0.5.
            freeze_affine (bool): Whether to freeze the affine matrix for the first freeze_epochs epochs. Defaults to True.
            freeze_epochs (int): Number of epochs to keep the affine matrix frozen at the start of training. Defaults to np.inf (always frozen).
            control_point_spacing_um (float): Spacing between control points in physical
                units (µm). This is the primary parameter — pixel spacing is derived from
                it at runtime using pixel_spacing_um. Defaults to 3000.0 µm.
                Example: 3000 µm at 12 µm/px → 250 px between control points.
                Since samples can have different spacings, always set this in µm.
            random_contrast (bool): Whether to apply random contrast augmentation to the moving image during training. Defaults to False.
            apply_blur (bool): Whether to apply Gaussian blur to the images before computing the similarity loss. Defaults to True.
            blur_sigma_um (float): Sigma for Gaussian blur applied to the images, in physical units (µm). Converted to pixels at runtime using pixel_spacing_um and current dataset scale
            add_lncc_loss (bool): Whether to add a local normalized cross-correlation loss to the main loss. Defaults to False.
            lncc_coefficient (float): Coefficient for the LNCC loss if add_lncc_loss is True. Defaults to 1e-4.
            adaptive_lncc (bool): If True, adapt the LNCC coefficient online so LNCC keeps a target
                relative contribution to the similarity loss.
            target_lncc_contribution (float): Target contribution ratio of LNCC in the similarity term.
                Example: 0.1 targets about 10%.
            adaptive_lncc_momentum (float): EMA momentum used to smooth per-batch coefficient updates.
            adaptive_lncc_min_coeff (float): Lower clamp for adaptive LNCC coefficient.
            adaptive_lncc_max_coeff (float): Upper clamp for adaptive LNCC coefficient.
            adaptive_lncc_eps (float): Numerical stability epsilon for adaptive coefficient computation.
            overlap_mask_dilation_px (int): Optional dilation radius (in pixels/voxels) applied
                to both validity masks before overlap intersection.
            outside_overlap_penalty_coeff (float): Coefficient for displacement-magnitude penalty
                outside overlap. Helps prevent unrealistic expansion in non-overlapping regions.
            outside_overlap_directional_band_px (int): Width of the outside boundary band used
                to limit depth from overlap boundary into the extra region.
                If 0, the full extra region is penalized.
            outside_overlap_directional_axes (str): Axes used in directional mode.
                3D options: "all", "x", "y", "z", "xy", "xz", "yz".
                2D options: "all", "x", "y", "xy".
            outside_overlap_directional_side (str): Which side to penalize in directional mode.
                Options: "both", "top", "bottom".
                In 3D, "top"/"bottom" refer to z-index side relative to overlap extent.
            overlap_mask_mode (str): Voxels a masked similarity is computed on, "intersection" of the
                fixed and warped moving supports, or their "union". On segmented images the intersection
                ignores where the outlines differ, the union makes that mismatch count. Defaults to
                "intersection".
            shape_loss_coeff (float): Weight of a soft Dice loss between the fixed support and the warped
                moving support, which matches the outlines from the masks alone, whatever the intensities.
                0 disables it. Defaults to 0.0.

        Note on multiscale training:
            The cp_grid shape is computed ONCE from the full-resolution image at init.
            Training at partial scales (e.g. 0.25, 0.5) is fine — the grid is always
            interpolated fresh to the current image size, so the full-resolution grid
            is always implicitly used. scale_factor=1.0 never needs to be in the
            resolution_schedule for the grid to be correct.
        """
        super(DeformableSplineInstanceOptimization, self).__init__(
            fixed_img=fixed_img,
            moving_img=moving_img,
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            optimizer_name=optimizer_name,
            add_scheduler=add_scheduler,
            scheduler_patience=scheduler_patience,
            scheduler_factor=scheduler_factor,
            resolution_schedule=resolution_schedule,
            interpolation_mode=interpolation_mode,
            random_noise_factor_param_init=random_noise_factor_param_init,
            transition_steps=transition_steps,
            save_hyperparameters=False,
            step_plot_tensorboard=step_plot_tensorboard,
            batch_size=1,
            num_workers=num_workers,
            checkpoints_path=checkpoints_path,
            enable_validation_on_full_resolution=enable_validation_on_full_resolution,
            is_3d=is_3d,
            align_corners=align_corners,
            padding=padding,
        )

        self.dataset.random_contrast = random_contrast

        self.set_full_res_shape()

        if save_hyperparameters:
            self.save_hyperparameters(ignore=["fixed_img", "moving_img", "save_hyperparameters", "padding", "affine_matrix"])

        self.freeze_affine = freeze_affine
        self.freeze_epochs = freeze_epochs
        self.affine_matrix = affine_matrix
        self.control_point_spacing_um = control_point_spacing_um
        self.pixel_spacing_um = pixel_spacing_um  # may be scalar or per-dim array
        # control_point_spacing in pixels is derived in define_parameters(),
        # where pixel_spacing_um is combined with the actual image shape.
        self.control_point_spacing = None
        # Interpolation mode for control-point grid → dense field
        self.cp_interpolation_mode = "trilinear" if is_3d else "bicubic"

        self.configure_reg_loss(reg_loss_name, reg_loss_args)
        self.reg_loss_coeff = reg_loss_coeff

        if self.checkpoints_path is None:
            self.define_parameters()
        else:
            self.load_checkpoints()

        self.apply_blur = apply_blur
        self.blur_sigma_um = blur_sigma_um

        if add_lncc_loss:
            self.lncc_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=3 if self.is_3d else 2)
            if "masked" in self.loss_name:
                self.lncc_loss = MaskedLoss(loss=self.lncc_loss)
        else:
            self.lncc_loss = None

        self.lncc_coefficient = lncc_coefficient
        self.adaptive_lncc = adaptive_lncc
        self.target_lncc_contribution = target_lncc_contribution
        self.adaptive_lncc_momentum = adaptive_lncc_momentum
        self.adaptive_lncc_min_coeff = adaptive_lncc_min_coeff
        self.adaptive_lncc_max_coeff = adaptive_lncc_max_coeff
        self.adaptive_lncc_eps = adaptive_lncc_eps
        self._lncc_coeff_ema = float(lncc_coefficient)

        self.overlap_mask_dilation_px = int(overlap_mask_dilation_px)
        self.outside_overlap_penalty_coeff = outside_overlap_penalty_coeff
        self.outside_overlap_directional_band_px = int(outside_overlap_directional_band_px)
        self.outside_overlap_directional_axes = outside_overlap_directional_axes.lower()
        self.outside_overlap_directional_side = outside_overlap_directional_side.lower()

        if self.is_3d:
            valid_axes = {"all", "x", "y", "z", "xy", "xz", "yz"}
        else:
            valid_axes = {"all", "x", "y", "xy"}
        if self.outside_overlap_directional_axes not in valid_axes:
            raise ValueError(f"outside_overlap_directional_axes must be one of {sorted(valid_axes)} for is_3d={self.is_3d}")
        if self.outside_overlap_directional_side not in {"both", "top", "bottom"}:
            raise ValueError("outside_overlap_directional_side must be one of {'both', 'top', 'bottom'}")

        if overlap_mask_mode not in {"intersection", "union"}:
            raise ValueError("overlap_mask_mode must be one of {'intersection', 'union'}")
        self.overlap_mask_mode = overlap_mask_mode
        self.shape_loss_coeff = shape_loss_coeff

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def set_full_res_shape(self):
        """Return the spatial shape of the full-resolution image.

        We query the dataset at scale_factor=1 without caching side-effects
        by temporarily overriding current_scale_factor and calling the internal
        loader directly (bypassing the LRU cache mutation).
        """
        saved = self.dataset.current_scale_factor
        self.dataset.current_scale_factor = 1.0
        shape = self.dataset[0]["moving_img"].shape[-3 if self.is_3d else -2 :]
        self.dataset.current_scale_factor = saved
        self._full_res_shape = shape

    def _resolve_control_point_spacing_px(self, image_shape):
        """Convert control_point_spacing_um → pixels for a given image shape.

        Supports scalar or per-dimension pixel_spacing_um (anisotropic data).
        Returns a per-dimension tuple of integer pixel spacings.
        """
        spacing_um = np.atleast_1d(np.array(self.pixel_spacing_um, dtype=float))
        ndim = len(image_shape)

        if spacing_um.ndim == 1 and spacing_um.size == 1:
            spacing_um = np.repeat(spacing_um, ndim)
        elif spacing_um.size != ndim:
            raise ValueError(f"pixel_spacing_um has {spacing_um.size} elements but image has {ndim} spatial dims.")

        cp_spacing_px = tuple(max(1, int(round(self.control_point_spacing_um / s))) for s in spacing_um)
        return cp_spacing_px

    def _cp_grid_shape_for_image(self, image_shape):
        """Compute the control-point grid spatial shape for a given image shape.

        Uses per-dimension pixel spacing to support anisotropic data.
        Adds 3 extra points per dimension to ensure full coverage at boundaries.
        """
        cp_spacing_px = self._resolve_control_point_spacing_px(image_shape)
        return tuple(max(3, int(np.ceil(s / sp)) + 3) for s, sp in zip(image_shape, cp_spacing_px))

    def _dense_field_from_cp(self, image_shape):
        """Interpolate control-point grid to a dense displacement field.

        Args:
            image_shape: target spatial shape (H, W) or (D, H, W).

        Returns:
            Tensor of shape (B, H, W, 2) or (B, D, H, W, 3).
        """
        B, *cp_spatial, C = self.cp_grid.shape

        fwd = [0, len(cp_spatial) + 1] + list(range(1, len(cp_spatial) + 1))  # (B, C, *spatial)
        rev = [0] + list(range(2, len(cp_spatial) + 2)) + [1]  # (B, *spatial, C)

        cp_permuted = self.cp_grid.permute(*fwd)

        mode = self.cp_interpolation_mode
        if self.is_3d and mode == "bicubic":
            mode = "trilinear"  # bicubic is 2D-only in PyTorch

        dense = F.interpolate(cp_permuted, size=image_shape, mode=mode, align_corners=self.align_corners)
        return dense.permute(*rev)

    def _get_dense_field(self, image_size):
        """Return the dense displacement field matching the given torch image size."""
        spatial_shape = tuple(image_size[-3:]) if self.is_3d else tuple(image_size[-2:])
        return self._dense_field_from_cp(spatial_shape)

    def _gaussian_blur_for_loss(self, img):
        """Apply Gaussian blur to an image tensor for loss computation.

        Sigma is computed in pixels from blur_sigma_um, pixel_spacing_um,
        and the current dataset scale_factor.

        Args:
            img: Tensor of shape (B, C, H, W) or (B, C, D, H, W).

        Returns:
            Blurred tensor of same shape.
        """
        scale = self.dataset.current_scale_factor if self.dataset.current_scale_factor else 1.0
        # At current scale, pixels are larger → sigma in pixels is smaller
        sigma_px = self.blur_sigma_um / (self.pixel_spacing_um / scale)

        # kernel_size must be odd and large enough to cover the Gaussian
        kernel_size = max(3, int(np.ceil(sigma_px * 6)) | 1)  # | 1 ensures odd

        if self.is_3d:
            # torchvision gaussian_blur is 2D only; apply per-slice for simplicity
            B, C, D, H, W = img.shape
            img_2d = img.reshape(B * C * D, 1, H, W)
            blurred = gaussian_blur(img_2d, kernel_size=[kernel_size, kernel_size], sigma=[sigma_px, sigma_px])
            return blurred.reshape(B, C, D, H, W)
        else:
            return gaussian_blur(img, kernel_size=[kernel_size, kernel_size], sigma=[sigma_px, sigma_px])

    def _dilate_binary_mask(self, mask, radius_px):
        """Dilate a binary mask using max-pooling.

        Args:
            mask: Bool or float tensor of shape (B, 1, H, W) or (B, 1, D, H, W).
            radius_px: Radius in pixels/voxels.
        """
        if radius_px <= 0:
            return mask

        kernel = 2 * int(radius_px) + 1
        if self.is_3d:
            dilated = F.max_pool3d(mask.float(), kernel_size=kernel, stride=1, padding=radius_px)
        else:
            dilated = F.max_pool2d(mask.float(), kernel_size=kernel, stride=1, padding=radius_px)
        return dilated > 0.5

    def _get_validity_masks(self, batch):
        """Build fixed-valid and warped-moving-valid masks.

        If explicit masks are available in the batch, use them and warp the moving mask.
        Otherwise, fall back to non-zero intensity support.
        """
        fixed_key = "fixed_mask" if "fixed_mask" in batch else "fixed_img"
        moving_key = "moving_mask" if "moving_mask" in batch else "moving_img"

        fixed_valid = batch[fixed_key] > 0
        moving_valid = batch[moving_key] > 0

        warped_moving_valid = self.apply_transform(moving_valid.float(), interpolation_mode="nearest") > 0.5

        if self.overlap_mask_dilation_px > 0:
            fixed_valid = self._dilate_binary_mask(fixed_valid, self.overlap_mask_dilation_px)
            warped_moving_valid = self._dilate_binary_mask(warped_moving_valid, self.overlap_mask_dilation_px)

        return fixed_valid, warped_moving_valid

    def _compute_shape_loss(self, batch):
        """Soft Dice loss between the fixed support and the warped moving support.

        The moving support is warped with bilinear sampling, so the loss has a gradient at the
        outline of the moving image, where the nearest-neighbour validity mask has none.
        """
        fixed_key = "fixed_mask" if "fixed_mask" in batch else "fixed_img"
        moving_key = "moving_mask" if "moving_mask" in batch else "moving_img"
        fixed_support = (batch[fixed_key] > 0).float()
        warped_support = self.apply_transform((batch[moving_key] > 0).float(), interpolation_mode="bilinear")
        intersection = (fixed_support * warped_support).sum()
        return 1 - 2 * intersection / (fixed_support.sum() + warped_support.sum()).clamp_min(1.0)

    def _compute_outside_overlap_penalty(self, fixed_valid, warped_moving_valid, overlap, dense_field, device):
        """Penalize deformation in warped-moving-only regions.

        Region definition:
          extra = warped_moving_valid & (~fixed_valid)

        Side selection:
          - "top" / "bottom" split with respect to overlap z/y extent.
          - "both" keeps both sides.

        Band behavior:
          - band_px == 0: keep full selected extra region.
          - band_px > 0: keep only a slab of depth `band_px` from overlap boundary.
        """
        if self.outside_overlap_penalty_coeff <= 0:
            zero = torch.zeros((), device=device)
            return zero, zero

        extra = (warped_moving_valid & (~fixed_valid)).float().squeeze(1)
        region = extra.clone()
        band_px = int(self.outside_overlap_directional_band_px)

        if self.is_3d:
            B, D, H, W = region.shape
            z_coords = torch.arange(D, device=device).view(1, D, 1, 1).expand(B, D, H, W)
            side_mask = torch.ones_like(region)

            overlap_presence = overlap.squeeze(1) > 0.5
            extra_presence = region > 0

            for b in range(B):
                z_overlap = torch.where(overlap_presence[b].any(dim=(1, 2)))[0]
                z_extra = torch.where(extra_presence[b].any(dim=(1, 2)))[0]
                if z_extra.numel() == 0:
                    side_mask[b] = 0.0
                    continue

                if z_overlap.numel() > 0:
                    z_top = int(z_overlap.min().item())
                    z_bottom = int(z_overlap.max().item())
                else:
                    # No overlap: fallback to warped-moving extent
                    z_top = int(z_extra.min().item())
                    z_bottom = int(z_extra.max().item())

                if self.outside_overlap_directional_side == "top":
                    cond = z_coords[b] < z_top
                    if band_px > 0:
                        cond = cond & (z_coords[b] >= max(0, z_top - band_px))
                    side_mask[b] = cond.float()
                elif self.outside_overlap_directional_side == "bottom":
                    cond = z_coords[b] > z_bottom
                    if band_px > 0:
                        cond = cond & (z_coords[b] <= min(D - 1, z_bottom + band_px))
                    side_mask[b] = cond.float()
                else:  # both
                    if band_px > 0 and z_overlap.numel() > 0:
                        top_cond = (z_coords[b] < z_top) & (z_coords[b] >= max(0, z_top - band_px))
                        bot_cond = (z_coords[b] > z_bottom) & (z_coords[b] <= min(D - 1, z_bottom + band_px))
                        side_mask[b] = (top_cond | bot_cond).float()
                    else:
                        side_mask[b] = 1.0

            region = region * side_mask
        else:
            B, H, W = region.shape
            y_coords = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)
            side_mask = torch.ones_like(region)

            overlap_presence = overlap.squeeze(1) > 0.5
            extra_presence = region > 0

            for b in range(B):
                y_overlap = torch.where(overlap_presence[b].any(dim=1))[0]
                y_extra = torch.where(extra_presence[b].any(dim=1))[0]
                if y_extra.numel() == 0:
                    side_mask[b] = 0.0
                    continue

                if y_overlap.numel() > 0:
                    y_top = int(y_overlap.min().item())
                    y_bottom = int(y_overlap.max().item())
                else:
                    y_top = int(y_extra.min().item())
                    y_bottom = int(y_extra.max().item())

                if self.outside_overlap_directional_side == "top":
                    cond = y_coords[b] < y_top
                    if band_px > 0:
                        cond = cond & (y_coords[b] >= max(0, y_top - band_px))
                    side_mask[b] = cond.float()
                elif self.outside_overlap_directional_side == "bottom":
                    cond = y_coords[b] > y_bottom
                    if band_px > 0:
                        cond = cond & (y_coords[b] <= min(H - 1, y_bottom + band_px))
                    side_mask[b] = cond.float()
                else:
                    if band_px > 0 and y_overlap.numel() > 0:
                        top_cond = (y_coords[b] < y_top) & (y_coords[b] >= max(0, y_top - band_px))
                        bot_cond = (y_coords[b] > y_bottom) & (y_coords[b] <= min(H - 1, y_bottom + band_px))
                        side_mask[b] = (top_cond | bot_cond).float()
                    else:
                        side_mask[b] = 1.0

            region = region * side_mask

        if self.is_3d:
            use_x = self.outside_overlap_directional_axes in {"all", "x", "xy", "xz"}
            use_y = self.outside_overlap_directional_axes in {"all", "y", "xy", "yz"}
            use_z = self.outside_overlap_directional_axes in {"all", "z", "xz", "yz"}

            comp_sq = torch.zeros_like(region)
            if use_x:
                comp_sq = comp_sq + dense_field[..., 0] ** 2
            if use_y:
                comp_sq = comp_sq + dense_field[..., 1] ** 2
            if use_z:
                comp_sq = comp_sq + dense_field[..., 2] ** 2
        else:
            use_x = self.outside_overlap_directional_axes in {"all", "x", "xy"}
            use_y = self.outside_overlap_directional_axes in {"all", "y", "xy"}

            comp_sq = torch.zeros_like(region)
            if use_x:
                comp_sq = comp_sq + dense_field[..., 0] ** 2
            if use_y:
                comp_sq = comp_sq + dense_field[..., 1] ** 2

        weight_sum = region.sum().clamp_min(1.0)
        penalty = (comp_sq * region).sum() / weight_sum
        return penalty, region

    # ------------------------------------------------------------------
    # Parameter / checkpoint management
    # ------------------------------------------------------------------

    def configure_reg_loss(self, name, args):
        if name == "diffusion":
            self.reg_loss = DiffusionLoss(**args)
        elif name == "bending":
            self.reg_loss = BendingEnergyLoss(**args)
        else:
            raise NotImplementedError

    def load_affine_matrix(self):
        if isinstance(self.affine_matrix, str):
            print("Loading affine matrix from checkpoint.")
            self.affine_matrix = torch.nn.Parameter(torch.load(self.affine_matrix)["state_dict"]["affine_matrix"])
        elif not isinstance(self.affine_matrix, torch.nn.Parameter):
            # A bounded affine returns a matrix computed from its own parameters, not one of them.
            # Only a Parameter is registered on the module, which Lightning moves to the GPU with
            # cp_grid and the optimizer can update.
            self.affine_matrix = torch.nn.Parameter(self.affine_matrix.detach().clone())
        self.affine_matrix.requires_grad = not self.freeze_affine

    def define_parameters(self):
        self.load_affine_matrix()

        cp_spacing_px = self._resolve_control_point_spacing_px(self._full_res_shape)
        cp_shape = self._cp_grid_shape_for_image(self._full_res_shape)
        n_dims = 3 if self.is_3d else 2

        # Store resolved pixel spacing for logging / inspection
        self.control_point_spacing = cp_spacing_px  # tuple, one value per spatial dim

        print(
            f"B-spline control points: spacing={self.control_point_spacing_um} µm "
            f"→ {cp_spacing_px} px/dim (pixel_spacing_um={self.pixel_spacing_um})\n"
            f"  cp_grid shape: {cp_shape}  |  full-res image: {self._full_res_shape}"
        )

        self.cp_grid = torch.nn.Parameter(
            torch.zeros(self.batch_size, *cp_shape, n_dims)
            + self.random_noise_factor_param_init * torch.randn(self.batch_size, *cp_shape, n_dims),
            requires_grad=True,
        )

    def load_checkpoints(self):
        """Load checkpoint.

        Only the sparse cp_grid is stored in the checkpoint (as an nn.Parameter).
        The dense displacement field is NEVER saved — it is always re-computed
        on-the-fly by bicubic/trilinear interpolation of cp_grid at the needed
        resolution. This means loading a checkpoint and applying it at a higher
        resolution than the one used during training produces NO upsampling
        artifacts, because the interpolation is done fresh from the sparse
        control points.
        """
        state_dict = torch.load(self.checkpoints_path)["state_dict"]
        # cp_grid and affine_matrix are nn.Parameters → stored directly in state_dict
        self.affine_matrix = torch.nn.Parameter(state_dict["affine_matrix"], requires_grad=False)
        self.cp_grid = torch.nn.Parameter(state_dict["cp_grid"], requires_grad=False)
        print(
            "Loaded B-spline control-point grid with shape {}. "
            "Dense field will be interpolated fresh at inference time.".format(self.cp_grid.shape)
        )
        # No interpolation_step needed: cp_grid is resolution-agnostic.
        # Set dataset to full resolution so inference/validation works out of the box.
        self.dataset.set_new_scale_factor(1.0)

    def configure_optimizers(self):
        return self.configure_optimizers_params(params=[self.affine_matrix, self.cp_grid])

    # ------------------------------------------------------------------
    # Core transform
    # ------------------------------------------------------------------

    def apply_transform(self, moving_img, fixed_img=None, interpolation_mode="bilinear"):
        dense_field = self._get_dense_field(moving_img.size())

        if self.affine_matrix is not None:
            affine_grid = F.affine_grid(self.affine_matrix, moving_img.size(), align_corners=self.align_corners)
            grid = affine_grid + dense_field
        else:
            grid = dense_field

        return F.grid_sample(moving_img, grid, mode=interpolation_mode, align_corners=self.align_corners, padding_mode="zeros")

    def forward(self, moving_img, fixed_img=None):
        return self.apply_transform(moving_img)

    # ------------------------------------------------------------------
    # Multiscale: no cp_grid resizing needed – same grid, fresh interpolation
    # ------------------------------------------------------------------

    def interpolation_step(self, scale_factor, reset_optimizer=False, reset_lr=True, clear_cache=False):
        """Update the dataset resolution.

        The cp_grid is resolution-agnostic: it is always interpolated fresh to the
        current image size, so no grid resizing or information loss occurs when
        transitioning between resolutions.
        """
        if scale_factor != self.dataset.current_scale_factor:
            if clear_cache:
                torch.cuda.empty_cache()
            self.dataset.set_new_scale_factor(scale_factor)
            if reset_optimizer:
                self.reset_optimizer(reset_lr=reset_lr)

    # ------------------------------------------------------------------
    # Jacobian determinant
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_jacobian_det_torch(displacement_field, edge_order=1):
        """Compute Jacobian determinant of a displacement field.

        Args:
            displacement_field: Tensor of shape (B, C, *spatial) where C=2 (2D) or C=3 (3D).
            edge_order (int): Edge order for gradient computation.

        Returns:
            Jacobian determinant tensor of shape (B, *spatial).
        """
        B, C, *vol_shape = displacement_field.shape
        assert C in (2, 3)

        if C == 2:
            disp_x = displacement_field[:, 0]
            disp_y = displacement_field[:, 1]

            dx_dx = torch.gradient(disp_x, dim=2, edge_order=edge_order)[0] + 1
            dx_dy = torch.gradient(disp_x, dim=1, edge_order=edge_order)[0]
            dy_dx = torch.gradient(disp_y, dim=2, edge_order=edge_order)[0]
            dy_dy = torch.gradient(disp_y, dim=1, edge_order=edge_order)[0] + 1

            return dx_dx * dy_dy - dx_dy * dy_dx

        else:  # C == 3
            disp_x = displacement_field[:, 0]
            disp_y = displacement_field[:, 1]
            disp_z = displacement_field[:, 2]

            dx_dx = torch.gradient(disp_x, dim=3, edge_order=edge_order)[0] + 1
            dx_dy = torch.gradient(disp_x, dim=2, edge_order=edge_order)[0]
            dx_dz = torch.gradient(disp_x, dim=1, edge_order=edge_order)[0]
            dy_dx = torch.gradient(disp_y, dim=3, edge_order=edge_order)[0]
            dy_dy = torch.gradient(disp_y, dim=2, edge_order=edge_order)[0] + 1
            dy_dz = torch.gradient(disp_y, dim=1, edge_order=edge_order)[0]
            dz_dx = torch.gradient(disp_z, dim=3, edge_order=edge_order)[0]
            dz_dy = torch.gradient(disp_z, dim=2, edge_order=edge_order)[0]
            dz_dz = torch.gradient(disp_z, dim=1, edge_order=edge_order)[0] + 1

            return (
                dx_dx * (dy_dy * dz_dz - dy_dz * dz_dy) - dx_dy * (dy_dx * dz_dz - dy_dz * dz_dx) + dx_dz * (dy_dx * dz_dy - dy_dy * dz_dx)
            )

    def _jacobian_metric_shape(self, max_voxels=2**24):
        """Full resolution shape scaled down to at most max_voxels.

        The field is interpolated from control points hundreds of voxels apart, so its Jacobian is the
        same on a coarser grid. At full resolution an LSFM lymph node is ~1e9 voxels, and the field with
        its nine derivatives held ~70 GB of GPU at the end of every epoch.
        """
        n_voxels = float(np.prod(self._full_res_shape))
        ratio = min(1.0, (max_voxels / n_voxels) ** (1.0 / len(self._full_res_shape)))
        return tuple(max(2, int(round(s * ratio))) for s in self._full_res_shape)

    def validation_metric(self, epoch, method="torch"):
        if method != "torch":
            raise NotImplementedError("Only 'torch' method is supported for B-spline Jacobian.")
        with torch.no_grad():
            dense_field = self._dense_field_from_cp(self._jacobian_metric_shape())
            permutation_indices = [0, 4, 1, 2, 3] if self.is_3d else [0, 3, 1, 2]
            jacobian_det = self._compute_jacobian_det_torch(dense_field.permute(*permutation_indices))
        negative_jacobian_percentage = (jacobian_det < 0).float().mean().item() * 100
        self.logger.log_metrics({"negative_jacobian_percentage_{}".format(method): negative_jacobian_percentage}, step=epoch)

    def validation_metrics(self, epoch):
        self.validation_metric(epoch, method="torch")

    # ------------------------------------------------------------------
    # Plotting helpers
    # ------------------------------------------------------------------

    def get_moving_img_for_plot(self, sample):
        device = self.affine_matrix.device
        moving_img = sample["moving_img"].unsqueeze(0).to(device)
        grid = F.affine_grid(self.affine_matrix, moving_img.size(), align_corners=self.align_corners)
        return F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros").squeeze(0)

    def visualize_deformation_field(self, scale_factor=0.05, return_fig=False):
        if self.is_3d:
            print("No field visualization for 3D.")
            return

        # Compute dense field at a small display resolution without touching cp_grid
        saved = self.dataset.current_scale_factor
        self.dataset.set_new_scale_factor(scale_factor)
        display_shape = self.dataset[0]["moving_img"].shape[-2:]
        self.dataset.set_new_scale_factor(saved)

        dense_field = self._dense_field_from_cp(display_shape)
        deformation_field_np = dense_field.detach().cpu().numpy()[0]  # (H, W, 2)

        U = deformation_field_np[..., 0]
        V = deformation_field_np[..., 1]

        fig, ax = plt.subplots(figsize=(15, 10))
        plt.quiver(U, V)
        plt.title("B-spline Deformation Field (2D), display_scale={}".format(scale_factor))
        plt.xlabel("X-axis")
        plt.ylabel("Y-axis")
        plt.gca().invert_yaxis()

        if return_fig:
            return fig
        else:
            plt.show()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        fixed_img = batch["fixed_img"]
        moving_img = batch["moving_img"]

        warped_img = self.forward(moving_img)
        fixed_valid, warped_moving_valid = self._get_validity_masks(batch)
        if self.overlap_mask_mode == "union":
            overlap_mask = fixed_valid | warped_moving_valid
        else:
            overlap_mask = fixed_valid & warped_moving_valid

        # Blur both images before similarity loss to suppress nuclear texture
        if self.apply_blur:
            warped_for_loss = self._gaussian_blur_for_loss(warped_img)
            fixed_for_loss = self._gaussian_blur_for_loss(fixed_img)
        else:
            warped_for_loss = warped_img
            fixed_for_loss = fixed_img

        mask = None
        if "masked" in self.loss_name:
            mask = overlap_mask
            sim_loss = self.loss_func(fixed_for_loss, warped_for_loss, mask=mask)
            self.log("overlap_fraction", mask.float().mean(), prog_bar=False, on_step=False, on_epoch=True)
        else:
            sim_loss = self.loss_func(fixed_for_loss, warped_for_loss)

        if self.lncc_loss is not None:
            if "masked" in self.loss_name:
                lncc_raw = self.lncc_loss(fixed_for_loss, warped_for_loss, mask=mask)
            else:
                lncc_raw = self.lncc_loss(fixed_for_loss, warped_for_loss)

            lncc_coeff_effective = float(self.lncc_coefficient)
            if self.adaptive_lncc:
                sim_ref = sim_loss.detach().abs()
                lncc_ref = lncc_raw.detach().abs()
                coeff_batch = (self.target_lncc_contribution * sim_ref / (lncc_ref + self.adaptive_lncc_eps)).item()
                self._lncc_coeff_ema = (
                    self.adaptive_lncc_momentum * self._lncc_coeff_ema + (1.0 - self.adaptive_lncc_momentum) * coeff_batch
                )
                lncc_coeff_effective = float(np.clip(self._lncc_coeff_ema, self.adaptive_lncc_min_coeff, self.adaptive_lncc_max_coeff))

            lncc_loss_value = lncc_coeff_effective * lncc_raw
            sim_before_lncc = sim_loss.detach().abs()
            lncc_abs = lncc_loss_value.detach().abs()
            lncc_contribution_ratio = lncc_abs / (sim_before_lncc + lncc_abs + self.adaptive_lncc_eps)

            self.log("lncc_loss_raw", lncc_raw, prog_bar=True, on_step=False, on_epoch=True)
            self.log("lncc_coeff_effective", lncc_coeff_effective, prog_bar=False, on_step=False, on_epoch=True)
            self.log("lncc_contribution_ratio", lncc_contribution_ratio, prog_bar=False, on_step=False, on_epoch=True)
            self.log("lncc_loss * coeff", lncc_loss_value, prog_bar=True, on_step=False, on_epoch=True)

            self.log("{}_loss".format(self.loss_name), sim_loss, prog_bar=True, on_step=False, on_epoch=True)
            sim_loss += lncc_loss_value

        # Regularization applied on the dense field at the current (possibly downsampled) resolution
        dense_field = self._get_dense_field(moving_img.size())
        permutation_indices = [0, 4, 1, 2, 3] if self.is_3d else [0, 3, 1, 2]
        regularization_loss = self.reg_loss(dense_field.permute(*permutation_indices))

        outside_overlap_penalty, outside_weight_mask = self._compute_outside_overlap_penalty(
            fixed_valid=fixed_valid,
            warped_moving_valid=warped_moving_valid,
            overlap=overlap_mask,
            dense_field=dense_field,
            device=moving_img.device,
        )
        if self.outside_overlap_penalty_coeff > 0:
            self.log("outside_overlap_penalty", outside_overlap_penalty, prog_bar=False, on_step=False, on_epoch=True)
            if outside_weight_mask.ndim > 0:
                self.log("outside_weight_fraction", outside_weight_mask.mean(), prog_bar=False, on_step=False, on_epoch=True)

        total_loss = sim_loss + self.reg_loss_coeff * regularization_loss + self.outside_overlap_penalty_coeff * outside_overlap_penalty

        if self.shape_loss_coeff > 0:
            shape_loss = self._compute_shape_loss(batch)
            self.log("shape_dice_loss", shape_loss, prog_bar=True, on_step=False, on_epoch=True)
            total_loss = total_loss + self.shape_loss_coeff * shape_loss

        self.log("train_loss", total_loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("similarity_loss", sim_loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("regularization_loss", regularization_loss, prog_bar=True, on_step=False, on_epoch=True)

        return total_loss

    def on_train_epoch_start(self):
        if self.freeze_affine and (self.current_epoch + 1) >= self.freeze_epochs:
            print("\nUnfreezing the affine matrix at epoch {}.".format(self.current_epoch))
            self.affine_matrix.requires_grad = True
            self.freeze_affine = False

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        if (self.current_epoch + 1) % self.step_plot_tensorboard == 0:
            fig = self.visualize_deformation_field(scale_factor=0.05, return_fig=True)
            if fig is not None:
                self.logger.experiment.add_image("field_quiver_plot", plot_to_image(fig), self.current_epoch)

    def on_train_end(self):
        random_contrast = self.dataset.random_contrast
        self.dataset.random_contrast = False
        super().on_train_end()
        self.dataset.random_contrast = random_contrast

    def get_final_dense_df(self, fixed_spacing_um, moving_spacing_um):
        scale_factor = np.array(fixed_spacing_um) / np.array(moving_spacing_um)
        print(
            f"Computing final dense deformation field at full resolution with scale factor {scale_factor} (fixed_spacing_um={fixed_spacing_um}, moving_spacing_um={moving_spacing_um})."
        )
        print(f"Target shape: {self._full_res_shape * scale_factor}")
        return self._get_dense_field(np.array(self._full_res_shape * scale_factor).astype(int))
