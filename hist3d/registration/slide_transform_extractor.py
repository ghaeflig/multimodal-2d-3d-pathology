import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F

from hist3d.registration.dask_transform_extractor import DaskTransformExtractor


class SlideTransformExtractor(DaskTransformExtractor):
    def __init__(
        self,
        slide,
        theta_block,
        patch_size,
        bounding_box_block,
        padding_block,
        theta_ln=None,  # Optional: only needed for LN-level extraction
        bounding_box_ln_dict=None,
        padding_ln_dict=None,
        rotation_block=None,
        level=0,
        annotation=None,
        buffer_window=4,
        invert_theta=False,
        align_corners=True,
        debug=False,
        deformable_models_dict=None,
        raw_he_ln=False,
        save_from_pyramid_level=0,
        output_patch_size=None,
    ):
        """Extract patches from a WSI slide using a given affine transformation. For different level than 0, the extracted patch will be the
        same as with level 0 (same size, same coverage) but the resolution will not be the same.
        TODO: Maybe not the best implementation for the different levels, will be reviewed if needed, level is not working

        Args:
            slide (tiatoolbox): The WSI slide to extract patches from. The raw one.
            theta_block (np.ndarray or torch.Tensor): The affine transformation matrix for the block.
            theta_ln (dict): A dictionary of affine transformation matrices for each lymph node.
            patch_size (tuple): The size of the patches to extract in level 0 coordinates of the registered space.
            bounding_box_block (dict, optional): The bounding box for the block in level 0 in the raw space. Defaults to None.
            bounding_box_ln_dict (dict, optional): The bounding box for each lymph node in level 0 in the registered block space. Defaults to None.
            padding_block (tuple, optional): Padding applied to the block during registration in level 0 in the raw space. Defaults to None.
            padding_ln_dict (dict, optional): Padding applied to each lymph node during registration in level 0 in the registered space. Defaults to None.
            level (int, optional): The level of the slide to extract patches from. Defaults to 0.
            annotation (GeoJsonHE, optional): The annotation object containing geojson information. Defaults to None.
            buffer_window (int, optional): Buffer pixels to take around the patch to get a proper context for edges interpolation. Defaults to 4.
            invert_theta (bool, optional): Whether to invert the affine transformation matrix. Defaults to False.
            align_corners (bool, optional): Whether to align corners during extraction. Defaults to True.
            debug (bool, optional): Whether to enable debug mode. Defaults to False.
            deformable_models_dict (dict, optional): A dictionary of DeformableSplineInstanceOptimization models (or checkpoint paths)
                keyed by lymph node key. Each model provides a B-spline deformable field applied after the LN affine transform.
                Defaults to None.
            raw_he_ln (bool, optional): Whether the LN registration was performed against the raw (unregistered) H&E LN instead of the
                block-affine-registered H&E LN. When True, the LN affine maps directly to raw H&E coordinates, so the block affine
                chain (steps 6-9) is skipped and raw_bounding_box_ln_dict is used for the LN offset. Defaults to False.
            save_from_pyramid_level (int, optional): Pyramid level used when saving the warped H&E slide.
                Registered block/LN coordinates coming from that saved slide are in this downsampled space and
                are internally upscaled by 2**save_from_pyramid_level to match level-0 registration coordinates.
                Defaults to 0.
            output_patch_size (tuple, optional): Forces the pixel shape (H, W) of the returned patch while
                keeping the physical extent set by ``patch_size``. Without it the shape follows the pyramid
                level, so a fixed level yields different pixel counts across scanners. Defaults to None.
        """
        self.slide = slide
        self.level = level
        self.output_patch_size = (
            None if output_patch_size is None else tuple(int(v) for v in np.maximum(np.round(output_patch_size).astype(int), 1))
        )
        self.save_from_pyramid_level = int(save_from_pyramid_level)
        if self.save_from_pyramid_level < 0:
            raise ValueError("save_from_pyramid_level must be >= 0")
        self._registered_to_level0_scale = float(2**self.save_from_pyramid_level)

        # Keep all coordinates in level 0 - no scaling needed
        self.bounding_box_block = bounding_box_block
        self.bounding_box_ln_dict = bounding_box_ln_dict or {}
        self.padding_block = padding_block
        self.padding_ln_dict = padding_ln_dict or {}
        self.rotation_block = rotation_block

        self.annotation = annotation

        # Array shape for registration should be at level 0
        array_shape = (
            bounding_box_block["y_max"] - bounding_box_block["y_min"],
            bounding_box_block["x_max"] - bounding_box_block["x_min"],
        )
        # X and Y are swapped if 90 degree rotation was applied before block registration
        if self.rotation_block is not None and np.isclose(self.rotation_block["angle"], np.pi / 2):
            array_shape = (array_shape[1], array_shape[0])

        super().__init__(
            dask_array=None,
            theta=theta_block,
            patch_size=np.array(patch_size),
            full_size_z=False,
            bounding_box=None,
            padding=self.padding_block,
            buffer_window=buffer_window,
            invert_theta=invert_theta,
            is_3d=False,
            align_corners=align_corners,
            array_shape=array_shape,
            debug=debug,
        )
        self.padding = None

        self.downsample_factor = slide.info.level_downsamples[level] if hasattr(slide.info, "level_downsamples") else 1.0

        self.voxel_affine_block = self.voxel_affine.copy()
        del self.voxel_affine

        self.theta_ln = theta_ln or {}
        self.theta_block = self.theta.copy()
        self.theta = None
        self.invert_theta = invert_theta
        self.current_ln_key = ""

        # Deformable spline models (one per LN)
        self.deformable_models_dict = deformable_models_dict or {}
        # Cache for precomputed dense fields per LN (lazily populated)
        self._dense_fields_cache = {}

        self.raw_he_ln = raw_he_ln

    def _get_ln_shape_in_registration_space(self, ln_key):
        """Return LN (H, W) in the coordinate space used by LN affine/deformable transforms."""
        bbox = self.bounding_box_ln_dict[ln_key]
        ln_shape = np.array([bbox["y_max"] - bbox["y_min"], bbox["x_max"] - bbox["x_min"]], dtype=float)

        # In raw_he_ln mode, raw_bounding_box is in raw slide level-0 coordinates,
        # while LN affine/deformable are defined in the saved registration space.
        if self.raw_he_ln:
            if self._registered_to_level0_scale != 1.0:
                ln_shape = ln_shape / self._registered_to_level0_scale
            # In the raw LN pipeline, the LN crop is rotated before affine training.
            # Affine conversion must therefore use the rotated LN shape.
            if self.rotation_block is not None and self.rotation_block["angle"] != 0:
                ln_shape = ln_shape[::-1]

        ln_shape = np.maximum(np.round(ln_shape).astype(int), 1)
        return ln_shape

    def _get_ln_control_points(self, ln_key):
        """Get the B-spline control points for a lymph node, caching the result.

        The control points are the sparse B-spline knots (not interpolated to full resolution).
        Coordinates in this field use the PyTorch normalized convention: grid values in [-1, 1].

        Args:
            ln_key (str): The lymph node key.

        Returns:
            tuple: (cp_grid_torch, padded_shape) where cp_grid_torch is (1, *cp_spatial, 2)
                   in normalized coordinates and padded_shape is (H, W) of the padded LN image.
                   Returns None if no deformable model for this LN.
        """
        if ln_key in self._dense_fields_cache:
            return self._dense_fields_cache[ln_key]

        model = self.deformable_models_dict.get(ln_key)
        if model is None:
            return None

        # Load from checkpoint path if string
        if isinstance(model, str):
            state_dict = torch.load(model, map_location="cpu")["state_dict"]
            cp_grid = state_dict["cp_grid"]  # (B, *cp_spatial, C)
        elif hasattr(model, "cp_grid"):
            cp_grid = model.cp_grid.data
        else:
            raise ValueError(f"Unsupported deformable model type for LN '{ln_key}': {type(model)}")

        # Compute padded LN shape (the shape on which deformable registration was performed)
        padding_ln = self.padding_ln_dict[ln_key]
        ln_shape = self._get_ln_shape_in_registration_space(ln_key)
        pad_total = np.array([padding_ln[0][0] + padding_ln[0][1], padding_ln[1][0] + padding_ln[1][1]])
        padded_shape = tuple(ln_shape + pad_total)

        # Store control points on CPU (no dense field interpolation)
        if isinstance(cp_grid, torch.Tensor):
            cp_grid = cp_grid.detach().cpu()

        self._dense_fields_cache[ln_key] = (cp_grid, padded_shape)
        if self.debug:
            print(f"🔧 DEBUG: Cached control points for LN '{ln_key}': " f"cp_grid shape={list(cp_grid.shape)}, padded_shape={padded_shape}")

        return cp_grid, padded_shape

    def _apply_deformable_displacement(self, coords, ln_key, grid_shape=None):
        """Apply deformable displacement by sparse sampling control points for a lymph node.

        This method avoids creating a dense field by sampling the B-spline control points
        only at the coordinates we need. This scales with #coordinates (~few million) rather
        than full volume size (~600+ GB for large patches).

        Args:
            coords (np.ndarray): Coordinates in the padded LN space (y, x), shape (N, 2).
            ln_key (str): The lymph node key.
            grid_shape (tuple, optional): The (dy, dx) shape of the grid. If None, uses self.patch_size.

        Returns:
            np.ndarray: Displaced coordinates in the padded LN space (y, x), shape (N, 2).
        """
        result = self._get_ln_control_points(ln_key)
        if result is None:
            return coords

        cp_grid, padded_shape = result

        # Reshape coordinates back to patch structure (dy, dx)
        if grid_shape is None:
            dy, dx = self.patch_size
        else:
            dy, dx = grid_shape
        coords_torch = torch.from_numpy(coords).float().reshape(dy, dx, 2)

        H, W = padded_shape

        # Convert padded coordinates to normalized cp_grid coordinates [-1, 1]
        if self.align_corners:
            norm_y = 2.0 * coords_torch[..., 0] / (H - 1) - 1.0 if H > 1 else torch.zeros_like(coords_torch[..., 0])
            norm_x = 2.0 * coords_torch[..., 1] / (W - 1) - 1.0 if W > 1 else torch.zeros_like(coords_torch[..., 1])
        else:
            norm_y = 2.0 * coords_torch[..., 0] / H - 1.0
            norm_x = 2.0 * coords_torch[..., 1] / W - 1.0

        # Prepare grid for PyTorch grid_sample: (1, dy, dx, 2) with order (x, y)
        grid_sample_coords = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)  # (1, dy, dx, 2)
        grid_sample_coords = grid_sample_coords.float()

        # Reshape cp_grid for grid_sample: (1, C, H, W) where C=2
        # cp_grid has shape (1, *cp_spatial, 2) with 4 dims -> permute to (1, 2, *cp_spatial)
        # For 2D: (1, H_cp, W_cp, 2) -> (1, 2, H_cp, W_cp), so permutation is [0, 3, 1, 2]
        perm_fwd = [0, 3, 1, 2]  # Move last dim (channel) to position 1
        cp_permuted = cp_grid.permute(*perm_fwd).float()  # (1, 2, *cp_spatial)

        # Sample displacements at query coordinates using grid_sample
        with torch.no_grad():
            sampled_disp = F.grid_sample(
                cp_permuted, grid_sample_coords, mode="bicubic", padding_mode="zeros", align_corners=self.align_corners
            )  # (1, 2, dy, dx)
            # Reshape to (N, 2) in (x, y) order
            sampled_disp = sampled_disp.squeeze(0).permute(1, 2, 0).reshape(-1, 2).cpu().numpy()  # (N, 2) in (x, y) order

        # sampled_disp is in PyTorch (x, y) normalized displacement [-1, 1]
        # Convert to pixel displacement and reorder to (y, x)
        if self.align_corners:
            pixel_disp_x = sampled_disp[:, 0] * (W - 1) / 2.0
            pixel_disp_y = sampled_disp[:, 1] * (H - 1) / 2.0
        else:
            pixel_disp_x = sampled_disp[:, 0] * W / 2.0
            pixel_disp_y = sampled_disp[:, 1] * H / 2.0

        # Reorder from (x, y) to (y, x) for numpy convention and reshape to original coords shape
        displacements = np.stack([pixel_disp_y, pixel_disp_x], axis=1)  # (N, 2)

        coords_displaced = coords.astype(np.float64).copy()
        coords_displaced += displacements

        if self.debug:
            print(
                f"🔧 DEBUG: Deformable displacement (sparse) for LN '{ln_key}':\n"
                f"   Displacement range: dy=[{displacements[:, 0].min():.2f}, {displacements[:, 0].max():.2f}], "
                f"dx=[{displacements[:, 1].min():.2f}, {displacements[:, 1].max():.2f}]\n"
                f"   Coord shift: mean_dy={displacements[:, 0].mean():.2f}, mean_dx={displacements[:, 1].mean():.2f}"
            )

        return coords_displaced

    def set_voxel_affine_ln(self, ln_key):
        """Set the voxel affine transformation matrix for a specific lymph node.

        Args:
            ln_key (str): The key for the lymph node.
        """
        if ln_key == self.current_ln_key:
            return

        self.theta = self.theta_ln[ln_key]

        if len(self.theta.shape) > 2:
            self.theta = self.theta[0]
        if isinstance(self.theta, torch.Tensor):
            self.theta = self.theta.detach().cpu().numpy()

        if self.invert_theta:
            self._invert_affine_matrix()

        self._array_shape = self._get_ln_shape_in_registration_space(ln_key)
        self.padding = self.padding_ln_dict[ln_key]
        self.voxel_affine_ln = self._pytorch_affine_to_voxel_affine()
        # self.voxel_affine_ln = self._pytorch_to_pixel_affine_matching_pyvips()
        self.current_ln_key = ln_key

    def _apply_rotation_90(self, coords):
        """Apply inverse 90-degree rotation to coordinates, mapping from
        rotated crop space back to original (pre-rotation) crop space.

        Args:
            coords (np.ndarray): Input coordinates in (y, x) format

        Returns:
            np.ndarray: Coordinates in pre-rotation space
        """
        if self.rotation_block is None:
            return coords

        angle = self.rotation_block["angle"]
        # Not because we apply the rotation in the opposite direction: From rotated image to unrotated image
        clockwise = not self.rotation_block["clockwise"]

        # Only handle 90-degree rotations
        if not np.isclose(angle, np.pi / 2):
            raise ValueError(f"Only 90-degree rotations are supported, got {np.degrees(angle):.2f}°")

        # bounding_box_block is always in raw (pre-rotation) slide coordinates
        height = self.bounding_box_block["y_max"] - self.bounding_box_block["y_min"]
        width = self.bounding_box_block["x_max"] - self.bounding_box_block["x_min"]

        y_coords, x_coords = coords[:, 0], coords[:, 1]

        if clockwise:
            # Clockwise 90° (inverse of CCW forward): (yr, xr) -> (xr, width - 1 - yr)
            new_y = x_coords
            new_x = width - 1 - y_coords
        else:
            # Counter-clockwise 90° (inverse of CW forward): (yr, xr) -> (height - 1 - xr, yr)
            new_y = height - 1 - x_coords
            new_x = y_coords

        coords_rotated = np.column_stack([new_y, new_x])

        if self.debug:
            print(f"🔄 DEBUG: 90° rotation - clockwise: {clockwise}")
            print(f"🔄 DEBUG: Original block shape (H, W): ({height}, {width})")
            print(f"🔄 DEBUG: Sample coord before: {coords[0] if len(coords) > 0 else 'N/A'}")
            print(f"🔄 DEBUG: Sample coord after: {coords_rotated[0] if len(coords_rotated) > 0 else 'N/A'}")

        return coords_rotated.reshape(-1, 2)

    def _apply_rotation_90_ln(self, coords, ln_shape_unrotated):
        """Apply inverse 90-degree rotation for LN-local coordinates.

        This is used in raw_he_ln mode where LN affine is learned on a rotated LN crop,
        while raw_bounding_box is defined in the unrotated raw-slide frame.

        Args:
            coords (np.ndarray): Coordinates in rotated LN space (y, x).
            ln_shape_unrotated (np.ndarray): Unrotated LN shape (H, W) in the same units as coords.

        Returns:
            np.ndarray: Coordinates in unrotated LN space (y, x).
        """
        if self.rotation_block is None or self.rotation_block["angle"] == 0:
            return coords

        angle = self.rotation_block["angle"]
        if not np.isclose(angle, np.pi / 2):
            raise ValueError(f"Only 90-degree rotations are supported, got {np.degrees(angle):.2f}°")

        # Inverse mapping from rotated -> unrotated.
        clockwise = not self.rotation_block["clockwise"]

        height = float(ln_shape_unrotated[0])
        width = float(ln_shape_unrotated[1])

        y_coords, x_coords = coords[:, 0], coords[:, 1]

        if clockwise:
            new_y = x_coords
            new_x = width - 1 - y_coords
        else:
            new_y = height - 1 - x_coords
            new_x = y_coords

        coords_rotated = np.column_stack([new_y, new_x])
        return coords_rotated.reshape(-1, 2)

    def extract_patch_from_warped_coords(self, final_coords, use_annotation=False, output_patch_shape=None):
        """Extract a patch from the warped coordinates.

        Args:
            final_coords (np.ndarray): The warped coordinates in level 0. Numpy coordinates convention (y, x).
            use_annotation (bool, optional): Whether to use annotation for extraction. Defaults to False.

        Returns:
            np.ndarray: The warped patch.
        """
        patch_shape = tuple(np.array(output_patch_shape if output_patch_shape is not None else self.patch_size).astype(int))

        coords_min = final_coords.min(axis=0)
        coords_max = final_coords.max(axis=0)

        extraction_mins = np.floor(coords_min).astype(int) - self.buffer_window
        extraction_maxs = np.ceil(coords_max).astype(int) + 1 + self.buffer_window

        # Clip to slide bounds at level 0
        slide_w, slide_h = self.slide.slide_dimensions(0, units="level")
        extraction_mins = np.maximum(extraction_mins, [0, 0])
        extraction_maxs = np.minimum(extraction_maxs, [slide_h, slide_w])

        # Convert coordinates to target level
        level_extraction_mins = (extraction_mins / self.downsample_factor).astype(int)
        level_extraction_maxs = (extraction_maxs / self.downsample_factor).astype(int)

        # Calculate size in target level coordinates
        level_size = (level_extraction_maxs[1] - level_extraction_mins[1], level_extraction_maxs[0] - level_extraction_mins[0])  # (w, h)

        if self.debug:
            print(f"🔍 DEBUG: Final coords range: {coords_min} to {coords_max}")
            print(f"🔍 DEBUG: Extraction bounds (level 0): {extraction_mins} to {extraction_maxs}")
            print(f"🔍 DEBUG: Extraction bounds (level {self.level}): {level_extraction_mins} to {level_extraction_maxs}")
            print(f"🔍 DEBUG: Size (level {self.level}): {level_size}")

            if self.level != 6:  # Avoid infinite recursion in debug plotting
                slide_np = self.slide.read_region(location=(0, 0), level=6, size=self.slide.info.level_dimensions[6])
                extraction_mins_plot = extraction_mins / self.slide.info.level_downsamples[6]
                plt.imshow(slide_np)
                plt.scatter(extraction_mins_plot[1], extraction_mins_plot[0], color="red")
                plt.show()

        # Check if extraction bounds are valid
        if (extraction_mins >= [slide_h, slide_w]).any() or (extraction_maxs <= [0, 0]).any():
            print("❌ ERROR: Extraction bounds are outside slide dimensions!")
            return None

        # Check if level size is valid
        if level_size[0] <= 0 or level_size[1] <= 0:
            print(f"❌ ERROR: Invalid level size: {level_size}")
            return None

        # Extract region from slide - location in level 0, size in target level
        region = self.slide.read_region(
            location=(extraction_mins[1], extraction_mins[0]),  # (x, y) in level 0 coordinates
            level=self.level,  # Target level
            size=level_size,  # (w, h) in target level coordinates
        )

        # Convert PIL to numpy array (H, W, C)
        region_array = np.array(region)
        if region_array.ndim == 3 and region_array.shape[2] == 4:  # RGBA
            region_array = region_array[:, :, :3]  # Keep only RGB

        # Scale coordinates to target level for interpolation
        level_coords = final_coords / self.downsample_factor
        local_coords = level_coords - level_extraction_mins

        # Use scipy interpolation for each channel
        if region_array.ndim == 3:  # Multi-channel
            patch_channels = []
            for c in range(region_array.shape[2]):
                patch_c = scipy.ndimage.map_coordinates(
                    region_array[:, :, c], [local_coords[:, 0], local_coords[:, 1]], order=1, mode="constant", cval=0, prefilter=False
                )
                patch_channels.append(patch_c.reshape(patch_shape))
            patch = np.stack(patch_channels, axis=-1)
        else:  # Grayscale
            patch_flat = scipy.ndimage.map_coordinates(
                region_array, [local_coords[:, 0], local_coords[:, 1]], order=1, mode="constant", cval=0, prefilter=False
            )
            patch = patch_flat.reshape(patch_shape)

        if self.annotation is not None and use_annotation:
            mask, fraction_dict = self.extract_annotation(final_coords, extraction_mins, extraction_maxs, output_patch_shape=patch_shape)
            return patch, mask, fraction_dict, extraction_mins, extraction_maxs

        return patch, extraction_mins, extraction_maxs

    def _coord_from_registered_ln_to_raw_slide(self, grid_ln_no_pad, ln_key, dy, dx, return_patch=False, use_annotation=False):
        # Step 5 (raw mode): Add raw-slide bbox offset -> raw slide level-0 coordinates.
        # The block affine chain (steps 6-9) is not needed because the LN affine already
        # maps into raw H&E space.

        # Undo LN-local 90° rotation (inverse of preprocessing rotation applied before
        # raw LN affine training), using LN-local shape rather than whole-block shape.
        raw_bbox = self.bounding_box_ln_dict[ln_key]
        ln_shape_unrot_level0 = np.array([raw_bbox["y_max"] - raw_bbox["y_min"], raw_bbox["x_max"] - raw_bbox["x_min"]], dtype=float)
        if self._registered_to_level0_scale != 1.0:
            ln_shape_unrot = ln_shape_unrot_level0 / self._registered_to_level0_scale
        else:
            ln_shape_unrot = ln_shape_unrot_level0

        if self.rotation_block is not None and self.rotation_block["angle"] != 0:
            if self.debug and grid_ln_no_pad.shape[0] > 0:
                print(f"🔄 DEBUG raw_ln: sample before LN inverse-rotation: {grid_ln_no_pad[0]}")
            grid_ln_no_pad = self._apply_rotation_90_ln(grid_ln_no_pad, ln_shape_unrot)
            if self.debug and grid_ln_no_pad.shape[0] > 0:
                print(f"🔄 DEBUG raw_ln: sample after LN inverse-rotation: {grid_ln_no_pad[0]}")

        # Convert LN coords from saved registration space to raw level-0 before adding
        # the raw bbox offset (which is stored in raw level-0 coordinates).
        if self._registered_to_level0_scale != 1.0:
            if self.debug and grid_ln_no_pad.shape[0] > 0:
                print(f"📐 DEBUG raw_ln: sample before level0 scaling: {grid_ln_no_pad[0]}")
            grid_ln_no_pad = grid_ln_no_pad * self._registered_to_level0_scale
            if self.debug and grid_ln_no_pad.shape[0] > 0:
                print(f"📐 DEBUG raw_ln: sample after level0 scaling: {grid_ln_no_pad[0]}")

        raw_bbox_min = np.array([raw_bbox["y_min"], raw_bbox["x_min"]])
        final_coords = grid_ln_no_pad + raw_bbox_min

        if return_patch:
            res = self.extract_patch_from_warped_coords(
                final_coords,
                use_annotation=use_annotation,
                output_patch_shape=(dy, dx),
            )
            return res

        return final_coords

    def _registered_ln_to_moving_ln(self, points, ln_key, grid_shape, apply_ln_affine=True, apply_deformable=True):
        """Steps 2.5 to 4: map points from the fixed padded LN space to the moving (unpadded) LN space.

        Args:
            points (np.ndarray): (N, 2) points (y, x) in registered LN space.
            ln_key (str): The key for the lymph node.
            grid_shape (tuple): Shape whose product is N, used to sample the deformable field.
            apply_ln_affine (bool, optional): Apply the LN affine. Defaults to True.
            apply_deformable (bool, optional): Apply the LN deformable field, if any. Defaults to True.

        Returns:
            np.ndarray: (N, 2) points (y, x) in the moving LN space.
        """
        # Set the voxel affine tranformation
        self.set_voxel_affine_ln(ln_key)

        # Step 2.5: Apply deformable displacement in fixed padded LN space (inverse of last registration step)
        # Registration pipeline: affine_block -> affine_LN -> deformable_LN
        # Inverse pipeline: inverse_deformable_LN -> inverse_affine_LN -> inverse_affine_block
        if apply_deformable and ln_key in self.deformable_models_dict:
            points = self._apply_deformable_displacement(points, ln_key, grid_shape=grid_shape)

        # Step 3: Apply LN affine transformation (Fixed padded LN -> Moving padded LN)
        if apply_ln_affine:
            points = self._transform_2d_points(points, matrix=self.voxel_affine_ln)

        # Step 4: Remove LN padding (Moving padded LN -> Moving LN)
        # TODO: verify if padding level 0 or level 2 for
        padding_ln = self.padding_ln_dict[ln_key]
        return points - np.array([padding_ln[0][0], padding_ln[1][0]])

    def map_points_from_registered_ln_to_raw_slide(self, points, ln_key, apply_ln_affine=True, apply_deformable=True):
        """Map arbitrary points from registered LN space to raw slide level-0 coordinates.

        Same chain as :meth:`extract_patch`, applied to a list of points instead of a patch grid.
        Dropping the LN deformable field and/or the LN affine gives the mapping of an earlier
        pipeline stage, e.g. to measure a landmark error after each registration step.

        Args:
            points (np.ndarray): (N, 2) points (y, x) in registered LN space (level 0 = saved pyramid level).
            ln_key (str): The key for the lymph node.
            apply_ln_affine (bool, optional): Apply the LN affine. Defaults to True.
            apply_deformable (bool, optional): Apply the LN deformable field, if any. Defaults to True.

        Returns:
            np.ndarray: (N, 2) points (y, x) in raw slide level-0 coordinates.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        points_no_pad = self._registered_ln_to_moving_ln(
            points, ln_key, grid_shape=(len(points), 1), apply_ln_affine=apply_ln_affine, apply_deformable=apply_deformable
        )
        if self.raw_he_ln:
            return self._coord_from_registered_ln_to_raw_slide(points_no_pad, ln_key, len(points), 1)
        bbox = self.bounding_box_ln_dict[ln_key]
        return self.coord_from_registered_block_to_raw_slide(points_no_pad + np.array([bbox["y_min"], bbox["x_min"]]))

    def coord_from_registered_block_to_raw_slide(self, coords):
        """Convert coordinates from registered (fixed padded) block space to raw slide coordinates.

        This applies steps 6-9 of the full pipeline:
          Step 6: Block affine transform  (fixed padded block -> moving padded block)
          Step 7: Remove block padding    (moving padded block -> moving block)
          Step 8: Undo 90° rotation if any
          Step 9: Add crop offset         (moving block -> raw slide)

        Args:
            coords (np.ndarray): Coordinates in registered block space (y, x), shape (N, 2).

        Returns:
            np.ndarray: Coordinates in raw slide space (y, x), shape (N, 2).
        """
        # Coordinates from warped H&E are expressed in the saved pyramid space.
        # Bring them back to level-0 block coordinates before applying the block inverse chain.
        if self._registered_to_level0_scale != 1.0:
            coords = coords * self._registered_to_level0_scale

        # Step 6: Block affine transform
        coords_transformed = self._transform_2d_points(coords, matrix=self.voxel_affine_block)

        # Step 7: Remove block padding
        pad_offset_block = np.array([self.padding_block[0][0], self.padding_block[1][0]])
        coords_no_pad = coords_transformed - pad_offset_block

        # Step 8: Apply 90° rotation if present
        if self.rotation_block is not None and self.rotation_block["angle"] != 0:
            coords_rotated = self._apply_rotation_90(coords_no_pad)
        else:
            coords_rotated = coords_no_pad

        # Step 9: Add crop offset
        if self.bounding_box_block is not None:
            crop_offset = np.array([self.bounding_box_block["y_min"], self.bounding_box_block["x_min"]])
            final_coords = coords_rotated + crop_offset
        else:
            final_coords = coords_rotated

        return final_coords

    def extract_annotation(self, final_coords, extraction_mins, extraction_max, output_patch_shape=None):
        # Extraction
        mask = self.annotation.create_patch_mask_from_contours(
            patch_x=extraction_mins[1],
            patch_y=extraction_mins[0],
            patch_size=(extraction_max[1] - extraction_mins[1], extraction_max[0] - extraction_mins[0]),  # (width, height)
            level=self.level,
        )

        # Interpolation - scale coordinates to target level
        level_coords = final_coords / self.downsample_factor
        level_extraction_mins = extraction_mins / self.downsample_factor
        local_coords = level_coords - level_extraction_mins

        # order=0 (nearest neighbour): the mask holds categorical labels, so blending them is meaningless.
        # With a linear interpolation a border between "Background" (0) and "Vessels" (4) yields the
        # intermediate labels 1, 2 and 3, i.e. Lymph node / Metastasis / Germinal center pixels that do not exist.
        mask = scipy.ndimage.map_coordinates(
            mask, [local_coords[:, 0], local_coords[:, 1]], order=0, mode="constant", cval=0, prefilter=False
        )
        patch_shape = tuple(np.array(output_patch_shape if output_patch_shape is not None else self.patch_size).astype(int))
        mask = mask.reshape(patch_shape)

        # Fraction of annotation categories
        fraction_dict = self.annotation.get_fraction_of_pixels_per_category(mask)

        return mask, fraction_dict

    def bbox_from_registered_block_to_raw_slide(self, bbox, slide_dimensions=None):
        """Map an axis-aligned bounding box from registered block space to raw slide coordinates.

        Args:
            bbox (dict): Bounding box with keys x_min, x_max, y_min, y_max in registered block space.
            slide_dimensions (tuple, optional): (width, height) of the raw slide at level 0 used to
                clip the result. If None, no clipping is applied.

        Returns:
            dict: Bounding box in raw slide coordinates with keys x_min, x_max, y_min, y_max.
        """
        corners = np.array(
            [
                [bbox["y_min"], bbox["x_min"]],
                [bbox["y_min"], bbox["x_max"]],
                [bbox["y_max"], bbox["x_min"]],
                [bbox["y_max"], bbox["x_max"]],
            ],
            dtype=np.float64,
        )

        final_corners = self.coord_from_registered_block_to_raw_slide(corners)

        # Always take min/max over all transformed corners to handle flips/rotations
        raw_bbox = {
            "x_min": int(np.floor(final_corners[:, 1].min())),
            "x_max": int(np.ceil(final_corners[:, 1].max())),
            "y_min": int(np.floor(final_corners[:, 0].min())),
            "y_max": int(np.ceil(final_corners[:, 0].max())),
        }

        # Sanity check
        assert raw_bbox["x_min"] <= raw_bbox["x_max"], f"Invalid bbox after transform: {raw_bbox}"
        assert raw_bbox["y_min"] <= raw_bbox["y_max"], f"Invalid bbox after transform: {raw_bbox}"

        if slide_dimensions is not None:
            w, h = slide_dimensions
            raw_bbox["x_min"] = max(raw_bbox["x_min"], 0)
            raw_bbox["x_max"] = min(raw_bbox["x_max"], w)
            raw_bbox["y_min"] = max(raw_bbox["y_min"], 0)
            raw_bbox["y_max"] = min(raw_bbox["y_max"], h)

        if self.debug:
            print(f"bbox_from_registered_block_to_raw_slide: {bbox} -> {raw_bbox}")

        return raw_bbox
