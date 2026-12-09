import sys

import cv2

sys.path.append("../../")


import numpy as np
import torch
import torch.nn.functional as F


class DaskTransformExtractor:
    def __init__(
        self,
        dask_array,
        theta,
        patch_size,
        full_size_z=False,
        bounding_box=None,
        padding=None,
        axis_transposition=None,
        buffer_window=4,
        invert_theta=False,
        is_3d=True,
        align_corners=True,
        array_shape=None,
        deformable_model=None,
        debug=False,
    ):
        """Extract warped patches from a Dask array using an affine transformation
        and an optional deformable B-spline registration (DeformableSplineInstanceOptimization).

        The deformable registration is assumed to have been performed **after** the affine
        registration. During extraction, composition matches the PyTorch registration grid:
        A(x) + d(x), where A is the affine mapping and d is the sampled deformable field.

        Args:
            dask_array (dask.array): The input Dask array to extract patches from.
            theta (np.ndarray or torch.Tensor): The affine transformation matrix with pytorch convention (normalized, XYZ order, ...).
            patch_size (tuple): The size of the patches to extract.
            full_size_z (bool, optional): Whether to use the full size in the z-dimension. Defaults to False.
            bounding_box (dict, optional): A dictionary with keys "z_min", "z_max", "y_min", "y_max", "x_min", "x_max" to crop the Dask array before extraction. Defaults to None.
            padding (tuple, optional): Padding applied to the Dask array during registration. Be careful it should be adapted to the dask array resolution. Defaults to None.
            axis_transposition (list or np.ndarray): Axis order if the dask array was transposed before doing registration. Defaults to None.
            buffer_window (int, optional): Buffer pixels to take around the patch to get a proper context for edges interpolation. Defaults to 10.
            invert_theta (bool, optional): Whether to invert the affine transformation matrix. Defaults to False.
            is_3d (bool, optional): Whether the input is 3D. Defaults to True.
            align_corners (bool, optional): Whether to align corners during extraction. Defaults to True.
            array_shape (tuple, optional): The shape of the input array. For classes that inherit from this class without having dask data. Defaults to None.
            debug (bool, optional): Whether to enable debug mode. Defaults to False.
            deformable_model (DeformableSplineInstanceOptimization or str, optional): A
                DeformableSplineInstanceOptimization model instance or a path to a checkpoint.
                The model provides a B-spline deformable displacement field sampled in fixed-grid
                coordinates and added to affine-mapped coordinates to match registration-time
                composition. Defaults to None.
        """
        self.dask_array = dask_array
        self._array_shape = array_shape if dask_array is None else None
        self.patch_size = patch_size
        self.full_size_z = full_size_z
        self.bounding_box = bounding_box
        self.padding = padding
        self.axis_transposition = axis_transposition
        self.buffer_window = buffer_window
        self.is_3d = is_3d
        self.align_corners = align_corners
        self.debug = debug

        if self.bounding_box is not None or self.axis_transposition is not None:
            self._array_shape = self.get_array_shape()

        self.theta = theta
        if len(self.theta.shape) > 2:
            self.theta = self.theta[0]
        if isinstance(self.theta, torch.Tensor):
            self.theta = self.theta.detach().cpu().numpy()
        if invert_theta:
            self._invert_affine_matrix()

        self.voxel_affine = self._pytorch_affine_to_voxel_affine(swap_axes=self.is_3d)

        # Deformable spline model
        self.deformable_model = deformable_model
        self._dense_field_cache = None

    def get_array_shape(self):
        """If cropping and/or transposing before registration, then we need to adapt the array shape accordingly for the affine conversion."""
        if self.bounding_box is not None:
            array_shape = (
                self.bounding_box["z_max"] - self.bounding_box["z_min"],
                self.bounding_box["y_max"] - self.bounding_box["y_min"],
                self.bounding_box["x_max"] - self.bounding_box["x_min"],
            )
        else:
            array_shape = self.dask_array.shape
        if self.axis_transposition is not None:
            array_shape = np.array(array_shape)[list(self.axis_transposition)]
        return array_shape

    @property
    def array_shape_to_adapt_affine_matrix(self):
        arr_shape = self._array_shape if self._array_shape is not None else self.dask_array.shape
        if len(arr_shape) == 4:
            arr_shape = arr_shape[1:]  # Remove channel dimension
        if self.padding is None:
            return np.array(arr_shape)
        if self.is_3d:
            pad_total = np.array(
                [self.padding[0][0] + self.padding[0][1], self.padding[1][0] + self.padding[1][1], self.padding[2][0] + self.padding[2][1]]
            )
        else:
            pad_total = np.array([self.padding[0][0] + self.padding[0][1], self.padding[1][0] + self.padding[1][1]])
        return arr_shape + pad_total

    def _invert_affine_matrix(self):
        """Invert the affine transformation matrix."""
        if self.is_3d:
            # Convert (3, 4) to (4, 4) homogeneous matrix
            theta_h = np.eye(4)
            theta_h[:3, :4] = self.theta
            # Invert the homogeneous matrix
            try:
                theta_h_inv = np.linalg.inv(theta_h)
                # Extract back to (3, 4) format
                theta_inv = theta_h_inv[:3, :4]

            except np.linalg.LinAlgError:
                print("⚠️  WARNING: Matrix is singular, using pseudo-inverse")
                theta_h_inv = np.linalg.pinv(theta_h)
                theta_inv = theta_h_inv[:3, :4]

        else:
            # Convert (2, 3) to (3, 3) homogeneous matrix
            theta_h = np.eye(3)
            theta_h[:2, :3] = self.theta

            # Invert the homogeneous matrix
            try:
                theta_h_inv = np.linalg.inv(theta_h)
                # Extract back to (2, 3) format
                theta_inv = theta_h_inv[:2, :3]

            except np.linalg.LinAlgError:
                print("⚠️  WARNING: Matrix is singular, using pseudo-inverse")
                theta_h_inv = np.linalg.pinv(theta_h)
                theta_inv = theta_h_inv[:2, :3]

        self.theta = theta_inv

    def _reorder_affine_axes(self, from_order="XYZ", to_order="ZYX"):
        """Reorder the affine transformation matrix axes.

        Args:
            from_order (str, optional): The original order of the axes. Defaults to "XYZ".
            to_order (str, optional): The desired order of the axes. Defaults to "ZYX".

        Returns:
            np.ndarray: The reordered affine transformation matrix.
        """
        assert from_order == "XYZ" and to_order == "ZYX"
        if self.is_3d:
            permute = [2, 1, 0]  # XYZ → ZYX
            # For affine matrices, we need to reorder both:
            # - Rows (output dimensions): which coordinate gets computed
            # - First 3 columns (input dimensions): which input coordinates are used
            # The translation column (last column) stays in the same position
            affine_swapped = self.theta[np.ix_(permute, permute + [3])]
            if self.debug:
                print(f"🔍 DEBUG: Reordered affine matrix:\n{affine_swapped} \nvs affine matrix:\n{self.theta}")
            return affine_swapped
        else:
            # XY → YX
            affine_swapped = np.zeros_like(self.theta)
            # Swap rows and columns for coordinate transformation
            affine_swapped[0, 0] = self.theta[1, 1]  # d: Y_out from Y_in
            affine_swapped[0, 1] = self.theta[1, 0]  # c: Y_out from X_in
            affine_swapped[0, 2] = self.theta[1, 2]  # ty: Y translation
            affine_swapped[1, 0] = self.theta[0, 1]  # b: X_out from Y_in
            affine_swapped[1, 1] = self.theta[0, 0]  # a: X_out from X_in
            affine_swapped[1, 2] = self.theta[0, 2]  # tx: X translation
            if self.debug:
                print(f"🔍 DEBUG: Reordered affine matrix:\n{affine_swapped} \nvs affine matrix:\n{self.theta}")
            return affine_swapped

    def _pytorch_affine_to_voxel_affine(self, swap_axes=False):
        """
        Converts a PyTorch normalized affine matrix to a voxel-space affine matrix.

        Returns:
            np.ndarray: (4, 4) or (3, 3) affine matrix in voxel coordinates.
        """
        theta = self.theta.copy()

        if swap_axes:
            theta = self._reorder_affine_axes(from_order="XYZ", to_order="ZYX")

        if self.debug:
            print(f"🔍 DEBUG: Input theta shape: {theta.shape}")
            print(f"🔍 DEBUG: Input theta:\n{theta}")

        if self.is_3d:
            assert theta.shape == (3, 4), "Expected shape (3, 4) for 3D affine"
            D_in, H_in, W_in = self.array_shape_to_adapt_affine_matrix
            D_out, H_out, W_out = self.array_shape_to_adapt_affine_matrix
        else:
            assert theta.shape == (2, 3), "Expected shape (2, 3) for 2D affine"
            H_in, W_in = self.array_shape_to_adapt_affine_matrix
            H_out, W_out = self.array_shape_to_adapt_affine_matrix

        def scale_and_translate(shape, align_corners):
            if align_corners:
                scale = [(s - 1) / 2 for s in shape]
            else:
                scale = [s / 2 for s in shape]
            return scale

        if self.is_3d:
            scale_in = scale_and_translate([D_in, H_in, W_in], self.align_corners)
            scale_out = scale_and_translate([D_out, H_out, W_out], self.align_corners)

            T_in = np.eye(4)
            T_in[0, 0] = scale_in[0]
            T_in[1, 1] = scale_in[1]
            T_in[2, 2] = scale_in[2]
            T_in[0, 3] = scale_in[0]
            T_in[1, 3] = scale_in[1]
            T_in[2, 3] = scale_in[2]

            T_out = np.eye(4)
            T_out[0, 0] = 1 / scale_out[0]
            T_out[1, 1] = 1 / scale_out[1]
            T_out[2, 2] = 1 / scale_out[2]
            T_out[0, 3] = -1
            T_out[1, 3] = -1
            T_out[2, 3] = -1

            theta_h = np.eye(4)
            theta_h[:3, :4] = theta
            voxel_affine = T_in @ theta_h @ T_out

        else:
            scale_in = scale_and_translate([H_in, W_in], self.align_corners)
            scale_out = scale_and_translate([H_out, W_out], self.align_corners)

            T_in = np.eye(3)
            T_in[0, 0] = scale_in[1]
            T_in[1, 1] = scale_in[0]
            T_in[0, 2] = scale_in[1]
            T_in[1, 2] = scale_in[0]

            T_out = np.eye(3)
            T_out[0, 0] = 1 / scale_out[1]
            T_out[1, 1] = 1 / scale_out[0]
            T_out[0, 2] = -1
            T_out[1, 2] = -1

            theta_h = np.eye(3)
            theta_h[:2, :3] = theta
            voxel_affine = T_in @ theta_h @ T_out

        if self.debug:
            print(f"🔍 DEBUG: Voxel affine:\n{voxel_affine}")

        return voxel_affine

    def _transform_2d_points(self, points, matrix=None):
        """Affine transform 2D points using OpenCV's cv2.transform function.

        Args:
            points (np.ndarray): The 2D points to transform. Convention (y, x).
            matrix (np.ndarray, optional): The transformation matrix. Defaults to None.

        Returns:
            np.ndarray: The transformed 2D points.
        """
        if matrix is None:
            matrix = self.voxel_affine
        points_xy = points[:, [1, 0]]  # Swap from YX to XY
        # Apply transformation using OpenCV
        transformed_xy = cv2.transform(np.float32(points_xy).reshape(1, -1, 2), matrix[:2, :3])
        return transformed_xy.reshape(-1, 2)[:, [1, 0]]  # XY back to YX

    def _get_control_points(self):
        """Get the B-spline control points (cp_grid) and padded shape.

        Returns:
            tuple: (cp_grid_torch, padded_shape) where cp_grid_torch is on CPU
                   with shape (1, *cp_spatial, C) for 3D or (1, *cp_spatial, C) for 2D.
                   Returns None if no deformable model.
        """
        if self._dense_field_cache is not None:
            return self._dense_field_cache

        model = self.deformable_model
        if model is None:
            return None

        # Load from checkpoint path if string
        if isinstance(model, str):
            state_dict = torch.load(model, map_location="cpu")["state_dict"]
            cp_grid = state_dict["cp_grid"]  # (B, *cp_spatial, C)
        elif hasattr(model, "cp_grid"):
            cp_grid = model.cp_grid.data
        else:
            raise ValueError(f"Unsupported deformable model type: {type(model)}")

        # Compute padded shape (the shape on which deformable registration was performed)
        padded_shape = tuple(int(s) for s in self.array_shape_to_adapt_affine_matrix)

        # Store on CPU to save GPU memory
        if isinstance(cp_grid, torch.Tensor):
            cp_grid = cp_grid.detach().cpu()

        self._dense_field_cache = (cp_grid, padded_shape)
        if self.debug:
            print(f"🔧 DEBUG: Cached control points shape={list(cp_grid.shape)}, " f"padded_shape={padded_shape}")

        return cp_grid, padded_shape

    def _apply_deformable_displacement(self, coords):
        """Apply deformable displacement by sparse sampling control points.

        This method avoids creating a dense field by sampling the B-spline control points
        only at the coordinates we need. This scales with #coordinates (~few million) rather
        than full volume size (~600+ GB).

        Args:
            coords (np.ndarray): Coordinates in padded space, shape (N, 3) for 3D (z, y, x)
                or (N, 2) for 2D (y, x).

        Returns:
            np.ndarray: Displaced coordinates in padded space, same shape as input.
        """
        result = self._get_control_points()
        if result is None:
            return coords

        cp_grid, padded_shape = result

        if self.is_3d:
            displacements = self._sample_displacement_3d_sparse(coords, cp_grid, padded_shape)
        else:
            displacements = self._sample_displacement_2d_sparse(coords, cp_grid, padded_shape)

        coords_displaced = coords.astype(np.float64).copy()
        coords_displaced += displacements

        if self.debug:
            print(
                f"🔧 DEBUG: Deformable displacement (sparse):\n"
                f"   Displacement range: dz=[{displacements[:, 0].min():.2f}, {displacements[:, 0].max():.2f}], "
                f"dy=[{displacements[:, 1].min():.2f}, {displacements[:, 1].max():.2f}], "
                f"dx=[{displacements[:, 2].min():.2f}, {displacements[:, 2].max():.2f}]\n"
                f"   Coord shift: mean_dz={displacements[:, 0].mean():.2f}, mean_dy={displacements[:, 1].mean():.2f}, mean_dx={displacements[:, 2].mean():.2f}"
            )
        return coords_displaced

    def _sample_displacement_3d_sparse(self, coords, cp_grid, padded_shape):
        """Sample 3D displacement at sparse coordinates using control points.

        Args:
            coords (np.ndarray): Shape (N, 3) in padded space (z, y, x)
            cp_grid (torch.Tensor): Control points, shape (1, *cp_spatial, 3)
            padded_shape (tuple): (D, H, W) shape of padded volume

        Returns:
            np.ndarray: Pixel displacements, shape (N, 3) in (z, y, x) order
        """
        D, H, W = padded_shape

        # coords should be reshaped back to patch structure (dz, dy, dx)
        # The patch size is self.patch_size
        dz, dy, dx = self.patch_size

        # Convert to torch tensors and reshape to (dz, dy, dx, 3)
        coords_torch = torch.from_numpy(coords).float().reshape(dz, dy, dx, 3)

        # Convert padded coordinates to normalized cp_grid coordinates [-1, 1]
        # PyTorch convention: grid in [-1, 1] where -1 is first pixel, +1 is last pixel
        if self.align_corners:
            norm_z = 2.0 * coords_torch[..., 0] / (D - 1) - 1.0 if D > 1 else torch.zeros_like(coords_torch[..., 0])
            norm_y = 2.0 * coords_torch[..., 1] / (H - 1) - 1.0 if H > 1 else torch.zeros_like(coords_torch[..., 1])
            norm_x = 2.0 * coords_torch[..., 2] / (W - 1) - 1.0 if W > 1 else torch.zeros_like(coords_torch[..., 2])
        else:
            norm_z = 2.0 * coords_torch[..., 0] / D - 1.0
            norm_y = 2.0 * coords_torch[..., 1] / H - 1.0
            norm_x = 2.0 * coords_torch[..., 2] / W - 1.0

        # Prepare grid for PyTorch grid_sample: (1, D, H, W, 3) with order (x, y, z)
        # grid_sample expects the last dimension in (x, y, z) order
        grid_sample_coords = torch.stack([norm_x, norm_y, norm_z], dim=-1).unsqueeze(0)  # (1, dz, dy, dx, 3)
        grid_sample_coords = grid_sample_coords.float()

        # Reshape cp_grid for grid_sample: (1, C, D, H, W) where C=3
        n_spatial = len(padded_shape)
        perm_fwd = [0, n_spatial + 1] + list(range(1, n_spatial + 1))  # [0, 3, 1, 2] for 3D
        cp_permuted = cp_grid.permute(*perm_fwd).float()  # (1, 3, *cp_spatial)

        # Sample displacements at query coordinates using grid_sample
        with torch.no_grad():
            sampled_disp = F.grid_sample(
                cp_permuted, grid_sample_coords, mode="bilinear", padding_mode="zeros", align_corners=self.align_corners
            )  # (1, 3, dz, dy, dx)
            # Reshape to (N, 3) in (x, y, z) order
            sampled_disp = sampled_disp.squeeze(0).permute(1, 2, 3, 0).reshape(-1, 3).cpu().numpy()  # (N, 3) in (x, y, z) order

        # sampled_disp is in PyTorch (x, y, z) normalized displacement [-1, 1]
        # Convert to pixel displacement and reorder to (z, y, x)
        if self.align_corners:
            pixel_disp_x = sampled_disp[:, 0] * (W - 1) / 2.0
            pixel_disp_y = sampled_disp[:, 1] * (H - 1) / 2.0
            pixel_disp_z = sampled_disp[:, 2] * (D - 1) / 2.0
        else:
            pixel_disp_x = sampled_disp[:, 0] * W / 2.0
            pixel_disp_y = sampled_disp[:, 1] * H / 2.0
            pixel_disp_z = sampled_disp[:, 2] * D / 2.0

        # Reorder from (x, y, z) to (z, y, x) for numpy convention
        return np.stack([pixel_disp_z, pixel_disp_y, pixel_disp_x], axis=1)

    def _sample_displacement_2d_sparse(self, coords, cp_grid, padded_shape):
        """Sample 2D displacement at sparse coordinates using control points.

        Args:
            coords (np.ndarray): Shape (N, 2) in padded space (y, x)
            cp_grid (torch.Tensor): Control points, shape (1, *cp_spatial, 2)
            padded_shape (tuple): (H, W) shape of padded volume

        Returns:
            np.ndarray: Pixel displacements, shape (N, 2) in (y, x) order
        """
        H, W = padded_shape

        # coords should be reshaped back to patch structure (dy, dx)
        # The patch size is self.patch_size
        dy, dx = self.patch_size

        # Convert to torch tensors and reshape to (dy, dx, 2)
        coords_torch = torch.from_numpy(coords).float().reshape(dy, dx, 2)

        # Convert padded coordinates to normalized cp_grid coordinates [-1, 1]
        if self.align_corners:
            norm_y = 2.0 * coords_torch[..., 0] / (H - 1) - 1.0 if H > 1 else torch.zeros_like(coords_torch[..., 0])
            norm_x = 2.0 * coords_torch[..., 1] / (W - 1) - 1.0 if W > 1 else torch.zeros_like(coords_torch[..., 1])
        else:
            norm_y = 2.0 * coords_torch[..., 0] / H - 1.0
            norm_x = 2.0 * coords_torch[..., 1] / W - 1.0

        # Prepare grid for PyTorch grid_sample: (1, H, W, 2) with order (x, y)
        grid_sample_coords = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)  # (1, dy, dx, 2)
        grid_sample_coords = grid_sample_coords.float()

        # Reshape cp_grid for grid_sample: (1, C, H, W) where C=2
        perm_fwd = [0, 2, 1]  # [0, 2, 1] for 2D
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

        # Reorder from (x, y) to (y, x) for numpy convention
        return np.stack([pixel_disp_y, pixel_disp_x], axis=1)
