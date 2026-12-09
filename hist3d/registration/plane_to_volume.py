import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from hist3d.registration.base import BaseMultiscaleRegistration

# Add this import
from hist3d.registration.feature_matcher import FeatureMatcher  # Assuming this exists
from hist3d.registration.losses import DINOv3FeatureLoss


class PlaneCoordinateMapper:
    """Map 2D plane coordinates (y, x) to 3D volume voxel coordinates (x, y, z).

    The mapping follows the same geometry as `Rigid2DTo3DRegistration.apply_transform`:
    1) optional in-plane transform in normalized 2D coordinates,
    2) 3D plane orientation (rx, ry),
    3) z translation and global plane sampling scale.
    """

    def __init__(
        self,
        rotation_angles_rad,
        z_translation_norm,
        plane_shape_hw,
        volume_shape_dhw,
        inplane_rotation_rad=0.0,
        inplane_translation_norm=(0.0, 0.0),
        inplane_scale=1.0,
        scale_factor_grid_sampling=1.0,
        align_corners=True,
    ):
        self.rotation_angles_rad = np.array(rotation_angles_rad, dtype=np.float64).reshape(2)
        self.z_translation_norm = float(z_translation_norm)
        self.inplane_rotation_rad = float(inplane_rotation_rad)
        self.inplane_translation_norm = np.array(inplane_translation_norm, dtype=np.float64).reshape(2)
        self.inplane_scale = float(inplane_scale)
        self.scale_factor_grid_sampling = float(scale_factor_grid_sampling)
        self.align_corners = bool(align_corners)

        self.plane_shape_hw = tuple(int(v) for v in plane_shape_hw)
        self.volume_shape_dhw = tuple(int(v) for v in volume_shape_dhw)

    @staticmethod
    def _pixel_to_norm(coord, size, align_corners):
        if size <= 1:
            return np.zeros_like(coord, dtype=np.float64)
        coord = coord.astype(np.float64)
        if align_corners:
            return 2.0 * coord / (size - 1.0) - 1.0
        return (2.0 * (coord + 0.5) / size) - 1.0

    @staticmethod
    def _norm_to_index(coord, size, align_corners):
        coord = coord.astype(np.float64)
        if align_corners:
            return (coord + 1.0) * (size - 1.0) / 2.0
        return ((coord + 1.0) * size - 1.0) / 2.0

    def map_points_plane_to_volume(self, points_yx):
        """Map plane points (y, x) to volume voxel coordinates (x, y, z)."""
        points_yx = np.asarray(points_yx, dtype=np.float64)
        if points_yx.ndim != 2 or points_yx.shape[1] != 2:
            raise ValueError("points_yx must have shape (N, 2) with (y, x) coordinates.")

        h, w = self.plane_shape_hw
        d, vh, vw = self.volume_shape_dhw

        y_out = self._pixel_to_norm(points_yx[:, 0], h, self.align_corners)
        x_out = self._pixel_to_norm(points_yx[:, 1], w, self.align_corners)

        # Apply in-plane transform exactly as in apply_2d_transform (output -> input mapping).
        c = np.cos(self.inplane_rotation_rad)
        s = np.sin(self.inplane_rotation_rad)
        tx, ty = self.inplane_translation_norm
        k = self.inplane_scale

        x_plane = k * c * x_out - k * s * y_out + tx
        y_plane = k * s * x_out + k * c * y_out + ty

        rx, ry = self.rotation_angles_rad
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)

        # R = Ry @ Rx with z_plane = 0.
        x_rot = cy * x_plane + sy * sx * y_plane
        y_rot = cx * y_plane
        z_rot = -sy * x_plane + cy * sx * y_plane

        x_norm = self.scale_factor_grid_sampling * x_rot
        y_norm = self.scale_factor_grid_sampling * y_rot
        z_norm = self.scale_factor_grid_sampling * z_rot + self.z_translation_norm

        x_idx = self._norm_to_index(x_norm, vw, self.align_corners)
        y_idx = self._norm_to_index(y_norm, vh, self.align_corners)
        z_idx = self._norm_to_index(z_norm, d, self.align_corners)

        return np.stack([x_idx, y_idx, z_idx], axis=1)

    def map_patch_corners(self, top_left_yx, patch_size_hw):
        """Map 2D patch corners to 3D volume corners.

        Returns:
            dict with keys:
                - plane_corners_yx: (4, 2)
                - volume_corners_xyz: (4, 3)
        """
        top_left = np.asarray(top_left_yx, dtype=np.float64).reshape(2)
        ph, pw = int(patch_size_hw[0]), int(patch_size_hw[1])

        corners_yx = np.array(
            [
                [top_left[0], top_left[1]],
                [top_left[0], top_left[1] + pw - 1],
                [top_left[0] + ph - 1, top_left[1] + pw - 1],
                [top_left[0] + ph - 1, top_left[1]],
            ],
            dtype=np.float64,
        )
        corners_xyz = self.map_points_plane_to_volume(corners_yx)

        return {
            "plane_corners_yx": corners_yx,
            "volume_corners_xyz": corners_xyz,
        }


class Rigid2DTo3DRegistration(BaseMultiscaleRegistration):
    """
    Rigid 2D to 3D registration: registers a 2D H&E slide into a 3D volume (e.g., nanoCT).

    The 2D plane is parameterized by:
    - 3 rotation angles (Euler angles: roll, pitch, yaw)
    - 3 translation parameters (x, y, z position in the 3D volume)

    The registration optimizes these parameters to find the plane in the 3D volume that best matches the 2D H&E slide.
    """

    def __init__(
        self,
        fixed_slide,  # 2D H&E slide (target to match)
        moving_volume,  # 3D volume (nanoCT - source to sample from)
        colored_fixed_slide=None,
        lr=1e-2,
        loss_name="mi",
        loss_args={"num_bins": 23},
        optimizer_name="adam",
        add_scheduler=True,
        scheduler_patience=10,
        scheduler_factor=0.3,
        resolution_schedule=[0.25, 0.5, 0.75, 1.0],
        interpolation_mode="bilinear",
        transition_steps=0,
        step_plot_tensorboard=20,
        save_hyperparameters=True,
        num_workers=0,
        checkpoints_path=None,
        enable_validation_on_full_resolution=True,
        initial_rotation=None,  # Initial rotation angles [rx, ry, rz] in radians
        initial_inplane_rotation=None,
        initial_inplane_scale=None,
        initial_z_translation=None,  # Initial translation [tx, ty, tz] in normalized coords [-1, 1]
        initial_inplane_translation=None,
        slice_extraction_mode="trilinear",
        align_corners=True,
        padding=np.min,
        scale_factor_grid_sampling=1.0,  # Scale factor for coarse grid sampling (default: 1.0)
        optimize_inplane_rotation=True,  # Whether to optimize in-plane rotation (yaw)
        optimize_inplane_scale=False,  # Whether to optimize isotropic in-plane scale
        use_coarse_search=True,  # Enable coarse grid search
        coarse_search_inplane=True,  # Whether to include in-plane rotation in coarse search
        rotation_bounds_deg=None,  # Bounds for plane rotation [min, max] in degrees, e.g., [-20, 20]
        inplane_rotation_bounds_deg=None,  # Bounds for in-plane rotation [min, max] in degrees
        z_translation_bounds=None,  # Bounds for Z translation [min, max] in normalized coords
        inplane_translation_bounds=None,  # Bounds for in-plane translation [min, max]
        inplane_scale_bounds=(0.95, 1.05),  # Bounds for isotropic in-plane scale [min, max]
        use_soft_constraints=True,  # Use soft penalty instead of hard clamping
        constraint_penalty_weight=0.1,  # Weight for soft constraint penalty
        fixed_mask=None,
        moving_mask=None,
        max_cache_size_dataset=0,  # Augment dataset cache size for faster rigid registration but not for coarse plane finding
        align_sizes=False,
    ):
        """
        Initialize 2D to 3D rigid registration.

        Args:
            fixed_slide: 2D H&E slide (target) as numpy array or path (grayscale for registration)
            moving_volume: 3D volume (source) as numpy array or path
            colored_fixed_slide: Optional colored version of fixed_slide for visualization
            initial_rotation: Initial rotation angles [rx, ry, rz] in radians.
                             If None, starts from identity (zeros).
                             For XY plane: use [0, 0, 0]
            initial_translation: Initial translation [tx, ty, tz] in normalized coordinates [-1, 1].
                                If None, starts at volume center [0, 0, 0].
                                For XY plane at depth z: use [0, 0, z] where z ∈ [-1, 1]
            slice_extraction_mode: Method to extract 2D slice from 3D volume.

        """
        # Initialize base class with swapped fixed/moving
        # In the base class: fixed_img will be the H&E slide, moving_img will be the 3D volume
        super(Rigid2DTo3DRegistration, self).__init__(
            fixed_img=fixed_slide,  # 2D H&E slide
            moving_img=moving_volume,  # 3D volume
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            optimizer_name=optimizer_name,
            add_scheduler=add_scheduler,
            scheduler_patience=scheduler_patience,
            scheduler_factor=scheduler_factor,
            resolution_schedule=resolution_schedule,
            interpolation_mode=interpolation_mode,
            random_noise_factor_param_init=0,
            transition_steps=transition_steps,
            save_hyperparameters=False,
            step_plot_tensorboard=step_plot_tensorboard,
            batch_size=1,
            num_workers=num_workers,
            checkpoints_path=checkpoints_path,
            enable_validation_on_full_resolution=enable_validation_on_full_resolution,
            is_3d=False,
            is_2d_to_3d=True,
            align_corners=align_corners,
            padding=padding,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
        )

        if save_hyperparameters:
            self.save_hyperparameters(
                ignore=["fixed_slide", "moving_img", "moving_volume", "save_hyperparameters", "padding", "fixed_mask", "moving_mask"]
            )

        self.dataset.set_colored_fixed_img(colored_fixed_slide)
        self.dataset.set_max_cache_size(max_cache_size_dataset)
        self.dataset.apply_2d_to_3d_pad = align_sizes

        self.scale_factor_grid_sampling = scale_factor_grid_sampling
        self.slice_extraction_mode = slice_extraction_mode
        self.initial_rotation = initial_rotation
        self.initial_inplane_rotation = initial_inplane_rotation
        self.initial_inplane_scale = initial_inplane_scale
        self.initial_z_translation = initial_z_translation
        self.initial_inplane_translation = initial_inplane_translation
        self.optimize_inplane_rotation = optimize_inplane_rotation
        self.optimize_inplane_scale = optimize_inplane_scale
        self.use_coarse_search = use_coarse_search
        self.coarse_search_inplane = coarse_search_inplane

        # Store parameter bounds (convert degrees to radians for rotations)
        if rotation_bounds_deg is not None:
            self.rotation_bounds = [r * np.pi / 180 for r in rotation_bounds_deg]
        else:
            self.rotation_bounds = None

        if inplane_rotation_bounds_deg is not None:
            self.inplane_rotation_bounds = [r * np.pi / 180 for r in inplane_rotation_bounds_deg]
        else:
            self.inplane_rotation_bounds = None

        self.z_translation_bounds = z_translation_bounds
        self.inplane_translation_bounds = inplane_translation_bounds
        self.inplane_scale_bounds = inplane_scale_bounds
        self.use_soft_constraints = use_soft_constraints
        self.constraint_penalty_weight = constraint_penalty_weight

        # Initialize temporary parameters on the correct device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rotation_angles = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.float32, device=device))
        self.z_translation = torch.nn.Parameter(torch.zeros(1, 1, dtype=torch.float32, device=device))
        self.inplane_translation = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.float32, device=device))
        self.inplane_rotation = torch.nn.Parameter(torch.zeros(1, 1, dtype=torch.float32, device=device))
        self.inplane_scale = torch.nn.Parameter(torch.ones(1, 1, dtype=torch.float32, device=device))

    def configure_optimizers(self):
        """Configure optimizer for the rotation and translation parameters."""
        # Define parameters HERE, before the optimizer is created
        if self.checkpoints_path is None:
            self.define_parameters()
        else:
            self.load_checkpoints()

        params = [self.rotation_angles, self.z_translation, self.inplane_translation]
        if self.optimize_inplane_rotation:
            params.append(self.inplane_rotation)
        if self.optimize_inplane_scale:
            params.append(self.inplane_scale)
        return self.configure_optimizers_params(params=params)

    def coarse_rotation_search(
        self,
        max_angle_deg_xy=30,
        xy_steps=8,
        z_steps=5,
        z_range=0.5,
        yaw_steps=8,
        scale_factor=1.0,
        top_n=10,
        dino_loss_args={
            "model_name": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
            "resize_size": 1024,
            "num_register": 4,
            "layer": "last",
            "aggregation": "mean",
            "metric": "cosine",
            "apply_mask_he": False,
            "apply_auto_filter_ct": False,
            "auto_filter_method": "variance",
            "auto_filter_top_k": 0.3,
        },
        crop_patch_size_ct=None,
        debug=False,
        feature_match_args=None,
    ):
        """
        Perform a coarse grid search over rotations and Z translations to find a good initialization.

        This helps escape local minima by trying multiple starting points.

        Args:
            max_angle_deg_xy (float): Maximum rotation angle to search (in degrees)
            xy_steps (int): Number of steps per rotation axis
            z_steps (int): Number of Z translation positions to test
            z_range (float): Range of Z translation to search (±z_range in normalized coords)
            yaw_steps (int): Number of in-plane rotation steps
            scale_factor (float): Scale factor for coarse search
            top_n (int): Number of top results to return (default: 10)
            dino_loss_args (dict): Arguments for DINO loss computation

        Returns:
            list: Top N results, each containing:
                - 'loss': float
                - 'rotation': [rx, ry]
                - 'translation': [tx, ty, tz]
                - 'yaw': float
                - 'rotation_deg': [rx_deg, ry_deg]
                - 'yaw_deg': float
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if dino_loss_args is not None:
            if not isinstance(dino_loss_args["resize_size"], list):
                dino_loss_args["resize_size"] = [dino_loss_args["resize_size"], dino_loss_args["resize_size"]]

            dino_loss = DINOv3FeatureLoss(
                model_name=dino_loss_args["model_name"],
                resize_size_img1=dino_loss_args["resize_size"][0],
                resize_size_img2=dino_loss_args["resize_size"][1],
                num_register=dino_loss_args["num_register"],
                layer=dino_loss_args["layer"],
                aggregation=dino_loss_args["aggregation"],
                metric=dino_loss_args["metric"],
                device=device,
                auto_filter_method=dino_loss_args.get("auto_filter_method", None),
                auto_filter_top_k=dino_loss_args.get("auto_filter_top_k", None),
                apply_pca=dino_loss_args.get("apply_pca", False),
                pca_components=dino_loss_args.get("pca_components", 64),
                debug=dino_loss_args.get("debug", False),
            )
            feat_he = None
        elif feature_match_args is not None:
            device = torch.device("cpu")
            feature_matcher = FeatureMatcher(method=feature_match_args["method"], n_features=feature_match_args.get("n_features", 2000))

        # Determine which rotations to search
        if self.coarse_search_inplane:
            search_desc = "plane orientation (rx, ry) + in-plane (yaw)"
            print(
                f"\nPerforming coarse XY rotation search (±{max_angle_deg_xy}°, {xy_steps} steps per axis, {z_steps} Z positions, {yaw_steps} steps for in-plane rotation)..."
            )
            print(f"  Searching: {search_desc}")
        else:
            search_desc = "plane orientation only (rx, ry)"
            print(f"\nPerforming coarse PLANE search (±{max_angle_deg_xy}°, {xy_steps} steps per axis, {z_steps} Z positions)...")
            print(f"  Searching: {search_desc} - in-plane rotation (yaw) will be optimized later")

        # Store all results
        all_results = []

        # Generate candidate rotations
        if isinstance(max_angle_deg_xy, (list, tuple)) and len(max_angle_deg_xy) == 2:
            angles = np.linspace(max_angle_deg_xy[0], max_angle_deg_xy[1], xy_steps) * np.pi / 180
        else:
            angles = np.linspace(-max_angle_deg_xy, max_angle_deg_xy, xy_steps) * np.pi / 180

        # Generate Z translation candidates
        if isinstance(z_range, (list, tuple)) and len(z_range) == 2:
            z_translations = np.linspace(z_range[0], z_range[1], z_steps)
        else:
            z_translations = np.linspace(-z_range, z_range, z_steps)

        # Get data
        # No cache for coarse search to free memory
        previous_cache_size = self.dataset.max_cache_size
        self.dataset.set_max_cache_size(0)

        self.dataset.set_new_scale_factor(scale_factor)
        sample = self.dataset[0]
        fixed_slide = sample["fixed_img"].unsqueeze(0).to(device)
        moving_volume = sample["moving_img"].unsqueeze(0).to(device)
        fixed_mask = sample["fixed_mask"].unsqueeze(0).to(device) if "fixed_mask" in sample.keys() else None
        moving_mask = sample["moving_mask"].unsqueeze(0).to(device) if "moving_mask" in sample.keys() else None
        fixed_colored_slide = sample["colored_fixed_img"].unsqueeze(0).to(device) if "colored_fixed_img" in sample.keys() else None
        print(f"  Fixed slide shape: {fixed_slide.shape}, Moving volume shape: {moving_volume.shape}")

        if debug:
            plt.imshow(fixed_slide.detach().cpu().numpy()[0, 0], cmap="gray")
            plt.title("H&E")
            plt.show()

        # Determine search space
        total_combinations = xy_steps**2 * z_steps
        if self.coarse_search_inplane:
            total_combinations = total_combinations * yaw_steps if isinstance(yaw_steps, int) else total_combinations * len(yaw_steps)

        tested = 0
        best_loss = float("inf")

        # Test combinations with progress bar
        with tqdm(total=total_combinations, desc="Coarse search", unit="test") as pbar:
            for tz in z_translations:
                for rx in angles:
                    for ry in angles:
                        # Only search yaw if enabled, otherwise keep at 0
                        if isinstance(yaw_steps, (list, tuple)):
                            yaw_values = np.array(yaw_steps) * np.pi / 180 if self.coarse_search_inplane else [0.0]
                        else:
                            yaw_values = (
                                np.linspace(0, 360, yaw_steps, endpoint=False) * np.pi / 180 if self.coarse_search_inplane else [0.0]
                            )

                        for yaw in yaw_values:
                            # Set parameters
                            self.rotation_angles.data = torch.tensor([[rx, ry]], dtype=torch.float32, device=device)
                            self.z_translation.data = torch.tensor([[tz]], dtype=torch.float32, device=device)
                            self.inplane_rotation.data = torch.tensor([[yaw]], dtype=torch.float32, device=device)

                            # Evaluate loss
                            with torch.no_grad():
                                extracted_slice = self.apply_transform(moving_volume, fixed_slide, moving_mask=moving_mask)
                                extracted_mask = None
                                if isinstance(extracted_slice, tuple):
                                    extracted_slice, extracted_mask = extracted_slice

                                if crop_patch_size_ct is not None:
                                    s = extracted_slice.shape
                                    extracted_slice = extracted_slice[
                                        :,
                                        :,
                                        s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                                        s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                                    ]
                                    if extracted_mask is not None:
                                        extracted_mask = extracted_mask[
                                            :,
                                            :,
                                            s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                                            s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                                        ]

                                if dino_loss_args is not None:
                                    loss, feat_he, _ = dino_loss(
                                        fixed_slide if fixed_colored_slide is None else fixed_colored_slide,
                                        extracted_slice,
                                        feat1=feat_he,
                                        apply_mask2=dino_loss_args.get("apply_mask_ct", True),
                                        apply_mask1=dino_loss_args.get("apply_mask_he", False),
                                        masked_img1=fixed_mask,
                                        masked_img2=extracted_mask,
                                        threshold_mask1=dino_loss_args.get("threshold_mask", 0.25),
                                        threshold_mask2=0.75 if extracted_mask is None else dino_loss_args.get("threshold_mask", 0.25),
                                        apply_auto_filter2=dino_loss_args.get("apply_auto_filter_ct", False),
                                        apply_auto_filter1=dino_loss_args.get("apply_auto_filter_he", False),
                                    )
                                    loss = loss.item()

                                elif feature_match_args is not None:
                                    extracted_slice_np = extracted_slice[0, 0].detach().cpu().numpy()
                                    fixed_slide_np = fixed_slide[0, 0].detach().cpu().numpy()
                                    if crop_patch_size_ct is not None:
                                        s = fixed_slide_np.shape
                                        fixed_slide_np = fixed_slide_np[
                                            s[0] // 2 - crop_patch_size_ct // 2 : s[0] // 2 + crop_patch_size_ct // 2,
                                            s[1] // 2 - crop_patch_size_ct // 2 : s[1] // 2 + crop_patch_size_ct // 2,
                                        ]
                                    min_matches = feature_match_args.get("min_matches", 4)
                                    M, inliers, score = feature_matcher.match_images(
                                        (fixed_slide_np * 255).astype(np.uint8),
                                        (extracted_slice_np * 255).astype(np.uint8),
                                        min_matches=min_matches,
                                    )
                                    loss = -score
                                else:
                                    if crop_patch_size_ct is not None:
                                        s = fixed_slide.shape
                                        cropped_fixed_slide = fixed_slide[
                                            :,
                                            :,
                                            s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                                            s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                                        ]
                                        if "masked" in self.loss_name.lower():
                                            mask = extracted_slice > 0
                                            if fixed_mask is not None:
                                                cropped_fixed_mask = fixed_mask[
                                                    :,
                                                    :,
                                                    s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                                                    s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                                                ]
                                                mask = mask & (cropped_fixed_mask > 0)
                                            loss = self.loss_func(cropped_fixed_slide, extracted_slice, mask=mask).item()
                                        else:
                                            loss = self.loss_func(cropped_fixed_slide, extracted_slice).item()
                                    else:
                                        if "masked" in self.loss_name.lower():
                                            if extracted_mask is None:
                                                mask = extracted_slice > 0
                                            else:
                                                mask = extracted_mask > 0
                                            if fixed_mask is not None:
                                                mask = mask & (fixed_mask > 0)
                                            loss = self.loss_func(fixed_slide, extracted_slice, mask=mask).item()
                                        else:
                                            loss = self.loss_func(fixed_slide, extracted_slice).item()

                            tested += 1

                            # Store result
                            result = {
                                "loss": loss,
                                "rotation": [float(rx), float(ry)],
                                "z_translation": float(tz),
                                "z_absolute": float(
                                    (tz + 1) / 2 * (moving_volume.shape[2] / scale_factor - 1)
                                ),  # Convert from [-1, 1] to absolute voxel index
                                "yaw": float(yaw),
                                "rotation_deg": [float(rx * 180 / np.pi), float(ry * 180 / np.pi)],
                                "yaw_deg": float(yaw * 180 / np.pi),
                            }
                            all_results.append(result)

                            if loss < best_loss:
                                best_loss = loss
                                pbar.set_postfix({"best_loss": f"{best_loss:.4f}"})

                            pbar.update(1)

        # self.dataset.set_new_scale_factor(previous_scale_factor)
        self.dataset.set_max_cache_size(previous_cache_size)

        # Sort results by loss and get top N
        all_results.sort(key=lambda x: x["loss"])
        top_results = all_results[:top_n]

        print(f"\nCoarse search complete. Tested {tested} combinations.")
        print(f"\nTop {len(top_results)} results:")
        for i, result in enumerate(top_results, 1):
            print(
                f"  {i}. Loss: {result['loss']:.4f} | "
                f"Plane: [{result['rotation_deg'][0]:.1f}°, {result['rotation_deg'][1]:.1f}°] | "
                f"Yaw: {result['yaw_deg']:.1f}° | "
                f"Z: {result['z_translation']:.3f}"
                f" (absolute Z: {result['z_absolute']:.1f} voxels)"
            )

        # Plot top results
        self.plot_coarse_search_results(
            top_results,
            fixed_slide,
            moving_volume,
            crop_patch_size_ct,
            crop_he=crop_patch_size_ct is not None and dino_loss_args is None,
        )

        return top_results, all_results

    @staticmethod
    def apply_flip_to_tensor(tensor, flip_code):
        if flip_code in ("none", None):
            return tensor
        if flip_code in ("h", "horizontal"):
            return torch.flip(tensor, dims=[-1])
        if flip_code in ("v", "vertical"):
            return torch.flip(tensor, dims=[-2])
        if flip_code in ("hv", "vh", "both", "both_axes"):
            return torch.flip(tensor, dims=[-2, -1])
        # unknown code -> no flip
        return tensor

    def plot_coarse_search_results(self, top_results, fixed_slide, moving_volume, crop_patch_size_ct=None, crop_he=False):
        """
        Plot the H&E slide and top N results from coarse search.

        Args:
            top_results (list): List of top results from coarse search
            fixed_slide (torch.Tensor): Fixed H&E slide
            moving_volume (torch.Tensor): Moving 3D volume
            crop_patch_size_ct (int): Optional crop size for CT patches
        """
        device = fixed_slide.device
        n_results = len(top_results)

        # Create figure with H&E + top results
        # Layout: first row has H&E (and cropped H&E if applicable), then 4 columns per row for remaining
        n_cols = 4
        n_rows = (n_results + n_cols - 1) // n_cols + 1  # +1 for H&E row

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
        axes = axes.flatten() if n_results > 1 else [axes]

        # Plot full H&E slide in first position
        he_img = fixed_slide[0, 0].cpu().numpy()
        axes[0].imshow(he_img, cmap="gray")
        axes[0].set_title("Fixed H&E Slide (Full)", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        # Plot cropped H&E in second position if cropping is used
        if crop_patch_size_ct is not None and crop_he:
            s = fixed_slide.shape
            he_img_cropped = (
                fixed_slide[
                    0,
                    0,
                    s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                    s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                ]
                .cpu()
                .numpy()
            )
            axes[1].imshow(he_img_cropped, cmap="gray")
            axes[1].set_title(f"Fixed H&E (Cropped {crop_patch_size_ct}x{crop_patch_size_ct})", fontsize=10, fontweight="bold")
            axes[1].axis("off")
            # Hide remaining axes in first row
            for i in range(2, n_cols):
                axes[i].axis("off")
        else:
            # Hide extra axes in first row
            for i in range(1, n_cols):
                axes[i].axis("off")

        # Plot top results
        for idx, result in enumerate(top_results):
            ax_idx = n_cols + idx  # Start from second row

            # Set parameters
            self.rotation_angles.data = torch.tensor([result["rotation"]], dtype=torch.float32, device=device)
            self.z_translation.data = torch.tensor([result["z_translation"]], dtype=torch.float32, device=device)
            self.inplane_rotation.data = torch.tensor([[result["yaw"]]], dtype=torch.float32, device=device)

            # Extract slice
            with torch.no_grad():
                extracted_slice = self.apply_transform(moving_volume, fixed_slide)

                if "flip" in result.keys():
                    extracted_slice = self.apply_flip_to_tensor(extracted_slice, result["flip"])

                if crop_patch_size_ct is not None:
                    s = extracted_slice.shape
                    extracted_slice = extracted_slice[
                        :,
                        :,
                        s[2] // 2 - crop_patch_size_ct // 2 : s[2] // 2 + crop_patch_size_ct // 2,
                        s[3] // 2 - crop_patch_size_ct // 2 : s[3] // 2 + crop_patch_size_ct // 2,
                    ]

                slice_img = extracted_slice[0, 0].cpu().numpy()

            # Plot
            axes[ax_idx].imshow(slice_img, cmap="gray")
            title = (
                f"#{idx+1} Loss: {result['loss']:.4f}\n"
                f"Plane: [{result['rotation_deg'][0]:.1f}°, {result['rotation_deg'][1]:.1f}°]\n"
                f"Yaw: {result['yaw_deg']:.1f}° | Z: {result['z_translation']:.3f} | Z: {result['z_absolute']:.1f} voxels"
                f"\nFlip: {result.get('flip','none')}"
            )
            axes[ax_idx].set_title(title, fontsize=8)
            axes[ax_idx].axis("off")

        # Hide remaining unused axes
        for i in range(n_cols + n_results, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()

        # Save figure
        if hasattr(self, "saving_dir") and self.saving_dir is not None:
            fig_name = f"coarse_search_top_{n_results}_results"
            fig_name += f"_crop_{crop_patch_size_ct}" if crop_patch_size_ct is not None else ""
            save_path = f"{self.saving_dir}/{fig_name}.pdf"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"\nCoarse search results figure saved to {save_path}")
        else:
            plt.show()

        return fig

    def coarse_search_pipeline(self):
        top_res, _ = self.coarse_rotation_search(
            max_angle_deg_xy=[0, 0],
            xy_steps=1,
            z_steps=600,
            z_range=0.95,
            yaw_steps=[0],
            scale_factor=1,
            dino_loss_args={
                "model_name": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
                "resize_size": [1536, 512],
                "num_register": 4,
                "layer": "none",
                "aggregation": "mean",
                "metric": "l2",
                "apply_mask_he": True,
                "apply_auto_filter_ct": False,
                "auto_filter_method": "attention",
                "auto_filter_top_k": 0.3,
            },
            crop_patch_size_ct=567,
        )

        top_res_df = pd.DataFrame(top_res)
        best_z = np.median(top_res_df["z_translation"])
        print(f"Best z translation: {best_z:.4f}")

        top_res_2, _ = self.coarse_rotation_search(
            max_angle_deg_xy=[-20, 20],
            xy_steps=17,
            z_steps=1,
            z_range=[best_z, best_z],
            yaw_steps=4,
            scale_factor=1,
            dino_loss_args={
                "model_name": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
                "resize_size": 1024,
                "num_register": 4,
                "layer": "none",
                "aggregation": "none",
                "metric": "wasserstein_procrustes",
                "apply_mask_he": False,
                "apply_auto_filter_ct": False,
                "auto_filter_method": "attention",
                "auto_filter_top_k": 0.3,
            },
            crop_patch_size_ct=None,
        )

        top_res_2_df = pd.DataFrame(top_res_2)
        top_res_2_df["rx"] = top_res_2_df["rotation_deg"].apply(lambda x: x[0])
        top_res_2_df["ry"] = top_res_2_df["rotation_deg"].apply(lambda x: x[1])

        best_yaw = np.median(top_res_2_df["yaw_deg"])
        print(f"Best yaw rotation: {best_yaw:.4f}")
        best_rx = np.median(top_res_2_df["rx"])
        print(f"Best rx rotation: {best_rx:.4f}")
        best_ry = np.median(top_res_2_df["ry"])
        print(f"Best ry rotation: {best_ry:.4f}")

        return best_z, [best_rx * np.pi / 180, best_ry * np.pi / 180], best_yaw * np.pi / 180

    def define_parameters(self):
        """
        Define the transformation parameters:
        - 2 plane orientation angles (rx, ry)
        - 1 Z translation (depth in volume)
        - 2 in-plane translations (tx_plane, ty_plane) - shifts within the extracted plane
        - 1 in-plane rotation angle (yaw_plane)
        """
        batch_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Perform coarse search if enabled and no initial params provided
        if self.use_coarse_search:
            # Use standard coarse search - returns top N results
            best_z, best_rot, best_yaw = self.coarse_search_pipeline()

            # Use the best result (first in sorted list)
            self.initial_rotation = best_rot
            self.initial_z_translation = best_z
            self.initial_inplane_rotation = best_yaw

            # Store all top results for potential later use
            self.coarse_search_top_results = {"best_z": best_z, "best_rotation": best_rot, "best_yaw": best_yaw}

        # Initialize plane orientation angles (rx, ry only - no rz)
        if self.initial_rotation is not None:
            rotation_init = torch.tensor(self.initial_rotation[:2], dtype=torch.float32).unsqueeze(0)
        else:
            rotation_init = torch.zeros(batch_size, 2, dtype=torch.float32)

        self.rotation_angles = torch.nn.Parameter(rotation_init.to(device))  # Shape: (batch, 2)

        # Z translation only (depth in volume)
        if self.initial_z_translation is not None:
            z_init = torch.tensor([[self.initial_z_translation]], dtype=torch.float32)
        else:
            z_init = torch.zeros(batch_size, 1, dtype=torch.float32)

        self.z_translation = torch.nn.Parameter(z_init.to(device))  # Shape: (batch, 1)

        # In-plane translation (2D shift within the plane)
        if self.initial_inplane_translation is not None:
            inplane_translation_init = torch.tensor([[self.initial_inplane_translation]], dtype=torch.float32)
        else:
            inplane_translation_init = torch.zeros(batch_size, 2, dtype=torch.float32)

        self.inplane_translation = torch.nn.Parameter(inplane_translation_init.to(device))

        # In-plane rotation (yaw)
        if self.initial_inplane_rotation is not None:
            inplane_init = torch.tensor([[self.initial_inplane_rotation]], dtype=torch.float32)
        else:
            inplane_init = torch.zeros(batch_size, 1, dtype=torch.float32)

        self.inplane_rotation = torch.nn.Parameter(inplane_init.to(device))

        # Isotropic in-plane scale
        if self.initial_inplane_scale is not None:
            inplane_scale_init = torch.tensor([[self.initial_inplane_scale]], dtype=torch.float32)
        else:
            inplane_scale_init = torch.ones(batch_size, 1, dtype=torch.float32)

        self.inplane_scale = torch.nn.Parameter(inplane_scale_init.to(device))

    def _build_rotation_matrix(self):
        """
        Build 3D rotation matrix from plane orientation angles (rx, ry only).
        No in-plane rotation (rz) is included here.

        Returns:
            torch.Tensor: Rotation matrix of shape (batch, 3, 3)
        """
        rx, ry = self.rotation_angles[:, 0], self.rotation_angles[:, 1]

        # Compute sin and cos
        cos_x, sin_x = torch.cos(rx), torch.sin(rx)
        cos_y, sin_y = torch.cos(ry), torch.sin(ry)

        zeros = torch.zeros_like(cos_x)
        ones = torch.ones_like(cos_x)

        # Rotation around X-axis
        Rx = torch.stack(
            [
                torch.stack([ones, zeros, zeros], dim=1),
                torch.stack([zeros, cos_x, -sin_x], dim=1),
                torch.stack([zeros, sin_x, cos_x], dim=1),
            ],
            dim=1,
        )  # (batch, 3, 3)

        # Rotation around Y-axis
        Ry = torch.stack(
            [
                torch.stack([cos_y, zeros, sin_y], dim=1),
                torch.stack([zeros, ones, zeros], dim=1),
                torch.stack([-sin_y, zeros, cos_y], dim=1),
            ],
            dim=1,
        )

        # Combined rotation: R = Ry * Rx (no Rz component)
        R = torch.bmm(Ry, Rx)  # (batch, 3, 3)

        return R

    def extract_2d_slice_from_3d(self, volume_3d, grid_2d):
        """
        Extract a 2D slice from a 3D volume using the sampling grid.

        Args:
            volume_3d: 3D volume tensor of shape (batch, channels, D, H, W)
            grid_2d: Sampling grid of shape (batch, H_out, W_out, 3)
                    where the last dimension contains (x, y, z) coordinates in [-1, 1]

        Returns:
            torch.Tensor: Extracted 2D slice of shape (batch, channels, H_out, W_out)
        """
        # Use grid_sample to extract the slice with trilinear interpolation
        # Note: grid_sample expects 5D input for 3D (batch, channels, D, H, W)
        # and 5D grid (batch, D_out, H_out, W_out, 3)

        # Add a depth dimension to the grid (we're extracting a single slice)
        grid_3d = grid_2d.unsqueeze(1)  # (batch, 1, H_out, W_out, 3)

        # Extract the slice
        # For 5D input, mode='bilinear' actually performs trilinear interpolation
        slice_2d = F.grid_sample(
            volume_3d,
            grid_3d,
            mode="bilinear",  # For 5D input, this performs trilinear interpolation
            padding_mode="zeros",
            align_corners=self.align_corners,
        )

        # Remove the depth dimension
        slice_2d = slice_2d.squeeze(2)  # (batch, channels, H_out, W_out)

        return slice_2d

    def apply_transform(self, moving_img, fixed_img, moving_mask=None, height=None, width=None):
        """
        Apply transformation: Extract plane at depth Z, then apply 2D transformations.
        """
        volume_3d = moving_img
        slide_2d = fixed_img
        batch_size, channels, height, width = slide_2d.shape

        # Build rotation matrix for plane orientation
        R = self._build_rotation_matrix()  # (batch, 3, 3)

        # Create 2D grid in the plane
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=slide_2d.device), torch.linspace(-1, 1, width, device=slide_2d.device), indexing="ij"
        )

        # Create 3D coordinates for plane at z=0
        plane_coords = torch.stack([grid_x, grid_y, torch.zeros_like(grid_x)], dim=-1)

        # Reshape for batch operations
        plane_coords_flat = plane_coords.reshape(-1, 3).T
        plane_coords_batch = plane_coords_flat.unsqueeze(0).expand(batch_size, -1, -1)

        # Apply rotation
        rotated_coords = torch.bmm(R, plane_coords_batch)

        # Apply ONLY Z translation (depth selection)
        z_trans = torch.zeros(batch_size, 3, 1, device=slide_2d.device)
        z_trans[:, 2, :] = self.z_translation  # Only Z component
        translated_coords = self.scale_factor_grid_sampling * rotated_coords + z_trans

        # Reshape to grid
        grid_3d = translated_coords.permute(0, 2, 1).reshape(batch_size, height, width, 3)

        # Extract 2D slice from 3D volume
        extracted_slice = self.extract_2d_slice_from_3d(volume_3d, grid_3d)
        if moving_mask is not None:
            extracted_mask = self.extract_2d_slice_from_3d(moving_mask, grid_3d)

        # Apply 2D in-plane transformations (rotation + translation)
        if self.optimize_inplane_rotation or self.optimize_inplane_scale or torch.any(self.inplane_translation != 0):
            extracted_slice = self.apply_2d_transform(extracted_slice)
            if moving_mask is not None:
                extracted_mask = self.extract_2d_slice_from_3d(moving_mask, grid_3d)

        if moving_mask is None:
            return extracted_slice

        return extracted_slice, extracted_mask

    def apply_2d_transform(self, slice_2d):
        """
        Apply 2D transformation (rotation + translation) to the extracted slice.
        """
        batch_size, channels, height, width = slice_2d.shape

        yaw = self.inplane_rotation[:, 0]
        scale = self.inplane_scale[:, 0]
        tx = self.inplane_translation[:, 0]
        ty = self.inplane_translation[:, 1]

        # Build 2D affine matrix with rotation and translation
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)

        # [s*cos -s*sin tx]
        # [s*sin  s*cos ty]
        theta = torch.stack(
            [torch.stack([scale * cos_yaw, -scale * sin_yaw, tx], dim=1), torch.stack([scale * sin_yaw, scale * cos_yaw, ty], dim=1)],
            dim=1,
        )

        grid = F.affine_grid(theta, slice_2d.size(), align_corners=self.align_corners)
        transformed_slice = F.grid_sample(
            slice_2d, grid, mode=self.interpolation_mode, padding_mode="zeros", align_corners=self.align_corners
        )

        return transformed_slice

    def compute_soft_constraint_penalty(self):
        """
        Compute a soft penalty for parameters approaching bounds.
        Uses a smooth barrier function instead of hard clamping.

        Returns:
            torch.Tensor: Penalty term to add to the loss
        """
        penalty = 0.0
        margin = 0.1  # Start penalizing when within 10% of bounds

        # Soft constraint for plane orientation angles (rx, ry)
        if self.rotation_bounds is not None:
            lower, upper = self.rotation_bounds
            range_size = upper - lower
            margin_abs = margin * range_size

            # Penalty when approaching lower bound
            lower_violation = torch.relu(lower + margin_abs - self.rotation_angles)
            # Penalty when approaching upper bound
            upper_violation = torch.relu(self.rotation_angles - (upper - margin_abs))

            penalty += (lower_violation**2).sum() + (upper_violation**2).sum()

        # Soft constraint for in-plane rotation (yaw)
        if self.inplane_rotation_bounds is not None:
            lower, upper = self.inplane_rotation_bounds
            range_size = upper - lower
            margin_abs = margin * range_size

            lower_violation = torch.relu(lower + margin_abs - self.inplane_rotation)
            upper_violation = torch.relu(self.inplane_rotation - (upper - margin_abs))

            penalty += (lower_violation**2).sum() + (upper_violation**2).sum()

        # Soft constraint for Z translation
        if self.z_translation_bounds is not None:
            lower, upper = self.z_translation_bounds
            range_size = upper - lower
            margin_abs = margin * range_size

            lower_violation = torch.relu(lower + margin_abs - self.z_translation)
            upper_violation = torch.relu(self.z_translation - (upper - margin_abs))

            penalty += (lower_violation**2).sum() + (upper_violation**2).sum()

        # Soft constraint for in-plane translation
        if self.inplane_translation_bounds is not None:
            lower, upper = self.inplane_translation_bounds
            range_size = upper - lower
            margin_abs = margin * range_size

            lower_violation = torch.relu(lower + margin_abs - self.inplane_translation)
            upper_violation = torch.relu(self.inplane_translation - (upper - margin_abs))

            penalty += (lower_violation**2).sum() + (upper_violation**2).sum()

        # Soft constraint for in-plane scale
        if self.inplane_scale_bounds is not None:
            lower, upper = self.inplane_scale_bounds
            range_size = upper - lower
            margin_abs = margin * range_size

            lower_violation = torch.relu(lower + margin_abs - self.inplane_scale)
            upper_violation = torch.relu(self.inplane_scale - (upper - margin_abs))

            penalty += (lower_violation**2).sum() + (upper_violation**2).sum()

        return penalty

    def clamp_parameters(self):
        """
        Clamp parameters to their valid ranges.
        Only used when use_soft_constraints=False or as a safety measure.
        """
        with torch.no_grad():
            # Clamp plane orientation angles (rx, ry)
            if self.rotation_bounds is not None:
                self.rotation_angles.data.clamp_(self.rotation_bounds[0], self.rotation_bounds[1])

            # Clamp in-plane rotation (yaw)
            if self.inplane_rotation_bounds is not None:
                self.inplane_rotation.data.clamp_(self.inplane_rotation_bounds[0], self.inplane_rotation_bounds[1])

            # Clamp Z translation
            if self.z_translation_bounds is not None:
                self.z_translation.data.clamp_(self.z_translation_bounds[0], self.z_translation_bounds[1])

            # Clamp in-plane translation
            if self.inplane_translation_bounds is not None:
                self.inplane_translation.data.clamp_(self.inplane_translation_bounds[0], self.inplane_translation_bounds[1])

            # Clamp in-plane scale
            if self.inplane_scale_bounds is not None:
                self.inplane_scale.data.clamp_(self.inplane_scale_bounds[0], self.inplane_scale_bounds[1])

    def training_step(self, batch, batch_idx):
        """Training step with soft constraints or clamping."""
        # Call parent's training step to compute main loss
        loss = super().training_step(batch, batch_idx)

        # Add soft constraint penalty if enabled
        if self.use_soft_constraints:
            constraint_penalty = self.compute_soft_constraint_penalty()
            total_loss = loss + self.constraint_penalty_weight * constraint_penalty

            # Only epoch-level logging during transitions
            self.log("constraint_penalty", constraint_penalty, on_step=False, on_epoch=True)
            self.log("total_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)

            return total_loss

        return loss

    def on_before_zero_grad(self, optimizer):
        """Called after optimizer.step and before zero_grad.

        For hard constraints, clamp here so the next forward pass always starts
        from parameters that are inside bounds.
        """
        if not self.use_soft_constraints:
            self.clamp_parameters()

    def load_checkpoints(self, checkpoint_path=None):
        """Load checkpoint and restore parameters."""
        if checkpoint_path is None:
            checkpoint_path = self.checkpoints_path

        print(f"Loading checkpoints from {checkpoint_path}.")
        checkpoint = torch.load(checkpoint_path)
        state_dict = checkpoint["state_dict"]

        # Load new parameter structure
        if "rotation_angles" in state_dict:
            self.rotation_angles = torch.nn.Parameter(state_dict["rotation_angles"])

        if "z_translation" in state_dict:
            self.z_translation = torch.nn.Parameter(state_dict["z_translation"])

        if "inplane_translation" in state_dict:
            self.inplane_translation = torch.nn.Parameter(state_dict["inplane_translation"])

        if "inplane_rotation" in state_dict:
            self.inplane_rotation = torch.nn.Parameter(state_dict["inplane_rotation"])

        if "inplane_scale" in state_dict:
            self.inplane_scale = torch.nn.Parameter(state_dict["inplane_scale"])

        self.interpolation_step(1.0, reset_optimizer=False, clear_cache=False)

    def get_transformation_params(self):
        """
        Get current transformation parameters in a readable format.

        Returns:
            dict: Dictionary containing rotation angles (in degrees) and translations
        """
        with torch.no_grad():
            rotation_deg = (self.rotation_angles * 180.0 / np.pi).detach().cpu().numpy()
            z_translation = self.z_translation.detach().cpu().numpy()
            inplane_translation = self.inplane_translation.detach().cpu().numpy()
            yaw_deg = (self.inplane_rotation * 180.0 / np.pi).detach().cpu().numpy()
            inplane_scale = self.inplane_scale.detach().cpu().numpy()

        return {
            "plane_orientation_deg": rotation_deg[0],  # [rx, ry]
            "inplane_rotation_deg": yaw_deg[0, 0],  # yaw
            "z_translation_normalized": z_translation[0, 0],  # Z depth
            "inplane_translation_normalized": inplane_translation[0],  # [tx, ty]
            "inplane_scale": inplane_scale[0, 0],
            "plane_orientation_rad": self.rotation_angles[0].detach().cpu().numpy(),
            "inplane_rotation_rad": self.inplane_rotation[0, 0].detach().cpu().numpy(),
        }

    def plot_results(self, index=0, fig_saving_name="results_2d_to_3d", figsize=(20, 4)):
        """
        Plot the registration results showing the H&E slide, volume slice, and extracted slice.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with torch.no_grad():
            params = self.get_transformation_params()
            sample = self.dataset[index]
            fixed_slide = sample["fixed_img"].unsqueeze(0).to(device)  # 2D H&E slide (grayscale)
            moving_volume = sample["moving_img"].unsqueeze(0).to(device)  # 3D volume

            # Get colored version if available
            colored_slide = sample.get("colored_fixed_img", None)
            if colored_slide is not None:
                colored_slide = colored_slide.to(device)

            # Extract the slice from the 3D volume at the optimized plane
            extracted_slice = self.apply_transform(moving_volume, fixed_slide)

            # Get the Z position from z_translation (normalized coords [-1, 1])
            z_normalized = self.z_translation[0, 0].item()

            # Convert normalized Z to volume index
            depth = moving_volume.shape[2]
            z_index = int((z_normalized + 1) / 2 * (depth - 1))
            z_index = np.clip(z_index, 0, depth - 1)

            # Extract XY plane at the same Z position as the rotated plane
            xy_slice_at_z = moving_volume[0, 0, z_index, :, :].cpu().numpy()

            # Convert to numpy for plotting
            fixed_slide_np = fixed_slide.squeeze().cpu().numpy()
            extracted_slice_np = extracted_slice.squeeze().cpu().numpy()

            # Use colored version if available, otherwise use grayscale
            if colored_slide is not None:
                # Convert from (C, H, W) to (H, W, C) for plotting
                fixed_slide_display = colored_slide.cpu().numpy().transpose(1, 2, 0)
                # Clip to [0, 1]
                fixed_slide_display = fixed_slide_display.clip(0, 1)
                cmap_fixed = None
            else:
                fixed_slide_display = fixed_slide_np
                cmap_fixed = "gray"

        fig, ax = plt.subplots(1, 4, figsize=figsize, layout="constrained")

        # Plot H&E slide (colored if available)
        ax[0].imshow(fixed_slide_display, cmap=cmap_fixed)
        ax[0].set_title("Fixed H&E Slide" + (" (Colored)" if colored_slide is not None else ""))
        ax[0].axis("off")

        # Plot XY slice at the Z position of the plane
        ax[1].imshow(xy_slice_at_z, cmap="gray")
        ax[1].set_title(f"XY Plane at Z={z_normalized:.2f} (slice {z_index}/{depth-1})")
        ax[1].axis("off")

        # Plot extracted slice
        ax[2].imshow(extracted_slice_np, cmap="gray")
        ax[2].set_title("Extracted Rotated Plane")
        ax[2].axis("off")

        # Plot difference (use grayscale fixed for difference)
        ax[3].imshow(fixed_slide_np - extracted_slice_np, cmap="seismic", vmin=-0.5, vmax=0.5)
        ax[3].set_title("Difference (Fixed - Extracted)")
        ax[3].axis("off")

        # Print transformation parameters
        inplane_trans = params["inplane_translation_normalized"]
        fig.suptitle(
            f"Plane (deg): [{params['plane_orientation_deg'][0]:.1f}, {params['plane_orientation_deg'][1]:.1f}] | "
            f"Yaw: {params['inplane_rotation_deg']:.1f}° | "
            f"Scale: {params['inplane_scale']:.4f} | "
            f"Z: {params['z_translation_normalized']:.3f} | "
            f"InPlane: [{inplane_trans[0]:.3f}, {inplane_trans[1]:.3f}]",
            fontsize=10,
        )

        if fig_saving_name is not None:
            save_path = f"{self.saving_dir}/{fig_saving_name}.pdf"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        plt.tight_layout()
        return fig

    def validation_metrics(self, epoch):
        """Compute and log validation metrics."""
        params = self.get_transformation_params()
        inplane_trans = params["inplane_translation_normalized"]

        # Log transformation parameters
        self.logger.log_metrics(
            {
                "plane_rx_deg": params["plane_orientation_deg"][0],
                "plane_ry_deg": params["plane_orientation_deg"][1],
                "inplane_yaw_deg": params["inplane_rotation_deg"],
                "inplane_scale": params["inplane_scale"],
                "z_translation": params["z_translation_normalized"],
                "inplane_translation_x": inplane_trans[0],
                "inplane_translation_y": inplane_trans[1],
            },
            step=epoch,
        )
