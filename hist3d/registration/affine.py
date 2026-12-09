import numpy as np
import torch
import torch.nn.functional as F

from hist3d.registration.base import BaseMultiscaleRegistration


class AffineInstanceOptimization(BaseMultiscaleRegistration):
    def __init__(
        self,
        fixed_img,
        moving_img,
        lr=1e-2,
        loss_name="mi",
        loss_args={"num_bins": 23},
        optimizer_name="adam",
        add_scheduler=True,
        scheduler_patience=10,
        scheduler_factor=0.3,
        resolution_schedule=[0.25, 0.5, 0.75, 1.0],
        interpolation_mode=None,
        random_noise_factor_param_init=0.01,
        transition_steps=0,
        step_plot_tensorboard=20,
        save_hyperparameters=True,
        num_workers=0,
        fixed_landmarks=None,
        moving_landmarks=None,
        checkpoints_path=None,
        affine_matrix=None,
        enable_validation_on_full_resolution=True,
        is_3d=False,
        z_shear_penalty_coeff=0,
        align_corners=True,
        rigid_only=False,
        padding=np.min,
        similarity_bounds=None,
        max_anisotropy=1.3,
        max_rotation_deg=25.0,
    ):
        """Affine registration class for multiscale affine registration.

        Args:
            fixed_landmarks (pd.DataFrame, optional): Dataframe with the landmark positions ("height" and "width" columns) of the fixed image to evalute the performance of affine registrion. Defaults to None.
            moving_landmarks (pd.DataFrame, optional): Dataframe with the landmark positions ("height" and "width" columns) of the moving image to evalute the performance of affine registrion. Defaults to None.
            z_shear_penalty_coeff (float, optional): Penalty for z shear. Defaults to 0.0.
            rigid_only (bool, optional): If True, only optimize rotation and translation (no scaling or shearing). Defaults to False.
            similarity_bounds (tuple, optional): Bounds of the per-axis scale, e.g. (0.7, 1.5). When
                given, the transform is a rotation and a per-axis scale of the volume instead of a
                free matrix, so it cannot shear or collapse an axis. Defaults to None, the free matrix.
            max_anisotropy (float, optional): Largest ratio allowed between the scale factors of two
                axes, with similarity_bounds. Defaults to 1.3.
            max_rotation_deg (float, optional): Bound of the rotation, with similarity_bounds. The
                orientation comes from the initial alignment, this only refines it. Defaults to 25.0.
        """
        super(AffineInstanceOptimization, self).__init__(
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
        if save_hyperparameters:
            self.save_hyperparameters(
                ignore=[
                    "fixed_img",
                    "moving_img",
                    "save_hyperparameters",
                    "fixed_landmarks",
                    "moving_landmarks",
                    "affine_matrix",
                    "padding",
                ]
            )

        self.dataset.set_landmarks(fixed_landmarks=fixed_landmarks, moving_landmarks=moving_landmarks)

        self.affine_matrix = affine_matrix
        self.rigid_only = rigid_only
        self.similarity_bounds = similarity_bounds
        self.max_anisotropy = max_anisotropy
        self.max_rotation_rad = np.deg2rad(max_rotation_deg)
        if self.similarity_bounds is not None and not self.is_3d:
            raise NotImplementedError("similarity_bounds is only implemented for 3D registration.")

        # Store initial affine matrix for rigid mode (to apply before rigid transform)
        self.initial_affine_matrix = None
        if self.rigid_only and affine_matrix is not None:
            if len(affine_matrix.shape) == 2:
                self.initial_affine_matrix = affine_matrix.unsqueeze(0)
            else:
                self.initial_affine_matrix = affine_matrix.clone()

        if self.checkpoints_path is None:
            self.define_parameters()
        else:
            self.load_checkpoints()

        self.z_shear_penalty_coeff = z_shear_penalty_coeff

    def get_final_affine_matrix(self):
        """Get the final affine transformation matrix after optimization.

        Returns:
            torch.Tensor: The final affine transformation matrix of shape (1, 2, 3) for 2D or (1, 3, 4) for 3D.
        """
        return self._get_combined_affine_matrix()

    def _voxel_conjugation(self):
        """Diagonal matrix taking normalized grid coordinates (x, y, z) to voxels.

        `F.affine_grid` works in coordinates that span the volume whatever its shape, so on a grid
        that is far from cubic the entries of the affine matrix are not physical: a rotation there is
        not a rotation of the volume. Conjugating by this matrix moves a transform between the two,
        which is what lets the scale be bounded in the units the tissue lives in. The grid is the one
        both images are padded to, and the ratio is the same at every resolution of the schedule.
        """
        shape = np.maximum(self.dataset.fixed_img[0].shape, self.dataset.moving_img[0].shape)
        depth, height, width = shape[0], shape[1], shape[2]
        return torch.diag(torch.tensor([(width - 1) / 2.0, (height - 1) / 2.0, (depth - 1) / 2.0], dtype=torch.float32))

    def _bounded_singular_values(self, values):
        """Clamp scale factors to the absolute bounds, then to the anisotropy allowed between them."""
        values = np.clip(values, *self.similarity_bounds)
        if self.max_anisotropy is not None:
            half = np.log(self.max_anisotropy) / 2.0
            centre = np.mean(np.log(values))
            values = np.exp(np.clip(np.log(values), centre - half, centre + half))
        return values

    def define_parameters(self):
        row_nb = 3 if self.is_3d else 2
        col_nb = 4 if self.is_3d else 3

        if self.similarity_bounds is not None:
            # A rotation and a per-axis scale of the volume, and nothing else. The initial alignment
            # already found the orientation; what is left is a small correction, and the free matrix
            # answers that question by shearing the node onto whatever else the mask contains.
            guess = self.affine_matrix
            if guess is None:
                guess = torch.eye(row_nb, col_nb).unsqueeze(0)
            if guess.dim() == 2:
                guess = guess.unsqueeze(0)
            # The initial guesser runs on the GPU and hands its matrix back on it, while the
            # decomposition below goes through numpy. Buffers and parameters are moved to the device
            # with the module, so building them on the CPU is what keeps the two in step.
            guess = guess.detach().float().cpu()

            conjugation = self._voxel_conjugation()
            linear = (conjugation @ guess[0, :, :3] @ torch.linalg.inv(conjugation)).numpy()
            # A reflection in the guess is kept: it lives in the sign of det(left) * det(right), which the
            # stretch below carries unchanged. No motion of the tissue mirrors it, but an acquisition can
            # (seen in our data), and the initial alignment only returns one when it fits clearly better.
            left, singular, right = np.linalg.svd(linear)
            if np.linalg.det(left) * np.linalg.det(right) < 0:
                print("Keeping the mirror of the initial alignment.")
            bounded = self._bounded_singular_values(np.abs(singular))
            print(
                "Affine bounded to a rotation and a scale: initial scale {} -> {}, anisotropy {:.2f} -> {:.2f}.".format(
                    np.round(np.abs(singular), 3),
                    np.round(bounded, 3),
                    np.abs(singular).max() / np.abs(singular).min(),
                    bounded.max() / bounded.min(),
                )
            )
            # The stretch keeps the axes the initial alignment measured it on; only its size is bounded.
            self.register_buffer("conjugation", conjugation, persistent=False)
            self.register_buffer("stretch_left", torch.as_tensor(left, dtype=torch.float32), persistent=False)
            self.register_buffer("stretch_right", torch.as_tensor(right, dtype=torch.float32), persistent=False)
            self.log_scale = torch.nn.Parameter(torch.log(torch.as_tensor(bounded, dtype=torch.float32)))
            self.rotation_angles = torch.nn.Parameter(torch.zeros(3))
            self.translation = torch.nn.Parameter(guess[0, :, 3].clone())
            if self.random_noise_factor_param_init > 0:
                self.rotation_angles.data += self.random_noise_factor_param_init * torch.randn(3)
            return

        if self.rigid_only:
            # For rigid transformation, we parameterize with rotation angles and translation
            # Initialize from scratch (identity rigid transform)
            if self.is_3d:
                # 3 rotation angles (around x, y, z axes) + 3 translation values
                self.rotation_angles = torch.nn.Parameter(torch.zeros(self.batch_size, 3))
                self.translation = torch.nn.Parameter(torch.zeros(self.batch_size, 3))
                if self.random_noise_factor_param_init > 0:
                    self.rotation_angles.data += self.random_noise_factor_param_init * torch.randn(self.batch_size, 3)
                    self.translation.data += self.random_noise_factor_param_init * torch.randn(self.batch_size, 3)
            else:
                # 1 rotation angle + 2 translation values
                self.rotation_angles = torch.nn.Parameter(torch.zeros(self.batch_size, 1))
                self.translation = torch.nn.Parameter(torch.zeros(self.batch_size, 2))
                if self.random_noise_factor_param_init > 0:
                    self.rotation_angles.data += self.random_noise_factor_param_init * torch.randn(self.batch_size, 1)
                    self.translation.data += self.random_noise_factor_param_init * torch.randn(self.batch_size, 2)

            if self.initial_affine_matrix is not None:
                print("Rigid registration will start from initial affine transformation:")
                print("Initial affine matrix will be applied first, then rigid transform will be optimized on top.")
        else:
            # Original affine matrix parameterization
            if self.affine_matrix is None:
                self.affine_matrix = torch.eye(row_nb, col_nb).unsqueeze(0).repeat(self.batch_size, 1, 1)
                if self.random_noise_factor_param_init > 0:
                    self.affine_matrix += self.random_noise_factor_param_init * torch.randn(self.batch_size, row_nb, col_nb)
            else:
                if len(self.affine_matrix.shape) == 2:
                    self.affine_matrix = self.affine_matrix.unsqueeze(0).repeat(self.batch_size, 1, 1)
            self.affine_matrix = torch.nn.Parameter(self.affine_matrix)

    def _build_rigid_affine_matrix(self):
        """Build affine matrix from rotation angles and translation for rigid transformation."""
        if self.is_3d:
            # 3D rotation using Euler angles (ZYX convention)
            rx, ry, rz = self.rotation_angles[:, 0], self.rotation_angles[:, 1], self.rotation_angles[:, 2]

            # Rotation matrices
            cos_x, sin_x = torch.cos(rx), torch.sin(rx)
            cos_y, sin_y = torch.cos(ry), torch.sin(ry)
            cos_z, sin_z = torch.cos(rz), torch.sin(rz)

            # Build rotation matrix for each sample in batch
            zeros = torch.zeros_like(cos_x)
            ones = torch.ones_like(cos_x)

            # Rx
            Rx = torch.stack(
                [
                    torch.stack([ones, zeros, zeros], dim=1),
                    torch.stack([zeros, cos_x, -sin_x], dim=1),
                    torch.stack([zeros, sin_x, cos_x], dim=1),
                ],
                dim=1,
            )  # (batch, 3, 3)

            # Ry
            Ry = torch.stack(
                [
                    torch.stack([cos_y, zeros, sin_y], dim=1),
                    torch.stack([zeros, ones, zeros], dim=1),
                    torch.stack([-sin_y, zeros, cos_y], dim=1),
                ],
                dim=1,
            )

            # Rz
            Rz = torch.stack(
                [
                    torch.stack([cos_z, -sin_z, zeros], dim=1),
                    torch.stack([sin_z, cos_z, zeros], dim=1),
                    torch.stack([zeros, zeros, ones], dim=1),
                ],
                dim=1,
            )

            # Combined rotation: R = Rz * Ry * Rx
            R = torch.bmm(Rz, torch.bmm(Ry, Rx))  # (batch, 3, 3)

            # Build affine matrix [R | t]
            rigid_matrix = torch.cat([R, self.translation.unsqueeze(2)], dim=2)  # (batch, 3, 4)
        else:
            # 2D rotation
            theta = self.rotation_angles[:, 0]
            cos_theta = torch.cos(theta)
            sin_theta = torch.sin(theta)

            # Build 2D rotation matrix
            R = torch.stack(
                [torch.stack([cos_theta, -sin_theta], dim=1), torch.stack([sin_theta, cos_theta], dim=1)], dim=1
            )  # (batch, 2, 2)

            # Build affine matrix [R | t]
            rigid_matrix = torch.cat([R, self.translation.unsqueeze(2)], dim=2)  # (batch, 2, 3)

        return rigid_matrix

    def _clamp_similarity(self):
        """Hold the rotation and the scale inside their bounds, in place, after each step."""
        with torch.no_grad():
            self.rotation_angles.clamp_(-self.max_rotation_rad, self.max_rotation_rad)
            self.log_scale.clamp_(np.log(self.similarity_bounds[0]), np.log(self.similarity_bounds[1]))
            if self.max_anisotropy is not None:
                half = np.log(self.max_anisotropy) / 2.0
                centre = self.log_scale.mean()
                self.log_scale.clamp_(centre - half, centre + half)

    def _build_similarity_affine_matrix(self):
        """Rotation and bounded per-axis scale of the volume, expressed in normalized coordinates.

        Built as R U diag(s) V^T, so the singular values of the transform are exactly s: bounding s
        bounds the physical scale factors, and equal factors mean no shear at all.
        """
        self._clamp_similarity()
        angles = self.rotation_angles
        cos_x, sin_x = torch.cos(angles[0]), torch.sin(angles[0])
        cos_y, sin_y = torch.cos(angles[1]), torch.sin(angles[1])
        cos_z, sin_z = torch.cos(angles[2]), torch.sin(angles[2])
        one, zero = torch.ones_like(cos_x), torch.zeros_like(cos_x)
        rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cos_x, -sin_x]), torch.stack([zero, sin_x, cos_x])])
        ry = torch.stack([torch.stack([cos_y, zero, sin_y]), torch.stack([zero, one, zero]), torch.stack([-sin_y, zero, cos_y])])
        rz = torch.stack([torch.stack([cos_z, -sin_z, zero]), torch.stack([sin_z, cos_z, zero]), torch.stack([zero, zero, one])])
        rotation = rz @ ry @ rx

        stretch = self.stretch_left @ torch.diag(torch.exp(self.log_scale)) @ self.stretch_right
        conjugation = self.conjugation
        linear = torch.linalg.inv(conjugation) @ (rotation @ stretch) @ conjugation
        return torch.cat([linear, self.translation[:, None]], dim=1).unsqueeze(0)

    def _get_combined_affine_matrix(self):
        """Get the combined affine matrix (initial affine + rigid transform for rigid_only mode)."""
        if self.similarity_bounds is not None:
            return self._build_similarity_affine_matrix()

        if self.rigid_only:
            rigid_matrix = self._build_rigid_affine_matrix()

            if self.initial_affine_matrix is not None:
                # Combine: first apply initial_affine, then rigid transform
                # For affine matrices: combined = rigid @ initial
                # We need to convert to homogeneous form for proper composition

                initial = self.initial_affine_matrix.to(rigid_matrix.device)

                if self.is_3d:
                    # Convert 3x4 to 4x4 homogeneous
                    initial_homo = torch.cat(
                        [initial, torch.tensor([[[0, 0, 0, 1]]]).to(initial.device).expand(initial.shape[0], -1, -1)], dim=1
                    )

                    rigid_homo = torch.cat(
                        [rigid_matrix, torch.tensor([[[0, 0, 0, 1]]]).to(rigid_matrix.device).expand(rigid_matrix.shape[0], -1, -1)], dim=1
                    )

                    # Compose transformations
                    combined_homo = torch.bmm(rigid_homo, initial_homo)

                    # Convert back to 3x4
                    combined_matrix = combined_homo[:, :3, :]
                else:
                    # Convert 2x3 to 3x3 homogeneous
                    initial_homo = torch.cat(
                        [initial, torch.tensor([[[0, 0, 1]]]).to(initial.device).expand(initial.shape[0], -1, -1)], dim=1
                    )

                    rigid_homo = torch.cat(
                        [rigid_matrix, torch.tensor([[[0, 0, 1]]]).to(rigid_matrix.device).expand(rigid_matrix.shape[0], -1, -1)], dim=1
                    )

                    # Compose transformations
                    combined_homo = torch.bmm(rigid_homo, initial_homo)

                    # Convert back to 2x3
                    combined_matrix = combined_homo[:, :2, :]

                return combined_matrix
            else:
                return rigid_matrix
        else:
            return self.affine_matrix

    def load_checkpoints(self):
        print("Loading checkpoints from {}.".format(self.checkpoints_path))
        checkpoint = torch.load(self.checkpoints_path)
        state_dict = checkpoint["state_dict"]

        if self.similarity_bounds is not None:
            for name in ("rotation_angles", "log_scale", "translation"):
                if name in state_dict:
                    setattr(self, name, torch.nn.Parameter(state_dict[name], requires_grad=False))
        elif self.rigid_only:
            # Load rotation angles and translation for rigid mode
            if "rotation_angles" in state_dict:
                self.rotation_angles = torch.nn.Parameter(state_dict["rotation_angles"], requires_grad=False)
            if "translation" in state_dict:
                self.translation = torch.nn.Parameter(state_dict["translation"], requires_grad=False)

            # Load initial affine matrix (should be in state_dict based on on_save_checkpoint)
            if "initial_affine_matrix" in state_dict:
                self.initial_affine_matrix = state_dict["initial_affine_matrix"]
        else:
            self.affine_matrix = torch.nn.Parameter(state_dict["affine_matrix"], requires_grad=False)

        self.interpolation_step(1.0, reset_optimizer=False, clear_cache=False)

    def on_save_checkpoint(self, checkpoint):
        """Called when saving a checkpoint - add combined matrix."""
        super().on_save_checkpoint(checkpoint)

        if self.similarity_bounds is not None:
            with torch.no_grad():
                # The combined matrix under the "affine_matrix" key, so every reader downstream
                # (the transform extractors, the deformable stage) is unaffected by the change.
                checkpoint["state_dict"]["affine_matrix"] = self._get_combined_affine_matrix().detach().cpu()
                for name in ("rotation_angles", "log_scale", "translation"):
                    checkpoint["state_dict"][name] = getattr(self, name).detach().cpu()
            return

        if self.rigid_only:
            with torch.no_grad():
                combined_matrix = self._get_combined_affine_matrix()
                # Save combined matrix as "affine_matrix" in state_dict for consistency
                checkpoint["state_dict"]["affine_matrix"] = combined_matrix.detach().cpu()

                # Save rotation and translation to state_dict for proper loading
                checkpoint["state_dict"]["rotation_angles"] = self.rotation_angles.detach().cpu()
                checkpoint["state_dict"]["translation"] = self.translation.detach().cpu()

                # Save initial affine matrix in checkpoint (not state_dict) for reference
                if self.initial_affine_matrix is not None:
                    checkpoint["state_dict"]["initial_affine_matrix"] = self.initial_affine_matrix.detach().cpu()

    def configure_optimizers(self):
        if self.similarity_bounds is not None:
            params = [self.rotation_angles, self.log_scale, self.translation]
        elif self.rigid_only:
            params = [self.rotation_angles, self.translation]
        else:
            params = [self.affine_matrix]
        return self.configure_optimizers_params(params=params)

    def apply_transform(self, moving_img, fixed_img=None):
        # Generate a sampling grid for the affine transform
        affine_matrix = self._get_combined_affine_matrix()
        grid = F.affine_grid(affine_matrix, moving_img.size(), align_corners=self.align_corners)
        return F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros")

    def apply_transform_to_landmarks(self, landmarks, affine_matrix=None):
        if affine_matrix is None:
            affine_matrix = self._get_combined_affine_matrix()

        # Convert landmarks to tensor with homogeneous coordinates
        ones = torch.ones((landmarks.shape[0], 1))
        landmarks_homogeneous = torch.cat([landmarks, ones], dim=1)  # Shape: (N, 3)
        landmarks_homogeneous = landmarks_homogeneous.to(affine_matrix.device)

        # Apply the affine transformation
        # If affine_matrix is [1, 2, 3], we need just the [2, 3] part
        if len(affine_matrix.shape) == 3:
            affine_matrix = affine_matrix[0]  # Remove batch dimension if present

        transformed_landmarks = torch.matmul(affine_matrix, landmarks_homogeneous.T).T  # Shape: (N, 2)
        return transformed_landmarks

    def validation_metrics(self, epoch):
        if self.dataset.fixed_landmarks is not None and self.dataset.moving_landmarks is not None:
            self.eval()
            with torch.no_grad():
                # Adapt Landmark metric on full resolution for now --> / scale_factor
                sample = self.dataset[0]
                fixed_landmarks = sample["fixed_landmarks"]
                moving_landmarks = sample["moving_landmarks"]
                warped_landmarks = self.apply_transform_to_landmarks(moving_landmarks) / self.dataset.current_scale_factor
                fixed_landmarks = fixed_landmarks.to(warped_landmarks.device) / self.dataset.current_scale_factor
                landmarks_mse = F.mse_loss(warped_landmarks, fixed_landmarks)
                landmarks_mae = F.l1_loss(warped_landmarks, fixed_landmarks)
                mean_euclidian_distance = torch.mean(torch.sqrt(torch.sum((fixed_landmarks - warped_landmarks) ** 2, dim=1)))
            self.logger.log_metrics({"landmarks_mse": landmarks_mse}, step=epoch)
            self.logger.log_metrics({"landmarks_mae": landmarks_mae}, step=epoch)
            self.logger.log_metrics({"landmarks_mean_euclidian_distance": mean_euclidian_distance}, step=epoch)
            return landmarks_mse.item(), landmarks_mae.item(), mean_euclidian_distance

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        if self.is_3d and self.z_shear_penalty_coeff > 0:
            # Extract the shear components from the affine matrix (assuming 3D)
            affine_matrix = self._get_combined_affine_matrix()
            x_to_z_shear = affine_matrix[0, 2, 0]  # Bottom row, first column
            y_to_z_shear = affine_matrix[0, 2, 1]  # Bottom row, second column

            # Penalize large shear values
            shear_penalty = self.z_shear_penalty_coeff * (x_to_z_shear**2 + y_to_z_shear**2)

            # Add to loss
            loss = loss + shear_penalty

            # Log the components
            self.log("shear_penalty", shear_penalty, on_step=True)
            self.log("total_loss", loss, on_step=True)
        return loss
