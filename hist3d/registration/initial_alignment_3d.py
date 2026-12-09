import itertools
import os

import numpy as np
import pytorch_lightning as pl
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage

from hist3d.registration.base import BaseMultiscaleRegistration
from hist3d.registration.callback import StopTrainingOnIncreasingLoss


class InitialAlign3D(BaseMultiscaleRegistration):
    MAX_ROTATION_RAD = 20.0 * np.pi / 180.0  # ±20 degrees
    MIN_SCALE = 0.8
    MAX_SCALE = 1.2

    def __init__(
        self,
        fixed_img: sitk.Image,
        moving_img: sitk.Image,
        max_points: int = 200_000,
        rng_seed: int = 1234,
        lr: float = 0.025,
        loss_name: str = None,
        loss_args: dict = None,
        resolution_schedule: list = [(0, 0.2)],
        step_test_signs: int = 10,
        step_plot_tensorboard: int = 10,
        num_epochs_before_early_stopping: int = 20,
        num_workers: int = 0,
        padding=np.min,
        keep_translation: bool = False,
        enable_rotation: bool = True,
        enable_scale: bool = True,
        use_mask: bool = True,
        fixed_signs: tuple = None,
        fixed_perm_xyz: list = None,
        checkpoints_path: str = None,
    ):
        """
        Coarse 3D prealignment from moving -> fixed. Works like InitialAlign2D but for 3D axis permutation + sign flips.

        on_train_start:
            - Computes PCA permutation on foreground point clouds
            - Permutes the moving image
            - Reinitializes dataset with permuted moving so padding is recomputed correctly

        Training loop (like InitialAlign2D):
            - Optimizes tx, ty, tz (translation only)
            - Every step_test_signs epochs: tests all 8 sign combos with current translation,
            picks best MI loss, updates sign state

        The signs are integrated into the affine matrix as a diagonal of ±1 and the permutation is applied as a preprocessing step to the
        moving image, as then we can minimize the padding for aligning the moving and fixed images for downstream registration steps. See
        hist3d.image.image_3d initial_guesser_registration_instance_optimization function for more details.
        Be careful the affine matrix in the state_dict is the one applied on the permuted moving image, not the original moving image.

        Args:
            fixed_img (sitk.Image): Fixed image to register to
            moving_img (sitk.Image): Moving image to be registered
            max_points (int, optional): Maximum number of foreground points to sample. Defaults to 200_000.
            rng_seed (int, optional): Random number generator seed. Defaults to 1234.
            lr (float, optional): Learning rate. Defaults to 0.025.
            loss_name (str, optional): Loss name. Defaults to "mi".
            loss_args (_type_, optional): Loss arguments. Defaults to {"num_bins": 50}.
            resolution_schedule (list, optional): Resolution schedule. Defaults to [(0, 0.2)].
            step_test_signs (int, optional): Number of epochs between sign tests. Defaults to 10.
            step_plot_tensorboard (int, optional): Number of epochs between tensorboard plots. Defaults to 5.
            num_epochs_before_early_stopping (int, optional): Number of epochs before early stopping. Defaults to 20.
            num_workers (int, optional): Number of workers for data loading. Defaults to 0.
            padding (_type_, optional): Padding function for image boundaries. Defaults to np.min.
            keep_translation (bool, optional): Whether to keep translation in the final transform. Defaults to False.
            enable_rotation (bool, optional): Whether to optimize rotation (±20°). Defaults to True.
            enable_scale (bool, optional): Whether to optimize uniform scale (0.8–1.2). Defaults to True.
            use_mask (bool, optional): If True, binarize fixed and moving images (foreground > 0)
                for coarse alignment on shape masks instead of raw intensities. Defaults to True.
            fixed_signs (tuple, optional): If provided, a tuple (sx, sy, sz) of ±1.0 values.
                Signs will be fixed (no sign search loop). Defaults to None (sign search enabled).
            fixed_perm_xyz (list, optional): If provided, skip PCA permutation computation and
                use this permutation directly. Defaults to None (PCA permutation computed).
            checkpoints_path (str, optional): Path to checkpoints file. Defaults to None.
        """
        self.fixed_signs = fixed_signs
        self.fixed_perm_xyz = fixed_perm_xyz

        self.fixed_sitk = fixed_img
        self.moving_sitk = moving_img
        self.use_mask = use_mask
        fixed_img.SetOrigin((0, 0, 0))
        moving_img.SetOrigin((0, 0, 0))

        # Default loss: Dice for binary masks, MI for intensity
        if loss_name is None:
            loss_name = "dice" if use_mask else "mi"
        if loss_args is None:
            loss_args = {} if use_mask else {"num_bins": 50}

        fixed_arr = sitk.GetArrayFromImage(fixed_img).astype(np.float32)
        moving_arr = sitk.GetArrayFromImage(moving_img).astype(np.float32)

        if self.use_mask:
            fixed_arr = (fixed_arr > 0).astype(np.float32)
            moving_arr = (moving_arr > 0).astype(np.float32)

        super().__init__(
            fixed_img=fixed_arr,
            moving_img=moving_arr,
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            resolution_schedule=resolution_schedule,
            save_hyperparameters=False,
            is_3d=True,
            interpolation_mode="trilinear",
            align_corners=True,
            padding=padding,
            enable_validation_on_full_resolution=False,
            add_scheduler=False,
            step_plot_tensorboard=step_plot_tensorboard,
            num_workers=num_workers,
        )

        self.max_points = int(max_points)
        self.rng = np.random.default_rng(rng_seed)
        self.step_test_signs = step_test_signs
        self.keep_translation = keep_translation
        self.enable_rotation = enable_rotation
        self.enable_scale = enable_scale
        self.stop_training_on_increasing_loss = StopTrainingOnIncreasingLoss(patience=np.inf)
        self.num_epochs_before_early_stopping = num_epochs_before_early_stopping

        # An affine assembled elsewhere, in the normalized coordinates the grid sampler works in.
        # set_affine_matrix hands it back untouched, for a transform whose rotation is physical and so
        # cannot be written as a rotation of the normalized frame when the grid is not a cube.
        self.fixed_affine_matrix = None

        # State: set by on_train_start after PCA permutation
        self.best_perm_xyz = fixed_perm_xyz if fixed_perm_xyz is not None else [0, 1, 2]
        self.scale_guess = 1.0
        self.moving_sitk_permuted = moving_img  # will be updated in on_train_start

        # Sign state
        self._init_sign_state()

        self.checkpoints_path = checkpoints_path

        if self.checkpoints_path is None:
            self.define_parameters()
        else:
            self.load_checkpoints()

    def _init_sign_state(self):
        """Initialize sign state tensors (x, y, z) on the appropriate device."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.fixed_signs is not None:
            self.sign_x = torch.tensor(self.fixed_signs[0], device=device)
            self.sign_y = torch.tensor(self.fixed_signs[1], device=device)
            self.sign_z = torch.tensor(self.fixed_signs[2], device=device)
        else:
            self.sign_x = torch.tensor(1.0, device=device)
            self.sign_y = torch.tensor(1.0, device=device)
            self.sign_z = torch.tensor(1.0, device=device)

    def define_parameters(self):
        """Initialize translation, rotation, and scale parameters as learnable nn.Parameters."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tx = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)
        self.ty = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)
        self.tz = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)
        self.rx = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=self.enable_rotation)
        self.ry = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=self.enable_rotation)
        self.rz = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=self.enable_rotation)
        # log_scale: exp(0) = 1.0 (identity scale)
        self.log_scale = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=self.enable_scale)

    def configure_optimizers(self):
        params = [self.tx, self.ty, self.tz]
        if self.enable_rotation:
            params += [self.rx, self.ry, self.rz]
        if self.enable_scale:
            params += [self.log_scale]
        return self.configure_optimizers_params(params=params)

    def _clamp_scale(self):
        """Clamp log_scale so that exp(log_scale) stays in [MIN_SCALE, MAX_SCALE]."""
        with torch.no_grad():
            self.log_scale.clamp_(np.log(self.MIN_SCALE), np.log(self.MAX_SCALE))

    def _clamp_rotation(self):
        """Clamp rotation parameters to ±MAX_ROTATION_RAD in-place."""
        with torch.no_grad():
            self.rx.clamp_(-self.MAX_ROTATION_RAD, self.MAX_ROTATION_RAD)
            self.ry.clamp_(-self.MAX_ROTATION_RAD, self.MAX_ROTATION_RAD)
            self.rz.clamp_(-self.MAX_ROTATION_RAD, self.MAX_ROTATION_RAD)

    @staticmethod
    def _euler_to_rotation_matrix(rx, ry, rz):
        """Build a 3x3 rotation matrix from Euler angles (XYZ convention).

        Args:
            rx, ry, rz: Rotation angles in radians (torch scalars).

        Returns:
            torch.Tensor: 3x3 rotation matrix.
        """
        cos_x, sin_x = torch.cos(rx), torch.sin(rx)
        cos_y, sin_y = torch.cos(ry), torch.sin(ry)
        cos_z, sin_z = torch.cos(rz), torch.sin(rz)

        # Rx
        Rx = torch.stack(
            [
                torch.stack([torch.ones_like(rx), torch.zeros_like(rx), torch.zeros_like(rx)]),
                torch.stack([torch.zeros_like(rx), cos_x, -sin_x]),
                torch.stack([torch.zeros_like(rx), sin_x, cos_x]),
            ]
        )
        # Ry
        Ry = torch.stack(
            [
                torch.stack([cos_y, torch.zeros_like(ry), sin_y]),
                torch.stack([torch.zeros_like(ry), torch.ones_like(ry), torch.zeros_like(ry)]),
                torch.stack([-sin_y, torch.zeros_like(ry), cos_y]),
            ]
        )
        # Rz
        Rz = torch.stack(
            [
                torch.stack([cos_z, -sin_z, torch.zeros_like(rz)]),
                torch.stack([sin_z, cos_z, torch.zeros_like(rz)]),
                torch.stack([torch.zeros_like(rz), torch.zeros_like(rz), torch.ones_like(rz)]),
            ]
        )

        return Rz @ Ry @ Rx

    def set_affine_matrix(self):
        """Build the (1, 3, 4) affine matrix from current scale, signs, rotations, and translations."""
        if self.fixed_affine_matrix is not None:
            self.affine_matrix = self.fixed_affine_matrix
            return

        device = self.tx.device

        # Clamp rotations and scale
        self._clamp_rotation()
        self._clamp_scale()

        # Scale, uniform when log_scale is a scalar, one factor per axis when it holds three
        scale = torch.exp(self.log_scale).reshape(-1)
        if scale.numel() == 1:
            scale = scale.expand(3)

        # Sign flip diagonal
        S = torch.diag(torch.stack([self.sign_x, self.sign_y, self.sign_z]).to(device))

        # Rotation matrix from Euler angles
        R = self._euler_to_rotation_matrix(self.rx, self.ry, self.rz)

        # Combined: rotation @ sign_flip @ scale. The scale sits in the moving frame, which for a
        # uniform scale is the same matrix as scaling the whole product.
        M = (R @ S) @ torch.diag(scale)

        # Build (1, 3, 4) affine
        self.affine_matrix = torch.zeros(1, 3, 4, device=device)
        self.affine_matrix[0, :3, :3] = M
        self.affine_matrix[0, 0, 3] = self.tx
        self.affine_matrix[0, 1, 3] = self.ty
        self.affine_matrix[0, 2, 3] = self.tz

    def apply_transform(self, moving_img, fixed_img=None):
        """Apply the current sign+translation affine transform to the moving image.

        Args:
            moving_img (torch.Tensor): Moving image tensor of shape (B, 1, D, H, W).

        Returns:
            torch.Tensor: Warped image tensor of the same shape.
        """
        self.set_affine_matrix()
        grid = F.affine_grid(self.affine_matrix, moving_img.size(), align_corners=self.align_corners)
        return F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros")

    @staticmethod
    def _mask_from_seg(img):
        """Create a binary foreground mask from a segmented SimpleITK image (foreground > 0).

        Args:
            img (sitk.Image): Input segmented image.

        Returns:
            sitk.Image: Binary mask (sitkUInt8), 1 for foreground, 0 for background.
        """
        mask = sitk.BinaryThreshold(img, lowerThreshold=1, upperThreshold=255, insideValue=1, outsideValue=0)
        return sitk.Cast(mask, sitk.sitkUInt8)

    @staticmethod
    def _sample_foreground_points(mask, img, max_points, rng):
        """Sample foreground voxel positions as physical-space points.

        Args:
            mask (sitk.Image): Binary foreground mask.
            img (sitk.Image): Reference image for index-to-physical transform.
            max_points (int): Maximum number of points to sample.
            rng (np.random.Generator): Random number generator for subsampling.

        Returns:
            np.ndarray: Array of physical-space points, shape (N, 3).
        """
        arr = sitk.GetArrayFromImage(mask)
        idxs = np.argwhere(arr > 0)
        if idxs.size == 0:
            return np.empty((0, 3), dtype=float)
        if idxs.shape[0] > max_points:
            idxs = idxs[rng.choice(idxs.shape[0], size=max_points, replace=False)]
        pts = [img.TransformIndexToPhysicalPoint((int(x), int(y), int(z))) for z, y, x in idxs]
        return np.array(pts, dtype=float)

    @staticmethod
    def _pca_frame(points):
        """Compute PCA frame (principal directions, singular values, mean) of a point cloud.

        Args:
            points (np.ndarray): Point cloud of shape (N, 3).

        Returns:
            tuple:
                - np.ndarray: Principal direction matrix U, shape (3, 3), columns are axes.
                - np.ndarray: Singular values (descending), shape (3,).
                - np.ndarray: Mean point, shape (3,).
        """
        if points.shape[0] < 3:
            return np.eye(3), np.ones(3), np.zeros(3)
        mu = points.mean(axis=0)
        _, s, Vt = np.linalg.svd(points - mu, full_matrices=False)
        return Vt.T, s, mu

    @staticmethod
    def _permute_sitk_image(img, perm_xyz):
        """Permute the xyz axes of a SimpleITK image.

        Args:
            img (sitk.Image): Input 3D image.
            perm_xyz (list[int]): Permutation order for xyz axes, e.g. [0, 2, 1].

        Returns:
            sitk.Image: Permuted image with identity origin and direction.
        """
        f = sitk.PermuteAxesImageFilter()
        f.SetOrder([int(i) for i in perm_xyz])  # must be plain Python int, not numpy int
        out = f.Execute(img)
        out.SetOrigin((0.0, 0.0, 0.0))
        out.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
        return out

    def _compute_pca_permutation(self, fixed_mask, moving_mask):
        """Derive the axis permutation that best aligns the moving PCA frame to the fixed PCA frame.
        Also estimates the scale ratio from PCA singular values.

        Args:
            fixed_mask (sitk.Image): Binary mask of the fixed image.
            moving_mask (sitk.Image): Binary mask of the moving image.

        Returns:
            tuple:
                - list[int]: Permutation perm_xyz such that moving axis perm_xyz[i] maps to fixed axis i.
                - np.ndarray: Singular values of the fixed point cloud.
                - np.ndarray: Singular values of the moving point cloud.
        """
        pts_f = self._sample_foreground_points(fixed_mask, self.fixed_sitk, self.max_points, self.rng)
        pts_m = self._sample_foreground_points(moving_mask, self.moving_sitk, self.max_points, self.rng)
        Uf, sf, _ = self._pca_frame(pts_f)
        Um, sm, _ = self._pca_frame(pts_m)

        if sm.sum() > 1e-6 and sf.sum() > 1e-6:
            self.scale_guess = float(np.clip((sf**2).mean() ** 0.5 / ((sm**2).mean() ** 0.5), 0.5, 2.0))
            print(f"Scale guess from PCA: {self.scale_guess:.3f}")

        fixed_pca_to_xyz = np.argmax(np.abs(Uf), axis=0)
        moving_pca_to_xyz = np.argmax(np.abs(Um), axis=0)
        print(f"Fixed PCA dominant axes: {fixed_pca_to_xyz}")
        print(f"Moving PCA dominant axes: {moving_pca_to_xyz}")

        perm_xyz = [0, 1, 2]
        for k in range(3):
            perm_xyz[int(fixed_pca_to_xyz[k])] = int(moving_pca_to_xyz[k])
        print(f"Derived permutation: {perm_xyz}")
        return perm_xyz, sf, sm

    def find_initial_signs(self):
        """Test all 8 axis-flip combinations and keep the one with the lowest loss."""
        print("Finding best sign combo...")
        device = self.device
        batch = self.move_batch_to_device(next(iter(self.train_dataloader())), device)
        fixed_img = batch["fixed_img"]
        moving_img = batch["moving_img"]

        # Precompute rotation matrix and scale
        self._clamp_rotation()
        self._clamp_scale()
        R = self._euler_to_rotation_matrix(self.rx, self.ry, self.rz)
        scale = torch.exp(self.log_scale)

        best_loss = float("inf")
        best_signs = (1.0, 1.0, 1.0)

        for sx, sy, sz in itertools.product([1.0, -1.0], repeat=3):
            with torch.no_grad():
                S = torch.diag(torch.tensor([sx, sy, sz], device=device))
                M = scale * (R @ S)
                affine = torch.zeros(1, 3, 4, device=device)
                affine[0, :3, :3] = M
                affine[0, 0, 3] = self.tx
                affine[0, 1, 3] = self.ty
                affine[0, 2, 3] = self.tz
                grid = F.affine_grid(affine, moving_img.size(), align_corners=self.align_corners)
                warped = F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros")
                loss = self.loss_func(fixed_img, warped)
                print(f"Signs ({sx:+.0f},{sy:+.0f},{sz:+.0f}), loss {loss.item():.4f}")
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best_signs = (sx, sy, sz)

        print(f"Best signs: {best_signs}, loss {best_loss:.4f}")
        self.sign_x = torch.tensor(best_signs[0], device=device)
        self.sign_y = torch.tensor(best_signs[1], device=device)
        self.sign_z = torch.tensor(best_signs[2], device=device)

    def on_train_start(self):
        super().on_train_start()

        if self.fixed_perm_xyz is not None:
            # Use the provided permutation directly, skip PCA
            self.best_perm_xyz = self.fixed_perm_xyz
            print(f"Using fixed permutation: {self.best_perm_xyz}")
        else:
            # 1) Compute PCA permutation
            fixed_mask = self._mask_from_seg(self.fixed_sitk)
            moving_mask = self._mask_from_seg(self.moving_sitk)
            self.best_perm_xyz, self.sf, self.sm = self._compute_pca_permutation(fixed_mask, moving_mask)

        # 2) Permute the moving image
        self.moving_sitk_permuted = self._permute_sitk_image(self.moving_sitk, self.best_perm_xyz)
        moving_arr_permuted = self._get_moving_array_permuted()

        # 3) Reinitialize dataset with permuted moving — padding recomputed automatically
        self.dataset.moving_img = [moving_arr_permuted]
        self.dataset.set_new_scale_factor(self.dataset.current_scale_factor)
        print("Dataset reinitialized with permuted moving image.")

    def on_train_epoch_end(self):
        self.log("tx", self.tx.item())
        self.log("ty", self.ty.item())
        self.log("tz", self.tz.item())
        self.log("sign_x", self.sign_x.item())
        self.log("sign_y", self.sign_y.item())
        self.log("sign_z", self.sign_z.item())
        if self.enable_rotation:
            self.log("rx_deg", self.rx.item() * 180.0 / np.pi)
            self.log("ry_deg", self.ry.item() * 180.0 / np.pi)
            self.log("rz_deg", self.rz.item() * 180.0 / np.pi)
        if self.enable_scale:
            self.log("scale", torch.exp(self.log_scale).item())

        # Only run sign search if signs are not fixed
        if self.fixed_signs is None:
            if self.current_epoch % self.step_test_signs == 0 and self.current_epoch > 0:
                self.find_initial_signs()

        if self.current_epoch == self.num_epochs_before_early_stopping:
            print("Enabling early stopping on increasing loss with patience of {} epochs".format(int(self.step_test_signs / 2)))
            self.stop_training_on_increasing_loss = StopTrainingOnIncreasingLoss(patience=int(self.step_test_signs / 2))

        if self.current_epoch > self.step_test_signs:
            self.stop_training_on_increasing_loss.on_train_epoch_end(self.trainer, self)

        super().on_train_epoch_end()

    def on_train_end(self):
        super().on_train_end()

        best_signs_xyz = (self.sign_x.item(), self.sign_y.item(), self.sign_z.item())

        if not self.keep_translation:
            self.affine_matrix[0, :, -1] = 0

        save_path = os.path.join(self.trainer.log_dir, "final_parameters.pth")
        torch.save(
            {
                "state_dict": {
                    "affine_matrix": self.affine_matrix,
                    "perm_xyz": self.best_perm_xyz,
                    "signs_xyz": best_signs_xyz,
                    "scale": self.scale_guess,
                    "tx": self.tx.item(),
                    "ty": self.ty.item(),
                    "tz": self.tz.item(),
                    "rx": self.rx.item(),
                    "ry": self.ry.item(),
                    "rz": self.rz.item(),
                    "log_scale": self.log_scale.item(),
                    "uniform_scale": torch.exp(self.log_scale).item(),
                }
            },
            save_path,
        )
        print(f"Parameters saved to {save_path}")

    def _get_moving_array_permuted(self):
        """Get the permuted moving image array, optionally binarized."""
        arr = sitk.GetArrayFromImage(self.moving_sitk_permuted).astype(np.float32)
        if self.use_mask:
            arr = (arr > 0).astype(np.float32)
        return arr

    def load_checkpoints(self):
        """Load parameters from a saved checkpoint file."""
        print(f"Loading checkpoints from {self.checkpoints_path}")
        state_dict = torch.load(self.checkpoints_path)["state_dict"]
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Translation parameters (frozen for inference)
        self.tx = torch.nn.Parameter(torch.tensor(state_dict["tx"], device=device), requires_grad=False)
        self.ty = torch.nn.Parameter(torch.tensor(state_dict["ty"], device=device), requires_grad=False)
        self.tz = torch.nn.Parameter(torch.tensor(state_dict["tz"], device=device), requires_grad=False)

        # Rotation parameters (frozen for inference)
        self.rx = torch.nn.Parameter(torch.tensor(state_dict.get("rx", 0.0), device=device), requires_grad=False)
        self.ry = torch.nn.Parameter(torch.tensor(state_dict.get("ry", 0.0), device=device), requires_grad=False)
        self.rz = torch.nn.Parameter(torch.tensor(state_dict.get("rz", 0.0), device=device), requires_grad=False)

        # Scale parameter (frozen for inference)
        self.log_scale = torch.nn.Parameter(torch.tensor(state_dict.get("log_scale", 0.0), device=device), requires_grad=False)

        # Sign state
        signs_xyz = state_dict["signs_xyz"]
        self.sign_x = torch.tensor(signs_xyz[0], device=device)
        self.sign_y = torch.tensor(signs_xyz[1], device=device)
        self.sign_z = torch.tensor(signs_xyz[2], device=device)

        # Permutation and scale
        self.best_perm_xyz = state_dict["perm_xyz"]
        self.scale_guess = float(state_dict["scale"])

        # Affine matrix
        self.affine_matrix = state_dict["affine_matrix"]

        # Permute the moving sitk image to match saved permutation
        self.moving_sitk_permuted = self._permute_sitk_image(self.moving_sitk, self.best_perm_xyz)
        moving_arr_permuted = self._get_moving_array_permuted()
        self.dataset.moving_img = [moving_arr_permuted]
        self.dataset.set_new_scale_factor(self.dataset.current_scale_factor)

        print(
            f"Loaded: perm={self.best_perm_xyz}, signs={signs_xyz}, scale_guess={self.scale_guess:.3f}, "
            f"uniform_scale={torch.exp(self.log_scale).item():.4f}, "
            f"tx={self.tx.item():.4f}, ty={self.ty.item():.4f}, tz={self.tz.item():.4f}, "
            f"rx={self.rx.item() * 180 / np.pi:.2f}°, ry={self.ry.item() * 180 / np.pi:.2f}°, rz={self.rz.item() * 180 / np.pi:.2f}°"
        )


class RobustInitialAlign3D:
    """Robust 3D initial alignment that tests all 8 sign combinations independently.

    For each sign combo, runs an independent InitialAlign3D optimization for
    `selection_epochs` epochs, picks the best by loss, then optionally refines
    the winner for `refinement_epochs` more epochs.
    """

    def __init__(
        self,
        fixed_img: sitk.Image,
        moving_img: sitk.Image,
        selection_epochs: int = 30,
        refinement_epochs: int = 5,
        max_points: int = 200_000,
        rng_seed: int = 1234,
        lr: float = 0.025,
        loss_name: str = None,
        loss_args: dict = None,
        resolution_schedule: list = None,
        step_plot_tensorboard: int = 10,
        num_workers: int = 0,
        padding=np.min,
        keep_translation: bool = True,
        enable_rotation: bool = True,
        enable_scale: bool = True,
        use_mask: bool = True,
        log_dir: str = "lightning_logs",
        accelerator: str = "auto",
    ):
        """
        Args:
            fixed_img (sitk.Image): Fixed image.
            moving_img (sitk.Image): Moving image.
            selection_epochs (int): Number of epochs to run each sign combo for selection. Defaults to 30.
            refinement_epochs (int): Number of additional epochs to refine the best combo. Defaults to 70.
            max_points (int): Max foreground points for PCA. Defaults to 200_000.
            rng_seed (int): Random seed. Defaults to 1234.
            lr (float): Learning rate. Defaults to 0.025.
            loss_name (str): Loss function name. Defaults to None (auto-selected).
            loss_args (dict): Loss arguments. Defaults to None (auto-selected).
            resolution_schedule (list): Resolution schedule. Defaults to [(0, 0.25)].
            step_plot_tensorboard (int): Tensorboard plot frequency. Defaults to 5.
            num_workers (int): Dataloader workers. Defaults to 0.
            padding: Padding function. Defaults to np.min.
            keep_translation (bool): Keep translation in final transform. Defaults to False.
            enable_rotation (bool): Enable rotation optimization. Defaults to True.
            enable_scale (bool): Enable uniform scale optimization (0.8–1.2). Defaults to True.
            use_mask (bool): Use binary masks. Defaults to True.
            log_dir (str): Base logging directory. Defaults to "lightning_logs".
            accelerator (str): PyTorch Lightning accelerator. Defaults to "auto".
        """
        self.fixed_img = fixed_img
        self.moving_img = moving_img
        self.selection_epochs = selection_epochs
        self.refinement_epochs = refinement_epochs
        self.accelerator = accelerator
        self.log_dir = log_dir

        if resolution_schedule is None:
            resolution_schedule = [(0, 0.2)]

        # Common kwargs for all InitialAlign3D instances
        self.common_kwargs = dict(
            max_points=max_points,
            rng_seed=rng_seed,
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            resolution_schedule=resolution_schedule,
            step_test_signs=selection_epochs + 999,  # effectively disable sign search
            step_plot_tensorboard=step_plot_tensorboard,
            num_epochs_before_early_stopping=selection_epochs + 999,
            num_workers=num_workers,
            padding=padding,
            keep_translation=keep_translation,
            enable_rotation=enable_rotation,
            enable_scale=enable_scale,
            use_mask=use_mask,
        )

        # Results
        self.best_model = None
        self.best_signs = None
        self.best_loss = float("inf")
        self.all_results = []

    def _compute_shared_permutation(self):
        """Compute PCA permutation once, shared across all sign combos."""
        # Use a temporary instance just for PCA computation
        tmp = InitialAlign3D(
            fixed_img=self._copy_sitk(self.fixed_img),
            moving_img=self._copy_sitk(self.moving_img),
            fixed_signs=(1.0, 1.0, 1.0),
            **self.common_kwargs,
        )
        fixed_mask = tmp._mask_from_seg(tmp.fixed_sitk)
        moving_mask = tmp._mask_from_seg(tmp.moving_sitk)
        perm_xyz, sf, sm = tmp._compute_pca_permutation(fixed_mask, moving_mask)
        self.scale_guess = tmp.scale_guess
        del tmp
        return perm_xyz

    @staticmethod
    def _copy_sitk(img):
        """Deep copy a SimpleITK image."""
        arr = sitk.GetArrayFromImage(img).copy()
        out = sitk.GetImageFromArray(arr)
        out.CopyInformation(img)
        return out

    def _evaluate_sign_combo(self, signs, perm_xyz, combo_idx):
        """Train one InitialAlign3D instance with fixed signs for selection_epochs.

        Returns:
            tuple: (loss, model_state_dict, signs)
        """
        sign_str = "({:+.0f},{:+.0f},{:+.0f})".format(*signs)
        print(f"\n{'='*60}")
        print(f"Evaluating sign combo {combo_idx}/8: {sign_str}")
        print(f"{'='*60}")

        model = InitialAlign3D(
            fixed_img=self._copy_sitk(self.fixed_img),
            moving_img=self._copy_sitk(self.moving_img),
            fixed_signs=signs,
            fixed_perm_xyz=perm_xyz,
            **self.common_kwargs,
        )

        trainer = pl.Trainer(
            max_epochs=self.selection_epochs,
            accelerator=self.accelerator,
            enable_checkpointing=False,
            enable_progress_bar=True,
            enable_model_summary=False,
            default_root_dir=os.path.join(self.log_dir, f"sign_selection_{combo_idx}"),
            logger=True,
        )

        trainer.fit(model)

        # Compute final loss at current (downsampled) resolution — no need for full res during selection
        loss = model.compute_frozen_loss(scale_factor=model.resolution_schedule[-1][1])
        print(f"Sign combo {sign_str}: final loss = {loss:.6f}")

        # Save state
        state = {
            "tx": model.tx.item(),
            "ty": model.ty.item(),
            "tz": model.tz.item(),
            "rx": model.rx.item(),
            "ry": model.ry.item(),
            "rz": model.rz.item(),
            "log_scale": model.log_scale.item(),
        }

        del trainer
        torch.cuda.empty_cache()

        return loss, state, signs

    def run(self):
        """Run the full robust alignment pipeline.

        If save_path exists, loads the checkpoint directly.
        Otherwise:
            1. Compute PCA permutation (shared)
            2. Train 8 sign combos independently for selection_epochs
            3. Pick the best, refine for refinement_epochs
            4. Save the result to save_path

        Returns:
            InitialAlign3D: The best trained model after refinement.
        """
        save_path = os.path.join(self.log_dir, "final_parameters.pth")

        # Check if checkpoint already exists
        if save_path is not None and os.path.exists(save_path):
            print(f"Checkpoint found at {save_path}, loading...")
            self.best_model = InitialAlign3D(
                fixed_img=self._copy_sitk(self.fixed_img),
                moving_img=self._copy_sitk(self.moving_img),
                checkpoints_path=save_path,
                **self.common_kwargs,
            )
            return self.best_model

        # 1. Shared PCA permutation
        print("Computing shared PCA permutation...")
        perm_xyz = self._compute_shared_permutation()
        print(f"Shared permutation: {perm_xyz}")

        # 2. Evaluate all 8 sign combos
        all_signs = list(itertools.product([1.0, -1.0], repeat=3))
        self.all_results = []

        for idx, signs in enumerate(all_signs):
            loss, state, signs_used = self._evaluate_sign_combo(signs, perm_xyz, idx + 1)
            self.all_results.append(
                {
                    "signs": signs_used,
                    "loss": loss,
                    "state": state,
                }
            )

        # Sort by loss
        self.all_results.sort(key=lambda x: x["loss"])

        print(f"\n{'='*60}")
        print("Sign selection results (sorted by loss):")
        print(f"{'='*60}")
        for i, r in enumerate(self.all_results):
            sign_str = "({:+.0f},{:+.0f},{:+.0f})".format(*r["signs"])
            marker = " <-- BEST" if i == 0 else ""
            print(f"  {i+1}. {sign_str}  loss={r['loss']:.6f}{marker}")

        best = self.all_results[0]
        self.best_signs = best["signs"]
        self.best_loss = best["loss"]

        # 3. Refinement: train the best sign combo for more epochs
        if self.refinement_epochs > 0:
            print(f"\n{'='*60}")
            print(f"Refining best signs ({self.best_signs}) for {self.refinement_epochs} more epochs")
            print(f"{'='*60}")

            model = InitialAlign3D(
                fixed_img=self._copy_sitk(self.fixed_img),
                moving_img=self._copy_sitk(self.moving_img),
                fixed_signs=self.best_signs,
                fixed_perm_xyz=perm_xyz,
                **self.common_kwargs,
            )

            # Initialize with the best state from selection phase
            with torch.no_grad():
                model.tx.copy_(torch.tensor(best["state"]["tx"]))
                model.ty.copy_(torch.tensor(best["state"]["ty"]))
                model.tz.copy_(torch.tensor(best["state"]["tz"]))
                model.rx.copy_(torch.tensor(best["state"]["rx"]))
                model.ry.copy_(torch.tensor(best["state"]["ry"]))
                model.rz.copy_(torch.tensor(best["state"]["rz"]))
                model.log_scale.copy_(torch.tensor(best["state"]["log_scale"]))

            trainer = pl.Trainer(
                max_epochs=self.refinement_epochs,
                accelerator=self.accelerator,
                enable_checkpointing=False,
                enable_progress_bar=True,
                enable_model_summary=False,
                default_root_dir=os.path.join(self.log_dir, "refinement"),
                logger=True,
            )

            trainer.fit(model)
            self.best_model = model
            self.best_loss = model.compute_frozen_loss(scale_factor=model.resolution_schedule[-1][1])
            print(f"Final refined loss: {self.best_loss:.6f}")
        else:
            # No refinement, just return the best selection model
            self.best_model = InitialAlign3D(
                fixed_img=self._copy_sitk(self.fixed_img),
                moving_img=self._copy_sitk(self.moving_img),
                fixed_signs=self.best_signs,
                fixed_perm_xyz=perm_xyz,
                **self.common_kwargs,
            )
            with torch.no_grad():
                self.best_model.tx.copy_(torch.tensor(best["state"]["tx"]))
                self.best_model.ty.copy_(torch.tensor(best["state"]["ty"]))
                self.best_model.tz.copy_(torch.tensor(best["state"]["tz"]))
                self.best_model.rx.copy_(torch.tensor(best["state"]["rx"]))
                self.best_model.ry.copy_(torch.tensor(best["state"]["ry"]))
                self.best_model.rz.copy_(torch.tensor(best["state"]["rz"]))

        # 4. Auto-save if save_path is provided
        if save_path is not None:
            self.save(save_path)

        return self.best_model

    def save(self, save_path):
        """Save the best model parameters.

        Args:
            save_path (str): Path to save the parameters.
        """
        if self.best_model is None:
            raise RuntimeError("No model trained yet. Call run() first.")

        self.best_model.set_affine_matrix()
        best_signs_xyz = (
            self.best_model.sign_x.item(),
            self.best_model.sign_y.item(),
            self.best_model.sign_z.item(),
        )

        if not self.best_model.keep_translation:
            self.best_model.affine_matrix[0, :, -1] = 0

        torch.save(
            {
                "state_dict": {
                    "affine_matrix": self.best_model.affine_matrix,
                    "perm_xyz": self.best_model.best_perm_xyz,
                    "signs_xyz": best_signs_xyz,
                    "scale": self.best_model.scale_guess,
                    "tx": self.best_model.tx.item(),
                    "ty": self.best_model.ty.item(),
                    "tz": self.best_model.tz.item(),
                    "rx": self.best_model.rx.item(),
                    "ry": self.best_model.ry.item(),
                    "rz": self.best_model.rz.item(),
                    "log_scale": self.best_model.log_scale.item(),
                    "uniform_scale": torch.exp(self.best_model.log_scale).item(),
                    "all_sign_results": [{"signs": r["signs"], "loss": r["loss"]} for r in self.all_results],
                }
            },
            save_path,
        )
        print(f"Best model saved to {save_path}")


def clean_binary_mask(mask, radius):
    """Isolate the lymph node in a binary mask.

    An opening cuts the thin bridges that tie the node to the tissue around it, the largest remaining
    piece is the node, and a closing of the same size gives back what the opening ate off its border.
    Without this the mask handed to the initial alignment can be mostly perinodal tissue, which no
    search can align.

    Args:
        mask (np.ndarray): Binary (z, y, x) mask.
        radius (int): Number of erosion/dilation iterations, in voxels of `mask`. Zero returns the
            mask untouched.

    Returns:
        np.ndarray: The cleaned mask, float32. The input is returned when the opening empties it.
    """
    if radius <= 0:
        return mask.astype(np.float32)

    structure = ndimage.generate_binary_structure(3, 1)
    opened = ndimage.binary_opening(mask > 0.5, structure, iterations=int(radius))
    labels, count = ndimage.label(opened)
    if count == 0:
        print("Warning: opening the mask with radius {} left nothing, keeping it as it is.".format(radius))
        return mask.astype(np.float32)

    largest = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    return ndimage.binary_closing(largest, structure, iterations=int(radius)).astype(np.float32)


def isolate_main_object(mask, radius):
    """Keep the lymph node at its true size, dropping only what the opening detaches from it.

    `clean_binary_mask` returns the node eroded and only partly restored by its closing, which is
    what the initial alignment wants: an orientation is easier to read off a core than off a node
    with tissue clinging to it. The affine that follows has to place a boundary rather than find an
    orientation, so it needs the node whole. Here the opening only decides which voxels belong to
    the node; the answer is then grown back and intersected with the original mask, so the border
    is the one the segmentation drew.

    Args:
        mask (np.ndarray): Binary (z, y, x) mask.
        radius (int): Number of erosion/dilation iterations, in voxels of `mask`. Zero returns the
            mask untouched.

    Returns:
        np.ndarray: The isolated object, float32. The input is returned when the opening empties it.
    """
    if radius <= 0:
        return mask.astype(np.float32)

    structure = ndimage.generate_binary_structure(3, 1)
    binary = mask > 0.5
    opened = ndimage.binary_opening(binary, structure, iterations=int(radius))
    labels, count = ndimage.label(opened)
    if count == 0:
        print("Warning: opening the mask with radius {} left nothing, keeping it as it is.".format(radius))
        return mask.astype(np.float32)

    largest = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    grown = ndimage.binary_dilation(largest, structure, iterations=int(radius))
    return (binary & grown).astype(np.float32)


class PrincipalFrameAlign3D:
    """Initial 3D alignment from the principal frames of the two masks.

    Both masks get a principal frame from their PCA. Mapping one frame onto the other means choosing
    which moving axis meets which fixed axis (6 assignments) and the direction of each (8 sign
    patterns): 24 proper rotations and 24 reflections. No motion of the tissue mirrors it, but an
    acquisition can: every LSFM volume of one of our blocks is the mirror image of its micro-CT node,
    which no rotation fits. Each candidate is refined against the Dice of the masks and they are
    ranked only after refinement, since the candidate that wins is regularly not the one that looked
    best before.

    Both masks are cleaned first: what the segmentation hands over still carries the tissue around
    the node, and on some lymph nodes that is most of the crop, which no search can align.

    This replaces the PCA permutation plus 8-sign search of RobustInitialAlign3D, which explores one
    axis assignment and 8 sign flips of the *voxel* axes, four of them reflections, and reaches the
    rest only through a rotation clamped to a few degrees. It is what a lymph node needs when it sits
    in the light sheet at an angle to the micro-CT, which in our data reaches 110 to 135 degrees.

    The transform is returned in an InitialAlign3D so everything downstream is unchanged: the axes of
    the moving image are left alone (identity permutation) and the whole rotation lives in the affine.
    """

    # A cleaning that leaves less than this fraction of either mask has eaten the node itself.
    MIN_MASK_KEPT = 0.2

    def __init__(
        self,
        fixed_img: sitk.Image,
        moving_img: sitk.Image,
        clean_radius_um=(0.0, 60.0, 120.0),
        scale_bounds: tuple = (0.6, 1.6),
        max_anisotropy: float = 1.3,
        resolution: float = 0.25,
        refine_steps: int = 150,
        lr: float = 0.02,
        candidates_to_refine: int = 48,
        allow_reflection: bool = True,
        log_dir: str = "lightning_logs",
    ):
        """
        Args:
            fixed_img (sitk.Image): Fixed image, segmented; its foreground is the mask.
            moving_img (sitk.Image): Moving image, segmented.
            clean_radius_um (float or sequence, optional): Radius of the opening that isolates the node,
                in micrometers; zero keeps the masks as they are. A sequence is a set of radii to try,
                the one whose alignment refines best being kept, since how much tissue clings to a node
                is not the same from one node to the next. Defaults to (0, 60, 120).
            scale_bounds (tuple, optional): Bounds of the per-axis scale. A scale left unbounded
                collapses an axis to fit, which reads as a good Dice and is not an alignment.
                Defaults to (0.6, 1.6).
            max_anisotropy (float, optional): Largest ratio allowed between the scale factors of two
                axes, the same bound as the affine that follows. Without it a wrong orientation of a
                roundish node wins by stretching one axis and squashing another (in one node:
                scale 0.72/1.03/1.6), which the affine then cannot undo. None leaves it unbounded.
                Defaults to 1.3.
            resolution (float, optional): Scale factor the search and the refinement run at.
                Defaults to 0.25.
            refine_steps (int, optional): Gradient steps per candidate. Defaults to 150.
            lr (float, optional): Learning rate of the refinement. Defaults to 0.02.
            candidates_to_refine (int, optional): How many of the candidates to refine, best first.
                Defaults to 48, all of them.
            allow_reflection (bool, optional): Also search the 24 mirrored orientations. A mirrored
                volume only fits a reflection, and a correctly acquired one fits it
                clearly worse (e.g. dice loss 0.145 -> 0.173 and 0.135 -> 0.152), so the
                Dice picks the right one. Defaults to True.
            log_dir (str, optional): Where final_parameters.pth is written. Defaults to "lightning_logs".
        """
        self.fixed_sitk = fixed_img
        self.moving_sitk = moving_img
        self.clean_radius_um = tuple(np.atleast_1d(clean_radius_um).astype(float))
        self.scale_bounds = scale_bounds
        self.max_anisotropy = max_anisotropy
        self.resolution = resolution
        self.refine_steps = refine_steps
        self.lr = lr
        self.candidates_to_refine = candidates_to_refine
        self.allow_reflection = allow_reflection
        self.log_dir = log_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.best_model = None
        self.best_loss = float("inf")
        self.best_radius_um = None
        self.all_results = []

    # ---------------------------------------------------------------- geometry helpers ----
    @staticmethod
    def _pad_to_common_grid(fixed, moving):
        """Centre-pad both arrays to a common grid, the way the registration dataset does."""
        shape = np.maximum(fixed.shape, moving.shape)

        def pad(array):
            before = (shape - np.array(array.shape)) // 2
            return np.pad(array, list(zip(before, shape - np.array(array.shape) - before)), mode="constant")

        return pad(fixed), pad(moving)

    def _normalized_from_voxels(self, shape):
        """Half extent of the grid per axis, in (x, y, z), to convert voxels to normalized units."""
        depth, height, width = shape
        return torch.tensor([(width - 1) / 2.0, (height - 1) / 2.0, (depth - 1) / 2.0], device=self.device)

    def _affine(self, rotation, scale, translation, shape):
        """Assemble the normalized (1, 3, 4) affine of a physical rotation, scale and translation."""
        half = self._normalized_from_voxels(shape)
        affine = torch.zeros(1, 3, 4, device=self.device)
        affine[0, :3, :3] = torch.diag(1 / half) @ (rotation @ torch.diag(scale)) @ torch.diag(half)
        affine[0, :, 3] = translation / half
        return affine

    @staticmethod
    def _warp(moving, affine):
        grid = F.affine_grid(affine, moving.size(), align_corners=True)
        return F.grid_sample(moving, grid, align_corners=True, padding_mode="zeros")

    def _bound_log_scale(self, log_scale):
        """Clamp a per-axis log scale, in place, to the scale bounds then to the anisotropy allowed."""
        log_scale.clamp_(np.log(self.scale_bounds[0]), np.log(self.scale_bounds[1]))
        if self.max_anisotropy is not None:
            half = np.log(self.max_anisotropy) / 2.0
            centre = log_scale.mean()
            log_scale.clamp_(centre - half, centre + half)
        return log_scale

    @staticmethod
    def _dice_loss(fixed, warped, eps=1e-6):
        return 1 - (2 * (fixed * warped).sum() + eps) / (fixed.sum() + warped.sum() + eps)

    def _centroid(self, volume):
        """Foreground centroid in voxels, (x, y, z), relative to the grid centre."""
        coords = torch.nonzero(volume[0, 0] > 0.5).float()
        centre = (torch.tensor(volume.shape[2:], device=self.device, dtype=torch.float32) - 1) / 2
        return (coords.mean(0) - centre).flip(0)

    def _principal_frame(self, volume):
        """Principal axes as columns in (x, y, z), and their extents, of a binary volume."""
        coords = torch.nonzero(volume[0, 0] > 0.5).float().flip(1)
        if len(coords) > 200_000:
            coords = coords[torch.randperm(len(coords), device=coords.device)[:200_000]]
        _, singular, right = torch.linalg.svd(coords - coords.mean(0), full_matrices=False)
        return right.T, singular / np.sqrt(len(coords))

    # ------------------------------------------------------------------- the candidates ----
    def candidate_rotations(self, fixed, moving):
        """The 24 proper rotations, and the 24 reflections if allowed, mapping the moving principal frame onto the fixed one.

        Args:
            fixed (torch.Tensor): Fixed mask, (1, 1, z, y, x).
            moving (torch.Tensor): Moving mask, same shape.

        Returns:
            list: (rotation, per-axis scale) pairs. The scale is the ratio of the principal extents
                under that axis assignment, which is the size difference the rotation implies.
        """
        frame_f, extent_f = self._principal_frame(fixed)
        frame_m, extent_m = self._principal_frame(moving)

        candidates = []
        for order in itertools.permutations(range(3)):
            for signs in itertools.product([1.0, -1.0], repeat=3):
                columns = frame_m[:, list(order)] * torch.tensor(signs, device=self.device)
                rotation = frame_f @ columns.T
                if torch.det(rotation) < 0 and not self.allow_reflection:
                    continue
                scale = torch.exp(self._bound_log_scale(torch.log(extent_f / extent_m[list(order)])))
                candidates.append((rotation, scale))
        return candidates

    def _refine(self, fixed, moving, rotation, scale):
        """Refine one candidate: rotation, per-axis scale and translation, against the Dice."""
        shape = fixed.shape[2:]
        centre_f, centre_m = self._centroid(fixed), self._centroid(moving)

        angles = torch.zeros(3, device=self.device, requires_grad=True)
        log_scale = self._bound_log_scale(torch.log(scale).clone()).requires_grad_(True)
        shift = torch.zeros(3, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([angles, log_scale, shift], lr=self.lr)

        best = (float("inf"), None)
        for _ in range(self.refine_steps):
            optimizer.zero_grad()
            matrix = InitialAlign3D._euler_to_rotation_matrix(angles[0], angles[1], angles[2]) @ rotation
            current_scale = torch.exp(log_scale)
            translation = matrix @ torch.diag(current_scale) @ centre_f - centre_m + shift
            loss = self._dice_loss(fixed, self._warp(moving, self._affine(matrix, current_scale, -translation, shape)))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                self._bound_log_scale(log_scale)
            if loss.item() < best[0]:
                best = (loss.item(), (matrix.detach(), current_scale.detach(), (-translation).detach()))
        return best

    # ------------------------------------------------------------------------- the run ----
    def _prepare(self, clean_radius_um):
        """Binarise, clean and pad both masks onto the search grid."""
        spacing_um = float(np.mean(self.fixed_sitk.GetSpacing())) * 1e3
        radius = int(round(clean_radius_um / max(spacing_um / self.resolution, 1e-6)))

        fixed_np = (sitk.GetArrayFromImage(self.fixed_sitk) > 0).astype(np.float32)
        moving_np = (sitk.GetArrayFromImage(self.moving_sitk) > 0).astype(np.float32)
        fixed_np, moving_np = self._pad_to_common_grid(fixed_np, moving_np)

        def to_grid(array):
            volume = torch.as_tensor(array, dtype=torch.float32, device=self.device)[None, None]
            if self.resolution != 1:
                volume = F.interpolate(volume, scale_factor=self.resolution, mode="trilinear", align_corners=True)
            return volume

        fixed, moving = to_grid(fixed_np), to_grid(moving_np)
        before = (fixed.sum().item(), moving.sum().item())
        fixed = torch.as_tensor(clean_binary_mask(fixed[0, 0].cpu().numpy(), radius), device=self.device)[None, None]
        moving = torch.as_tensor(clean_binary_mask(moving[0, 0].cpu().numpy(), radius), device=self.device)[None, None]
        kept = min(fixed.sum().item() / max(before[0], 1), moving.sum().item() / max(before[1], 1))
        print(
            "   radius {:.0f} um ({} voxels of the search grid {}): fixed {:.0f}k voxels, moving {:.0f}k, {:.0%} kept.".format(
                clean_radius_um, radius, tuple(fixed.shape[2:]), fixed.sum().item() / 1e3, moving.sum().item() / 1e3, kept
            )
        )
        return fixed, moving, kept

    def run(self):
        """Search, refine and return the best transform as an InitialAlign3D.

        Returns:
            InitialAlign3D: carrying best_perm_xyz, the affine matrix and the parameters it came from.
        """
        save_path = os.path.join(self.log_dir, "final_parameters.pth")
        if os.path.exists(save_path):
            stored = torch.load(save_path, map_location="cpu", weights_only=False)["state_dict"]
            stored_scale = np.asarray(stored.get("scale_xyz", np.ones(3)), dtype=float)
            if self.max_anisotropy is not None and stored_scale.max() / stored_scale.min() > self.max_anisotropy + 1e-3:
                # Not part of the signature, so that the checkpoints already within the bound stay valid
                print(
                    "Checkpoint at {} has a scale anisotropy of {:.2f}, above the {:.2f} allowed, searching again.".format(
                        save_path, stored_scale.max() / stored_scale.min(), self.max_anisotropy
                    )
                )
            elif stored.get("signature") == self._signature():
                print("Checkpoint found at {}, loading...".format(save_path))
                self.best_loss = float(stored["loss"])
                self.best_radius_um = stored.get("clean_radius_um")
                return self._build_model(
                    torch.as_tensor(stored["rotation"], device=self.device),
                    torch.as_tensor(stored["scale_xyz"], device=self.device),
                    torch.as_tensor(stored["translation"], device=self.device),
                    torch.as_tensor(stored["grid_shape"]).tolist(),
                    float(stored["loss"]),
                )
            else:
                print("Checkpoint at {} was computed on other data, searching again.".format(save_path))

        print("Isolating the node in both masks, then searching the principal-frame rotations.")
        best_state, best_shape, best_radius = None, None, None
        self.all_results = []
        for clean_radius_um in self.clean_radius_um:
            fixed, moving, kept = self._prepare(clean_radius_um)
            if kept < self.MIN_MASK_KEPT:
                print("      skipped, the opening removed too much of a mask.")
                continue

            shape = fixed.shape[2:]
            centre_f, centre_m = self._centroid(fixed), self._centroid(moving)
            scored = []
            for rotation, scale in self.candidate_rotations(fixed, moving):
                translation = rotation @ torch.diag(scale) @ centre_f - centre_m
                loss = self._dice_loss(fixed, self._warp(moving, self._affine(rotation, scale, -translation, shape))).item()
                scored.append((loss, rotation, scale))
            scored.sort(key=lambda c: c[0])

            results = []
            for loss, rotation, scale in scored[: self.candidates_to_refine]:
                refined_loss, state = self._refine(fixed, moving, rotation, scale)
                results.append(
                    {
                        "radius_um": clean_radius_um,
                        "before": loss,
                        "after": refined_loss,
                        "mirrored": bool(torch.det(rotation) < 0),
                    }
                )
                if refined_loss < self.best_loss:
                    self.best_loss, best_state, best_shape, best_radius = refined_loss, state, list(shape), clean_radius_um
            self.all_results += results

            ranks = sorted(range(len(results)), key=lambda i: results[i]["before"])
            winner = min(range(len(results)), key=lambda i: results[i]["after"])
            print(
                "      {} candidates, {:.4f} to {:.4f} before refinement, best {:.4f} after, from the one ranked {}.".format(
                    len(results), scored[0][0], scored[-1][0], results[winner]["after"], ranks.index(winner) + 1
                )
            )

        if best_state is None:
            raise RuntimeError("No usable mask left for the initial alignment of {}.".format(self.log_dir))

        self.best_radius_um = best_radius
        print("Keeping the alignment cleaned with a radius of {:.0f} um, dice loss {:.4f}.".format(best_radius, self.best_loss))
        if self.allow_reflection:
            best_of = {
                mirrored: min((r["after"] for r in self.all_results if r["mirrored"] == mirrored), default=float("inf"))
                for mirrored in (False, True)
            }
            print(
                "{}: best mirrored orientation {:.4f}, best rotation {:.4f}.".format(
                    "The moving volume is MIRRORED" if best_of[True] < best_of[False] else "No mirror",
                    best_of[True],
                    best_of[False],
                )
            )
        self.best_model = self._build_model(best_state[0], best_state[1], best_state[2], best_shape, self.best_loss)
        self.save(save_path, best_state, best_shape)
        return self.best_model

    def _signature(self):
        """What the saved transform was computed on, so a stale checkpoint is not reused."""
        return "{}|{}|{}|{}".format(self.fixed_sitk.GetSize(), self.moving_sitk.GetSize(), self.clean_radius_um, self.resolution)

    def _build_model(self, rotation, scale, translation, shape, loss):
        """Put the transform into an InitialAlign3D, the object the rest of the pipeline expects."""
        model = InitialAlign3D(
            fixed_img=self.fixed_sitk,
            moving_img=self.moving_sitk,
            fixed_signs=(1.0, 1.0, 1.0),
            fixed_perm_xyz=[0, 1, 2],
            use_mask=True,
            padding=np.min,
            resolution_schedule=[(0, self.resolution)],
        )
        # The rotation is the answer, not a parameter to be kept small, and the scale has already
        # been bounded during the refinement.
        model.MAX_ROTATION_RAD = np.pi
        model.MIN_SCALE, model.MAX_SCALE = self.scale_bounds

        matrix = rotation.cpu().numpy()
        # Euler angles only describe a rotation: a reflection is read as its rotation part followed by
        # a mirror of the z axis. The matrix below is built from the full transform either way.
        mirrored = np.linalg.det(matrix) < 0
        if mirrored:
            matrix = matrix @ np.diag([1.0, 1.0, -1.0])
        angles = [
            np.arctan2(matrix[2, 1], matrix[2, 2]),
            np.arcsin(-np.clip(matrix[2, 0], -1, 1)),
            np.arctan2(matrix[1, 0], matrix[0, 0]),
        ]
        half = self._normalized_from_voxels(shape)
        with torch.no_grad():
            for parameter, value in zip((model.rx, model.ry, model.rz), angles):
                parameter.copy_(torch.tensor(float(value)))
            model.log_scale = torch.nn.Parameter(torch.log(scale.clone().detach()).to(model.tx.device))
            for parameter, value in zip((model.tx, model.ty, model.tz), (translation / half).tolist()):
                parameter.copy_(torch.tensor(float(value)))

        # The rotation is a rotation of the volume, not of the normalized cube the grid sampler works
        # in, so the matrix is assembled here rather than rebuilt from the Euler angles above, which
        # only describe it. Normalized coordinates span the volume whatever its resolution, so the
        # matrix measured on the search grid is the one the full-resolution stages use.
        model.fixed_affine_matrix = self._affine(rotation, scale, translation, shape)
        model.set_affine_matrix()
        model.best_perm_xyz = [0, 1, 2]
        model.scale_guess = float(scale.mean().item())
        model.initial_alignment_loss = loss
        # How much had to be opened away for the node to be alone in the mask. The affine that
        # follows registers the same images, so it has to be told to clean them the same way.
        model.clean_radius_um = self.best_radius_um
        print(
            "Initial alignment: {}rotation xyz = {} deg, scale = {}, dice loss = {:.4f}".format(
                "z mirrored, then " if mirrored else "", np.round(np.degrees(angles), 1), np.round(scale.cpu().numpy(), 3), loss
            )
        )
        return model

    def save(self, save_path, state, shape):
        """Save the transform, with the signature of the data it was computed on."""
        rotation, scale, translation = state
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    "affine_matrix": self.best_model.affine_matrix,
                    "perm_xyz": [0, 1, 2],
                    "signs_xyz": (1.0, 1.0, 1.0),
                    "scale": float(scale.mean().item()),
                    "rotation": rotation.cpu().numpy(),
                    "scale_xyz": scale.cpu().numpy(),
                    "translation": translation.cpu().numpy(),
                    "grid_shape": np.array(shape),
                    "loss": self.best_loss,
                    "clean_radius_um": self.best_radius_um,
                    "signature": self._signature(),
                    "all_results": self.all_results,
                }
            },
            save_path,
        )
        print("Best model saved to {}".format(save_path))
