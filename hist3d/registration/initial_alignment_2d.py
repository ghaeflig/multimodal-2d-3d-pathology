import os
from itertools import product

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from hist3d.registration.base import BaseMultiscaleRegistration
from hist3d.registration.callback import StopTrainingOnIncreasingLoss


class InitialAlign2D(BaseMultiscaleRegistration):
    MAX_ROTATION_RAD = 20.0 * np.pi / 180.0  # +/-20 degrees
    MIN_SCALE = 0.8
    MAX_SCALE = 1.2

    def __init__(
        self,
        fixed_img,
        moving_img,
        lr=0.025,
        loss_name=None,
        loss_args=None,
        optimizer_name="adam",
        add_scheduler=False,
        scheduler_patience=10,
        scheduler_factor=0.3,
        resolution_schedule=[(0, 0.2)],
        transition_steps=0,
        step_plot_tensorboard=5,
        save_hyperparameters=True,
        num_workers=0,
        checkpoints_path=None,
        step_test_orientation=10,
        thetas_to_test=[0, np.pi],
        test_horizontal_flipings=True,
        test_vertical_flipings=False,
        align_corners=True,
        keep_translation=False,
        enable_rotation=True,
        enable_scale=True,
        initial_orientation={"theta": 0.0, "horizontal_flip": 1.0, "vertical_flip": 1.0},
        padding=np.min,
        fixed_orientation=False,
        use_mask=True,
    ):
        """InitialAlign2D class: it tries several rotation angles, horizontal and vertical flipings to find the best initial orientation for 2D images.
        Translation is always optimized. Rotation and scale can also be optimized (if enabled), while the orientation
        candidates (theta + flips) are tested after a certain number of epochs.
        H&E and MicroCT can have two different orientations between them: 180 rotation and horizontal flipping. It is why the defaults
        parameters are set like this.

        Args:
            step_test_orientation (int, optional): After how many epochs orientation tests are done. Defaults to 10.
            thetas_to_test (list, optional): List of angles to test. Defaults to [0, np.pi].
            test_horizontal_flipings (bool, optional): If horizontal flipping is tested. Defaults to True.
            test_vertical_flipings (bool, optional): If vertical flipping is tested. Defaults to False.
            enable_rotation (bool, optional): If True, optimize theta with clamping. Defaults to True.
            enable_scale (bool, optional): If True, optimize isotropic scale with clamping. Defaults to True.
            initial_orientation (dict, optional): Initial orientation parameters. Defaults to {"theta": 0.0, "horizontal_flip": 1.0, "vertical_flip": 1.0}.
            fixed_orientation (bool, optional): If True, never call find_initial_orientation during training (orientation stays fixed). Defaults to False.
            use_mask (bool, optional): If True, binarize fixed and moving images (foreground > 0) and
                use Dice loss by default. Defaults to False.
        """
        self.use_mask = use_mask

        # Default loss: Dice for binary masks, MI for intensity
        if loss_name is None:
            loss_name = "dice" if use_mask else "mi"
        if loss_args is None:
            loss_args = {} if use_mask else {"num_bins": 23}

        fixed_arr = np.asarray(fixed_img, dtype=np.float32)
        moving_arr = np.asarray(moving_img, dtype=np.float32)

        if self.use_mask:
            fixed_arr = (fixed_arr > 0).astype(np.float32)
            moving_arr = (moving_arr > 0).astype(np.float32)

        super(InitialAlign2D, self).__init__(
            fixed_img=fixed_arr,
            moving_img=moving_arr,
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            optimizer_name=optimizer_name,
            add_scheduler=add_scheduler,
            scheduler_patience=scheduler_patience,
            scheduler_factor=scheduler_factor,
            resolution_schedule=resolution_schedule,
            interpolation_mode="bilinear",
            random_noise_factor_param_init=0,
            transition_steps=transition_steps,
            save_hyperparameters=False,
            step_plot_tensorboard=step_plot_tensorboard,
            batch_size=1,
            num_workers=num_workers,
            checkpoints_path=checkpoints_path,
            enable_validation_on_full_resolution=False,
            is_3d=False,
            align_corners=align_corners,
            padding=padding,
        )

        if save_hyperparameters:
            self.save_hyperparameters(
                ignore=["fixed_img", "moving_img", "save_hyperparameters", "fixed_landmarks", "moving_landmarks", "padding"]
            )

        self.initial_orientation = initial_orientation
        self.keep_translation = keep_translation
        self.fixed_orientation = fixed_orientation
        self.enable_rotation = enable_rotation
        self.enable_scale = enable_scale

        if self.checkpoints_path is None:
            self.define_parameters()
        else:
            self.load_checkpoints()

        self.thetas_to_test = thetas_to_test
        self.test_horizontal_flipings = test_horizontal_flipings
        self.test_vertical_flipings = test_vertical_flipings

        self.step_test_orientation = step_test_orientation
        self.stop_training_on_increasing_loss = StopTrainingOnIncreasingLoss(patience=int(step_test_orientation / 2))

    def define_parameters(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Verify that all keys are in initial_orientation
        if "theta" not in self.initial_orientation:
            self.initial_orientation["theta"] = 0.0
        if "horizontal_flip" not in self.initial_orientation:
            self.initial_orientation["horizontal_flip"] = 1.0
        if "vertical_flip" not in self.initial_orientation:
            self.initial_orientation["vertical_flip"] = 1.0

        rotation_trainable = self.enable_rotation and not self.fixed_orientation
        # Keep coarse orientation (e.g. 0 or pi) separate from a small
        # learnable residual that is clamped.
        self.theta = torch.tensor(float(self.initial_orientation["theta"]), device=device)
        self.theta_delta = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=rotation_trainable)
        self.horizontal_flip = torch.tensor(self.initial_orientation["horizontal_flip"], device=device)
        self.vertical_flip = torch.tensor(self.initial_orientation["vertical_flip"], device=device)
        self.tx = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)  # Translation x
        self.ty = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=True)  # Translation y
        # log_scale: exp(0) = 1.0 (identity scale)
        self.log_scale = torch.nn.Parameter(torch.tensor(0.0, device=device), requires_grad=self.enable_scale)

    def load_checkpoints(self):
        print("Loading checkpoints from {}.".format(self.checkpoints_path))
        state_dict = torch.load(self.checkpoints_path)["state_dict"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tx = torch.nn.Parameter(torch.tensor(state_dict["tx"], device=device), requires_grad=False)
        self.ty = torch.nn.Parameter(torch.tensor(state_dict["ty"], device=device), requires_grad=False)
        theta_delta_val = float(state_dict.get("theta_delta", 0.0))
        theta_val = float(state_dict["theta"])
        # `theta` in checkpoint is treated as effective angle for backward compatibility.
        self.theta = torch.tensor(theta_val - theta_delta_val, device=device)
        self.theta_delta = torch.nn.Parameter(torch.tensor(theta_delta_val, device=device), requires_grad=False)
        self.log_scale = torch.nn.Parameter(torch.tensor(state_dict.get("log_scale", 0.0), device=device), requires_grad=False)
        self.horizontal_flip = torch.tensor(state_dict["horizontal_flip"], device=device)
        self.vertical_flip = torch.tensor(state_dict["vertical_flip"], device=device)
        self.affine_matrix = state_dict["affine_matrix"]
        self.interpolation_step(1.0, reset_optimizer=False, clear_cache=False)

    def configure_optimizers(self):
        params = [self.tx, self.ty]
        if self.enable_rotation and not self.fixed_orientation:
            params += [self.theta_delta]
        if self.enable_scale:
            params += [self.log_scale]
        return self.configure_optimizers_params(params=params)

    def _clamp_scale(self):
        """Clamp log_scale so that exp(log_scale) stays in [MIN_SCALE, MAX_SCALE]."""
        with torch.no_grad():
            self.log_scale.clamp_(np.log(self.MIN_SCALE), np.log(self.MAX_SCALE))

    def _clamp_rotation(self):
        """Clamp rotation parameter to +/-MAX_ROTATION_RAD in-place."""
        with torch.no_grad():
            self.theta_delta.clamp_(-self.MAX_ROTATION_RAD, self.MAX_ROTATION_RAD)

    def _effective_theta(self):
        """Total angle = coarse orientation + residual correction."""
        return self.theta.to(self.tx.device) + self.theta_delta

    def _get_spatial_shape(self, moving_img=None):
        """Return (height, width) used to build aspect-aware affine matrices."""
        if moving_img is not None:
            return int(moving_img.shape[-2]), int(moving_img.shape[-1])

        sample = self.dataset[0]
        return int(sample["moving_img"].shape[-2]), int(sample["moving_img"].shape[-1])

    def _normalization_half_sizes(self, height, width, device):
        """Half-sizes for normalized coordinates depending on align_corners mode."""
        if self.align_corners:
            half_w = max((width - 1) / 2.0, 1e-6)
            half_h = max((height - 1) / 2.0, 1e-6)
        else:
            half_w = max(width / 2.0, 1e-6)
            half_h = max(height / 2.0, 1e-6)

        return torch.tensor(half_w, device=device), torch.tensor(half_h, device=device)

    def _build_linear_matrix(self, theta, hf, vf, scale, height, width, device):
        """Build 2x2 linear map in normalized coords preserving pixel-space geometry.

        This prevents right-angle rotations (90/270) from squeezing rectangular images.
        """
        cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)

        rotation_matrix = torch.stack(
            [
                torch.stack([cos_theta, -sin_theta]),
                torch.stack([sin_theta, cos_theta]),
            ]
        )
        flipping_matrix = torch.diag(torch.stack([hf.to(device), vf.to(device)]))
        pixel_linear = scale * torch.mm(rotation_matrix, flipping_matrix)

        half_w, half_h = self._normalization_half_sizes(height=height, width=width, device=device)
        to_pixel = torch.diag(torch.stack([half_w, half_h]))
        to_normalized = torch.diag(torch.stack([1.0 / half_w, 1.0 / half_h]))

        return torch.mm(to_normalized, torch.mm(pixel_linear, to_pixel))

    def set_affine_matrix(self, moving_img=None):
        self._clamp_rotation()
        self._clamp_scale()

        device = self.tx.device
        theta = self._effective_theta()
        scale = torch.exp(self.log_scale)
        height, width = self._get_spatial_shape(moving_img=moving_img)

        linear_matrix = self._build_linear_matrix(
            theta=theta,
            hf=self.horizontal_flip,
            vf=self.vertical_flip,
            scale=scale,
            height=height,
            width=width,
            device=device,
        )

        # Add translation
        self.affine_matrix = torch.cat([linear_matrix, torch.stack([self.tx, self.ty]).unsqueeze(1)], dim=1)
        self.affine_matrix = self.affine_matrix.unsqueeze(0)  # Add batch dimension

    def apply_transform(self, moving_img, fixed_img=None):
        self.set_affine_matrix(moving_img=moving_img)

        grid = F.affine_grid(self.affine_matrix, moving_img.size(), align_corners=self.align_corners)
        return F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros")

    def find_initial_orientation(self):
        """Test the different orientation and set the best one as the current one."""
        print("Finding initial orientation...")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        batch = self.move_batch_to_device(next(iter(self.train_dataloader())), self.device)
        moving_img = batch["moving_img"]
        fixed_img = batch["fixed_img"]

        best_loss = float("inf")
        best_result = None

        self._clamp_scale()
        scale = torch.exp(self.log_scale.detach().to(device))
        height, width = int(moving_img.shape[-2]), int(moving_img.shape[-1])

        params_list = product(
            self.thetas_to_test, [1.0, -1.0] if self.test_horizontal_flipings else [1], [1.0, -1.0] if self.test_vertical_flipings else [1]
        )

        for theta, hf, vf in params_list:
            # Ensure theta is a floating-point tensor
            theta = torch.tensor(theta, device=device)
            theta_total = theta + self.theta_delta.detach().to(device)
            hf = torch.tensor(hf, device=device)
            vf = torch.tensor(vf, device=device)

            with torch.no_grad():
                linear_matrix = self._build_linear_matrix(
                    theta=theta_total,
                    hf=hf,
                    vf=vf,
                    scale=scale,
                    height=height,
                    width=width,
                    device=device,
                )

                # Add translation
                current_affine_matrix = torch.cat([linear_matrix, torch.stack([self.tx, self.ty]).unsqueeze(1)], dim=1)
                current_affine_matrix = current_affine_matrix.unsqueeze(0)  # Add batch dimension

                grid = F.affine_grid(current_affine_matrix, moving_img.size(), align_corners=self.align_corners)
                warped_img = F.grid_sample(moving_img, grid, align_corners=self.align_corners, padding_mode="zeros")
                loss = self.loss_func(fixed_img, warped_img)
                current_result = {"theta": theta, "hf": hf, "vf": vf, "loss": loss.item()}
                print(current_result)
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best_result = current_result

        print("Best result: {}".format(best_result))
        self.theta = best_result["theta"].to(self.tx.device)
        with torch.no_grad():
            self.theta_delta.zero_()
        self.horizontal_flip = best_result["hf"]
        self.vertical_flip = best_result["vf"]

    def on_train_epoch_end(self):
        # Log theta, tx, and ty
        theta = self._effective_theta().item()
        self.log("theta", theta)
        self.log("theta_deg", theta * 180.0 / np.pi)
        self.log("tx", self.tx.item())
        self.log("ty", self.ty.item())
        self.log("scale", torch.exp(self.log_scale).item())

        if not self.fixed_orientation and self.current_epoch % self.step_test_orientation == 0:  # and self.current_epoch > 0:
            self.find_initial_orientation()

        if self.current_epoch > self.step_test_orientation:
            self.stop_training_on_increasing_loss.on_train_epoch_end(self.trainer, self)

        super().on_train_epoch_end()

    def on_train_end(self):
        super().on_train_end()
        # Save parameters at the end of training
        save_path = os.path.join(self.trainer.log_dir, "final_parameters.pth")
        # Do not keep translation parameters (only the orientation)
        if not self.keep_translation:
            self.affine_matrix[0, :, -1] = 0
        state_dict = {
            "theta": self._effective_theta().item(),
            "theta_delta": self.theta_delta.item(),
            "horizontal_flip": self.horizontal_flip.item(),
            "vertical_flip": self.vertical_flip.item(),
            "tx": self.tx.item(),
            "ty": self.ty.item(),
            "log_scale": self.log_scale.item(),
            "uniform_scale": torch.exp(self.log_scale).item(),
            "affine_matrix": self.affine_matrix,
        }
        torch.save({"state_dict": state_dict}, save_path)
        print(f"Parameters saved to {save_path}")


class RobustInitialAlign2D:
    """Robust 2D initial alignment that runs one independent optimization per orientation combo.

    For each combination of (theta × horizontal_flip × vertical_flip), runs an independent
    InitialAlign2D optimization for `selection_epochs` epochs with the orientation fixed,
    picks the best by final loss, then optionally refines the winner for `refinement_epochs`
    more epochs.

    This mirrors RobustInitialAlign3D but for 2D orientation search (rotation + flips).
    """

    def __init__(
        self,
        fixed_img,
        moving_img,
        selection_epochs: int = 30,
        refinement_epochs: int = 5,
        lr: float = 0.025,
        loss_name: str = None,
        loss_args: dict = None,
        optimizer_name: str = "adam",
        add_scheduler: bool = False,
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.3,
        resolution_schedule: list = None,
        transition_steps: int = 0,
        step_plot_tensorboard: int = 5,
        num_workers: int = 0,
        thetas_to_test: list = [0, np.pi],
        test_horizontal_flipings: bool = True,
        test_vertical_flipings: bool = False,
        align_corners: bool = True,
        keep_translation: bool = False,
        enable_rotation: bool = True,
        enable_scale: bool = True,
        padding=np.min,
        log_dir: str = "lightning_logs",
        accelerator: str = "auto",
        use_mask: bool = True,
    ):
        """
        Args:
            fixed_img: Fixed image (numpy array).
            moving_img: Moving image (numpy array).
            selection_epochs (int): Epochs to run each orientation combo for selection. Defaults to 30.
            refinement_epochs (int): Additional epochs to refine the best combo. Defaults to 5.
            lr (float): Learning rate. Defaults to 0.025.
            loss_name (str): Loss function name. Defaults to None (auto-selected based on use_mask).
            loss_args (dict): Loss arguments. Defaults to None (auto-selected based on use_mask).
            optimizer_name (str): Optimizer name. Defaults to "adam".
            add_scheduler (bool): Whether to use LR scheduler. Defaults to False.
            scheduler_patience (int): LR scheduler patience. Defaults to 10.
            scheduler_factor (float): LR scheduler factor. Defaults to 0.3.
            resolution_schedule (list): Resolution schedule. Defaults to [(0, 0.1)].
            transition_steps (int): Transition steps. Defaults to 0.
            step_plot_tensorboard (int): Tensorboard plot frequency. Defaults to 5.
            num_workers (int): Dataloader workers. Defaults to 0.
            thetas_to_test (list): List of angles (radians) to test. Defaults to [0, pi].
            test_horizontal_flipings (bool): Test ±1 horizontal flip. Defaults to True.
            test_vertical_flipings (bool): Test ±1 vertical flip. Defaults to False.
            align_corners (bool): align_corners for grid_sample. Defaults to True.
            keep_translation (bool): Keep translation in final transform. Defaults to False.
            enable_rotation (bool): If True, allows theta optimization when orientation is not fixed. Defaults to True.
            enable_scale (bool): If True, optimize isotropic scale with clamping. Defaults to True.
            padding: Padding function. Defaults to np.min.
            log_dir (str): Base logging directory. Defaults to "lightning_logs".
            accelerator (str): PyTorch Lightning accelerator. Defaults to "auto".
            use_mask (bool): If True, binarize fixed and moving images (foreground > 0) and
                use Dice loss by default. Defaults to False.
        """
        self.use_mask = use_mask
        self.fixed_img = fixed_img
        self.moving_img = moving_img
        self.selection_epochs = selection_epochs
        self.refinement_epochs = refinement_epochs
        self.accelerator = accelerator
        self.log_dir = log_dir
        self.thetas_to_test = thetas_to_test if thetas_to_test is not None else [0, np.pi]
        self.test_horizontal_flipings = test_horizontal_flipings
        self.test_vertical_flipings = test_vertical_flipings

        if loss_args is None:
            loss_args = {} if use_mask else {"num_bins": 23}
        if resolution_schedule is None:
            resolution_schedule = [(0, 0.2)]

        # Common kwargs for all InitialAlign2D instances; fixed_orientation=True disables
        # the in-training orientation search so each run optimizes only translation.
        self.common_kwargs = dict(
            lr=lr,
            loss_name=loss_name,
            loss_args=loss_args,
            optimizer_name=optimizer_name,
            add_scheduler=add_scheduler,
            scheduler_patience=scheduler_patience,
            scheduler_factor=scheduler_factor,
            resolution_schedule=resolution_schedule,
            transition_steps=transition_steps,
            step_plot_tensorboard=step_plot_tensorboard,
            num_workers=num_workers,
            align_corners=align_corners,
            keep_translation=keep_translation,
            enable_rotation=enable_rotation,
            enable_scale=enable_scale,
            padding=padding,
            save_hyperparameters=False,
            fixed_orientation=True,
            use_mask=use_mask,
        )

        self.best_model = None
        self.best_orientation = None
        self.best_loss = float("inf")
        self.all_results = []

    def _evaluate_orientation(self, theta, hf, vf, combo_idx, total, device):
        """Train one InitialAlign2D instance with a fixed orientation for selection_epochs.

        Args:
            theta (float): Rotation angle in radians.
            hf (float): Horizontal flip sign (+1 or -1).
            vf (float): Vertical flip sign (+1 or -1).
            combo_idx (int): Index of this combo (for logging).
            total (int): Total number of combos (for logging).

        Returns:
            tuple: (loss, state_dict, orientation_dict)
        """
        orient_str = f"theta={np.degrees(theta):.1f}°, hf={hf:+.0f}, vf={vf:+.0f}"
        print(f"\n{'='*60}")
        print(f"Evaluating orientation {combo_idx}/{total}: {orient_str}, device={device}")
        print(f"{'='*60}")

        model = InitialAlign2D(
            fixed_img=self.fixed_img,
            moving_img=self.moving_img,
            initial_orientation={"theta": float(theta), "horizontal_flip": float(hf), "vertical_flip": float(vf)},
            **self.common_kwargs,
        ).to(device)

        trainer = pl.Trainer(
            max_epochs=self.selection_epochs,
            accelerator=self.accelerator,
            enable_checkpointing=False,
            enable_progress_bar=True,
            enable_model_summary=False,
            default_root_dir=os.path.join(self.log_dir, f"orientation_selection_{combo_idx}"),
            logger=True,
        )

        trainer.fit(model)

        loss = model.compute_frozen_loss(scale_factor=model.resolution_schedule[-1][1])
        print(f"Orientation {orient_str}: final loss = {loss:.6f}")

        state = {
            "tx": model.tx.item(),
            "ty": model.ty.item(),
            "log_scale": model.log_scale.item(),
        }

        del model
        del trainer
        torch.cuda.empty_cache()

        return loss, state, {"theta": float(theta), "horizontal_flip": float(hf), "vertical_flip": float(vf)}

    def run(self):
        """Run the full robust alignment pipeline.

        1. Build all orientation combos from thetas_to_test × flip values.
        2. Train each independently for selection_epochs with orientation fixed.
        3. Pick the best by final loss, refine for refinement_epochs.
        4. Save the result.

        Returns:
            InitialAlign2D: The best trained model after refinement.
        """
        save_path = os.path.join(self.log_dir, "final_parameters.pth")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if os.path.exists(save_path):
            print(f"Checkpoint found at {save_path}, loading...")
            self.best_model = InitialAlign2D(
                fixed_img=self.fixed_img,
                moving_img=self.moving_img,
                checkpoints_path=save_path,
                **self.common_kwargs,
            )
            return self.best_model

        # Build all orientation combos
        hf_values = [1.0, -1.0] if self.test_horizontal_flipings else [1.0]
        vf_values = [1.0, -1.0] if self.test_vertical_flipings else [1.0]
        all_combos = list(product(self.thetas_to_test, hf_values, vf_values))
        total = len(all_combos)

        self.all_results = []
        for idx, (theta, hf, vf) in enumerate(all_combos):
            loss, state, orientation = self._evaluate_orientation(theta, hf, vf, idx + 1, total, device=device)
            self.all_results.append({"orientation": orientation, "loss": loss, "state": state})

        self.all_results.sort(key=lambda x: x["loss"])

        print(f"\n{'='*60}")
        print("Orientation selection results (sorted by loss):")
        print(f"{'='*60}")
        for i, r in enumerate(self.all_results):
            o = r["orientation"]
            orient_str = f"theta={np.degrees(o['theta']):.1f}°, hf={o['horizontal_flip']:+.0f}, vf={o['vertical_flip']:+.0f}"
            marker = " <-- BEST" if i == 0 else ""
            print(f"  {i+1}. {orient_str}  loss={r['loss']:.6f}{marker}")

        best = self.all_results[0]
        self.best_orientation = best["orientation"]
        self.best_loss = best["loss"]

        if self.refinement_epochs > 0:
            print(f"\n{'='*60}")
            print(f"Refining best orientation ({self.best_orientation}) for {self.refinement_epochs} more epochs")
            print(f"{'='*60}")

            model = InitialAlign2D(
                fixed_img=self.fixed_img,
                moving_img=self.moving_img,
                initial_orientation=self.best_orientation,
                **self.common_kwargs,
            ).to(device)

            # Warm-start from the best selection state
            with torch.no_grad():
                model.tx.copy_(torch.tensor(best["state"]["tx"]))
                model.ty.copy_(torch.tensor(best["state"]["ty"]))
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
            # No refinement: reconstruct model with best state
            model = InitialAlign2D(
                fixed_img=self.fixed_img,
                moving_img=self.moving_img,
                initial_orientation=self.best_orientation,
                **self.common_kwargs,
            ).to(device)
            with torch.no_grad():
                model.tx.copy_(torch.tensor(best["state"]["tx"]))
                model.ty.copy_(torch.tensor(best["state"]["ty"]))
                model.log_scale.copy_(torch.tensor(best["state"]["log_scale"]))
            self.best_model = model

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

        if not self.best_model.keep_translation:
            self.best_model.affine_matrix[0, :, -1] = 0

        state_dict = {
            "affine_matrix": self.best_model.affine_matrix,
            "theta": self.best_model._effective_theta().item(),
            "theta_delta": self.best_model.theta_delta.item(),
            "horizontal_flip": self.best_model.horizontal_flip.item(),
            "vertical_flip": self.best_model.vertical_flip.item(),
            "tx": self.best_model.tx.item(),
            "ty": self.best_model.ty.item(),
            "log_scale": self.best_model.log_scale.item(),
            "uniform_scale": torch.exp(self.best_model.log_scale).item(),
            "all_orientation_results": [{"orientation": r["orientation"], "loss": r["loss"]} for r in self.all_results],
        }

        torch.save({"state_dict": state_dict}, save_path)
        print(f"Best model saved to {save_path}")
