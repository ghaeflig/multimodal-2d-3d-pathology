import os
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from monai.losses import (
    DiceLoss,
    GlobalMutualInformationLoss,
    LocalNormalizedCrossCorrelationLoss,
    MaskedLoss,
)
from torch.utils.data import DataLoader

from hist3d.helper.utils import plot_to_image
from hist3d.registration.callback import ScaleFactorScheduler, StopTrainingOnLowLR
from hist3d.registration.dataset import RegistrationDataset


class BaseMultiscaleRegistration(pl.LightningModule):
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
        random_noise_factor_param_init=0,
        transition_steps=0,
        save_hyperparameters=True,
        step_plot_tensorboard=20,
        batch_size=1,
        num_workers=0,  # 0 better for performance when the dataset is small
        checkpoints_path=None,
        enable_validation_on_full_resolution=True,
        is_3d=False,
        is_2d_to_3d=False,
        align_corners=True,
        padding=np.min,
        fixed_mask=None,
        moving_mask=None,
    ):
        """Base registration class for multiscale registration with different functionnalities such as transition phases, scale factor scheduler, etc.

        Args:
            fixed_img (np.array or str): Fixed image array or path to the fixed image.
            moving_img (np.array or str): Moving image array or path to the moving image.
            lr (float, optional): Learning rate. Defaults to 1e-2.
            loss_name (str, optional): Name of the loss. Choice between "mi", "mse", "lncc" or "l1". Defaults to "mi".
            loss_args (dict, optional): Arguments to pass to the loss. Defaults to {"num_bins": 50}.
            optimizer_name (str, optional): Optimizer name. Choice between "adam" and "lbfgs". Defaults to "adam".
            add_scheduler (bool, optional): Add ReduceLROnPlateau scheduler to decrease the learning rate during training. Defaults to True.
            scheduler_patience (int, optional): Patience of the scheduler. Defaults to 10.
            scheduler_factor (float, optional): Decrease factor of the lr at each scheduler step. Defaults to 0.3.
            resolution_schedule (list, optional): Resolution scale factors on which the training is applied. If it is a list of factor the
            ScaleFactorScheduler is applied to automatically determine how many epochs on each scale factor the training is done. If it is a
            list of tuple [(0, 0.25), (200, 0.5)], the first number of the tuple determine the starting epoch with this scale factor and the
            second number is the scale factor. Defaults to [0.25, 0.5, 0.75, 1.0].
            interpolation_mode (str, optional): Interpolation mode for images downsampling. Defaults to "bilinear".
            random_noise_factor_param_init (int, optional): The factor that multiplies random noise that is added to the parameters initialization. Defaults to 0.
            transition_steps (int, optional): Number of transition steps between two scale factors / resolutions. The gap between the two
            resolutions is divided linearly in transition_steps. For each step, a transition training phase of 5 epochs is performed. Defaults to 0.
            save_hyperparameters (bool, optional): Saving hyperparrameters to a yaml file and to tensorboard. Defaults to True.
            step_plot_tensorboard (int, optional): Every how many steps tensorbaord is refreshed with the new plots. Defaults to 20.
            batch_size (int, optional): Batch size. Defaults to 1.
            num_workers (int, optional): Number of worker. As the batch_size is 1, num_workers should be 0 for better performance. Defaults to 0.
            checkpoints_path (str, optional): Path to the checkpoint to load for inference. Defaults to None.
            enable_validation_on_full_resolution (bool, optional): Enable validation on full resolution data at each scale factor change. Defaults to True.
            is_3d (bool, optional): If the registration is 3D. Defaults to False.
            is_2d_to_3d (bool, optional): If the registration is from 2D to 3D. Defaults to False.
            padding (function, optional): Padding function to use to pad the images. Defaults to np.min.
        """
        super(BaseMultiscaleRegistration, self).__init__()
        self.lr = lr
        self.loss_name = loss_name
        self.loss_args = loss_args
        self.optimizer_name = optimizer_name.lower()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.add_scheduler = add_scheduler
        self.scheduler_patience = scheduler_patience
        self.scheduler_factor = scheduler_factor
        self.resolution_schedule = resolution_schedule  # (e, s) from e1 to e2 the scale is s1 and from e2 the scale is s2
        if interpolation_mode is None:
            self.interpolation_mode = "trilinear" if is_3d else "bilinear"
        else:
            self.interpolation_mode = interpolation_mode
        self.transition_steps = transition_steps
        self.step_plot_tensorboard = step_plot_tensorboard
        self.checkpoints_path = checkpoints_path
        self.enable_validation_on_full_resolution = enable_validation_on_full_resolution
        self.is_3d = is_3d
        self.is_2d_to_3d = is_2d_to_3d
        self.align_corners = align_corners

        if save_hyperparameters:
            self.save_hyperparameters(ignore=["fixed_img", "moving_img", "save_hyperparameters", "padding", "fixed_mask", "moving_mask"])

        self.configure_loss()

        self.random_noise_factor_param_init = random_noise_factor_param_init

        # Instantiate the callback directly within the module
        if isinstance(self.resolution_schedule[0], tuple):
            self.scale_factor_scheduler = None
            self.was_scheduler_active = self.add_scheduler
            if len(self.resolution_schedule) > 1 and self.add_scheduler:
                self.add_scheduler = False
        else:
            # Activate the scheduler only when the last resolution is reached
            self.scale_factor_scheduler = ScaleFactorScheduler(
                patience=self.scheduler_patience,
                resolution_schedule=self.resolution_schedule,
                is_lr_scheduler=add_scheduler,
                lr_factor_update=self.scheduler_factor,
            )
            self.add_scheduler = False

        self.stop_training_on_low_lr = StopTrainingOnLowLR()

        self.dataset = RegistrationDataset(
            fixed_img,
            moving_img,
            padding=padding,
            center_padding=True,
            multiple=None,
            histogram_matching_reference=None,
            transform=None,
            current_scale_factor=self.resolution_schedule[0][1] if self.scale_factor_scheduler is None else self.resolution_schedule[0],
            interpolation_mode=self.interpolation_mode,
            align_corners=True,
            fixed_landmarks=None,
            moving_landmarks=None,
            is_3d=self.is_3d,
            is_2d_to_3d=self.is_2d_to_3d,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            # The validation at the last scale factor, run at each change of scale factor, would
            # otherwise evict the scale factor training goes back to.
            max_cache_size=2,
        )

    def define_parameters(self):
        pass

    def configure_optimizers(self):
        pass

    def apply_transform(self, moving_img, fixed_img=None):
        pass

    def validation_metrics(self, epoch):
        pass

    def load_checkpoints(self, checkpoint_path):
        pass

    def configure_loss(self):
        if self.loss_name == "mi":
            self.loss_func = GlobalMutualInformationLoss(**self.loss_args)
        elif self.loss_name == "lncc":
            self.loss_func = LocalNormalizedCrossCorrelationLoss(spatial_dims=3 if self.is_3d else 2, **self.loss_args)
        elif self.loss_name == "mse":
            self.loss_func = torch.nn.MSELoss()
        elif self.loss_name == "l1":
            self.loss_func = torch.nn.L1Loss()
        elif self.loss_name == "dice":
            self.loss_func = DiceLoss(sigmoid=False, **self.loss_args)
        elif self.loss_name == "masked_mi":
            gmi = GlobalMutualInformationLoss(**self.loss_args)
            self.loss_func = MaskedLoss(loss=gmi)
        elif self.loss_name == "masked_lncc":
            lncc = LocalNormalizedCrossCorrelationLoss(spatial_dims=3 if self.is_3d else 2, **self.loss_args)
            self.loss_func = MaskedLoss(loss=lncc)
        else:
            raise NotImplementedError

    def configure_optimizers_params(self, params):
        if self.optimizer_name == "adam":
            optimizer = torch.optim.Adam(params, lr=self.lr)
        elif self.optimizer_name == "lbfgs":
            optimizer = torch.optim.LBFGS(params, lr=self.lr)
        else:
            raise NotImplementedError
        if self.add_scheduler:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=self.scheduler_factor, patience=self.scheduler_patience
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "train_loss"}}
        else:
            return optimizer

    def reset_optimizer(self, reset_lr=False):
        if not reset_lr:  # and self.add_scheduler:
            self.lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.trainer.strategy.setup_optimizers(self.trainer)

    def train_dataloader(self):
        return DataLoader(
            self.dataset, batch_size=self.batch_size, num_workers=self.num_workers, pin_memory=True, persistent_workers=self.num_workers > 0
        )

    def move_batch_to_device(self, batch, device):
        return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

    def interpolation_step(self, scale_factor, reset_optimizer=False, reset_lr=True, clear_cache=False):
        if scale_factor != self.dataset.current_scale_factor:
            # Free the cache to have more memory for the new interpolated training data
            if clear_cache:
                torch.cuda.empty_cache()
            self.dataset.set_new_scale_factor(scale_factor)
            if reset_optimizer:
                self.reset_optimizer(reset_lr=reset_lr)

    def transition_training(self, old_scale_factor, new_scale_factor):
        self.train()  # Ensure the model is in training mode
        self.automatic_optimization = False
        is_scheduler_active = self.add_scheduler
        self.add_scheduler = False
        self.trainer.lr_schedulers = []  # Temporarily disable schedulers
        for i in range(self.transition_steps - 1):  # -1 to not train the new scale factor
            current_scale = old_scale_factor + (new_scale_factor - old_scale_factor) * (i + 1) / self.transition_steps
            print("\nTransition step {}/{} to scale factor {}.".format(i + 1, self.transition_steps, current_scale))
            self.interpolation_step(current_scale, reset_optimizer=True, reset_lr=False, clear_cache=True)

            # Train for a few steps at this intermediate scale
            for step in range(5):  # Mini transition training
                batch = self.move_batch_to_device(next(iter(self.train_dataloader())), self.device)

                # Perform optimizer step: need to manually doing it as it is outside of the main training loop
                opt = self.optimizers()
                opt.zero_grad()
                loss = self.training_step(batch, 0)
                self.manual_backward(loss)
                opt.step()

                print("Loss scale factor {}, step {}/5: {}".format(current_scale, step + 1, loss.item()))

        print("\nTransition step {}/{} to scale factor {}. Restart normal training.".format(i + 2, self.transition_steps, new_scale_factor))
        self.automatic_optimization = True  # Important to be before reseting the optimizer
        self.add_scheduler = is_scheduler_active
        self.interpolation_step(new_scale_factor, reset_optimizer=True, reset_lr=False, clear_cache=True)

    def adjust_resolution(self, current_epoch):
        for epoch, scale_factor in self.resolution_schedule[1:]:
            if current_epoch == epoch:
                # If last resolution and fixed amount of epochs
                if self.resolution_schedule[-1] == (epoch, scale_factor) and self.was_scheduler_active:
                    print("Activating scheduler for the last scale factor {}.".format(scale_factor))
                    self.add_scheduler = True
                    self.reset_optimizer(reset_lr=False)
                # We decrease the learning rate for the next res
                if self.was_scheduler_active and self.scheduler_factor < 1:
                    self.lr = self.trainer.optimizers[0].param_groups[0]["lr"] * self.scheduler_factor
                    print("Decreasing learning rate to {} for the next scale factor {}.".format(self.lr, scale_factor))
                    self.reset_optimizer(reset_lr=True)  # Because we want to update the learning rate manually
                # Validation on full resolution data at each scale factor change
                # epoch - 1 because the metric is based on the model trained at the previous epoch as this function is called in on_train_epoch_start
                if self.enable_validation_on_full_resolution:
                    self.validation_on_full_resolution(epoch=current_epoch - 1)
                if self.transition_steps == 0:
                    # Downsample the images
                    print("\nDownsampling the dataset to {} scale factor from epoch {}.".format(scale_factor, current_epoch))
                    # Reset optimizer to update the new parameters (deformable_field)
                    self.interpolation_step(scale_factor=scale_factor, reset_optimizer=True, reset_lr=False, clear_cache=True)
                else:
                    print("\nAdjusting resolution with {} transition epochs.".format(self.transition_steps))
                    # Store old scale factor
                    old_scale = self.dataset.current_scale_factor

                    # Gradually transition over several epochs
                    self.transition_training(old_scale, scale_factor)
                    break

    def compute_frozen_loss(self, scale_factor=1):
        # Set the model to evaluation mode and freeze parameters
        self.eval()
        with torch.no_grad():
            # Set scale factor to 1
            self.interpolation_step(scale_factor=scale_factor, reset_optimizer=False, reset_lr=False, clear_cache=True)
            sample = self.dataset[0]
            fixed_img = sample["fixed_img"].unsqueeze(0).to(self.device)
            moving_img = sample["moving_img"].unsqueeze(0).to(self.device)
            warped_img = self.forward(moving_img, fixed_img)
            loss = self.loss_func(fixed_img, warped_img)
        return loss.item()

    def validation_on_full_resolution(self, epoch):
        current_res = self.dataset.current_scale_factor
        # Choose the last scale factor for the validation on full resolution to not explode memory
        scale_factor = self.resolution_schedule[-1][1] if isinstance(self.resolution_schedule[-1], tuple) else self.resolution_schedule[-1]
        loss_full_res = self.compute_frozen_loss(scale_factor=scale_factor)
        self.logger.log_metrics({"loss_last_res": loss_full_res}, step=epoch)
        self.interpolation_step(scale_factor=current_res, reset_optimizer=False, reset_lr=False, clear_cache=True)

    def get_moving_img_for_plot(self, sample):
        return sample["moving_img"]

    def get_warped_img(self, index=0):
        with torch.no_grad():
            sample = self.dataset[index]
            device = next(iter(self.parameters())).device
            warped_img = self.forward(sample["moving_img"].unsqueeze(0).to(device), sample["fixed_img"].unsqueeze(0).to(device))
        return warped_img

    def plot_results(self, index=0, fig_saving_name="results", figsize=(20, 4)):
        with torch.no_grad():
            sample = self.dataset[index]
            fixed_img = sample["fixed_img"].squeeze(0).detach().cpu().numpy()
            moving_img = self.get_moving_img_for_plot(sample).squeeze(0).detach().cpu().numpy()
            # check the device of the model
            device = next(iter(self.parameters())).device
            warped_img = self.forward(sample["moving_img"].unsqueeze(0).to(device), sample["fixed_img"].unsqueeze(0).to(device))

        if isinstance(warped_img, tuple):
            warped_img = warped_img[0]

        warped_img = warped_img.squeeze(0).squeeze(0).cpu().detach().numpy()

        if self.is_3d:
            figsize = (figsize[0], figsize[1] * 3)
            fig = self.plot_results_3d(fixed_img, moving_img, warped_img, figsize=figsize)
        else:
            fig = self.plot_results_2d(fixed_img, moving_img, warped_img, figsize=figsize)

        if fig_saving_name is not None:
            if fig_saving_name != "results":
                fig.suptitle(fig_saving_name.split("results_")[-1].replace("_", " "))
            try:
                saving_path = os.path.join(self.saving_dir, fig_saving_name + ".pdf")
                plt.savefig(os.path.join(saving_path), bbox_inches="tight")
            except Exception as e:
                print("Error while saving the figure: ", e)
        else:
            return fig

    def plot_results_2d(self, fixed_img, moving_img, warped_img, figsize=(20, 4)):
        fig, ax = plt.subplots(ncols=5, figsize=figsize, constrained_layout=True)

        ax = self.plot_results_2d_from_ax(ax, fixed_img, moving_img, warped_img)

        return fig

    def plot_results_2d_from_ax(self, ax, fixed_img, moving_img, warped_img):
        ax[0].imshow(fixed_img, cmap="grey")
        ax[0].set_title("Fixed")
        ax[1].imshow(moving_img, cmap="grey")
        ax[1].set_title("Moving")
        ax[2].imshow(warped_img, cmap="grey")
        ax[2].set_title("Warped")
        ax[3].imshow(moving_img - fixed_img, cmap="grey")
        ax[3].set_title("Difference before")
        ax[4].imshow(warped_img - fixed_img, cmap="grey")
        ax[4].set_title("Difference after")
        return ax

    def plot_results_3d(self, fixed_img, moving_img, warped_img, figsize=(20, 12)):
        fig, ax = plt.subplots(nrows=3, ncols=5, figsize=figsize, constrained_layout=True)

        z_plot = fixed_img.shape[0] // 2
        y_plot = fixed_img.shape[1] // 2
        x_plot = fixed_img.shape[2] // 2

        ax[0] = self.plot_results_2d_from_ax(ax[0], fixed_img[z_plot, :, :], moving_img[z_plot, :, :], warped_img[z_plot, :, :])
        ax[1] = self.plot_results_2d_from_ax(ax[1], fixed_img[:, y_plot, :], moving_img[:, y_plot, :], warped_img[:, y_plot, :])
        ax[2] = self.plot_results_2d_from_ax(ax[2], fixed_img[:, :, x_plot], moving_img[:, :, x_plot], warped_img[:, :, x_plot])

        fig.suptitle("3D registration plot of z = {}, y = {}, x = {}".format(z_plot, y_plot, x_plot))
        return fig

    def get_warped_colored_moving_image(self, colored_moving, index=0):
        if self.is_3d:
            raise NotImplementedError("This function is not implemented for 3D registration.")
        # Ensure the colored moving image is adapted to the registration dataset scale
        if self.dataset is None:
            raise RuntimeError("Dataset is not initialized on the registration instance.")

        # Use the dataset's current scale factor as authoritative
        current_scale_factor = self.dataset.current_scale_factor

        # Get the sample at the dataset's current scale (this contains the padded & interpolated moving image)
        sample = self.dataset[index]

        # Pad the colored image according to the dataset moving_pad, scaled by the dataset scale factor
        padding_value = np.max(colored_moving) if colored_moving.size > 0 else 0
        padding = (
            np.round(np.array(sample["moving_pad"][0]) * current_scale_factor).astype(int),
            np.round(np.array(sample["moving_pad"][1]) * current_scale_factor).astype(int),
            [0, 0],
        )
        try:
            colored_moving = np.pad(colored_moving, padding, mode="constant", constant_values=padding_value)
        except Exception:
            # Fallback: if padding values are invalid, skip padding and continue
            warnings.warn("Could not pad colored moving image with computed padding=%s, skipping padding." % (str(padding),))

        target_shape = sample["moving_img"].shape[-2:]
        if colored_moving.shape[:2] != target_shape:
            # Resize colored image to match the registration sample shape (height, width)
            try:
                colored_moving = cv2.resize(colored_moving, dsize=(target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
            except Exception as e:
                raise RuntimeError(f"Error while resizing colored moving image to target shape {target_shape}: {e}")

        # Normalize to [0,1] for tensor conversion
        colored_moving = colored_moving / 255.0

        device = next(iter(self.parameters())).device
        colored_moving_tensor = torch.from_numpy(colored_moving).permute((2, 0, 1)).unsqueeze(0).to(torch.float32).to(device)

        # Replace the dataset moving image tensor for transform application
        sample["moving_img"] = colored_moving_tensor.squeeze(0)

        # Apply the learned transform to the colored moving image
        colored_warped_img = self.apply_transform(colored_moving_tensor)
        colored_warped_img = colored_warped_img.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
        # Ensure background matches input colored image's background
        try:
            colored_warped_img[colored_warped_img == 0] = np.max(colored_warped_img)
        except Exception:
            pass

        # Do not change the dataset scale here; we used the dataset's current scale
        return sample, colored_warped_img, colored_moving

    def plot_with_colored_moving_image(self, colored_moving, figsize=(15, 4), index=0, return_warped=False):
        sample, colored_warped_img, colored_moving = self.get_warped_colored_moving_image(colored_moving, index=index)

        fixed_img = sample["fixed_img"].squeeze(0).detach().cpu().numpy()

        fig, ax = plt.subplots(ncols=5, figsize=figsize, constrained_layout=True)

        ax[0].imshow(fixed_img, cmap="grey")
        ax[0].set_title("Fixed")
        ax[1].imshow(colored_moving, cmap="grey")
        ax[1].set_title("Moving")
        ax[2].imshow(fixed_img, cmap="grey")
        ax[2].imshow(colored_moving, alpha=0.5)
        ax[2].set_title("Overlay before")
        ax[3].imshow(colored_warped_img, cmap="grey")
        ax[3].set_title("Warped")
        ax[4].imshow(fixed_img, cmap="grey")
        ax[4].imshow(colored_warped_img, alpha=0.5)
        ax[4].set_title("Overlay after")

        if return_warped:
            return fig, colored_warped_img

        return fig

    def forward(self, moving_img, fixed_img=None):
        return self.apply_transform(moving_img, fixed_img)

    def on_train_start(self):
        self.saving_dir = os.path.join(self.trainer.default_root_dir, self.trainer.log_dir)
        os.makedirs(self.saving_dir, exist_ok=True)
        print(f"\nTraining started on device: {self.device}\n")

    def training_step(self, batch, batch_idx):
        # Extract images from the batch
        fixed_img = batch["fixed_img"]
        moving_img = batch["moving_img"]

        # Apply the affine transformation
        warped_img = self.forward(moving_img, fixed_img)

        # Compute loss
        if "masked" in self.loss_name:
            mask = (warped_img > 0) & (fixed_img > 0)
            loss = self.loss_func(fixed_img, warped_img, mask=mask.float())
        else:
            loss = self.loss_func(fixed_img, warped_img)

        # Log the loss for monitoring
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def on_train_epoch_end(self):
        if self.add_scheduler:
            self.stop_training_on_low_lr.on_train_epoch_end(self.trainer, self)

        if self.scale_factor_scheduler is None:
            self.adjust_resolution(self.current_epoch + 1)
        else:
            self.scale_factor_scheduler.on_train_epoch_end(self.trainer, self)

        self.validation_metrics(epoch=self.current_epoch)
        if (self.current_epoch + 1) % self.step_plot_tensorboard == 0:
            fig = self.plot_results(index=0, fig_saving_name=None, figsize=(14, 3))
            self.logger.experiment.add_image("registration_plot", plot_to_image(fig), self.current_epoch)

    def on_train_end(self):
        if self.enable_validation_on_full_resolution:
            self.validation_on_full_resolution(epoch=self.current_epoch - 1)

        # A volume is plotted at the last scale factor it was trained at: warping it at full
        # resolution only to draw three slices takes a full resolution copy of the padded pair on the
        # CPU and on the GPU, tens of GB for an LSFM lymph node.
        if (not self.is_3d and not self.is_2d_to_3d) and self.dataset.current_scale_factor != 1:
            self.interpolation_step(scale_factor=1, reset_optimizer=False, clear_cache=True)

        self.plot_results(index=0, fig_saving_name="results_e_{}_res_{}".format(self.current_epoch - 1, self.dataset.current_scale_factor))

        # Callers expect the dataset at full resolution after training, it is built if they ask for it.
        self.interpolation_step(scale_factor=1, reset_optimizer=False, clear_cache=True)

        # Clear dataset cache to free memory
        if hasattr(self.dataset, "clear_cache"):
            self.dataset.clear_cache()
            print("Dataset cache cleared after training completion")
        if hasattr(self.dataset, "release_full_resolution"):
            self.dataset.release_full_resolution()

    def get_padding_info(self, index=0):
        if self.dataset.current_scale_factor != 1:
            self.interpolation_step(scale_factor=1, reset_optimizer=False, clear_cache=True)
        # The shapes and paddings are known without building the full resolution sample.
        return self.dataset.get_padding_info(index)
