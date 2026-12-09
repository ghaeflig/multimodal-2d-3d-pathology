import pytorch_lightning as pl


class ScaleFactorScheduler(pl.Callback):
    def __init__(self, patience, resolution_schedule, eps=1e-4, is_lr_scheduler=False, lr_factor_update=1):
        """Scale scheduler to change the resolution scale factor during training when the train_loss is plateauing.

        Args:
            patience (int): Patience of the scheduler.
            resolution_schedule (list): List of scale factors.
            eps (float, optional): Tolerance to plateau. If the difference in losses is less that eps, it is considered as plateauing. Defaults to 1e-4.
            is_lr_scheduler (bool, optional): If there is a lr scheduler. If True, the lr scheduler is applied only during the training of the last scale factor. Defaults to False.
            lr_factor_update (int, optional): The factor by which the lr is multiplied every time the scale is changing. Defaults to 1.
        """
        super().__init__()
        self.patience = patience
        self.resolution_schedule = resolution_schedule
        self.best_loss = float("inf")
        self.wait = 0
        self.current_scale_index = 0
        self.eps = eps  # Tolerance for relative floating-point comparison
        self.is_lr_scheduler = is_lr_scheduler
        self.lr_factor_update = lr_factor_update

    def on_train_epoch_end(self, trainer, pl_module):
        current_loss = trainer.callback_metrics["train_loss"].item()
        # Inspiration from ReduceLROnPlateau pytorch source code for relative thresholding
        rel_epsilon = 1.0 - self.eps
        if current_loss < self.best_loss * rel_epsilon:
            self.best_loss = current_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.wait = 0
                self.best_loss = float("inf")  # Reset best loss because MI is not scale invariant
                self.current_scale_index += 1
                if self.current_scale_index < len(self.resolution_schedule):
                    # Validation on full resolution data at each scale factor change epoch - 1 because the metric is based on the model trained at the previous epoch as this function is called in on_train_epoch_start
                    pl_module.validation_on_full_resolution(epoch=pl_module.current_epoch - 1)

                    scale_factor = self.resolution_schedule[self.current_scale_index]

                    if isinstance(scale_factor, tuple):
                        scale_factor = scale_factor[1]

                    if pl_module.transition_steps == 0:
                        print("\nDownsampling the dataset to {} scale factor from epoch {}.".format(scale_factor, pl_module.current_epoch))
                        # Reset optimizer to update the new parameters (deformable_field)
                        pl_module.interpolation_step(scale_factor=scale_factor, reset_optimizer=True, reset_lr=False)
                    else:
                        print("\nAdjusting resolution with {} transition epochs.".format(pl_module.transition_steps))
                        # Gradually transition over several epochs
                        pl_module.transition_training(pl_module.dataset.current_scale_factor, scale_factor)

                    # Update manually learning rate
                    pl_module.lr = trainer.optimizers[0].param_groups[0]["lr"] * self.lr_factor_update

                    # Add scheduler only from the last scale factor
                    if self.is_lr_scheduler and scale_factor == self.resolution_schedule[-1]:
                        print("Activating lr scheduler from the last scale factor {}.".format(scale_factor))
                        pl_module.add_scheduler = True

                    pl_module.reset_optimizer(reset_lr=True)  # Because we want to update the learning rate manually


class StopTrainingOnLowLR(pl.Callback):
    def __init__(self, lr_threshold=1e-6):
        """ "Stop the training when the learning rate is below a threshold.

        Args:
            lr_threshold (float, optional): Learning threshold to stop training. Defaults to 1e-6.
        """
        super().__init__()
        self.lr_threshold = lr_threshold

    def on_train_epoch_end(self, trainer, pl_module):
        current_lr = trainer.optimizers[0].param_groups[0]["lr"]
        if current_lr < self.lr_threshold:
            print(f"\nLearning rate {current_lr} has reached below the threshold {self.lr_threshold}. Stopping training.")
            trainer.should_stop = True


class StopTrainingOnIncreasingLoss(pl.Callback):
    def __init__(self, patience=5, eps=1e-4):
        super().__init__()
        self.patience = patience
        self.best_loss = float("inf")
        self.wait = 0
        self.eps = eps  # Tolerance for relative floating-point comparison

    def on_train_epoch_end(self, trainer, pl_module):
        current_loss = trainer.callback_metrics["train_loss"].item()
        # Inspiration from ReduceLROnPlateau pytorch source code for relative thresholding
        rel_epsilon = 1.0 - self.eps
        if current_loss < self.best_loss * rel_epsilon:
            self.best_loss = current_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.wait = 0
                self.best_loss = float("inf")
                print("\nTraining stop decreasing for {} epochs. Stopping training.".format(self.patience))
                trainer.should_stop = True
