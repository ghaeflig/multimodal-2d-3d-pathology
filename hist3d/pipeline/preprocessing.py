import sys

sys.path.append("../../")

import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import ot
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, gaussian_filter1d, sobel
from skimage.exposure import match_histograms
from skimage.metrics import structural_similarity as ssim
from skimage.transform import radon

from hist3d.helper.utils import microct_intensity, save_json
from hist3d.model.foundation_model import DinoV3
from hist3d.registration.dataset import RegistrationDataset


class PreprocessingPipeline:
    def __init__(
        self,
        sample,
        downsampling_factor=3,
        volume_fraction_metric=1.0,
        segment_microct=False,
        add_sobel=False,
        dino_model_weights="facebook/dinov3-vits16plus-pretrain-lvd1689m",
        dino_resize_size=512,
        filter_microct=None,  # Options: None, "median", "gaussian", "bilateral", "curvature_flow"
        filter_params={},  # Dict with filter-specific parameters
        metric_weights={"radon": 0.3, "mi": 0.2, "ssim": 0.1, "dino_cls": 0.1, "dino_patches": 0.3},
        agg_method="median",
        reembedded_data=False,
    ):
        """Preprocessing pipeline: identify the closest z slice of the H&E in the micro-CT volume and try to infer the initial alignement.

        Args:
            sample (hist3d.sample.Sample): Data sample containing H&E slide and microCT volume.
            downsampling_factor (int, optional): Downsampling factor of the data from the microCT resolution. Defaults to 3.
            volume_fraction_metric (float, optional): Fraction of the full micro-CT volume being analyzed. Defaults to 0.5.
            segment_microct (bool, optional): If while-condtionned otsu segmentation slice by slice is performed. Defaults to False.
            add_sobel (bool, optional): Perform sobel gradient on the images before NCC and Radon NCC metric. Defaults to False.
            dino_model_weights (str, optional): Name of the dinoV3 weights. Defaults to "facebook/dinov3-vits16plus-pretrain-lvd1689m".
            threshold_intensity_ct (int, optional): Threshold for the micro-CT intensity: what is below is changed into the median intensity of the rest of the pixels. It can be None. Defaults to 75.
            filter_microct (str, optional): Filter apply to the micro-CT volume. Defaults to None.
            filter_params (dict, optional): Parameters for the filter. Defaults to {}.
            metric_weights (dict, optional): Weights for each metric in the ensemble voting. Defaults to {"radon": 0.3, "mi": 0.2, "ssim": 0.1, "dino_cls": 0.1, "dino_patches": 0.3}.
            agg_method (str, optional): Method to aggregate the best z-index from each metric. Defaults to "median". If "sum", the whole list of metric are added together and the argmax is taken.
            reembedded_data (bool, optional): If the data was reembedded. The preprocessing is changed accordingly. Defaults to False.
        """
        self.sample = sample
        self.folder = os.path.join(self.sample.result_folder, "preprocessing")
        os.makedirs(self.folder, exist_ok=True)
        self.downsampling_factor = downsampling_factor
        self.volume_fraction_metric = volume_fraction_metric
        self.segment_microct = segment_microct
        self.add_sobel = add_sobel
        self.dino_model_weights = dino_model_weights
        self.dino_resize_size = dino_resize_size
        # 115 on the legacy air=0 / paraffin=100 scale, i.e. 1.15x paraffin, converted onto the
        # calibrated scale the volume is stored on.
        self.threshold_intensity_ct = microct_intensity(115)
        self.filter_microct = filter_microct
        self.filter_params = filter_params or {}
        self.metric_weights = metric_weights
        self.agg_method = agg_method
        self.reembedded_data = reembedded_data

    def run(self, reset_data=False):
        # Check if preprocessing already done
        if (
            self.sample.he_slide.params.get("preprocessing", {}).get("matched_z")
            is not None
            # and (self.sample.microct_volume.params.get("z", {}).get("orientation")).get("flip") is not None
        ):
            print("Preprocessing already done, skipping...")
            return {}

        start_time = time.time()
        if self.reembedded_data:
            self.prepare_reembedded_data()
        else:
            self.prepare_data()

        metrics = self.metric_pipeline()
        end_time = time.time()
        print("Time for preprocessing pipeline: {:.2f} seconds".format(end_time - start_time))
        if reset_data:
            self.sample.microct_volume.reset_data()
            self.sample.he_slide.data = None
            if self.sample.microct_volume.z_orientation == -1:
                reverse_z_idx = self.sample.microct_volume.data.GetSize()[2] - self.sample.he_slide.params["preprocessing"]["matched_z"] - 1
                self.sample.he_slide.update_params({"matched_z": reverse_z_idx}, base_dict=self.sample.he_slide.params["preprocessing"])
        return metrics

    def prepare_reembedded_data(self):
        """Prepare the reembedded data for the metric pipeline"""
        # Take a margin around the slide range to avoid cutting important structures
        margin_after = int(
            0.05 / self.sample.microct_volume.data.GetSpacing()[2]
        )  # if s = 0.01 mm then 0.05 mm corresponds to 5 slides, if s = 0.005 mm then 10 slides, etc.
        margin_before = int(
            0.3 / self.sample.microct_volume.data.GetSpacing()[2]
        )  # if s = 0.01 mm then 0.2 mm corresponds to 30 slides, if s = 0.005 mm then 60 slides, etc.

        guessed_slide = self.sample.microct_volume.guess_matching_slide()

        # Add margin to the current slide to be sure to have a slide with all the tissue
        self.sample.microct_volume.set_current_slide(
            guessed_slide + margin_after
            if guessed_slide < (self.sample.microct_volume.data.GetSize()[2] // 2)
            else guessed_slide - margin_after
        )  # to avoid taking a slide with too much background if the guess is at the end of the volume

        if guessed_slide <= (self.sample.microct_volume.data.GetSize()[2] // 2):
            print(
                "Guessed slide: {}, taking range [{}, {}]".format(
                    guessed_slide, guessed_slide - margin_before, guessed_slide + margin_after
                )
            )
            self.microct_z_range = [
                max(guessed_slide - margin_before, 0),
                min(guessed_slide + margin_after + 1, self.sample.microct_volume.data.GetSize()[2]),
            ]
        else:
            print(
                "Guessed slide: {}, taking range [{}, {}]".format(
                    guessed_slide, guessed_slide - margin_after, guessed_slide + margin_before
                )
            )
            self.microct_z_range = [
                max(guessed_slide - margin_after, 0),
                min(guessed_slide + margin_before + 1, self.sample.microct_volume.data.GetSize()[2]),
            ]

        # To always have the matching H&E on top
        do_flip = guessed_slide > (self.sample.microct_volume.data.GetSize()[2] // 2)
        self.sample.microct_volume.z_orientation = -1 if do_flip else 0
        self.sample.microct_volume.update_params({"orientation": {"flip": do_flip}}, base_dict=self.sample.microct_volume.params["z"])

        self.sample.microct_volume.data = self.sample.microct_volume.data[:, :, self.microct_z_range[0] : self.microct_z_range[1]]

        # Apply volume filtering before any other processing
        if self.filter_microct is not None:
            self.sample.microct_volume.data = self.sample.microct_volume.apply_volume_filter(self.filter_microct, self.filter_params)

        # Rescale intensity of the microCT slide
        self.sample.microct_volume.current_slide.data = self.sample.microct_volume.current_slide.rescale_intensity(
            output_min=0, output_max=255
        )

        # Align resolution
        resolution_um = (np.array(self.sample.microct_volume.data.GetSpacing()) * 1e3)[0:2]
        self.sample.he_slide.set_simpleitk_data(
            resolution_um=resolution_um,
            pixel_id_type=self.sample.microct_volume.data.GetPixelID(),
            method_closest_resolution="higher",
            resize_to_resolution_um=False,
            segmentation_kernel_size=None,
        )

        # Align the resolution: H&E slide to microCT resolution
        self.sample.he_slide.data = self.sample.he_slide.resample_data(
            new_size=None,
            new_spacing=self.sample.microct_volume.current_slide.data.GetSpacing(),
            padding_value=0,
            adapt_landmarks=True,
        )

        # Crop the data based on annotation
        # Use annotation mask for the 90 rotation but then for the matching it is better to use otsu on the H&E to have more details about the surrounding tissues
        temp_segmented_data = self.sample.he_slide.otsu_segmentation()
        mask = sitk.GetArrayFromImage(temp_segmented_data) > 0
        # TODO: add another crop option based on the mask if no annotation
        if self.sample.he_slide.annotation is not None:
            self.sample.he_slide.segmentation_from_annotation(crop_background=True, segment_data=True)
            mask = sitk.GetArrayFromImage(self.sample.he_slide.data) > 0

        he_np = sitk.GetArrayFromImage(self.sample.he_slide.data)
        fraction_slide_0 = (he_np == 0).sum() / he_np.size
        del he_np
        print("Percentage of background in whole block H&E slide: {:.2f}%".format(fraction_slide_0 * 100))

        self.sample.he_slide.data = temp_segmented_data

        self.sample.microct_volume.current_slide.segmentation(fraction_slide_0=fraction_slide_0)

        # Control if 90 degrees rotation is needed
        # Inital alignement guesser works but it is to save vRAM by decreasing padding
        mask_reference = self.sample.microct_volume.current_slide.remove_mask_borders(fraction_border=0.05)
        self.sample.he_slide.data = self.sample.he_slide.rotate_data_with_reference_with_mask(
            self.sample.microct_volume.current_slide.data,
            threshold=0.05,
            clockwise=False,
            opening_radius=3,
            mask_reference=mask_reference,
            mask=mask,
        )

        self.align_sizes()

        if not self.segment_microct and self.threshold_intensity_ct is not None:
            self.sample.microct_volume.data[self.sample.microct_volume.data < self.threshold_intensity_ct] = 0
            arr = sitk.GetArrayFromImage(self.sample.microct_volume.data)
            non_0_pixels = arr[arr != 0]
            self.sample.microct_volume.data[self.sample.microct_volume.data == 0] = float(np.median(non_0_pixels))
            del arr

        if self.sample.he_slide.debug:
            fig, ax = plt.subplots(ncols=2, figsize=(10, 5))
            ax[0].imshow(sitk.GetArrayFromImage(self.sample.he_slide.data), cmap="gray")
            ax[0].set_title("Prepared H&E slide")
            ax[1].imshow(sitk.GetArrayFromImage(self.sample.microct_volume.current_slide.data), cmap="gray")
            ax[1].set_title("Prepared microCT slide")
            plt.show()

    def prepare_data(self):
        """Prepare the data for the metric pipeline"""

        self.sample.microct_volume.set_slide_to_discard(axis=2)

        slide_range = self.sample.microct_volume.get_slide_range_to_keep(axis=2)

        # Get slide at the begining with a lot of tissue for better segmentation
        self.sample.microct_volume.set_current_slide(slide_range[0])

        # Take a margin around the slide range to avoid cutting important structures
        margin = 10
        self.microct_z_range = [
            max(slide_range[0] - margin, 0),
            min(slide_range[1] + margin + 1, self.sample.microct_volume.data.GetSize()[2]),
        ]

        self.sample.microct_volume.data = self.sample.microct_volume.data[:, :, self.microct_z_range[0] : self.microct_z_range[1]]

        # Apply volume filtering before any other processing
        if self.filter_microct is not None:
            self.sample.microct_volume.data = self.sample.microct_volume.apply_volume_filter(self.filter_microct, self.filter_params)

        # Rescale intensity of the microCT slide
        self.sample.microct_volume.current_slide.data = self.sample.microct_volume.current_slide.rescale_intensity(
            output_min=0, output_max=255
        )

        # Align resolution
        resolution_um = (np.array(self.sample.microct_volume.data.GetSpacing()) * 1e3)[0:2]
        self.sample.he_slide.set_simpleitk_data(
            resolution_um=resolution_um,
            pixel_id_type=self.sample.microct_volume.data.GetPixelID(),
            method_closest_resolution="higher",
            resize_to_resolution_um=False,
            segmentation_kernel_size=None,
        )

        # Align the resolution: H&E slide to microCT resolution
        self.sample.he_slide.data = self.sample.he_slide.resample_data(
            new_size=None,
            new_spacing=self.sample.microct_volume.current_slide.data.GetSpacing(),
            padding_value=0,
            adapt_landmarks=True,
        )

        # Crop the data based on annotation
        # TODO: add another crop option based on the mask if no annotation
        if self.sample.he_slide.annotation is not None:
            self.sample.he_slide.segmentation_from_annotation(crop_background=True, segment_data=True)
        else:
            self.sample.he_slide.data = self.sample.he_slide.otsu_segmentation()

        he_np = sitk.GetArrayFromImage(self.sample.he_slide.data)
        fraction_slide_0 = (he_np == 0).sum() / he_np.size
        del he_np
        print("Percentage of background in whole block H&E slide: {:.2f}%".format(fraction_slide_0 * 100))

        self.sample.microct_volume.current_slide.segmentation(fraction_slide_0=fraction_slide_0)

        # Control if 90 degrees rotation is needed
        # Inital alignement guesser works but it is to save vRAM by decreasing padding
        mask_reference = self.sample.microct_volume.current_slide.remove_mask_borders(fraction_border=0.05)
        self.sample.he_slide.data = self.sample.he_slide.rotate_data_with_reference_with_mask(
            self.sample.microct_volume.current_slide.data, threshold=0.05, clockwise=False, opening_radius=3, mask_reference=mask_reference
        )

        self.align_sizes()

        if not self.segment_microct and self.threshold_intensity_ct is not None:
            self.sample.microct_volume.data[self.sample.microct_volume.data < self.threshold_intensity_ct] = 0
            arr = sitk.GetArrayFromImage(self.sample.microct_volume.data)
            non_0_pixels = arr[arr != 0]
            self.sample.microct_volume.data[self.sample.microct_volume.data == 0] = float(np.median(non_0_pixels))
            del arr

        if self.sample.he_slide.debug:
            fig, ax = plt.subplots(ncols=2, figsize=(10, 5))
            ax[0].imshow(sitk.GetArrayFromImage(self.sample.he_slide.data), cmap="gray")
            ax[0].set_title("Prepared H&E slide")
            ax[1].imshow(sitk.GetArrayFromImage(self.sample.microct_volume.current_slide.data), cmap="gray")
            ax[1].set_title("Prepared microCT slide")
            plt.show()

    def align_sizes(self):
        """Pad H&E and microCT images to have the same size for registration."""
        he = sitk.GetArrayFromImage(self.sample.he_slide.data)
        ct = sitk.GetArrayFromImage(self.sample.microct_volume.current_slide.data)

        reg_dataset = RegistrationDataset(fixed_img=ct, moving_img=he)
        _ = reg_dataset.align_images_with_padding(fixed_img=ct, moving_img=he)

        # TODO: Maybe pad with median or mean value instead of 0?
        padding_ct = reg_dataset.fixed_pad[::-1]
        padding_he = reg_dataset.moving_pad[::-1]
        self.sample.he_slide.data = self.sample.he_slide.pad_image(
            padding=padding_he, pad_value=0
        )  # 0 because background is 0 after segmentation

        padding_ct = reg_dataset.fixed_pad[::-1]
        self.sample.microct_volume.data = self.sample.microct_volume.pad_image(
            padding=padding_ct, pad_value=0
        )  # 0 because what is < threshold will be changed into median
        # Reset current slide after padding
        self.sample.microct_volume.set_current_slide(self.sample.microct_volume.data.GetSize()[2] // 2)

    def segment_microct_slices(self, data):
        """Segment micro-CT slices based on while-conditionned Otsu thresholding."""
        start = time.time()
        self.sample.microct_volume.debug = False
        for i in range(data.GetSize()[2]):
            self.sample.microct_volume.set_current_slide(i)
            self.sample.microct_volume.current_slide.segmentation()
            data[:, :, i] = self.sample.microct_volume.current_slide.data
        end = time.time()
        self.sample.microct_volume.debug = self.sample.he_slide.debug
        print("Segmented microCT slices in {:.2f} seconds".format(end - start))
        return data

    def compute_ncc(self, he, ct, add_sobel=False):
        """Normalized Cross-Correlation - Best for different modalities

        Args:
            he (np.ndarray): H&E image.
            ct (np.ndarray): Miroc-CT slice image.
            add_sobel (bool, optional): Wheter to apply sobel gradient on the image before computing the metric. Defaults to False.

        Returns:
            float: NCC value
        """
        if add_sobel:
            he = self.sobel_gradient(he)
            ct = self.sobel_gradient(ct)

        he_norm = (he - np.mean(he)) / (np.std(he) + 1e-8)
        ct_norm = (ct - np.mean(ct)) / (np.std(ct) + 1e-8)
        ncc = np.mean(he_norm * ct_norm)
        return float(ncc)  # Higher is better, range [-1, 1]

    @staticmethod
    def compute_mutual_information(he, ct, bins=256):
        """Mutual Information - Best for multi-modal alignment

        Args:
            he (np.ndarray): H&E image.
            ct (np.ndarray): Miroc-CT slice image.
            bins (int, optional): Number of bins. Defaults to 256.

        Returns:
            float: mutual information value
        """
        hist_2d, _, _ = np.histogram2d(he.ravel(), ct.ravel(), bins=bins)

        # Convert to probabilities
        pxy = hist_2d / float(np.sum(hist_2d))
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)

        # Compute MI
        px_py = px[:, None] * py[None, :]
        nzs = pxy > 0  # Non-zero elements
        mi = np.sum(pxy[nzs] * np.log(pxy[nzs] / px_py[nzs]))

        return float(mi)

    @staticmethod
    def compute_ssim(he, ct):
        """SSIM - Good for structural similarity

        Args:
            he (np.ndarray): H&E image.
            ct (np.ndarray): Miroc-CT slice image.

        Returns:
            float: SSIM value.
        """
        # Convert to same range [0, 255]
        he_norm = ((he - he.min()) / (he.max() - he.min()) * 255).astype(np.uint8)
        ct_norm = ((ct - ct.min()) / (ct.max() - ct.min()) * 255).astype(np.uint8)

        score = ssim(he_norm, ct_norm, data_range=255)
        return float(score)  # Higher is better, range [0, 1]

    @staticmethod
    def _normalize_01(img):
        """Normalize image to [0, 1] with safe handling of constant images."""
        img = img.astype(np.float32)
        min_val = float(np.min(img))
        max_val = float(np.max(img))
        if max_val - min_val < 1e-8:
            return np.zeros_like(img, dtype=np.float32)
        return (img - min_val) / (max_val - min_val)

    @staticmethod
    def _mask_bounding_box(mask):
        """Return (y0, y1, x0, x1) of True region in mask, else None."""
        ys, xs = np.where(mask)
        if ys.size == 0:
            return None
        return int(ys.min()), int(ys.max() + 1), int(xs.min()), int(xs.max() + 1)

    @staticmethod
    def compute_masked_mutual_information(he, ct, mask, bins=128, min_pixels=400):
        """Mutual information computed only inside mask."""
        mask = mask.astype(bool)
        if int(np.sum(mask)) < min_pixels:
            return 0.0

        he_vec = he[mask].ravel()
        ct_vec = ct[mask].ravel()

        hist_2d, _, _ = np.histogram2d(he_vec, ct_vec, bins=bins)
        pxy = hist_2d / (float(np.sum(hist_2d)) + 1e-12)
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)

        px_py = px[:, None] * py[None, :]
        nzs = pxy > 0
        mi = np.sum(pxy[nzs] * np.log((pxy[nzs] + 1e-12) / (px_py[nzs] + 1e-12)))
        return float(mi)

    @staticmethod
    def compute_masked_ssim(he, ct, mask, min_pixels=400):
        """SSIM map averaged only inside mask ROI."""
        mask = mask.astype(bool)
        if int(np.sum(mask)) < min_pixels:
            return 0.0

        bbox = PreprocessingPipeline._mask_bounding_box(mask)
        if bbox is None:
            return 0.0
        y0, y1, x0, x1 = bbox

        he_crop = PreprocessingPipeline._normalize_01(he[y0:y1, x0:x1])
        ct_crop = PreprocessingPipeline._normalize_01(ct[y0:y1, x0:x1])
        mask_crop = mask[y0:y1, x0:x1]

        _, ssim_map = ssim(he_crop, ct_crop, data_range=1.0, full=True)
        denom = int(np.sum(mask_crop))
        if denom < 1:
            return 0.0
        return float(np.sum(ssim_map * mask_crop) / denom)

    def compute_masked_radon_similarity(self, he, ct, mask, theta=None, add_sobel=False, min_pixels=400):
        """Radon NCC computed on masked ROI (cropped to mask bounding box)."""
        mask = mask.astype(bool)
        if int(np.sum(mask)) < min_pixels:
            return 0.0

        bbox = self._mask_bounding_box(mask)
        if bbox is None:
            return 0.0
        y0, y1, x0, x1 = bbox

        he_crop = self._normalize_01(he[y0:y1, x0:x1])
        ct_crop = self._normalize_01(ct[y0:y1, x0:x1])
        mask_crop = mask[y0:y1, x0:x1]

        # Set values outside ROI to 0 inside crop.
        he_crop = np.where(mask_crop, he_crop, 0.0)
        ct_crop = np.where(mask_crop, ct_crop, 0.0)

        if theta is None:
            theta = np.array([0, 45, 90, 135], dtype=np.float32)

        if add_sobel:
            he_crop = self.sobel_gradient(he_crop)
            ct_crop = self.sobel_gradient(ct_crop)

        he_radon = radon(he_crop, theta=theta, circle=False)
        ct_radon = radon(ct_crop, theta=theta, circle=False)

        he_radon = (he_radon - he_radon.mean()) / (he_radon.std() + 1e-8)
        ct_radon = (ct_radon - ct_radon.mean()) / (ct_radon.std() + 1e-8)
        return float(np.mean(he_radon * ct_radon))

    @staticmethod
    def highfreq_ratio(img, mask=None):
        """Ratio of high-frequency energy to total energy, optionally within a masked region."""
        img = img.astype(np.float32)

        # low-frequency version
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=5)

        # high-frequency component
        high = img - blur

        # restrict computation to masked region
        if mask is not None:
            high_vals = high[mask]
            img_vals = img[mask]
        else:
            high_vals = high
            img_vals = img

        hf_energy = np.var(high_vals)
        total_energy = np.var(img_vals)

        return hf_energy / (total_energy + 1e-8)

    @staticmethod
    def sobel_gradient(img):
        """Returns gradient magnitude using Sobel filters.

        Args:
            img (np.ndarray): An image.

        Returns:
            np.ndarray: The sobel gradient magnitude of the image.
        """
        img = img.astype(np.float32)

        gx = sobel(img, axis=1)  # horizontal edges
        gy = sobel(img, axis=0)  # vertical edges

        grad = np.hypot(gx, gy)
        return grad / (grad.max() + 1e-8)

    def radon_similarity(self, img_a, img_b, theta=None, add_sobel=False):
        """Rotation-invariant similarity using Radon transform.

        Args:
            he (np.ndarray): H&E image.
            ct (np.ndarray): Miroc-CT slice image.
            add_sobel (bool, optional): Wheter to apply sobel gradient on the image before computing the metric. Defaults to False.

        Returns:
            float: NCC between Radon profiles of the two images value.
        """
        if theta is None:
            theta = np.array([0, 90])  # sufficient for 0°, 180°, hflip, hflip+180°

        if add_sobel:
            img_a = self.sobel_gradient(img_a)
            img_b = self.sobel_gradient(img_b)

        # Radon transform (structural signature)
        Ra = radon(img_a, theta=theta, circle=False)
        Rb = radon(img_b, theta=theta, circle=False)

        # Normalize
        Ra = (Ra - Ra.mean()) / (Ra.std() + 1e-8)
        Rb = (Rb - Rb.mean()) / (Rb.std() + 1e-8)

        # NCC on radon domain → invariant to rotations & flips
        return float(np.mean(Ra * Rb))

    @staticmethod
    def feature_matching_similarity_score(imgA, imgB, n_features=4000, method="sift", min_matches=4):
        """Compute a metric usable to rank CT slices: RANSAC inlier count with feature matching.

        Args:
            imgA (np.ndarray): First image.
            imgB (np.ndarray): Second image.
            n_features (int, optional): Number of features for the detector. Defaults to 4000.
            method (str, optional): Detector name. Defaults to "sift".
            min_matches (int, optional): Minimum number of matches. Defaults to 4.

        Returns:
            float: feature matching similarity score.
        """
        method = method.lower()

        # --- Detector ---
        if method == "orb":
            detector = cv2.ORB_create(nfeatures=n_features)
        elif method == "akaze":
            detector = cv2.AKAZE_create(descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB, threshold=1e-4)
        elif method == "sift":
            detector = cv2.SIFT_create(nfeatures=n_features)
        else:
            raise ValueError(f"Unknown method: {method}")

        kpA, desA = detector.detectAndCompute(imgA, None)
        kpB, desB = detector.detectAndCompute(imgB, None)

        if desA is None or desB is None or len(kpA) < min_matches or len(kpB) < min_matches:
            return 0.0

        # --- Matching ---
        if method == "orb":
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(desA, desB)
        else:
            bf = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf.knnMatch(desA, desB, k=2)
            matches = []
            for pair in knn:
                if len(pair) == 2:  # Make sure we have 2 neighbors
                    m, n = pair
                    if m.distance < 0.75 * n.distance:
                        matches.append(m)

        if len(matches) < min_matches:
            return 0.0

        matches = sorted(matches, key=lambda x: x.distance)

        # Extract matched keypoint coordinates
        ptsA = np.float32([kpA[m.queryIdx].pt for m in matches])
        ptsB = np.float32([kpB[m.trainIdx].pt for m in matches])

        # --- RANSAC: map B → A (CT → H&E) ---
        # estimateAffine2D expects points as (N, 1, 2) or (N, 2)
        M, inliers = cv2.estimateAffine2D(
            ptsB,  # Source points (CT)
            ptsA,  # Destination points (H&E)
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99,
        )

        if inliers is None or M is None:
            return 0.0

        inliers = inliers.ravel().astype(bool)
        inlier_count = int(inliers.sum())

        if inlier_count < min_matches:
            return 0.0

        # --- Reprojection error ---
        ptsB_in = ptsB[inliers]
        ptsA_in = ptsA[inliers]

        # Apply affine transformation: [x', y'] = M @ [x, y, 1]
        ones = np.ones((ptsB_in.shape[0], 1))
        ptsB_homog = np.hstack([ptsB_in, ones])  # Shape: (N, 3)
        proj = (M @ ptsB_homog.T).T  # Shape: (N, 2)

        reproj_err = np.median(np.linalg.norm(proj - ptsA_in, axis=1))

        # --- Final score ---
        score = inlier_count / (1.0 + reproj_err)

        return float(score)

    @staticmethod
    def pad_to_square(img, pad_value=0):
        """
        Pad image to square shape with centered content.

        Args:
            img: Input image (2D numpy array)
            pad_value: Value to use for padding (default: 0)

        Returns:
            Padded square image
        """
        h, w = img.shape[:2]

        if h == w:
            return img

        # Calculate target size (larger dimension)
        target_size = max(h, w)

        # Calculate padding for each side
        pad_h = target_size - h
        pad_w = target_size - w

        # Center the padding
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        # Pad the image
        if len(img.shape) == 2:  # Grayscale
            padded = np.pad(img, ((top, bottom), (left, right)), mode="constant", constant_values=pad_value)
        else:  # RGB
            padded = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=pad_value)

        return padded

    def _ensure_dino_model(self):
        """Lazily load the DINOv3 model and its preprocessing transform."""
        if not hasattr(self, "_dino_model"):
            self._dino_model = DinoV3(self.dino_model_weights)
            self._dino_model_loaded = self._dino_model.load()
            self._dino_model_loaded.eval()
            self._dino_transform = self._dino_model.make_transform(resize_size=self.dino_resize_size)

    def _dino_preprocess(self, img, pad="median"):
        """Pad to square, convert to RGB and apply the DINOv3 transform (returns a CHW tensor)."""
        # Pad to square with median value (better than 0 for avoiding artificial edges)
        if pad == "median":
            pad_value = int(np.median(img))
        elif isinstance(pad, (int, float)):
            pad_value = pad
        else:
            raise ValueError(f"Unknown pad value: {pad}")
        img_square = self.pad_to_square(img, pad_value=pad_value)

        # Convert grayscale to RGB
        img_rgb = np.stack([img_square, img_square, img_square], axis=-1).astype(np.uint8)

        return self._dino_transform(img_rgb)

    def get_dino_features_batched(self, imgs, pad="median", batch_size=32):
        """Extract DINOv3 features for many images at once (single batched forward per chunk).

        Args:
            imgs (list[np.ndarray]): Grayscale images (same H, W).
            pad (str|int|float): Padding strategy passed to ``_dino_preprocess``.
            batch_size (int): Number of images per forward pass.

        Returns:
            torch.Tensor: ``last_hidden_state`` of shape (N, T, D) on the model device.
        """
        self._ensure_dino_model()

        tensors = [self._dino_preprocess(img, pad=pad) for img in imgs]
        batch = torch.stack(tensors)

        outputs = []
        with torch.no_grad():
            for k in range(0, batch.shape[0], batch_size):
                chunk = batch[k : k + batch_size].to(self._dino_model.device)
                outputs.append(self._dino_model_loaded(chunk).last_hidden_state)

        return torch.cat(outputs, dim=0)  # (N, T, D)

    def _dino_scores_from_lhs(self, he_lhs, ct_lhs):
        """Compute DINO CLS / patch / sinkhorn similarities from precomputed last_hidden_state tensors.

        Args:
            he_lhs (torch.Tensor): H&E tokens (T, D).
            ct_lhs (torch.Tensor): Micro-CT tokens (T, D).

        Returns:
            float, float, float|None: CLS cosine, patch cosine and (optional) sinkhorn similarity.
        """
        # Calculate expected number of spatial patches (matches dino_similarity indexing exactly)
        target_size = (self._dino_transform.transforms[1].size[0], self._dino_transform.transforms[1].size[1])
        patch_size = 16  # DINOv3 patch size
        num_patches = (target_size[0] // patch_size) * (target_size[1] // patch_size)

        he_cls = he_lhs[0:1, :]  # CLS token (1, D)
        ct_cls = ct_lhs[0:1, :]
        cosine_sim_cls = F.cosine_similarity(he_cls, ct_cls, dim=1)

        he_features_patches = he_lhs[1 : 1 + num_patches, :]
        ct_features_patches = ct_lhs[1 : 1 + num_patches, :]

        he_tok = F.normalize(he_features_patches, dim=1)
        ct_tok = F.normalize(ct_features_patches, dim=1)
        sim_matrix = he_tok @ ct_tok.T
        max_per_he = sim_matrix.max(dim=1).values
        max_per_ct = sim_matrix.max(dim=0).values
        cosine_sim_patches = 0.5 * (max_per_he.mean() + max_per_ct.mean())

        if "dino_sinkhorn" in self.metric_weights:
            sinkhorn_sim = self.dino_sinkhorn_similarity(he_features_patches, ct_features_patches, reg=0.05)
        else:
            sinkhorn_sim = None

        return float(cosine_sim_cls.item()), float(cosine_sim_patches.item()), float(sinkhorn_sim) if sinkhorn_sim is not None else None

    @staticmethod
    def dino_sinkhorn_similarity(he_tok, ct_tok, reg=0.05):
        """Sinkhorn similarity between the H&E and micro-CT patches token of the dinoV3 features.

        Args:
            he_tok (torch.Tensor): H&E tokens (N, D).
            ct_tok (torch.Tensor): Micro-CT tokens (M, D).
            reg (float, optional): Reg coefficient. Defaults to 0.05.

        Returns:
            float: DINO Sinkhorn similarity score.
        """
        # he_tok: (N, D), ct_tok: (M, D), already normalized
        he_tok = F.normalize(he_tok, dim=1)
        ct_tok = F.normalize(ct_tok, dim=1)

        # Uniform weights
        a = torch.ones(he_tok.shape[0], device=he_tok.device) / he_tok.shape[0]
        b = torch.ones(ct_tok.shape[0], device=ct_tok.device) / ct_tok.shape[0]

        # Cost matrix
        C = 1 - he_tok @ ct_tok.T  # cosine distance

        # Sinkhorn
        dist = ot.sinkhorn2(a.detach().cpu().numpy(), b.detach().cpu().numpy(), C.detach().cpu().numpy(), reg=reg)

        return -float(dist)  # higher = more similar

    @staticmethod
    def get_most_similar_slide_index(metric_list, neighborhood=5):
        """Get the slide index with the highest metric value after smoothing.

        Args:
            metric_list (list): List of metric values for each slide.
            neighborhood (int, optional): Kernel size to compute the neighbourhood mean. Defaults to 5.

        Returns:
            int, float, float, float: the index of the most similar slide, the max value, the mean value in the neighborhood, and a confidence score.
        """
        metric_list = np.array(metric_list)
        metric_smooth = gaussian_filter1d(metric_list, sigma=0.5)

        argmax_idx = np.argmax(metric_smooth)
        max_value = metric_smooth[argmax_idx]

        mean_neighbor_value = np.mean(
            metric_smooth[max(0, argmax_idx - neighborhood) : min(len(metric_smooth), argmax_idx + neighborhood + 1)]
        )

        # Basic peak confidence
        confidence = (max_value - np.median(metric_smooth)) / (np.std(metric_smooth) + 1e-8)

        print(f"Argmax index (excluding discarded slides): {argmax_idx}")
        print(f"Max value: {max_value}")
        print(f"Mean value in neighborhood (+/- {neighborhood}): {mean_neighbor_value}")

        return int(argmax_idx), float(max_value), float(mean_neighbor_value), float(confidence)

    def _prepare_ct_cache(self, ct, he_reference):
        """Precompute orientation-invariant CT-side data once (reused across the 4 H&E orientations).

        The CT slices, their histogram-matched versions and their DINO features do not depend on
        the H&E orientation (a flip/rotation leaves the H&E histogram unchanged), so computing them
        a single time avoids ~4x of redundant work.

        Args:
            ct (np.ndarray): Micro-CT volume (Z, H, W).
            he_reference (np.ndarray): Any H&E orientation (used only as histogram-matching reference).
        """
        n_slices = int(ct.shape[0] * self.volume_fraction_metric)
        need_match = any(m in self.metric_weights for m in ["ncc", "ssim", "radon", "feature_match"])
        need_dino = any(m in self.metric_weights for m in ["dino_cls", "dino_patches", "dino_sinkhorn"])

        slices = []
        matched = []
        for i in range(n_slices):
            ct_slice = ct[i, :, :]

            # Rescale 0-255
            ct_slice = ((ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min()) * 255).astype(np.uint8)
            ct_slice = gaussian_filter(ct_slice, sigma=1.0)
            slices.append(ct_slice)

            # Histogram matching reference is the H&E; identical for every orientation.
            matched.append(match_histograms(ct_slice, he_reference, channel_axis=None) if need_match else None)

        # Batched DINO features for all CT slices at once.
        dino_lhs = self.get_dino_features_batched(slices, pad=0 if self.segment_microct else "median") if need_dino else None

        self._ct_cache = {"slices": slices, "matched": matched, "dino_lhs": dino_lhs, "n_slices": n_slices}

    def compute_metrics(self, he, ct):
        """Compute all the metric between an H&E and all the selected micro-CT slices.

        Args:
            he (np.ndarray): H&E image.
            ct (np.ndarray): Micro-CT volume.

        Returns:
            dict: Dictionnary with all the metrics.
        """
        # Initialize lists only for metrics in metric_weights
        metric_lists = {metric_name: [] for metric_name in self.metric_weights.keys()}

        # Build the orientation-invariant CT cache once (lazily, for standalone calls).
        if getattr(self, "_ct_cache", None) is None:
            self._prepare_ct_cache(ct, he_reference=he)
        cache = self._ct_cache

        # Pre-compute H&E features for DINO if needed (depends on orientation, so once per call).
        need_dino = any(m in self.metric_weights for m in ["dino_cls", "dino_patches", "dino_sinkhorn"])
        he_dino_lhs = self.get_dino_features_batched([he], pad=0)[0] if need_dino else None

        for i in range(cache["n_slices"]):
            ct_slice = cache["slices"][i]
            ct_matched = cache["matched"][i]

            # Compute each metric only if in metric_weights
            if "ncc" in self.metric_weights:
                metric_lists["ncc"].append(self.compute_ncc(he, ct_matched, add_sobel=self.add_sobel))

            if "mi" in self.metric_weights:
                metric_lists["mi"].append(self.compute_mutual_information(he, ct_slice))

            if "ssim" in self.metric_weights:
                metric_lists["ssim"].append(self.compute_ssim(he, ct_matched))

            if "radon" in self.metric_weights:
                metric_lists["radon"].append(self.radon_similarity(he, ct_matched, add_sobel=self.add_sobel))

            if "feature_match" in self.metric_weights:
                score = self.feature_matching_similarity_score(he, ct_matched, n_features=4000, method="sift", min_matches=4)
                metric_lists["feature_match"].append(score)

            if need_dino:
                dino_cls, dino_patches, dino_sinkhorn = self._dino_scores_from_lhs(he_dino_lhs, cache["dino_lhs"][i])
                if "dino_cls" in self.metric_weights:
                    metric_lists["dino_cls"].append(dino_cls)
                if "dino_patches" in self.metric_weights:
                    metric_lists["dino_patches"].append(dino_patches)
                if "dino_sinkhorn" in self.metric_weights:
                    metric_lists["dino_sinkhorn"].append(dino_sinkhorn)

        # Return only computed metrics
        all_metrics = {name: {"values": values} for name, values in metric_lists.items()}

        # Weighted sum of all metrics
        metrics_sum = np.zeros_like(next(iter(metric_lists.values())))
        for key, weight in self.metric_weights.items():
            metric = np.array(all_metrics[key]["values"])
            if key in ["ncc", "ssim", "radon", "dino_cls", "dino_patches", "dino_sinkhorn"]:
                metric[metric < 0] = 0  # Since all these metrics are >=0 in our case
            elif key == "mi":
                metric[metric > 1] = 1  # Since MI here never above 1
            else:  # feature_match
                # Normalize inlier count (typically 0-1000 range)
                metric = metric / 1000.0
                metric[metric > 1] = 1
            metrics_sum += weight * metric
        all_metrics["sum"] = {"values": metrics_sum.tolist()}

        return all_metrics

    @staticmethod
    def get_confidence_orientation_metric(all_scores):
        """Get confidence stastics for orientation comparison. all_scores is a short list.

        Args:
            all_scores (list): List of one score for each orientation.

        Returns:
            dict: Dict of confidence metrics.
        """
        all_scores = list(all_scores)

        # Calculate confidence metrics
        sorted_scores = sorted(all_scores, reverse=True)
        best_score = sorted_scores[0]
        second_best_score = sorted_scores[1] if len(sorted_scores) > 1 else 0

        # Margin: difference between best and second-best
        margin = best_score - second_best_score

        # Standard deviation of all scores
        scores_array = np.array(all_scores)
        std_scores = np.std(scores_array)
        median_scores = np.median(scores_array)

        # Normalized confidence: combines margin and how far best is from mean
        # Range roughly [0, 1], higher = more confident
        confidence = margin / (std_scores + 1e-8)
        relative_strength = (best_score - median_scores) / (median_scores + 1e-8)

        confidence_metrics = {
            "margin": float(margin),
            "std_scores": float(std_scores),
            "confidence": float(confidence),
            "relative_strength": float(relative_strength),
            "best_score": float(best_score),
            "second_best_score": float(second_best_score),
            "all_scores": all_scores,
        }
        return confidence_metrics

    def get_ensemble_matched_z(self, all_metrics, best_orientation):
        """
        Use all the metrics to get an ensemble-based best z-index.

        Args:
            all_metrics: Dictionary with all metrics for each orientation.
            best_orientation: The best orientation based on the sum metric.

        Returns:
            int: Best z-index
        """
        best_z_idx_list = []
        for metric_name in self.metric_weights.keys():
            best_z_idx_list.append(all_metrics[best_orientation]["metrics"][metric_name]["argmax_idx"])

        if self.agg_method == "median":
            best_z_idx = int(np.median(best_z_idx_list))
        elif self.agg_method == "mean":
            best_z_idx = int(np.mean(best_z_idx_list))
        elif self.agg_method == "sum":
            best_z_idx = all_metrics[best_orientation]["metrics"][metric_name]["argmax_idx"]

        return best_z_idx

    def metric_pipeline(self):
        """Metric pipeline to find the best matching micro-CT slice for the H&E slide.

        Returns:
            dict: Dictionnary with all the metrics and best slice predictions.
        """
        if self.downsampling_factor > 1:
            new_size = [int(dim / self.downsampling_factor) for dim in self.sample.he_slide.data.GetSize()]
            resampled_he = self.sample.he_slide.resample_data(new_size=new_size)
            new_size.append(self.sample.microct_volume.data.GetSize()[2])
            resampled_ct = self.sample.microct_volume.resample_data(new_size=new_size)
        else:
            resampled_he = self.sample.he_slide.data
            resampled_ct = self.sample.microct_volume.data

        if self.segment_microct:
            resampled_ct = self.segment_microct_slices(resampled_ct)
            if self.sample.microct_volume.debug:
                self.sample.microct_volume.launch_napari(img=resampled_ct)

        he = sitk.GetArrayFromImage(resampled_he)
        he = gaussian_filter(he, sigma=1.0)
        # match_histograms picks its code path from the source (uint8 CT slices) and then runs
        # np.bincount on this reference, which requires an integer dtype. Resampling can yield a
        # float32 H&E, so cast back to uint8 (grayscale H&E is already in the 0-255 range).
        he = he.astype(np.uint8)
        he_180 = np.rot90(he, k=2)
        he_hflip = np.fliplr(he)
        he_both = np.fliplr(np.rot90(he, k=2))
        he_images = {"raw": he, "180": he_180, "hflip": he_hflip, "180_hflip": he_both}

        # Precompute orientation-invariant CT-side data (slices, histogram match, DINO features) once.
        # The H&E histogram is unchanged by flips/rotations, so this is identical for every orientation.
        ct_arr = sitk.GetArrayFromImage(resampled_ct)
        self._ct_cache = None
        self._prepare_ct_cache(ct_arr, he_reference=he)

        # Determine number of subplots based on metrics to compute
        metric_name_list = list(self.metric_weights.keys())
        metric_name_list.append("sum")

        num_metrics = len(metric_name_list)
        all_metrics = {}

        fig, ax = plt.subplots(nrows=len(he_images), ncols=num_metrics, figsize=(4 * num_metrics + 4, 20), layout="constrained")

        # Handle case where there's only one metric (ax won't be 2D)
        if num_metrics == 1:
            ax = ax.reshape(-1, 1)

        for i, (key, he_img) in enumerate(he_images.items()):
            print("Computing metrics for orientation: {}".format(key))
            current_metrics = self.compute_metrics(he_img, ct_arr)
            all_metrics[key] = {"metrics": current_metrics}

            # Plot only computed metrics
            for j, metric_name in enumerate(metric_name_list):
                ax[i, j].plot(current_metrics[metric_name]["values"])
                max_idx = np.argmax(current_metrics[metric_name]["values"])
                ax[i, j].set_title(f"{metric_name.upper()} {key}: max at {max_idx}")

        fig.suptitle("Microct z cropped range: {}-{}".format(self.microct_z_range[0], self.microct_z_range[1]))
        fig.supxlabel("MicroCT slice index")
        fig.supylabel("Metric value")
        plt.savefig(os.path.join(self.sample.result_folder, "preprocessing", "all_metrics_plot.pdf"), bbox_inches="tight")
        plt.close(fig)

        best_results = {}
        for metric_name in metric_name_list:
            best_mean_neighbor_value = -np.inf
            best_argmax = None
            best_orientation = None
            all_best_scores = []
            for key, metric_dict in all_metrics.items():
                argmax_idx, max_value, mean_neighbor_value, confidence = self.get_most_similar_slide_index(
                    metric_dict["metrics"][metric_name]["values"], neighborhood=5
                )
                all_best_scores.append(mean_neighbor_value)
                all_metrics[key]["metrics"][metric_name]["argmax_idx"] = int(argmax_idx)
                all_metrics[key]["metrics"][metric_name]["absolute_argmax_idx"] = int(argmax_idx) + self.microct_z_range[0]
                all_metrics[key]["metrics"][metric_name]["max_value"] = max_value
                all_metrics[key]["metrics"][metric_name]["mean_neighbor_value"] = mean_neighbor_value
                all_metrics[key]["metrics"][metric_name][
                    "confidence_peak"
                ] = confidence  # This confidence is the peak confidence for a given metric and orientation
                if mean_neighbor_value > best_mean_neighbor_value:
                    best_mean_neighbor_value = mean_neighbor_value
                    best_orientation = key
                    best_argmax = int(argmax_idx)

            best_results[metric_name] = {
                "orientation": best_orientation,
                "argmax_idx": best_argmax,
                "absolute_argmax_idx": best_argmax + self.microct_z_range[0],
                "confidence_orientation": self.get_confidence_orientation_metric(
                    all_best_scores
                ),  # This confidence is the ensemble confidence for a given metric across orientations
                "confidence_peak": all_metrics[best_orientation]["metrics"][metric_name]["confidence_peak"],
            }

        # Add ensemble-based prediction
        ensemble_orientation = best_results["sum"]["orientation"]
        ensemble_confidence_orientation = best_results["sum"]["confidence_orientation"]
        ensemble_z_idx = self.get_ensemble_matched_z(all_metrics, best_orientation)

        absolute_argmax_idx = int(ensemble_z_idx) + self.microct_z_range[0]
        best_results["ensemble"] = {
            "orientation": ensemble_orientation,
            "confidence_orientation": ensemble_confidence_orientation,
            "argmax_idx": int(ensemble_z_idx),
            "absolute_argmax_idx": absolute_argmax_idx,
            "confidence_peak": best_results["sum"]["confidence_peak"] if self.agg_method == "sum" else None,
        }

        all_metrics["best_results"] = best_results
        save_json(all_metrics, os.path.join(self.sample.result_folder, "preprocessing", "all_metrics.json"))

        self.sample.he_slide.params["preprocessing"] = {}
        initial_orientation = {
            "theta": np.pi if "180" in ensemble_orientation else 0.0,
            "horizontal_flip": -1.0 if "hflip" in ensemble_orientation else 1.0,
            "vertical_flip": -1.0 if "vflip" in ensemble_orientation else 1.0,
        }
        self.sample.he_slide.update_params(
            {
                "matched_z": best_results["ensemble"]["absolute_argmax_idx"],
                "initial_orientation": initial_orientation,
                "confidence_orientation": best_results["ensemble"]["confidence_orientation"]["confidence"],
                "confidence_peak": best_results["ensemble"]["confidence_peak"],
            },
            base_dict=self.sample.he_slide.params["preprocessing"],
        )

        # Save a visual check of H&E and selected matching CT slice.
        matched_relative_idx = int(best_results["ensemble"]["argmax_idx"])
        matched_absolute_idx = int(best_results["ensemble"]["absolute_argmax_idx"])
        selected_orientation = best_results["ensemble"]["orientation"]
        he_selected = he_images[selected_orientation]
        ct_volume_arr = sitk.GetArrayFromImage(resampled_ct)
        ct_matched = ct_volume_arr[matched_relative_idx, :, :]

        fig_match, ax_match = plt.subplots(ncols=2, figsize=(12, 6), layout="constrained")
        ax_match[0].imshow(he_selected, cmap="gray")
        ax_match[0].set_title(f"H&E ({selected_orientation})")
        ax_match[0].axis("off")

        ax_match[1].imshow(ct_matched, cmap="gray")
        ax_match[1].set_title(f"Matching CT slice (index: {matched_absolute_idx})")
        ax_match[1].axis("off")

        fig_match.suptitle("Plane matching")
        plt.savefig(os.path.join(self.sample.result_folder, "preprocessing", "plane_matching.pdf"), bbox_inches="tight")
        plt.close(fig_match)

        if self.volume_fraction_metric == 1 and not self.reembedded_data:
            # discarded slices so ensemble_z_idx is relative to microCT full volume
            do_flip = ensemble_z_idx > (self.sample.microct_volume.data.GetSize()[2] // 2)
            self.sample.microct_volume.z_orientation = -1 if do_flip else 0
            self.sample.microct_volume.update_params({"orientation": {"flip": do_flip}}, base_dict=self.sample.microct_volume.params["z"])

        return all_metrics
