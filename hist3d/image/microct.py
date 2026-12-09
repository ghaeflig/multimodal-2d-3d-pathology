import ast
import gc
import glob
import itertools
import json
import logging
import math
import os
import time
import warnings

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import seaborn as sns
import SimpleITK as sitk
import torch
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
    uniform_filter,
    zoom,
)
from scipy.signal import find_peaks
from skimage.exposure import match_histograms

from hist3d.helper.utils import (
    MICROCT_AIR_VALUE,
    MICROCT_OUTPUT_MAX,
    MICROCT_PARAFFIN_VALUE,
    add_project_root,
    md_float,
    save_json,
    show_slide,
)
from hist3d.image.image import ImageData
from hist3d.image.image_3d import ImageData3D
from hist3d.image.mask import Mask
from hist3d.pipeline.preprocessing import PreprocessingPipeline
from hist3d.registration.plane_to_volume import (
    PlaneCoordinateMapper,
    Rigid2DTo3DRegistration,
)

# Configure logging for pyvips
logging.getLogger("pyvips").setLevel(logging.ERROR)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


class MicroCTSlide(ImageData):
    def __init__(
        self, path, data, z_index, result_folder, with_cassette=None, reembedded=False, sampling_factor=1.0, ln_key=None, debug=False
    ):
        """Single z slide from the micro-CT.

        Args:
            path (str): Path to the slide.
            data (sitk.Image): Image data of the slide.
            z_index (int): Z-index of the slide.
            result_folder (str): Folder to save results.
            with_cassette (bool, optional): Whether the slide includes a cassette. Defaults to None.
            sampling_factor (float, optional): Sampling factor for the slide. Defaults to 1.0.
            ln_key (str, optional): Index key associated with one lymph node in the slide. Defaults to None.
            debug (bool, optional): Enable debug mode. Defaults to False.
        """
        type_str = "microct_slide_" + ("cassette" if with_cassette else "wo_cassette")
        self.ln_key = ln_key
        if self.ln_key is not None:
            type_str += "_{}".format(self.ln_key)
        super().__init__(path=path, type_str=type_str, result_folder=result_folder, debug=debug)
        self.set_data(data)
        self.z_index = z_index
        self.with_cassette = with_cassette
        self.reembedded = reembedded
        self.update_params({"z_index": self.z_index})
        self.sampling_factor = sampling_factor

    def save(self, saving_path=None, uint8_format=True, img=None):
        if saving_path is None:
            saving_path = self.path.rsplit("/", 1)[0] + "/" + self.name + "_preprocessed_slide_{}.tif".format(self.z_index)
        super().save(saving_path=saving_path, uint8_format=uint8_format, img=img)

    def preprocessing(
        self,
        size_factor_black_pixel_after_first_seg=0.25,
        denoised=True,
        denoised_method="gaussian",
        sigma_gaussian=2,
        radius_median=2,
        domain_sigma_bilateral=2,
        range_sigma_bilateral=50,
    ):
        # Not used yet, serve to try preprocessing for cyclegan training set preparation
        self.data = self.rescale_intensity(output_min=0, output_max=255)
        if denoised:
            self.data = self.denoise_data(
                method=denoised_method,
                sigma_gaussian=sigma_gaussian,
                radius_median=radius_median,
                domain_sigma_bilateral=domain_sigma_bilateral,
                range_sigma_bilateral=range_sigma_bilateral,
            )
            self.data = self.rescale_intensity(output_min=0, output_max=255)
        self.data = self.otsu_segmentation()
        current_slide_np = sitk.GetArrayFromImage(self.data)
        while (current_slide_np == 0).sum() < (
            current_slide_np.shape[0] * current_slide_np.shape[1] * size_factor_black_pixel_after_first_seg
        ):
            print("Too less background pixel detected by the segmentation. Let's do another time.")
            self.data = self.replace_x_with_y(x=0, y="median")
            self.data = self.otsu_segmentation()
            current_slide_np = sitk.GetArrayFromImage(self.data)

    def segmentation_with_ring_artifacts(
        self,
        num_rings=20,
        num_angular_sectors=4,
        width_part_nb=100,
        height_part_nb=1,
        original_contour=True,
        circularity_threshold=None,
    ):
        """Segmentation method for slides with ring artifacts. Not working very well.

        Args:
            num_rings (int, optional): Number of rings for kmeans_segmentation_by_polar_grid. Defaults to 20.
            num_angular_sectors (int, optional): Number of angular sectors for kmeans_segmentation_by_polar_grid. Defaults to 4.
            width_part_nb (int, optional): Number of width parts for otsu_segmentation_by_parts. Defaults to 100.
            height_part_nb (int, optional): Number of height parts for otsu_segmentation_by_parts. Defaults to 1.
            original_contour (bool, optional): Whether to use the original contour. Defaults to True.
            circularity_threshold (float, optional): Circularity threshold. Defaults to None.

        Returns:
            sitk.Image: Segmented image.
        """
        # Rescale the intensities to get better contrast streching
        self.data = self.rescale_intensity(output_min=0, output_max=255)

        # Replace the darker border of the cassette with the median of the rest of the image
        segmented_data = self.otsu_segmentation()
        segmented_data_np = sitk.GetArrayFromImage(segmented_data)
        if (segmented_data_np == 0).sum() < (segmented_data_np.size * 0.25):
            print("Too less background pixel detected by the segmentation. Change the background to median intensity.")
            self.data = self.replace_x_with_y(x=0, y="median", img=segmented_data)

        m1 = self.kmeans_segmentation_by_polar_grid(
            num_rings=num_rings,
            num_angular_sectors=num_angular_sectors,
            num_clusters=2,
            return_mask=True,
        )

        m2 = self.otsu_segmentation_by_parts(
            width_part_nb=width_part_nb,
            height_part_nb=height_part_nb,
            inside_val=0,
            outside_val=1,
            return_mask=True,
            size_factor_black_pixel_after_first_seg=0,
        )

        # Masks are kept in uint8 (see ImageData.otsu_segmentation); the k-means family still returns
        # a mask in the data pixel type, so align both operands before combining them.
        m1, m2 = sitk.Cast(m1, sitk.sitkUInt8), sitk.Cast(m2, sitk.sitkUInt8)
        fused_mask = sitk.And(m1, m2)
        self.segmentation_mask = Mask(mask=fused_mask, debug=self.debug)
        self.segmentation_mask.mask = self.segmentation_mask.close(
            erosion=False,
            min_size_factor=0.001,
            closing_radius=int(self.sampling_factor * 10),
            gaussian_sigma=0.2,
            accepted_offset_from_border=int(self.sampling_factor * 100),
            circularity_threshold=circularity_threshold,
            gaussian_filter_before_circularity=False,
            mask=fused_mask,
        )
        self.segmentation_mask.mask = sitk.Cast(self.segmentation_mask.mask, sitk.sitkUInt8)

        if original_contour:
            self.segmentation_mask.mask = sitk.And(self.segmentation_mask.mask, m2)

        segmented_img = sitk.Mask(self.data, self.segmentation_mask.mask)

        if self.debug:
            show_slide(segmented_img, "Final segmented data")

        return segmented_img

    def paraffin_peak(self, img=None):
        """Intensity of the paraffin mode on this slide.

        The volume is calibrated so that paraffin sits at MICROCT_PARAFFIN_VALUE, but the slide is
        min-max rescaled to 0-255 before registration, which shifts that reference by a few percent.
        Reading the mode back from the slide keeps a paraffin-relative threshold valid on both scales.

        Args:
            img (sitk.Image, optional): Image to read. Defaults to the slide data.

        Returns:
            float: Intensity of the paraffin peak.
        """
        array = sitk.GetArrayFromImage(self.data if img is None else img)
        values = array[array > 0]
        if values.size == 0:
            raise ValueError("Slide {} has no non-air voxel, cannot estimate the paraffin peak.".format(self.z_index))
        return float(np.bincount(np.rint(values).astype(np.int64)).argmax())

    def block_mask(self, array, paraffin_value, border_um=600.0, min_fraction_of_largest=0.2):
        """Mask of the paraffin block, shrunk by border_um to drop the bright block edge.

        Unreembedded blocks can crack once the cassette is removed, and an air-filled crack splits the
        block into several components. For those, every large piece is kept instead of only the
        largest one, otherwise the lymph nodes on the smaller pieces are discarded.

        Args:
            array (np.ndarray): Slide intensities.
            paraffin_value (float): Intensity of the paraffin peak.
            border_um (float, optional): Width of the block border to discard. Defaults to 600.
            min_fraction_of_largest (float, optional): For unreembedded blocks, minimum size of a kept
                component relative to the largest one. Defaults to 0.2.

        Returns:
            np.ndarray: Boolean mask of the block interior.
        """
        mask = sitk.GetImageFromArray(binary_fill_holes(array > 0.5 * paraffin_value).astype(np.uint8))
        if self.reembedded:
            mask = Mask(mask=mask, debug=self.debug).keep_largest_component()
        else:
            mask = Mask(mask=mask, debug=self.debug).keep_large_components(min_fraction_of_largest=min_fraction_of_largest)
            n_pieces = sitk.LabelShapeStatisticsImageFilter()
            n_pieces.Execute(sitk.ConnectedComponent(mask))
            if n_pieces.GetNumberOfLabels() > 1:
                print("Block split into {} pieces (crack?), keeping all of them.".format(n_pieces.GetNumberOfLabels()))
        mask = sitk.GetArrayFromImage(mask) > 0

        if border_um:
            spacing_um = float(self.data.GetSpacing()[0]) * 1e3
            mask = distance_transform_edt(mask) > (border_um / spacing_um)

        return mask

    def local_paraffin_level(self, array, block, paraffin_value, window_um=3000.0, downsample=16, tissue_factor=1.15):
        """Smooth map of the local paraffin intensity inside the block.

        Reconstruction over-brightens the first millimetres inside the block boundary, so a single
        global paraffin reference labels the wax there as tissue. The level is averaged over the
        voxels of each window that are plausibly wax, and is only allowed to rise above
        ``paraffin_value``, weighted by how wax-dominated the window is: a window filled with tissue
        keeps the global reference instead of drifting up to a tissue intensity.

        Args:
            array (np.ndarray): Slide intensities.
            block (np.ndarray): Boolean block mask.
            paraffin_value (float): Intensity of the paraffin peak.
            window_um (float, optional): Width of the averaging window. Defaults to 3000.
            downsample (int, optional): Factor at which the window average runs. Defaults to 16.
            tissue_factor (float, optional): Multiple of the paraffin intensity above which a voxel
                is no longer considered wax. Defaults to 1.15.

        Returns:
            np.ndarray: Local paraffin intensity, same shape as ``array``.
        """
        spacing_um = float(self.data.GetSpacing()[0]) * 1e3
        small = array[::downsample, ::downsample].astype(np.float32)
        size = max(int(round(window_um / spacing_um / downsample)), 3)

        is_wax = (small < tissue_factor * paraffin_value) & block[::downsample, ::downsample]
        wax_fraction = uniform_filter(is_wax.astype(np.float32), size=size, mode="nearest")
        wax_total = uniform_filter(np.where(is_wax, small, 0.0).astype(np.float32), size=size, mode="nearest")
        local = np.where(wax_fraction > 1e-3, wax_total / np.maximum(wax_fraction, 1e-3), paraffin_value)

        level = paraffin_value + np.maximum(local - paraffin_value, 0.0) * wax_fraction
        level = zoom(level, (array.shape[0] / level.shape[0], array.shape[1] / level.shape[1]), order=1)
        level = np.pad(
            level,
            ((0, max(0, array.shape[0] - level.shape[0])), (0, max(0, array.shape[1] - level.shape[1]))),
            mode="edge",
        )
        return level[: array.shape[0], : array.shape[1]]

    def paraffin_threshold_segmentation(self, tissue_factor=1.15, border_um=600.0, flat_field=True, return_mask=False):
        """Segment tissue on a whole-block slide by thresholding against the paraffin intensity.

        Args:
            tissue_factor (float, optional): Multiple of the paraffin intensity above which a voxel
                is tissue. Defaults to 1.15.
            border_um (float, optional): Width of the block border to discard. Defaults to 600.
            flat_field (bool, optional): Compare against the local rather than the global paraffin
                intensity. Defaults to True.
            return_mask (bool, optional): Return the mask instead of the masked slide. Defaults to False.

        Returns:
            sitk.Image: Segmented slide, or its mask when ``return_mask`` is set.
        """
        array = sitk.GetArrayFromImage(self.data).astype(np.float32)
        paraffin_value = self.paraffin_peak()
        block = self.block_mask(array, paraffin_value, border_um=border_um)

        reference = paraffin_value
        if flat_field:
            reference = self.local_paraffin_level(array, block, paraffin_value, tissue_factor=tissue_factor)

        mask = ((array > tissue_factor * reference) & block).astype(np.uint8)
        print("Paraffin peak {:.1f}, tissue threshold {:.2f}x, foreground {:.2%}.".format(paraffin_value, tissue_factor, mask.mean()))

        mask_img = sitk.GetImageFromArray(mask)
        mask_img.CopyInformation(self.data)
        self.segmentation_mask = Mask(mask=mask_img, debug=self.debug)

        if self.debug:
            show_slide(mask_img, "Paraffin threshold mask")

        if return_mask:
            return mask_img
        return sitk.Mask(self.data, mask_img)

    def segmentation(self, fraction_slide_0=None):
        """Segmentation adapted whether the micro-CT is with cassette or without cassette."""
        if self.with_cassette:
            self.data = self.segmentation_with_ring_artifacts()
        elif self.ln_key is None:
            # Whole block: the first Otsu split only separates air from the block, so the iterative
            # loop below needs several rounds and ends up eroding the tissue away on blocks whose
            # H&E is mostly background. The intensities are calibrated against paraffin, so
            # threshold against the paraffin level directly instead.
            self.data = self.paraffin_threshold_segmentation()
        else:
            if fraction_slide_0 is not None and fraction_slide_0 > 0.85:
                # Margin of 0.1
                min_foreground_ratio = min(max(0, 1 - fraction_slide_0 - 0.1), 0.2)
                min_background_ratio = max(fraction_slide_0 - 0.1, 0.2)
            else:
                min_foreground_ratio = 0.2
                min_background_ratio = 0.25

            self.data = self.replace_artifacts_with_median(
                min_background_ratio=min_background_ratio,
                min_foreground_ratio=min_foreground_ratio,
                return_segmented_data=True,
                max_round=2,
            )

    def remove_mask_borders(self, mask=None, fraction_border=0.05):
        """Remove border pixels from a mask.

        Args:
            mask (sitk.Image or np.ndarray): Binary mask to remove borders from.
            fraction_border (float, optional): Fraction of width/height to remove as border. Defaults to 0.05.

        Returns:
            np.ndarray: Mask with borders set to 0.
        """
        if mask is None:
            mask = sitk.GetArrayFromImage(self.data) > 0

        if isinstance(mask, sitk.Image):
            mask = sitk.GetArrayFromImage(mask)

        mask = mask.copy()
        h, w = mask.shape
        border_h = int(h * fraction_border)
        border_w = int(w * fraction_border)

        mask[:border_h, :] = 0  # Top border
        mask[-border_h:, :] = 0  # Bottom border
        mask[:, :border_w] = 0  # Left border
        mask[:, -border_w:] = 0  # Right border

        return mask

    def get_image_with_LN_number(self, he_slide, save_path=None, ax=None, set_background_white=False):
        """Add the annotation to the current slide. The annotation is a dictionary with the keys "outer" and "holes"."""
        downsampling_factor = np.mean(np.array(he_slide.slide.info.level_dimensions[0]) / np.array(self.data.GetSize()))

        ln_centers = he_slide.annotation.center_of_LNs()

        patch_centers = []
        for cx, cy in ln_centers:
            px = cx // downsampling_factor
            py = cy // downsampling_factor
            patch_centers.append((px, py))

        data_np = sitk.GetArrayFromImage(self.data)
        if set_background_white:
            data_np[data_np == 0] = 255  # Set background to white for better visibility

        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
            return_ax = False
        else:
            return_ax = True

        ax.imshow(data_np, cmap="gray")
        for i, (px, py) in enumerate(patch_centers):
            ax.plot(px, py, "ko", markersize=10)
            ax.text(px + 75, py + 75, f"LN {i}", fontsize=12, color="white", bbox=dict(facecolor="black", alpha=0.7))
        plt.axis("off")

        if return_ax:
            return ax

        if save_path is None:
            plt.show()
        else:
            plt.savefig(save_path, bbox_inches="tight")
            print("Saved microct slide with Lymph Node numbers to {}".format(save_path))
            plt.close()


class MicroCTVolume(ImageData3D):
    def __init__(
        self,
        path=None,
        result_folder=add_project_root("results"),
        landmarks_file=None,
        debug=False,
        with_cassette=None,
        reembedded=False,
        z_orientation=0,
        add_slope_slide_to_discard=False,
        load_data=True,
        ln_key=None,
        initial_crop={},
        spacing=None,
        auto_crop_border=True,
        intensity_calibration=None,
    ):
        """
        Args:
            intensity_calibration (dict, optional): "air" and "paraffin" intensities of the raw volume, for a
                scan whose histogram peaks are not found, e.g. one whose narrow intensity window
                puts the two peaks ~520 apart, merged once its outliers stretch the histogram. Estimated
                from the histogram when None. Defaults to None.
        """
        type_str = "microct_" + ("cassette" if with_cassette else "wo_cassette")
        self.ln_key = ln_key
        if self.ln_key is not None:
            type_str += "_{}".format(self.ln_key)
        super().__init__(path=path, type_str=type_str, result_folder=result_folder, landmarks_file=landmarks_file, debug=debug)

        if self.path is not None:
            self.name = self.path.split("/")[-1]
            if self.ln_key is not None:
                self.name += "_{}".format(self.ln_key)

        self.z_orientation = z_orientation
        if self.z_orientation == "auto" and "orientation" in self.params["z"].keys():
            self.z_orientation = -1 if self.params["z"]["orientation"]["flip"] else 0

        self.initial_crop = initial_crop
        self.spacing = spacing
        self.auto_crop_enabled = auto_crop_border
        self.intensity_calibration = intensity_calibration or {}

        if load_data:
            self.load_data()
        self.current_slide = None
        self.patches_info = dict()
        self.patch_locations = None
        self.with_cassette = with_cassette
        self.reembedded = reembedded

        self.slide_to_discard = (
            self.params["z"]["slide_to_discard"]
            if (hasattr(self.params, "z") and self.params["z"]["add_slope"] == add_slope_slide_to_discard)
            else None
        )

        self.params["z"]["add_slope"] = add_slope_slide_to_discard
        save_json(self.params, self.params_path)

        self.sampling_factor = 1.0

        self.patch_locations_saving_path = None

        self.registered = False

        self.slide_bias = None
        self.threshold_segmentation = None

    def load_data(self):
        start_time = time.time()
        self.load_volume_if_only_slices(save=False)
        if self.data is None:
            self.reader = sitk.ImageFileReader()
            self.reader.LoadPrivateTagsOn()
            self.reader.SetFileName(self.path)
            self.reader.ReadImageInformation()
            start_time = time.time()
            self.data = self.reader.Execute()
            end_time = time.time()
            self.loading_time = end_time - start_time
            print("Loading time: {:.2f} seconds".format(self.loading_time))
            if self.z_orientation == -1:
                print("Flip the z axis.")
                old_origin = self.data.GetOrigin()
                old_direction = self.data.GetDirection()
                self.data = sitk.Flip(self.data, [False, False, True])
                self.data.SetOrigin(old_origin)
                self.data.SetDirection(old_direction)
        if self.path.endswith(".tif"):
            # Raw volume, need some preprocessing
            self.set_meta()
            self.set_spacing_from_meta()
        elif self.spacing is not None:
            self.data.SetSpacing(np.array(self.spacing))

        if self.initial_crop != {}:
            print("Cropping microCT volume with crop: {}".format(self.initial_crop))
            if "x" in self.initial_crop.keys():
                x0, x1 = self.initial_crop["x"]
                self.data = self.data[x0:x1, :, :]
            if "y" in self.initial_crop.keys():
                y0, y1 = self.initial_crop["y"]
                self.data = self.data[:, y0:y1, :]
            if "z" in self.initial_crop.keys():
                z0, z1 = self.initial_crop["z"]
                self.data = self.data[:, z0:z1, :]
        end_time = time.time()
        self.loading_time = end_time - start_time
        print("Loading microCT volume took {:.2f} seconds.".format(self.loading_time))

        # Nomalizing the range
        nb_pixels = int(np.prod(self.data.GetSize()))
        volume_downsampling_factor = nb_pixels / 2e8 if nb_pixels > 2e8 else 1
        save_folder = os.path.join(self.result_folder, "preprocessing")
        os.makedirs(save_folder, exist_ok=True)
        self.plot_intensity_distribution(
            downsampling_factor=volume_downsampling_factor,
            title="MicroCT volume intensity distribution before rescaling",
            save_fig=True,
            save_path=os.path.join(save_folder, "microct_volume_intensity_distribution_before_rescaling.pdf"),
        )
        # The calibration targets are deliberately left at their defaults: they define the scale the
        # whole pipeline's volume thresholds are expressed on (see hist3d.helper.utils), so pinning
        # them here would silently put the volume on one scale and the thresholds on another.
        self.normalize_to_paraffin(
            bins=1000,
            air_value=self.intensity_calibration.get("air", None),
            paraffin_value=self.intensity_calibration.get("paraffin", None),
            save_path=os.path.join(save_folder, "microct_volume_air_paraffin_peaks.pdf"),
        )
        self.plot_intensity_distribution(
            downsampling_factor=volume_downsampling_factor,
            title="MicroCT volume intensity distribution after rescaling",
            save_fig=True,
            save_path=os.path.join(save_folder, "microct_volume_intensity_distribution_after_rescaling.pdf"),
        )

        if self.auto_crop_enabled:
            save_folder = os.path.join(self.result_folder, "preprocessing")
            os.makedirs(save_folder, exist_ok=True)
            self.auto_crop_border(save_path=os.path.join(save_folder, "microct_volume_auto_crop_border.pdf"))

        # self.preprocess_intensity(exclude_zeros=True, log_transform=False)

    def auto_crop_border(self, margin_fraction=0.01, downsample=4, min_area_fraction=0.05, body_fraction=0.5, save_path=None):
        """Detect the paraffin block on the middle z-slice and crop the volume's x/y extent to it.

        Unclipped micro-CT volumes keep a wide dark air border (and high-intensity edge artifacts)
        around the paraffin block. The block is the dominant bright object, so a single Otsu threshold
        on the middle slice isolates it; the bounding box of its largest connected component (plus a
        small margin) is applied to every z-slice. This removes the border artifacts that mislead the
        mask-based initial orientation guesser and shrinks the in-memory / downstream volume.

        The block often has a thin protrusion at the bottom (the cassette mounting stub / band, which
        may itself contain a hole). Left as-is, that protrusion is part of the block's connected
        component and drags the bounding box down to the frame edge. To avoid this the bounding box is
        taken over the block *body* only: since the body spans a near-constant width/height while a
        protrusion is much narrower, we keep the rows/columns whose foreground extent exceeds
        ``body_fraction`` of the maximum. Filling holes beforehand makes this robust even when the
        protrusion/band contains a hole.

        The crop is computed before intensity normalization, when the border is still raw dark air, so
        Otsu cleanly separates the bright block from the background.

        Args:
            margin_fraction (float): Margin kept around the detected block, as a fraction of the block's
                width/height. Defaults to 0.02.
            downsample (int): In-plane downsampling used only to detect the bounding box; the crop itself
                is applied at full resolution. Defaults to 4.
            min_area_fraction (float): Minimum area (as a fraction of the slice) the detected block must
                cover for the crop to be trusted; below it the crop is skipped. Defaults to 0.05.
            body_fraction (float): A row/column is considered part of the block body (rather than a thin
                protrusion) when its foreground extent is at least this fraction of the widest
                row/tallest column. Rows/columns below it (e.g. the bottom mounting stub) are trimmed
                from the bounding box. Defaults to 0.5.
            save_path (str, optional): If given, save a QC figure of the middle slice with the detected
                crop box overlaid. Defaults to None.

        Returns:
            dict or None: The applied bounding box ``{"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}``
                (same convention as the micro-CT lymph nodes), or None if the crop was skipped.
        """
        print("Crop border.")
        # Reuse a previously computed crop so a rerun does not recompute the same bounding box.
        if "crop" in self.params.keys() and "bounding_box" in self.params["crop"].keys():
            bbox = self.params["crop"]["bounding_box"]
            print("auto_crop_border: reusing stored bounding box {}.".format(bbox))
            self.data = self.data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]
            return bbox

        size_x, size_y, size_z = self.data.GetSize()
        z_mid = size_z // 2

        # sitk order is (x, y, z); the extracted slice becomes numpy (y, x).
        slice_img = self.data[::downsample, ::downsample, z_mid]
        mask = sitk.GetArrayFromImage(self.otsu_segmentation(return_mask=True, img=slice_img)) > 0

        # Largest connected component + hole filling so darker tissue/air pockets inside the block
        # do not shrink the bounding box.
        labeled, n_components = label(mask)
        if n_components == 0:
            warnings.warn("auto_crop_border: no foreground found on the middle slice, skipping crop.")
            return None
        largest_label = int(np.argmax(np.bincount(labeled.ravel())[1:]) + 1)
        block = binary_fill_holes(labeled == largest_label)

        area_fraction = block.sum() / block.size
        if area_fraction < min_area_fraction:
            warnings.warn(
                "auto_crop_border: detected block covers only {:.3f} of the slice (< {}), skipping crop.".format(
                    area_fraction, min_area_fraction
                )
            )
            return None

        # Bound the block body only: thin protrusions (bottom mounting stub / band) have a much
        # smaller foreground extent than the block, so keep the rows/columns above body_fraction of
        # the maximum. This trims a protrusion out of the box even when it contains a hole.
        row_extent = block.sum(axis=1)  # foreground width per row (y)
        col_extent = block.sum(axis=0)  # foreground height per column (x)
        rows = np.where(row_extent >= body_fraction * row_extent.max())[0]
        cols = np.where(col_extent >= body_fraction * col_extent.max())[0]
        y0, y1 = rows[0] * downsample, (rows[-1] + 1) * downsample
        x0, x1 = cols[0] * downsample, (cols[-1] + 1) * downsample

        margin_x = int((x1 - x0) * margin_fraction)
        margin_y = int((y1 - y0) * margin_fraction)
        x0, x1 = max(0, x0 - margin_x), min(size_x, x1 + margin_x)
        y0, y1 = max(0, y0 - margin_y), min(size_y, y1 + margin_y)

        if save_path is not None:
            self._plot_auto_crop_border(z_mid, (x0, x1, y0, y1), save_path)

        print(
            "auto_crop_border: cropping x [{}:{}] ({} -> {}) and y [{}:{}] ({} -> {}).".format(
                x0, x1, size_x, x1 - x0, y0, y1, size_y, y1 - y0
            )
        )

        self.data = self.data[x0:x1, y0:y1, :]

        # Store as a bounding box in the same convention as the micro-CT lymph nodes.
        bbox = {
            "x_min": int(x0),
            "x_max": int(x1),
            "y_min": int(y0),
            "y_max": int(y1),
            "z_min": 0,
            "z_max": int(size_z),
        }
        bounding_box = {"bounding_box": bbox}
        if "crop" not in self.params.keys():
            self.update_params({"crop": bounding_box})
        else:
            self.update_params(bounding_box, base_dict=self.params["crop"])
        return bbox

    def _plot_auto_crop_border(self, z_index, bbox, save_path):
        """Save a QC figure of the detected crop box on the middle micro-CT slice."""
        x0, x1, y0, y1 = bbox
        slice_np = sitk.GetArrayFromImage(self.data[:, :, z_index])
        fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
        ax.imshow(slice_np, cmap="gray")
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, edgecolor="red", facecolor="none", linewidth=2))
        ax.set_title("Auto crop border (z={})".format(z_index))
        ax.axis("off")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        print("Saved auto-crop QC figure to {}".format(save_path))

    def set_dicom_spacing(self):
        """Read the private tag for the spacing."""
        i = 0
        if self.data.GetSpacing()[0] == 1.0 and self.data.GetSpacing()[1] == 1.0:
            sx = md_float(self.reader, i, "0011|1001")  # X -> columns
            sy = md_float(self.reader, i, "0011|1002")  # Y -> rows
            sz = md_float(self.reader, i, "0011|1003")  # Z
        else:
            sx, sy, sz = self.data.GetSpacing()

        if sx is None or sy is None:
            if self.reader.HasMetaDataKey(i, "0028|0030"):
                row, col = [float(x) for x in self.reader.GetMetaData(i, "0028|0030").split("\\")]
                sy = row if sy is None else sy
                sx = col if sx is None else sx
        if sz is None or self.data.GetSpacing()[2] == 1.0:
            if self.reader.HasMetaDataKey(i, "0018|0088"):
                sz = float(self.reader.GetMetaData(i, "0018|0088"))
            elif self.reader.HasMetaDataKey(i, "0018|0050"):
                sz = float(self.reader.GetMetaData(i, "0018|0050"))
            else:
                sz = 1.0

        print("Set spacing from DICOM metadata: ({}, {}, {})".format(sx, sy, sz))
        self.data.SetSpacing((sx, sy, sz))

    def read_dicom(self):
        """Read dicom volume microct from folder."""
        self.reader = sitk.ImageSeriesReader()
        dicom_names = self.reader.GetGDCMSeriesFileNames(self.path)
        self.reader.SetFileNames(dicom_names)
        self.reader.MetaDataDictionaryArrayUpdateOn()
        self.reader.LoadPrivateTagsOn()
        start_time = time.time()
        self.data = self.reader.Execute()
        end_time = time.time()
        self.loading_time = end_time - start_time
        print("DICOM series loaded in {:.2f} seconds.".format(self.loading_time))

    def load_dicom(self):
        """Load the dicom volume. Correct the SeriesInstanceUID if it does not match among all the slices from the same volume (isssue with EMPA dicom format)."""
        self.read_dicom()

        dicom_slices = sorted(glob.glob(os.path.join(self.path, "*.dcm")))
        if self.data.GetSize()[2] != len(dicom_slices):
            warnings.warn(
                "Warning: The number of slices in the DICOM series ({}) does not match the number of files in the directory ({}). Try to change the SeriesInstanceUID.".format(
                    self.data.GetSize()[2], len(dicom_slices)
                )
            )
            new_uid = pydicom.uid.generate_uid()
            print("New SeriesInstanceUID: {}".format(new_uid))
            for filename in dicom_slices:
                if filename.endswith(".dcm"):
                    path = os.path.join(self.path, filename)
                    ds = pydicom.dcmread(path)
                    ds.SeriesInstanceUID = new_uid
                    ds.save_as(path)

            self.read_dicom()

            assert self.data.GetSize()[2] == len(dicom_slices), "The number of slices still does not match. Please check the DICOM files."
        if self.z_orientation == -1:
            print("Flip the z axis.")
            old_origin = self.data.GetOrigin()
            old_direction = self.data.GetDirection()
            self.data = sitk.Flip(self.data, [False, False, True])
            self.data.SetOrigin(old_origin)
            self.data.SetDirection(old_direction)
        self.set_dicom_spacing()

    def load_volume_if_only_slices(self, save=False, z_range=None):
        """Load volume from a folder containing only 2D slices (tif or dicom format).

        Args:
            save (bool, optional): Whether to save the loaded volume. Defaults to False.
            z_range (tuple, optional): The range of z-slices to load. Defaults to None.
        """
        if not os.path.isdir(self.path):
            return

        if len(glob.glob(os.path.join(self.path, "*.dcm"))) > 0:
            print("DICOM series detected. Loading DICOM volume.")
            self.load_dicom()
            if z_range is not None:
                print("Slicing volume in z range: {}-{}".format(z_range[0], z_range[1]))
                self.data = self.data[:, :, z_range[0] : z_range[1] + 1]
            return

        # Initialize an empty list for 2D slices
        ordered_slice_filenames = sorted(glob.glob(os.path.join(self.path, "*.tif")))
        if self.z_orientation == -1:
            print("Reversing slices")
            ordered_slice_filenames = ordered_slice_filenames[::-1]
        if z_range is not None:
            ordered_slice_filenames = ordered_slice_filenames[z_range[0] : z_range[1] + 1]

        # Memory-efficient SimpleITK approach
        # Create a series reader
        self.reader = sitk.ImageSeriesReader()
        self.reader.SetFileNames(ordered_slice_filenames)

        try:
            # Temporarily disable logging entirely for this operation
            previous_level = logging.getLogger("pyvips").getEffectiveLevel()
            logging.getLogger("pyvips").setLevel(logging.CRITICAL + 1)

            try:
                # Read whole series with suppressed warnings
                start_time = time.time()
                self.data = self.reader.Execute()
                end_time = time.time()
                self.loading_time = end_time - start_time
                print("Image series loaded in {:.2f} seconds.".format(self.loading_time))
            finally:
                # Restore logging level
                logging.getLogger("pyvips").setLevel(previous_level)

        except RuntimeError:
            # If memory error occurs during reading all at once, fall back to slice-by-slice approach
            print("Memory error when reading all slices at once. Using slice-by-slice approach.")

            # Create empty 3D image in SimpleITK
            first_slice = sitk.ReadImage(ordered_slice_filenames[0])
            self.data = sitk.Image(
                [first_slice.GetWidth(), first_slice.GetHeight(), len(ordered_slice_filenames)], first_slice.GetPixelID()
            )

            # Copy information from first slice
            self.data.SetSpacing([first_slice.GetSpacing()[0], first_slice.GetSpacing()[1], 1.0])
            self.data.SetOrigin(first_slice.GetOrigin())
            self.data.SetDirection(first_slice.GetDirection())

            # Read and insert slices one by one
            for z, file_name in enumerate(ordered_slice_filenames):
                print(f"\rLoading slice {z+1}/{len(ordered_slice_filenames)}", end="", flush=True)
                slice_img = sitk.ReadImage(file_name)

                # Paste slice into the volume
                for y in range(slice_img.GetHeight()):
                    for x in range(slice_img.GetWidth()):
                        self.data[x, y, z] = slice_img[x, y]

            print("\nSlice-by-slice loading completed.")

        # Print the shape of the resulting volume (z, y, x)
        print("Volume shape:", self.data.GetSize())
        if save:
            saving_path = os.path.join(self.path, "volume.nii")
            print("Save volume to {}.".format(saving_path))
            self.save(saving_path=saving_path, uint8_format=False, img=self.data)
            self.path = saving_path

    def reset_data(self):
        self.data = None
        self.load_data()
        if self.current_slide is not None:
            current_slide_index = self.current_slide.z_index
            self.set_current_slide(current_slide_index)

    def set_meta(self):
        meta = self.reader.GetMetaData(self.reader.GetMetaDataKeys()[0])
        meta_dict = {}
        for info in meta.split("\n"):
            info = info.split("=")
            if len(info) == 2:
                try:
                    meta_dict[info[0]] = ast.literal_eval(info[1])
                except Exception:
                    meta_dict[info[0]] = info[1]
        self.meta = meta_dict

    def set_spacing_from_meta(self):
        self.data.SetSpacing(np.array([self.meta["spacing"], self.meta["spacing"], self.meta["spacing"]]))
        print("New spacing = {}".format(self.data.GetSpacing()))

    def set_current_slide(self, z_index):
        """Set the current z slice of the micro-CT.

        Args:
            z_index (int): Index of the choosen z slice.
        """
        slide = self.data[:, :, z_index]
        self.current_slide = MicroCTSlide(
            path=self.path,
            data=slide,
            z_index=z_index,
            result_folder=self.result_folder,
            with_cassette=self.with_cassette,
            reembedded=self.reembedded,
            sampling_factor=self.sampling_factor,
            ln_key=self.ln_key,
            debug=self.debug,
        )
        if self.landmarks_df is not None:
            self.current_slide.landmarks_df = self.landmarks_df[self.landmarks_df["z"] == self.current_slide.z_index]

    def apply_volume_filter(self, filter_name, filter_params, volume=None):
        """
        Apply filtering to the entire microCT volume.

        Args:
            filter_name (str): Name of the filter to apply. Options include:
                - "median"
                - "gaussian"
                - "bilateral"
                - "curvature_flow"
                - "gradient_anisotropic"
                - "curvature_anisotropic"
                - "patch_based"
            filter_params (dict): Parameters specific to the chosen filter.
            volume: SimpleITK image (3D volume)

        Returns:
            Filtered SimpleITK image
        """
        if volume is None:
            volume = self.data

        print(f"Applying {filter_name} filter to microCT volume...")
        print(f"Original pixel type: {volume.GetPixelIDTypeAsString()}")
        start = time.time()

        # Cast to float32 for filters that require floating point
        filters_requiring_float = ["curvature_flow", "gradient_anisotropic", "curvature_anisotropic", "bilateral"]

        original_pixel_type = volume.GetPixelID()
        if filter_name in filters_requiring_float:
            print("Converting to float32 for filtering...")
            volume = sitk.Cast(volume, sitk.sitkFloat32)

        if filter_name == "median":
            # Median filter - good for salt-and-pepper noise
            radius = filter_params.get("radius", [1, 1, 1])  # [x, y, z]
            filtered = sitk.Median(volume, radius)

        elif filter_name == "gaussian":
            # Gaussian smoothing - good for general noise reduction
            sigma = filter_params.get("sigma", 0.5)  # Standard deviation
            filtered = sitk.SmoothingRecursiveGaussian(volume, sigma)

        elif filter_name == "bilateral":
            # Bilateral filter - preserves edges while smoothing
            domain_sigma = filter_params.get("domain_sigma", 2.0)
            range_sigma = filter_params.get("range_sigma", 50.0)
            filtered = sitk.Bilateral(volume, domainSigma=domain_sigma, rangeSigma=range_sigma)

        elif filter_name == "curvature_flow":
            # Curvature flow - edge-preserving smoothing
            time_step = filter_params.get("time_step", 0.125)
            iterations = filter_params.get("iterations", 5)
            filtered = sitk.CurvatureFlow(volume, timeStep=time_step, numberOfIterations=iterations)

        elif filter_name == "gradient_anisotropic":
            # Gradient anisotropic diffusion - excellent for edge preservation
            time_step = filter_params.get("time_step", 0.0625)
            iterations = filter_params.get("iterations", 5)
            conductance = filter_params.get("conductance", 3.0)
            filtered = sitk.GradientAnisotropicDiffusion(
                volume, timeStep=time_step, numberOfIterations=iterations, conductanceParameter=conductance
            )

        elif filter_name == "curvature_anisotropic":
            # Curvature anisotropic diffusion - best edge preservation
            time_step = filter_params.get("time_step", 0.0625)
            iterations = filter_params.get("iterations", 5)
            conductance = filter_params.get("conductance", 3.0)
            filtered = sitk.CurvatureAnisotropicDiffusion(
                volume, timeStep=time_step, numberOfIterations=iterations, conductanceParameter=conductance
            )

        elif filter_name == "patch_based":
            # Non-local means (patch-based denoising) - very effective but slower
            patch_radius = filter_params.get("patch_radius", 1)
            search_radius = filter_params.get("search_radius", 2)
            noise_sigma = filter_params.get("noise_sigma", 10.0)
            filtered = sitk.PatchBasedDenoising(volume, patchRadius=patch_radius, numberOfIterations=search_radius, noiseSigma=noise_sigma)

        else:
            raise ValueError(f"Unknown filter type: {filter_name}")

        # Cast back to original pixel type
        if filter_name in filters_requiring_float and original_pixel_type != sitk.sitkFloat32:
            print(f"Converting back to original pixel type: {sitk.GetPixelIDValueAsString(original_pixel_type)}")
            # Rescale to original range before casting back
            min_val = float(sitk.GetArrayFromImage(self.data).min())
            max_val = float(sitk.GetArrayFromImage(self.data).max())
            filtered = sitk.RescaleIntensity(filtered, outputMinimum=min_val, outputMaximum=max_val)
            filtered = sitk.Cast(filtered, original_pixel_type)

        end = time.time()
        print(f"Filtering completed in {end - start:.2f} seconds")

        if self.debug:
            self.launch_napari(img=filtered)

        return filtered

    def save_patch_locations(self):
        """Save the microCT patches locations dataframe to a csv file."""
        if self.patch_locations is None:
            raise Exception("Set patches location before saving them.")
        if self.patch_locations_saving_path is None:
            self.patch_locations_saving_path = os.path.join(self.result_folder, "patch_locations.csv")
        self.patch_locations.to_csv(self.patch_locations_saving_path, index=False)
        save_json(self.patches_info, os.path.join(self.result_folder, "patch_infos.json"))
        print("Patches location df saved to {}.".format(self.patch_locations_saving_path))

    def load_patch_locations(self):
        """Load the microCT patches locations dataframe from a csv file."""
        if self.patch_locations_saving_path is None:
            self.patch_locations_saving_path = os.path.join(self.result_folder, "patch_locations.csv")
        if os.path.exists(self.patch_locations_saving_path):
            self.patch_locations = pd.read_csv(self.patch_locations_saving_path)
            self.patch_locations = self.patch_locations.sort_values(by=["x_ct", "y_ct", "z_ct"]).reset_index(drop=True)
            print("Patches location df loaded from {}.".format(self.patch_locations_saving_path))
            for col in self.patch_locations.columns:
                if isinstance(self.patch_locations[col].iloc[0], str):
                    print("Convert column {} with ast literal eval.".format(col))
                    self.patch_locations[col] = self.patch_locations[col].apply(lambda x: ast.literal_eval(x))
            print("Patches location df loaded from {}.".format(self.patch_locations_saving_path))
            print("Number of microCT 3D patches: {}.".format(self.patch_locations.shape[0]))
        else:
            raise Exception("Patches location df not found at {}.".format(self.patch_locations_saving_path))

    def get_neighbour(self, c, all_c_list):
        """Search all c that are in all_c_list and that are in the self.patches_info["he_patches_number_in_one_ct_patch_length"] neighbourhood

        Args:
            c (tuple): Coordinate of the top left corner patch (x, y) that we want the neighbourhood.
            all_c_list (list of tuples): List of all available or filtered patches coordinates.

        Returns:
            list of tuples: List of coordinates that are in the neighbourhood of c.
        """
        x_range = range(c[0], c[0] + self.patches_info["he_patches_number_in_one_ct_patch_length"])
        y_range = range(c[1], c[1] + self.patches_info["he_patches_number_in_one_ct_patch_length"])
        patch_list = list(itertools.product(x_range, y_range))
        return [t for t in patch_list if t in all_c_list]

    def sliding_window_patches_extractor(self, he_patch_df):
        self.patches_info["method"] = "sliding_window"
        all_he_patches_coord = he_patch_df["patch_coord"].tolist()
        he_patch_df["he_patches_coord"] = he_patch_df["patch_coord"].apply(lambda c: self.get_neighbour(c, all_he_patches_coord))
        he_patch_df["he_patches_number"] = he_patch_df["he_patches_coord"].apply(lambda x: len(x))
        return he_patch_df

    def no_overlap_patches_extractor(self, he_patch_df):
        """Compute all the microCT patches without overlap in xy that are covered by at least one H&E patch.
        Optimize the grid offset to maximize the H&E coverage while keeping dense microCT patches.

        Args:
            he_patch_df (pd.DataFrame): Dataframe of the H&E patches with the columns "x", "y", "patch_coord".

        Returns:
            pd.DataFrame: DataFrame with the microCT patches that are covered by at least one H&E patch.
        """
        self.patches_info["method"] = "no_overlap"
        all_he_patches_coord = [tuple(c) for c in he_patch_df["patch_coord"].tolist()]
        if len(all_he_patches_coord) == 0:
            return pd.DataFrame(columns=["patch_coord", "he_patches_coord", "he_patches_number", "x_ct", "y_ct", "x", "y"])

        he_patches_number = self.patches_info["he_patches_number_in_one_ct_patch_length"]
        ct_patch_size = self.patches_info["ct_patch_size"]
        he_patch_size_in_ct = self.patches_info["he_patch_size_in_ct"]
        max_x_ct = self.data.GetSize()[0] - ct_patch_size
        max_y_ct = self.data.GetSize()[1] - ct_patch_size

        all_he_patches_coord_set = set(all_he_patches_coord)
        best_score = (-1.0, -1.0, -1)
        best_offset = (0, 0)
        best_tiles = None

        # Search the best non-overlap grid offset to maximize H&E coverage while keeping dense microCT patches.
        for offset_x, offset_y in itertools.product(range(he_patches_number), range(he_patches_number)):
            tiles = {}
            for px, py in all_he_patches_coord:
                tile_x = ((px - offset_x) // he_patches_number) * he_patches_number + offset_x
                tile_y = ((py - offset_y) // he_patches_number) * he_patches_number + offset_y

                x_ct = tile_x * he_patch_size_in_ct
                y_ct = tile_y * he_patch_size_in_ct
                if x_ct < 0 or y_ct < 0 or x_ct > max_x_ct or y_ct > max_y_ct:
                    continue

                tiles.setdefault((tile_x, tile_y), []).append((px, py))

            if len(tiles) == 0:
                continue

            covered = set()
            for tile in tiles:
                covered.update(self.get_neighbour(tile, all_he_patches_coord_set))

            coverage_ratio = len(covered) / len(all_he_patches_coord_set)
            mean_density = np.mean([len(coords) for coords in tiles.values()]) / (he_patches_number**2)
            score = (coverage_ratio, mean_density, -len(tiles))

            if score > best_score:
                best_score = score
                best_offset = (offset_x, offset_y)
                best_tiles = tiles

        if best_tiles is None:
            return pd.DataFrame(columns=["patch_coord", "he_patches_coord", "he_patches_number", "x_ct", "y_ct", "x", "y"])

        self.patches_info["no_overlap_grid_offset"] = [int(best_offset[0]), int(best_offset[1])]
        self.patches_info["no_overlap_coverage_ratio"] = float(best_score[0])
        print(
            "No-overlap optimized grid offset: {} with H&E coverage {:.2%}.".format(
                self.patches_info["no_overlap_grid_offset"], self.patches_info["no_overlap_coverage_ratio"]
            )
        )

        patch_coords = sorted(best_tiles.keys())
        df = pd.DataFrame({"patch_coord": patch_coords})
        df["he_patches_coord"] = df["patch_coord"].apply(lambda c: self.get_neighbour(c, all_he_patches_coord_set))
        df["he_patches_number"] = df["he_patches_coord"].apply(lambda x: len(x))
        df = df[df["he_patches_number"] > 0].reset_index(drop=True)
        he_patch_size_in_ct = self.patches_info["he_patch_size_in_ct"]
        df["x_ct"] = df["patch_coord"].apply(lambda c: int(c[0] * he_patch_size_in_ct))
        df["y_ct"] = df["patch_coord"].apply(lambda c: int(c[1] * he_patch_size_in_ct))
        df["x"] = df["patch_coord"].apply(lambda c: int(c[0] * he_patch_size_in_ct * self.patches_info["downsampling_factor_he_ct"]))
        df["y"] = df["patch_coord"].apply(lambda c: int(c[1] * he_patch_size_in_ct * self.patches_info["downsampling_factor_he_ct"]))
        return df

    def verify_padding_2d(self, do_pad=False):
        """Verify if the microCT volume is correclty padded to the size of the registration with H&E slide. Need to be done before extracting corresponding patches between H&E and microCT."""
        print("Verify if the padding is correct.")
        current_size = list(self.data.GetSize()[:2])
        target_size = self.current_slide.params["registration"]["final_shape"][-2:][::-1]

        # From yx of numpy to xy of SimpleITK
        pad = list(self.current_slide.params["registration"]["padding"])[::-1]
        # z padding
        pad.append([0, 0])

        if do_pad and current_size != target_size:
            print("Padding is not correct. Pad the image from {} to {}.".format(current_size, target_size))
            self.data = self.pad_image(padding=pad, pad_value=0)
            if self.current_slide is not None:
                # Reset the current slide with the correct padding
                # Not set_current_slide because to keep the other attributes of current_slide like params
                self.current_slide.data = self.data[:, :, self.current_slide.z_index]
        else:
            print("Padding is correct. No need to pad the image.")

        if self.ln_key is None:
            # Numpy convention in params
            self.update_params({"padding": pad[::-1]}, base_dict=self.params["registration"])
        else:
            self.update_params({"padding_he": pad[::-1]}, base_dict=self.params["registration"])

    def get_optimal_z_patches(self, z_range_to_keep, patch_size):
        """Get optimal z-patch divisions with minimal overlap.

        Args:
            z_range_to_keep (tuple): Tuple of the z range to keep (z_start, z_end).
            patch_size (int): Patch size.

        Returns:
            list: List of the z indices of the patches to get the minimal overlap while staying in the z_range_to_keep.
        """
        z_start, z_end = z_range_to_keep
        z_range = z_end - z_start + 1

        if z_range <= patch_size:
            # If range is smaller than patch size, return just one patch
            return [z_start]

        # Calculate number of patches needed
        num_patches = math.ceil(z_range / patch_size)

        # Calculate optimal stride between patches
        if num_patches == 1:
            stride = 0
        else:
            total_stride = z_range - patch_size
            stride = total_stride / (num_patches - 1)

        # Create the patch starting points
        z_indices = []
        for i in range(num_patches):
            # Calculate start of this patch
            start = int(z_start + i * stride)
            # For the last patch, ensure it ends exactly at z_end
            if i == num_patches - 1:
                start = z_end - patch_size + 1
            z_indices.append(start)

        return z_indices

    def set_patch_locations_from_he(
        self,
        he_patch_df,
        downsampling_factor,
        he_patch_size=448,
        he_patches_number_in_one_ct_patch_length=5,
        no_overlap=True,
        full_size_z=False,
        z_optimal_overlap=True,
    ):
        """Compute aligned patches locations between microCT and H&E patches. The microCT patches are computed based on the registered H&E patches location.
        As microCT resolution is a lot lower than H&E, the microCT patches comprehends several H&E patches.

        Args:
            he_patch_df (pd.DataFrame): Datafranme of the H&E patches with the columns "x", "y".
            downsampling_factor (float): Downsampling factor between H&E and microCT.
            he_patch_size (int, optional): Patch size of the H&E size relative to the H&E system. Defaults to 448.
            he_patches_number_in_one_ct_patch_length (int, optional): Number of H&E patches a microCT patch length contains. Defaults to 5.
            no_overlap (bool, optional): If no overlap or not between patches. If False, for each H&E patch, we compute a microCT patch, resulting in an overlap of the downsampling_factor * he_patch_size. Defaults to True.
            full_size_z (bool, optional): If the whole z range is extracted as one patch. If False, cubic patches are extracted. Defaults to False.
            z_optimal_overlap (bool, optional): If True and no_overlap, the microCT patches z range will stay in the z range to keep, it results in a small overlap, but no black padding for the last patch of the z range that can bias results. Defaults to True.
        """
        print("Start computing patches location for microCT volume based on the H&E patches location.")
        try:
            self.load_patch_locations()
            return
        except Exception:
            print("No patch locations csv found. Compute them from H&E patches.")

        if len(self.current_slide.params["registration"].keys()) == 0:
            raise Exception("Please register before extracting microCT patches associated with the H&E ones.")

        if self.ln_key is None:
            padding = self.params["registration"][
                "padding"
            ]  # Be careful: if the whole block is padded then set padding to [[0,0],[0,0],[0,0]]
        else:
            padding = self.params["registration"]["padding_he"]

        # No rounding to mitigate the effect of rounding multiple times
        he_patch_size_in_ct = he_patch_size / downsampling_factor
        ct_patch_size = round(he_patch_size / downsampling_factor * he_patches_number_in_one_ct_patch_length)

        self.patches_info = {
            "downsampling_factor_he_ct": downsampling_factor,
            "he_patch_size": he_patch_size,
            "he_patches_number_in_one_ct_patch_length": he_patches_number_in_one_ct_patch_length,
            "ct_patch_size": ct_patch_size,
            "he_patch_size_in_ct": he_patch_size_in_ct,
        }
        he_patch_df["x_ct"] = he_patch_df["x"] / downsampling_factor
        he_patch_df["y_ct"] = he_patch_df["y"] / downsampling_factor

        if "plane_to_volume" in self.params["registration"].keys():
            print("Apply plane to volume transformation to the H&E patches coordinates.")
            points_yx = np.array(he_patch_df[["y_ct", "x_ct"]])
            plane_mapper = self.get_plane_coordinate_mapper()
            mapped_points_xyz = plane_mapper.map_points_plane_to_volume(points_yx=points_yx)
            he_patch_df["x_ct"] = mapped_points_xyz[:, 0]
            he_patch_df["y_ct"] = mapped_points_xyz[:, 1]

        # Raw microCT --> Get rid of padding
        he_patch_df["x_ct"] = he_patch_df["x_ct"] - padding[2][0]
        he_patch_df["y_ct"] = he_patch_df["y_ct"] - padding[1][0]

        # Each H&E patch is changed into a coordinate system in terms of the microCT system: (0, 0) is the top left corner of the microCT image
        he_patch_df["patch_coord"] = he_patch_df.apply(
            lambda r: (int(r["x_ct"] / he_patch_size_in_ct), int(r["y_ct"] / he_patch_size_in_ct)), axis=1, result_type="reduce"
        )

        # Filter the coordinates whose patch will be outside of the image size.
        # Vectorised rather than `apply(..., axis=1)`: on an empty frame the row-wise apply returns a
        # DataFrame instead of a boolean Series, and indexing with it drops every column, so a lymph
        # node with no qualifying H&E patch used to fail with KeyError('patch_coord') further down
        # instead of falling into the empty-input branch of no_overlap_patches_extractor.
        filtered_he_patch_df = he_patch_df[
            (he_patch_df["x_ct"] <= (self.data.GetSize()[0] - ct_patch_size))
            & (he_patch_df["y_ct"] <= (self.data.GetSize()[1] - ct_patch_size))
        ].reset_index(drop=True)
        print(
            "{} H&E patches coordinates were discarded because they will be outside of the image range size for microCT.".format(
                he_patch_df.shape[0] - filtered_he_patch_df.shape[0]
            )
        )
        if filtered_he_patch_df.empty:
            # Small lymph nodes can yield no H&E patch at all at this patch size and background
            # ratio. That is a legitimate outcome (the extractors below return an empty table), but
            # it is worth a line in the log rather than an empty csv nobody expected.
            warnings.warn(
                "No H&E patch available for {}: its micro-CT patch table will be empty.".format(self.name),
                RuntimeWarning,
            )

        if self.debug:
            if self.current_slide is None:
                print("No current slide set for the microCT volume. Set the default one: z_index=30.")
                self.set_current_slide(z_index=30)
            plt.imshow(sitk.GetArrayFromImage(self.current_slide.data), cmap="grey")
            sns.scatterplot(filtered_he_patch_df, x="x_ct", y="y_ct", s=5, linewidth=0, alpha=0.5)
            plt.title("HE patches position on a registered CT volume slide")
            plt.show()

        if no_overlap:
            self.patch_locations = self.no_overlap_patches_extractor(filtered_he_patch_df)
        else:
            self.patch_locations = self.sliding_window_patches_extractor(filtered_he_patch_df)

        # Filter the patches that entirely in the padding of the image.
        shape_before = self.patch_locations.shape[0]
        self.patch_locations = self.patch_locations[
            (self.patch_locations["x_ct"] >= (padding[2][0] - ct_patch_size))
            & (self.patch_locations["y_ct"] >= (padding[1][0] - ct_patch_size))
            & (self.patch_locations["x_ct"] <= (self.data.GetSize()[0] - padding[2][1]))
            & (self.patch_locations["y_ct"] <= (self.data.GetSize()[1] - padding[1][1]))
        ].reset_index(drop=True)
        print("{} patches were discarded because they are entirely in the padding.".format(shape_before - self.patch_locations.shape[0]))

        self.patch_locations["x_center"] = self.patch_locations["x"].apply(
            lambda x: int(x + he_patch_size * he_patches_number_in_one_ct_patch_length)
        )
        self.patch_locations["y_center"] = self.patch_locations["y"].apply(
            lambda y: int(y + he_patch_size * he_patches_number_in_one_ct_patch_length)
        )

        # Include only the z range that contain information: for individual ln this preprocessing was already done, for whole block not
        if self.ln_key is None:
            z_range_to_keep = self.get_slide_range_to_keep()
        else:
            z_range_to_keep = (0, self.data.GetSize()[2] + 1)
            self.patch_locations["ln_key"] = self.ln_key

        if self.ln_key is not None and self.patch_z_refinement is not None:
            # get_refined_transform_at_location interpolates fields whose nodes sit at the patch
            # centres, so it must be queried at the centre of the patch, not at its top-left corner.
            half_patch = ct_patch_size / 2
            # result_type="reduce" for the same reason as the patch_coord apply above: on an empty
            # frame a row-wise apply probes the function with a dummy row, and since this one raises
            # there, pandas falls back to returning the frame itself. Iterating that yields column
            # names instead of transforms. A lymph node too small to keep a single patch is a
            # legitimate outcome, so it has to leave the columns empty rather than fail.
            refined = self.patch_locations.apply(
                lambda row: self.patch_z_refinement.get_refined_transform_at_location(
                    x=row["x_ct"] + half_patch, y=row["y_ct"] + half_patch
                ),
                axis=1,
                result_type="reduce",
            )
            self.patch_locations["z_refinement"] = [tf["refined_z"] for tf in refined]
            # The in-plane transform is applied about the patch centre, matching how it was
            # estimated. Carried through so patch extraction can honour it rather than silently
            # falling back to the axis-aligned location.
            for col, tf_key in (
                ("tx_refinement", "tx"),
                ("ty_refinement", "ty"),
                ("rz_refinement_deg", "rz_deg"),
                ("scale_refinement", "scale"),
            ):
                self.patch_locations[col] = [tf[tf_key] for tf in refined]
            if any("low_confidence" in tf for tf in refined):
                # Flagged, not dropped: excluding them is the caller's decision.
                self.patch_locations["registration_low_confidence"] = [tf.get("low_confidence", False) for tf in refined]
                n_flagged = int(self.patch_locations["registration_low_confidence"].sum())
                print(
                    "{}/{} patches are flagged low-confidence by the patch refinement (not dropped).".format(
                        n_flagged, len(self.patch_locations)
                    )
                )

        if "plane_to_volume" in self.params.get("registration", {}):
            # Add Z plane bounds for each patch using PlaneCoordinateMapper if plane_to_volume registration was done
            self.patch_locations = self.add_plane_z_bounds_to_patches(self.patch_locations, ct_patch_size)

        if not full_size_z:
            print("Separate the z dimension to get same size patches in all dimension.")

            step = round(self.patches_info["he_patch_size"] / self.patches_info["downsampling_factor_he_ct"])
            z_range = np.arange(int(z_range_to_keep[0]), int(z_range_to_keep[1] + 1 - ct_patch_size), int(step))

            if no_overlap:
                if z_optimal_overlap:
                    # Still overlap but with that no padding is needed at the end
                    z_range = self.get_optimal_z_patches(z_range_to_keep, patch_size=ct_patch_size)
                else:
                    z_range = np.arange(int(z_range_to_keep[0]), int(z_range_to_keep[1]), ct_patch_size)

            orginal_len = len(self.patch_locations)
            self.patch_locations = self.patch_locations.loc[np.repeat(self.patch_locations.index, len(z_range))].reset_index(drop=True)
            self.patch_locations["z_ct"] = np.tile(z_range, orginal_len)
        else:
            self.patch_locations["z_ct_min"] = z_range_to_keep[0]
            self.patch_locations["z_ct_max"] = z_range_to_keep[1]

        print("Number of microCT 3D patches with {} method: {}.".format(self.patches_info["method"], self.patch_locations.shape[0]))

        self.update_params({"patches_info": self.patches_info})

        sorted_values = ["x_ct", "y_ct"] if full_size_z else ["x_ct", "y_ct", "z_ct"]
        self.patch_locations = self.patch_locations.sort_values(by=sorted_values).reset_index(drop=True)
        self.save_patch_locations()

    def patches_features_pipeline(
        self,
        he_patch_df,
        downsampling_factor,
        he_patch_size,
        he_patches_number_in_one_ct_patch_length,
        no_overlap=True,
        full_size_z=True,
        result_folder="patches_features",
    ):
        print("Start patches extraction pipeline.")
        old_result_folder = self.result_folder
        if result_folder is not None:
            self.result_folder = os.path.join(
                self.result_folder,
                result_folder,
                "{}_{}_{}".format(self.type_str, he_patches_number_in_one_ct_patch_length, he_patch_size),
            )
            os.makedirs(self.result_folder, exist_ok=True)
            print("Change result folder from {} to {}.".format(old_result_folder, self.result_folder))

        if self.patch_locations is None or (not (full_size_z) and "z_ct" not in self.patch_locations.columns):
            print("Setting patches location.")
            self.set_patch_locations_from_he(
                he_patch_df, downsampling_factor, he_patch_size, he_patches_number_in_one_ct_patch_length, no_overlap, full_size_z
            )
        self.result_folder = old_result_folder

    def segmentation_with_ring_artifacts(
        self, scale_factor=0.1, num_rings=20, width_part_nb=100, reduce_also_z_slices=True, original_contour=True, on_3d=False
    ):
        """Segmentation method for slides with ring artifacts. Not working very well.

        Args:
            scale_factor (float, optional): Scale factor to resize the micro-CT volume. Defaults to 0.1.
            num_rings (int, optional): Number of rings for kmeans_segmentation_by_polar_grid. Defaults to 20.
            width_part_nb (int, optional): Number of width parts for otsu_segmentation_by_parts. Defaults to 100.
            reduce_also_z_slices (bool, optional): Whether to reduce the number of z slices. Defaults to True.
            original_contour (bool, optional): Whether to use the original contour. Defaults to True.
            on_3d (bool, optional): Whether to perform segmentation on 3D volume. Defaults to False.

        Returns:
            sitk.Image: Segmented image.
        """
        old_sampling_factor = self.sampling_factor
        self.sampling_factor = scale_factor

        backup_data = None
        if self.sampling_factor != old_sampling_factor:
            new_size = np.array(self.data.GetSize())
            if reduce_also_z_slices:
                new_size = self.sampling_factor * new_size
            else:
                # Longer
                new_size[:2] = self.sampling_factor * new_size[:2]
            new_size = [int(x) for x in new_size]
            backup_data = self.copy()
            self.data = self.resample_data(new_size=new_size, new_spacing=None, padding_value=0)

        # uint8, to match the per-slice masks pasted into it (see ImageData.otsu_segmentation).
        resampled_data_mask = sitk.Image(self.data.GetSize(), sitk.sitkUInt8)
        resampled_data_mask.SetSpacing(self.data.GetSpacing())

        if on_3d:
            _ = self.segmentation_with_ring_artifacts_3d(
                num_rings=num_rings, width_part_nb=width_part_nb, original_contour=original_contour
            )
            resampled_data_mask = self.segmentation_mask.mask
        else:
            for z in range(self.data.GetSize()[2]):
                self.set_current_slide(z_index=z)
                _ = self.current_slide.segmentation_with_ring_artifacts(
                    num_rings=num_rings, width_part_nb=width_part_nb, original_contour=original_contour
                )
                resampled_data_mask = sitk.Paste(
                    resampled_data_mask,
                    self.current_slide.segmentation_mask.mask,
                    resampled_data_mask.GetSize()[:2],
                    destinationIndex=[0, 0, int(z)],
                )

        if backup_data is not None:
            self.data = backup_data
            resampled_data_mask = self.resample_data(
                new_size=self.data.GetSize(), new_spacing=None, padding_value=0, img=resampled_data_mask
            )

        resampled_data_mask = sitk.Cast(resampled_data_mask, sitk.sitkUInt8)
        resampled_data_mask.SetSpacing(self.data.GetSpacing())

        self.sampling_factor = old_sampling_factor

        return sitk.Mask(self.data, resampled_data_mask)

    def segmentation_with_ring_artifacts_3d(self, num_rings=20, width_part_nb=200, original_contour=True):
        """Segmentation method for 3D volume with ring artifacts. Not working very well.

        Args:
            num_rings (int, optional): Number of rings for kmeans_segmentation_by_polar_grid. Defaults to 20.
            width_part_nb (int, optional): Number of width parts for otsu_segmentation_by_parts. Defaults to 200.
            original_contour (bool, optional): Whether to use the original contour. Defaults to True.

        Returns:
            sitk.Image: Segmented image.
        """
        # Do not work, data too noisy. Difficulty to close the mask..
        mean_list, std_list = self.compute_slide_stats()
        self.normalize_slices(target_mean=np.mean(mean_list), target_std=np.mean(std_list))

        m1 = self.kmeans_segmentation_by_polar_grid(
            num_rings=num_rings,
            num_angular_sectors=4,
            num_clusters=2,
            return_mask=True,
            num_z_sectors=self.data.GetSize()[2],
        )

        m2 = self.otsu_segmentation_by_parts(
            width_part_nb=width_part_nb,
            height_part_nb=1,
            z_part_nb=1,
            inside_val=0,
            outside_val=1,
            return_mask=True,
            size_factor_black_pixel_after_first_seg=0,
        )

        # Masks are kept in uint8 (see ImageData.otsu_segmentation); the k-means family still returns
        # a mask in the data pixel type, so align both operands before combining them.
        m1, m2 = sitk.Cast(m1, sitk.sitkUInt8), sitk.Cast(m2, sitk.sitkUInt8)
        fused_mask = sitk.And(m1, m2)

        self.segmentation_mask = Mask(fused_mask, debug=self.debug)

        self.segmentation_mask.mask = self.segmentation_mask.close(
            erosion=True,
            min_size_factor=0.001,
            closing_radius=int(self.sampling_factor * 10),
            gaussian_sigma=0.2,
            accepted_offset_from_border=int(
                self.sampling_factor * 100
            ),  # Background borders fused with foreground in 3D # int(self.sampling_factor * 100)
            circularity_threshold=None,
            gaussian_filter_before_circularity=False,
            mask=fused_mask,
        )
        self.segmentation_mask.mask = sitk.Cast(self.segmentation_mask.mask, sitk.sitkUInt8)

        if original_contour:
            self.segmentation_mask.mask = sitk.And(self.segmentation_mask.mask, m2)

        segmented_img = sitk.Mask(self.data, self.segmentation_mask.mask)

        return segmented_img

    def segmentation(self, close=True, mid_z_index=None, gaussian_sigma=0.2):
        """Segmentation method for the micro-CT volume. Not working well for with cassette samples.

        Args:
            close (bool, optional): Whether to perform morphological closing on the segmentation mask. Defaults to True.
            mid_z_index (int, optional): Index of the middle z-slice to use for segmentation. Defaults to None.
            gaussian_sigma (float, optional): Sigma in mm of the smoothing of the closed mask, None to skip it. Defaults to 0.2.
        """
        # self.deleted_from_volume_discarded_slides()
        if self.with_cassette:
            self.data = self.segmentation_with_ring_artifacts(scale_factor=0.1, reduce_also_z_slices=True, original_contour=True)
        else:
            # ~10s for size (3504, 1431, 215)
            # Maybe work only for single LN and not the full block ??
            super().segmentation(close=close, min_foreground_ratio=0.1, mid_z_index=mid_z_index, gaussian_sigma=gaussian_sigma)

    def load_landmarks(self):
        with open(self.landmarks_file, "r") as file:
            data = json.load(file)
        self.landmarks_df = pd.DataFrame(data["markups"][0]["controlPoints"])
        self.landmarks_df["width"] = self.landmarks_df["position"].apply(lambda p: p[0])
        self.landmarks_df["height"] = self.landmarks_df["position"].apply(lambda p: p[1])
        self.landmarks_df["z"] = self.landmarks_df["position"].apply(lambda p: p[2])
        self.landmarks_df = self.landmarks_df[["width", "height", "z"]]

    def extract_individual_LN(self, he_slide, margin_factor=0.3, save=False, apply_on_raw_he_slide=False):
        """Extract individual lymph nodes from the H&E slide annotation.
        Maybe not the best way to do it, it will struggle if the LN become larger into the z dimension or the affine registration with the
        H&E slide is bad.
        # TODO: The saved bbox from registration pipeline is the one after block padding !!! Need to be careful when using it. Change that ?? Maybe just deelete_pad in get_individual_LN is sufficient ??

        Args:
            he_slide (HeSlide): H&E slide that was registered with the microCT volume.
            margin_factor (float, optional): Margin factor of the height or the width to add around the bounding box of the H&E lymph node for extraction on the microCT volume. Defaults to 0.3.
            save (bool, optional): Whether to save the extracted lymph nodes. Defaults to False.
        """
        min_size = self.data.GetSpacing()[0] * 1e3 / he_slide.slide.info.mpp[0] * 100  # At least 200 pixels in the microCT volume
        he_slide.extract_individual_LN(margin_factor=margin_factor, min_size=min_size)

        ln_number = he_slide.annotation.number_of_LNs()

        if apply_on_raw_he_slide:
            he_slide.reset_original_slide()

        if "lymph_nodes" not in self.params.keys():
            self.params["lymph_nodes"] = {}
        else:
            if len(self.params["lymph_nodes"].keys()) == ln_number:
                print("Lymph nodes already extracted. No need to extract them again.")
                return

        z_range_whole_volume = self.get_slide_range_to_keep()
        whole_block_matched_slide = he_slide.params["preprocessing"]["matched_z"]
        print("Number of lymph nodes in the sample: {}".format(ln_number))

        # Number of slices to add before and after the z range of the whole volume to make sure the lymph node is fully included
        # Help to mitigate the issue of bending blocks due to the removing of the cassette
        slices_to_test_number = int(whole_block_matched_slide)
        ln_z_range = [
            whole_block_matched_slide - slices_to_test_number,
            z_range_whole_volume[1],
        ]

        downsampling_factor = (np.array(self.data.GetSpacing()[:2]) * 1e3 / he_slide.slide.info.mpp[:2]).mean()
        scale_factor = 1
        if apply_on_raw_he_slide and he_slide.params["registration"]["save_from_pyramid_level"] != 0:
            print("Rescaling the raw length because the registration was done from a pyramid level different from 0.")
            scale_factor = 2 ** he_slide.params["registration"]["save_from_pyramid_level"]
            downsampling_factor = downsampling_factor / scale_factor

        lymph_nodes_to_discard = []

        for ln_key in he_slide.params["lymph_nodes"].keys():
            # Need the registered one for microct
            bbox_he = he_slide.params["lymph_nodes"][ln_key]["bounding_box"]

            if apply_on_raw_he_slide:
                bbox_he_raw = he_slide.params["lymph_nodes"][ln_key]["raw_bounding_box"]
                raw_length = (bbox_he_raw["y_max"] - bbox_he_raw["y_min"], bbox_he_raw["x_max"] - bbox_he_raw["x_min"])

                if "rotation" in he_slide.params["registration"].keys() and he_slide.params["registration"]["rotation"]["angle"] != 0:
                    print("Inversing the raw length because of the rotation of the slide during registration.")
                    raw_length = (raw_length[1], raw_length[0])

                registered_length = (bbox_he["y_max"] - bbox_he["y_min"], bbox_he["x_max"] - bbox_he["x_min"])

                if he_slide.params["registration"]["save_from_pyramid_level"] != 0:
                    print("Rescaling the raw length because the registration was done from a pyramid level different from 0.")
                    raw_length = (raw_length[0] / scale_factor, raw_length[1] / scale_factor)

                diff_y = raw_length[0] - registered_length[0]
                diff_x = raw_length[1] - registered_length[1]
                if diff_y != 0:
                    bbox_he["y_min"] = max(0, bbox_he["y_min"] - diff_y // 2)
                    bbox_he["y_max"] = bbox_he["y_max"] + diff_y - diff_y // 2
                if diff_x != 0:
                    bbox_he["x_min"] = max(0, bbox_he["x_min"] - diff_x // 2)
                    bbox_he["x_max"] = bbox_he["x_max"] + diff_x - diff_x // 2

            bbox = {
                "x_min": max(0, int(np.round(bbox_he["x_min"] / downsampling_factor))),
                "x_max": min(self.data.GetSize()[0], int(np.round(bbox_he["x_max"] / downsampling_factor))),
                "y_min": max(0, int(np.round(bbox_he["y_min"] / downsampling_factor))),
                "y_max": min(self.data.GetSize()[1], int(np.round(bbox_he["y_max"] / downsampling_factor))),
                "z_min": ln_z_range[0],
                "z_max": ln_z_range[1],
            }
            microct_ln = MicroCTVolumeLn(
                path=self.path,
                reembedded=self.reembedded,
                add_slope_slide_to_discard=self.params["z"]["add_slope"],
                result_folder=self.result_folder,
                load_data=False,
                ln_key=ln_key,
                debug=self.debug,
            )
            microct_ln.data = self.data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]

            # Add outlier intensity check for the bottom z slices ?
            refined_z_range = microct_ln.get_slide_range_to_keep(axis=2)
            if refined_z_range is not None:
                refined_z_range = list(refined_z_range)
                bbox["z_max"] = int(bbox["z_min"] + refined_z_range[1])
            else:
                refined_z_range = [0, microct_ln.data.GetSize()[2]]

            # Margin of 6 slices after the whole block matched slide to be sure to include the LN
            start_time = time.time()
            best_z_index, reliable = microct_ln.find_best_ln_match(
                he_slide,
                testing_range=(0, slices_to_test_number + 10),
                ct_segmentation=True,
                whole_block_matched_slide=whole_block_matched_slide,
                metric_threshold=1.75,
                reg_coeff_noise=0.5,
            )
            end_time = time.time()
            print("Time for find_best_ln_match {}: {} seconds.".format(ln_key, round(end_time - start_time, 2)))
            if not reliable:
                lymph_nodes_to_discard.append(ln_key)
                continue

            bbox["z_min"] += int(best_z_index)

            print(
                "Lymph node {}: z_range: {}. Whole block z_range: {}.".format(
                    ln_key, [bbox["z_min"], bbox["z_max"]], [whole_block_matched_slide, z_range_whole_volume[1]]
                )
            )
            microct_ln.data = microct_ln.data[:, :, int(best_z_index) : int(refined_z_range[1])]

            microct_ln.segmentation(close=True)
            # Crop z slices if the lymph node is not fully in the z range
            microct_ln.remove_empty_planes_all_axes(threshold=0, min_percent=0.001, margin=25)
            # Use this cropping only to update z_max and not z_min as it is the matched slide
            bbox["z_max"] = microct_ln.params["crop"]["bounding_box"]["z_max"] + bbox["z_min"]
            print("Lymph node {}: bbox after cropping: {}.".format(ln_key, bbox))
            # Not saving bounding box for the individual lymph nodes
            microct_ln.update_params({"crop": {}})

            self.update_params({ln_key: {"bounding_box": bbox}}, base_dict=self.params["lymph_nodes"])

            if save:
                saving_folder = os.path.join(self.result_folder, "lymph_nodes")
                os.makedirs(saving_folder, exist_ok=True)
                microct_ln.data = self.data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]
                patch_path = os.path.join(saving_folder, f"{ln_key}.mha")
                microct_ln.save(saving_path=patch_path, uint8_format=False)

        if len(lymph_nodes_to_discard) > 0:
            print("Discarding lymph nodes: {} due to no reliable match found.".format(lymph_nodes_to_discard))
            he_slide.params["lymph_nodes"] = {k: v for k, v in he_slide.params["lymph_nodes"].items() if k not in lymph_nodes_to_discard}
            he_slide.update_params(he_slide.params["lymph_nodes"])

    def get_individual_LN(self, key, delete_pad=False, crop_z_range=True):
        """Get an individual lymph node microCT volume from the whole block microCT volume.

        Args:
            key (str): The key of the lymph node.
            delete_pad (bool, optional): Whether to delete the padding added during registration. Defaults to False.
            crop_z_range (bool, optional): Whether to crop the z range. Defaults to True.
        Returns:
            MicroCTVolume: The individual lymph node microCT volume.
        """
        if "lymph_nodes" in self.params.keys():
            if key in self.params["lymph_nodes"].keys():
                bbox = self.params["lymph_nodes"][key]["bounding_box"].copy()
                microct_ln = MicroCTVolumeLn(
                    path=self.path,
                    reembedded=self.reembedded,
                    add_slope_slide_to_discard=self.params["z"]["add_slope"],
                    result_folder=self.result_folder,
                    load_data=False,
                    ln_key=key,
                    debug=self.debug,
                )
                if delete_pad:
                    padding_he = self.params["registration"]["padding"]
                    bbox["x_min"] = max(0, bbox["x_min"] - padding_he[2][0])
                    bbox["x_max"] -= padding_he[2][0]
                    bbox["y_min"] = max(0, bbox["y_min"] - padding_he[1][0])
                    bbox["y_max"] -= padding_he[1][0]
                    bbox["z_min"] = max(0, bbox["z_min"] - padding_he[0][0])
                    bbox["z_max"] -= padding_he[0][0]
                if crop_z_range:
                    microct_ln.data = self.data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]
                    return microct_ln
                else:
                    microct_ln.data = self.data[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], :]
                    return microct_ln, bbox["z_min"], bbox["z_max"]

        raise Exception("Please extract individual lymph nodes before getting them.")

    def get_block_surface_z_min(self, key, percentile=1.0, margin=5, xy_step=4):
        """Highest slice of the block surface above a lymph node, where the air above the block ends.

        The z_min of a lymph node is the plane matched with the H&E section, a flat cut, while the
        surface of the block can be tilted by tens of slices across a node, so the cut drops the tissue
        of its upper side. A volume registered as a whole, like the LSFM one, holds that tissue, and
        starting the micro-CT at the surface keeps it. The surface is the strongest contrast of the
        volume, air against paraffin, which makes it robust where a tissue threshold is not.

        Args:
            key (str): The key of the lymph node.
            percentile (float, optional): Percentile of the surface heights of the columns of the node
                footprint, low to reach the highest part of the surface without following a single
                bright speck in the air. Defaults to 1.0.
            margin (int, optional): Slices kept above that height. Defaults to 5.
            xy_step (int, optional): Step between the columns sampled in x and y. Defaults to 4.

        Returns:
            int: The slice of the whole block volume to start the lymph node at, never below its z_min.
        """
        bbox = self.params["lymph_nodes"][key]["bounding_box"]
        z_search_max = int(bbox.get("z_min_preprocessing", bbox["z_min"])) + 1
        footprint = self.data[bbox["x_min"] : bbox["x_max"] : xy_step, bbox["y_min"] : bbox["y_max"] : xy_step, :z_search_max]
        non_air = sitk.GetArrayViewFromImage(footprint) > (MICROCT_AIR_VALUE + MICROCT_PARAFFIN_VALUE) / 2  # (z, y, x)

        # First non-air slice of each column, for the columns that meet the block before z_min.
        has_surface = non_air.any(axis=0)
        if not has_surface.any():
            return int(bbox["z_min"])
        surface_z = non_air.argmax(axis=0)[has_surface]
        z_surface = int(np.floor(np.percentile(surface_z, percentile)))
        return int(min(bbox["z_min"], max(0, z_surface - margin)))

    def get_intensity_histogram(self, bins=1000, exclude_zeros=True, downsampling_factor=None, img=None):
        """Build the intensity histogram of the volume, downsampling it if needed.

        Args:
            bins (int): Number of bins used to build the histogram. Defaults to 1000.
            exclude_zeros (bool): If True, ignore zero-valued (background) voxels. Defaults to True.
            downsampling_factor (float, optional): Factor to downsample the volume before building the
                histogram to avoid loading a huge array into memory. If None, it is computed
                automatically so that no more than ~2e8 voxels are processed. Defaults to None.
            img (sitk.Image, optional): Image to analyze. Defaults to self.data.

        Returns:
            tuple[np.ndarray, np.ndarray]: Histogram counts and the corresponding bin centers.
        """
        if img is None:
            img = self.data

        # Automatically downsample large volumes to avoid memory issues (mirrors preprocess_intensity).
        if downsampling_factor is None:
            nb_pixels = 1
            for i in list(img.GetSize()):
                nb_pixels *= i
            downsampling_factor = 1
            if nb_pixels > 2e8:
                downsampling_factor = nb_pixels / 2e8
                print("Downsampling factor set to {} to avoid memory issues.".format(downsampling_factor))

        if downsampling_factor > 1:
            arr = sitk.GetArrayFromImage(self.resample_data(new_size=[int(dim / downsampling_factor) for dim in img.GetSize()], img=img))
        else:
            arr = sitk.GetArrayFromImage(img)

        arr = arr.flatten()
        if exclude_zeros:
            arr = arr[arr > 0]

        counts, bin_edges = np.histogram(arr, bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        return counts, bin_centers

    def find_air_paraffin_peaks(
        self,
        bins=1000,
        exclude_zeros=True,
        downsampling_factor=None,
        smooth_sigma=3.0,
        min_prominence_frac=0.02,
        min_height_frac=0.01,
        min_distance_frac=0.02,
        img=None,
        save_path=None,
    ):
        """Estimate the air and paraffin intensities from the modes of the volume intensity histogram.

        Paraffin is the most represented material in the block, so the tallest histogram peak is taken
        as paraffin. Air is the least attenuating material, so it appears as the left-most mode of the
        histogram. That air mode can be much shorter than the paraffin one (a few percent of its
        height), so it cannot be found by height alone: the histogram is first smoothed to suppress
        noise, then peaks are detected by *prominence* (how much a bump stands out from the surrounding
        valleys) rather than absolute height, and the left-most peak whose prominence and height exceed
        a fraction of the paraffin peak height is taken as air. Both thresholds are relative to the
        paraffin peak, so the detection is invariant to the acquisition intensity range.

        This assumes the volume is not clipped in intensity, i.e. air is still present in the histogram.
        If air is unclear, pass ``air_value`` explicitly to :meth:`normalize_to_paraffin`.

        Args:
            bins (int): Number of bins used to build the histogram. Defaults to 1000.
            exclude_zeros (bool): If True, ignore zero-valued (background) voxels. Defaults to True.
            downsampling_factor (float, optional): Factor to downsample the volume before building the
                histogram. If None, it is computed automatically. Defaults to None.
            smooth_sigma (float): Standard deviation, in bins, of the Gaussian smoothing applied to the
                histogram before peak detection. Defaults to 3.0.
            min_prominence_frac (float): Minimum peak prominence, as a fraction of the paraffin peak
                height, for a bump to be considered a genuine mode. Defaults to 0.02.
            min_height_frac (float): Minimum peak height, as a fraction of the paraffin peak height.
                Defaults to 0.01.
            min_distance_frac (float): Minimum distance between two peaks, as a fraction of the number
                of bins. Defaults to 0.02.
            img (sitk.Image, optional): Image to analyze. Defaults to self.data.
            save_path (str, optional): If given, save a figure of the smoothed histogram with the
                detected peaks for quality control. Defaults to None.

        Returns:
            tuple[float, float]: Estimated air and paraffin intensities.

        Raises:
            ValueError: If no air peak can be found on the left of the paraffin peak.
        """
        counts, bin_centers = self.get_intensity_histogram(
            bins=bins, exclude_zeros=exclude_zeros, downsampling_factor=downsampling_factor, img=img
        )
        smoothed = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)

        paraffin_idx = int(np.argmax(smoothed))
        paraffin_height = float(smoothed[paraffin_idx])
        paraffin_value = float(bin_centers[paraffin_idx])

        peak_idx, properties = find_peaks(
            smoothed,
            prominence=min_prominence_frac * paraffin_height,
            height=min_height_frac * paraffin_height,
            distance=max(1, int(min_distance_frac * bins)),
        )

        # Air is the left-most mode surviving the prominence/height thresholds.
        air_candidates = peak_idx[peak_idx < paraffin_idx]
        if air_candidates.size == 0:
            raise ValueError(
                "No air peak found on the left of the paraffin peak ({:.2f}). The volume may be clipped in "
                "intensity, or the thresholds (min_prominence_frac={}, min_height_frac={}) may be too "
                "strict. Pass air_value explicitly to normalize_to_paraffin.".format(paraffin_value, min_prominence_frac, min_height_frac)
            )
        air_idx = int(air_candidates[0])
        air_value = float(bin_centers[air_idx])

        print("Estimated air peak intensity: {:.2f}, paraffin peak intensity: {:.2f}".format(air_value, paraffin_value))

        if save_path is not None:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(bin_centers, counts, color="lightsteelblue", lw=0.8, label="Histogram")
            ax.plot(bin_centers, smoothed, color="steelblue", lw=1.5, label="Smoothed histogram")
            ax.plot(bin_centers[peak_idx], smoothed[peak_idx], "x", color="gray", label="Detected peaks")
            ax.axvline(air_value, color="tab:orange", ls="--", label="Air: {:.2f}".format(air_value))
            ax.axvline(paraffin_value, color="tab:green", ls="--", label="Paraffin: {:.2f}".format(paraffin_value))
            ax.set_xlabel("Intensity")
            ax.set_ylabel("Counts")
            ax.set_title("MicroCT intensity histogram with detected air and paraffin peaks")
            ax.legend()
            fig.savefig(save_path, bbox_inches="tight")
            plt.close(fig)

        return air_value, paraffin_value

    def normalize_to_paraffin(
        self,
        target_air_value=MICROCT_AIR_VALUE,
        target_paraffin_value=MICROCT_PARAFFIN_VALUE,
        output_max=MICROCT_OUTPUT_MAX,
        bins=1000,
        exclude_zeros=True,
        downsampling_factor=None,
        air_value=None,
        paraffin_value=None,
        save_path=None,
        **peak_kwargs,
    ):
        """Normalize the micro-CT intensities across samples using air and paraffin as reference materials.

        Air and paraffin have a fixed attenuation, so their histogram modes give two points of a
        per-sample calibration curve. The volume is linearly rescaled so that the air peak maps to
        ``target_air_value`` and the paraffin peak to ``target_paraffin_value``, which makes intensities
        comparable across samples even when they were acquired with different intensity ranges. Values
        are then clipped to ``[0, output_max]`` and stored as uint16.

        The result is stored on the calibrated scale (air=0, paraffin=4000), not on the legacy
        air=0 / paraffin=100 / max=255 scale. See :data:`hist3d.helper.utils.MICROCT_PARAFFIN_VALUE`
        for why, and use :func:`hist3d.helper.utils.microct_intensity` to express a threshold applied
        to this volume. uint16 is exact here: the calibration maps each distinct raw input level to a
        distinct output level, so no acquisition detail is lost relative to float32 while halving the
        memory of a volume that reaches ~8.7e9 voxels.

        The rescaling is applied one z-slice at a time. The equivalent whole-volume SimpleITK
        expression (``Cast`` -> multiply -> add -> ``Clamp``) holds four full-size temporaries at
        once and peaks at ~7x the raw volume, which is ~121 GB on the largest block.

        Args:
            target_air_value (float): Reference air intensity shared across samples. Defaults to 0.
            target_paraffin_value (float): Reference paraffin intensity shared across samples. Defaults to 4000.
            output_max (int): Upper bound of the output range after clipping. Defaults to 10200 (2.55x
                paraffin, the same relative window as the legacy 0-100-255 scale).
            bins (int): Number of bins used to estimate the peaks. Defaults to 1000.
            exclude_zeros (bool): If True, ignore zero-valued (background) voxels when estimating the peaks. Defaults to True.
            downsampling_factor (float, optional): Factor to downsample the volume when estimating the peaks.
                If None, it is computed automatically. Defaults to None.
            air_value (float, optional): Precomputed air intensity. If None, it is estimated from the histogram.
            paraffin_value (float, optional): Precomputed paraffin intensity. If None, it is estimated from the histogram.
            save_path (str, optional): Path to save the peak detection figure for quality control. Defaults to None.
            **peak_kwargs: Extra arguments forwarded to :meth:`find_air_paraffin_peaks` (smoothing and
                peak detection thresholds).
        """
        if air_value is None or paraffin_value is None:
            estimated_air, estimated_paraffin = self.find_air_paraffin_peaks(
                bins=bins,
                exclude_zeros=exclude_zeros,
                downsampling_factor=downsampling_factor,
                img=self.data,
                save_path=save_path,
                **peak_kwargs,
            )
            air_value = estimated_air if air_value is None else air_value
            paraffin_value = estimated_paraffin if paraffin_value is None else paraffin_value

        if paraffin_value <= air_value:
            raise ValueError(
                "Paraffin value ({}) must be strictly greater than the air value ({}) to rescale.".format(paraffin_value, air_value)
            )
        if target_paraffin_value <= target_air_value:
            raise ValueError(
                "target_paraffin_value ({}) must be strictly greater than target_air_value ({}).".format(
                    target_paraffin_value, target_air_value
                )
            )

        # Affine calibration through the two reference materials, then clip to [0, output_max].
        scale = (target_paraffin_value - target_air_value) / (paraffin_value - air_value)
        offset = target_air_value - scale * air_value
        print(
            "Scaling micro-CT intensities by {:.4f} with offset {:.2f} (air {:.2f} -> {}, paraffin {:.2f} -> {}).".format(
                scale, offset, air_value, target_air_value, paraffin_value, target_paraffin_value
            )
        )

        if output_max > np.iinfo(np.uint16).max:
            raise ValueError("output_max ({}) does not fit in uint16, which the volume is stored as.".format(output_max))

        # Every threshold applied to this volume downstream is derived from MICROCT_PARAFFIN_VALUE
        # via `microct_intensity`, so calibrating onto a different scale puts the data and the
        # thresholds in different units. That failure is silent and total rather than partial: with
        # the volume on the legacy 0-255 scale, the 1.15x-paraffin tissue cut-off lands at 4600 and
        # zeroes every voxel, leaving a completely black block.
        if (target_air_value, target_paraffin_value) != (MICROCT_AIR_VALUE, MICROCT_PARAFFIN_VALUE):
            warnings.warn(
                "normalize_to_paraffin called with air={}/paraffin={} instead of the pipeline scale "
                "air={}/paraffin={}. Thresholds from hist3d.helper.utils.microct_intensity assume the "
                "latter and will not match this volume.".format(
                    target_air_value, target_paraffin_value, MICROCT_AIR_VALUE, MICROCT_PARAFFIN_VALUE
                ),
                RuntimeWarning,
            )

        # Stream slice by slice into a preallocated uint16 buffer (see the note in the docstring).
        # sitk.GetArrayViewFromImage would return a view into the temporary returned by the slicing,
        # which is freed immediately, so the slice has to be copied out with GetArrayFromImage.
        size_x, size_y, size_z = self.data.GetSize()
        spacing, origin, direction = self.data.GetSpacing(), self.data.GetOrigin(), self.data.GetDirection()
        normalized = np.empty((size_z, size_y, size_x), dtype=np.uint16)
        for z in range(size_z):
            slice_np = sitk.GetArrayFromImage(self.data[:, :, z]).astype(np.float32)
            slice_np *= scale
            slice_np += offset
            np.clip(slice_np, 0.0, float(output_max), out=slice_np)
            normalized[z] = np.rint(slice_np).astype(np.uint16)

        # Release the source before GetImageFromArray copies the buffer, so only two full-size
        # arrays are ever alive at once instead of three.
        self.data = None
        gc.collect()
        self.data = sitk.GetImageFromArray(normalized)
        del normalized
        self.data.SetSpacing(spacing)
        self.data.SetOrigin(origin)
        self.data.SetDirection(direction)

        self.update_params(
            {
                "paraffin_normalization": {
                    "air_value": air_value,
                    "paraffin_value": paraffin_value,
                    "target_air_value": target_air_value,
                    "target_paraffin_value": target_paraffin_value,
                    "scale": scale,
                    "offset": offset,
                    "output_max": output_max,
                }
            }
        )


class MicroCTVolumeLn(MicroCTVolume):
    def __init__(self, ln_key, path, **kwargs):
        super().__init__(path, ln_key=ln_key, **kwargs)

        self.patch_z_refinement = None

    def set_patch_z_refinement(self, refinement):
        self.patch_z_refinement = refinement

    def find_best_ln_match(
        self,
        he_slide,
        whole_block_matched_slide,
        testing_range=None,
        ct_segmentation=False,
        metric_threshold=1.4,
        reg_coeff_noise=0.5,
    ):
        """Find the best matching slide within the micro-CT z slices for single lymph node with the H&E slide.

        Args:
            he_slide (hist3d.image.HESlide): H&E slide that was registered with the microCT volume whole block.
            whole_block_matched_slide (int): The z index of the matched slide for the whole block microCT volume.
            testing_range (list, optional): Range of z slices to test. Defaults to None.
            ct_segmentation (bool, optional): Whether to replace artifacts in the microCT slide before matching. Defaults to False.
            metric_threshold (float, optional): Threshold to consider a match reliable. Defaults to 1.55.
            exclude_noisy_slices (bool, optional): Exclude slices detected as noisy by speckle/high-frequency metrics. Defaults to True.
            noise_percentile (float, optional): Percentile threshold for noisy-slice detection. Defaults to 85.

        Returns:
            int: The z index of the best matching slide.
        """
        if self.ln_key is None:
            raise Exception("This function is only for LN microCT volume.")

        resolution_um = np.array(self.data.GetSpacing()[:2]) * 1e3
        he_ln = he_slide.get_individual_LN(self.ln_key, resolution_um)

        # Better otsu than annotation-based segmentation to get also small sourroudings materials that can help to match.
        he_ln.data = he_ln.otsu_segmentation()

        if not he_slide.registered:
            he_ln.adapt_raw_ln_with_initial_alignment(whole_slide_params=he_slide.params)

        he_np = sitk.GetArrayFromImage(he_ln.data)
        mask_he = he_np > 0
        # Resize because sometimes one pixel is not exactly the same size due to rounding
        # Even if raw H&E LN, the bounding box of the microct is adapted to be the same
        he_np = cv2.resize(he_np, dsize=(self.data.GetSize()[0], self.data.GetSize()[1]), interpolation=cv2.INTER_LINEAR)
        mask_he = cv2.resize(
            mask_he.astype(np.uint8), dsize=(self.data.GetSize()[0], self.data.GetSize()[1]), interpolation=cv2.INTER_NEAREST
        )
        mask_he = mask_he.astype(bool)

        saving_folder = os.path.join(self.result_folder, "preprocessing")
        os.makedirs(saving_folder, exist_ok=True)

        he_np = gaussian_filter(he_np, sigma=1.0)

        max_shape = max(he_np.shape[0], he_np.shape[1])
        if max_shape > 512:
            resize_size = 512
        elif max_shape > 256:
            resize_size = 256
        else:
            resize_size = 128

        preprocessing_pipe = PreprocessingPipeline(
            sample=self, dino_model_weights="facebook/dinov3-vits16plus-pretrain-lvd1689m", dino_resize_size=resize_size
        )

        if testing_range is None:
            testing_range = [0, self.data.GetSize()[2]]

        metrics_dict = {
            "mutual_information": [],
            "ssim": [],
            "radon": [],
            "dino": [],
            "high_freq_ratio": [],
        }

        ct_np_list = []  # preprocessed CT slices kept for a single batched DINO pass
        for i in range(testing_range[0], testing_range[1]):
            self.set_current_slide(z_index=i)

            # Noise indicators computed on H&E ROI to ignore irrelevant background.
            ct_np = sitk.GetArrayFromImage(self.current_slide.data).astype(np.float32)
            high_freq_val = preprocessing_pipe.highfreq_ratio(ct_np, mask=mask_he)
            metrics_dict["high_freq_ratio"].append(float(high_freq_val))

            if ct_segmentation and len(np.unique(ct_np)) > 1:
                self.current_slide.segmentation()
            # Rescale from HU to 0-255
            ct_np = sitk.GetArrayFromImage(self.current_slide.data).astype(np.float32)
            ct_np = gaussian_filter(ct_np, sigma=1.0)
            ct_matched = match_histograms(ct_np, he_np, channel_axis=None)

            metrics_dict["mutual_information"].append(preprocessing_pipe.compute_masked_mutual_information(he_np, ct_np, mask_he))
            metrics_dict["ssim"].append(preprocessing_pipe.compute_masked_ssim(he_np, ct_matched, mask_he))
            metrics_dict["radon"].append(preprocessing_pipe.compute_masked_radon_similarity(he_np, ct_np, mask_he))
            ct_np_list.append(ct_np)

        # DINO: H&E features are identical for every slice (compute once), CT slices batched in one pass.
        he_dino_lhs = preprocessing_pipe.get_dino_features_batched([he_np], pad=0)[0]
        ct_dino_lhs = preprocessing_pipe.get_dino_features_batched(ct_np_list, pad="median")
        for i in range(len(ct_np_list)):
            dino_cls, dino_token, _ = preprocessing_pipe._dino_scores_from_lhs(he_dino_lhs, ct_dino_lhs[i])
            # 25% cls and 75% token as the token similarity is more local and can better capture the fine details that are important for matching the LN planes, while the cls similarity is more global and can be affected by other structures in the slide.
            metrics_dict["dino"].append(0.25 * np.array(dino_cls) + 0.75 * np.array(dino_token))

        save_json(metrics_dict, os.path.join(saving_folder, "{}_all_metrics.json".format(self.ln_key)))

        fig, ax = plt.subplots(ncols=len(metrics_dict) + 1, figsize=(4 * (len(metrics_dict) + 1), 4), layout="constrained")
        for i, (metric_name, metric_list) in enumerate(metrics_dict.items()):
            metric_list = gaussian_filter1d(metric_list, sigma=2)
            ax[i].plot(metric_list)
            if metric_name == "high_freq_ratio":
                ax[i].set_title(f"{metric_name.upper()}: coeff={reg_coeff_noise}")
            else:
                max_idx = np.argmax(metric_list)
                ax[i].set_title(f"{metric_name.upper()}: max at {max_idx}")

        all_metrics = (
            np.array(metrics_dict["mutual_information"])
            + np.array(metrics_dict["ssim"])
            + np.array(metrics_dict["radon"])
            + np.array(metrics_dict["dino"])
            - reg_coeff_noise * np.array(metrics_dict["high_freq_ratio"])  # Penalize high frequency ratio as it is a noise proxy
        )

        # Zero out if ANY metric is bad (very strict)
        mask_any_bad = (
            (np.array(metrics_dict["mutual_information"]) <= 1e-6)
            | (np.array(metrics_dict["ssim"]) <= 1e-6)
            | (np.array(metrics_dict["radon"]) <= 1e-6)
            | (np.array(metrics_dict["dino"]) <= 1e-6)
            | (np.array(metrics_dict["high_freq_ratio"]) >= 0.8)
        )
        all_metrics[mask_any_bad] = 0.0

        all_metrics = gaussian_filter1d(all_metrics, sigma=2)

        # Go beyond the whole block matched slide only if no good match found
        if np.max(all_metrics[: whole_block_matched_slide + 1]) >= metric_threshold:
            matched_z = np.argmax(all_metrics[: whole_block_matched_slide + 1])
        else:
            matched_z = np.argmax(all_metrics)

        reliable = True
        if all_metrics[matched_z] < metric_threshold:
            reliable = False
            print("Warning: No good match found for LN {}.".format(self.ln_key))

        ax[-1].plot(all_metrics)
        ax[-1].set_title(f"All metrics combined: max at {matched_z}")

        plt.savefig(os.path.join(saving_folder, "{}_all_metrics_plot.pdf".format(self.ln_key)), bbox_inches="tight")
        plt.close(fig)

        # For visualization
        self.set_current_slide(z_index=int(whole_block_matched_slide))
        ct_np_before = sitk.GetArrayFromImage(self.current_slide.data)

        self.set_current_slide(z_index=int(matched_z))
        ct_np_after = sitk.GetArrayFromImage(self.current_slide.data)

        fig, ax = plt.subplots(ncols=3, figsize=(18, 8), layout="constrained")
        ax[0].imshow(he_np, cmap="gray")
        ax[0].set_title("H&E")
        ax[1].imshow(ct_np_before, cmap="gray")
        ax[1].set_title("MicroCT z={}".format(whole_block_matched_slide))
        ax[2].imshow(ct_np_after, cmap="gray")
        ax[2].set_title("MicroCT z={} after LN plane refinement".format(matched_z))
        fig.suptitle("LN {} before and after plane matching".format(self.ln_key))
        plt.savefig(os.path.join(saving_folder, "{}_plane_matching.pdf".format(self.ln_key)), bbox_inches="tight")
        plt.close(fig)

        return matched_z, reliable

    def convert_to_whole_block_coord(self, bbox_whole_block, padding_whole_block):
        """Convert the ct coord of self.patch_locations from the indiviudal lymph node space to the whole block space.

        Args:
            bbox_whole_block (dict): Bounding box of the individual lymph node in the whole block.
            padding_whole_block (list): Padding information for the whole block registration.

        Raises:
            Exception: If the function is called for a non-individual lymph node microCT volume.
        """
        if self.ln_key is None:
            raise Exception("This function is only for individual lymph node microCT volume.")

        if "z_ct" in self.patch_locations.columns:
            z_ct = self.patch_locations["z_ct"] + bbox_whole_block["z_min"] - padding_whole_block[0][0]
        else:
            z_ct_min = bbox_whole_block["z_min"] - padding_whole_block[0][0]
            z_ct_max = bbox_whole_block["z_max"] - padding_whole_block[0][0]

        x_ct = self.patch_locations["x_ct"] + bbox_whole_block["x_min"] - padding_whole_block[2][0]
        y_ct = self.patch_locations["y_ct"] + bbox_whole_block["y_min"] - padding_whole_block[1][0]

        if "z_ct" in self.patch_locations.columns:
            self.patch_locations["z_ct_wb"] = z_ct
        else:
            self.patch_locations["z_ct_min_wb"] = z_ct_min
            self.patch_locations["z_ct_max_wb"] = z_ct_max

        self.patch_locations["x_ct_wb"] = x_ct
        self.patch_locations["y_ct_wb"] = y_ct

    def crop_background(self, mid_z_index=None, gaussian_sigma=0.2, margin=25):
        if "crop" not in self.params.keys() or "bounding_box" not in self.params["crop"].keys():
            data_tmp = sitk.Image(self.data)
            self.segmentation(close=True, mid_z_index=mid_z_index, gaussian_sigma=gaussian_sigma)
            self.segmentation_mask.mask = self.segmentation_mask.keep_largest_centered_cc(center_threshold=0.25, do_erosion=False)
            self.data = self.segmentation_mask.apply_mask(self.data)
            _ = self.remove_empty_planes_all_axes(threshold=0, min_percent=0.001, margin=margin)
        else:
            print("Using existing data for cropping background.")
            data_tmp = self.data
        bbox = self.params["crop"]["bounding_box"]
        self.data = data_tmp[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]

    def registration_preprocessing(self, mid_z_index=0, crop_gaussian_sigma=0.2, crop_margin=25):
        # mid_z_index=0 because the matching slide with H&E and so with the most tissue is the first one
        self.crop_background(mid_z_index=mid_z_index, gaussian_sigma=crop_gaussian_sigma, margin=crop_margin)
        if mid_z_index is not None:
            # The slice is counted from the volume before the crop, which can drop slices above it.
            mid_z_index = int(np.clip(mid_z_index - self.params["crop"]["bounding_box"]["z_min"], 0, self.data.GetSize()[2] - 1))
        data_tmp = sitk.Image(self.data)
        non_seg_data = sitk.Image(self.data)
        self.data = data_tmp
        self.segmentation(close=False, mid_z_index=mid_z_index)
        self.data = self.rescaling_based_on_mask()
        return non_seg_data

    def rescaling_based_on_mask(self):
        # Get min/max of tissue region only
        stats = sitk.LabelStatisticsImageFilter()
        stats.Execute(self.data, self.segmentation_mask.mask)
        tissue_min = stats.GetMinimum(1)  # label=1 for the mask
        tissue_max = stats.GetMaximum(1)

        print(f"Original tissue HU range: {tissue_min:.1f} to {tissue_max:.1f}")

        # Normalize only tissue values to 0-255
        # Create a copy of the data
        normalized = sitk.Cast(self.data, sitk.sitkFloat32)

        # Subtract min, divide by range, multiply by 255
        normalized = (normalized - tissue_min) / (tissue_max - tissue_min) * 255

        # Cast to uint8
        normalized = sitk.Cast(normalized, sitk.sitkUInt8)

        # Apply mask to set background to 0
        normalized = sitk.Mask(normalized, self.segmentation_mask.mask)
        print(f"Normalized data type: {normalized.GetPixelIDTypeAsString()}")

        return normalized

    def plane_to_volume_registration(self, plane_data, saving_dir):
        """Find the matching plane into the microct volume that corresponds to the plane_data with rotation of all axes, not just Z.

        Args:
            plane_data (sitk.Image or np.ndarray): Plane data to register with the microCT volume.
            saving_dir (str): Path to save the registration checkpoints and logs.
        """
        if isinstance(plane_data, sitk.SimpleITK.Image):
            plane_data = sitk.GetArrayFromImage(plane_data)

        ct_reg = sitk.GetArrayFromImage(self.data)
        print(f"HE shape: {plane_data.shape}, CT shape: {ct_reg.shape}")

        plane_to_vol = Rigid2DTo3DRegistration(
            fixed_slide=plane_data,
            moving_volume=ct_reg,
            loss_name="mi",
            loss_args={"num_bins": 23},
            scheduler_patience=20,
            use_coarse_search=False,
            optimize_inplane_rotation=True,
            initial_rotation=[0, 0, 0],
            initial_inplane_rotation=0,
            initial_z_translation=0,
            lr=1e-2,
            resolution_schedule=[(0, 1)],
            rotation_bounds_deg=(-10, 10),
            max_cache_size_dataset=1,
            scale_factor_grid_sampling=1,
            z_translation_bounds=[-0.5, 0.0],
            use_soft_constraints=True,
            constraint_penalty_weight=1.0,
            optimize_inplane_scale=True,
            initial_inplane_scale=1.0,
            align_sizes=False,  # Because whole block registration was not precised so we cannot guarantee that the matched slide is exactly the same as the one in the original volume #TODO: Try both
        )

        checkpoints_files = sorted(glob.glob(os.path.join(saving_dir, "plane_to_volume", "*/checkpoints/*.ckpt")))
        if len(checkpoints_files) > 0:
            print("Load the last checkpoint for the affine registration: {}.".format(checkpoints_files[-1]))
            plane_to_vol.checkpoints_path = checkpoints_files[-1]
            plane_to_vol.load_checkpoints()
        else:
            tb_logger = pl_loggers.TensorBoardLogger(save_dir=saving_dir, name="plane_to_volume")
            trainer = Trainer(
                max_epochs=200, logger=tb_logger, log_every_n_steps=1, callbacks=[LearningRateMonitor(logging_interval="epoch")]
            )
            trainer.fit(plane_to_vol)

        # Set the current slide
        # We keep only plane rotation_angles and z_translation. The other params are reinitialized
        device = plane_to_vol.inplane_translation.device
        plane_to_vol.inplane_translation = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.float32, device=device))
        plane_to_vol.inplane_rotation = torch.nn.Parameter(torch.zeros(1, 1, dtype=torch.float32, device=device))
        plane_to_vol.inplane_scale = torch.nn.Parameter(torch.ones(1, 1, dtype=torch.float32, device=device))

        dataset_sample = plane_to_vol.dataset[0]
        extracted_slice = plane_to_vol.apply_transform(
            dataset_sample["moving_img"].unsqueeze(0).to(device), dataset_sample["fixed_img"].unsqueeze(0).to(device)
        )

        arr = extracted_slice.detach().cpu().numpy()[0, 0]

        # Persist a compact plane->volume mapping config for downstream patch correspondence.
        plane_h, plane_w = int(dataset_sample["fixed_img"].shape[-2]), int(dataset_sample["fixed_img"].shape[-1])
        vol_d, vol_h, vol_w = (
            int(dataset_sample["moving_img"].shape[-3]),
            int(dataset_sample["moving_img"].shape[-2]),
            int(dataset_sample["moving_img"].shape[-1]),
        )
        self.update_params(
            {
                "rotation_angles_rad": [
                    float(plane_to_vol.rotation_angles[0, 0].detach().cpu().item()),
                    float(plane_to_vol.rotation_angles[0, 1].detach().cpu().item()),
                ],
                "z_translation_norm": float(plane_to_vol.z_translation[0, 0].detach().cpu().item()),
                "scale_factor_grid_sampling": float(plane_to_vol.scale_factor_grid_sampling),
                "align_corners": bool(plane_to_vol.align_corners),
                "plane_shape_hw": [plane_h, plane_w],
                "volume_shape_dhw": [vol_d, vol_h, vol_w],
            },
            base_dict=self.params["registration"]["plane_to_volume"],
        )

        if self.debug:
            plt.figure(figsize=(10, 10))
            plt.imshow(arr, cmap="gray")
            plt.title("Extracted slice after plane to volume registration")
            plt.show()

        data_sitk = sitk.GetImageFromArray(arr)
        data_sitk.SetSpacing(self.data.GetSpacing()[:2])

        self.current_slide = MicroCTSlide(
            path=self.path,
            data=data_sitk,
            z_index="z_{}_y_{}_x_{}".format(
                plane_to_vol.z_translation[0, 0].item(),
                plane_to_vol.rotation_angles[0, 0].item(),
                plane_to_vol.rotation_angles[0, 1].item(),
            ),
            result_folder=self.result_folder,
            with_cassette=self.with_cassette,
            reembedded=self.reembedded,
            sampling_factor=self.sampling_factor,
            ln_key=self.ln_key,
            debug=self.debug,
        )

        # plane mapper to get where in z the slide spans to then refine the cropping of the volume (z_min)
        # the volume is then reset to that bounds after all the registration steps between H&E and microCT
        if (
            "mapped_plane_corners_to_volume_z" not in self.params["registration"]["plane_to_volume"].keys()
            and "crop_z_range" in self.params["registration"]["plane_to_volume"].keys()
        ):
            plane_mapper = self.get_plane_coordinate_mapper()
            vol_info = plane_mapper.map_patch_corners(top_left_yx=(0, 0), patch_size_hw=[plane_h, plane_w])["volume_corners_xyz"]
            z_corner = vol_info[:, -1] + self.params["registration"]["plane_to_volume"]["crop_z_range"][0]
            print("Mapped plane corners to volume coordinates (z coordinate): {}".format(z_corner))
            self.update_params(
                {
                    "mapped_plane_corners_to_volume_z": list(z_corner),
                },
                base_dict=self.params["registration"]["plane_to_volume"],
            )

    def get_plane_coordinate_mapper(self):
        """Build a PlaneCoordinateMapper from stored plane-to-volume registration params."""
        reg_params = self.params.get("registration", {})
        if "plane_to_volume" not in reg_params:
            raise ValueError("No plane_to_volume parameters found. Run plane_to_volume_registration first.")

        p = reg_params["plane_to_volume"]
        return PlaneCoordinateMapper(
            rotation_angles_rad=p["rotation_angles_rad"],
            z_translation_norm=p["z_translation_norm"],
            plane_shape_hw=p["plane_shape_hw"],
            volume_shape_dhw=p["volume_shape_dhw"],
            inplane_rotation_rad=p.get("inplane_rotation_rad", 0.0),
            inplane_translation_norm=p.get("inplane_translation_norm", (0.0, 0.0)),
            inplane_scale=p.get("inplane_scale", 1.0),
            scale_factor_grid_sampling=p.get("scale_factor_grid_sampling", 1.0),
            align_corners=p.get("align_corners", True),
        )

    def add_plane_z_bounds_to_patches(self, patch_locations_df, ct_patch_size):
        """Add all 4 corner Z coordinates to patch locations using PlaneCoordinateMapper.

        For each patch location, maps the 4 corners to 3D volume coordinates
        and stores the Z value at each corner. This allows extracting the exact oblique plane.

        Corners are in order: top-left, top-right, bottom-right, bottom-left

        Args:
            patch_locations_df (pd.DataFrame): DataFrame with x_ct, y_ct columns
            ct_patch_size (int): Size of the CT patch

        Returns:
            pd.DataFrame: Input DataFrame with added z_plane_tl, z_plane_tr, z_plane_br, z_plane_bl columns
        """
        if "plane_to_volume" not in self.params.get("registration", {}):
            print("No plane_to_volume registration found. Skipping Z plane bounds computation.")
            return patch_locations_df

        print("Computing Z plane corner coordinates for each patch location using PlaneCoordinateMapper...")
        plane_mapper = self.get_plane_coordinate_mapper()

        z_plane_tls = []  # top-left
        z_plane_trs = []  # top-right
        z_plane_brs = []  # bottom-right
        z_plane_bls = []  # bottom-left

        crop_range_min = self.params["registration"]["plane_to_volume"]["crop_z_range"][0]

        for idx, row in patch_locations_df.iterrows():
            # Map patch corners from plane coordinates to volume coordinates
            patch_corner_result = plane_mapper.map_patch_corners(
                top_left_yx=(row["y_ct"], row["x_ct"]), patch_size_hw=(ct_patch_size, ct_patch_size)
            )
            volume_corners_xyz = patch_corner_result["volume_corners_xyz"]

            # Extract Z coordinates for each corner
            # Order from map_patch_corners: TL, TR, BR, BL
            z_plane_tls.append(float(volume_corners_xyz[0, 2] + crop_range_min))
            z_plane_trs.append(float(volume_corners_xyz[1, 2] + crop_range_min))
            z_plane_brs.append(float(volume_corners_xyz[2, 2] + crop_range_min))
            z_plane_bls.append(float(volume_corners_xyz[3, 2] + crop_range_min))

        patch_locations_df["z_plane_tl"] = z_plane_tls
        patch_locations_df["z_plane_tr"] = z_plane_trs
        patch_locations_df["z_plane_br"] = z_plane_brs
        patch_locations_df["z_plane_bl"] = z_plane_bls

        print(f"Added z_plane corner coordinates (tl, tr, br, bl) to {len(patch_locations_df)} patches.")
        return patch_locations_df
