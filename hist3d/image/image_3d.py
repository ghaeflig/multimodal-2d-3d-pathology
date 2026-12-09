import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

from hist3d.helper.utils import add_project_root, get_outlier_threshold, save_json
from hist3d.image.image import ImageData
from hist3d.image.mask import Mask
from hist3d.registration.initial_alignment_3d import (
    PrincipalFrameAlign3D,
    RobustInitialAlign3D,
)


class ImageData3D(ImageData):
    def __init__(self, path=None, type_str="image_data_3d", result_folder=add_project_root("results"), landmarks_file=None, debug=False):
        """Class to handle 3D image data.

        Args:
            path (str, optional): Path to the image file. Defaults to None.
            type_str (str, optional): Type of the image data. Defaults to "image_data_3d".
            result_folder (str, optional): Folder to save results. Defaults to add_project_root("results").
            landmarks_file (str, optional): Path to landmarks file. Defaults to None.
            debug (bool, optional): Enable debug mode. Defaults to False.
        """
        super().__init__(path=path, type_str=type_str, result_folder=result_folder, landmarks_file=landmarks_file, debug=debug)

        self.set_params_axis()
        self.current_axis = 2
        self.slide_to_discard = (
            self.params[self.params_axis_keys[self.current_axis]]["slide_to_discard"]
            if hasattr(self.params[self.params_axis_keys[self.current_axis]], "slide_to_discard")
            else None
        )

    def guess_matching_slide(self, axis=2):
        """Guess the matching slide index from the first low-slope point after a reliable extrema.

        The method detects reliable extrema in the slope of slide means (orientation agnostic), then
        returns the first index after that peak where the slope is close to zero and remains
        stable for a short run. If this point cannot be detected reliably, warnings are
        emitted and fallback estimates are used.

        Args:
            axis (int, optional): Axis along which to compute the guess. Defaults to 2.

        Returns:
            int: Estimated matching slide index.
        """
        self.current_axis = axis
        slide_means, _ = self.compute_slide_stats(axis=axis)

        x_range = np.arange(0, len(slide_means), dtype=int)

        # Degenerate cases where slope-based peak detection is not meaningful.
        if len(slide_means) == 0:
            warnings.warn("Cannot guess matching slide on empty volume. Returning 0.", RuntimeWarning)
            guessed_slide = 0
        elif len(slide_means) < 3:
            warnings.warn(
                "Too few slides for reliable slope peak detection. Falling back to maximum mean slide.",
                RuntimeWarning,
            )
            guessed_slide = int(np.argmax(slide_means))
        else:
            slope_mean = np.gradient(slide_means, x_range)

            # Smooth slope to reduce local fluctuations while preserving early trends.
            window = max(3, int(0.03 * len(slope_mean)))
            if window % 2 == 0:
                window += 1
            kernel = np.ones(window, dtype=float) / window
            slope_smooth = np.convolve(slope_mean, kernel, mode="same")

            # Local extrema candidates to support both block orientations.
            local_maxima = np.where((slope_smooth[1:-1] > slope_smooth[:-2]) & (slope_smooth[1:-1] >= slope_smooth[2:]))[0] + 1
            local_minima = np.where((slope_smooth[1:-1] < slope_smooth[:-2]) & (slope_smooth[1:-1] <= slope_smooth[2:]))[0] + 1
            all_extrema = np.unique(np.concatenate([local_maxima, local_minima]))

            # Robust threshold based on absolute slope to avoid orientation assumptions.
            abs_slope = np.abs(slope_smooth)
            abs_median = np.median(abs_slope)
            abs_mad = np.median(np.abs(abs_slope - abs_median))
            robust_sigma = 1.4826 * abs_mad
            if robust_sigma == 0:
                robust_sigma = np.std(abs_slope)
            threshold = abs_median + 3.0 * robust_sigma

            reliable_extrema = all_extrema[abs_slope[all_extrema] >= threshold]

            if len(reliable_extrema) > 0:
                # Prioritize strongest extrema, then earliest index in case of ties.
                candidate_extrema = sorted([int(i) for i in reliable_extrema], key=lambda i: (-abs_slope[i], i))

                min_run = max(3, int(0.01 * len(slope_smooth)))
                guessed_slide = None

                for extrema_idx in candidate_extrema:
                    extrema_value = float(slope_smooth[extrema_idx])
                    peak_height = abs(extrema_value)
                    low_abs_threshold = max(robust_sigma, 0.03 * peak_height)

                    # For positive extrema (maxima), near-zero region is expected on the right.
                    # For negative extrema (minima), near-zero region is often on the left.
                    if extrema_value >= 0:
                        search_ranges = [range(extrema_idx + 1, len(slope_smooth) - min_run + 1)]
                    else:
                        # Search left side from the closest window to the extrema backward.
                        search_ranges = [range(extrema_idx - min_run, -1, -1)]

                    for current_range in search_ranges:
                        for idx in current_range:
                            run = slope_smooth[idx : idx + min_run]
                            if np.all(np.abs(run) <= low_abs_threshold):
                                guessed_slide = int(idx)
                                break
                        if guessed_slide is not None:
                            break

                    # Secondary direction fallback if preferred side failed.
                    if guessed_slide is None:
                        if extrema_value >= 0:
                            opposite_range = range(extrema_idx - min_run, -1, -1)
                        else:
                            opposite_range = range(extrema_idx + 1, len(slope_smooth) - min_run + 1)

                        for idx in opposite_range:
                            run = slope_smooth[idx : idx + min_run]
                            if np.all(np.abs(run) <= low_abs_threshold):
                                guessed_slide = int(idx)
                                break

                    if guessed_slide is not None:
                        break

                if guessed_slide is None:
                    warnings.warn(
                        "Reliable slope extrema found but no stable near-zero slope detected around them. Falling back to first sign change around strongest extrema.",
                        RuntimeWarning,
                    )

                    strongest_extrema = int(candidate_extrema[0])
                    extrema_value = float(slope_smooth[strongest_extrema])
                    if extrema_value >= 0:
                        sign_change_right = np.where(slope_smooth[strongest_extrema + 1 :] <= 0)[0]
                        sign_change_left = np.where(slope_smooth[:strongest_extrema] <= 0)[0]
                    else:
                        sign_change_left = np.where(slope_smooth[:strongest_extrema] >= 0)[0]
                        sign_change_right = np.where(slope_smooth[strongest_extrema + 1 :] >= 0)[0]

                    if len(sign_change_left) > 0:
                        guessed_slide = int(sign_change_left[-1])
                    elif len(sign_change_right) > 0:
                        guessed_slide = int(strongest_extrema + 1 + sign_change_right[0])
                    else:
                        warnings.warn(
                            "No slope sign change found after strongest extrema. Falling back to extrema index.",
                            RuntimeWarning,
                        )
                        guessed_slide = strongest_extrema
            else:
                warnings.warn(
                    "No reliable slope extrema detected. Falling back to strongest absolute slope index.",
                    RuntimeWarning,
                )
                fallback_idx = int(np.argmax(abs_slope))
                if abs_slope[fallback_idx] > 0:
                    guessed_slide = fallback_idx
                else:
                    warnings.warn(
                        "Strongest absolute slope is null. Falling back to maximum mean slide.",
                        RuntimeWarning,
                    )
                    guessed_slide = int(np.argmax(slide_means))

        saving_folder = os.path.join(self.result_folder, "preprocessing")
        os.makedirs(saving_folder, exist_ok=True)
        fig, ax = plt.subplots(ncols=2, figsize=(10, 5))
        ax[0].plot(x_range, slide_means)
        ax[0].set_title("Slide means")
        ax[1].plot(x_range, slope_mean if len(slide_means) >= 3 else np.zeros_like(x_range, dtype=float))
        ax[1].axvline(guessed_slide, color="r", linestyle="--", label=f"guessed={guessed_slide}")
        ax[1].set_title("Slope of the slide means")
        plt.legend()
        plt.savefig(os.path.join(saving_folder, f"guessed_slide_axis_{axis}.pdf"), bbox_inches="tight")
        plt.close()

        key = self.params_axis_keys[axis]
        self.update_params({"guess_matching_slide": guessed_slide}, base_dict=self.params[key])
        return guessed_slide

    def set_slide_to_discard(self, axis=2):
        """Compute the outlier slides to discard based on the mean and std of the slides.

        Args:
            axis (int, optional): Axis along which to compute slides. Defaults to 2.
        """
        self.current_axis = axis
        slide_means, slide_stds = self.compute_slide_stats(axis=axis)

        x_range = np.arange(0, len(slide_means))
        add_slope = "add_slope" in self.params[self.params_axis_keys[axis]].keys() and self.params[self.params_axis_keys[axis]]["add_slope"]
        if add_slope:
            slope_mean = np.gradient(slide_means, x_range)
            slope_std = np.gradient(slide_stds, x_range)

        if self.debug:
            plt.plot(x_range, slide_means)
            plt.title("Slide means")
            plt.show()
            plt.boxplot(slide_means)
            plt.title("Slide means")
            plt.show()
            if add_slope:
                plt.plot(x_range, slope_mean)
                plt.title("Slope of the slide means")
                plt.show()
                plt.boxplot(slope_mean)
                plt.title("Slope of the slide means")
                plt.show()

            plt.plot(np.arange(0, len(slide_stds)), slide_stds)
            plt.title("Slide stds")
            plt.show()
            plt.boxplot(slide_stds)
            plt.title("Slide stds")
            plt.show()
            if add_slope:
                plt.plot(x_range, slope_std)
                plt.title("Slope of the slide stds")
                plt.show()
                plt.boxplot(slope_std)
                plt.title("Slope of the slide stds")
                plt.show()

        all_slides_to_discard = []
        slide_to_discard_mean = self.get_slide_to_discard_from_metric_list(slide_means, verify_continuity=True, axis=axis)
        all_slides_to_discard.extend(slide_to_discard_mean)
        slide_to_discard_std = self.get_slide_to_discard_from_metric_list(slide_stds, verify_continuity=True, axis=axis)
        all_slides_to_discard.extend(slide_to_discard_std)

        if add_slope:
            slide_to_discard_slope_mean = self.get_slide_to_discard_from_metric_list(slope_mean, verify_continuity=True, axis=axis)
            slide_to_discard_slope_std = self.get_slide_to_discard_from_metric_list(slope_std, verify_continuity=True, axis=axis)
            all_slides_to_discard.extend(slide_to_discard_slope_mean)
            all_slides_to_discard.extend(slide_to_discard_slope_std)

        all_slides_to_discard = sorted(list(set(all_slides_to_discard)))
        try:
            self.slide_to_discard = self.verify_continuity_slide_to_discard(all_slides_to_discard, max_diff_to_complete=0.15, axis=axis)
            range_too_keep = self.get_slide_range_to_keep(axis=axis)
            # Add a security margin of 1 slide
            # TODO: is it the best solution?
            self.slide_to_discard.extend([range_too_keep[0], range_too_keep[1]])
            self.slide_to_discard = sorted(self.slide_to_discard)
        except Exception:
            self.slide_to_discard = []

        # To be able to save as json (from int64 to int)
        self.slide_to_discard = [int(i) for i in self.slide_to_discard]

        key = self.params_axis_keys[axis]
        if hasattr(self.params[self.params_axis_keys[axis]], "add_slope"):
            self.update_params(
                {"slide_to_discard": self.slide_to_discard, "add_slope": self.params[key]["add_slope"]}, base_dict=self.params[key]
            )
        else:
            self.update_params({"slide_to_discard": self.slide_to_discard}, base_dict=self.params[key])

    def set_params_axis(self):
        if "z" not in self.params.keys():
            self.params["z"] = dict()
        self.update_params({"discarded": False}, base_dict=self.params["z"])
        if "y" not in self.params.keys():
            self.params["y"] = dict()
        self.update_params({"discarded": False}, base_dict=self.params["y"])
        if "x" not in self.params.keys():
            self.params["x"] = dict()
        self.update_params({"discarded": False}, base_dict=self.params["x"])
        self.params_axis_keys = ["x", "y", "z"]

    def get_slide(self, index, axis, img=None):
        """Get a specific slide (slice) from the 3D image data.

        Args:
            index (int): Index of the slide to retrieve.
            axis (int): Axis along which to get the slide (0, 1, or 2).
            img (sitk.Image, optional): Image from which to get the slide. Defaults to None.

        Returns:
            sitk.Image: The specified slide as a SimpleITK image.
        """
        if img is None:
            img = self.data

        if axis == 2:
            return img[:, :, index]
        elif axis == 1:
            return img[:, index, :]
        elif axis == 0:
            return img[index, :, :]
        else:
            raise ValueError("Axis must be 0, 1, or 2.")

    def create_empty_slide(self, axis=2, img=None):
        """Create empty slide.

        Args:
            axis (int, optional): Axis along which to create the empty slide. Defaults to 2.
            img (sitk.Image, optional): Image from which to create the empty slide. Defaults to None.

        Returns:
            sitk.Image: An empty slide as a SimpleITK image.
        """
        if img is None:
            img = self.data
        size = img.GetSize()
        if axis == 2:
            return sitk.Image([size[0], size[1]], img.GetPixelID())
        elif axis == 1:
            return sitk.Image([size[0], size[2]], img.GetPixelID())
        elif axis == 0:
            return sitk.Image([size[1], size[2]], img.GetPixelID())
        else:
            raise ValueError("Axis must be 0, 1, or 2.")

    def compute_slide_stats(self, img=None, axis=2, percentile_threshold=None):
        """Compute stats from the slide (mean, std).

        Args:
            img (sitk.Image, optional): Image from which to compute slide stats. Defaults to None.
            axis (int, optional): Axis along which to compute slide stats. Defaults to 2.
        Returns:
            tuple: A tuple containing two lists - means and standard deviations of the slides.
        """
        if img is None:
            img = self.data
        slide_means = []
        slide_stds = []
        slide_percentiles = []
        len_z = img.GetSize()[axis]

        for z in tqdm(range(len_z), desc="Computing slide stats", unit="slide"):
            slice_img = self.get_slide(z, axis, img)
            slice_np = sitk.GetArrayViewFromImage(slice_img)
            slide_means.append(np.mean(slice_np))
            slide_stds.append(np.std(slice_np))
            if percentile_threshold is not None:
                slide_percentiles.append(np.percentile(slice_np, percentile_threshold))

        if percentile_threshold is not None:
            return slide_means, slide_stds, slide_percentiles
        return slide_means, slide_stds

    def compute_slide_0(self, img=None, axis=2):
        """Compute the number of zeros in each slide along a specified axis.

        Args:
            img (sitk.Image, optional): Image from which to compute the number of zeros. Defaults to None.
            axis (int, optional): Axis along which to compute the number of zeros. Defaults to 2.

        Returns:
            list: A list containing the number of zeros in each slide.
        """
        if img is None:
            img = self.data
        list_number_of_zeros = []
        for z in range(img.GetSize()[axis]):
            slice_img = self.get_slide(z, axis, img)
            slice_np = sitk.GetArrayViewFromImage(slice_img)
            list_number_of_zeros.append(np.sum(slice_np == 0))
        return list_number_of_zeros

    def verify_continuity_slide_to_discard(self, slide_to_discard, max_diff_to_complete=10, axis=2):
        """Verify the continuity of slides to discard.

        Args:
            slide_to_discard (list): List of slides to discard.
            max_diff_to_complete (int, optional): Maximum allowed difference to complete the slides. Defaults to 10.
            axis (int, optional): Axis along which to verify continuity. Defaults to 2.

        Returns:
            list: A list of slides to discard with verified continuity.
        """
        big_diff_count = 0
        added_slide_to_discard = []
        if max_diff_to_complete < 1:
            max_diff_to_complete = max_diff_to_complete * self.data.GetSize()[axis]
            print("max_diff_to_complete = {}".format(max_diff_to_complete))
        # Append 0 for the for loop
        # The first slide and the last slide are always to discard
        slide_to_discard.append(0)
        slide_to_discard.append(self.data.GetSize()[axis] - 1)
        slide_to_discard = sorted(list(set(slide_to_discard)))
        for i, s in enumerate(slide_to_discard):
            if i > 0:
                diff = s - slide_to_discard[i - 1]
                if diff > 1:
                    if diff <= max_diff_to_complete:
                        added_slide_to_discard.extend(list(np.arange(slide_to_discard[i - 1] + 1, s, 1)))
                    else:
                        big_diff_count += 1
                        big_diff = diff
        added_slide_to_discard = list(set(added_slide_to_discard))
        if big_diff_count > 1:
            raise Exception(
                "Problem the slice filtering has more than one big difference ({}), it will be not continuous after filtering!".format(
                    big_diff_count
                )
            )
        elif big_diff < 0.4 * self.data.GetSize()[axis]:
            print("Too few slides are kept ({}), so no slide to discard is returned.".format(big_diff))
            return []

        print("Continuity of the slide to discard is verified. {} slides are added.".format(len(added_slide_to_discard)))
        slide_to_discard.extend(added_slide_to_discard)
        slide_to_discard = sorted(slide_to_discard)
        return slide_to_discard

    def get_slide_to_discard_from_metric_list(self, metric_list, verify_continuity=True, axis=2):
        """Get slides to discard based on outlier detection from a list of metric values.

        Args:
            metric_list (list): List of metric values for each slide.
            verify_continuity (bool, optional): Whether to verify continuity of slides to discard. Defaults to True.
            axis (int, optional): Axis along which to get slides to discard. Defaults to 2.

        Returns:
            list: List of slides to discard.
        """
        threshold_inf, threshold_sup = get_outlier_threshold(metric_list)
        slide_to_discard = list(np.where(metric_list > threshold_sup)[0]) + list(np.where(metric_list < threshold_inf)[0])
        if verify_continuity:
            try:
                slide_to_discard = self.verify_continuity_slide_to_discard(slide_to_discard, max_diff_to_complete=0.18, axis=axis)
            except Exception:
                slide_to_discard = []
                # print("No slide to discard: {}".format(e))
        return slide_to_discard

    def get_slide_range_to_keep(self, axis=2):
        """Get the slide range to keep from the discarded slides.

        Args:
            axis (int, optional): Axis along which to get the slide range to keep. Defaults to 2.

        Returns:
            tuple: A tuple containing two integers representing the start and end of the slide range to keep.
        """
        if self.slide_to_discard is None or self.current_axis != axis:
            self.set_slide_to_discard(axis=axis)
        for i in range(len(self.slide_to_discard) - 1):
            if self.slide_to_discard[i + 1] - self.slide_to_discard[i] > 10:
                return (self.slide_to_discard[i] + 1, self.slide_to_discard[i + 1] - 1)

    def replace_discarded_slides(self, pixel_value=0, axis=2):
        """Replace discarded slides by a constant image.

        Args:
            pixel_value (int, optional): Pixel value for the constant image. Defaults to 0.
            axis (int, optional): Axis along which to replace discarded slides. Defaults to 2.
        """
        if self.slide_to_discard is None or self.current_axis != axis:
            self.set_slide_to_discard(axis=axis)
        if isinstance(pixel_value, str):
            if pixel_value == "mean":
                stats_filter = sitk.StatisticsImageFilter()
                stats_filter.Execute(self.data)
                pixel_value = stats_filter.GetMean()

        # Image to replace the discarded slides
        image = self.create_empty_slide(axis=axis)
        image += pixel_value

        for z in self.slide_to_discard:
            slice_img = self.get_slide(z, axis=axis)
            image.CopyInformation(slice_img)
            destination_index = [0, 0, z] if axis == 2 else [0, z, 0] if axis == 1 else [z, 0, 0]
            self.data = sitk.Paste(self.data, image, image.GetSize(), destinationIndex=destination_index)

    def normalize_slices(self, target_mean=128, target_std=64, axis=2):
        """
        Normalize each slice in the volume to have the same mean and standard deviation,
        and scale the final data to the range [0, 255].

        Args:
            target_mean (int): Target mean intensity for each slice.
            target_std (int): Target standard deviation for each slice.
            axis (int): Axis along which to normalize slices (0, 1, or 2).
        """
        normalized_volume = sitk.Image(self.data.GetSize(), self.data.GetPixelID())
        normalized_volume.CopyInformation(self.data)

        for z in range(self.data.GetSize()[axis]):
            slice_data = self.get_slide(z, axis=axis)

            # Compute mean and std using SimpleITK filters
            stats = sitk.StatisticsImageFilter()
            stats.Execute(slice_data)
            mean = stats.GetMean()
            std = stats.GetSigma()

            # Normalize slice to target mean and std
            if std > 0:  # Avoid division by zero
                normalized_slice = sitk.ShiftScale(slice_data, shift=-mean, scale=target_std / std)
                normalized_slice = sitk.ShiftScale(normalized_slice, shift=target_mean)
            else:
                normalized_slice = sitk.ShiftScale(slice_data, shift=target_mean - mean)

            # Paste normalized slice back into the volume
            destination_index = [0, 0, z] if axis == 2 else [0, z, 0] if axis == 1 else [z, 0, 0]
            normalized_volume = sitk.Paste(
                normalized_volume, normalized_slice, normalized_slice.GetSize(), destinationIndex=destination_index
            )

        # Rescale the entire volume to [0, 255]
        rescale_filter = sitk.RescaleIntensityImageFilter()
        rescale_filter.SetOutputMinimum(0)
        rescale_filter.SetOutputMaximum(255)
        self.data = rescale_filter.Execute(normalized_volume)

    def segmentation(self, close=True, min_foreground_ratio=0.1, mid_z_index=None, gaussian_sigma=0.2):
        """Segment the lymph node from the surrounding tissue and vessels

        Args:
            close (bool, optional): Whether to perform closing operation on the segmentation mask. Defaults to True.
            min_foreground_ratio (float, optional): Minimum foreground ratio for artifact replacement. Defaults to 0.08.
            gaussian_sigma (float, optional): Sigma of the smoothing of the closed mask, which SimpleITK reads in
                physical units: 0.2 mm is ~47 voxels at 4.25 um, enough to shave the thin and tapered ends of a
                lymph node off the mask. None skips it. Defaults to 0.2.
        """
        if mid_z_index is None:
            mid_z_index = self.get_slice_index_with_most_tissue(axis=2)
            print("Mid z index for segmentation: {}".format(mid_z_index))

        mask = self.replace_artifacts_with_median(
            min_background_ratio=0.3,
            min_foreground_ratio=min_foreground_ratio,
            mid_z_index=mid_z_index,
            return_segmented_data=False,
            max_round=5,
        )
        mask = sitk.Cast(mask, sitk.sitkUInt8)

        self.segmentation_mask = Mask(mask, debug=self.debug)

        if self.segmentation_mask.is_constant_mask()["is_constant"]:
            print("Warning: segmentation mask is constant, skipping segmentation step.")
            return

        if close:
            self.segmentation_mask.mask = self.segmentation_mask.close(
                erosion=True,
                min_size_factor=0.01,
                closing_radius=10,
                gaussian_sigma=gaussian_sigma,
                accepted_offset_from_border=None,
                circularity_threshold=None,
                gaussian_filter_before_circularity=False,
                mask=mask,
            )
        # Keep the mask in uint8: casting it to the data pixel type would allocate a float32 copy of
        # the whole volume for what is a binary mask, and sitk.Mask applies it without that copy.
        self.segmentation_mask.mask = sitk.Cast(self.segmentation_mask.mask, sitk.sitkUInt8)

        if self.debug:
            self.launch_napari(overlay_images={"mask": mask, "mask_preprocessed": self.segmentation_mask.mask})

        self.data = sitk.Mask(self.data, self.segmentation_mask.mask)

    def get_slice_index_with_most_tissue(self, axis=2, downsampling_factor=10, img=None):
        """Get the index of the slice with the most tissue along a specified axis; slice that has the highest mean intensity.

        Args:
            axis (int, optional): Axis 2 = Z, 1 = Y, 0 = X. Defaults to 2.
            downsampling_factor (int, optional): Factor to downsample the image for faster computation. Defaults to 10.
            img (sitk.Image, optional): Image from which to compute the slice index. Defaults to None.

        Returns:
            int: The index of the slice with the most tissue.
        """
        if img is None:
            img = self.data

        new_size = [int(dim / downsampling_factor) for dim in img.GetSize()]
        if axis == 2:
            new_size[2] = img.GetSize()[2]
        elif axis == 1:
            new_size[1] = img.GetSize()[1]
        elif axis == 0:
            new_size[0] = img.GetSize()[0]

        img = self.resample_data(new_size=new_size, img=img)

        if axis == 2:
            foreground_sum = np.array([np.mean(sitk.GetArrayFromImage(img[:, :, i])) for i in range(img.GetSize()[2])])  # z axis
        elif axis == 1:
            foreground_sum = np.array([np.mean(sitk.GetArrayFromImage(img[:, i, :])) for i in range(img.GetSize()[1])])  # y axis
        elif axis == 0:
            foreground_sum = np.array([np.mean(sitk.GetArrayFromImage(img[i, :, :])) for i in range(img.GetSize()[0])])  # x axis
        return int(np.argmax(foreground_sum))

    def get_dominant_non_empty_indices(self, occupancy, min_percent, min_gap_ratio):
        """
        From an occupancy array, find the dominant contiguous non-empty segment.
        If a secondary segment is separated from the dominant one by a gap >= min_gap_ratio * len,
        the secondary segment is discarded.
        Args:
            occupancy (np.ndarray): Array of occupancy values for each plane along an axis
            min_percent (float): Minimum percentage of non-empty pixels needed to keep a plane
            min_gap_ratio (float): Minimum gap size (as a fraction of axis length) to consider two peaks as separate objects.
                           Secondary peaks separated by a gap >= this ratio will be discarded. Default: 0.10 (10%)

        Returns: array of indices belonging to the dominant region only.
        """
        non_empty = np.where(occupancy > min_percent)[0]
        if len(non_empty) == 0:
            return non_empty

        axis_size = len(occupancy)
        min_gap_size = min_gap_ratio * axis_size

        # Find contiguous segments
        segments = []
        seg_start = non_empty[0]
        seg_end = non_empty[0]
        for i in range(1, len(non_empty)):
            gap = non_empty[i] - non_empty[i - 1] - 1  # number of empty planes between consecutive non-empty
            if gap >= min_gap_size:
                segments.append((seg_start, seg_end))
                seg_start = non_empty[i]
            seg_end = non_empty[i]
        segments.append((seg_start, seg_end))

        if len(segments) == 1:
            return non_empty

        # Find dominant segment by total occupancy within each segment
        best_seg = max(segments, key=lambda s: np.sum(occupancy[s[0] : s[1] + 1]))

        if self.debug:
            print(f"  Found {len(segments)} segments: {segments}")
            print(f"  Dominant segment: {best_seg} (others discarded due to gap >= {min_gap_size:.1f} planes)")

        return np.arange(best_seg[0], best_seg[1] + 1)

    def remove_empty_planes_all_axes(self, threshold=0, min_percent=0.001, margin=25, min_gap_ratio=0.10):
        """
        Remove planes that are effectively empty from a 3D SimpleITK image in all axes at once.
        If a secondary peak is separated from the main peak by a gap >= min_gap_ratio * axis_size,
        the secondary peak is discarded (to avoid parasitic lymph nodes polluting the crop).

        Args:
            threshold (float): Values <= this threshold are considered empty
            min_percent (float): Minimum percentage of non-empty pixels needed to keep a plane
            margin (int): Margin factor of the height/width/depth if < 1 or margin if >= 1 around the non-empty planes to keep
            min_gap_ratio (float): Minimum gap size (as a fraction of axis length) to consider two peaks as separate objects.
                           Secondary peaks separated by a gap >= this ratio will be discarded. Default: 0.10 (10%)

        Returns:
            Tuple of (removed_count_z, removed_count_y, removed_count_x)
        """

        # Get original image and convert to numpy for easier processing
        img = self.data
        origin = img.GetOrigin()
        spacing = img.GetSpacing()
        direction = img.GetDirection()
        arr = sitk.GetArrayFromImage(img)  # Maybe better to find a solution without converting to numpy array ?
        original_shape = arr.shape

        # Calculate total pixels in each plane along each axis
        z_plane_pixels = original_shape[1] * original_shape[2]
        y_plane_pixels = original_shape[0] * original_shape[2]
        x_plane_pixels = original_shape[0] * original_shape[1]

        # Calculate occupancy (non-empty pixels) for each plane along each axis
        z_occupancy = np.array([np.sum(arr[i] > threshold) / z_plane_pixels for i in range(original_shape[0])])
        y_occupancy = np.array([np.sum(arr[:, i] > threshold) / y_plane_pixels for i in range(original_shape[1])])
        x_occupancy = np.array([np.sum(arr[:, :, i] > threshold) / x_plane_pixels for i in range(original_shape[2])])

        if self.debug:
            plt.figure(figsize=(15, 5))

            plt.subplot(131)
            plt.plot(z_occupancy)
            plt.axhline(y=min_percent, color="r", linestyle="--")
            plt.title(f"Z-Plane Occupancy (threshold={threshold})")
            plt.ylabel("% non-empty pixels")
            plt.xlabel("Z-plane index")

            plt.subplot(132)
            plt.plot(y_occupancy)
            plt.axhline(y=min_percent, color="r", linestyle="--")
            plt.title(f"Y-Plane Occupancy (threshold={threshold})")
            plt.ylabel("% non-empty pixels")
            plt.xlabel("Y-plane index")

            plt.subplot(133)
            plt.plot(x_occupancy)
            plt.axhline(y=min_percent, color="r", linestyle="--")
            plt.title(f"X-Plane Occupancy (threshold={threshold})")
            plt.ylabel("% non-empty pixels")
            plt.xlabel("X-plane index")

            plt.tight_layout()
            plt.show()

        # Use dominant-segment filtering instead of raw non-empty
        non_empty_z = self.get_dominant_non_empty_indices(z_occupancy, min_percent, min_gap_ratio)
        non_empty_y = self.get_dominant_non_empty_indices(y_occupancy, min_percent, min_gap_ratio)
        non_empty_x = self.get_dominant_non_empty_indices(x_occupancy, min_percent, min_gap_ratio)

        if len(non_empty_z) == 0 or len(non_empty_y) == 0 or len(non_empty_x) == 0:
            shape = self.data.GetSize()
            bounding_box = {"bounding_box": {"x_min": 0, "x_max": shape[0], "y_min": 0, "y_max": shape[1], "z_min": 0, "z_max": shape[2]}}
            if "crop" not in self.params.keys():
                self.update_params({"crop": bounding_box})
            else:
                self.update_params(bounding_box, base_dict=self.params["crop"])
            print("Warning: One or more dimensions would be completely empty after filtering")
            return (0, 0, 0)

        if margin < 1:
            margin_x = int(np.round(margin * (max(non_empty_x) - min(non_empty_x))))
            margin_y = int(np.round(margin * (max(non_empty_y) - min(non_empty_y))))
            margin_z = int(np.round(margin * (max(non_empty_z) - min(non_empty_z))))
        else:
            margin_x = margin
            margin_y = margin
            margin_z = margin

        bbox = {
            "x_min": max(int(min(non_empty_x)) - margin_x, 0),
            "x_max": min(int(max(non_empty_x)) + 1 + margin_x, original_shape[2]),
            "y_min": max(int(min(non_empty_y)) - margin_y, 0),
            "y_max": min(int(max(non_empty_y)) + 1 + margin_y, original_shape[1]),
            "z_min": max(int(min(non_empty_z)) - margin_z, 0),
            "z_max": min(int(max(non_empty_z)) + 1 + margin_z, original_shape[0]),
        }

        # Create the cropped array
        cropped = arr[bbox["z_min"] : bbox["z_max"], bbox["y_min"] : bbox["y_max"], bbox["x_min"] : bbox["x_max"]]

        # Create new SimpleITK image
        new_img = sitk.GetImageFromArray(cropped)
        new_img.SetSpacing(spacing)

        # Calculate new origin to maintain physical position
        # SimpleITK uses (x,y,z) ordering while NumPy uses (z,y,x)
        old_origin_idx = [int(bbox["x_min"]), int(bbox["y_min"]), int(bbox["z_min"])]

        # Make sure the indices are valid before transformation
        size = img.GetSize()
        old_origin_idx = [
            min(max(0, old_origin_idx[0]), size[0] - 1),
            min(max(0, old_origin_idx[1]), size[1] - 1),
            min(max(0, old_origin_idx[2]), size[2] - 1),
        ]

        # Get physical coordinates for the new origin
        try:
            new_origin = img.TransformIndexToPhysicalPoint(old_origin_idx)
            new_img.SetOrigin(new_origin)
        except Exception as e:
            print(f"Error setting origin: {e}")
            print(f"Using original origin instead: {origin}")
            new_img.SetOrigin(origin)

        new_img.SetDirection(direction)

        # Update the data
        self.data = new_img

        # Calculate removed planes
        removed_z = original_shape[0] - (bbox["z_max"] - bbox["z_min"])
        removed_y = original_shape[1] - (bbox["y_max"] - bbox["y_min"])
        removed_x = original_shape[2] - (bbox["x_max"] - bbox["x_min"])

        print(f"Original size: {original_shape[::-1]}")
        print(f"New size: {new_img.GetSize()}")
        print(f"Removed {removed_z} z-planes, {removed_y} y-planes, and {removed_x} x-planes")
        print(f"Kept z-planes: {min(non_empty_z)} to {max(non_empty_z)}")
        print(f"Kept y-planes: {min(non_empty_y)} to {max(non_empty_y)}")
        print(f"Kept x-planes: {min(non_empty_x)} to {max(non_empty_x)}")

        bbox = {"bounding_box": bbox}
        if "crop" not in self.params.keys():
            self.update_params({"crop": bbox})
        else:
            self.update_params(bbox, base_dict=self.params["crop"])

        return (removed_z, removed_y, removed_x)

    def initial_guesser_registration_instance_optimization(
        self,
        fixed_data,
        keep_translation=True,
        padding=np.min,
        saving_dir=None,
        selection_epochs=30,
        refinement_epochs=5,
        enable_rotation=True,
        enable_scale=True,
        use_mask=True,
        method="sign_search",
        principal_frame_kwargs=None,
    ):
        """Perform initial registration using the RobustInitialAlign3D class.

        Args:
            fixed_data (sitk.Image): The fixed image data for registration.
            keep_translation (bool): Whether to keep translation in the initial guesser affine matrix. Defaults to False.
            padding (int): Padding to apply during registration.
            saving_dir (str): Directory to save the registration results.
            selection_epochs (int): Number of epochs per sign combo during selection. Defaults to 30.
            refinement_epochs (int): Number of refinement epochs for the best combo. Defaults to 5.
            enable_rotation (bool): Whether to enable rotation optimization. Defaults to True.
            enable_scale (bool): Whether to enable uniform scale optimization (0.8–1.2). Defaults to True.
            use_mask (bool): Whether to use binary masks for alignment. Defaults to True.
            method (str): "sign_search" for the PCA permutation and 8 sign flips of RobustInitialAlign3D,
                "principal_frames" for the 24 proper rotations of PrincipalFrameAlign3D. The second one
                reaches orientations the first cannot, and cleans the masks first. Defaults to "sign_search".
            principal_frame_kwargs (dict, optional): Extra arguments for PrincipalFrameAlign3D, e.g.
                clean_radius_um or scale_bounds. Ignored by the sign search. Defaults to None.

        Returns:
            InitialAlign3D: the trained InitialAlign3D instance (best model) containing the best permutation of axes and the final parameters.
        """
        if method not in ("sign_search", "principal_frames"):
            raise ValueError("Unknown initial alignment method {!r}.".format(method))

        print("Start initial alignment guesser ({}).".format(method))
        # The data is not permuted yet, so a stored order comes from an earlier run, possibly with the other
        # method: the principal frames never permute and would leave it to be applied to the whole volume.
        if self.params.pop("permutation", None) is not None:
            print("Dropping the axis permutation stored by an earlier initial alignment.")
            save_json(self.params, self.params_path)
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)

        log_dir = os.path.join(saving_dir, "initial_guesser")
        os.makedirs(log_dir, exist_ok=True)

        if method == "principal_frames":
            aligner = PrincipalFrameAlign3D(
                fixed_img=fixed_data,
                moving_img=self.data,
                log_dir=log_dir,
                **(principal_frame_kwargs or {}),
            )
            best_model = aligner.run()

            if best_model.best_perm_xyz != [0, 1, 2]:
                print("Permutation of axes found: {}".format(best_model.best_perm_xyz))
                self.data = self.permute_axes([int(i) for i in best_model.best_perm_xyz])

            return best_model

        aligner = RobustInitialAlign3D(
            fixed_img=fixed_data,
            moving_img=self.data,
            selection_epochs=selection_epochs,
            refinement_epochs=refinement_epochs,
            use_mask=use_mask,
            step_plot_tensorboard=np.inf,  # No need to plot to tensorbaord here.
            enable_rotation=enable_rotation,
            enable_scale=enable_scale,
            keep_translation=keep_translation,
            padding=padding,
            log_dir=log_dir,
            resolution_schedule=[(0, 0.2)],
        )

        best_model = aligner.run()

        if best_model.best_perm_xyz != [0, 1, 2]:
            print("Permutation of axes found: {}".format(best_model.best_perm_xyz))
            self.data = self.permute_axes([int(i) for i in best_model.best_perm_xyz])

        return best_model
