import glob
import numbers
import os
import warnings

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor
from sklearn.cluster import KMeans

from hist3d.helper.utils import add_project_root, load_json, save_json, show_slide
from hist3d.registration.affine import AffineInstanceOptimization
from hist3d.registration.deformable_spline import DeformableSplineInstanceOptimization
from hist3d.registration.initial_alignment_2d import RobustInitialAlign2D
from hist3d.registration.initial_alignment_3d import isolate_main_object

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


class ImageData:
    def __init__(self, path=None, type_str="image_data", result_folder=add_project_root("results"), landmarks_file=None, debug=False):
        """Class for images.

        Args:
            path (str, optional): Path to the image file. Defaults to None.
            type_str (str, optional): Type of the image data. Defaults to "image_data".
            result_folder (str, optional): Folder to save results. Defaults to add_project_root("results").
            landmarks_file (str, optional): Path to landmarks file. Defaults to None.
            debug (bool, optional): Enable debug mode. Defaults to False.
        """
        self.path = path
        self.set_name()
        self.meta = dict()
        self.data = None
        self.type_str = type_str
        self.transform_dict = {"affine": None, "bspline": None}
        self.result_folder = result_folder
        os.makedirs(self.result_folder, exist_ok=True)
        self.debug = debug
        self.features = None
        self.pretrained_model = None
        self.segmentation_mask = None

        self.landmarks_file = landmarks_file
        if landmarks_file is not None:
            self.load_landmarks()
        else:
            self.landmarks_df = None

        self.init_params()

    def init_params(self):
        self.params = dict()
        self.params_path = os.path.join(self.result_folder, "params")
        os.makedirs(self.params_path, exist_ok=True)
        self.params_path = os.path.join(self.params_path, self.type_str + ".json")
        self.create_params_json()

    def create_params_json(self):
        if self.params_path is not None:
            if not os.path.exists(self.params_path):
                save_json(self.params, self.params_path)
            else:
                self.params = load_json(self.params_path)
        if "registration" not in self.params.keys():
            self.update_params({"registration": {}}, base_dict=None)

    def update_params(self, update_data, base_dict=None):
        if base_dict is None:
            base_dict = self.params
        base_dict.update(update_data)
        save_json(self.params, self.params_path)

    def set_name(self):
        if self.path is not None:
            self.name = self.path.split("/")[-1].split(".gz")[0]
            temp = self.name.rsplit(".", 1)
            if len(temp[-1]) < 5:
                self.name = temp[0]
        else:
            self.name = None

    def set_data(self, data):
        if isinstance(data, sitk.SimpleITK.Image):
            self.data = data
        elif isinstance(data, np.ndarray):
            print("Change numpy array data to SimpleITK image.")
            self.data = sitk.GetImageFromArray(data)
        elif isinstance(data, str):
            self.data = sitk.ReadImage(data)
        else:
            raise Exception("Data is not from SimplITK or numpy array...")

    def save(self, saving_path=None, uint8_format=True, img=None):
        if img is None:
            img = self.data
        if saving_path is None:
            saving_path = self.path.rsplit("/", 1)[0] + "/" + self.name + "_preprocessed.tif"
        try:
            if uint8_format:
                sitk.WriteImage(sitk.Cast(img, sitk.sitkUInt8), saving_path)
            else:
                sitk.WriteImage(img, saving_path)
            print("Save image to {}".format(saving_path))
        except Exception as e:
            print("Problem to save SimpleITK image to {}: {}".format(saving_path, e))

    def copy(self):
        copy_img = sitk.Image(self.data)
        copy_img.CopyInformation(self.data)
        return copy_img

    def plot_intensity_distribution(
        self,
        bins=1000,
        figsize=(10, 6),
        upper_bound=None,
        lower_bound=None,
        downsampling_factor=1,
        title="Intensity distribution",
        hist_color=None,
        img=None,
        save_fig=False,
        save_path=None,
    ):
        """
        Plot the distribution of pixel intensities in the image with both histogram.

        Args:
            bins (int): Number of bins for the histogram.
            figsize (tuple): Figure size (width, height) in inches.
            upper_bound (float, optional): Upper bound for intensity values to include in the histogram.
            lower_bound (float, optional): Lower bound for intensity values to include in the histogram.
            downsampling_factor (float): Factor to downsample the image for large volumes.
            title (str): Title of the plot.
            img (sitk.Image, optional): Image to analyze. If None, uses self.data.
            save_fig (bool): If True, save the figure as a PDF instead of showing it.
            save_path (str, optional): Path of the PDF to save when save_fig is True. If None, the
                figure is saved in self.result_folder using the title as the file name.
        """
        if img is None:
            img = self.data

        # Handle large volumes by sampling if necessary
        if downsampling_factor > 1:
            arr = sitk.GetArrayFromImage(self.resample_data(new_size=[int(dim / downsampling_factor) for dim in img.GetSize()], img=img))
        else:
            arr = sitk.GetArrayFromImage(img)

        arr = arr.flatten()

        # Exclude zeros if requested
        if lower_bound is not None:
            arr = arr[arr > lower_bound]
        if upper_bound is not None:
            arr = arr[arr < upper_bound]

        plt.figure(figsize=figsize)

        if hist_color is None:
            _ = plt.hist(arr, bins=bins, density=True, alpha=0.5, label="Histogram")
        else:
            _ = plt.hist(arr, bins=bins, density=True, alpha=0.5, color=hist_color, label="Histogram")

        # Add basic statistics
        arr_mean = arr.mean()
        plt.axvline(arr_mean, color="g", linestyle="--", alpha=0.7, label=f"Mean: {arr_mean:.2f}")
        arr_median = np.median(arr)
        plt.axvline(arr_median, color="y", linestyle="--", alpha=0.7, label=f"Median: {arr_median:.2f}")

        # Add labels and legend
        plt.title(title)
        plt.xlabel("Intensity")
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()

        if save_fig:
            if save_path is None:
                save_path = os.path.join(self.result_folder, "{}.pdf".format(title.replace(" ", "_")))
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
            print("Saved intensity distribution figure to {}".format(save_path))
        else:
            plt.show()

    def clip_intensity(
        self, lower_percentile=0.1, upper_percentile=99.9, exclude_zeros=False, downsampling_factor=1, hist_color=None, img=None
    ):
        """
        Clip intensity values to percentile range using NumPy for calculation. Consider increasing the sampling factor for large volumes to
        compute the percentiles on a downsampled version of the image as it is trasnformed to a numpy array.

        Args:
            lower_percentile (float): Lower percentile (e.g., 0.5 removes bottom 0.5% of values)
            upper_percentile (float): Upper percentile (e.g., 99.5 removes top 0.5% of values)
            exclude_zeros (bool): Whether to exclude zero values from percentile calculation
            downsampling_factor (float): Factor to downsample the image for large volumes.
            img (sitk.Image, optional): Image to process. If None, uses self.data

        Returns:
            sitk.Image: Clipped image
        """
        if img is None:
            img = self.data

        if self.debug:
            self.plot_intensity_distribution(
                downsampling_factor=downsampling_factor, title="{} before clipping".format(self.name), hist_color=hist_color, img=img
            )

        # Handle large volumes by sampling if necessary
        if downsampling_factor > 1:
            array = sitk.GetArrayFromImage(self.resample_data(new_size=[int(dim / downsampling_factor) for dim in img.GetSize()], img=img))
        else:
            array = sitk.GetArrayFromImage(img)

        array = array.flatten()

        # Exclude zeros if requested
        if exclude_zeros:
            array = array[array > 0]
            if len(array) == 0:
                return img

        # Calculate percentiles
        low_val = np.percentile(array, lower_percentile)
        high_val = np.percentile(array, upper_percentile)

        print(f"Clipping to range [{low_val:.2f}, {high_val:.2f}]")

        # Apply clipping to entire volume
        clipper = sitk.ClampImageFilter()
        clipper.SetLowerBound(low_val)
        clipper.SetUpperBound(high_val)

        self.update_params(
            {
                "clip": {
                    "lower_percentile": lower_percentile,
                    "upper_percentile": upper_percentile,
                    "lower_threshold": low_val,
                    "upper_threshold": high_val,
                }
            },
            base_dict=self.params,
        )

        img = clipper.Execute(img)

        if self.debug:
            self.plot_intensity_distribution(
                downsampling_factor=downsampling_factor, title="{} after clipping".format(self.name), hist_color=hist_color, img=img
            )
        return img

    def rescale_intensity(self, output_min=0, output_max=255, img=None):
        """Rescale intensition.
        Args:
            output_min (int, optional): Lower of bound for the rescaling. Defaults to 0.
            output_max (int, optional): Upper bound for the rescaling. Defaults to 255.
            img (sitk.Image, optional): Image to rescale. Defaults to None.

        Returns:
            sitk.Image: Rescaled image.
        """
        if img is None:
            img = self.data
        rescale_filter = sitk.RescaleIntensityImageFilter()
        rescale_filter.SetOutputMinimum(output_min)
        rescale_filter.SetOutputMaximum(output_max)
        return rescale_filter.Execute(img)

    def preprocess_intensity(
        self, exclude_zeros=True, log_transform=False, hist_color=None, clip_lower_percentile=0.1, clip_upper_percentile=99.9, img=None
    ):
        """Preprocess the intensity of the image data by clipping and rescaling it to the range [0, 255].

        Args:
            exclude_zeros (bool): If True, exclude zero values from the intensity clipping calculation.
            log_transform (bool): If True, apply logarithmic transform before clipping and rescaling.
        """
        inplace = False
        if img is None:
            inplace = True
            img = self.data

        if log_transform:
            img = self.apply_log_transform(epsilon=1.0, normalize=True, img=img)
            if self.debug:
                self.plot_intensity_distribution(title="{} after log transform".format(self.name), bins=100, hist_color=hist_color, img=img)

        stats_filter = sitk.StatisticsImageFilter()
        stats_filter.Execute(img)
        min_value = stats_filter.GetMinimum()
        max_value = stats_filter.GetMaximum()

        if min_value < 0 or max_value > 255:
            nb_pixels = 1
            for i in list(img.GetSize()):
                nb_pixels *= i
            downsampling_factor = 1
            if nb_pixels > 2e8:
                downsampling_factor = nb_pixels / 2e8
                print("Downsampling factor set to {} to avoid memory issues.".format(downsampling_factor))
            img = self.clip_intensity(
                lower_percentile=clip_lower_percentile,
                upper_percentile=clip_upper_percentile,
                exclude_zeros=exclude_zeros,
                downsampling_factor=downsampling_factor,
                hist_color=hist_color,
                img=img,
            )
            img = self.rescale_intensity(output_min=0, output_max=255, img=img)

            if self.debug:
                self.plot_intensity_distribution(
                    downsampling_factor=downsampling_factor,
                    title="{} after clipping and rescaling intensity".format(self.name),
                    bins=100,
                    hist_color=hist_color,
                    img=img,
                )
        else:
            print("Data already in the range [0, 255]. No need to clip ans rescale intensity.")

        if inplace:
            self.data = img
        else:
            return img

    def apply_log_transform(self, epsilon=1.0, normalize=True, img=None):
        """
        Apply logarithmic transform to an image using SimpleITK.

        Args:
            epsilon: Small value added to avoid log(0)
            normalize: If True, normalize the log-transformed image to the original range
            img: SimpleITK image

        Returns:
            SimpleITK image with log-transformed intensities
        """
        if img is None:
            img = self.data

        # Cast to float for math operations
        float_image = sitk.Cast(img, sitk.sitkFloat32)

        # Add small constant to avoid log(0)
        shifted = sitk.Add(float_image, epsilon)

        # Apply log transform
        log_image = sitk.Log(shifted)

        # Normalize to original range (optional)
        if normalize:
            stats = sitk.StatisticsImageFilter()
            stats.Execute(img)
            original_max = stats.GetMaximum()

            stats.Execute(log_image)
            log_min = stats.GetMinimum()
            log_max = stats.GetMaximum()

            # Scale log values to match original range
            log_image = sitk.ShiftScale(log_image, -log_min, original_max / (log_max - log_min))

        # For visualization purposes, you might want to cast back to original type
        log_image = sitk.Cast(log_image, img.GetPixelID())

        return log_image

    def otsu_segmentation(self, inside_val=0, outside_val=1, return_mask=False, img=None):
        """Otsu segmentation.

        Args:
            inside_val (int, optional): Value upper than the threshold. Defaults to 0.
            outside_val (int, optional): Value lower than the threshold. Defaults to 1.
            return_mask (bool, optional): Whether to return the mask. Defaults to False.
            img (sitk.Image, optional): Image to segment. Defaults to None.

        Returns:
            sitk.Image: Segmented image (same pixel type as ``img``) or binary mask (uint8).

        Note:
            The mask is kept in uint8 rather than the data pixel type. A binary mask carries one bit
            per voxel, so matching a float32 volume would cost 4x the memory of the mask itself and
            force a full-volume float32 temporary on every masking operation. Masking therefore goes
            through ``sitk.Mask``, which is equivalent to ``mask * img`` for a 0/1 mask but never
            materializes a float32 copy of the mask.
        """
        if img is None:
            img = self.data
        otsu_filter = sitk.OtsuThresholdImageFilter()
        otsu_filter.SetInsideValue(inside_val)
        otsu_filter.SetOutsideValue(outside_val)
        binary_image = sitk.Cast(otsu_filter.Execute(img), sitk.sitkUInt8)
        if return_mask:
            return binary_image
        return sitk.Mask(img, binary_image)

    def replace_artifacts_with_median(
        self,
        min_background_ratio=0.25,
        min_foreground_ratio=0.08,
        return_segmented_data=False,
        mid_z_index=None,
        img=None,
        max_round=np.inf,
    ):
        """Otsu loop that continue if the requirement about the number of background and foreground pixel are not granted. Each time, the
        segmentation need to be done once again the segmented area of the previous reound is changed with the median intensity value of the
        image. The requirement for the ratios are computed only on the index z-slice for 3D images to avoid loading the entire volume into memory.

        Args:
            min_background_ratio (float, optional): Minimum ratio of background pixels required. Defaults to 0.25.
            min_foreground_ratio (float, optional): Minimum ratio of foreground pixels required. Defaults to 0.08.
            return_segmented_data (bool, optional): Whether to return the segmented data. Defaults to False.
            mid_z_index (int, optional): Index of the selected z-slice for 3D images for the thresholds computation. Defaults to None, which selects the middle slice.
            img (sitk.Image, optional): Image to process. Defaults to None.

        Returns:
            sitk.Image: Segmented image or mask.
        """
        if img is None:
            img = self.data

        is_3d = len(img.GetSize()) == 3

        if mid_z_index is None:
            mid_z_index = img.GetSize()[2] // 2 if is_3d else None

        # Initial segmentation
        segmented_mask = self.otsu_segmentation(return_mask=True, img=img)
        # Only the mid z slice for 3D because otherwise too much to load the entire volume into memory
        mask_array = sitk.GetArrayFromImage(segmented_mask[:, :, mid_z_index]) if is_3d else sitk.GetArrayFromImage(segmented_mask)
        total_pixels = mask_array.size
        background_ratio = (mask_array == 0).sum() / total_pixels
        foreground_ratio = (mask_array == 1).sum() / total_pixels

        # Iteratively improve segmentation if needed
        num_round = 0

        print(f"Background={background_ratio:.2f}, foreground={foreground_ratio:.2f}")
        while (background_ratio < min_background_ratio or foreground_ratio < min_foreground_ratio) and num_round < max_round:
            print(f"Segmentation needs adjustment: background={background_ratio:.2f}, foreground={foreground_ratio:.2f}")

            # If foreground is too small, invert the mask, it means lighter pixels artifacts
            if foreground_ratio < min_foreground_ratio:
                print("Inverting mask since foreground is too small")
                # The mask is uint8, which sitk.Not supports directly (it maps 0/1 -> 1/0).
                segmented_mask = sitk.Not(segmented_mask)

            # Apply mask to the image and replace background with median
            img = sitk.Mask(img, segmented_mask)
            img = self.replace_x_with_y(x=0, y="median", img=img)

            # Re-segment and check ratios again
            segmented_mask = self.otsu_segmentation(return_mask=True, img=img)

            if self.debug:
                img_to_show = img[:, :, mid_z_index] if is_3d else img
                segmented_mask_to_show = segmented_mask[:, :, mid_z_index] if is_3d else segmented_mask
                add_title = f"z={mid_z_index}" if is_3d else ""
                show_slide(img_to_show, "Updated Segmentation" + add_title)
                del img_to_show
                show_slide(segmented_mask_to_show, "Updated Segmentation" + add_title)
                del segmented_mask_to_show

            # Update ratios for next iteration
            mask_array = sitk.GetArrayFromImage(segmented_mask[:, :, mid_z_index]) if is_3d else sitk.GetArrayFromImage(segmented_mask)
            background_ratio = (mask_array == 0).sum() / total_pixels
            foreground_ratio = (mask_array == 1).sum() / total_pixels

            num_round += 1

        if num_round > 0:
            print(f"Background={background_ratio:.2f}, foreground={foreground_ratio:.2f}")

        if return_segmented_data:
            return sitk.Mask(img, segmented_mask)
        else:
            return segmented_mask

    def otsu_segmentation_by_parts(
        self,
        width_part_nb=3,
        height_part_nb=3,
        z_part_nb=1,  # Added parameter for z-axis divisions
        inside_val=0,
        outside_val=1,
        return_mask=False,
        img=None,
        size_factor_black_pixel_after_first_seg=0.25,
    ):
        """Do otsu segmentation by rectangular parts of the image.

        Args:
            width_part_nb (int, optional): Number of parts to divide the width into. Defaults to 3.
            height_part_nb (int, optional): Number of parts to divide the height into. Defaults to 3.
            z_part_nb (int, optional): Number of parts to divide the depth (z-axis) into. Defaults to 1.
            outside_val (int, optional): Value to assign to pixels outside the segmented region. Defaults to 1.
            return_mask (bool, optional): Whether to return the segmentation mask. Defaults to False.
            img (sitk.Image, optional): Image to process. Defaults to None.
            size_factor_black_pixel_after_first_seg (float, optional): Threshold factor for black pixels after the first segmentation. Defaults to 0.25.

        Returns:
            sitk.Image: Segmented image or mask.
        """
        if img is None:
            img = self.data

        # Get image dimensions
        dimensions = img.GetDimension()
        size = img.GetSize()
        width, height = size[:2]
        depth = size[2] if dimensions == 3 else 1

        # Generate partition lists for width and height
        width_list = np.linspace(0, width - 1, width_part_nb + 1).astype(int).tolist()
        width_sizes = np.diff(width_list).tolist()
        height_list = np.linspace(0, height - 1, height_part_nb + 1).astype(int).tolist()
        height_sizes = np.diff(height_list).tolist()

        # Generate partition list for z-axis if 3D
        if dimensions == 3 and z_part_nb > 1:
            z_list = np.linspace(0, depth - 1, z_part_nb + 1).astype(int).tolist()
            z_sizes = np.diff(z_list).tolist()
        else:
            z_list = [0, depth]
            z_sizes = [depth]

        # Initialize an empty mask (uint8, matching the sub-masks returned by otsu_segmentation)
        full_mask = sitk.Image(size, sitk.sitkUInt8)
        full_mask.CopyInformation(img)

        # Process each sub-region
        for z_start, z_size in zip(z_list[:-1], z_sizes):
            for width_start, width_size in zip(width_list[:-1], width_sizes):
                for height_start, height_size in zip(height_list[:-1], height_sizes):
                    # Define the region size and index
                    if dimensions == 3:
                        size_region = [int(width_size), int(height_size), int(z_size)]
                        index = [int(width_start), int(height_start), int(z_start)]
                    else:
                        size_region = [int(width_size), int(height_size)]
                        index = [int(width_start), int(height_start)]

                    # Extract sub-image
                    sub_image = sitk.Extract(img, size=size_region, index=index)

                    # Perform Otsu segmentation on the sub-image
                    sub_mask = self.otsu_segmentation(inside_val=inside_val, outside_val=outside_val, return_mask=True, img=sub_image)

                    # Refine segmentation if background pixels are insufficient
                    if size_factor_black_pixel_after_first_seg is not None:
                        sub_mask_np = sitk.GetArrayFromImage(sub_mask)
                        if (sub_mask_np == 0).sum() < (sub_mask_np.size * size_factor_black_pixel_after_first_seg):
                            print(f"Too few background pixels detected in region at {index}. Refining segmentation.")
                            sub_image = sitk.Mask(sub_image, sub_mask)
                            sub_image_replaced = self.replace_x_with_y(x=0, y="median", img=sub_image)
                            refined_mask = self.otsu_segmentation(
                                inside_val=inside_val, outside_val=outside_val, return_mask=True, img=sub_image_replaced
                            )
                            # Both masks are uint8, which sitk.And supports directly.
                            sub_mask = sitk.And(sub_mask, refined_mask)

                    # Paste the sub-mask into the full mask
                    full_mask = sitk.Paste(full_mask, sub_mask, sub_mask.GetSize(), destinationIndex=index)

        # Return the final mask or the segmented image
        if return_mask:
            return full_mask
        return sitk.Mask(img, full_mask)

    def kmeans_segmentation_by_polar_grid(
        self,
        num_rings=5,
        num_angular_sectors=4,
        num_clusters=2,
        return_mask=False,
        img=None,
        center=None,
        existing_mask=None,
        num_z_sectors=1,  # Number of sections to divide the z-dimension into
    ):
        """
        Apply K-means clustering on a polar grid for both 2D and 3D images.

        Args:
            num_rings (int): Number of concentric rings to divide the image into.
            num_angular_sectors (int): Number of angular divisions per ring.
            num_clusters (int): Number of clusters for K-means (e.g., 2 for binary segmentation).
            return_mask (bool): If True, return only the binary mask. If False, return the masked original image.
            img (sitk.Image, optional): Image to segment. Defaults to self.data.
            center (tuple, optional): Center point (x, y) or (x, y, z) of the rings. If None, uses the image center.
            existing_mask (sitk.Image, optional): Existing binary mask (1=include, 0=exclude).
            num_z_sectors (int): Number of sections to divide the z-dimension into for 3D images.
                                When > 1, each z-section is processed independently.

        Returns:
            sitk.Image: Segmented image or binary mask.
        """
        if img is None:
            img = self.data

        # Get image dimensions
        dimensions = img.GetDimension()
        size = img.GetSize()

        # For 2D images, just use the standard implementation (ignore num_z_sectors)
        if dimensions == 2:
            return self._process_polar_kmeans_segment(
                img=img,
                num_rings=num_rings,
                num_angular_sectors=num_angular_sectors,
                num_clusters=num_clusters,
                return_mask=return_mask,
                center=center,
                existing_mask=existing_mask,
            )

        # For 3D images with num_z_sectors=1, use the original implementation
        if num_z_sectors <= 1:
            return self._process_polar_kmeans_segment(
                img=img,
                num_rings=num_rings,
                num_angular_sectors=num_angular_sectors,
                num_clusters=num_clusters,
                return_mask=return_mask,
                center=center,
                existing_mask=existing_mask,
            )

        # For 3D images with num_z_sectors > 1, divide the z-dimension
        # and process each section independently
        depth = size[2]
        z_section_size = depth // num_z_sectors
        result_mask = sitk.Image(size, img.GetPixelID())
        result_mask.CopyInformation(img)

        for i in range(num_z_sectors):
            # Calculate the z-range for this section
            z_start = i * z_section_size
            z_end = (i + 1) * z_section_size if i < num_z_sectors - 1 else depth

            print(f"Processing z-section {i+1}/{num_z_sectors} (z={z_start}-{z_end-1})")

            # Extract this z-section
            section = sitk.Extract(img, size=[size[0], size[1], z_end - z_start], index=[0, 0, z_start])

            # Extract the corresponding mask section if provided
            section_mask = None
            if existing_mask is not None:
                section_mask = sitk.Extract(existing_mask, size=[size[0], size[1], z_end - z_start], index=[0, 0, z_start])

            # Process this z-section
            processed_section = self._process_polar_kmeans_segment(
                img=section,
                num_rings=num_rings,
                num_angular_sectors=num_angular_sectors,
                num_clusters=num_clusters,
                return_mask=True,  # Always return mask here
                center=center,
                existing_mask=section_mask,
            )
            processed_section = sitk.Cast(processed_section, result_mask.GetPixelID())

            # Paste the processed section back into the result
            result_mask = sitk.Paste(result_mask, processed_section, [size[0], size[1], z_end - z_start], destinationIndex=[0, 0, z_start])

        # Return the final mask or the masked image
        if return_mask:
            return result_mask
        else:
            return sitk.Multiply(img, result_mask)

    def _process_polar_kmeans_segment(
        self,
        img,
        num_rings,
        num_angular_sectors,
        num_clusters,
        return_mask=False,
        center=None,
        existing_mask=None,
    ):
        """Helper function that implements the original kmeans_segmentation_by_polar_grid logic."""
        # Convert to numpy arrays
        img_array = sitk.GetArrayFromImage(img)

        # Handle existing mask
        if existing_mask is not None:
            mask_array = sitk.GetArrayFromImage(existing_mask)
            valid_mask = mask_array > 0
        else:
            valid_mask = np.ones_like(img_array, dtype=bool)

        # Get image dimensions
        dimensions = img.GetDimension()
        if dimensions == 2:
            height, width = img_array.shape
            depth = 1
        elif dimensions == 3:
            depth, height, width = img_array.shape
        else:
            raise ValueError("Only 2D and 3D images are supported.")

        # Determine center if not provided
        if center is None:
            center_x, center_y = width // 2, height // 2
            center_z = depth // 2 if dimensions == 3 else None
        else:
            center_x, center_y = center[:2]
            center_z = center[2] if dimensions == 3 and len(center) > 2 else depth // 2 if dimensions == 3 else None

        # Create coordinate grids relative to center
        if dimensions == 2:
            y_grid, x_grid = np.mgrid[:height, :width]
            y_coords = y_grid - center_y
            x_coords = x_grid - center_x
            distances = np.sqrt(x_coords**2 + y_coords**2)
            angles = np.arctan2(y_coords, x_coords)
        else:  # 3D
            z_grid, y_grid, x_grid = np.mgrid[:depth, :height, :width]
            z_coords = z_grid - center_z
            y_coords = y_grid - center_y
            x_coords = x_grid - center_x
            distances = np.sqrt(x_coords**2 + y_coords**2 + z_coords**2)
            angles = np.arctan2(y_coords, x_coords)

        # Calculate maximum distance to farthest corner
        max_distance = np.sqrt(
            max(center_x, width - center_x) ** 2
            + max(center_y, height - center_y) ** 2
            + (max(center_z, depth - center_z) ** 2 if dimensions == 3 else 0)
        )

        # Create ring boundaries
        ring_edges = np.linspace(0, max_distance, num_rings + 1)

        # Create angular sector boundaries (in radians)
        angle_edges = np.linspace(-np.pi, np.pi, num_angular_sectors + 1)

        # Create an empty mask for the result
        result_mask = np.zeros_like(img_array, dtype=np.uint8)

        # Process each segment in the polar grid
        for i in range(num_rings):
            inner_radius = ring_edges[i]
            outer_radius = ring_edges[i + 1]

            for j in range(num_angular_sectors):
                start_angle = angle_edges[j]
                end_angle = angle_edges[j + 1]

                # Create segment mask
                segment_mask = (
                    (distances >= inner_radius) & (distances < outer_radius) & (angles >= start_angle) & (angles < end_angle) & valid_mask
                )

                if np.sum(segment_mask) < 100:
                    continue

                segment_pixels = img_array[segment_mask].reshape(-1, 1)

                if len(np.unique(segment_pixels)) <= 1:
                    continue

                try:
                    kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(segment_pixels)
                    labels = kmeans.labels_
                    centers = kmeans.cluster_centers_

                    foreground_cluster = np.argmax(centers)

                    segment_labels = np.zeros(segment_mask.shape, dtype=np.int32)
                    segment_labels[segment_mask] = labels
                    result_mask[segment_mask & (segment_labels == foreground_cluster)] = 1

                except Exception as e:
                    print(f"Error processing segment r={i}, θ={j}: {str(e)}")

        result_sitk = sitk.GetImageFromArray(result_mask)
        result_sitk.CopyInformation(img)
        result_sitk = sitk.Cast(result_sitk, img.GetPixelID())

        if return_mask:
            return result_sitk
        else:
            return sitk.Multiply(img, result_sitk)

    def denoise_data(self, method="gaussian", sigma_gaussian=2, radius_median=2, domain_sigma_bilateral=2, range_sigma_bilateral=50):
        if method == "gaussian":
            return sitk.SmoothingRecursiveGaussian(self.data, sigma=sigma_gaussian)
        elif method == "median":
            return sitk.Median(self.data, [radius_median] * self.data.GetDimension())
        elif method == "bilateral":
            return sitk.Bilateral(self.data, domainSigma=domain_sigma_bilateral, rangeSigma=range_sigma_bilateral)
        raise Exception("This denoising method is not implemented.")

    def replace_x_with_y(self, x=0, y="mean", img=None):
        """Replace the value x of the image by y.

        Args:
            x (int, optional): Value to replace. Defaults to 0.
            y (str, optional): Replacement value or statistic ("mean" or "median"). Defaults to "mean".
            img (sitk.Image, optional): Image to process. Defaults to None.

        Returns:
            sitk.Image: Image with replaced values.
        """
        if img is None:
            img = self.data
        data_np = sitk.GetArrayFromImage(img)
        non_x_pixels = data_np[data_np != x]

        if y == "mean":
            y = np.mean(non_x_pixels)
        elif y == "median":
            y = np.median(non_x_pixels)

        if not isinstance(y, numbers.Real):
            raise Exception("y should nummeric or mean or median!")

        data_np[data_np == x] = y

        result_data = sitk.GetImageFromArray(data_np)
        result_data.CopyInformation(img)
        return result_data

    def permute_axes(self, order, img=None):
        """
        Permute the axes of the image according to the specified order.

        Args:
            order (list): A list of integers specifying the new order of axes.
            img (sitk.Image, optional): The image to permute. Defaults to self.data.

        Returns:
            sitk.Image: The permuted image.
        """
        save_params = False
        if img is None:
            img = self.data
            save_params = True

        print(f"Permuting moving image axes: {order}")

        # Use SimpleITK's PermuteAxesImageFilter
        permute_filter = sitk.PermuteAxesImageFilter()
        permute_filter.SetOrder([int(i) for i in order])  # ensure plain Python int
        img = permute_filter.Execute(img)

        # Update moving size after permutation
        moving_size = list(img.GetSize())
        print(f"After permutation, moving size: {moving_size}")

        # Save in params
        if save_params:
            if "permutation" not in self.params.keys():
                self.params["permutation"] = {}
            self.update_params({"order": order, "axis_convention": "XYZ"}, base_dict=self.params["permutation"])

        return img

    def get_permutation_order(self):
        """Get the axis order permute_axes applied to this image, in its XYZ convention.

        The order is only saved when the axes had to be permuted, so its absence means the image was
        left as it is, which is what the identity order stands for.

        Returns:
            list: The (x, y, z) axis order, [0, 1, 2] when this image was never permuted.
        """
        return self.params.get("permutation", {}).get("order", [0, 1, 2])

    def pad_image(self, padding, pad_value=0, img=None):
        # Do padding function in microCT to align with the registration padding
        if img is None:
            img = self.data

        padding = list(padding)

        # Get image dimensions and size
        dimension = img.GetDimension()

        # Check if padding has correct format
        if len(padding) != dimension:
            if dimension == 3 and len(padding) == 2:
                # Assume no z-padding if not provided for 3D image
                padding.append([0, 0])
            else:
                raise ValueError(f"Padding must match image dimensions. Expected {dimension}D padding, got {len(padding)}D.")

        padding_lower = [p[0] for p in padding]  # [x_min, y_min, z_min]
        padding_upper = [p[1] for p in padding]  # [x_max, y_max, z_max]

        # Apply padding with constant value 0
        img = sitk.ConstantPad(img, padding_lower, padding_upper, pad_value)
        return img

    def preprocess_odd_padding(self, scale_factor, index=0, pad=None):
        """If only one pixel of padding difference between the two sides, we need to adapt the padding to almost the same in both sides
        even after scaling. To keep the center of the image ~ constant for pyvips. Without this we can have big differences in padding when
        the scaling factor is big.

        Args:
            scale_factor (float): Scaling factor to adapt the padding.
            index (int, optional): Index of the padding tuple. Defaults to 0.

        Returns:
            tuple: preprocessed padding.
        """
        if pad is None:
            pad = self.params["registration"]["padding"]

        if np.abs(pad[index][0] - pad[index][1]) == 1:
            overall_padding = pad[index][0] + pad[index][1]
            padding_each_side = np.round(overall_padding * scale_factor)
            if padding_each_side % 2 == 0:
                padding = (padding_each_side // 2, padding_each_side // 2)
            else:
                if pad[index][0] - pad[index][1] > 0:
                    padding = (padding_each_side // 2, padding_each_side // 2 + 1)
                else:
                    padding = (padding_each_side // 2 + 1, padding_each_side // 2)
        else:
            padding = tuple(np.round(np.array(pad[index]) * scale_factor).astype(int))
        return (int(padding[0]), int(padding[1]))

    def resample_data(self, new_size=None, new_spacing=None, padding_value=0, adapt_landmarks=False, img=None):
        """Resample the image either to a new size or a new sapcing. You need to provide only one of the two.

        Args:
            new_size (list, optional): New size of the image. Defaults to None.
            new_spacing (list, optional): New spacing of the image. Defaults to None.
            padding_value (int, optional): Padding value for areas outside the original image. Defaults to 0.
            adapt_landmarks (bool, optional): Whether to adapt landmarks according to the resampling. Defaults to False.
            img (sitk.Image, optional): Image to process. Defaults to None.

        Returns:
            sitk.Image: Resampled image.
        """
        if img is None:
            img = self.data

        original_size = img.GetSize()
        original_spacing = img.GetSpacing()

        if new_size is None:
            new_size = [int(round(osz * ospc / nspc)) for osz, ospc, nspc in zip(original_size, original_spacing, new_spacing)]
            print("Old size = {}. New size = {}.".format(img.GetSize(), new_size))
        elif new_spacing is None:
            new_spacing = [osz / nsz * ospc for osz, ospc, nsz in zip(original_size, original_spacing, new_size)]
            print("Old spacing = {}. New spacing = {}.".format(img.GetSpacing(), new_spacing))
        else:
            raise Exception("A new size or a new spacing has to be given!")

        resample_filter = sitk.ResampleImageFilter()
        resample_filter.SetOutputSpacing(new_spacing)
        resample_filter.SetSize(new_size)
        resample_filter.SetInterpolator(sitk.sitkLinear)
        resample_filter.SetDefaultPixelValue(padding_value)
        resample_filter.SetOutputDirection(img.GetDirection())
        resample_filter.SetOutputOrigin(img.GetOrigin())

        resampled_image = resample_filter.Execute(img)

        if adapt_landmarks and self.landmarks_df is not None:
            self.adapt_landmarks_with_scaling(scale_factor=original_spacing[0] / new_spacing[0])

        return resampled_image

    def rotate(self, clockwise=False):
        perm_axis, flip_axis = [1, 0], [True, False] if clockwise else [False, True]
        if self.data.GetDimension() == 3:
            perm_axis.append(2)
            flip_axis.append(False)
        perm_img = sitk.PermuteAxes(self.data, perm_axis)
        rotated_data = sitk.Flip(perm_img, flip_axis)
        rotated_data.SetOrigin(self.data.GetOrigin())
        rotated_data.SetDirection(self.data.GetDirection())
        spacing = np.array(self.data.GetSpacing())
        spacing[:2] = spacing[:2][::-1]
        rotated_data.SetSpacing(spacing)
        return rotated_data

    def rotate_data_with_reference(self, data_factor_x_y, reference_factor_x_y, threshold=1.0, clockwise=False):
        if ((data_factor_x_y > 1 and reference_factor_x_y < 1) or (data_factor_x_y < 1 and reference_factor_x_y > 1)) and (
            np.abs(data_factor_x_y - reference_factor_x_y) - np.abs(data_factor_x_y - 1 / reference_factor_x_y) > threshold
        ):
            print("Rotating data by 90 degrees to match reference aspect ratio.")
            rotated_data = self.rotate(clockwise=clockwise)
            self.update_params({"rotation": {"angle": np.pi / 2, "clockwise": clockwise}}, base_dict=self.params["registration"])
            return rotated_data
        else:
            self.update_params({"rotation": {"angle": 0, "clockwise": clockwise}}, base_dict=self.params["registration"])
            return self.data

    def rotate_data_with_reference_with_mask(
        self, reference_data, mask_reference=None, mask=None, threshold=0.1, clockwise=False, opening_radius=None
    ):
        if mask_reference is None:
            mask_reference = sitk.GetArrayFromImage(reference_data) > 0
        if mask is None:
            mask = sitk.GetArrayFromImage(self.data) > 0

        # Apply opening operation to clean up masks
        if opening_radius is not None:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_radius * 2 + 1, opening_radius * 2 + 1))
            mask_reference = cv2.morphologyEx(mask_reference.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)

        ys, xs = np.where(mask_reference)
        reference_factor_x_y = (xs.max() - xs.min()) / (ys.max() - ys.min())

        ys, xs = np.where(mask)
        data_factor_x_y = (xs.max() - xs.min()) / (ys.max() - ys.min())

        print(f"Data factor x/y: {data_factor_x_y}, Reference factor x/y: {reference_factor_x_y}")
        return self.rotate_data_with_reference(data_factor_x_y, reference_factor_x_y, threshold=threshold, clockwise=clockwise)

    def histogram_matching(self, reference_data, number_of_histogram_levels=256, number_of_match_points=10):
        matcher = sitk.HistogramMatchingImageFilter()
        matcher.SetNumberOfHistogramLevels(number_of_histogram_levels)
        matcher.SetNumberOfMatchPoints(number_of_match_points)
        matcher.SetThresholdAtMeanIntensity(True)  # Option to threshold at mean intensity
        matched_image = matcher.Execute(self.data, reference_data)
        return matched_image

    def initial_guesser_registration_instance_optimization(
        self,
        fixed_data,
        keep_translation=True,
        padding=np.min,
        saving_dir=None,
        selection_epochs=30,
        refinement_epochs=5,
        thetas_to_test=[0, np.pi],
        test_horizontal_flipings=True,
        test_vertical_flipings=False,
        enable_rotation=True,
        enable_scale=True,
        use_mask=True,
    ):
        """Perform initial registration using the RobustInitialAlign3D class.

        Args:
            fixed_data (sitk.Image): The fixed image data for registration.
            keep_translation (bool): Whether to keep translation in the initial guesser affine matrix. Defaults to False.
            padding (int): Padding to apply during registration.
            saving_dir (str): Directory to save the registration results.
            selection_epochs (int): Number of epochs per sign combo during selection. Defaults to 30.
            refinement_epochs (int): Number of refinement epochs for the best combo. Defaults to 5.
            thetas_to_test (list): List of rotation angles (in radians) to test. Defaults to [0, np.pi].
            test_horizontal_flipings (bool): Whether to test horizontal flipings. Defaults to True.
            test_vertical_flipings (bool): Whether to test vertical flipings. Defaults to False.
            enable_rotation (bool): Whether to enable rotation optimization. Defaults to True.
            enable_scale (bool): Whether to enable uniform scale optimization (0.8–1.2). Defaults to True.
            use_mask (bool): Whether to use a mask for the fixed image during registration. Defaults to False.

        Returns:
            InitialAlign3D: the trained InitialAlign3D instance (best model) containing the best permutation of axes and the final parameters.
        """
        print("Start initial alignment guesser (robust).")
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)

        log_dir = os.path.join(saving_dir, "initial_guesser")
        os.makedirs(log_dir, exist_ok=True)

        if isinstance(fixed_data, sitk.SimpleITK.Image):
            fixed_data = sitk.GetArrayFromImage(fixed_data)

        aligner = RobustInitialAlign2D(
            fixed_img=fixed_data,
            moving_img=sitk.GetArrayFromImage(self.data),
            selection_epochs=selection_epochs,
            refinement_epochs=refinement_epochs,
            step_plot_tensorboard=np.inf,  # No need to plot to tensorbaord here.
            test_horizontal_flipings=test_horizontal_flipings,
            test_vertical_flipings=test_vertical_flipings,
            thetas_to_test=thetas_to_test,
            keep_translation=keep_translation,
            padding=padding,
            log_dir=log_dir,
            resolution_schedule=[(0, 0.1)],
            enable_rotation=enable_rotation,
            enable_scale=enable_scale,
            use_mask=use_mask,
        )

        best_model = aligner.run()

        return best_model

    def affine_registration_instance_optimization(
        self,
        fixed_data,
        affine_matrix=None,
        resolutions=None,
        saving_dir=None,
        max_epochs=500,
        rigid_only=False,
        padding=np.min,
        affine_kwargs=None,
        clean_radius_um=None,
    ):
        """Run the affine registration.

        Args:
            fixed_data (sitk.Image or np.array): Fixed image to register to.
            affine_matrix (torch.Tensor, optional): Initial affine matrix. Defaults to None.
            resolutions (list, optional): Resolutions to use for the registration. Defaults to None.
            saving_dir (str, optional): Directory where results are saved. Defaults to None.
            max_epochs (int, optional): Maximum number of epochs. Defaults to 500.
            rigid_only (bool, optional): If only rigid transformations are used. Defaults to False.
            padding (function, optional): Padding function to use. Defaults to np.min.
            affine_kwargs (dict, optional): Extra arguments for AffineInstanceOptimization, e.g.
                similarity_bounds to keep the transform a rotation and a bounded scale. Defaults to None.
            clean_radius_um (float, optional): Radius of the opening isolating the object to register,
                in micrometers. The segmentation of a lymph node keeps the tissue around it, and a
                free affine shears the node to cover that tissue rather than aligning it, so the
                affine is given the same isolated masks as the initial alignment. Defaults to None,
                the segmentation as it is.

        Returns:
            AffineInstanceOptimization: The affine registration instance.
        """
        print("Start affine registration.")
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)

        if isinstance(fixed_data, sitk.SimpleITK.Image):
            fixed_data = sitk.GetArrayFromImage(fixed_data)

        moving_data = sitk.GetArrayFromImage(self.data)

        is_3d = len(fixed_data.shape) == 3

        if clean_radius_um:
            spacing_um = np.array(self.data.GetSpacing()).min() * 1e3
            radius = int(round(clean_radius_um / max(spacing_um, 1e-6)))
            fixed_data = fixed_data * isolate_main_object((fixed_data > 0).astype(np.float32), radius)
            moving_data = moving_data * isolate_main_object((moving_data > 0).astype(np.float32), radius)
            print("Affine registered on the masks isolated with a {:.0f} um opening ({} voxels).".format(clean_radius_um, radius))

        affine_reg = AffineInstanceOptimization(
            fixed_img=fixed_data,
            moving_img=moving_data,
            resolution_schedule=resolutions if resolutions is not None else [0.25, 0.5, 0.75, 1.0],
            affine_matrix=affine_matrix,
            interpolation_mode="trilinear" if is_3d else "bilinear",
            is_3d=is_3d,
            rigid_only=rigid_only,
            padding=padding,
            **(affine_kwargs or {}),
        )
        checkpoints_files = sorted(glob.glob(os.path.join(saving_dir, "affine", "*/checkpoints/*.ckpt")))
        if len(checkpoints_files) > 0:
            print("Load the last checkpoint for the affine registration: {}.".format(checkpoints_files[-1]))
            affine_reg.checkpoints_path = checkpoints_files[-1]
            affine_reg.load_checkpoints()
        else:
            tb_logger = pl_loggers.TensorBoardLogger(save_dir=saving_dir, name="affine")
            trainer = Trainer(
                max_epochs=max_epochs, logger=tb_logger, log_every_n_steps=1, callbacks=[LearningRateMonitor(logging_interval="epoch")]
            )
            trainer.fit(affine_reg)
        return affine_reg

    def deformable_registration_instance_optimization(
        self,
        fixed_data,
        affine_matrix=None,
        saving_dir=None,
        max_epochs=300,
        padding=np.min,
        resolutions=[(0, 0.25), (200, 0.5)],
        control_point_spacing_um=3000.0,
        apply_blur=True,
        blur_sigma_um=10.0,
        name="deformable",
        lr=1e-3,
        loss_name="masked_mi",
        loss_args={"num_bins": 23},
        reg_loss_name="bending",
        reg_loss_args={"normalize": True},
        reg_loss_coeff=0.5,
        add_lncc_loss=False,
        lncc_coefficient=1e-4,
        adaptive_lncc=False,
        outside_overlap_penalty_coeff=0.0,
        overlap_mask_dilation_px=0,
        outside_overlap_directional_band_px=3,
        outside_overlap_directional_axes="all",
        outside_overlap_directional_side="both",
        overlap_mask_mode="intersection",
        shape_loss_coeff=0.0,
    ):
        """Run the deformable registration

        Args:
            fixed_data (sitk.Image or np.array): Fixed image to register to.
            affine_matrix (torch.Tensor, optional): Initial affine matrix. Defaults to None.
            resolutions (list, optional): Resolutions to use for the registration. Defaults to None.
            saving_dir (str, optional): Directory where results are saved. Defaults to None.
            max_epochs (int, optional): Maximum number of epochs. Defaults to 1500.
            padding (function, optional): Padding function to use. Defaults to np.min.
            resolutions (list, optional): List of tuples (resolution in um, corresponding downsampling factor) to use for the multi-resolution registration. Defaults to [(0, 0.25), (200, 0.5)].
            control_point_spacing_um (float, optional): Control point spacing in micrometers for the b-spline deformable registration. Defaults to 3000.0.
            apply_blur (bool, optional): Whether to apply Gaussian blur to the images at the beginning of the registration. Defaults to True.
            blur_sigma_um (float, optional): Sigma in micrometers of the blur applied when apply_blur is True. Defaults to 10.0.
            name (str, optional): Name for the registration instance. Defaults to "deformable".
            lr (float, optional): Learning rate for the registration optimization. Defaults to 1e-3.
            loss_name (str, optional): Name of the loss function to use for the registration. Defaults to "masked_mi" (masked mutual information).
            loss_args (dict, optional): Additional arguments for the loss function. Defaults to {"num_bins": 23}.
            reg_loss_name (str, optional): Name of the regularization loss function to use for the registration. Defaults to "bending" (bending energy).
            reg_loss_args (dict, optional): Additional arguments for the regularization loss function. Defaults to {"normalize": True}.
            reg_loss_coeff (float, optional): Coefficient for the regularization loss. Defaults to 0.5.
            add_lncc_loss (bool, optional): Whether to add a local normalized cross-correlation loss to the main loss. Defaults to False.
            lncc_coefficient (float, optional): Coefficient for the local normalized cross-correlation loss if add_lncc_loss is True. Defaults to 1e-4.
            overlap_mask_mode (str, optional): Voxels the masked similarity is computed on, "intersection" or
                "union" of the fixed and warped moving supports. Defaults to "intersection".
            shape_loss_coeff (float, optional): Weight of the soft Dice loss between the fixed and warped moving
                supports. 0 disables it. Defaults to 0.0.

        Returns:
            DeformableInstanceOptimization: The deformable registration instance.
        """
        print("Start deformable registration.")
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)

        if isinstance(fixed_data, sitk.SimpleITK.Image):
            fixed_data = sitk.GetArrayFromImage(fixed_data)

        moving_data = sitk.GetArrayFromImage(self.data)

        is_3d = len(fixed_data.shape) == 3

        deformable_reg = DeformableSplineInstanceOptimization(
            fixed_img=fixed_data,
            moving_img=moving_data,
            pixel_spacing_um=self.data.GetSpacing()[0] * 1e3,  # Assuming isotropic spacing and aligned spacing between fixed and moving
            affine_matrix=affine_matrix,
            resolution_schedule=resolutions if resolutions is not None else [0.25, 0.5, 0.75, 1.0],
            is_3d=is_3d,
            padding=padding,
            lr=lr,
            control_point_spacing_um=control_point_spacing_um,
            apply_blur=apply_blur,
            blur_sigma_um=blur_sigma_um,
            loss_name=loss_name,
            loss_args=loss_args,
            reg_loss_name=reg_loss_name,
            reg_loss_args=reg_loss_args,
            reg_loss_coeff=reg_loss_coeff,
            add_lncc_loss=add_lncc_loss,
            lncc_coefficient=lncc_coefficient,
            adaptive_lncc=adaptive_lncc,
            outside_overlap_penalty_coeff=outside_overlap_penalty_coeff,
            overlap_mask_dilation_px=overlap_mask_dilation_px,
            outside_overlap_directional_band_px=outside_overlap_directional_band_px,
            outside_overlap_directional_axes=outside_overlap_directional_axes,
            outside_overlap_directional_side=outside_overlap_directional_side,
            overlap_mask_mode=overlap_mask_mode,
            shape_loss_coeff=shape_loss_coeff,
        )
        checkpoints_files = sorted(glob.glob(os.path.join(saving_dir, name, "*/checkpoints/*.ckpt")))
        if len(checkpoints_files) > 0:
            print("Load the last checkpoint for the deformable registration: {}.".format(checkpoints_files[-1]))
            deformable_reg.checkpoints_path = checkpoints_files[-1]
            deformable_reg.load_checkpoints()
        else:
            tb_logger = pl_loggers.TensorBoardLogger(save_dir=saving_dir, name=name)
            trainer = Trainer(
                max_epochs=max_epochs, logger=tb_logger, log_every_n_steps=1, callbacks=[LearningRateMonitor(logging_interval="epoch")]
            )
            trainer.fit(deformable_reg)
        return deformable_reg

    def registration_instance_optimization(
        self,
        fixed_data,
        initial_guess=True,
        only_affine=True,
        rigid_only=False,
        resolutions=None,
        apply_to_high_res=False,
        saving_dir=None,
        affine_epochs=500,
        padding=np.min,
        affine_init_matrix=None,
        deformable_epochs=300,
        deformable_kwargs=None,
        initial_guess_kwargs=None,
        affine_kwargs=None,
    ):
        """Do all the steps of the registration one after the other. First initial alignment, then affine registration and finally
        deformable registration.

        Args:
            fixed_data (sitk.Image or np.array): Fixed image to register to.
            initial_guess (bool, optional): Whether to use initial guess. Defaults to True.
            only_affine (bool, optional): Whether to only do affine registration. Defaults to True.
            rigid_only (bool, optional): Whether to only do rigid registration. Defaults to False.
            resolutions (list, optional): Resolutions to use for the affine registration. Defaults to None.
            apply_to_high_res (bool, optional): Whether to apply the registration results to high resolution data. Only of for H&E data. Defaults to False.
            saving_dir (str, optional): Directory where results are saved. Defaults to None.
            affine_epochs (int, optional): Maximum number of epochs for affine registration. Defaults to 500.
            padding (function, optional): Padding function to use. Defaults to np.min.
            afffine_init_matrix (torch.Tensor, optional): Initial affine matrix to start the affine registration from. If None, it will be initialized as identity or with the initial guesser if initial_guess is True. Defaults to None.
            deformable_epochs (int, optional): Maximum number of epochs for deformable registration. Defaults to 300.
            deformable_kwargs (dict, optional): Additional arguments for the deformable registration. Defaults to None.
            initial_guess_kwargs (dict, optional): Additional arguments for the initial guesser, e.g. the
                method to align with. Defaults to None.
            affine_kwargs (dict, optional): Additional arguments for the affine registration, e.g.
                similarity_bounds to keep the transform a rotation and a bounded scale. Defaults to None.
        Returns:
            tuple: (affine_reg, deformable_reg, padding_info)
        """
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)
        print("Saving directory: {}".format(saving_dir))

        print("Starting registration training.")

        if initial_guess:
            initial_guesser = self.initial_guesser_registration_instance_optimization(
                fixed_data, saving_dir=saving_dir, padding=padding, **(initial_guess_kwargs or {})
            )

        affine_reg = self.affine_registration_instance_optimization(
            fixed_data,
            affine_matrix=affine_init_matrix if not initial_guess else initial_guesser.affine_matrix.clone(),
            resolutions=resolutions,
            saving_dir=saving_dir,
            max_epochs=affine_epochs,
            rigid_only=rigid_only,
            padding=padding,
            affine_kwargs=affine_kwargs,
            clean_radius_um=getattr(initial_guesser, "clean_radius_um", None) if initial_guess else None,
        )
        padding_info = affine_reg.get_padding_info()

        deformable_reg = None
        if not only_affine:
            deformable_reg = self.deformable_registration_instance_optimization(
                fixed_data,
                affine_matrix=affine_reg.get_final_affine_matrix(),
                saving_dir=saving_dir,
                max_epochs=deformable_epochs,
                padding=padding,
                **deformable_kwargs,
            )

        if apply_to_high_res:
            pass

        return affine_reg, deformable_reg, padding_info

    def load_landmarks(self):
        pass

    def adapt_landmarks_with_padding(self, padding):
        # padding ((row_left_pad, row_right_pad), (col_top_pad, col_bottom_pad))
        if self.landmarks_df is None:
            raise ValueError("Landmarks dataframe is not set. Please load the landmarks first.")
        self.landmarks_df["height"] += padding[0][0]
        self.landmarks_df["width"] += padding[1][0]

    def adapt_landmarks_with_scaling(self, scale_factor):
        # scale_factor is a number or tuple/list with (width, height)
        if self.landmarks_df is None:
            raise ValueError("Landmarks dataframe is not set. Please load the landmarks first.")
        self.landmarks_df["width"] *= scale_factor if isinstance(scale_factor, numbers.Number) else scale_factor[0]
        self.landmarks_df["height"] *= scale_factor if isinstance(scale_factor, numbers.Number) else scale_factor[1]

    def apply_transformation_high_res(
        self,
        affine_matrix,
        displacement_field=None,
        training_pad=((0, 0), (0, 0)),
        training_img_shape=None,
        saving_dir=None,
        warped_pytorch_img=None,
    ):
        # Only H&E for the moment
        warnings.warn("Apply transformation on high resolution image is not implemented yet for this type of data.")

    def _create_dask_array_from_sitk(self, img, chunk_size=None):
        """
        Convert a SimpleITK image to a dask array for efficient lazy loading.

        Args:
            img (sitk.Image): SimpleITK image to convert
            chunk_size (tuple, optional): Size of dask chunks (z, y, x). If None, reasonable defaults will be used.

        Returns:
            tuple: (dask array, scale, dimensions)
        """
        import dask.array as da

        # Get image metadata
        size = img.GetSize()
        spacing = img.GetSpacing()
        ndim = img.GetDimension()

        # Convert SimpleITK spacing to napari scale (different axis order)
        scale = tuple(reversed(spacing))

        # Set appropriate chunk size if not provided
        if chunk_size is None:
            if ndim == 2:
                chunk_size = (min(512, size[1]), min(512, size[0]))
            else:  # 3D
                chunk_size = (min(8, size[2]), min(256, size[1]), min(256, size[0]))

        # Create dask array with lazy loading
        if ndim == 2:
            # For 2D images, shape is (y, x) in numpy/dask
            shape = (size[1], size[0])

            # Create dask array
            def get_block_2d(block, block_info=None):
                # Get the block info
                block_slices = block_info[0]["array-location"]
                y_slice, x_slice = block_slices

                # Convert to SimpleITK indexing
                start_x, start_y = x_slice[0], y_slice[0]
                size_x, size_y = x_slice[1] - x_slice[0], y_slice[1] - y_slice[0]

                # Create index and size arrays for SimpleITK Extract
                index = [start_x, start_y]
                extract_size = [size_x, size_y]

                try:
                    extracted = sitk.Extract(img, size=extract_size, index=index)
                    return sitk.GetArrayFromImage(extracted)
                except Exception as e:
                    print(f"Error extracting block at {index} with size {extract_size}: {e}")
                    return np.zeros((size_y, size_x), dtype=np.uint16)

            dask_data = da.zeros(shape, chunks=chunk_size, dtype=np.uint16)
            dask_data = da.map_blocks(get_block_2d, dask_data, dtype=np.uint16)

        else:  # 3D
            # For 3D images, shape is (z, y, x) in numpy/dask
            shape = (size[2], size[1], size[0])

            def get_block_3d(block, block_info=None):
                if block_info is None:
                    return np.zeros((0, 0, 0), dtype=np.uint16)

                # Get the block info
                block_slices = block_info[0]["array-location"]
                z_slice, y_slice, x_slice = block_slices

                # Convert slice tuples to start/size for SimpleITK
                start_x, start_y, start_z = x_slice[0], y_slice[0], z_slice[0]
                size_x = x_slice[1] - x_slice[0]
                size_y = y_slice[1] - y_slice[0]
                size_z = z_slice[1] - z_slice[0]

                # Create index and size arrays for SimpleITK Extract
                index = [start_x, start_y, start_z]
                extract_size = [size_x, size_y, size_z]

                try:
                    extracted = sitk.Extract(img, size=extract_size, index=index)
                    return sitk.GetArrayFromImage(extracted)
                except Exception as e:
                    print(f"Error extracting block at {index} with size {extract_size}: {e}")
                    return np.zeros((size_z, size_y, size_x), dtype=np.uint16)

            dask_data = da.zeros(shape, chunks=chunk_size, dtype=np.uint16)
            dask_data = da.map_blocks(get_block_3d, dask_data, dtype=np.uint16)

        return dask_data, scale, ndim

    def _create_multiscale_pyramid(self, dask_data, min_size=512):
        """
        Create a multiscale pyramid for better performance with large volumes.

        Args:
            dask_data (dask.array): The dask array to create a pyramid from
            min_size (int): Smallest dimension size to stop downsampling at

        Returns:
            list: A list of dask arrays forming a multiscale pyramid
        """
        import dask.array as da

        # If the array is already small or not 3D, skip pyramid creation
        if len(dask_data.shape) < 3 or min(dask_data.shape[1:]) <= min_size:
            return dask_data, False

        pyramid = [dask_data]
        current_level = dask_data
        level = 1

        while min(current_level.shape[1:]) > min_size:
            # Downsample by factor of 2 in each spatial dimension
            if current_level.shape[0] > 1:  # If z dimension has multiple slices
                downsampled = da.coarsen(np.mean, current_level, {0: 1, 1: 2, 2: 2}, trim_excess=True)
            else:
                # If z has only one dimension, don't downsample it
                downsampled = da.coarsen(np.mean, current_level, {1: 2, 2: 2}, trim_excess=True)

            pyramid.append(downsampled)
            current_level = downsampled
            level += 1
            print(f"Added pyramid level {level} with shape {downsampled.shape}")

        print(f"Created multiscale pyramid with {len(pyramid)} levels")
        return pyramid, True

    def launch_napari(self, chunk_size=None, multiscale=False, img=None, overlay_images=None, main_img_name="Main Image", rotate=0):
        """Launch napari viewer with efficient lazy loading for SimpleITK data.

        Args:
            chunk_size (tuple or None): Size of dask chunks (z, y, x). If None, reasonable defaults will be used.
            multiscale (bool): Whether to create a multiscale pyramid for large volumes.
            img (sitk.Image, optional): Main image to visualize. Defaults to self.data.
            overlay_images (dict, optional): Dictionary of {name: image} pairs to display as overlays.
                Images can be SimpleITK Images, masks, or segmentations.

        Returns:
            napari.Viewer: The napari viewer instance
        """
        import napari

        if img is None:
            img = self.data

        if img is None:
            raise ValueError(
                "{} has no sitk data to view: pass img=, or build self.data first "
                "(e.g. convert_to_sitk for a zarr-backed volume). Use view() to browse the zarr arrays instead.".format(
                    self.__class__.__name__
                )
            )

        print("Processing main image...")
        main_dask, main_scale, ndim = self._create_dask_array_from_sitk(img, chunk_size)

        # Create a multiscale pyramid for better performance if requested
        if multiscale and ndim == 3 and (min(main_dask.shape[1:]) > 512):
            data_to_display, is_multiscale = self._create_multiscale_pyramid(main_dask)
        else:
            data_to_display, is_multiscale = main_dask, False

        # Start Napari
        viewer = napari.Viewer()

        # Add the main image
        _ = viewer.add_image(
            data_to_display,
            name=main_img_name,
            scale=main_scale,
            multiscale=is_multiscale,
            contrast_limits=None,  # Let napari determine this automatically
            rotate=rotate,
        )

        # Add overlay images if provided
        if overlay_images:
            for name, overlay_img in overlay_images.items():
                # Handle the case where overlay is a binary mask
                if isinstance(overlay_img, sitk.Image) and overlay_img.GetPixelID() == sitk.sitkUInt8:
                    # Check if it's likely a binary mask
                    stats = sitk.StatisticsImageFilter()
                    stats.Execute(overlay_img)
                    if stats.GetMaximum() <= 1 and stats.GetMinimum() >= 0:
                        # It's a binary mask - process as labels
                        overlay_dask, overlay_scale, _ = self._create_dask_array_from_sitk(overlay_img, chunk_size)
                        viewer.add_labels(
                            overlay_dask,
                            name=name,
                            scale=overlay_scale,
                            opacity=0.5,
                            rotate=rotate,
                        )
                        continue

                # Process as a regular image
                overlay_dask, overlay_scale, overlay_ndim = self._create_dask_array_from_sitk(overlay_img, chunk_size)

                if multiscale and overlay_ndim == 3 and (min(overlay_dask.shape[1:]) > 512):
                    overlay_data, overlay_multiscale = self._create_multiscale_pyramid(overlay_dask)
                else:
                    overlay_data, overlay_multiscale = overlay_dask, False

                viewer.add_image(
                    overlay_data,
                    name=name,
                    scale=overlay_scale,
                    multiscale=overlay_multiscale,
                    opacity=0.7,  # Semi-transparent by default
                    blending="additive",  # Use additive blending for better overlay visualization
                    rotate=rotate,
                )

        print(f"Launched napari with {'multiscale' if is_multiscale else 'single scale'} data")
        return viewer
