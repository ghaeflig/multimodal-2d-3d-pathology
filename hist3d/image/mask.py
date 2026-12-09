import numpy as np
import SimpleITK as sitk
from skimage import morphology

from hist3d.helper.utils import get_bounding_box


class Mask:
    def __init__(self, mask, debug=False):
        """SimpleITK mask.

        Args:
            mask (sitk.Image): Mask.
            debug (bool, optional): If debug mode. Defaults to False.
        """
        self.mask = mask
        self.debug = debug

    def apply_mask(self, data):
        """Apply the mask to the data.

        Args:
            data (sitk.Image): The image data to mask.

        Returns:
            sitk.Image: The masked image.
        """
        # Mask via sitk.Mask rather than a multiplication: it takes a uint8 mask directly, so no
        # full-size copy of the mask in the data pixel type (float32 for micro-CT) is materialized.
        return sitk.Mask(data, sitk.Cast(self.mask, sitk.sitkUInt8))

    def remove_small_objects(self, min_size_factor=0.005, return_labeled_mask=False, mask=None):
        """Remove connected components smaller than a size threshold.

        Args:
            min_size_factor (float, optional): Fraction of the XY image size used as minimum object size. Defaults to 0.005.
            return_labeled_mask (bool, optional): If True, return the labeled mask instead of a binary mask. Defaults to False.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask with small objects removed, or labeled mask if return_labeled_mask is True.
        """
        if mask is None:
            mask = self.mask
        connected_components = sitk.ConnectedComponent(mask)
        img_size = mask.GetSize()
        min_object_size = min_size_factor * img_size[0] * img_size[1]
        is_3d = len(img_size) == 3
        if is_3d:
            min_object_size = min_object_size * 0.05 * img_size[2]  # 5% of all z slices presence
        labeled_mask = sitk.RelabelComponent(connected_components, minimumObjectSize=int(min_object_size))
        if return_labeled_mask:
            return labeled_mask
        return labeled_mask > 0

    def keep_largest_component(self, mask=None):
        """Keep only the largest connected component.

        Args:
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask containing only the largest connected component.
        """
        if mask is None:
            mask = self.mask

        # Get connected components
        connected_components = sitk.ConnectedComponent(mask)

        # Relabel components by size (largest gets label 1)
        labeled_mask = sitk.RelabelComponent(connected_components, sortByObjectSize=True)

        # Keep only the largest component (label 1)
        largest_component_mask = labeled_mask == 1

        return largest_component_mask

    def keep_large_components(self, min_fraction_of_largest=0.2, mask=None):
        """Keep every connected component at least min_fraction_of_largest the size of the largest one.

        Unlike keep_largest_component, this keeps all the pieces of an object split in several large
        parts (e.g. a paraffin block split by a crack) while still dropping the small ones.

        Args:
            min_fraction_of_largest (float, optional): Minimum size of a kept component relative to the
                largest one. Defaults to 0.2.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask containing the large connected components.
        """
        if mask is None:
            mask = self.mask

        # Relabel components by size (largest gets label 1)
        labeled_mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(labeled_mask)
        if stats.GetNumberOfLabels() == 0:
            return labeled_mask > 0

        largest = stats.GetNumberOfPixels(1)
        n_keep = sum(stats.GetNumberOfPixels(label) >= min_fraction_of_largest * largest for label in stats.GetLabels())

        # Labels are sorted by size, so the kept components are labels 1 to n_keep
        return (labeled_mask > 0) & (labeled_mask <= n_keep)

    def keep_largest_centered_cc(self, center_threshold=0.25, do_erosion=False, erosion_radius=3, mask=None):
        """Keep the largest connected component that is sufficiently centered in the XY plane.

        Args:
            center_threshold (float, optional): Maximum allowed normalized distance from the image center in XY. Defaults to 0.25.
            do_erosion (bool, optional): If True, apply erosion before and dilation after component selection to disconnect touching components. Defaults to False.
            erosion_radius (int, optional): Kernel radius used for erosion and dilation. Defaults to 3.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask containing only the selected centered connected component.
        """
        if mask is None:
            mask = self.mask

        # Erode to disconnect barely touching components
        if do_erosion:
            mask = sitk.BinaryErode(mask, kernelRadius=[erosion_radius] * mask.GetDimension())

        # Label connected components and relabel by size (largest = label 1)
        connected_components = sitk.ConnectedComponent(mask)
        labeled_mask = sitk.RelabelComponent(connected_components, sortByObjectSize=True)

        # Get shape statistics (centroid, size) for each component
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(labeled_mask)

        # Get image physical center
        size = np.array(mask.GetSize())  # (x, y, z)
        spacing = np.array(mask.GetSpacing())
        origin = np.array(mask.GetOrigin())
        physical_size = size * spacing
        img_center = origin + physical_size / 2.0

        largest_component_label = None
        for lbl in stats.GetLabels():
            centroid = np.array(stats.GetCentroid(lbl))  # physical coordinates (x, y, z)

            # Check centering only in XY plane
            centroid_xy = centroid[:2]
            img_center_xy = img_center[:2]
            physical_size_xy = physical_size[:2]

            distance_from_center = np.linalg.norm(centroid_xy - img_center_xy) / np.linalg.norm(physical_size_xy)

            if distance_from_center < center_threshold:
                largest_component_label = lbl
                break

            print(
                f"Component {lbl} is not centered (size={stats.GetNumberOfPixels(lbl)}, centroid={centroid}, distance from center (xy)={distance_from_center:.2f})"
            )

        # Fallback to largest component if none are centered
        labels = stats.GetLabels()
        if largest_component_label is None:
            largest_component_label = labels[0] if len(labels) > 0 else 1

        result_mask = sitk.Cast(labeled_mask == largest_component_label, sitk.sitkUInt8)

        if do_erosion:
            result_mask = sitk.BinaryDilate(result_mask, kernelRadius=[erosion_radius] * mask.GetDimension())

        return result_mask

    @staticmethod
    def get_largest_xy_slice_from_component(cc, z_min, z_size, label):
        """Find the Z index of the slice with the largest area for a given connected component label.

        Args:
            cc (sitk.Image): Labeled connected component image.
            z_min (int): Starting Z index of the component bounding box.
            z_size (int): Number of Z slices in the component bounding box.
            label (int): Label of the connected component to inspect.

        Returns:
            int: Z index of the slice with the largest area for the given label.
        """
        max_area = 0
        largest_z = z_min
        for z in range(z_min, z_min + z_size):
            # Extract the 2D slice
            cc_slice = sitk.GetArrayFromImage(cc[:, :, z])
            object_slice = cc_slice == label
            # Calculate the area of the object in this slice
            slice_area = object_slice.sum()
            if slice_area > max_area:
                max_area = slice_area
                largest_z = z
        return largest_z

    def filter_border_regions(self, accepted_offset_from_border=10, mask=None):
        """Remove connected components that touch or are too close to the image border in XY.

        Args:
            accepted_offset_from_border (int, optional): Minimum distance in pixels from the image border. Defaults to 10.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask with border-touching components removed.
        """
        if mask is None:
            mask = self.mask
        # Connected component analysis
        cc = sitk.ConnectedComponent(mask)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(cc)

        # Initialize an empty mask
        filtered_mask = sitk.Image(mask.GetSize(), sitk.sitkUInt8)
        filtered_mask.CopyInformation(mask)
        is_3d = len(filtered_mask.GetSize()) == 3

        for label in stats.GetLabels():
            if is_3d:
                # Get the bounding box of the connected component
                bounding_box = stats.GetBoundingBox(label)  # [x_min, y_min, z_min, x_size, y_size, z_size]
                # Calculate the middle z-slice
                z_min = bounding_box[2]
                z_size = bounding_box[5]
                # Extract the largest 2D slice of the component in the XY plane
                largest_z = self.get_largest_xy_slice_from_component(cc, z_min, z_size, label)
                cc_slice = sitk.GetArrayFromImage(cc[:, :, largest_z])
                object_slice = cc_slice == label
            else:
                object_slice = sitk.GetArrayFromImage(cc) == label

            rmin, rmax, cmin, cmax = get_bounding_box(object_slice)
            if (
                rmin < accepted_offset_from_border
                or rmax > (object_slice.shape[0] - accepted_offset_from_border)
                or cmin < accepted_offset_from_border
                or cmax > (object_slice.shape[1] - accepted_offset_from_border)
            ):
                print("Label {} is discarded because it is on the border. Bounding box = {}.".format(label, [rmin, rmax, cmin, cmax]))
            else:
                filtered_mask = filtered_mask | (cc == label)

        return filtered_mask

    def filter_non_circular_regions(self, circularity_threshold=0.2, mask=None):
        """Remove connected components whose 2D cross-section is not sufficiently circular.

        Args:
            circularity_threshold (float, optional): Minimum circularity score (4*pi*area/perimeter^2) to keep a component. Defaults to 0.2.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Binary mask with non-circular components removed.
        """
        if mask is None:
            mask = self.mask
        # Connected component analysis
        cc = sitk.ConnectedComponent(mask)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(cc)

        # Initialize an empty mask
        filtered_mask = sitk.Image(mask.GetSize(), sitk.sitkUInt8)
        filtered_mask.CopyInformation(mask)

        is_3d = len(filtered_mask.GetSize()) == 3
        for label in stats.GetLabels():
            if is_3d:
                # Get the bounding box of the connected component
                bounding_box = stats.GetBoundingBox(label)  # [x_min, y_min, z_min, x_size, y_size, z_size]
                # Calculate the middle z-slice
                z_min = bounding_box[2]
                z_size = bounding_box[5]
                # Extract the largest 2D slice of the component in the XY plane
                largest_z = self.get_largest_xy_slice_from_component(cc, z_min, z_size, label)
                cc_slice = sitk.GetArrayFromImage(cc[:, :, largest_z])
                object_slice = cc_slice == label
            else:
                object_slice = sitk.GetArrayFromImage(cc) == label
            # Pad to get the border perimeter for object that are in the border
            object_slice = np.pad(object_slice, pad_width=1, mode="constant", constant_values=0)
            # Compute 2D area and perimeter for the slice
            area = np.sum(object_slice)
            perimeter = np.sum(morphology.binary_erosion(object_slice) ^ object_slice)
            if perimeter > 0 and area > 5:  # Avoid division by zero
                circularity = 4 * np.pi * (area / (perimeter**2))
                if circularity >= circularity_threshold:
                    filtered_mask = filtered_mask | (cc == label)
            if self.debug:
                print(f"Label {label}: Area = {area}, Perimeter = {perimeter}, Circularity = {circularity}")

        return filtered_mask

    def apply_gaussian_filtering(self, gaussian_sigma, min_size_factor, mask=None):
        """Smooth the mask boundaries using recursive Gaussian filtering, then remove small objects.

        Args:
            gaussian_sigma (float): Sigma value for the recursive Gaussian smoothing.
            min_size_factor (float): Fraction of the XY image size used as minimum object size after smoothing.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: Smoothed binary mask with small objects removed.
        """
        if mask is None:
            mask = self.mask
        print("Smoothing recursive gaussian phase.")
        smoothed = sitk.SmoothingRecursiveGaussian(mask, gaussian_sigma) > 0.5
        return self.remove_small_objects(min_size_factor=min_size_factor, return_labeled_mask=False, mask=smoothed)

    def close(
        self,
        erosion=False,
        min_size_factor=0.005,
        closing_radius=10,
        gaussian_sigma=15,
        accepted_offset_from_border=None,
        circularity_threshold=0.4,
        gaussian_filter_before_circularity=True,
        do_keep_largest_centered_cc=False,
        mask=None,
    ):
        """Apply a sequence of morphological and filtering operations to clean and close the mask.

        Args:
            erosion (bool, optional): If True, apply an initial binary erosion step. Defaults to False.
            min_size_factor (float, optional): Fraction of the XY image size used as minimum object size. Defaults to 0.005.
            closing_radius (int, optional): Kernel radius for morphological closing. Defaults to 10.
            gaussian_sigma (float, optional): Sigma for recursive Gaussian smoothing. If None, skipped. Defaults to 15.
            accepted_offset_from_border (int, optional): Minimum pixel distance from the border to keep a component. If None, skipped. Defaults to None.
            circularity_threshold (float, optional): Minimum circularity to keep a component. If None, skipped. Defaults to 0.4.
            gaussian_filter_before_circularity (bool, optional): If True, apply Gaussian filtering before circularity filtering; otherwise after. Defaults to True.
            do_keep_largest_centered_cc (bool, optional): If True, keep only the largest centered connected component at the end. Defaults to False.
            mask (sitk.Image, optional): Input mask. If None, uses self.mask. Defaults to None.

        Returns:
            sitk.Image: The processed binary mask.
        """
        if mask is None:
            mask = self.mask

        if erosion:
            # Step 1: Morphological erosion
            print("Erosion phase.")
            mask = sitk.BinaryErode(mask, kernelRadius=(1, 1, 1))

        # Step 2: Remove small objects
        print("Remove small object phase.")
        mask = self.remove_small_objects(min_size_factor=min_size_factor, return_labeled_mask=False, mask=mask)

        # Step 3: Morphological closing
        print("Closing phase.")
        closing_filter = sitk.BinaryMorphologicalClosingImageFilter()
        closing_filter.SetKernelRadius(closing_radius)
        mask = closing_filter.Execute(mask)

        # Step 4: Remove small holes (smaller than 5% of the image size)
        print("Remove small holes phase.")
        mask = sitk.Not(self.remove_small_objects(min_size_factor=0.05, return_labeled_mask=False, mask=sitk.Not(mask)))

        # Step 5: Gaussian filtering to smooth the mask boundaries
        if gaussian_filter_before_circularity and gaussian_sigma is not None:
            mask = self.apply_gaussian_filtering(mask=mask, gaussian_sigma=gaussian_sigma, min_size_factor=min_size_factor)

        if accepted_offset_from_border is not None:
            mask = self.filter_border_regions(accepted_offset_from_border=accepted_offset_from_border, mask=mask)

        # Step 6: Remove non circular objects
        if circularity_threshold is not None:
            print("Circularity thresholding phase.")
            mask = self.filter_non_circular_regions(circularity_threshold=circularity_threshold, mask=mask)

        if not gaussian_filter_before_circularity and gaussian_sigma is not None:
            mask = self.apply_gaussian_filtering(mask=mask, gaussian_sigma=gaussian_sigma, min_size_factor=min_size_factor)

        if do_keep_largest_centered_cc:
            print("Keep largest centered connected component phase.")
            mask = self.keep_largest_centered_cc(center_threshold=0.25, do_erosion=False, mask=mask)

        return mask

    def is_constant_mask(self):
        """Test if a mask is constant (all 0s or all 1s).

        Returns:
            dict: Dictionary with keys:
                - 'is_constant' (bool): True if the mask has a single unique value.
                - 'is_all_zeros' (bool): True if all pixels are 0.
                - 'is_all_ones' (bool): True if all pixels are 1.
                - 'unique_values' (list): List of unique values in the mask.
                - 'min' (float): Minimum pixel value.
                - 'max' (float): Maximum pixel value.
        """
        # Use SimpleITK statistics for efficiency
        stats = sitk.StatisticsImageFilter()
        stats.Execute(self.mask)

        min_val = stats.GetMinimum()
        max_val = stats.GetMaximum()

        # Check if constant
        is_constant = min_val == max_val
        is_all_zeros = min_val == 0 and max_val == 0
        is_all_ones = min_val == 1 and max_val == 1

        # Get unique values (if needed for debugging)
        if is_constant:
            unique_values = [min_val]
        else:
            # Only compute unique values if not constant (more expensive)
            arr = sitk.GetArrayViewFromImage(self.mask)
            unique_values = np.unique(arr).tolist()

        return {
            "is_constant": is_constant,
            "is_all_zeros": is_all_zeros,
            "is_all_ones": is_all_ones,
            "unique_values": unique_values,
            "min": min_val,
            "max": max_val,
        }


def mask_like(image, segmented):
    """The image set to 0 wherever the segmented image of the same grid is 0.

    Args:
        image (sitk.Image): The image to mask.
        segmented (sitk.Image): A segmented image on the same grid, 0 outside the tissue.

    Returns:
        sitk.Image: The masked image, with the grid of image.
    """
    if image.GetSize() != segmented.GetSize():
        raise ValueError("Cannot mask an image of size {} with a segmentation of size {}.".format(image.GetSize(), segmented.GetSize()))
    array = sitk.GetArrayFromImage(image)
    array[sitk.GetArrayViewFromImage(segmented) == 0] = 0
    masked = sitk.GetImageFromArray(array)
    masked.CopyInformation(image)
    return masked


def keep_largest_tissue_component(image):
    """The image set to 0 outside the largest connected component of its non-zero voxels.

    Drops the isolated specks a segmentation keeps next to the tissue, e.g. around an LSFM lymph node, so
    that a loss on the outlines matches the node alone.

    Args:
        image (sitk.Image): A segmented image, 0 outside the tissue.

    Returns:
        sitk.Image: The image restricted to its largest tissue component, with the grid of image.
    """
    return mask_like(image, Mask(image > 0).keep_largest_component())
