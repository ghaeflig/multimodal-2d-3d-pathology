import random
import warnings
from numbers import Number

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from skimage.exposure import match_histograms
from torch.utils.data import Dataset


def cap_resolution_schedule(resolutions, fixed_size, moving_size, max_voxels):
    """Lower the scale factors of a registration schedule so the padded image pair fits in memory.

    RegistrationDataset pads both images to the largest size of the two along each axis (see
    align_images_with_padding), so a moving volume that is thin along another axis than the fixed one,
    like an LSFM lymph node imaged on its edge against a flat micro-CT slab, makes a padded pair much
    larger than either image. Every scale is capped at the one that keeps the pair under max_voxels,
    and the entries the cap makes no finer than the previous one are dropped, so the schedule still
    only refines.

    Args:
        resolutions (list): (epoch, scale factor) pairs, the scale factor applying to each axis.
        fixed_size (tuple): Size of the fixed image.
        moving_size (tuple): Size of the moving image, along the same axes as fixed_size.
        max_voxels (int): Largest number of voxels (pixels in 2D) the padded pair may hold at any scale.

    Returns:
        list: The capped (epoch, scale factor) pairs, resolutions itself when no scale is capped.
    """
    padded_voxels = np.prod(np.maximum(fixed_size, moving_size), dtype=np.float64)
    max_scale = float((max_voxels / padded_voxels) ** (1 / len(fixed_size)))
    if all(scale <= max_scale for _, scale in resolutions):
        return resolutions

    capped = [(resolutions[0][0], min(resolutions[0][1], max_scale))]
    for epoch, scale in resolutions[1:]:
        scale = min(scale, max_scale)
        if scale > capped[-1][1]:
            capped.append((epoch, scale))

    print(
        "Padded pair of {:.2f}G voxels: resolution schedule {} capped to {} to stay under {:.0f}M voxels.".format(
            padded_voxels / 1e9, resolutions, [(epoch, round(scale, 3)) for epoch, scale in capped], max_voxels / 1e6
        )
    )
    return capped


class RegistrationDataset(Dataset):  # Maybe change to pl.LightningDataModule
    def __init__(
        self,
        fixed_img,
        moving_img,
        padding=np.min,
        center_padding=True,  # If the padding should be centered
        multiple=None,  # If the final size should be a multiple of a number
        histogram_matching_reference=None,  # If None no histogram matching
        transform=None,
        current_scale_factor=1,
        interpolation_mode="bilinear",
        align_corners=True,
        fixed_landmarks=None,
        moving_landmarks=None,
        is_3d=False,
        is_2d_to_3d=False,
        apply_2d_to_3d_pad=False,
        random_contrast=False,
        max_cache_size=1,
        fixed_mask=None,
        moving_mask=None,
        colored_fixed_img=None,  # Optional colored version of fixed_img for 2D-to-3D
    ):
        """Registration dataset for affine and deformable multiscale registration.

        Args:
            fixed_img (np.array or str or list): Fixed image array or path to the fixed image.
            moving_img (np.array or str or list): Moving image array or path to the moving image.
            padding (float or numpy functions, optional): Padding value to choose. Defaults to np.min.
            center_padding (bool, optional): If the padding should be centered or not. Defaults to True.
            current_scale_factor (int, optional): Scale factor to downsample the images. Defaults to 1.
            interpolation_mode (str, optional): Insterpolation mode for downsampling. Defaults to "bilinear".
            align_corners (bool, optional): Align corners for interpolation. Defaults to True.
            fixed_landmarks (pd.DataFrame, optional): Dataframe with the landmark positions ("height" and "width" columns) of the fixed image to evalute the performance of affine registrion. Defaults to None.
            moving_landmarks (pd.DataFrame, optional): Dataframe with the landmark positions ("height" and "width" columns) of the moving image to evalute the performance of affine registrion. Defaults to None.
            is_2d_to_3d (bool, optional): If the moving image is 2D and the fixed image is 3D. Defaults to False.
            apply_2d_to_3d_pad (bool, optional): If True, apply special padding for 2D-to-3D registration to center the 2D image within the 3D volume. Defaults to False.
            is_3d (bool, optional): If the images are 3D. Defaults to False.
            fixed_mask (np.array or str or list, optional): Fixed mask array or path to the fixed mask. Defaults to None.
            moving_mask (np.array or str or list, optional): Moving mask array or path to the moving mask. Defaults to None.
            colored_fixed_img (np.array or str or list, optional): Colored version of the fixed image for 2D-to-3D registration. Defaults to None.
        """
        self.fixed_img = fixed_img
        self.moving_img = moving_img
        if not isinstance(fixed_img, list):
            self.fixed_img = [self.fixed_img]
            self.moving_img = [self.moving_img]

        self.fixed_mask = fixed_mask
        self.moving_mask = moving_mask
        if fixed_mask is not None and not isinstance(fixed_mask, list):
            self.fixed_mask = [self.fixed_mask]
        if moving_mask is not None and not isinstance(moving_mask, list):
            self.moving_mask = [self.moving_mask]

        self.set_colored_fixed_img(colored_fixed_img)

        self.path_mode = False
        if isinstance(self.fixed_img[0], str):
            self.path_mode = True
        self.padding = padding
        self.center_padding = center_padding
        self.multiple = multiple
        self.histogram_matching_reference = histogram_matching_reference
        self.transform = transform
        self.current_scale_factor = current_scale_factor
        self.interpolation_mode = interpolation_mode
        self.align_corners = align_corners
        self.fixed_landmarks = fixed_landmarks
        self.moving_landmarks = moving_landmarks
        self.is_3d = is_3d
        self.is_2d_to_3d = is_2d_to_3d
        self.apply_2d_to_3d_pad = apply_2d_to_3d_pad

        self.random_contrast = random_contrast
        self.random_contrast_transforms = [
            # 1. No change (identity)
            lambda x: x,
            # 2. Invert intensities (preserve zeros)
            lambda x: torch.where(x > 0, 1.0 - x, x),
            # 3. Gamma correction with zero preservation
            lambda x: torch.where(x > 0, torch.pow(x, torch.tensor(random.uniform(0.5, 2.0))), x),
            # 4. Affine intensity transformation with zero preservation
            lambda x: torch.where(x > 0, x * torch.tensor(random.uniform(0.5, 1.5)) + torch.tensor(random.uniform(-0.25, 0.25)), x),
            # 5. Histogram equalization with zero preservation
            lambda x: torch.where(x > 0, (x - x[x > 0].min()) / (x[x > 0].max() - x[x > 0].min() + 1e-8), x),
        ]

        # Add caching per scale factor
        self._cache = {}  # Dictionary with scale_factor as key
        self._cache_order = []  # Track access order for LRU eviction
        self._cache_sources = {}  # Sources each scale factor was built from, see _sources
        self.max_cache_size = max_cache_size

        # Padded and normalized full resolution images, which every scale factor is downsampled from,
        # and their shapes and paddings, kept after the images are released.
        self._prepared = {}
        self._geometry = {}

    def set_colored_fixed_img(self, colored_fixed_img):
        self.colored_fixed_img = colored_fixed_img
        if not isinstance(colored_fixed_img, list):
            self.colored_fixed_img = [self.colored_fixed_img]

    def set_max_cache_size(self, max_cache_size):
        self.max_cache_size = max_cache_size

    def verify_img_grayscale(self, img):
        shape = img.shape
        if (len(shape) > 2 and not self.is_3d) or (len(shape) > 3 and self.is_3d):
            if isinstance(img, torch.Tensor):
                if shape[0] == 3:
                    print("Transforming to grayscale")
                    img = torchvision.transforms.functional.rgb_to_grayscale(img, num_output_channels=1)
            elif isinstance(img, np.ndarray):
                img = img[0]
                if shape[-1] == 3:
                    print("Transforming to grayscale")
                    img = np.array(Image.fromarray(img).convert("L"))
        return img

    def set_new_scale_factor(self, new_scale_factor):
        self.current_scale_factor = new_scale_factor

    def set_landmarks(self, fixed_landmarks, moving_landmarks):
        self.fixed_landmarks = fixed_landmarks
        self.moving_landmarks = moving_landmarks

    def align_images_2d_to_3d(self, fixed_img, moving_img, fixed_mask=None, moving_mask=None, method="pad"):
        self.fixed_pad = ((0, 0), (0, 0))
        self.moving_pad = ((0, 0), (0, 0), (0, 0))
        if not self.apply_2d_to_3d_pad:
            print("2D-to-3D mode: skipping alignment (moving is 3D volume, fixed is 2D slide)")
        else:
            print("Aligning the shape of the 2D fixed image to the 3D volume")

            if method == "align_to_volume":
                if fixed_img.shape[-1] > moving_img.shape[-1]:
                    diff = fixed_img.shape[-1] - moving_img.shape[-1]
                    fixed_img = fixed_img[:, diff // 2 : int(np.round(-diff / 2))]
                    if fixed_mask is not None:
                        fixed_mask = fixed_mask[:, diff // 2 : int(np.round(-diff / 2))]
                elif fixed_img.shape[-1] < moving_img.shape[-1]:
                    diff = moving_img.shape[-1] - fixed_img.shape[-1]
                    self.fixed_pad[1][0] = diff // 2
                    self.fixed_pad[1][1] = int(np.ceil(diff / 2))

                print(f"After width alignment: fixed shape {fixed_img.shape}, moving shape {moving_img.shape}, fixed_pad {self.fixed_pad}")

                if fixed_img.shape[-2] > moving_img.shape[-2]:
                    diff = fixed_img.shape[-2] - moving_img.shape[-2]
                    fixed_img = fixed_img[diff // 2 : int(np.round(-diff / 2)), :]
                    if fixed_mask is not None:
                        fixed_mask = fixed_mask[diff // 2 : int(np.round(-diff / 2)), :]
                elif fixed_img.shape[-2] < moving_img.shape[-2]:
                    diff = moving_img.shape[-2] - fixed_img.shape[-2]
                    self.fixed_pad[0][0] = diff // 2
                    self.fixed_pad[0][1] = int(np.ceil(diff / 2))

                print(f"After height alignment: fixed shape {fixed_img.shape}, moving shape {moving_img.shape}, fixed_pad {self.fixed_pad}")

                if self.fixed_pad != ((0, 0), (0, 0)):
                    fixed_img = np.pad(
                        fixed_img,
                        self.fixed_pad,
                        mode="constant",
                        constant_values=self.padding if isinstance(self.padding, Number) else self.padding(fixed_img),
                    )
                    if fixed_mask is not None:
                        fixed_mask = np.pad(fixed_mask, self.fixed_pad, mode="constant", constant_values=0)

                print(f"After padding: fixed shape {fixed_img.shape}, moving shape {moving_img.shape}, fixed_pad {self.fixed_pad}")

            elif method == "pad":
                x_shape = max(fixed_img.shape[-1], moving_img.shape[-1])
                y_shape = max(fixed_img.shape[-2], moving_img.shape[-2])

                self.fixed_pad = (
                    ((y_shape - fixed_img.shape[-2]) // 2, int(np.ceil((y_shape - fixed_img.shape[-2]) / 2))),
                    ((x_shape - fixed_img.shape[-1]) // 2, int(np.ceil((x_shape - fixed_img.shape[-1]) / 2))),
                )

                self.moving_pad = (
                    (0, 0),
                    ((y_shape - moving_img.shape[-2]) // 2, int(np.ceil((y_shape - moving_img.shape[-2]) / 2))),
                    ((x_shape - moving_img.shape[-1]) // 2, int(np.ceil((x_shape - moving_img.shape[-1]) / 2))),
                )

                fixed_img = np.pad(
                    fixed_img,
                    self.fixed_pad,
                    mode="constant",
                    constant_values=self.padding if isinstance(self.padding, Number) else self.padding(fixed_img),
                )

                moving_img = np.pad(
                    moving_img,
                    self.moving_pad,
                    mode="constant",
                    constant_values=self.padding if isinstance(self.padding, Number) else self.padding(fixed_img),
                )

                print(
                    f"After padding for 2D-to-3D: fixed shape {fixed_img.shape}, moving shape {moving_img.shape}, moving_pad {self.moving_pad}"
                )

        return fixed_img, moving_img, self.fixed_landmarks, self.moving_landmarks, fixed_mask, moving_mask

    def align_images_with_padding(self, fixed_img, moving_img, fixed_mask=None, moving_mask=None):
        # Skip alignment for 2D-to-3D registration as dimensions are fundamentally different
        if self.is_2d_to_3d:
            return self.align_images_2d_to_3d(fixed_img, moving_img, fixed_mask, moving_mask)

        if fixed_img.shape == moving_img.shape:
            print("The fixed and the moving have already the same sizes ({}), skip align_images_with_padding.".format(fixed_img.shape))
            self.fixed_pad = ((0, 0), (0, 0), (0, 0)) if self.is_3d else ((0, 0), (0, 0))
            self.moving_pad = ((0, 0), (0, 0), (0, 0)) if self.is_3d else ((0, 0), (0, 0))
            return fixed_img, moving_img, self.fixed_landmarks, self.moving_landmarks, fixed_mask, moving_mask

        if not isinstance(fixed_img, np.ndarray):
            fixed_img = np.array(fixed_img)
            moving_img = np.array(moving_img)

        # Get the dimensions of the input images
        rows1, cols1 = fixed_img.shape[:2]
        rows2, cols2 = moving_img.shape[:2]

        # Determine the maximum dimensions
        max_rows = max(rows1, rows2)
        max_cols = max(cols1, cols2)

        # Calculate the padding sizes for each dimension
        row_pad1 = max_rows - rows1
        col_pad1 = max_cols - cols1
        row_pad2 = max_rows - rows2
        col_pad2 = max_cols - cols2

        if self.is_3d:
            z1 = fixed_img.shape[2]
            z2 = moving_img.shape[2]
            max_z = max(z1, z2)
            z_pad1 = max_z - z1
            z_pad2 = max_z - z2

        if self.multiple is not None:
            row_pad_multiple = (self.multiple - max_rows % self.multiple) % self.multiple
            col_pad_multiple = (self.multiple - max_cols % self.multiple) % self.multiple
            row_pad1 += row_pad_multiple
            row_pad2 += row_pad_multiple
            col_pad1 += col_pad_multiple
            col_pad2 += col_pad_multiple
            if self.is_3d:
                z_pad_multiple = (self.multiple - max_z % self.multiple) % self.multiple
                z_pad1 += z_pad_multiple
                z_pad2 += z_pad_multiple

        if self.center_padding:
            self.fixed_pad = (
                (row_pad1 // 2, row_pad1 - row_pad1 // 2),
                (col_pad1 // 2, col_pad1 - col_pad1 // 2),
            )  # (top, bottom)  # (left, right)
            self.moving_pad = (
                (row_pad2 // 2, row_pad2 - row_pad2 // 2),
                (col_pad2 // 2, col_pad2 - col_pad2 // 2),
            )  # (top, bottom)  # (left, right)
            if self.is_3d:
                self.fixed_pad += ((z_pad1 // 2, z_pad1 - z_pad1 // 2),)
                self.moving_pad += ((z_pad2 // 2, z_pad2 - z_pad2 // 2),)
        else:
            self.fixed_pad = ((0, row_pad1), (0, col_pad1))
            self.moving_pad = ((0, row_pad2), (0, col_pad2))
            if self.is_3d:
                self.fixed_pad += ((0, z_pad1),)
                self.moving_pad += ((0, z_pad2),)

        fixed_img = np.pad(
            fixed_img,
            self.fixed_pad,
            mode="constant",
            constant_values=self.padding if isinstance(self.padding, Number) else self.padding(fixed_img),
        )
        moving_img = np.pad(
            moving_img,
            self.moving_pad,
            mode="constant",
            constant_values=self.padding if isinstance(self.padding, Number) else self.padding(moving_img),
        )

        # Apply same padding to masks if they exist
        if fixed_mask is not None:
            fixed_mask = np.pad(fixed_mask, self.fixed_pad, mode="constant", constant_values=0)
        if moving_mask is not None:
            moving_mask = np.pad(moving_mask, self.moving_pad, mode="constant", constant_values=0)

        assert fixed_img.shape == moving_img.shape, "Shapes problem: not equal"

        if self.fixed_landmarks is not None and self.moving_landmarks is not None:
            fixed_landmarks, moving_landmarks = self.fixed_landmarks.copy(), self.moving_landmarks.copy()
            fixed_landmarks = self.adapt_landmarks_with_padding(fixed_landmarks, self.fixed_pad)
            moving_landmarks = self.adapt_landmarks_with_padding(moving_landmarks, self.moving_pad)
        else:
            # None has no copy attribute
            fixed_landmarks, moving_landmarks = self.fixed_landmarks, self.moving_landmarks

        return fixed_img, moving_img, fixed_landmarks, moving_landmarks, fixed_mask, moving_mask

    def adapt_landmarks_with_padding(self, landmarks, padding):
        landmarks["height"] += padding[0][0]
        landmarks["width"] += padding[1][0]
        if "z" in landmarks.columns and self.is_3d:
            landmarks["z"] += padding[2][0]
        return landmarks

    def adapt_landmarks_with_scale_factor(self, landmarks):
        landmarks["height"] *= self.current_scale_factor
        landmarks["width"] *= self.current_scale_factor
        if "z" in landmarks.columns and self.is_3d:
            landmarks["z"] *= self.current_scale_factor
        return landmarks

    def histogram_matching(self, fixed_img, moving_img):
        if self.histogram_matching_reference == "fixed":
            moving_img = match_histograms(moving_img, fixed_img, channel_axis=None)
        elif self.histogram_matching_reference == "moving":
            fixed_img = match_histograms(fixed_img, moving_img, channel_axis=None)
        else:
            raise NotImplementedError
        return fixed_img, moving_img

    @staticmethod
    def get_tensor(img, is_3d=False):
        # Normalizing input to [0,1]
        if isinstance(img, torch.Tensor):
            return (img - img.min()) / (img.max() - img.min())
        # In place on one float32 copy: the expression form makes a float64 temporary per operation
        # for an integer image, several times the size of the volume.
        img = np.array(img, dtype=np.float32)
        minimum, maximum = img.min(), img.max()
        img -= minimum
        img /= maximum - minimum
        tensor_img = torch.from_numpy(img)

        # Handle 2D grayscale images
        if len(img.shape) == 2:
            return tensor_img.unsqueeze(0)  # (H, W) -> (1, H, W)

        # Handle 3D volumes (grayscale)
        elif len(img.shape) == 3 and is_3d:
            return tensor_img.unsqueeze(0)  # (D, H, W) -> (1, D, H, W)

        # Handle 2D RGB images (H, W, C) -> (C, H, W)
        elif len(img.shape) == 3 and not is_3d:
            # Check if last dimension is channels (RGB: 3 or RGBA: 4)
            if img.shape[2] in [3, 4]:
                return tensor_img.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
            else:
                # Assume it's already in (C, H, W) format
                return tensor_img
        # Handle 3D volumes with channels
        elif len(img.shape) == 4 and is_3d:
            return tensor_img

        else:
            warnings.warn(f"Image has unexpected shape {img.shape}. Returning as-is.")
            return tensor_img

    def interpolate_img(self, img):
        # For 2D-to-3D: interpolate both 2D and 3D separately
        if self.is_2d_to_3d:
            # Determine if this is 2D or 3D based on tensor dimensions
            if len(img.shape) == 3:  # (C, H, W) - 2D image
                return F.interpolate(
                    img.unsqueeze(0), scale_factor=self.current_scale_factor, mode=self.interpolation_mode, align_corners=self.align_corners
                ).squeeze(0)
            elif len(img.shape) == 4:  # (C, D, H, W) - 3D volume
                return F.interpolate(
                    img.unsqueeze(0), scale_factor=self.current_scale_factor, mode="trilinear", align_corners=self.align_corners
                ).squeeze(0)

        return F.interpolate(
            img.unsqueeze(0), scale_factor=self.current_scale_factor, mode=self.interpolation_mode, align_corners=self.align_corners
        ).squeeze(0)

    def apply_random_contrast_transform(self, img):
        """Apply transformation while preserving background zeros"""
        # Create mask of non-zero pixels
        mask = img > 0

        # Apply transformation
        transformed = random.choice(self.random_contrast_transforms)(img)

        # Ensure zeros are preserved
        result = torch.where(mask, transformed, img)

        # Ensure valid range [0,1]
        result = torch.clamp(result, 0, 1)

        return result

    def _get_or_create_cache(self):
        """Get cached data for current scale factor or create new cache with LRU eviction."""
        # Safety check: if max_cache_size is 0, don't cache at all - bypass to direct loading
        if self.max_cache_size == 0:
            # Return None to signal that __getitem__ should load data directly
            return None

        # A scale factor built before one of the images was replaced is stale.
        if self.current_scale_factor in self._cache and not self._same_sources(self._cache_sources[self.current_scale_factor]):
            self._cache_order.remove(self.current_scale_factor)
            del self._cache[self.current_scale_factor]

        # Check if already cached
        if self.current_scale_factor in self._cache:
            # Update access order (move to end = most recently used)
            self._cache_order.remove(self.current_scale_factor)
            self._cache_order.append(self.current_scale_factor)
            return self._cache[self.current_scale_factor]

        # Need to create new cache
        print(f"Creating cache for scale factor {self.current_scale_factor}...")

        # Check if cache is full
        if len(self._cache) >= self.max_cache_size:
            # Remove least recently used (first in order list)
            lru_scale_factor = self._cache_order.pop(0)
            removed_cache = self._cache.pop(lru_scale_factor)

            # Free memory
            del removed_cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"  Cache full: removed scale factor {lru_scale_factor} (LRU)")

        # Create new cache entry
        self._cache[self.current_scale_factor] = [self._load_and_process_data(idx) for idx in range(len(self.fixed_img))]
        self._cache_sources[self.current_scale_factor] = [self._sources(idx) for idx in range(len(self.fixed_img))]

        # Add to access order (most recently used)
        self._cache_order.append(self.current_scale_factor)

        print(f"✓ Cache created for scale factor {self.current_scale_factor}")
        print(f"  Current cache size: {len(self._cache)}/{self.max_cache_size}")

        return self._cache[self.current_scale_factor]

    def clear_cache(self):
        """Clear all cached data and free memory."""
        print("Clearing dataset cache...")
        self._cache.clear()
        self._cache_order.clear()
        self._cache_sources.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("✓ Cache cleared")

    def __len__(self):
        return len(self.fixed_img)

    def __getitem__(self, idx=0):
        # Get or create cache for current scale factor
        cache = self._get_or_create_cache()

        # If cache is None (max_cache_size=0), load data directly without caching
        if cache is None:
            data = self._load_and_process_data(idx)
            # At full resolution these are the prepared images themselves, which must not be modified.
            if self.current_scale_factor == 1:
                data = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in data.items()}
            fixed_img = data["fixed_img"]
            moving_img = data["moving_img"]
            fixed_landmarks = data["fixed_landmarks"]
            moving_landmarks = data["moving_landmarks"]
            fixed_mask = data["fixed_mask"]
            moving_mask = data["moving_mask"]
            colored_fixed = data["colored_fixed_img"]
        else:
            # Get cached data
            cached = cache[idx]
            fixed_img = cached["fixed_img"].clone()
            moving_img = cached["moving_img"].clone()
            fixed_landmarks = cached["fixed_landmarks"]
            moving_landmarks = cached["moving_landmarks"]
            fixed_mask = cached["fixed_mask"].clone() if cached["fixed_mask"] is not None else None
            moving_mask = cached["moving_mask"].clone() if cached["moving_mask"] is not None else None
            colored_fixed = cached["colored_fixed_img"].clone() if cached["colored_fixed_img"] is not None else None

        # Apply random transforms (these should be different each epoch)
        if self.random_contrast:
            fixed_img = self.apply_random_contrast_transform(fixed_img)
            moving_img = self.apply_random_contrast_transform(moving_img)

        if self.transform is not None:
            fixed_img = self.transform(fixed_img)
            moving_img = self.transform(moving_img)

        output = {
            "fixed_img": fixed_img,
            "moving_img": moving_img,
            "fixed_pad": self.fixed_pad,
            "moving_pad": self.moving_pad,
            "current_scale_factor": self.current_scale_factor,
        }

        if fixed_mask is not None:
            output["fixed_mask"] = fixed_mask
        if moving_mask is not None:
            output["moving_mask"] = moving_mask
        if colored_fixed is not None:
            output["colored_fixed_img"] = colored_fixed

        if fixed_landmarks is not None and moving_landmarks is not None:
            landmark_columns = ["width", "height", "z"] if self.is_3d else ["width", "height"]
            fixed_landmarks = torch.tensor(fixed_landmarks[landmark_columns].values, dtype=torch.float32)
            moving_landmarks = torch.tensor(moving_landmarks[landmark_columns].values, dtype=torch.float32)
            output.update({"fixed_landmarks": fixed_landmarks, "moving_landmarks": moving_landmarks})

        return output

    def _sources(self, idx):
        """The objects image idx is prepared from.

        Some callers replace an image of the dataset after it was built, e.g. ``dataset.moving_img =
        [permuted]``, so what was prepared from the previous one has to be told apart. The objects
        themselves are kept, not their ids, so an id cannot be reused by another array.
        """
        return (
            self.fixed_img[idx],
            self.moving_img[idx],
            self.fixed_mask[idx] if self.fixed_mask is not None else None,
            self.moving_mask[idx] if self.moving_mask is not None else None,
            self.colored_fixed_img[idx],
            self.fixed_landmarks,
            self.moving_landmarks,
        )

    def _same_sources(self, sources_per_idx):
        """Whether every image was built from the objects the dataset holds now."""
        if len(sources_per_idx) != len(self.fixed_img):
            return False
        return all(all(old is new for old, new in zip(sources, self._sources(idx))) for idx, sources in enumerate(sources_per_idx))

    def _prepare(self, idx):
        """Pad and normalize image idx at full resolution.

        Every scale factor is a downsampling of this, so it is done once and kept, instead of on
        every change of scale factor: on a large 3D pair, the padding and the normalization take
        far longer than the downsampling and need several copies of the padded volume. Images read
        from paths are not kept, the dataset may hold many of them.

        Returns:
            dict: The full resolution tensors, the padded landmarks and the paddings.
        """
        sources = self._sources(idx)
        prepared = self._prepared.get(idx)
        if prepared is not None and self._same_sources_for(prepared["sources"], sources):
            return prepared

        if self.path_mode:
            fixed_img = np.array(Image.open(self.fixed_img[idx]))
            moving_img = np.array(Image.open(self.moving_img[idx]))
            fixed_mask = np.array(Image.open(self.fixed_mask[idx])) if self.fixed_mask is not None else None
            moving_mask = np.array(Image.open(self.moving_mask[idx])) if self.moving_mask is not None else None
            colored_fixed = np.array(Image.open(self.colored_fixed_img[idx])) if self.colored_fixed_img[idx] is not None else None
        else:
            fixed_img = self.fixed_img[idx]
            moving_img = self.moving_img[idx]
            fixed_mask = self.fixed_mask[idx] if self.fixed_mask is not None else None
            moving_mask = self.moving_mask[idx] if self.moving_mask is not None else None
            colored_fixed = self.colored_fixed_img[idx] if self.colored_fixed_img[idx] is not None else None

        if not self.is_2d_to_3d:
            fixed_img = self.verify_img_grayscale(fixed_img)
            moving_img = self.verify_img_grayscale(moving_img)
            if fixed_mask is not None:
                fixed_mask = self.verify_img_grayscale(fixed_mask)
            if moving_mask is not None:
                moving_mask = self.verify_img_grayscale(moving_mask)

        fixed_img, moving_img, fixed_landmarks, moving_landmarks, fixed_mask, moving_mask = self.align_images_with_padding(
            fixed_img, moving_img, fixed_mask, moving_mask
        )

        # Handle colored fixed image if provided (for 2D-to-3D)
        colored_fixed_tensor = None
        if colored_fixed is not None:
            # For 2D-to-3D mode, fixed_pad has 3 tuples but we need 2 for the 2D image
            if self.is_2d_to_3d:
                base_padding = self.fixed_pad[:2]
            else:
                base_padding = self.fixed_pad

            # Apply same padding to colored image
            if len(colored_fixed.shape) == 3:
                # RGB/RGBA image: (H, W, C) - add (0, 0) padding for channel dimension
                colored_padding = base_padding + ((0, 0),)
            else:
                # Grayscale with explicit channel: use base_padding as-is
                colored_padding = base_padding

            colored_fixed_padded = np.pad(
                colored_fixed,
                colored_padding,
                mode="constant",
                constant_values=self.padding if isinstance(self.padding, Number) else self.padding(colored_fixed),
            )
            # Convert to tensor (keep RGB channels)
            colored_fixed_tensor = self.get_tensor(colored_fixed_padded, is_3d=False)

        if self.histogram_matching_reference is not None and not self.is_2d_to_3d:
            fixed_img, moving_img = self.histogram_matching(fixed_img, moving_img)

        # Convert to tensors
        fixed_img = self.get_tensor(fixed_img, is_3d=self.is_3d)
        moving_img = self.get_tensor(moving_img, is_3d=self.is_3d or self.is_2d_to_3d)

        if fixed_mask is not None:
            fixed_mask = self.get_tensor(fixed_mask, is_3d=self.is_3d)
        if moving_mask is not None:
            moving_mask = self.get_tensor(moving_mask, is_3d=self.is_3d or self.is_2d_to_3d)

        prepared = {
            "sources": sources,
            "fixed_img": fixed_img,
            "moving_img": moving_img,
            "fixed_landmarks": fixed_landmarks,
            "moving_landmarks": moving_landmarks,
            "fixed_mask": fixed_mask,
            "moving_mask": moving_mask,
            "colored_fixed_img": colored_fixed_tensor,
            "fixed_pad": self.fixed_pad,
            "moving_pad": self.moving_pad,
        }
        self._geometry[idx] = {
            "sources": sources,
            "final_shape": fixed_img.shape,
            "fixed_pad": self.fixed_pad,
            "moving_pad": self.moving_pad,
        }
        if not self.path_mode:
            self._prepared[idx] = prepared
        return prepared

    @staticmethod
    def _same_sources_for(old_sources, new_sources):
        return all(old is new for old, new in zip(old_sources, new_sources))

    def release_full_resolution(self):
        """Drop the full resolution images, which are prepared again if a sample is asked for."""
        self._prepared.clear()

    def get_padding_info(self, idx=0):
        """Shapes and paddings of image idx, without preparing it again when it was already.

        Returns:
            dict: fixed_input_shape, moving_input_shape, final_shape, fixed_pad and moving_pad.
        """
        geometry = self._geometry.get(idx)
        if geometry is None or not self._same_sources_for(geometry["sources"], self._sources(idx)):
            self._prepare(idx)
            geometry = self._geometry[idx]
        return {
            "fixed_input_shape": self.fixed_img[idx].shape,
            "moving_input_shape": self.moving_img[idx].shape,
            "final_shape": geometry["final_shape"],
            "fixed_pad": geometry["fixed_pad"],
            "moving_pad": geometry["moving_pad"],
        }

    def _load_and_process_data(self, idx):
        """Image idx at the current scale factor, downsampled from its full resolution preparation."""
        prepared = self._prepare(idx)
        # The paddings of the last image built, as when every image was padded at each build.
        self.fixed_pad, self.moving_pad = prepared["fixed_pad"], prepared["moving_pad"]

        fixed_img, moving_img = prepared["fixed_img"], prepared["moving_img"]
        fixed_mask, moving_mask = prepared["fixed_mask"], prepared["moving_mask"]
        colored_fixed_tensor = prepared["colored_fixed_img"]
        fixed_landmarks, moving_landmarks = prepared["fixed_landmarks"], prepared["moving_landmarks"]

        # Apply scale factor interpolation
        if self.current_scale_factor != 1:
            if colored_fixed_tensor is not None:
                colored_fixed_tensor = self.interpolate_img(colored_fixed_tensor)

            fixed_img = self.interpolate_img(fixed_img)
            moving_img = self.interpolate_img(moving_img)

            if fixed_mask is not None:
                fixed_mask = self.interpolate_img(fixed_mask)
            if moving_mask is not None:
                moving_mask = self.interpolate_img(moving_mask)

            if fixed_landmarks is not None and moving_landmarks is not None:
                fixed_landmarks = fixed_landmarks.copy()
                moving_landmarks = moving_landmarks.copy()
                fixed_landmarks = self.adapt_landmarks_with_scale_factor(fixed_landmarks)
                moving_landmarks = self.adapt_landmarks_with_scale_factor(moving_landmarks)

        return {
            "fixed_img": fixed_img,
            "moving_img": moving_img,
            "fixed_landmarks": fixed_landmarks,
            "moving_landmarks": moving_landmarks,
            "fixed_mask": fixed_mask,
            "moving_mask": moving_mask,
            "colored_fixed_img": colored_fixed_tensor,
        }
