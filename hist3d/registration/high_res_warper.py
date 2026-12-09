import numbers
import os
import time

import cv2
import filelock
import matplotlib.pyplot as plt
import numpy as np
import pyvips
import torch
import torch.nn.functional as F


class HighResolutionWarper:
    def __init__(
        self,
        image_path,
        affine_matrix,
        displacement_field,
        bounding_box=None,
        initial_rotation=None,
        df_blurring_sigma=None,
        padding_value=0,
        interpolation_mode="bilinear",
        align_corners=True,
        affine_mode="matrix",
        padding=((0, 0), (0, 0)),
        training_img_shape=None,
        annotation=None,
        annotation_warp_mode="accurate",
        compression="jpeg",
        save_from_pyramid_level=0,
        debug=False,
    ):
        """
        High resolution warper class to warp images with affine matrix or displacement field. PyVips support only 2D images. So it is mainly
        designed for warping H&E images.

        Args:
            image_path (str): Path to the image to be warped or pyvips image.
            affine_matrix (torch.tensor): Affine matrix from pytorch (1 x 2 x 3). Defaults to None.
            displacement_field (torch.tensor): Displacement field from pytorch (1 x height x width x 2). Defaults to None.
            bounding_box (dict, optional): Bounding used to crop the image during registration.
                Must be expressed in the processing image coordinates (i.e. selected load pyramid level). Defaults to None.
            initial_rotation (float, optional): Initial rotation of the image, can be either pi/2 or -pi/2. Defaults to None.
            df_blurring_sigma (float, optional): Sigma of the Gaussian blurring to apply to the displacement field. Defaults to None.
            padding_value (int, optional): Padding value. Defaults to 0.
            interpolation_mode (str, optional): Interpolation mode to use. Can be "bilinear", "nearest", "bicubic". Defaults to "bilinear".
            align_corners (bool, optional): Align corners argument of pytorch (interpolation, grid sample). Defaults to True.
            affine_mode (str, optional): Affine mode to use. Can be "matrix" or "df". Defaults to "df".
            padding (tuple, optional): Padding to apply to the image.
                Must be expressed in the processing training_img_shape coordinates.
                Defaults to ((0, 0), (0, 0)).
            training_img_shape (tuple, optional): Shape of the image used for training. Used to adapt the padding. Defaults to None.
            annotation_warp_mode (str, optional): Annotation deformable warp mode.
                "accurate" uses denser source-point sampling for better geometric fidelity,
                "fast" uses lighter sampling for speed. Defaults to "accurate".
            save_from_pyramid_level (int, optional): Pyramid level from which to save the output image.
                Used to load/process the input slide level directly. Defaults to 0.
            debug (bool, optional): Defaults to False.
        """
        self.debug = debug

        self.compression = compression
        self.save_from_pyramid_level = int(save_from_pyramid_level)
        if self.save_from_pyramid_level < 0:
            raise ValueError("save_from_pyramid_level must be >= 0")

        self._source_base_mpp = self._extract_base_mpp_from_path(image_path) if isinstance(image_path, str) else None

        self._processing_downsample_factor = 1.0 / float(2**self.save_from_pyramid_level)

        if isinstance(image_path, str):
            self.image = self._load_image_with_level(image_path, self.save_from_pyramid_level)
        else:
            self.image = image_path

        # Recompute in case _load_image_with_level fell back to another level.
        self._processing_downsample_factor = 1.0 / float(2**self.save_from_pyramid_level)

        self._effective_saved_mpp = None
        if self._source_base_mpp is not None:
            self._effective_saved_mpp = float(self._source_base_mpp) * float(2**self.save_from_pyramid_level)
            mpp_branch = "source_base_mpp * 2**save_from_pyramid_level (image_path was a str)"
        else:
            mpp_from_loaded = self._extract_mpp_from_vips_image(self.image)
            if mpp_from_loaded is not None:
                self._effective_saved_mpp = float(mpp_from_loaded)
            mpp_branch = "extract_from_loaded_image (source_base_mpp was None -> image_path not a str, or base extraction failed)"

        if self.debug:
            # [mpp-debug] Trace how the saved resolution is derived. Printed unconditionally (not gated on
            # self.debug) so mpp/resolution issues can be diagnosed directly from a normal pipeline run.
            print("[mpp-debug] HighResolutionWarper resolution derivation:")
            print(
                "    image_path is str: {} ({})".format(
                    isinstance(image_path, str), image_path if isinstance(image_path, str) else type(image_path)
                )
            )
            print("    save_from_pyramid_level = {}".format(self.save_from_pyramid_level))
            print("    source_base_mpp = {}".format(self._source_base_mpp))
            print("    branch = {}".format(mpp_branch))
            print("    effective_saved_mpp = {} um/px".format(self._effective_saved_mpp))
            print("    loaded image resolution fields: {}".format(self._resolution_fields_str(self.image)))

        self.affine_matrix = affine_matrix
        self.displacement_field = displacement_field
        if isinstance(self.displacement_field, str):
            state_dict = torch.load(self.displacement_field)["state_dict"]
            self.displacement_field = state_dict["deformation_field"]

        self.bounding_box = bounding_box
        self.initial_rotation = initial_rotation
        self.df_blurring_sigma = df_blurring_sigma

        self.affine_mode = affine_mode
        self.padding_value = padding_value
        self.interpolation_mode = interpolation_mode
        self.align_corners = align_corners

        self.padding = padding
        self.training_img_shape = training_img_shape

        self.annotation = annotation
        self.annotation_warp_mode = str(annotation_warp_mode).lower()
        if self.annotation_warp_mode not in ["accurate", "fast"]:
            raise ValueError("annotation_warp_mode must be either 'accurate' or 'fast', got {}.".format(self.annotation_warp_mode))
        self._annotation_scaled_for_pyramid_level = 0
        if self.annotation is not None:
            if self.save_from_pyramid_level > 0 and hasattr(self.annotation, "scale"):
                self.annotation.scale(self._processing_downsample_factor, debug=self.debug)
                self._annotation_scaled_for_pyramid_level = self.save_from_pyramid_level
                if self.debug and hasattr(self.annotation, "debug_full_mask"):
                    self.annotation.debug_full_mask(
                        title="After annotation scaling for processing level {}".format(self.save_from_pyramid_level)
                    )
            self.annotation.slide_dim_level_0 = (self.image.width, self.image.height)

        self.warped_path = None

    @staticmethod
    def _safe_float(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _resolution_fields_str(self, image):
        """Return a compact, human-readable dump of all resolution-related metadata of a pyvips image.

        Used for [mpp-debug] tracing. Note pyvips normalizes ``xres``/``yres`` to pixels / mm on load
        regardless of the on-disk TIFF ResolutionUnit, but it still exposes the ``resolution-unit`` field,
        so logging both lets us detect an inch<->cm tag mismatch (the classic x2.54 error).
        """
        if image is None:
            return "None"
        try:
            fields = set(image.get_fields())
        except Exception:
            fields = set()
        parts = []
        for key in ["xres", "yres", "resolution-unit", "openslide.mpp-x", "mpp-x", "aperio.MPP"]:
            if key in fields:
                try:
                    parts.append("{}={}".format(key, image.get(key)))
                except Exception:
                    parts.append("{}=<err>".format(key))
        if "xres" in fields:
            xres = self._safe_float(image.get("xres"))
            if xres is not None and xres > 0:
                parts.append("mpp_from_xres={:.6f}".format(1000.0 / xres))
        return ", ".join(parts) if parts else "<no resolution fields>"

    def _debug_check_saved_resolution(self, path, context=""):
        """Reopen a saved TIFF and compare the resolution a reader would compute to the expected mpp.

        Prints a loud [mpp-debug] warning when they diverge, and flags the inch<->cm (x2.54) signature.
        Safe to call on an already-existing file (e.g. when the save is skipped) so a plain pipeline
        rerun surfaces the problem without having to delete the file first.
        """
        try:
            reopened = pyvips.Image.new_from_file(path)
        except Exception as e:
            print("[mpp-debug] Could not reopen {} to check resolution: {}".format(path, e))
            return
        print("[mpp-debug] {}: {}".format(context, self._resolution_fields_str(reopened)))
        stored_mpp = self._extract_mpp_from_vips_image(reopened)
        print("[mpp-debug]   stored mpp (as a reader would compute) = {} um/px".format(stored_mpp))
        print("[mpp-debug]   expected effective_saved_mpp           = {} um/px".format(self._effective_saved_mpp))
        if stored_mpp is not None and self._effective_saved_mpp is not None and self._effective_saved_mpp > 0:
            ratio = stored_mpp / self._effective_saved_mpp
            if abs(ratio - 1.0) > 0.01:
                print("[mpp-debug]   !!! RESOLUTION MISMATCH: stored/expected ratio = {:.4f} !!!".format(ratio))
                if abs(ratio - 2.54) < 0.05 or abs(ratio - 1.0 / 2.54) < 0.01:
                    print("[mpp-debug]   ratio ~ 2.54 (or 1/2.54): this is an inch<->cm TIFF ResolutionUnit mismatch.")
            else:
                print("[mpp-debug]   OK: stored resolution matches expected (ratio = {:.4f}).".format(ratio))

    def _extract_mpp_from_vips_image(self, image):
        if image is None:
            return None

        try:
            fields = set(image.get_fields())
        except Exception:
            fields = set()

        # Priority: explicit OpenSlide-like metadata in um / pixel.
        for key in ["openslide.mpp-x", "mpp-x", "aperio.MPP"]:
            if key in fields:
                value = self._safe_float(image.get(key))
                if value is not None and value > 0:
                    return value

        # Generic fallback: xres in pixels / mm.
        if "xres" in fields:
            xres = self._safe_float(image.get("xres"))
            if xres is not None and xres > 0:
                return 1000.0 / xres

        return None

    def _extract_base_mpp_from_path(self, image_path):
        if not isinstance(image_path, str):
            return None

        try:
            image_level_0 = pyvips.Image.new_from_file(image_path, access="sequential")
            return self._extract_mpp_from_vips_image(image_level_0)
        except Exception:
            return None

    def _load_image_with_level(self, image_path, level):
        if level <= 0:
            return pyvips.Image.new_from_file(image_path, access="sequential")

        try:
            print("Trying to load the image with level {} using pyvips.".format(level))
            return pyvips.Image.new_from_file(image_path, access="sequential", level=level)
        except Exception as level_error:
            try:
                return pyvips.Image.new_from_file(image_path, access="sequential", page=level)
            except Exception as page_error:
                print(
                    "Warning: Could not open level {} (level error: {}). "
                    "Could not open as page {} either (page error: {}). Falling back to level 0.".format(
                        level,
                        level_error,
                        level,
                        page_error,
                    )
                )
                self.save_from_pyramid_level = 0
                return pyvips.Image.new_from_file(image_path, access="sequential")

    def run(self, output_path=None, warped_pytorch_img=None):
        """Run the high  resolution warpping pipeline.

        Args:
            output_path (str, optional): Path to a folder where the warped_pyvips.tiff will be save. Defaults to None.
            warped_pytorch_img (torch.tensor, optional): Warped pytorch image (1 x 3 x height x width) to compare. Defaults to None.
        """
        print("Start warping image.")
        self.preprocessing()

        warped_image = None
        if self.affine_matrix is not None and self.affine_mode == "matrix":
            warped_image = self.warp_image_affine_matrix()
            self.warp_annotation_affine_matrix()

        self.warp_displacement_field(img=warped_image)
        self.warp_annotation_displacement_field()

        if output_path is not None:
            self.save_warped_image(output_path)

        if warped_pytorch_img is not None:
            self.analyze_differences(warped_pytorch_img, pyvips_image_path=self.warped_path)

    def compute_padding_value(self):
        if isinstance(self.padding_value, numbers.Number):
            return
        elif self.padding_value == "mean":
            self.padding_value = int(self.image.avg())
        elif self.padding_value == "median":
            self.padding_value = int(np.median(self.image.bandmean().numpy()))
        else:
            raise NotImplementedError

    def crop_pyvips_with_bounding_box(self):
        if self.bounding_box is None:
            return
        print("Cropping the image with the bounding box: {}.".format(self.bounding_box))

        # Calculate width and height from the bounding box
        width = int(self.bounding_box["x_max"] - self.bounding_box["x_min"])
        height = int(self.bounding_box["y_max"] - self.bounding_box["y_min"])

        # Crop the image: crop(left, top, width, height)
        self.image = self.image.crop(
            int(self.bounding_box["x_min"]), int(self.bounding_box["y_min"]), width, height  # left  # top  # width  # height
        )

        if self.annotation is not None:
            self.annotation.crop(self.bounding_box)
            if self.debug:
                self.annotation.debug_full_mask(title="Change origin after cropping")

    def rotation(self):
        if self.initial_rotation is None:
            return
        if self.initial_rotation not in [np.pi / 2, -np.pi / 2]:
            raise NotImplementedError("Rotation not implemented for angle {}.".format(self.initial_rotation))

        if self.initial_rotation < 0:
            initial_rotation = "d90"
        else:
            initial_rotation = "d270"
        print("Rotating the image with the initial rotation: {} degrees.".format(initial_rotation))
        self.image = self.image.rot(initial_rotation)

        if self.annotation is not None:
            self.annotation.rotate_90(clockwise=self.initial_rotation < 0)
            if self.debug:
                self.annotation.debug_full_mask(title="After rotation = {}".format(self.initial_rotation))

    def preprocess_odd_padding(self, scale_factor, index=0):
        """If only one pixel of padding difference between the two sides, we need to adapt the padding to almost the same in both sides
        even after scaling. To keep the center of the image ~ constant for pyvips. Without this we can have big differences in padding when
        the scaling factor is big.

        Args:
            scale_factor (float): Scaling factor to adapt the padding.
            index (int, optional): Index of the padding tuple. Defaults to 0.

        Returns:
            tuple: preprocessed padding.
        """
        if np.abs(self.padding[index][0] - self.padding[index][1]) == 1:
            overall_padding = self.padding[index][0] + self.padding[index][1]
            padding_each_side = int(np.round(overall_padding * scale_factor))
            if padding_each_side % 2 == 0:
                padding = (padding_each_side // 2, padding_each_side // 2)
            else:
                if self.padding[index][0] - self.padding[index][1] > 0:
                    padding = (padding_each_side // 2, padding_each_side // 2 + 1)
                else:
                    padding = (padding_each_side // 2 + 1, padding_each_side // 2)
        else:
            padding = tuple(np.round(np.array(self.padding[index]) * scale_factor).astype(int))
        return padding

    def preprocessing(self):
        """Preprocess the pyvips image before warping. This includes cropping, rotation, and padding."""
        print("Preprocessing")
        self.crop_pyvips_with_bounding_box()

        self.rotation()

        self.compute_padding_value()
        print("Padding value: {}".format(self.padding_value))

        if self.training_img_shape is not None:
            scale_factor_array = np.array([self.image.height, self.image.width]) / np.array(self.training_img_shape)
            scale_factor_diff = np.abs(scale_factor_array[0] - scale_factor_array[1])
            print("Difference between scale factors of height and width of the image: {}".format(scale_factor_diff))
            scale_factor = np.mean(scale_factor_array)
            self.adapted_padding = (
                self.preprocess_odd_padding(scale_factor, index=0),
                self.preprocess_odd_padding(scale_factor, index=1),
            )
            print("Padding after scaling: {}".format(self.padding))
        else:
            self.adapted_padding = self.padding

        # Calculate the new dimensions
        new_width = self.image.width + self.adapted_padding[1][0] + self.adapted_padding[1][1]  # + left + right
        new_height = self.image.height + self.adapted_padding[0][0] + self.adapted_padding[0][1]  # + top + bottom

        if self.annotation is not None:
            self.annotation.pad(self.adapted_padding)
            if self.debug:
                self.annotation.debug_full_mask(title="After padding")

        if self.debug:
            print(f"Original image dimensions: {self.image.width} x {self.image.height}")
            print(
                f"Padding: top={self.adapted_padding[0][0]}, bottom={self.adapted_padding[0][1]}, left={self.adapted_padding[1][0]}, right={self.adapted_padding[1][1]}"
            )
            print(
                f"Original padding: top={self.padding[0][0]}, bottom={self.padding[0][1]}, left={self.padding[1][0]}, right={self.padding[1][1]}"
            )

        # Embed the image with the specified padding
        self.image = self.image.embed(
            self.adapted_padding[1][0],
            self.adapted_padding[0][0],
            new_width,
            new_height,
            extend="background",
            background=self.padding_value,
        )
        print("New image dimensions: {} x {}".format(self.image.height, self.image.width))

    def pytorch_to_pyvips_affine_matrix(self, with_input_translation=True):
        """Convert a PyTorch affine matrix to a pyvips affine matrix.
        Inspired from https://github.com/MWod/DeeperHistReg/blob/main/deeperhistreg/dhr_utils/warping.py

        Args:
            shape (tuple): The shape of the image (height, width)
            align_corners (bool, optional): _description_. Defaults to False.
            with_input_translation (bool, optional): _description_. Defaults to True.

        Returns:
            pyvips.image: Warped affine pyvips image
        """
        if isinstance(self.affine_matrix, torch.Tensor):
            theta = self.affine_matrix[0].detach().cpu().numpy()
        else:
            theta = self.affine_matrix

        h, w = self.image.height, self.image.width

        theta = np.vstack([theta, [0, 0, 1]])
        theta_inv = np.linalg.inv(theta)

        pyvips_affine = np.zeros((2, 3))

        if self.align_corners:
            h_factor = h - 1
            w_factor = w - 1
        else:
            h_factor = h
            w_factor = w

        pyvips_affine[0, 2] = (theta_inv[0, 2] - theta_inv[0, 0] - theta_inv[0, 1] + 1) * w_factor / 2
        pyvips_affine[0, 1] = theta_inv[0, 1] * w_factor / h_factor
        pyvips_affine[0, 0] = theta_inv[0, 0]

        pyvips_affine[1, 2] = (theta_inv[1, 2] - theta_inv[1, 0] - theta_inv[1, 1] + 1) * h_factor / 2
        pyvips_affine[1, 1] = theta_inv[1, 1]
        pyvips_affine[1, 0] = theta_inv[1, 0] * h_factor / w_factor

        def odxy_to_idxy(affine_mat, odx, ody):
            # Solve the system of equations:
            # idx = a * odx + b * ody
            # idy = c * odx + d * ody

            # Using matrix inverse to solve
            A = np.array(affine_mat[:2, :2])
            b = np.array([odx, ody])
            idx, idy = np.linalg.solve(A, b)

            return idx, idy

        if with_input_translation:
            pyvips_affine[0, 2], pyvips_affine[1, 2] = odxy_to_idxy(pyvips_affine, pyvips_affine[0, 2], pyvips_affine[1, 2])

        return pyvips_affine

    def pytorch_to_opencv_affine_matrix(self):
        """Convert a PyTorch affine matrix to an OpenCV-compatible affine matrix
        by directly computing the inverse transformation needed for masks.

        Returns:
            np.ndarray: A 2x3 affine transformation matrix for OpenCV
        """
        # Get the PyTorch affine matrix and image dimensions
        if isinstance(self.affine_matrix, torch.Tensor):
            theta = self.affine_matrix[0].detach().cpu().numpy()
        else:
            theta = self.affine_matrix
        h, w = self.image.height, self.image.width

        # We need to convert this PyTorch affine matrix (which transforms from input to output)
        # to an OpenCV matrix that transforms from output to input (the inverse)

        # First, create a full 3x3 matrix with homogeneous coordinates
        theta_3x3 = np.vstack([theta, [0, 0, 1]])

        # Compute the inverse transformation
        try:
            theta_inv = np.linalg.inv(theta_3x3)
        except np.linalg.LinAlgError:
            print("Warning: Matrix not invertible, using pseudo-inverse")
            theta_inv = np.linalg.pinv(theta_3x3)

        # Now we need to scale from normalized coordinates to pixel coordinates
        if self.align_corners:
            scale_h = (h - 1) / 2
            scale_w = (w - 1) / 2
        else:
            scale_h = h / 2
            scale_w = w / 2

        # Scale matrix for converting from normalized to pixel coordinates
        A = np.array([[scale_w, 0, scale_w], [0, scale_h, scale_h], [0, 0, 1]])

        # Scale matrix for converting from pixel to normalized coordinates
        B = np.array([[1 / scale_w, 0, -1], [0, 1 / scale_h, -1], [0, 0, 1]])

        # Complete transformation: pixel -> norm -> transform -> norm -> pixel
        # A * theta_inv * B
        complete_transform = A @ theta_inv @ B

        # Extract the 2x3 affine matrix for OpenCV
        opencv_affine = complete_transform[:2, :]

        if self.debug:
            print("PyTorch matrix:\n", theta)
            print("Inverse matrix (3x3):\n", theta_inv)
            print("Final OpenCV matrix:\n", opencv_affine)

            # Test the transformation with some points
            test_points = np.array([[w // 4, h // 4], [w // 2, h // 2], [3 * w // 4, 3 * h // 4]], dtype=np.float32).reshape(-1, 1, 2)
            transformed_points = cv2.transform(test_points, opencv_affine)
            print("Test points:", test_points.reshape(-1, 2))
            print("Transformed points:", transformed_points.reshape(-1, 2))

        return opencv_affine

    def warp_image_affine_matrix(self):
        print("Warping image with affine matrix.")
        pyvips_affine = self.pytorch_to_pyvips_affine_matrix()

        warped_pyvips_affine = self.image.affine(
            list(pyvips_affine[:2, :2].flatten()),
            idx=pyvips_affine[0, 2],
            idy=pyvips_affine[1, 2],
            interpolate=pyvips.Interpolate.new("bilinear"),  # TODO: Make sense for affine bicucbic ??
            oarea=[0, 0, self.image.width, self.image.height],
            odx=0,
            ody=0,
            extend="background",
            background=self.padding_value,
        )

        return warped_pyvips_affine

    def warp_annotation_affine_matrix(self):
        if self.annotation is not None:
            # Use the OpenCV-compatible affine matrix for annotations
            opencv_affine = self.pytorch_to_opencv_affine_matrix()
            self.annotation.apply_affine_transformation(opencv_affine)
            if self.debug:
                self.annotation.debug_full_mask(title="After affine matrix warping")

    def pytorch_to_pyvips_df(self):
        """Convert PyTorch displacement field to a PyVips source coordinate map directly.

        Returns:
            tuple: (source_map_vips, source_x_lr, source_y_lr) where source_x_lr and
                   source_y_lr are numpy arrays of shape (height, width) in low-res pixel units.
        """
        print("Converting PyTorch displacement field to PyVips format (direct method)")

        # Step 1: Generate a coordinate grid at the desired resolution (low-res version)
        if self.image.height < 5000 and self.image.width < 5000:
            # For smaller images, we can use the full resolution
            height = self.image.height
            width = self.image.width
        else:
            # For huge images, use an intermediate resolution
            height = 5000
            width = int(5000 * self.image.width / self.image.height)

        grid_size = (1, 1, height, width)

        if self.affine_matrix is not None and self.displacement_field is not None and self.affine_mode == "df":
            affine_grid = F.affine_grid(self.affine_matrix, grid_size, align_corners=self.align_corners)

            # Resize displacement field to match grid size
            if self.displacement_field.shape[1:3] != (height, width):
                df_resized = F.interpolate(
                    self.displacement_field.permute(0, 3, 1, 2),
                    size=(height, width),
                    mode=self.interpolation_mode,
                    align_corners=self.align_corners,
                ).permute(0, 2, 3, 1)
            else:
                df_resized = self.displacement_field

            # Combined transformation
            sampling_grid = affine_grid + df_resized

        elif self.affine_matrix is not None and self.affine_mode == "df":
            # Apply only affine
            grid_size = (1, 1, height, width)
            sampling_grid = F.affine_grid(self.affine_matrix, grid_size, align_corners=self.align_corners)

        elif self.displacement_field is not None:
            # Apply only deformable
            if self.displacement_field.shape[1:3] != (height, width):
                df_resized = F.interpolate(
                    self.displacement_field.permute(0, 3, 1, 2),
                    size=(height, width),
                    mode=self.interpolation_mode,
                    align_corners=self.align_corners,
                ).permute(0, 2, 3, 1)
            else:
                df_resized = self.displacement_field
            # Use normalized identity grid (NOT pixel-space grid)
            identity_norm = F.affine_grid(
                torch.eye(2, 3, dtype=torch.float32).unsqueeze(0).to(df_resized.device),
                grid_size,
                align_corners=self.align_corners,
            )
            sampling_grid = identity_norm + df_resized

        else:
            print("No transformation provided")
            return None, None, None

        # Convert from normalized coordinates to low-res pixel coordinates
        if self.align_corners:
            # For align_corners=True: map (-1,-1) -> (0,0) and (1,1) -> (width-1,height-1)
            source_x = (sampling_grid[0, :, :, 0] + 1) * (width - 1) / 2
            source_y = (sampling_grid[0, :, :, 1] + 1) * (height - 1) / 2
        else:
            # For align_corners=False: map (-1,-1) -> (-0.5,-0.5) and (1,1) -> (width-0.5,height-0.5)
            source_x = (sampling_grid[0, :, :, 0] + 1) * width / 2 - 0.5
            source_y = (sampling_grid[0, :, :, 1] + 1) * height / 2 - 0.5

        # Step 4: Create PyVips source coordinate map
        source_coords = torch.stack([source_x, source_y], dim=-1).detach().cpu().numpy()

        # Debug visualization
        if self.debug:
            plt.figure(figsize=(12, 10))
            plt.imshow(source_coords[:, :, 0], cmap="jet")
            plt.colorbar(label="X source coordinates")
            plt.title("X-coordinate map")
            plt.show()

            plt.figure(figsize=(12, 10))
            plt.imshow(source_coords[:, :, 1], cmap="jet")
            plt.colorbar(label="Y source coordinates")
            plt.title("Y-coordinate map")
            plt.show()

        # Step 5: Create PyVips image
        source_map_vips = pyvips.Image.new_from_array(source_coords)

        # Save low-res source coords BEFORE upscaling (values in low-res pixel units 0..width-1, 0..height-1)
        source_x_lr = source_coords[:, :, 0]
        source_y_lr = source_coords[:, :, 1]

        if source_map_vips.width != self.image.width or source_map_vips.height != self.image.height:
            # Scale the source map to full resolution
            scale_x = self.image.width / source_map_vips.width
            scale_y = self.image.height / source_map_vips.height

            # Resize the coordinate map
            source_map_vips = source_map_vips.resize(scale_x, kernel="linear", vscale=scale_y)

            # Scale the coordinate values
            # x-coordinates need to be multiplied by scale_x
            # y-coordinates need to be multiplied by scale_y
            source_map_x = source_map_vips[0].linear(scale_x, 0)
            source_map_y = source_map_vips[1].linear(scale_y, 0)
            source_map_vips = source_map_x.bandjoin(source_map_y)
            if self.debug:
                print(f"Scaled source map from {width}x{height} to {self.image.width}x{self.image.height}")
                print(
                    f"Source map value range: x={source_map_vips[0].min()}-{source_map_vips[0].max()}, y={source_map_vips[1].min()}-{source_map_vips[1].max()}"
                )

        return source_map_vips, source_x_lr, source_y_lr

    def warp_displacement_field(self, img=None) -> pyvips.Image:
        """Warp the image using a direct coordinate transformation approach"""
        print("Warping image with direct coordinate mapping.")
        if img is None:
            img = self.image

        source_map, source_x_lr, source_y_lr = self.pytorch_to_pyvips_df()
        self._cached_source_x_lr = source_x_lr
        self._cached_source_y_lr = source_y_lr

        if source_map is None:
            print("No transformation provided. Returning the original image.")
            self.warped_image = img
            return

        if self.df_blurring_sigma is not None:
            source_map = source_map.gaussblur(self.df_blurring_sigma)

        self.warped_image = img.mapim(
            source_map,
            extend="background",
            background=self.padding_value,
            interpolate=pyvips.Interpolate.new(self.interpolation_mode),
        )

    def warp_annotation_displacement_field(self):
        """Apply the deformable displacement field to annotation coordinates.

        Uses the combined backward source map (same one that pyvips mapim uses for
        perfect image warping) and inverts it via scattered interpolation to get
        an accurate forward map for annotation points.
        """
        if self.annotation is None or self.displacement_field is None:
            return

        print("Warping annotation with displacement field.")

        if not hasattr(self, "_cached_source_x_lr") or self._cached_source_x_lr is None:
            print("  Warning: no cached source map found, recomputing.")
            _, _, _ = self.pytorch_to_pyvips_df()

        source_x_lr = self._cached_source_x_lr  # (H_field, W_field) backward map in low-res pixels
        source_y_lr = self._cached_source_y_lr

        if source_x_lr is None:
            return

        field_h, field_w = source_x_lr.shape
        image_width, image_height = self.image.width, self.image.height

        # Scale factors: low-res ↔ full-image
        scale_x = (image_width - 1) / max(field_w - 1, 1)
        scale_y = (image_height - 1) / max(field_h - 1, 1)

        if self.debug:
            print(f"  field={field_w}x{field_h}, image={image_width}x{image_height}")
            print(f"  source_x_lr range: [{source_x_lr.min():.2f}, {source_x_lr.max():.2f}]")
            print(f"  source_y_lr range: [{source_y_lr.min():.2f}, {source_y_lr.max():.2f}]")

        # Build the forward map via scattered interpolation.
        # The backward map says: output(row, col) ← input(source_y, source_x)
        # Equivalently: input point (source_x, source_y) → output point (col, row)
        # We subsample to keep memory manageable.
        # Lower step = more accurate but slower. step=1 can become very expensive.
        # "accurate" keeps more samples than "fast".
        # For a typical slide: fast = 1-2 seconds and accurate = 4-6 seconds, but this depends on the image and the field size.
        target_samples_per_axis = 500 if self.annotation_warp_mode == "accurate" else 250
        print("Annotation warp mode: {} (target_samples_per_axis={}).".format(self.annotation_warp_mode, target_samples_per_axis))
        step = max(1, int(np.ceil(min(field_h, field_w) / float(target_samples_per_axis))))
        rows_sub = np.arange(0, field_h, step)
        cols_sub = np.arange(0, field_w, step)
        row_grid, col_grid = np.meshgrid(rows_sub, cols_sub, indexing="ij")

        # Input positions (where the backward map samples FROM) in full-image pixels
        src_x_sub = source_x_lr[row_grid, col_grid].ravel() * scale_x
        src_y_sub = source_y_lr[row_grid, col_grid].ravel() * scale_y

        # Output positions (the grid positions) in full-image pixels
        out_x_sub = col_grid.ravel().astype(np.float64) * scale_x
        out_y_sub = row_grid.ravel().astype(np.float64) * scale_y

        # Forward displacement: input→output
        fwd_dx_samples = out_x_sub - src_x_sub  # displacement in x
        fwd_dy_samples = out_y_sub - src_y_sub  # displacement in y

        # Source points (input space) where we know the forward displacement
        src_points = np.column_stack([src_x_sub, src_y_sub])

        if self.debug:
            print(f"  Scattered interpolation with {len(src_points)} points (step={step})")
            print(f"  fwd_dx range: [{fwd_dx_samples.min():.2f}, {fwd_dx_samples.max():.2f}]")
            print(f"  fwd_dy range: [{fwd_dy_samples.min():.2f}, {fwd_dy_samples.max():.2f}]")

        # Now warp each annotation point
        start_time = time.time()
        self.annotation.apply_deformable_displacement(src_points, fwd_dx_samples, fwd_dy_samples)
        end_time = time.time()
        print(f"  Warped {len(src_points)} annotation points in {end_time-start_time:.2f} seconds.")

        if self.debug:
            self.annotation.debug_full_mask(title="After deformable displacement field warping")

    def save_warped_image(self, path):
        """Save the warped image as a tiff to a file.

        Args:
            path (str): Path to folder where to save the warped image (warped_pyvip.tiff).
        """
        print("Saving warped image.")
        self.warped_path = path
        if not (self.warped_path.endswith(".tiff") or self.warped_path.endswith(".tif")):
            self.warped_path = os.path.join(path, "warped_pyvip.tiff")

        if os.path.exists(self.warped_path):
            print("Warped image already exists at {}. Skipping save.".format(self.warped_path))
            if self.debug:
                # [mpp-debug] Still verify the existing file's resolution so a rerun surfaces a stale/wrong
                # mpp without needing to delete the file first.
                self._debug_check_saved_resolution(self.warped_path, context="EXISTING file (save skipped)")
            return

        default_params = {
            "compression": self.compression,  #'deflate', # "lzw" "jpeg"
            "pyramid": True,
            "bigtiff": True,
            "tile": True,  # Enable tiling
            "tile_width": 256,  # Set the tile width (from .mrxs metadata slide.info.raw)
            "tile_height": 256,  # Set the tile height
            # Explicit resolution unit is REQUIRED. In libvips >= 8.17 (pyvips 3.x) the default resunit
            # scales the on-disk XResolution as pixels/cm (xres_px_per_mm * 10) while still tagging the
            # ResolutionUnit as inch, so any reader divides by 25.4 and gets an mpp that is 2.54x too large
            # (e.g. 0.4 um/px stored, read back as ~1.0143 um/px). Passing resunit explicitly avoids this;
            # "inch" is consistent with libvips 8.16 output and matches the mpp we set via xres/yres below.
            "resunit": "inch",
        }
        if default_params["compression"] == "jpeg":
            default_params["Q"] = 80  # JPEG quality (from .mrxs metadata slide.info.raw)

        if self._effective_saved_mpp is not None and self._effective_saved_mpp > 0:
            # libvips expects resolution in pixels / mm.
            px_per_mm = 1000.0 / float(self._effective_saved_mpp)
            default_params["xres"] = px_per_mm
            default_params["yres"] = px_per_mm
            print(
                "Using effective saved mpp = {:.6f} um/px (xres = yres = {:.6f} px/mm).".format(
                    self._effective_saved_mpp,
                    px_per_mm,
                )
            )
        if self.debug:
            # [mpp-debug] State of the image actually being written, right before tiffsave. If these fields
            # already carry a "cm" resolution-unit or an unexpected xres, that is the source of the mismatch.
            print("[mpp-debug] warped_image resolution fields BEFORE tiffsave: {}".format(self._resolution_fields_str(self.warped_image)))
            if "xres" in default_params:
                print(
                    "[mpp-debug] tiffsave will be called with xres=yres={} px/mm (expected on-disk mpp={} um/px).".format(
                        default_params["xres"], self._effective_saved_mpp
                    )
                )
            else:
                print("[mpp-debug] tiffsave called WITHOUT explicit xres/yres (resolution inherited from warped_image metadata).")

        lock_file_path = self.warped_path + ".lock"

        with filelock.FileLock(lock_file_path, timeout=600):  # 10 minute timeout
            start_time = time.time()
            self.warped_image.tiffsave(self.warped_path, **default_params)

            # Ensure file is completely written by forcing a file system sync
            # (Not all filesystems support this, but it helps when available)
            try:
                fd = os.open(self.warped_path, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
            except Exception as e:
                print(f"Note: Could not force file system sync: {e}")

            # Validate file by attempting to read from it
            try:
                # Try to open and read some data to verify file is accessible
                test_image = pyvips.Image.new_from_file(self.warped_path)
                # Just access a property to make sure it's readable
                _ = test_image.width
                print(f"File verification successful: {self.warped_path}")
            except Exception as e:
                print(f"Warning: File verification failed: {e}")

            if self.debug:
                # [mpp-debug] Reopen the just-written file and confirm the on-disk resolution matches what we
                # asked for. This catches the exact symptom (stored mpp != effective_saved_mpp, x2.54 inch/cm).
                self._debug_check_saved_resolution(self.warped_path, context="JUST-WRITTEN file")

            end_time = time.time()
            print("Warped image saved to {} in {} seconds.".format(self.warped_path, end_time - start_time))

        # Remove the lock file when done
        try:
            if os.path.exists(lock_file_path):
                os.unlink(lock_file_path)
        except Exception:
            pass

    def analyze_differences(self, pytorch_image, pyvips_image_path=None, row_ind=None, col_ind=None):
        """Debug function to analyze the differences between the PyTorch and PyVips images.

        Args:
            pytorch_image (torch.Tensor): Pytorch image (1 x 3 x height x width) to compare. Can also be a numpy array.
            pyvips_image_path (str, optional): Path to the warped image. Defaults to None.
            row_ind (int, optional): Row index where to compare the padding. Defaults to None.
            col_ind (int, optional): Column index where to compare padding. Defaults to None.
        """
        print("Analyze differences between PyTorch and PyVips images.")
        if isinstance(pytorch_image, torch.Tensor):
            pytorch_image_np = pytorch_image[0].detach().cpu().numpy().transpose((1, 2, 0))
            pytorch_image_np = np.uint8(pytorch_image_np * 255)
        elif isinstance(pytorch_image, np.ndarray):
            pytorch_image_np = pytorch_image
            if pytorch_image_np.max() < 2:
                pytorch_image_np = np.uint8(pytorch_image_np * 255)

        # Align to the sizes of the images
        if pyvips_image_path is None:
            warped_image = self.warped_image
        else:
            warped_image = pyvips.Image.new_from_file(pyvips_image_path, page=4)

        pyvips_image = warped_image.thumbnail_image(pytorch_image_np.shape[1], height=pytorch_image_np.shape[0])
        pyvips_image_np = np.ndarray(
            buffer=pyvips_image.write_to_memory(),
            dtype=np.uint8,  # Change dtype depending on image format
            shape=(pyvips_image.height, pyvips_image.width, pyvips_image.bands),
        )[:, :, :3]

        if pyvips_image_np.shape != pytorch_image_np.shape:
            print(
                "Warning: PyTorch and PyVips images have different shapes. PyTorch image shape: {}. PyVips image shape: {}.".format(
                    pytorch_image_np.shape, pyvips_image_np.shape
                )
            )
            pyvips_image_np = cv2.resize(pyvips_image_np, (pytorch_image_np.shape[1], pytorch_image_np.shape[0]))

        if row_ind is None:
            row_ind = int(pyvips_image.height / 2)
        print("Horizontal displacement pyvips image row {}: {}".format(row_ind, (pyvips_image_np[row_ind, :, 0] == 0).sum()))
        print("Horizontal displacement pytorch image row {}: {}".format(row_ind, (pytorch_image_np[row_ind, :, 0] == 0).sum()))

        if col_ind is None:
            col_ind = int(pyvips_image.width / 2)
        print("Vertical displacement pyvips image col {}: {}".format(col_ind, (pyvips_image_np[:, col_ind, 0] == 0).sum()))
        print("Vertical displacement pytorch image col {}: {}".format(col_ind, (pytorch_image_np[:, col_ind, 0] == 0).sum()))

        fig, ax = plt.subplots(ncols=3, figsize=(15, 5), layout="constrained")

        add = pytorch_image_np + pyvips_image_np
        diff = np.abs(pytorch_image_np - pyvips_image_np)
        diff_norm = np.abs(pytorch_image_np / 255.0 - pyvips_image_np / 255.0)

        ax[0].imshow(add)
        ax[0].set_title("Addition")
        ax[0].axis("off")
        ax[1].imshow(diff)
        ax[1].set_title("Absolute difference")
        ax[1].axis("off")
        ax[2].hist(diff_norm.ravel(), bins=256, range=[0, 1])
        ax[2].set_title("Histogram of absolute difference of normalized images")

        fig.suptitle("Comparison between PyTorch and PyVips")

        fig.show()
