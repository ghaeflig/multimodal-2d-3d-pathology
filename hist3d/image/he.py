import copy
import glob
import os
import warnings

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from tiatoolbox.tools import patchextraction, tissuemask
from tiatoolbox.utils import transforms
from tiatoolbox.wsicore import wsireader

from hist3d.annotation.geojson_he import GeoJsonHE
from hist3d.helper.utils import (
    add_project_root,
    load_json,
    parse_annotation_cell,
    save_csv,
    save_json,
)
from hist3d.image.image import ImageData
from hist3d.registration.high_res_warper import HighResolutionWarper
from hist3d.registration.initial_alignment_2d import InitialAlign2D
from hist3d.registration.slide_transform_extractor import SlideTransformExtractor

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


class HESlide(ImageData):
    def __init__(
        self,
        path,
        result_folder=add_project_root("results"),
        annotation_file=None,
        ln_key=None,
        landmarks_file=None,
        double_he=None,
        debug=False,
        add_type_str="",
    ):
        type_str = "he_slide"
        self.ln_key = ln_key
        if self.ln_key is not None:
            type_str += "_{}".format(self.ln_key)
        type_str += add_type_str
        super().__init__(path=path, type_str=type_str, result_folder=result_folder, landmarks_file=landmarks_file, debug=debug)
        if self.ln_key is not None:
            self.name = self.name + "_{}".format(self.ln_key)
        if self.path is not None:
            self.__original_path = copy.deepcopy(self.path)
            self.slide = wsireader.WSIReader.open(self.path)
        self.patch_extractor = None
        self.patches_saving_folder = None
        self.registered = False
        self.coord_warper = None
        self.double_he = double_he

        self.load_annotation(annotation_file=annotation_file)

    def reset_original_slide(self):
        print("From {} to original path {}.".format(self.path, self.__original_path))
        if self.path != self.__original_path and self.registered:
            self.registered = False
            self.slide = wsireader.WSIReader.open(self.__original_path)
            if self.annotation is not None:
                self.backup_warped_annotation = {"origin": self.annotation.origin, "geojson": copy.deepcopy(self.annotation.geojson)}
                self.annotation.reload_geojson()
        else:
            print("The slide is already the original one or the slide is not registered. No need to reset.")

    def reset_slide(self):
        print("Reset the slide to path {}.".format(self.path))
        if "warped" in self.path.split("/")[-1]:
            self.registered = True
        self.slide = wsireader.WSIReader.open(self.path)
        if self.annotation is not None and hasattr(self, "backup_warped_annotation"):
            self.annotation.reload_geojson()
            self.annotation.origin = self.backup_warped_annotation["origin"]
            self.annotation.geojson = copy.deepcopy(self.backup_warped_annotation["geojson"])
            del self.backup_warped_annotation

    def load_annotation(self, annotation_file=None):
        self.annotation = None
        # We need mrxs cropping for the annotation as the origin of the annotation is based on the cropped openslide values found in mrxs files
        # If we then crop the whole slide --> get_patch_with_mask deal with the new bounding box
        if annotation_file is not None and self.path.endswith(".mrxs"):
            if "crop" not in self.params.keys() or "bounding_box" not in self.params["crop"].keys():
                self.crop_background(method="mrxs" if self.double_he is None else "double_he")

            x_min, y_min, x_max, y_max = self.get_bounds_mrxs()
            bounding_box = {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}
            dimension = (int((bounding_box["x_max"] - bounding_box["x_min"])), int((bounding_box["y_max"] - bounding_box["y_min"])))
            self.annotation = GeoJsonHE(
                annotation_file,
                slide_dim_level_0=dimension,
                origin=(bounding_box["x_min"], bounding_box["y_min"]),
                reorder_lymph_nodes=True,
                mpp=self.slide.info.mpp[0],
            )
        else:
            print("Annotation file is not provided or the slide is not a mrxs file. No annotation loaded.")

    def delete_registration_params(self, fixed_modality=None):
        if "registration" in self.params.keys():
            if fixed_modality is None or (
                ("fixed_modality" in self.params["registration"].keys())
                and (self.params["registration"]["fixed_modality"] != fixed_modality)
            ):
                print("Delete registration parameters for he slide.")
                self.params["registration"] = {}
                save_json(self.params, self.params_path)

    def get_resolution_all_levels(self):
        resolution = self.slide.info.mpp.reshape(1, -1)
        downsampling_factor = np.array(self.slide.info.level_downsamples).reshape(-1, 1)
        return downsampling_factor * resolution

    def get_closest_level_from_resolution(self, resolution_um, method="lower"):
        level_resolution_mpp = self.get_resolution_all_levels()
        # The closest lower resolution level than resolution_um
        if method == "lower":
            diff_x = (level_resolution_mpp - resolution_um)[:, 0]
        # The closest higher resolution level than resolution_um
        elif method == "higher":
            diff_x = (resolution_um - level_resolution_mpp)[:, 0]
        # The closest resolution level than resolution_um
        elif method == "abs":
            diff_x = np.abs(resolution_um - level_resolution_mpp)[:, 0]
        valid_idx = np.where(diff_x >= 0)[0]
        closest_level = valid_idx[diff_x[valid_idx].argmin()]
        closest_resolution = level_resolution_mpp[closest_level]
        return closest_level, closest_resolution

    def get_resized_array_from_slide(self, width, height, level=4):
        img_he_np = self.slide.read_region(location=(0, 0), level=level, size=self.slide.info.level_dimensions[level])
        return cv2.resize(img_he_np, (width, height))

    def set_simpleitk_data(
        self,
        resolution_um,
        pixel_id_type=3,
        method_closest_resolution="higher",
        resize_to_resolution_um=False,
        segmentation_kernel_size=None,
    ):
        closest_level, closest_resolution = self.get_closest_level_from_resolution(resolution_um, method=method_closest_resolution)
        img_he = self.slide.slide_thumbnail(closest_level, "level")
        scale_factor_landmarks = 1 / self.slide.info.level_downsamples[closest_level]

        # Crop the image if needed if it is a block and not a individual lymph node
        if self.ln_key is None:
            if "crop" not in self.params.keys() or "bounding_box" not in self.params["crop"].keys():
                method = "mrxs" if self.path.endswith(".mrxs") else "default"
                self.crop_background(method=method if self.double_he is None else "double_he")
        if "crop" in self.params.keys():
            bounding_box = self.params["crop"]["bounding_box"][closest_level]
            print("Cropping the image with bounding box = {}.".format(bounding_box))
            img_he = img_he[bounding_box["y_min"] : bounding_box["y_max"], bounding_box["x_min"] : bounding_box["x_max"]]

        # Resize if needed
        if resize_to_resolution_um:
            scale_factor = self.slide.info.mpp[0] * self.slide.info.level_downsamples[closest_level] / resolution_um[0]
            img_he = transforms.imresize(img_he, scale_factor=scale_factor)
            closest_resolution = resolution_um
            scale_factor_landmarks *= scale_factor

        # Segmentation if needed (Need 3 channels)
        if segmentation_kernel_size is not None:
            masker = tissuemask.MorphologicalMasker(kernel_size=segmentation_kernel_size)  # kernel_size=50, 40, power=10, 20
            mask = masker.fit_transform([img_he])[0]

        # RGBA to RBG
        img_he = np.array(img_he)[:, :, :3]
        # RBG to gray
        img_he = cv2.cvtColor(img_he, cv2.COLOR_RGB2GRAY)
        # microCT has the inverse intensity
        img_he = 255 - img_he

        if segmentation_kernel_size:
            img_he = img_he * mask

        self.data = sitk.GetImageFromArray(img_he)
        self.data = sitk.Cast(self.data, pixel_id_type)
        # From um to mm
        self.data.SetSpacing(closest_resolution * 1e-3)
        # Rescale intensity
        self.data = self.rescale_intensity()

        if self.landmarks_df is not None:
            print("Adpating landmarks_df to the new data preprocessing.")
            self.load_landmarks()
            self.adapt_landmarks_with_scaling(scale_factor=scale_factor_landmarks)

    def get_size_pixel(self, size_um, level=0):
        return size_um / self.slide.info.mpp[0] / self.slide.info.level_downsamples[level]

    def save_patch_extractor(self):
        if self.patch_extractor is None:
            raise Exception("Set the patch_extractor before!")
        save_csv(self.patch_extractor.locations_df, self.patch_extractor_saving_file)
        print("Save patch extractor to {}.".format(self.patch_extractor_saving_file))

    def load_patch_extractor(self, patch_size=224, min_mask_ratio=0.5):
        print("Load patch extractor from {}.".format(self.patch_extractor_saving_file))
        locations_df = pd.read_csv(self.patch_extractor_saving_file).sort_values(by=["x", "y"]).reset_index(drop=True)
        if "annotation" in locations_df.columns:
            locations_df = locations_df[["x", "y", "annotation"]]
            locations_df["annotation"] = locations_df["annotation"].apply(parse_annotation_cell)
        else:
            locations_df = locations_df[["x", "y"]]

        # Create annotation store if annotation exists
        if self.annotation is not None:
            input_mask = self.annotation.to_tiatoolbox_annotation_store(only_ln=True)
        else:
            input_mask = "morphological"

        self.patch_extractor = patchextraction.SlidingWindowPatchExtractor(
            input_img=self.slide,
            input_mask=input_mask,
            patch_size=(patch_size, patch_size),
            resolution=0,
            units="level",
            min_mask_ratio=min_mask_ratio,
            within_bound=False,
        )
        self.patch_extractor.locations_df = locations_df

    def set_patch_extractor(self, patch_size=224, unit="pixel", min_mask_ratio=0.5, stride=None, level=0):
        if unit == "um":
            patch_size = round(self.get_size_pixel(size_um=patch_size, level=0))
        self.patch_extractor_saving_file = os.path.join(self.result_folder, "patch_locations_he.csv")

        if os.path.exists(self.patch_extractor_saving_file):
            self.load_patch_extractor(patch_size=patch_size, min_mask_ratio=min_mask_ratio)
        else:
            print("Start setting patch extractor with patch_size = {} and min background ratio = {}.".format(patch_size, min_mask_ratio))

            # Create annotation store if annotation exists
            if self.annotation is not None:
                # Use only lymph node annotations for masking
                input_mask = self.annotation.to_tiatoolbox_annotation_store(only_ln=True)
                print(f"Using annotation store with {len(input_mask)} annotations for masking")
            else:
                input_mask = "morphological"

            self.patch_extractor = patchextraction.get_patch_extractor(
                input_img=self.slide,
                input_mask=input_mask,
                method_name="slidingwindow",
                patch_size=(patch_size, patch_size),
                resolution=level,
                units="level",
                min_mask_ratio=min_mask_ratio,
                within_bound=False,
                stride=patch_size if stride is None else stride,
            )

            try:
                self.patch_extractor.locations_df = self.patch_extractor.locations_df.drop(columns=["class"])
            except Exception as e:
                print("No class column in the patch_extractor.locations_df: {}".format(e))

            self.patch_extractor.locations_df = self.patch_extractor.locations_df.sort_values(by=["x", "y"]).reset_index(drop=True)

            # Add annotation fractions AFTER patch extraction
            self.patches_annotation_fraction()

            self.save_patch_extractor()

    def add_annotation_to_df(self, df, patch_size):
        if "annotation" in df.columns:
            print("Annotation already exists in the dataframe. Skipping annotation addition.")
            return df
        fraction_list = []
        for i, row in df.iterrows():
            mask = self.annotation.create_patch_mask_from_contours(
                patch_x=int(row.x),
                patch_y=int(row.y),
                patch_size=(patch_size, patch_size),
                level=0,
            )
            fraction_list.append(self.annotation.get_fraction_of_pixels_per_category(mask))
        df["annotation"] = fraction_list
        return df

    def patches_annotation_fraction(self):
        if self.annotation is None:
            print("No annotation loaded. Impossible to compute the patches annotation fraction.")
            return

        if self.patch_extractor is None:
            raise Exception("Set the patch_extractor before!")

        print("Start computing patches annotation percentage.")

        patch_size = self.patch_extractor.patch_size[0]
        self.patch_extractor.locations_df = self.add_annotation_to_df(self.patch_extractor.locations_df, patch_size)

    def patches_features_pipeline(self, patch_size=448, result_folder="patches_features", level=0, min_mask_ratio=0.5, stride=None):
        print("Start patches extraction pipeline.")
        old_result_folder = self.result_folder
        if result_folder is not None:
            self.result_folder = os.path.join(self.result_folder, result_folder, "{}_{}".format(self.type_str, patch_size))
            os.makedirs(self.result_folder, exist_ok=True)

        print("Change result folder from {} to {}.".format(old_result_folder, self.result_folder))

        if self.patch_extractor is None:
            print("Set patch_extractor with the default values.")
            self.set_patch_extractor(patch_size=patch_size, level=level, min_mask_ratio=min_mask_ratio, stride=stride)

        self.result_folder = old_result_folder

    def load_landmarks(self):
        df = pd.read_csv(self.landmarks_file, sep="\t").iloc[:, 0:2]
        self.landmarks_df = df.rename(columns={"x": "width", "y": "height"})

    def set_registered_slide(self):
        if "warped_path" in self.params["registration"].keys():
            print("Set the registered slide.")
            self.slide = wsireader.WSIReader.open(self.params["registration"]["warped_path"])
            self.non_registered_path = self.path
            self.path = self.params["registration"]["warped_path"]
            self.registered = True
        else:
            warnings.warn("No warped_path in the params. The slide is not registered.")

    def reset_non_registered_slide(self, remove_registered_slide=False):
        if self.registered and self.ln_key is None:
            if remove_registered_slide:
                os.remove(self.path)
                print("Removed slide: {}".format(self.path))
            self.path = self.non_registered_path
            self.registered = False
            self.slide = wsireader.WSIReader.open(self.path)

    def apply_transformation_high_res(
        self,
        affine_matrix,
        displacement_field=None,
        training_pad=((0, 0), (0, 0)),
        training_img_shape=None,
        saving_dir=None,
        save_img=True,
        warped_pytorch_img=None,
        save_from_pyramid_level=0,
        annotation_warp_mode="fast",
    ):
        bounding_box = None
        if "crop" in self.params.keys():
            bounding_box = self.params["crop"]["bounding_box"][save_from_pyramid_level]

        rotation_angle = None
        if "rotation" in self.params["registration"].keys() and self.params["registration"]["rotation"]["angle"] != 0:
            rotation_angle = self.params["registration"]["rotation"]["angle"]
            if self.params["registration"]["rotation"]["clockwise"]:
                rotation_angle = -rotation_angle

        print("Applying transformation with to the high resolution image.")

        # For individual LNs, we need to handle the annotation differently
        annotation_to_use = None
        if self.annotation is not None:
            annotation_to_use = copy.deepcopy(self.annotation)

        hrw = HighResolutionWarper(
            image_path=os.path.abspath(self.path),
            affine_matrix=affine_matrix,
            displacement_field=displacement_field,
            bounding_box=bounding_box,
            initial_rotation=rotation_angle,
            padding_value=255,  # median too much RAM, mean is long to compute
            align_corners=True,
            affine_mode="matrix" if displacement_field is None else "df",
            padding=training_pad,
            training_img_shape=training_img_shape,
            annotation=annotation_to_use,
            annotation_warp_mode=annotation_warp_mode,
            save_from_pyramid_level=save_from_pyramid_level,
            debug=self.debug,
        )
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")

        # TODO: Delete the saved slide after it is not needed anymore (after patch extraction for example) --> For multimodal fusion we are not using it (directly hrw)
        warped_path = os.path.join(saving_dir, "warped_pyvips.tiff") if save_img else None
        hrw.run(output_path=warped_path, warped_pytorch_img=warped_pytorch_img)
        if save_img:
            self.update_params(
                {"warped_path": os.path.abspath(warped_path), "save_from_pyramid_level": int(save_from_pyramid_level)},
                base_dict=self.params["registration"],
            )
            self.set_registered_slide()
            # Update annotation after transformation
            if hrw.annotation is not None:
                self.annotation = copy.deepcopy(hrw.annotation)
        else:
            return hrw

    def registration_plot_color(self, saving_dir, affine_reg, deformable_reg=None, level=3, non_seg_fixed_data_for_plot=None):
        """Plot registration results with colored H&E

        Args:
            saving_dir (str): Saving directory where the plot will be saved.
            affine_reg (registration.BaseMultiscaleRegistration): Affine registration instance.
            deformable_reg (registration.BaseMultiscaleRegistration, optional): Deformable registration instance. Defaults to None.
            level (int, optional): Level at which the H&E are extracted. Defaults to 3.
            non_seg_fixed_data_for_plot (sitk.Image, optional): Fixed image without segmentation for plotting. Defaults to None.
        """
        print("Saving color registration plot.")
        bounding_box = self.params["crop"]["bounding_box"][level]
        bounding_box_0 = self.params["crop"]["bounding_box"][0]
        shape = np.array([bounding_box["x_max"] - bounding_box["x_min"], bounding_box["y_max"] - bounding_box["y_min"]])

        colored_moving = self.slide.read_region((bounding_box_0["x_min"], bounding_box_0["y_min"]), level, shape)

        rotation = self.params.get("registration", {}).get("rotation")
        if rotation is not None and rotation.get("angle", 0) != 0:
            angle = rotation["angle"]
            clockwise = rotation.get("clockwise", False)
            if np.isclose(abs(angle), np.pi / 2):
                colored_moving = np.rot90(colored_moving, k=-1 if clockwise else 1)
            elif np.isclose(abs(angle), np.pi):
                colored_moving = np.rot90(colored_moving, k=2)
            else:
                warnings.warn("Rotation angle is not a multiple of 90 degrees; skipping color image rotation.")

        if non_seg_fixed_data_for_plot is not None:
            affine_reg.dataset.clear_cache()
            affine_reg.dataset.fixed_img = [sitk.GetArrayFromImage(non_seg_fixed_data_for_plot)]
        fig_affine = affine_reg.plot_with_colored_moving_image(colored_moving)
        color_plot_path = os.path.join(saving_dir, "affine", "color_plot.pdf")
        plt.savefig(color_plot_path, bbox_inches="tight")
        plt.close(fig_affine)
        if deformable_reg is not None:
            if non_seg_fixed_data_for_plot is not None:
                deformable_reg.dataset.clear_cache()
                deformable_reg.dataset.fixed_img = [sitk.GetArrayFromImage(non_seg_fixed_data_for_plot)]
            fig_deformable = deformable_reg.plot_with_colored_moving_image(colored_moving)
            color_plot_path = os.path.join(saving_dir, "deformable", "color_plot.pdf")
            plt.savefig(color_plot_path, bbox_inches="tight")
            plt.close(fig_deformable)

    def registration_instance_optimization(
        self,
        fixed_data,
        initial_guess=True,
        only_affine=True,
        resolutions=None,
        apply_to_high_res=False,
        saving_dir=None,
        padding=np.min,
        affine_epochs=500,
        deformable_epochs=300,
        affine_init_matrix=None,
        annotation_warp_mode="accurate",
        deformable_kwargs=None,
        save_color_plot=True,
        non_seg_fixed_data_for_plot=None,
        set_warped_data=False,
    ):
        """Registration instance optimization of H&E moving image.

        Args:
            fixed_data (sitk.Image or np.array): Fixed image to register to.
            initial_guess (bool, optional): Whether to use initial guess. Defaults to True.
            only_affine (bool, optional): Whether to only do affine registration. Defaults to True.
            resolutions (list, optional): Resolutions to use for the registration. Defaults to None.
            apply_to_high_res (bool, optional): Whether to apply the registration results to high resolution data. Defaults to False.
            saving_dir (str, optional): Directory where results are saved. Defaults to None.
            padding (function, optional): Padding function to use. Defaults to np.min.
            save_color_plot (bool, optional): Save a color H&E vs micro-CT registration figure. Defaults to False.

        Returns:
            tuple: (affine_reg, deformable_reg, padding_info)
        """
        affine_reg, deformable_reg, padding_info = super().registration_instance_optimization(
            fixed_data,
            initial_guess=initial_guess,
            only_affine=only_affine,
            resolutions=resolutions,
            apply_to_high_res=apply_to_high_res,
            saving_dir=saving_dir,
            padding=padding,
            affine_epochs=affine_epochs,
            affine_init_matrix=affine_init_matrix,
            deformable_epochs=deformable_epochs,
            deformable_kwargs=deformable_kwargs,
        )

        if save_color_plot:
            self.registration_plot_color(
                saving_dir, affine_reg, deformable_reg, level=3, non_seg_fixed_data_for_plot=non_seg_fixed_data_for_plot
            )

        if apply_to_high_res:
            saving_dir = (
                os.path.join(saving_dir, "affine") if only_affine else os.path.join(saving_dir, deformable_kwargs.get("name", "deformable"))
            )

            # Problem with the pytorch image, no rotation. Need more RAM
            # warped_img_pytorch = None
            # if self.debug:
            #    warped_img_pytorch = self.slide.read_region((0, 0), 7, (self.slide.info.level_dimensions[7]))
            #    bounding_box = self.params["crop"]["bounding_box"][7]
            #    warped_img_pytorch = warped_img_pytorch[
            #        bounding_box["y_min"] : bounding_box["y_max"], bounding_box["x_min"] : bounding_box["x_max"]
            #    ]
            #    if only_affine:
            #        warped_img_pytorch = affine_reg.get_warped_colored_moving_image(warped_img_pytorch)[1]
            #    else:
            #        warped_img_pytorch = deformable_reg.get_warped_colored_moving_image(warped_img_pytorch)[1]

            #    plt.imshow(warped_img_pytorch)
            #    plt.show()

            moving_array = sitk.GetArrayFromImage(self.data)

            mpp = self.slide.info.mpp[0]
            save_from_pyramid_level = 2 if mpp < 0.15 else 1 if mpp < 0.35 else 0
            moving_spacing_um = np.array(self.data.GetSpacing())[::-1] * 1e3

            self.apply_transformation_high_res(
                affine_reg.get_final_affine_matrix(),
                displacement_field=None
                if only_affine
                else deformable_reg.get_final_dense_df(
                    fixed_spacing_um=np.array(fixed_data.GetSpacing())[::-1] * 1e3,
                    moving_spacing_um=moving_spacing_um,
                ),
                training_pad=padding_info["moving_pad"],
                training_img_shape=moving_array.shape[:2],
                saving_dir=saving_dir,
                save_img=True,
                warped_pytorch_img=None,
                save_from_pyramid_level=save_from_pyramid_level,
                annotation_warp_mode=annotation_warp_mode,
            )

        if set_warped_data:
            if deformable_reg is not None:
                warped_data = deformable_reg.get_warped_img()
            else:
                warped_data = affine_reg.get_warped_img()
            img = sitk.GetImageFromArray(warped_data.squeeze(0).squeeze(0).cpu().detach().numpy())
            img.SetSpacing(fixed_data.GetSpacing())
            self.data = img

        return affine_reg, deformable_reg, padding_info

    def registration_instance_optimization_whole_block(
        self,
        fixed_data,
        only_affine=True,
        resolutions=None,
        apply_to_high_res=False,
        saving_dir=None,
        affine_epochs=500,
        deformable_epochs=1500,
        rigid_only=False,
        padding=np.min,
        confidence_threshold=1.5,
        save_color_plot=True,
        non_seg_fixed_data_for_plot=None,
    ):
        """Registration instance optimization of whole block H&E moving image.

        Args:
            fixed_data (sitk.Image or np.array): Fixed image to register to.
            only_affine (bool, optional): Whether to only do affine registration. Defaults to True.
            resolutions (list, optional): Resolutions to use for the registration. Defaults to None.
            apply_to_high_res (bool, optional): Whether to apply the registration results to high resolution data. Defaults to False.
            saving_dir (str, optional): Directory where results are saved. Defaults to None.
            affine_epochs (int, optional): Number of epochs for affine registration. Defaults to 500.
            deformable_epochs (int, optional): Number of epochs for deformable registration. Defaults to 1500.
            rigid_only (bool, optional): Whether to only do rigid registration. Defaults to False.
            padding (function, optional): Padding function to use. Defaults to np.min.
            confidence_threshold (float, optional): Threshold for confidence in initial orientation guess from preprocessing pipeline to find the matching plane. Defaults to 1.5.

        Returns:
            tuple: (affine_reg, deformable_reg, padding_info)
        """
        if saving_dir is None:
            saving_dir = os.path.join(self.result_folder, "registration")
            os.makedirs(saving_dir, exist_ok=True)
        print("Saving directory: {}".format(saving_dir))

        print("Starting registration training.")
        initial_orientation = self.params["preprocessing"]["initial_orientation"]
        if self.params["preprocessing"]["confidence_orientation"] < confidence_threshold:
            initial_guesser = self.initial_guesser_registration_instance_optimization(
                fixed_data,
                saving_dir=saving_dir,  # initial_orientation=initial_orientation # Better without it
                padding=padding,
                thetas_to_test=[0, np.pi / 2, np.pi, np.pi * 3 / 2],
            )
        else:
            initial_guesser = InitialAlign2D(
                fixed_img=sitk.GetArrayFromImage(fixed_data) if isinstance(fixed_data, sitk.SimpleITK.Image) else fixed_data,
                moving_img=sitk.GetArrayFromImage(self.data),
                initial_orientation=initial_orientation,
                padding=padding,
            )
            initial_guesser.set_affine_matrix()

        affine_reg = self.affine_registration_instance_optimization(
            fixed_data,
            affine_matrix=initial_guesser.affine_matrix.clone(),
            resolutions=resolutions,
            saving_dir=saving_dir,
            max_epochs=affine_epochs,
            rigid_only=rigid_only,
            padding=padding,
        )
        padding_info = affine_reg.get_padding_info()

        deformable_reg = None
        if not only_affine:
            deformable_reg = self.deformable_registration_instance_optimization(
                fixed_data,
                affine_matrix=affine_reg.get_final_affine_matrix(),
                resolutions=resolutions,
                saving_dir=saving_dir,
                max_epochs=deformable_epochs,
                padding=padding,
            )

        if save_color_plot:
            self.registration_plot_color(
                saving_dir, affine_reg, deformable_reg, level=5, non_seg_fixed_data_for_plot=non_seg_fixed_data_for_plot
            )

        if apply_to_high_res:
            saving_dir = os.path.join(saving_dir, "affine") if only_affine else os.path.join(saving_dir, "deformable")

            mpp = self.slide.info.mpp[0]
            save_from_pyramid_level = 2 if mpp < 0.15 else 1 if mpp < 0.35 else 0

            moving_array = sitk.GetArrayFromImage(self.data)
            self.apply_transformation_high_res(
                affine_reg.get_final_affine_matrix(),
                displacement_field=None if only_affine else deformable_reg.deformation_field,
                training_pad=padding_info["moving_pad"],
                training_img_shape=moving_array.shape[:2],
                saving_dir=saving_dir,
                save_img=True,
                warped_pytorch_img=None,
                save_from_pyramid_level=save_from_pyramid_level,
            )
        return initial_guesser, affine_reg, deformable_reg, padding_info

    def adapt_padding(self, level, params=None):
        if params is None:
            params = self.params

        input_registration_shape = params["registration"]["input_shape"]

        bbox = params["crop"]["bounding_box"][level]
        shape_level = np.array([bbox["y_max"] - bbox["y_min"], bbox["x_max"] - bbox["x_min"]])

        # A 90 degree rotation applied before registration swaps H and W, so input_registration_shape
        # (measured on the rotated image) has its axes swapped relative to the crop bounding box, which
        # is stored in the un-rotated slide frame. Match that orientation before averaging the per-axis
        # ratios into a single up_factor. Without this, an anisotropic bounding box gives two very
        # different ratios whose mean is the wrong scale, so the padding — and every coordinate the
        # SlideTransformExtractor derives from it — is off by a constant shift (was ~23 CT voxels on
        # one block whose padding is large and single-axis).
        rotation = params["registration"].get("rotation")
        if rotation is not None and np.isclose(abs(rotation["angle"]), np.pi / 2):
            shape_level = shape_level[::-1]

        up_factor = (shape_level / input_registration_shape).mean()

        padding = params["registration"]["padding"]

        padding = [
            self.preprocess_odd_padding(up_factor, index=0, pad=padding),
            self.preprocess_odd_padding(up_factor, index=1, pad=padding),
        ]
        return padding

    def get_bounds_mrxs(self):
        """Get the mrxs bounds. The one that are use to display the slide in QuPath.

        Returns:
            x_min, y_min, x_max, y_max: The bouding box coordinates.
        """
        if not self.path.endswith(".mrxs"):
            raise Exception("This method is only implemented for mrxs files.")

        x_min = int(self.slide.info.raw["openslide.bounds-x"])
        y_min = int(self.slide.info.raw["openslide.bounds-y"])
        x_max = x_min + int(self.slide.info.raw["openslide.bounds-width"])
        y_max = y_min + int(self.slide.info.raw["openslide.bounds-height"])

        if x_max > self.slide.info.level_dimensions[0][0]:
            x_max = self.slide.info.level_dimensions[0][0]
            warnings.warn("x_max is greater than the slide width. Setting x_max to the slide width.")
        if y_max > self.slide.info.level_dimensions[0][1]:
            y_max = self.slide.info.level_dimensions[0][1]
            warnings.warn("y_max is greater than the slide height. Setting y_max to the slide height.")

        return x_min, y_min, x_max, y_max

    def crop_background(self, method="mrxs"):
        """Crop the background of the slide and update the params with the bounding box.

        Args:
            method (str, optional): Method to get the bouding box. Defaults to "mrxs".
        """
        print("Cropping background with {} method.".format(method))
        if method in ["mrxs", "double_he"]:
            if method == "mrxs":
                x_min, y_min, x_max, y_max = self.get_bounds_mrxs()
            elif method == "double_he":
                print("Cropping background with double HE information.")
                x_min = self.double_he["x_min"]
                y_min = self.double_he["y_min"]
                x_max = self.double_he["x_max"]
                y_max = self.double_he["y_max"]
                method = "double_he"

            downsampling_factors = self.slide.info.level_downsamples

            cropping_region = [
                {
                    "y_min": round(y_min / downsampling_factors[level]),
                    "y_max": min(round(y_max / downsampling_factors[level]), self.slide.info.level_dimensions[level][1]),
                    "x_min": round(x_min / downsampling_factors[level]),
                    "x_max": min(round(x_max / downsampling_factors[level]), self.slide.info.level_dimensions[level][0]),
                }
                for level in range(self.slide.info.level_count)
            ]
            self.update_params({"crop": {"bounding_box": cropping_region, "method": method}})
        else:
            lowest_res_level = self.slide.info.level_count - 1

            he_np = self.slide.read_region(location=(0, 0), level=lowest_res_level, size=self.slide.info.level_dimensions[lowest_res_level])
            he_np = cv2.cvtColor(he_np, cv2.COLOR_RGB2GRAY)
            he_np = 255 - he_np

            if method == "otsu":
                mask = 1.0 * (cv2.threshold(he_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0)
            elif method == "default":
                mask = 1.0 * (he_np > 0)
            else:
                raise Exception("This method is not implemented.")

            _ = self.crop_background_mask(mask, lowest_res_level, method=method)

    def crop_background_mask(self, mask, level, method="mask", margin_ratio=0.1):
        """Crop background from a mask.

        Args:
            mask (np.ndarray): Array of the mask to crop.
            level (int): Level of the mask to crop. Level corresponds to the level of the slide.
        """
        print("Cropping background from the mask at level {}.".format(level))
        ys, xs = np.where(mask)

        downsampling_factors = self.slide.info.level_downsamples

        margin_x = margin_ratio * (xs.max() - xs.min())
        margin_y = margin_ratio * (ys.max() - ys.min())

        bbox = {
            "x_min": round(max(xs.min() - margin_x, 0)),
            "x_max": round(min(xs.max() + margin_x, mask.shape[1])),
            "y_min": round(max(ys.min() - margin_y, 0)),
            "y_max": round(min(ys.max() + margin_y, mask.shape[0])),
        }

        down_factor = self.data.GetSize()[0] / mask.shape[1]
        mask = mask[bbox["y_min"] : bbox["y_max"], bbox["x_min"] : bbox["x_max"]]
        data = self.data[
            round(bbox["x_min"] * down_factor) : round(bbox["x_max"] * down_factor),
            round(bbox["y_min"] * down_factor) : round(bbox["y_max"] * down_factor),
        ]

        bbox = {
            "x_min": bbox["x_min"] * downsampling_factors[level],
            "x_max": bbox["x_max"] * downsampling_factors[level],
            "y_min": bbox["y_min"] * downsampling_factors[level],
            "y_max": bbox["y_max"] * downsampling_factors[level],
        }

        cropping_region = [
            {
                "y_min": round(bbox["y_min"] / downsampling_factors[level]),
                "y_max": min(round(bbox["y_max"] / downsampling_factors[level]), self.slide.info.level_dimensions[level][1]),
                "x_min": round(bbox["x_min"] / downsampling_factors[level]),
                "x_max": min(round(bbox["x_max"] / downsampling_factors[level]), self.slide.info.level_dimensions[level][0]),
            }
            for level in range(self.slide.info.level_count)
        ]

        if "crop" in self.params.keys() and "bounding_box" in self.params["crop"].keys() and self.params["crop"]["method"] != "mask":
            bbox_old_list = self.params["crop"]["bounding_box"]
            cropping_region = [
                {
                    "y_min": cropping_region[level]["y_min"] + bbox_old["y_min"],
                    "y_max": min(cropping_region[level]["y_max"] + bbox_old["y_min"], self.slide.info.level_dimensions[level][1]),
                    "x_min": cropping_region[level]["x_min"] + bbox_old["x_min"],
                    "x_max": min(cropping_region[level]["x_max"] + bbox_old["x_min"], self.slide.info.level_dimensions[level][0]),
                }
                for level, bbox_old in enumerate(bbox_old_list)
            ]

        self.update_params({"crop": {"bounding_box": cropping_region, "method": method}})

        if self.debug:
            fig, axs = plt.subplots(1, 2, figsize=(10, 5))
            axs[0].imshow(sitk.GetArrayFromImage(data), cmap="gray")
            axs[0].set_title("H&E")
            axs[1].imshow(mask, cmap="gray")
            axs[1].set_title("Mask")
            plt.suptitle("Cropped background")

        return mask, data

    def segmentation_from_annotation(self, crop_background=True, segment_data=True, category_filter=None):
        """Segmentation of the background of self.data from the annotation mask."""
        resolution_um = np.array(self.data.GetSpacing()[:2]) * 1e3
        closest_level, _ = self.get_closest_level_from_resolution(resolution_um, method="higher")
        _, mask = self.get_patch_with_mask(
            patch_x=None, patch_y=None, patch_size=None, level=closest_level, category_filter=category_filter
        )
        mask = mask > 0

        if crop_background and (
            ("crop" not in self.params.keys())
            or ("bounding_box" not in self.params["crop"].keys())
            or (self.params["crop"]["method"] != "mask")
        ):
            mask, self.data = self.crop_background_mask(mask, closest_level)

        mask = mask.astype(np.uint8)
        mask = cv2.resize(mask, dsize=(self.data.GetSize()[0], self.data.GetSize()[1]))

        if segment_data:
            mask = sitk.GetImageFromArray(mask)
            mask.SetSpacing(self.data.GetSpacing())
            mask.SetOrigin(self.data.GetOrigin())
            mask.SetDirection(self.data.GetDirection())
            self.data = sitk.Mask(self.data, mask)
        else:
            return mask

    def extract_individual_LN(self, margin_factor=0.3, min_size=200):
        """Extract each lymph node bbox from the whole H&E slide thanks to the annotation. Then, it also verifies and corrects overlapping bbox.

        Args:
            margin_factor (float, optional): Margin factor of the height or the width to add around the bounding box of the H&E lymph node. Defaults to 0.3.
            min_size (int): Minimum size (width and height) of the bounding box. If the calculated size is smaller, it will be expanded to this size.
        """
        if not self.registered:
            raise Exception("The H&E slide must be registered with microCT before extracting individual lymph nodes.")

        ln_number = self.annotation.number_of_LNs()

        if "lymph_nodes" not in self.params.keys():
            self.params["lymph_nodes"] = {}
        else:
            if len(self.params["lymph_nodes"].keys()) == ln_number:
                print("Lymph nodes already extracted. No need to extract them again.")
                return

        for i in range(ln_number):
            ln_key = f"ln_{i}"
            x, y, w, h = self.annotation.bbox_individual_LN(ln_number=i, margin_factor=margin_factor, min_size=min_size)

            # Si la bbox est moins de 50% dans la slide, on l'ignore
            x_max = x + w
            y_max = y + h
            dim = self.slide.info.level_dimensions[0]
            if x_max - 0.5 * w > dim[0] or y_max - 0.5 * h > dim[1] or x + 0.5 * w < 0 or y + 0.5 * h < 0:
                warnings.warn(f"The bounding box of lymph node {ln_key} is out of the slide dimensions. This lymph node is discarded.")
                print(f"The bounding box of lymph node {ln_key} is out of the slide dimensions.")
                print(f"Coordinates of the lymph node: x={x}, y={y}, w={w}, h={h}, slide dimensions={self.slide.info.level_dimensions[0]}")
                continue

            # Taking care of the bounding box being inside the slide dimensions
            bbox_he = {"x_min": max(int(x), 0), "x_max": min(int(x + w), dim[0]), "y_min": max(int(y), 0), "y_max": min(int(y + h), dim[1])}
            self.update_params({ln_key: {"bounding_box": bbox_he}}, base_dict=self.params["lymph_nodes"])

            # Not deleting overlapping in busy slides
            # if ln_number < 5:
            #     self.delete_overlap_bbox_individual_LN()

        # Adapt the bounding box coordinates to the raw slide to discard the affine change during whole slide registration to the LNs.
        self.set_coord_warper(patch_size=256, level=0, only_block=True)
        for ln_key in self.params["lymph_nodes"].keys():
            self.adapt_bbox_to_raw_slide(
                bbox=None, ln_key=ln_key, substract_bbox_whole_slide=False, slide_dimensions=self.slide.info.level_dimensions[0]
            )
        self.reset_slide()
        self.coord_warper = None

    def get_individual_LN(self, key, resolution_um):
        """Get the H&E slide for the individual lymph node from a whole slide containing many. It extracts the corresponding region based on the annotation and the assigned ln_key.

        Args:
            key (str): The key of the lymph node to extract.
            resolution_um (float): The desired resolution in micrometers for the data args of the HESlide. It will be used later to register with microCT.

        Returns:
            HESlide: The individual lymph node slide.
        """
        bbox_name = "bounding_box"
        path = self.path
        if not self.registered:
            warnings.warn(
                "The slide is not registered. The bounding box of the lymph node will be extracted from the non-registered slide, which may not be accurate. It is recommended to register the slide before getting individual lymph nodes."
            )
            bbox_name = "raw_bounding_box"
            path = self.__original_path

        if "lymph_nodes" in self.params.keys():
            if key in self.params["lymph_nodes"].keys():
                bbox = self.params["lymph_nodes"][key][bbox_name]
                he_ln = HESlide(
                    path=path,
                    result_folder=self.result_folder,
                    ln_key=key,
                    debug=self.debug,
                    add_type_str="_raw" if not self.registered else "",
                )

                # Create filtered annotation for this specific LN using the new method
                if self.annotation is not None:
                    he_ln.annotation = self.annotation.create_filtered_instance_for_ln(bbox)

                bbox_list = [bbox]
                for factor in self.slide.info.level_downsamples[1:]:
                    bbox_list.append(
                        {
                            "x_min": round(bbox["x_min"] / factor),
                            "x_max": round(bbox["x_max"] / factor),
                            "y_min": round(bbox["y_min"] / factor),
                            "y_max": round(bbox["y_max"] / factor),
                        }
                    )
                he_ln.update_params({"crop": {"bounding_box": bbox_list}})

                if self.annotation is not None and self.debug:
                    _ = he_ln.get_patch_with_mask(
                        patch_x=bbox["x_min"], patch_y=bbox["y_min"], patch_size=None, level=6, category_filter=["Lymph node"]
                    )

                if resolution_um is not None:
                    he_ln.set_simpleitk_data(resolution_um=resolution_um, resize_to_resolution_um=True)

                # Not directly rotating here to be able to use segmentation with annotation after
                if (
                    not self.registered
                    and "rotation" in self.params["registration"].keys()
                    and self.params["registration"]["rotation"]["angle"] != 0
                ):
                    he_ln.update_params({"rotation": self.params["registration"]["rotation"]}, base_dict=he_ln.params["registration"])

                return he_ln
        raise Exception("Please extract individual lymph nodes before getting them.")

    def get_patch_with_mask(self, patch_x=None, patch_y=None, patch_size=None, level=0, category_filter=None):
        """Get patch with its annotation mask. Be careful it is in the slide coordinates without the bounds for mrxs.
        If you want the whole bounded slide:    bounding_box = self.params["crop"]["bounding_box"][0]
                                                patch, mask = self.get_patch_with_mask(level=7)
        Args:
            patch_x (int, optional): X coordinate in level 0 without the bounds for mrxs. If None, it will take the x_min of the bounding box.
            patch_y (int, optional): Y coordinate in level 0 without the bounds for mrxs. If None, it will take the x_min of the bounding box.
            patch_size (tuple, optional): Patch size in pixels at the level wanted (Be careful not level 0). Defaults to None.
            level (int, optional): Level at which to compute the patch. Defaults to 0.
            category_filter (list, optional): List of categories to include in the mask. If None, all categories are included. Defaults to None. For example, to have only lymph nodes: category_filter=["Lymph node"].

        Returns:
            tuple: Numpy arrays of the patch and its mask.
        """
        level_downsampling = self.slide.info.level_downsamples[level]

        if self.registered:
            bounding_box = {
                "x_min": 0,
                "x_max": self.slide.info.level_dimensions[level][0],
                "y_min": 0,
                "y_max": self.slide.info.level_dimensions[level][1],
            }
        else:
            bounding_box = self.params["crop"]["bounding_box"][0]

        if patch_x is None:
            patch_x = bounding_box["x_min"]
        if patch_y is None:
            patch_y = bounding_box["y_min"]

        patch_size_mask = patch_size
        if patch_size_mask is not None:
            patch_size_mask = (int(np.round(patch_size[0] * level_downsampling)), int(np.round(patch_size[1] * level_downsampling)))
        elif patch_size_mask is None and not self.registered:
            patch_size_mask = (
                int((bounding_box["x_max"] - bounding_box["x_min"])),
                int((bounding_box["y_max"] - bounding_box["y_min"])),
            )

        mask = self.annotation.create_patch_mask_from_contours(
            patch_x=patch_x,
            patch_y=patch_y,
            patch_size=patch_size_mask,
            level=level,
            category_filter=category_filter,
        )

        if patch_size is None:
            if self.registered:
                patch_size = (int(self.slide.info.level_dimensions[level][0]), int(self.slide.info.level_dimensions[level][1]))
            else:
                bounding_box_level = self.params["crop"]["bounding_box"][level]
                patch_size = (
                    int((bounding_box_level["x_max"] - bounding_box_level["x_min"])),
                    int((bounding_box_level["y_max"] - bounding_box_level["y_min"])),
                )

        patch = self.slide.read_region((patch_x, patch_y), level=level, size=patch_size)

        if self.debug:
            fig, axs = plt.subplots(1, 2, figsize=(10, 5))
            # read slide at level
            axs[0].imshow(patch)
            axs[0].set_title("H&E patch")

            axs[1] = self.annotation.plot_mask(mask, ax=axs[1])
            plt.show()

        return patch, mask

    def get_image_with_LN_number(self, on_slide=True, save_path=None, ax=None):
        if self.annotation is None:
            raise Exception("No annotation loaded. Cannot save image with LN number.")

        if self.registered:
            bounding_box = {
                "x_min": 0,
                "x_max": self.slide.info.level_dimensions[0][0],
                "y_min": 0,
                "y_max": self.slide.info.level_dimensions[0][1],
            }
        else:
            bounding_box = self.params["crop"]["bounding_box"][0]

        patch, mask = self.get_patch_with_mask(patch_x=bounding_box["x_min"], patch_y=bounding_box["y_min"], patch_size=None, level=6)

        # Get the centers of LNs
        ln_centers = self.annotation.center_of_LNs()

        downsampling_factor = self.slide.info.level_downsamples[6]
        patch_centers = []
        for cx, cy in ln_centers:
            px = (cx - bounding_box["x_min"]) // downsampling_factor
            py = (cy - bounding_box["y_min"]) // downsampling_factor
            patch_centers.append((px, py))

        # Visualize
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
            return_ax = False
        else:
            return_ax = True

        if on_slide:
            ax.imshow(patch)
            ax.set_title("H&E Patch with Lymph Node Number")
            ax.axis("off")
        else:
            ax = self.annotation.plot_mask(mask, ax=ax)
            ax.set_title("H&E Annotation Mask with Lymph Node Number")
            ax.axis("off")
        for i, (px, py) in enumerate(patch_centers):
            ax.plot(px, py, "ko" if on_slide else "wo", markersize=10)
            ax.text(px + 25, py + 25, f"LN {i}", fontsize=12, color="white", bbox=dict(facecolor="black", alpha=0.7))

        if return_ax:
            return ax

        if save_path is None:
            plt.show()
        else:
            ax.set_title("")
            plt.savefig(save_path, bbox_inches="tight")
            print("Saved image with Lymph Node numbers to {}".format(save_path))
            plt.close()

    def set_coord_warper(self, patch_size, level=0, only_block=False, raw_he_ln=False, output_patch_size=None):
        """Set the SlideTransformExtractor for coordinate warping.

        Args:
            patch_size (np.ndarray): The size of the patches to extract.
            level (int, optional): The level of the pyramid to use. Defaults to 0.
            output_patch_size (tuple, optional): Forces the pixel shape of the extracted patches while
                keeping the physical extent given by patch_size. Defaults to None (shape follows the level).
            only_block (bool, optional): If True, only the block transform is loaded
                (no LN-level affine files required). Useful for bbox projection before
                LN-level registration is done. Defaults to False.
            raw_he_ln (bool, optional): Whether the LN registration was performed against the raw (unregistered) H&E LN instead of the
                block-affine-registered H&E LN. When True, the LN affine maps directly to raw H&E coordinates, so the block affine
                chain (steps 6-9) is skipped and raw_bounding_box_ln_dict is used for the LN offset. Defaults to False.
        """
        if self.registered:
            warnings.warn("The slide is registered. Reset to the original slide to set the coordinate warper.")
            self.reset_original_slide()

        affine_block = sorted(
            glob.glob(
                os.path.join(
                    self.result_folder, "registration/pipeline/he_slide_microct_slide_wo_cassette/affine/version_0/checkpoints/*.ckpt"
                )
            )
        )
        assert len(affine_block) == 1, "No affine block found or too many found: {}".format(len(affine_block))
        affine_block = affine_block[0]
        affine_block = torch.load(affine_block, map_location="cpu")["state_dict"]["affine_matrix"][0]

        # Padding block adapted to level 0 of the raw slide
        padding_block = self.adapt_padding(level=0)
        # Bbox of the raw block level 0
        bounding_box_block = self.params["crop"]["bounding_box"][0]

        rotation_block = None
        if "rotation" in self.params["registration"].keys():
            rotation_block = self.params["registration"]["rotation"]
        save_level = int(self.params.get("registration", {}).get("save_from_pyramid_level", 0))

        if only_block:
            self.coord_warper = SlideTransformExtractor(
                self.slide,
                theta_block=affine_block,
                patch_size=patch_size,
                level=level,
                bounding_box_block=bounding_box_block,
                padding_block=padding_block,
                rotation_block=rotation_block,
                annotation=self.annotation,
                buffer_window=4,
                invert_theta=False,
                align_corners=True,
                raw_he_ln=raw_he_ln,  # Not really useful here.
                save_from_pyramid_level=save_level,
                output_patch_size=output_patch_size,
                debug=self.debug,
            )
            # self.reset_slide()
            return

        if "lymph_nodes" not in self.params.keys():
            raise Exception("No lymph node in the params. Please extract individual lymph nodes before setting the coordinate warper.")

        ln_keys = list(self.params["lymph_nodes"].keys())

        affine_ln_files = sorted(
            glob.glob(
                os.path.join(
                    self.result_folder, "registration/pipeline/he_slide_*_microct_wo_cassette_*/affine/version_0/checkpoints/*.ckpt"
                )
            )
        )
        assert len(affine_ln_files) == len(ln_keys), "Not the same number of affine files and lymph nodes: {} vs {}".format(
            len(affine_ln_files), len(ln_keys)
        )
        affine_ln_dict = {
            key: torch.load(affine_ln_files[i], map_location="cpu")["state_dict"]["affine_matrix"][0] for i, key in enumerate(ln_keys)
        }

        deformable_ln_files = sorted(
            glob.glob(
                os.path.join(
                    self.result_folder, "registration/pipeline/he_slide_*_microct_wo_cassette_*/deformable/version_0/checkpoints/*.ckpt"
                )
            )
        )
        deformable_ln_dict = None
        if len(deformable_ln_files) > 0:
            print("Deformable files found for lymph nodes. Setting the deformable part of the coordinate warper.")
            deformable_ln_dict = {key: deformable_ln_files[i] for i, key in enumerate(ln_keys)}

        # bbox in the registered block space so in level 0 = save_level
        bbox_name = "raw_bounding_box" if raw_he_ln else "bounding_box"
        all_bbox = {key: d[bbox_name] for key, d in self.params["lymph_nodes"].items()}

        # Resolve one params file per LN key rather than globbing: "he_slide_ln_0.json" and its raw
        # counterpart "he_slide_ln_0_raw.json" can coexist, and a glob would also mis-pair keys once
        # there are more than 10 LNs (sorted() puts ln_10 before ln_2).
        ln_suffix = "_raw" if raw_he_ln else ""
        ln_params = {key: os.path.join(self.result_folder, "params/he_slide_{}{}.json".format(key, ln_suffix)) for key in ln_keys}
        missing = [file for file in ln_params.values() if not os.path.exists(file)]
        assert not missing, "Missing params files for lymph nodes: {}".format(missing)

        padding_ln = {}
        # Padding already in save_level for level 0 because of the bbox
        for key, file in ln_params.items():
            params = load_json(file)
            padding_ln[key] = self.adapt_padding(level=0, params=params)

        self.coord_warper = SlideTransformExtractor(
            self.slide,
            theta_block=affine_block,
            theta_ln=affine_ln_dict,
            patch_size=patch_size,
            level=level,
            bounding_box_block=bounding_box_block,
            bounding_box_ln_dict=all_bbox,
            padding_block=padding_block,
            padding_ln_dict=padding_ln,
            rotation_block=rotation_block,
            annotation=self.annotation,
            buffer_window=4,
            invert_theta=False,
            align_corners=True,
            deformable_models_dict=deformable_ln_dict,
            raw_he_ln=raw_he_ln,
            save_from_pyramid_level=save_level,
            output_patch_size=output_patch_size,
            debug=self.debug,
        )

    def adapt_bbox_to_raw_slide(self, bbox, ln_key=None, substract_bbox_whole_slide=False, slide_dimensions=None):
        """Map a bounding box from registered block space (or registered LN space if ln_key given)
        back to raw slide coordinates using SlideTransformExtractor.

        Args:
            bbox (dict): Bounding box with keys x_min, x_max, y_min, y_max.
                         If ln_key is given, coordinates are in registered LN space;
                         otherwise they are already in registered block space.
            ln_key (str, optional): If provided, the LN bbox offset is added first to
                                    bring coordinates into registered block space.
            slide_dimensions (tuple, optional): (width, height) of the raw slide at level 0 used to clip the result. If None, no clipping is applied.

        Returns:
            dict: Bounding box in raw slide coordinates.
        """
        if self.coord_warper is None:
            raise Exception("Set coord_warper before calling adapt_bbox_to_raw_slide. Call set_coord_warper first.")

        if ln_key is not None:
            # Add the LN bbox offset to go from LN space -> registered block space
            bbox = self.params["lymph_nodes"][ln_key]["bounding_box"]

        raw_bbox = self.coord_warper.bbox_from_registered_block_to_raw_slide(bbox, slide_dimensions=slide_dimensions)

        # To adapt the coordinates to the cropped raw slide that corresponds also to the raw annotation shape.
        if substract_bbox_whole_slide:
            whole_slide_bbox = self.params["crop"]["bounding_box"][0]
            raw_bbox = {
                "x_min": raw_bbox["x_min"] - whole_slide_bbox["x_min"],
                "x_max": raw_bbox["x_max"] - whole_slide_bbox["x_min"],
                "y_min": raw_bbox["y_min"] - whole_slide_bbox["y_min"],
                "y_max": raw_bbox["y_max"] - whole_slide_bbox["y_min"],
            }

        if ln_key is not None:
            self.update_params({"raw_bounding_box": raw_bbox}, base_dict=self.params["lymph_nodes"][ln_key])
            if self.debug:
                x_size = raw_bbox["x_max"] - raw_bbox["x_min"]
                y_size = raw_bbox["y_max"] - raw_bbox["y_min"]
                slide_np = self.slide.read_region((raw_bbox["x_min"], raw_bbox["y_min"]), 6, (x_size // (2**6), y_size // (2**6)))
                plt.imshow(slide_np)
                plt.title(f"Adapted raw bounding box for {ln_key} in the original slide")
                plt.show()
                plt.close()

        return raw_bbox

    def adapt_raw_ln_with_initial_alignment(self, whole_slide_params):
        print("Adapting the H&E LN with initial alignment")

        if self.ln_key is None:
            raise Exception("This method is only for individual lymph node slides, not for the whole slide.")

        if "rotation" in self.params["registration"].keys() and self.params["registration"]["rotation"]["angle"] != 0:
            print("Rotating the individual lymph node {} with the same angle than the whole slide.".format(self.ln_key))
            self.data = self.rotate(clockwise=self.params["registration"]["rotation"]["clockwise"])

        initial_guesser_file = os.path.join(
            self.result_folder, "registration/pipeline/he_slide_microct_slide_wo_cassette/initial_guesser/final_parameters.pth"
        )

        if os.path.exists(initial_guesser_file):
            print("Loading checkpoints from {}.".format(initial_guesser_file[0]))
            initial_orientation = torch.load(initial_guesser_file)["state_dict"]
        else:
            print("No checkpoints found for the initial guesser. Loading the initial orientation from the params file.")
            initial_orientation = whole_slide_params["preprocessing"]["initial_orientation"]

        # Apply pi rotation (180°): flip both axes simultaneously
        if abs(initial_orientation["theta"] - np.pi) < 1e-6:
            self.data = sitk.Flip(self.data, [True, True])

        # Apply horizontal flip (flip along x-axis, i.e. left-right)
        # -1 means flip, 1 means no flip
        do_horizontal_flip = initial_orientation["horizontal_flip"] == -1.0
        if do_horizontal_flip:
            self.data = sitk.Flip(self.data, [True, False])

        # Apply vertical flip (flip along y-axis, i.e. up-down)
        do_vertical_flip = initial_orientation["vertical_flip"] == -1.0
        if do_vertical_flip:
            self.data = sitk.Flip(self.data, [False, True])

        if self.debug:
            plt.imshow(sitk.GetArrayFromImage(self.data), cmap="gray")
            plt.title("Adapted raw LN with rigid transform")
            plt.show()
