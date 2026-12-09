import glob
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from hist3d.helper.monitor import monitored
from hist3d.helper.utils import MICROCT_PARAFFIN_VALUE, microct_intensity
from hist3d.image.mask import keep_largest_tissue_component
from hist3d.registration import lsfm_evaluation
from hist3d.registration.dataset import cap_resolution_schedule

# Crop of the micro-CT lymph node the LSFM is registered on, which starts at the block surface: no smoothing of the
# tissue mask, which at 0.2 mm (~47 voxels) shaved the tapered ends and the bottom of a node off, a 50 voxel margin
# and 500 um read below the shared z_max, which is that mask plus 25 slices. The other crops were compared in
# scripts/registration/lsfm_deformable_sweep.sh. The H&E stages do not use it.
LSFM_MICROCT_CROP = {"gaussian_sigma": None, "margin": 50, "z_max_extension_um": 500}


# Default LSFM deformable: round 8 of scripts/registration/lsfm_deformable_sweep.sh, where the other settings and
# their scores are. Diffusion 5e4 and a soft Dice on the node masks, which flattens the LSFM faces that curved after
# the deparaffinization onto the flat block face, on the largest tissue component of both segmented lymph nodes.
# "segmented" and "node_only" are settings of the pipeline, the other keys go to deformable_registration_instance_optimization.
LSFM_DEFORMABLE_KWARGS = {
    "max_epochs": 350,
    "control_point_spacing_um": 5000,
    "lr": 1e-3,
    "loss_name": "masked_mi",
    "loss_args": {"num_bins": 23},
    "reg_loss_name": "diffusion",
    "reg_loss_args": {"normalize": True},
    "reg_loss_coeff": 5e4,
    "apply_blur": False,
    "shape_loss_coeff": 1.0,
    "segmented": True,
    "node_only": True,
}


def lsfm_deformable_name(kwargs):
    """Folder of an LSFM deformable run, next to its affine.

    The default setting, LSFM_DEFORMABLE_KWARGS, is saved in "deformable", which the LSFM patch extraction reads.
    Another setting gets a folder named after it, so that runs with different settings never reuse each other's
    checkpoint, or its own "name" given in kwargs. Both end with _seg on the segmented volumes.

    Args:
        kwargs (dict): The settings of the run, LSFM_DEFORMABLE_KWARGS with its overrides.

    Returns:
        str: The folder name.
    """
    if kwargs.get("name") is not None:
        name = kwargs["name"]
    elif (
        _deformable_settings_name(kwargs) == _deformable_settings_name(LSFM_DEFORMABLE_KWARGS)
        and kwargs.get("segmented", False) == LSFM_DEFORMABLE_KWARGS["segmented"]
    ):
        return "deformable"
    else:
        name = _deformable_settings_name(kwargs)
    if kwargs.get("segmented", False):
        name += "_seg"
    return name


def _deformable_settings_name(kwargs):
    """Name of a deformable run built from the settings the LSFM sweep varied."""
    name = "deformable_{}{:g}_cp{:g}_lr{:g}_{}_e{}".format(
        kwargs["reg_loss_name"],
        kwargs["reg_loss_coeff"],
        kwargs["control_point_spacing_um"],
        kwargs["lr"],
        kwargs["loss_name"],
        kwargs["max_epochs"],
    )
    if kwargs.get("apply_blur", False):
        name += "_blur{:g}".format(kwargs["blur_sigma_um"])
    if kwargs.get("outside_overlap_penalty_coeff", 0) > 0:
        name += "_ovl{:g}_{}_{}_band{}".format(
            kwargs["outside_overlap_penalty_coeff"],
            kwargs.get("outside_overlap_directional_axes", "all"),
            kwargs.get("outside_overlap_directional_side", "both"),
            kwargs.get("outside_overlap_directional_band_px", 3),
        )
    if kwargs.get("overlap_mask_mode", "intersection") == "union":
        name += "_union"
    if kwargs.get("shape_loss_coeff", 0) > 0:
        name += "_dice{:g}".format(kwargs["shape_loss_coeff"])
    if kwargs.get("node_only", False):
        name += "_node"
    return name


def lsfm_deformable_settings(overrides=None):
    """Settings of the LSFM deformable: LSFM_DEFORMABLE_KWARGS replaced by overrides.

    Args:
        overrides (dict, optional): Keys of LSFM_DEFORMABLE_KWARGS, or other arguments of
            deformable_registration_instance_optimization, to replace. Defaults to None.

    Returns:
        tuple: The arguments of deformable_registration_instance_optimization, with the "name" of the run,
            whether it runs on the segmented volumes and whether on their largest tissue component alone.
    """
    kwargs = dict(LSFM_DEFORMABLE_KWARGS)
    kwargs.update(overrides or {})
    if kwargs["node_only"] and not kwargs["segmented"]:
        raise ValueError("node_only needs segmented, the whole volumes have no node outline.")
    kwargs["name"] = lsfm_deformable_name(kwargs)
    segmented = kwargs.pop("segmented")
    node_only = kwargs.pop("node_only")
    return kwargs, segmented, node_only


def lsfm_initial_guess_method_of(method, volume_name, default="principal_frames"):
    """Initial guess method of one LSFM volume, from one method for all or a dict by volume name."""
    if isinstance(method, dict):
        return method.get(volume_name, default)
    return method


class RegistrationPipeline:
    def __init__(
        self,
        sample,
        only_affine=False,
        segment_lsfm_microct=True,
        ln_microct_segmentation_2d=True,
        raw_he_ln=False,
        plane_to_volume=False,
        z_refinement=False,
        he_annotation_warp_mode="accurate",
        save_color_plot=True,
        lsfm_initial_guess_method="principal_frames",
        lsfm_affine_similarity_bounds=(0.7, 1.5),
        lsfm_affine_max_anisotropy=1.3,
        lsfm_max_voxels=50_000_000,
        lsfm_deformable_kwargs=None,
        qc=True,
        qc_similarity=True,
        qc_landmark_dirs=None,
    ):
        """Registration pipeline between H&E, micro-CT and LSFM.

        Args:
            sample (hist3d.sample.Sample): Sample object containing the data and parameters for registration.
            only_affine (bool, optional): If only affine registration is applied. If False, deformable registration is also applied. Defaults to False.
            segment_lsfm_microct (bool, optional): Whether to segment the LSFM and micro-CT images for affine registration. Defaults to True.
            ln_microct_segmentation_2d (bool, optional): Whether to segment micro-CT for 2d registration with H&E. Defaults to True.
            raw_he_ln (bool, optional): Whether to use raw H&E images after whole block registration instead of the warped ones. Defaults to False.
            plane_to_volume (bool, optional): Whether to perform plane-to-volume registration. Defaults to False.
            z_refinement (bool, optional): Whether to run per-patch local z-refinement after plane-to-volume registration.
                Requires ``plane_to_volume=True``. Defaults to False.
            he_annotation_warp_mode (str, optional): Annotation deformable warp mode for H&E high-resolution warping.
                "fast" is quicker, "accurate" is denser. Defaults to "accurate".
            save_color_plot (bool, optional): Save a color H&E vs micro-CT registration figure. Defaults to True.
            lsfm_initial_guess_method (str or dict, optional): How the LSFM volume is first oriented onto its
                micro-CT lymph node, "principal_frames" or "sign_search", see
                image_3d.initial_guesser_registration_instance_optimization. A dict gives the method of each
                LSFM volume by name, e.g. {"<block>_ln_0": "sign_search"}, the others taking
                "principal_frames". Defaults to "principal_frames".
            lsfm_affine_similarity_bounds (tuple, optional): Bounds of the per-axis scale of the LSFM
                affine. Set to None for the free 12-parameter matrix, which shears the node onto the
                tissue around it. Defaults to (0.7, 1.5).
            lsfm_affine_max_anisotropy (float, optional): Largest ratio allowed between the scale
                factors of two axes of the LSFM affine. Measured on the lymph nodes of the
                LSFM blocks, the LSFM and micro-CT shapes of one node differ by 1.05 to 1.23,
                so this bound is loose enough not to bind on real data. Defaults to 1.3.
            lsfm_max_voxels (int, optional): Largest number of voxels of the padded LSFM / micro-CT
                pair at any scale of the LSFM registration, see cap_resolution_schedule. The mutual
                information loss holds 23 bins per voxel, so 50M voxels take about 30 GB of GPU,
                while the largest pair of our data stayed under 25M at its last scale and is
                left as it was. Defaults to 50_000_000.
            lsfm_deformable_kwargs (dict, optional): Settings of the LSFM deformable registration that
                replace LSFM_DEFORMABLE_KWARGS, see lsfm_deformable_settings: arguments of
                image.deformable_registration_instance_optimization, plus "segmented" (run on the segmented
                lymph nodes the affine is run on, which needs segment_lsfm_microct, instead of the whole
                volumes, whose vessels and fat moved during the deparaffinization) and "node_only" (keep the
                largest tissue component of both). The run is saved in a folder named after its settings,
                see lsfm_deformable_name. Defaults to None.
            qc (bool, optional): Score the registration of the sample at the end of :meth:`run`, see
                Sample.registration_qc: tables in <result_folder>/registration/qc and metrics in
                <result_folder>/registration/metrics.csv. Defaults to True.
            qc_similarity (bool, optional): Include the per-stage H&E / micro-CT image similarity in the QC
                (~20 s per lymph node). Defaults to True.
            qc_landmark_dirs (tuple, optional): (H&E landmark folder, micro-CT landmark folder) for the landmark
                errors of the QC. Defaults to None, no landmarks.
        """
        self.sample = sample
        self.only_affine = only_affine
        self.segment_lsfm_microct = segment_lsfm_microct
        self.ln_microct_segmentation_2d = ln_microct_segmentation_2d
        self.raw_he_ln = raw_he_ln
        self.plane_to_volume = plane_to_volume
        self.z_refinement = z_refinement
        self.he_annotation_warp_mode = str(he_annotation_warp_mode).lower()
        self.save_color_plot = save_color_plot
        self.lsfm_initial_guess_method = lsfm_initial_guess_method
        self.lsfm_affine_similarity_bounds = lsfm_affine_similarity_bounds
        self.lsfm_affine_max_anisotropy = lsfm_affine_max_anisotropy
        self.lsfm_max_voxels = lsfm_max_voxels
        self.lsfm_deformable_kwargs, self.lsfm_deformable_segmented, self.lsfm_node_only = lsfm_deformable_settings(lsfm_deformable_kwargs)
        if self.he_annotation_warp_mode not in ["fast", "accurate"]:
            raise ValueError("he_annotation_warp_mode must be either 'fast' or 'accurate', got {}.".format(self.he_annotation_warp_mode))
        self.wb_affine_matrix_init = None
        self.qc = qc
        self.qc_similarity = qc_similarity
        self.qc_landmark_dirs = qc_landmark_dirs

        self._validate_sample()

    def _validate_sample(self):
        """Ensure sample has required attributes"""
        required_attrs = ["he_slide", "microct_volume", "lsfm_volumes"]
        for attr in required_attrs:
            if not hasattr(self.sample, attr):
                raise ValueError(f"Sample missing required attribute: {attr}")

    def _stage(self, name, **tags):
        """Resource monitoring of a stage, when the sample has a monitor (see Sample.full_pipeline)."""
        return monitored(getattr(self.sample, "resource_monitor", None), name, **tags)

    def run(self):
        start_time = time.time()
        with self._stage("he_microct_block_registration"):
            self.he_microct_block_registration_pipeline()
        end_time = time.time()
        print("Time for H&E and microCT block registration: {} seconds.".format(round(end_time - start_time, 2)))

        start_time = time.time()
        with self._stage("he_microct_ln_registration"):
            self.he_microct_ln_registration_pipeline()
        end_time = time.time()
        print("Time for H&E and microCT LN registration: {} seconds.".format(round(end_time - start_time, 2)))

        start_time = time.time()
        with self._stage("lsfm_microct_ln_registration"):
            self.microct_lsfm_ln_registration_pipeline()
        end_time = time.time()
        print("Time for microCT and LSFM LN registration: {} seconds.".format(round(end_time - start_time, 2)))

        if self.qc:
            start_time = time.time()
            # Never raises: a QC that fails is reported and the registration stands
            with self._stage("registration_qc"):
                self.sample.registration_qc(similarity=self.qc_similarity, landmark_dirs=self.qc_landmark_dirs)
            print("Time for the registration QC: {} seconds.".format(round(time.time() - start_time, 2)))

    def get_image_with_ln_number(self):
        fig, axes = plt.subplots(ncols=2, figsize=(12, 6), layout="constrained")
        axes[0] = self.sample.he_slide.get_image_with_LN_number(on_slide=True, save_path=None, ax=axes[0])
        axes[0].set_title("H&E slide")
        axes[1] = self.sample.microct_volume.current_slide.get_image_with_LN_number(self.sample.he_slide, save_path=None, ax=axes[1])
        axes[1].set_title("Micro-CT slice {}".format(self.sample.microct_volume.current_slide.z_index))
        fig.suptitle("H&E and matched micro-CT slice with LN number")
        plt.savefig(os.path.join(self.sample.result_folder, "registration", "he_microct_with_ln_number.pdf"), bbox_inches="tight")
        plt.close(fig)

    def he_microct_block_registration_preprocessing(self):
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

        if (self.sample.microct_volume.slide_to_discard is not None) and (
            self.sample.microct_volume.current_slide.z_index in self.sample.microct_volume.slide_to_discard
        ):
            warnings.warn(
                "The current microCT slide ({}) is in the list of slides to discard.".format(
                    self.sample.microct_volume.current_slide.z_index
                )
            )

        mask = None
        if self.sample.he_slide.annotation is not None:
            mask = self.sample.he_slide.segmentation_from_annotation(crop_background=True, segment_data=False, category_filter=None)

        self.sample.he_slide.data = self.sample.he_slide.otsu_segmentation()

        if mask is None:
            mask = sitk.GetArrayFromImage(self.sample.he_slide.data)
            mask = mask.astype(np.uint8)

        fraction_slide_0 = (mask == 0).sum() / mask.size
        del mask
        print("Percentage of background in whole block H&E slide: {:.2f}%".format(fraction_slide_0 * 100))

        self.sample.microct_volume.current_slide.segmentation(fraction_slide_0=fraction_slide_0)

        # Control if 90 degrees rotation is needed
        # Inital alignement guesser works but it is to save vRAM by decreasing padding
        mask_reference = self.sample.microct_volume.current_slide.remove_mask_borders(fraction_border=0.05)
        self.sample.he_slide.data = self.sample.he_slide.rotate_data_with_reference_with_mask(
            self.sample.microct_volume.current_slide.data, threshold=0.05, clockwise=False, opening_radius=3, mask_reference=mask_reference
        )

        # Visualization
        if self.sample.he_slide.debug:
            self.sample.plot_he_ct_img(with_landmarks=True)

        # Visualization
        if self.sample.he_slide.debug:
            self.sample.plot_he_ct_img(with_landmarks=True)

    def he_microct_block_registration_pipeline(self):
        print("Start H&E and microCT block registration.")

        slide_index = int(self.sample.he_slide.params["preprocessing"]["matched_z"])
        print("Chosen slide index is: {}.".format(slide_index))

        self.sample.microct_volume.set_current_slide(z_index=slide_index)

        start_time = time.time()
        self.he_microct_block_registration_preprocessing()
        end_time = time.time()
        print("Time for H&E and microCT block registration preprocessing: {:.2f} seconds".format(end_time - start_time))

        saving_dir = os.path.join(self.sample.result_folder, "registration")
        saving_dir = os.path.join(saving_dir, "pipeline")
        # moving_img_fixed_img
        saving_dir = os.path.join(saving_dir, self.sample.he_slide.type_str + "_" + self.sample.microct_volume.current_slide.type_str)
        os.makedirs(saving_dir, exist_ok=True)

        initial_guesser, _, _, padding_info = self.sample.he_slide.registration_instance_optimization_whole_block(
            self.sample.microct_volume.current_slide.data,
            only_affine=True,
            resolutions=None,
            apply_to_high_res=True,
            saving_dir=saving_dir,
            rigid_only=False,
            confidence_threshold=2.0,
            save_color_plot=self.save_color_plot,
            non_seg_fixed_data_for_plot=self.sample.microct_volume.data[:, :, slide_index],
        )

        self.wb_affine_matrix_init = initial_guesser.affine_matrix.clone()

        self.sample.he_slide.update_params(
            {
                "input_shape": padding_info["moving_input_shape"],
                "final_shape": list(padding_info["final_shape"]),
                "padding": padding_info["moving_pad"],
                "fixed_modality": self.sample.microct_volume.current_slide.type_str,
                "moving_modality": self.sample.he_slide.type_str,
            },
            base_dict=self.sample.he_slide.params["registration"],
        )
        self.sample.microct_volume.current_slide.update_params(
            {
                "input_shape": padding_info["fixed_input_shape"],
                "final_shape": list(padding_info["final_shape"]),
                "padding": padding_info["fixed_pad"],
                "fixed_modality": self.sample.microct_volume.current_slide.type_str,
                "moving_modality": self.sample.he_slide.type_str,
            },
            base_dict=self.sample.microct_volume.current_slide.params["registration"],
        )

        # Pad the microCT volume to the final shape
        # Not reseting to raw microCT volume because then when extracting the LNs, some will be out of bounds and then we need to repad them,
        # So, simplier to keep padding microct --> Microct volume will be reseted at the end of the full pipeline
        self.sample.microct_volume.verify_padding_2d(do_pad=True)

        # Reset microCT slide to the chosen one
        self.sample.microct_volume.set_current_slide(z_index=slide_index)
        self.get_image_with_ln_number()

        print("End H&E and microCT block registration.")

    def he_microct_ln_2d_to_3d_registration_preprocessing(self, key):
        # Reset the microCT volume
        self.sample.microct_volumes[key], z_min, _ = self.sample.microct_volume.get_individual_LN(key=key, crop_z_range=False)

        # To be able to replicate the results even if the pipeline is rerun or stopped in the middle
        # Otherwise the z_min is changed after and here the z_min will be different for the rerun and the slice in the microCT volume that
        # will be extracted for the registration will be different
        if "z_min_preprocessing" in self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"].keys():
            z_min = self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]["z_min_preprocessing"]

        # Set the microct slide
        self.sample.microct_volumes[key].set_current_slide(z_index=z_min)

        # Get the microct resolution to load the higher H&E level the closest to the microCT resolution
        resolution_um = np.array(self.sample.microct_volumes[key].data.GetSpacing()[:2]) * 1e3
        # Get the individual H&E LN
        # self.sample.he_slide.reset_original_slide()
        self.sample.he_slides[key] = self.sample.he_slide.get_individual_LN(key, resolution_um)

        # Segmentation
        self.sample.he_slides[key].data = self.sample.he_slides[key].otsu_segmentation()

        if self.raw_he_ln:
            self.sample.he_slides[key].adapt_raw_ln_with_initial_alignment(whole_slide_params=self.sample.he_slide.params)

        # Center matched slide with 20 z step around except if there is not 20 slides before
        z_step = min(20, z_min)
        self.sample.microct_volumes[key].update_params(
            {
                "plane_to_volume": {"crop_z_range": [z_min - z_step, z_min + z_step]},
            },
            base_dict=self.sample.microct_volumes[key].params["registration"],
        )
        self.sample.microct_volumes[key].data = self.sample.microct_volumes[key].data[:, :, z_min - z_step : z_min + z_step]

        if self.ln_microct_segmentation_2d:
            # Compute a threshold from the matched segmented slide and apply it to the full LN volume.
            self.sample.microct_volumes[key].current_slide.segmentation()

            matched_slide_np = sitk.GetArrayFromImage(self.sample.microct_volumes[key].current_slide.data)
            positive_values = matched_slide_np[matched_slide_np > 0]
            if positive_values.size == 0:
                threshold = 0.0
                warnings.warn("No strictly positive voxels found on matched segmented slide for {}. Using threshold=0.".format(key))
            else:
                threshold = float(np.min(positive_values))

            print("MicroCT LN {} threshold from matched slide (min > 0): {:.6f}".format(key, threshold))

            # `threshold` is read off the data, so it is already on the stored calibrated scale;
            # only the paraffin reference and the fallback have to be converted onto it.
            if threshold < MICROCT_PARAFFIN_VALUE:
                print(
                    "Warning: MicroCT LN {} threshold from matched slide is very low ({:.6f}). This may indicate that the segmentation failed.".format(
                        key, threshold
                    )
                )
                threshold = microct_intensity(110)
                print("Using threshold={} instead for LN {}.".format(threshold, key))

            self.sample.microct_volumes[key].data[self.sample.microct_volumes[key].data < threshold] = 0

    def reset_he_after_2d_to_3d_registration(self, key):
        # If raw ln the H&E is transformed with initial alignment which do not work then for 2D H&E-microct registration
        if self.raw_he_ln:
            resolution_um = np.array(self.sample.microct_volumes[key].data.GetSpacing()[:2]) * 1e3
            self.sample.he_slides[key] = self.sample.he_slide.get_individual_LN(key, resolution_um)
            self.sample.he_slides[key].data = self.sample.he_slides[key].otsu_segmentation()
            if ("rotation" in self.sample.he_slides[key].params["registration"].keys()) and (
                self.sample.he_slides[key].params["registration"]["rotation"]["angle"] != 0
            ):
                print("Rotating H&E LN {} by 90 degrees.".format(key))
                self.sample.he_slides[key].data = self.sample.he_slides[key].rotate(
                    clockwise=self.sample.he_slides[key].params["registration"]["rotation"]["clockwise"]
                )

    def he_microct_ln_2d_to_3d_registration_pipeline(self):
        print("Start H&E and microCT lymph node 2D to 3D registration.")

        main_saving_dir = os.path.join(self.sample.result_folder, "registration")
        main_saving_dir = os.path.join(main_saving_dir, "pipeline")

        # Iterate over the individual lymph nodes
        for key, _ in self.sample.microct_volume.params["lymph_nodes"].items():
            print("Start 2d to 3d registration for {}.".format(key))
            self.he_microct_ln_2d_to_3d_registration_preprocessing(key=key)

            # moving_img_fixed_img
            saving_dir = os.path.join(
                main_saving_dir, self.sample.he_slides[key].type_str + "_" + self.sample.microct_volumes[key].type_str
            )
            os.makedirs(saving_dir, exist_ok=True)

            self.sample.microct_volumes[key].plane_to_volume_registration(self.sample.he_slides[key].data, saving_dir=saving_dir)

            # Here reset of the H&E to be compatible with the next registration steps with the 2D microct slice.
            # Reset of the microct volume is done after all H&E-microct registration steps
            self.reset_he_after_2d_to_3d_registration(key=key)

            # Refine the z cropping of the microCT volume based on the mapping of the plane corners to the volume after registration, which is more precise than the initial cropping based coarse plane matching
            # Only if not already done to avoid changing the cropping if the pipeline is rerun after a stop in the middle
            if "z_min_preprocessing" not in self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"].keys():
                refined_z_cropping = int(
                    round(
                        min(self.sample.microct_volumes[key].params["registration"]["plane_to_volume"]["mapped_plane_corners_to_volume_z"])
                    )
                )
                print(
                    "Refined z min cropping for {}: from {} to {}".format(
                        key, self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]["z_min"], refined_z_cropping
                    )
                )
                self.sample.microct_volume.update_params(
                    {
                        "z_min": refined_z_cropping,
                        "z_min_preprocessing": self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]["z_min"],
                    },
                    base_dict=self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"],
                )

        print("End H&E and microCT lymph node 2D to 3D registration.")

    # Hyperparameters that change the optimised transform. A checkpoint that disagrees with the
    # requested value of any of them must not be reused: it would silently resurrect the result
    # of an older configuration (e.g. a run predating the occupancy penalty).
    #
    # The transform-model and bound entries are load-bearing beyond staleness: a checkpoint from
    # the z-only model has no inplane_* tensors, so reusing it would fail the strict
    # load_state_dict rather than degrade. Listing them here makes such a checkpoint mismatch and
    # retrain instead.
    Z_REFINEMENT_HPARAMS = (
        "ct_patch_size",
        "z_search_above",
        "z_search_below",
        "loss_name",
        "lncc_kernel_size",
        "lncc_kernel_size_um",
        "ct_spacing_um",
        "smoothness_weight",
        "inplane_smoothness_weights",
        "occupancy_weight",
        "ct_tissue_threshold",
        "occupancy_tolerance",
        "occupancy_penalty_mode",
        "transform_model",
        "inplane_translation_bounds",
        "inplane_translation_bounds_fraction",
        "inplane_rotation_bounds_deg",
        "inplane_scale_bounds",
        "z_translation_bounds",
        "use_soft_constraints",
        "constraint_penalty_weight",
    )

    @staticmethod
    def _checkpoint_matches_hparams(checkpoint_path, expected_hparams):
        """Whether a z-refinement checkpoint was trained with the hyperparameters now requested."""
        import torch

        stored = torch.load(checkpoint_path, map_location="cpu", weights_only=False).get("hyper_parameters", {})
        mismatched = {
            name: (stored.get(name), expected_hparams.get(name))
            for name in RegistrationPipeline.Z_REFINEMENT_HPARAMS
            if stored.get(name) != expected_hparams.get(name)
        }
        if mismatched:
            warnings.warn(
                "Ignoring z-refinement checkpoint {} trained with different hyperparameters {} "
                "(stored, requested). Retraining. Delete the stale version_0 folder to stop this "
                "warning.".format(checkpoint_path, mismatched)
            )
            return False
        return True

    def he_microct_ln_patch_z_refinement_pipeline(
        self,
        ct_patch_size_um: float = 1000,
        tissue_fraction_threshold: float = 0.2,
        z_search_above: int = 0,
        z_search_below: int = 25,
        max_epochs: int = 100,
        lr: float = 1e-2,
        loss_name: str = "mi_lncc",
        smoothness_weight: float = 5e-3,
        inplane_smoothness_weights: dict = {"txy": None, "rz": 0.0, "s": 0.0},
        batch_size: int = 128,
        overlap_fraction: float = 0.5,
        transform_model: tuple = ("tz", "tx", "ty", "rz", "s"),
        inplane_translation_bounds_fraction: float = 0.1,
        inplane_rotation_bounds_deg: tuple = (-10.0, 10.0),
        inplane_scale_bounds: tuple = (0.95, 1.05),
        use_soft_constraints: bool = True,
        constraint_penalty_weight: float = 0.1,
        occupancy_weight: float = 30.0,
        ct_tissue_threshold: float = microct_intensity(115.0),
        occupancy_tolerance: float = 0.2,
        lncc_kernel_size_um: float = 100.0,
        psr_threshold: float = None,
        psr_exclusion_radius: float = 2.0,
        quality_robust_k: float = 3.0,
        n_qc_patches: int = 9,
    ):
        """Joint per-patch local refinement between H&E and micro-CT after plane-to-volume registration.

        For each LN, tiles the preprocessed H&E image (already at CT resolution) into patches
        filtered by tissue fraction, then jointly optimises a per-patch out-of-plane depth Δz
        together with an in-plane rigid + isotropic-scale transform (tx, ty, rz, s), maximising
        image similarity between the H&E patch and the CT slice sampled under that transform.
        Δz and the in-plane parameters are coupled — a wrong depth shows different anatomy — so
        they are optimised in one loss rather than in sequence.

        Prerequisites:
            - ``he_microct_ln_2d_to_3d_registration_pipeline()`` must have been run.
            - ``sample.he_slides[key].data`` must be the Otsu-segmented H&E at CT resolution.
            - ``sample.microct_volumes[key].params["registration"]["plane_to_volume"]``
              must contain a valid ``PlaneCoordinateMapper`` configuration.

        The refined patch locations CSV is saved to
        ``<result_folder>/registration/z_refinement/<key>/refined_patch_locations.csv``.

        Args:
            ct_patch_size_um: Square patch size in CT micrometers. Default 1000.
            tissue_fraction_threshold: Minimum fraction of tissue pixels per patch. Default 0.2.
            z_search_above: CT slices above the global z plane. Default 0.
            z_search_below: CT slices below the global z plane. Default 25.
            max_epochs: Optimisation epochs per LN. Default 100.
            lr: Adam learning rate. Default 1e-2.
            loss_name: Similarity loss: ``"mi_lncc"`` (default), ``"mi"``, ``"lncc"`` or ``"mse"``.
            smoothness_weight: L2 regularisation weight on adjacent Δz differences. Default 5e-3.
            inplane_smoothness_weights: Per-parameter weights for the in-plane consistency terms.
                ``txy=None`` reuses ``smoothness_weight`` (same voxel units). ``rz`` is in rad^2
                and ``s`` dimensionless, so both need weights ~1e4 larger for comparable effect.
            batch_size: Patches per training step. Default 128.
            overlap_fraction: Patch grid overlap. Default 0.5.
            transform_model: Parameters to optimise, from ("tz", "tx", "ty", "rz", "s").
                Drop "s" and/or "rz" to fall back to a simpler model.
            inplane_translation_bounds_fraction: In-plane translation bound as a fraction of the
                patch size. Default 0.1 (±10%).
            inplane_rotation_bounds_deg: In-plane rotation bounds in degrees. Default (-10, 10).
            inplane_scale_bounds: Isotropic in-plane scale bounds. Default (0.95, 1.05).
            use_soft_constraints: Penalise parameters approaching their bounds instead of hard
                clamping, as at the LN level. Default True.
            constraint_penalty_weight: Weight of the soft bound penalty. Default 0.1.
            occupancy_weight: Weight of the tissue-occupancy penalty. Default 30.
            ct_tissue_threshold: CT intensity above which a voxel counts as tissue, on the stored
                calibrated scale (air=0, paraffin=4000). Default is 115 on the legacy 0-255 scale.
            occupancy_tolerance: Allowed CT/H&E tissue-fraction mismatch before penalising. Default 0.2.
            lncc_kernel_size_um: LNCC kernel size in micrometres, converted per sample using that
                sample's CT spacing. Default 100. CT spacing spans ~9–15.5 um across the database,
                so a kernel fixed in voxels would measure structure at physical scales differing by
                ~1.7x between samples and produce metrics that cannot be compared between them.
                Set to None to fall back to the voxel-based default.
            psr_threshold: Flag patches whose peak-to-sidelobe ratio is below this value. The PSR
                is dimensionless and comparable across samples, so this is the gate to calibrate
                once and reuse. Default None (disabled) — run once and look at the reported PSR
                distribution before choosing a value.
            psr_exclusion_radius: Half-width in voxels around the chosen depth excluded from the
                PSR sidelobe statistics. Default 2.0.
            quality_robust_k: Flag patches whose raw metric is worse than median + k·MAD within the
                LN. Default 3.0. None disables it. Relative by construction, so it complements
                ``psr_threshold`` rather than replacing it.
            n_qc_patches: Number of evenly spaced patches to render QC figures for. Default 9.
        """
        from hist3d.registration.patch_z_refinement import (
            PatchPlaneToVolRefinement,
            build_patch_locations_from_he,
        )

        print("Start H&E and microCT patch-level z-refinement.")

        main_saving_dir = os.path.join(self.sample.result_folder, "registration")
        main_saving_dir = os.path.join(main_saving_dir, "pipeline")

        ct_spacing_um = self.sample.microct_volume.data.GetSpacing()[0] * 1e3
        ct_patch_size = int(round(ct_patch_size_um / ct_spacing_um))

        step_patches = overlap_fraction
        if overlap_fraction is not None:
            step_patches = int(ct_patch_size * (1 - overlap_fraction))

        for key in self.sample.microct_volume.params["lymph_nodes"]:
            reg_params = self.sample.microct_volumes[key].params.get("registration", {})
            if "plane_to_volume" not in reg_params:
                print(f"No plane_to_volume registration found for {key}. Skipping z-refinement.")
                continue

            # Reuse the segmented H&E at CT resolution from the previous pipeline step
            he_np = sitk.GetArrayFromImage(self.sample.he_slides[key].data).astype(np.float32)
            mask_np = (he_np > 0).astype(np.float32)

            # Reconstruct the plane mapper and get the z-offset (cropped → full LN space)
            plane_mapper = self.sample.microct_volumes[key].get_plane_coordinate_mapper()
            crop_z_range = reg_params["plane_to_volume"]["crop_z_range"]

            patch_df = build_patch_locations_from_he(
                he_np=he_np,
                mask_np=mask_np,
                plane_mapper=plane_mapper,
                ct_patch_size=ct_patch_size,
                tissue_threshold=tissue_fraction_threshold,
                z_offset=float(crop_z_range[0]),
                step=step_patches,
            )

            if len(patch_df) == 0:
                print(f"No patches found for {key} after tissue filtering. Skipping.")
                continue

            # Reload the CT volume with the full LN z-range (no z-cropping)
            del self.sample.microct_volumes[key]
            # TODO: delete padding or not ? It seems not because during the registration pipeline
            self.sample.microct_volumes[key], _, _ = self.sample.microct_volume.get_individual_LN(
                key=key, crop_z_range=False, delete_pad=False
            )

            # Cannot cut the correct range because the initial z position of the patch depend on the oblique plane and it is not the same for all the patches
            # self.sample.microct_volumes[key].replace_calcifications(threshold=30000)
            ct_np = sitk.GetArrayFromImage(self.sample.microct_volumes[key].data).astype(np.float32)

            # args_str = f"patch_size_{ct_patch_size_um}_tissue_{tissue_fraction_threshold}_z_above_{z_search_above}_z_below_{z_search_below}_lr_{lr}_loss_{loss_name}_smooth_{smoothness_weight}_batch_{batch_size}_overlap_{overlap_fraction}"

            main_dir = os.path.join(main_saving_dir, self.sample.he_slides[key].type_str + "_" + self.sample.microct_volumes[key].type_str)

            refinement = PatchPlaneToVolRefinement(
                he_np=he_np,
                ct_np=ct_np,
                patch_locations_df=patch_df,
                ct_patch_size=ct_patch_size,
                z_search_above=z_search_above,
                z_search_below=z_search_below,
                lr=lr,
                loss_name=loss_name,
                smoothness_weight=smoothness_weight,
                inplane_smoothness_weights=inplane_smoothness_weights,
                batch_size=batch_size,
                transform_model=transform_model,
                inplane_translation_bounds_fraction=inplane_translation_bounds_fraction,
                inplane_rotation_bounds_deg=inplane_rotation_bounds_deg,
                inplane_scale_bounds=inplane_scale_bounds,
                use_soft_constraints=use_soft_constraints,
                constraint_penalty_weight=constraint_penalty_weight,
                occupancy_weight=occupancy_weight,
                ct_tissue_threshold=ct_tissue_threshold,
                occupancy_tolerance=occupancy_tolerance,
                lncc_kernel_size_um=lncc_kernel_size_um,
                ct_spacing_um=ct_spacing_um,
                psr_threshold=psr_threshold,
                psr_exclusion_radius=psr_exclusion_radius,
                quality_robust_k=quality_robust_k,
            )

            # Create folder with unique combination of arguments
            result_dir = os.path.join(main_dir, "patch_z_refinement")

            checkpoints_path = glob.glob(os.path.join(result_dir, "version_0/checkpoints/*.ckpt"))
            reusable = len(checkpoints_path) == 1 and self._checkpoint_matches_hparams(checkpoints_path[0], refinement.hparams)
            if os.path.exists(result_dir) and reusable:
                print(f"Refined patch locations already exist for {key}. Loading checkpoints.")
                refinement.load_from_checkpoint_and_eval(checkpoints_path[0])
            else:
                refinement.run(max_epochs=max_epochs, saving_dir=main_dir, exp_name="patch_z_refinement")

            os.makedirs(result_dir, exist_ok=True)

            # Attach the quality flags before saving, so the CSV, the params summary and the QC
            # figures all describe the same set of low-confidence patches.
            refined_df = refinement.get_refined_patch_locations()
            refinement.patch_locations_df = refined_df
            refined_df.to_csv(os.path.join(result_dir, "refined_patch_locations.csv"), index=False)

            number_patches = len(refined_df)

            for fraction in np.linspace(0.1, 0.9, n_qc_patches):
                patch_i = int(number_patches * fraction)
                refinement.visualize_refinement(patch_i, save_path=os.path.join(result_dir, f"refined_patch_{patch_i}.png"))
                refinement.visualize_mask_on_ct_overlay(patch_i, save_path=os.path.join(result_dir, f"overlay_patch_{patch_i}.png"))

            refinement.plot_delta_z_field(save_path=os.path.join(result_dir, "delta_z_field.png"))
            refinement.plot_delta_z_histogram(save_path=os.path.join(result_dir, "delta_z_histogram.png"))

            dz = refinement.delta_z.detach().cpu().numpy()
            low_conf = refined_df["low_confidence"].values
            self.sample.microct_volumes[key].update_params(
                {
                    "z_refinement": {
                        "delta_z_mean": float(dz.mean()),
                        "delta_z_std": float(dz.std()),
                        "delta_z_abs_mean": float(np.abs(dz).mean()),
                        "n_patches": int(len(patch_df)),
                        "ct_patch_size": ct_patch_size,
                        "global_z_reference": float(refinement.get_z_global_reference()),
                        "test_range": [int(refinement.z_search_above), int(refinement.z_search_below)],
                        "transform_model": list(refinement.transform_model),
                        "inplane_translation_bounds": list(refinement.inplane_translation_bounds),
                        "tx_abs_mean": float(np.abs(refined_df["tx"].values).mean()),
                        "ty_abs_mean": float(np.abs(refined_df["ty"].values).mean()),
                        "rz_abs_mean_deg": float(np.abs(refined_df["rz_deg"].values).mean()),
                        "scale_mean": float(refined_df["scale"].values.mean()),
                        "quality_score_median": float(np.median(refined_df["quality_score"].values)),
                        # PSR is the cross-sample comparable one: unlike quality_score_median it
                        # can be compared against other samples' runs.
                        "psr_median": float(np.median(refined_df["psr"].values)),
                        "psr_p10": float(np.percentile(refined_df["psr"].values, 10)),
                        "lncc_kernel_size": int(refinement.lncc_kernel_size),
                        "n_low_confidence": int(low_conf.sum()),
                    }
                },
                base_dict=self.sample.microct_volumes[key].params["registration"]["plane_to_volume"],
            )
            print(
                f"Patch refinement done for {key}: mean |Δz| = {np.abs(dz).mean():.2f} vox, "
                f"mean |t| = ({np.abs(refined_df['tx'].values).mean():.2f}, {np.abs(refined_df['ty'].values).mean():.2f}) vox "
                f"over {len(patch_df)} patches, {int(low_conf.sum())} flagged low-confidence."
            )

            self.sample.microct_volumes[key].set_patch_z_refinement(refinement)

            self.sample.microct_volumes[key].set_current_slide(int(np.round(dz.mean())))

        print("End H&E and microCT patch-level z-refinement.")

    def he_microct_ln_registration_preprocessing(self, key):
        if self.plane_to_volume:
            return

        # Reset the microCT volume
        self.sample.microct_volumes[key] = self.sample.microct_volume.get_individual_LN(key=key)
        # Set the microct slide
        self.sample.microct_volumes[key].set_current_slide(z_index=0)

        # Get the microct resolution to load the higher H&E level the closest to the microCT resolution
        resolution_um = np.array(self.sample.microct_volumes[key].data.GetSpacing()[:2]) * 1e3
        # Get the individual H&E LN
        self.sample.he_slides[key] = self.sample.he_slide.get_individual_LN(key, resolution_um)

        # Segmentation: Otsu rather than annotation-based to get help from little objects in the background for registration
        self.sample.he_slides[key].data = self.sample.he_slides[key].otsu_segmentation()

        if (
            self.raw_he_ln
            and "rotation" in self.sample.he_slides[key].params["registration"].keys()
            and self.sample.he_slides[key].params["registration"]["rotation"]["angle"] != 0
        ):
            print("Rotating H&E LN {} by 90 degrees.".format(key))
            self.sample.he_slides[key].data = self.sample.he_slides[key].rotate(
                clockwise=self.sample.he_slides[key].params["registration"]["rotation"]["clockwise"]
            )

        # TODO: Segmentation is not needed for the microCT LN, it tends to work better without, escpecially if artifacts
        if self.ln_microct_segmentation_2d:
            he_np = sitk.GetArrayFromImage(self.sample.he_slides[key].data)
            fraction_ln_slide_0 = (he_np == 0).sum() / he_np.size
            del he_np
            print("Percentage of background in H&E slide {}: {:.2f}%".format(key, fraction_ln_slide_0 * 100))
            self.sample.microct_volumes[key].current_slide.segmentation(fraction_slide_0=fraction_ln_slide_0)

        # Histogram matching
        self.sample.microct_volumes[key].current_slide.data = self.sample.microct_volumes[key].current_slide.histogram_matching(
            reference_data=self.sample.he_slides[key].data, number_of_histogram_levels=256, number_of_match_points=10
        )

    def he_microct_ln_registration_pipeline(self, z_refinement_kwargs=dict()):
        print("Start H&E and microCT lymph node registration.")

        margin_factor = 0.1 if self.raw_he_ln else 0.3
        self.sample.microct_volume.extract_individual_LN(
            he_slide=self.sample.he_slide, save=False, margin_factor=margin_factor, apply_on_raw_he_slide=self.raw_he_ln
        )

        assert (
            not (self.raw_he_ln) == self.sample.he_slide.registered
        ), "raw_he_ln = self.sample.he_slide.registered, which is not expected. Please check the parameters and the registration status of the H&E slide."

        main_saving_dir = os.path.join(self.sample.result_folder, "registration")
        main_saving_dir = os.path.join(main_saving_dir, "pipeline")

        if self.plane_to_volume:
            start_time = time.time()
            with self._stage("he_microct_ln_plane_to_volume"):
                self.he_microct_ln_2d_to_3d_registration_pipeline()
            end_time = time.time()
            print("Time for H&E and microCT lymph node 2D to 3D registration: {:.2f} seconds".format(end_time - start_time))

        # Iterate over the individual lymph nodes
        for key, _ in self.sample.microct_volume.params["lymph_nodes"].items():
            print("Start registration for {}.".format(key))
            self.he_microct_ln_registration_preprocessing(key=key)

            # moving_img_fixed_img
            saving_dir = os.path.join(
                main_saving_dir, self.sample.he_slides[key].type_str + "_" + self.sample.microct_volumes[key].type_str
            )
            os.makedirs(saving_dir, exist_ok=True)

            with self._stage("he_microct_ln_affine_deformable", ln=key):
                _, _, padding_info = self.sample.he_slides[key].registration_instance_optimization(
                    self.sample.microct_volumes[key].current_slide.data,
                    initial_guess=False,  # Already aligned thanks to block registration
                    only_affine=self.only_affine,
                    resolutions=None,
                    apply_to_high_res=True,  # TODO: Not sure if this is needed: yes for patches extraction with tiatoolbox mask --> maybe done with annotation only
                    saving_dir=saving_dir,
                    padding=np.min if self.ln_microct_segmentation_2d else np.median,
                    affine_init_matrix=self.wb_affine_matrix_init.clone()
                    if (self.raw_he_ln and not self.sample.he_slide.registered)
                    else None,
                    affine_epochs=500,
                    deformable_epochs=350,
                    annotation_warp_mode=self.he_annotation_warp_mode,
                    deformable_kwargs={
                        "control_point_spacing_um": 1000,
                        "resolutions": [(0, 0.2), (200, 0.4), (300, 0.6)],
                        "apply_blur": False,
                        "loss_name": "mi",
                        "loss_args": {"num_bins": 23},
                        "reg_loss_name": "bending",
                        "reg_loss_args": {"normalize": True},
                        "reg_loss_coeff": 5.0,
                        "add_lncc_loss": False,
                        "lr": 1e-3,
                    },
                    save_color_plot=self.save_color_plot,
                    set_warped_data=self.z_refinement,
                )

            self.sample.microct_volumes[key].current_slide.update_params(
                {
                    "input_shape": padding_info["fixed_input_shape"],
                    "final_shape": list(padding_info["final_shape"]),
                    "padding": padding_info["fixed_pad"],
                    "fixed_modality": self.sample.microct_volumes[key].type_str,
                    "moving_modality": self.sample.he_slides[key].type_str,
                },
                base_dict=self.sample.microct_volumes[key].current_slide.params["registration"],
            )
            self.sample.he_slides[key].update_params(
                {
                    "input_shape": padding_info["moving_input_shape"],
                    "final_shape": list(padding_info["final_shape"]),
                    "padding": padding_info["moving_pad"],
                    "fixed_modality": self.sample.microct_volumes[key].type_str,
                    "moving_modality": self.sample.he_slides[key].type_str,
                },
                base_dict=self.sample.he_slides[key].params["registration"],
            )

            # Set the padding to the microCT volume
            self.sample.microct_volumes[key].verify_padding_2d(do_pad=False)
            # Reset Microct without preprocessing and padding
            self.sample.microct_volumes[key] = self.sample.microct_volume.get_individual_LN(key=key)
            self.sample.microct_volumes[key].set_current_slide(z_index=0)

        if self.z_refinement:
            start_time = time.time()
            with self._stage("he_microct_patch_refinement"):
                self.he_microct_ln_patch_z_refinement_pipeline(**z_refinement_kwargs)
            # self.he_microct_ln_deformable_plane_to_vol(**z_refinement_kwargs)
            end_time = time.time()
            print("Time for H&E and microCT patch-level z-refinement: {:.2f} seconds".format(end_time - start_time))

        print("End H&E and microCT lymph node registration.")

    def get_lsfm_microct_z_offset(self, key):
        """Slices the micro-CT lymph node of the LSFM registration starts above the shared one.

        The shared z_min is the H&E plane, which the H&E stages and the patches are expressed from, but
        the block surface above a node is tilted and that flat cut drops the tissue of its upper side,
        which the LSFM volume holds. The LSFM stage starts the node at the block surface instead. The
        height is computed once and saved, so a rerun crops the same volume.
        """
        bbox = self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]
        if "z_min_lsfm" not in bbox:
            z_min_lsfm = self.sample.microct_volume.get_block_surface_z_min(key)
            print("LSFM micro-CT z min for {}: block surface at {} instead of the H&E plane at {}.".format(key, z_min_lsfm, bbox["z_min"]))
            self.sample.microct_volume.update_params({"z_min_lsfm": z_min_lsfm}, base_dict=bbox)
        return int(bbox["z_min"] - bbox["z_min_lsfm"])

    def extract_lsfm_microct_ln(self, key, wb_microct_padded=True):
        """Extract the micro-CT lymph node of the LSFM registration, from the block surface to below its z_max.

        Args:
            key (str): The lymph node.
            wb_microct_padded (bool, optional): Whether the block volume is still padded from its H&E registration.
                Defaults to True.

        Returns:
            tuple: Slices the lymph node starts above the H&E plane, and the crop settings saved with it.
        """
        z_offset = self.get_lsfm_microct_z_offset(key)
        self.sample.microct_volumes[key], z_min, z_max = self.sample.microct_volume.get_individual_LN(
            key=key, delete_pad=not (wb_microct_padded), crop_z_range=False
        )
        z_start = max(0, z_min - z_offset)
        # The shared z_max is the smoothed tissue mask plus 25 slices, which can end on the tissue.
        z_spacing_um = self.sample.microct_volume.data.GetSpacing()[2] * 1e3
        z_extension = int(round(LSFM_MICROCT_CROP["z_max_extension_um"] / z_spacing_um))
        z_end = min(self.sample.microct_volumes[key].data.GetSize()[2], z_max + z_extension)
        self.sample.microct_volumes[key].data = self.sample.microct_volumes[key].data[:, :, z_start:z_end]
        z_offset = z_min - z_start

        # The background crop saved by a previous run is relative to the volume and settings it was computed with.
        ln_params = self.sample.microct_volumes[key].params
        crop_settings = dict(LSFM_MICROCT_CROP, z_offset=z_offset, z_end=z_end)
        if ln_params.get("registration", {}).get("lsfm_crop") != crop_settings:
            print("Micro-CT lymph node {} cropped with new settings {}, its background crop is computed again.".format(key, crop_settings))
            ln_params.pop("crop", None)
        return z_offset, crop_settings

    def microct_lsfm_ln_registration_preprocessing(self, key, lsfm_sitk_path=None, wb_microct_padded=True):
        z_offset, crop_settings = self.extract_lsfm_microct_ln(key, wb_microct_padded=wb_microct_padded)

        # Take the slice in the volume with the most tissue and the closest to the H&E
        bbox = self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]
        mid_z_index = z_offset + ((bbox["z_min_preprocessing"] - bbox["z_min"]) if self.plane_to_volume else 0)
        non_seg_ct = self.sample.microct_volumes[key].registration_preprocessing(
            mid_z_index=mid_z_index,
            crop_gaussian_sigma=LSFM_MICROCT_CROP["gaussian_sigma"],
            crop_margin=LSFM_MICROCT_CROP["margin"],
        )
        self.sample.microct_volumes[key].update_params(
            {"lsfm_z_offset": z_offset, "lsfm_crop": crop_settings},
            base_dict=self.sample.microct_volumes[key].params.setdefault("registration", {}),
        )

        # TODO: Only for debugging
        if lsfm_sitk_path is not None:
            self.sample.lsfm_volumes[key].set_data(lsfm_sitk_path)

        non_seg_lsfm = self.sample.lsfm_volumes[key].registration_preprocessing(
            target_spacing=self.sample.microct_volumes[key].data.GetSpacing()
        )

        if not self.segment_lsfm_microct:
            self.sample.lsfm_volumes[key].data = non_seg_lsfm
            self.sample.microct_volumes[key].data = non_seg_ct

        return non_seg_ct, non_seg_lsfm

    def save_lsfm_evaluation_inputs(self, key, saving_dir, lsfm_data, lsfm_tissue, padding_info, affine_matrix, shrink=2):
        """Save what scripts/registration/evaluate_lsfm_registration.py needs to score the runs of a folder, see
        hist3d.registration.lsfm_evaluation. Each file is only written once.

        Args:
            key (str): The lymph node.
            saving_dir (str): The folder of the affine and deformable runs.
            lsfm_data (sitk.Image): The LSFM volume, permuted like the moving volume of the registration.
            lsfm_tissue (sitk.Image): Its segmentation, the LSFM node set to 0 outside.
            padding_info (dict): The padding of the registration.
            affine_matrix (torch.Tensor): The affine, (1, 3, 4) in the normalized coordinates of the padding.
            shrink (int, optional): Shrink factor of the saved volumes. Defaults to 2.
        """
        microct_volume = self.sample.microct_volume
        bbox = microct_volume.params["lymph_nodes"][key]["bounding_box"]
        region_path = lsfm_evaluation.region_path_of(saving_dir, key)
        if not os.path.exists(region_path):
            lsfm_evaluation.save_microct_region(region_path, microct_volume.data, bbox, shrink=shrink)

        inputs_path = os.path.join(saving_dir, lsfm_evaluation.INPUTS_FILE)
        if os.path.exists(inputs_path):
            return
        crop = self.sample.microct_volumes[key].params["crop"]["bounding_box"]
        z_start = bbox["z_min"] - self.sample.microct_volumes[key].params["registration"]["lsfm_z_offset"]
        lsfm_evaluation.save_evaluation_inputs(
            inputs_path,
            lsfm_data,
            lsfm_tissue,
            fixed_origin_zyx=[z_start + crop["z_min"], bbox["y_min"] + crop["y_min"], bbox["x_min"] + crop["x_min"]],
            padding_info=padding_info,
            affine_matrix=affine_matrix,
            spacing_um=microct_volume.data.GetSpacing()[2] * 1e3,
            shrink=shrink,
        )

    def get_lsfm_saving_dir(self, key):
        """Folder of the affine and deformable runs of a lymph node."""
        saving_dir = os.path.join(
            self.sample.result_folder,
            "registration",
            "pipeline",
            self.sample.lsfm_volumes[key].type_str + "_" + self.sample.microct_volumes[key].type_str,
        )
        os.makedirs(saving_dir, exist_ok=True)
        return saving_dir

    def lsfm_affine_registration(self, key, saving_dir, resolutions):
        """Initial alignment and affine registration of the LSFM lymph node onto its micro-CT one.

        Returns:
            tuple: The affine registration and the padding of the pair.
        """
        affine_reg, _, padding_info = self.sample.lsfm_volumes[key].registration_instance_optimization(
            fixed_data=self.sample.microct_volumes[key].data,
            initial_guess=True,
            only_affine=True,
            affine_epochs=500,
            resolutions=cap_resolution_schedule(
                resolutions,
                self.sample.microct_volumes[key].data.GetSize(),
                self.sample.lsfm_volumes[key].data.GetSize(),
                self.lsfm_max_voxels,
            ),
            saving_dir=saving_dir,
            initial_guess_kwargs={
                "method": lsfm_initial_guess_method_of(self.lsfm_initial_guess_method, self.sample.lsfm_volumes[key].name)
            },
            affine_kwargs={
                "similarity_bounds": self.lsfm_affine_similarity_bounds,
                "max_anisotropy": self.lsfm_affine_max_anisotropy,
            },
        )
        return affine_reg, padding_info

    def set_lsfm_deformable_volumes(self, key, saving_dir, non_seg_ct, non_seg_lsfm, affine_reg, padding_info):
        """After the affine on the segmented volumes: save the evaluation inputs and set the volumes of the deformable."""
        # The initial alignment permuted the axes of the segmented LSFM, not of the whole one.
        perm = self.sample.lsfm_volumes[key].get_permutation_order()
        if perm != [0, 1, 2]:
            print("Permutation of axes found: {}".format(perm))
            non_seg_lsfm = self.sample.lsfm_volumes[key].permute_axes([int(i) for i in perm], img=non_seg_lsfm)
        self.save_lsfm_evaluation_inputs(
            key,
            saving_dir,
            lsfm_data=non_seg_lsfm,
            lsfm_tissue=self.sample.lsfm_volumes[key].data,
            padding_info=padding_info,
            affine_matrix=affine_reg.get_final_affine_matrix(),
        )

        # For deformable registration, better non segmented data, unless the tissue around the node,
        # which moved during the deparaffinization, is in the crop.
        if not self.lsfm_deformable_segmented:
            self.sample.lsfm_volumes[key].data = non_seg_lsfm
            self.sample.microct_volumes[key].data = non_seg_ct

    def lsfm_deformable_registration(self, key, saving_dir, affine_reg, padding_info):
        """Deformable registration of the LSFM lymph node from its affine, with the settings of lsfm_deformable_kwargs."""
        if self.lsfm_node_only:
            # Keep the largest tissue component of both segmented volumes, so the outline losses compare the lymph nodes alone.
            self.sample.lsfm_volumes[key].data = keep_largest_tissue_component(self.sample.lsfm_volumes[key].data)
            self.sample.microct_volumes[key].data = keep_largest_tissue_component(self.sample.microct_volumes[key].data)
        self.sample.lsfm_volumes[key].deformable_registration_instance_optimization(
            self.sample.microct_volumes[key].data,
            affine_matrix=affine_reg.get_final_affine_matrix(),
            saving_dir=saving_dir,
            # Read the sizes again, the LSFM axes may have been permuted since the affine.
            resolutions=cap_resolution_schedule(
                [(0, 0.2), (200, 0.4), (300, 0.6)],
                self.sample.microct_volumes[key].data.GetSize(),
                self.sample.lsfm_volumes[key].data.GetSize(),
                self.lsfm_max_voxels,
            ),
            **self.lsfm_deformable_kwargs,
        )
        lsfm_evaluation.save_padded_shape(os.path.join(saving_dir, self.lsfm_deformable_kwargs["name"]), padding_info["final_shape"])

    def save_lsfm_registration_padding(self, key, padding_info):
        """Save the padding of the LSFM / micro-CT pair in the params of both lymph nodes."""
        self.sample.microct_volumes[key].update_params(
            {
                "input_shape": padding_info["fixed_input_shape"],
                "final_shape": list(padding_info["final_shape"]),
                "padding": padding_info["fixed_pad"],
                "fixed_modality": self.sample.microct_volumes[key].type_str,
                "moving_modality": self.sample.lsfm_volumes[key].type_str,
            },
            base_dict=self.sample.microct_volumes[key].params["registration"],
        )
        self.sample.lsfm_volumes[key].update_params(
            {
                "input_shape": padding_info["moving_input_shape"],
                "final_shape": list(padding_info["final_shape"]),
                "padding": padding_info["moving_pad"],
                "fixed_modality": self.sample.microct_volumes[key].type_str,
                "moving_modality": self.sample.lsfm_volumes[key].type_str,
            },
            base_dict=self.sample.lsfm_volumes[key].params["registration"],
        )

    def microct_lsfm_ln_registration_pipeline(self, resolutions=[(0, 0.1), (250, 0.25), (450, 0.5)]):
        print("Start microCT and LSFM lymph node registration.")
        if not self.only_affine and self.lsfm_deformable_segmented and not self.segment_lsfm_microct:
            raise ValueError("The segmented LSFM deformable needs segment_lsfm_microct, there is no segmented volume otherwise.")

        # A single LSFM volume can hold several lymph nodes, and some of them may have been
        # discarded on the H&E / micro-CT side, so only register the ones that reached this point.
        microct_lymph_nodes = self.sample.microct_volume.params.get("lymph_nodes", {})

        # Iterate over the individual lymph nodes
        for key, _ in self.sample.lsfm_volumes.items():
            if key not in microct_lymph_nodes:
                warnings.warn("No micro-CT lymph node {} to register the LSFM volume with. Skipping it.".format(key))
                continue

            print("Start registration for {}.".format(key))
            self.sample.lsfm_volumes[key].check_registration_channel()
            with self._stage("lsfm_microct_preprocessing", ln=key):
                non_seg_ct, non_seg_lsfm = self.microct_lsfm_ln_registration_preprocessing(key=key)

            saving_dir = self.get_lsfm_saving_dir(key)
            # Initial orientation search and affine registration
            with self._stage("lsfm_microct_initial_affine", ln=key):
                affine_reg, padding_info = self.lsfm_affine_registration(key, saving_dir, resolutions)
            if self.segment_lsfm_microct:
                self.set_lsfm_deformable_volumes(key, saving_dir, non_seg_ct, non_seg_lsfm, affine_reg, padding_info)
            if not self.only_affine:
                with self._stage("lsfm_microct_deformable", ln=key):
                    self.lsfm_deformable_registration(key, saving_dir, affine_reg, padding_info)
            self.save_lsfm_registration_padding(key, padding_info)

            self.sample.lsfm_volumes[key].adapt_padding_to_high_res()

            # Reset Microct without preprocessing and padding
            self.sample.microct_volumes[key] = self.sample.microct_volume.get_individual_LN(key=key)
            self.sample.microct_volumes[key].set_current_slide(z_index=0)

        print("End microCT and LSFM lymph node registration.")
