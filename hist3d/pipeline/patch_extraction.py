import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import SimpleITK as sitk

from hist3d.helper.utils import save_json


class PatchExtractionPipeline:
    def __init__(
        self,
        sample,
        he_patch_size_um=1200.0,
        he_patch_size=750,
        ct_patch_size_in_he_patches=1,
        full_size_z=True,
        ct_patch_overlap=True,
        fraction_of_he_patches_in_ct_threshold=1,
        level=0,
        min_mask_ratio=0.3,
        stride=2500 // 2,
        patch_overlap=0.5,
        exclude_implausible_deformation=True,
    ):
        """Do the patch extraction pipeline for one sample. It extracts aligned patches between modalities and save the coordinates as a csv.
        You can also add some extra features computation to this pipeline.

        The patch grid is laid out in the *registered* H&E pixel frame, whose pixel size is the raw
        scan mpp times 2**save_from_pyramid_level. That save level only quantises the scan resolution
        onto a power-of-two grid, so it lands on ~0.40 um/px for 0.10 and 0.20 um/px scans but on
        ~0.485 um/px for 0.2425 um/px scans. A patch size given in *pixels* therefore covers a
        scanner-dependent field of view (2500 px = 1003 um, 998 um or 1213 um across this cohort),
        which is a 21% scale confound perfectly correlated with the block, i.e. with the split group.
        Give the size in micrometres instead and the pixel count is derived per slide.

        Args:
            sample (Sample): Sample instance from hist3d.sample.
            he_patch_size_um (float, optional): Physical patch side in micrometres. The H&E pixel size
                of the grid is derived per slide so every patch covers the same tissue extent. Set to
                None to fall back to the fixed pixel grid of ``he_patch_size``. Defaults to 1000.0.
            he_patch_size (int, optional): H&E patch size in registered-slide pixels, used only when
                ``he_patch_size_um`` is None. Defaults to 2500.
            ct_patch_size_in_he_patches (int, optional): Number of H&E patches length in a CT patch length. Defaults to 3.
            full_size_z (bool, optional): If we use the full size in Z dimension. Defaults to True.
            ct_patch_overlap (bool, optional): If we use overlapping patches in CT. Defaults to False.
            fraction_of_he_patches_in_ct_threshold (float, optional): Threshold for the fraction of H&E patches in a CT patch to decide if we keep the CT patch or not. Defaults to 1/3.
            level (int, optional): Pyramid level to use for patch extraction. Defaults to 0.
            min_mask_ratio (float, optional): Minimum mask ratio to consider a patch valid. Defaults to 0.3.
            stride (int, optional): Stride in registered-slide pixels, used only when ``he_patch_size_um`` is None. Defaults to he_patch_size // 2.
            patch_overlap (float, optional): Fraction of a patch shared with its neighbour, used to
                derive the stride when ``he_patch_size_um`` is set. Defaults to 0.5.
            exclude_implausible_deformation (bool, optional): Skip the lymph nodes whose deformable H&E–micro-CT
                field folds inside the lymph node, as flagged by the registration QC (see
                hist3d.registration.stage_qc.deformable_qc): their H&E section does not match the micro-CT,
                typically because part of the lymph node was lost at microtomy. Defaults to True.
        """
        self.sample = sample
        self.he_patch_size_um = he_patch_size_um
        self.he_patch_size = he_patch_size
        self.ct_patch_size_in_he_patches = ct_patch_size_in_he_patches
        self.full_size_z = full_size_z
        self.ct_patch_overlap = ct_patch_overlap
        self.he_patches_number_threshold = fraction_of_he_patches_in_ct_threshold * self.ct_patch_size_in_he_patches**2

        self.level = level
        self.min_mask_ratio = min_mask_ratio
        self.stride = stride
        self.patch_overlap = patch_overlap
        self.exclude_implausible_deformation = exclude_implausible_deformation

        # Pixel grid actually used per lymph node; filled in by patches_features_extraction because
        # it depends on the pixel size of the registered slide.
        self.he_patch_size_per_ln = dict()

    def he_grid_in_pixels(self, ln_key):
        """Patch side and stride, in registered-slide pixels, for one lymph node.

        Args:
            ln_key (str): Key of the lymph node.

        Returns:
            tuple: ``(he_patch_size, stride)`` in registered-slide pixels.
        """
        if self.he_patch_size_um is None:
            return self.he_patch_size, self.stride

        # Same mpp as the one feeding downsampling_factor below, so the H&E and micro-CT patch sizes
        # stay two views of one physical extent rather than two independent roundings.
        mpp = float(np.mean(self.sample.he_slides[ln_key].slide.info.mpp[:2]))
        he_patch_size = int(round(self.he_patch_size_um / mpp))
        stride = max(1, int(round(he_patch_size * (1.0 - self.patch_overlap))))
        return he_patch_size, stride

    def patches_features_extraction(self):
        start_time = time.time()

        self.all_patch_locations = []
        self.all_patches_info = dict()

        if "padding" in self.sample.microct_volume.params["registration"].keys():
            padding_whole_block = self.sample.microct_volume.params["registration"]["padding"]
        else:
            padding_whole_block = [[0, 0], [0, 0], [0, 0]]

        if self.he_patch_size_um is None:
            self.main_result_folder = "patches_features/{}_{}".format(self.he_patch_size, self.ct_patch_size_in_he_patches)
        else:
            self.main_result_folder = "patches_features/{:g}um_{}".format(self.he_patch_size_um, self.ct_patch_size_in_he_patches)

        self.excluded_lymph_nodes = self.lymph_nodes_to_exclude()

        for key, _ in self.sample.microct_volume.params["lymph_nodes"].items():
            if key in self.excluded_lymph_nodes:
                print("Skip lymph node {} of {}: {}.".format(key, self.sample.sample_name, self.excluded_lymph_nodes[key]))
                continue
            print("Start features pipeline for sample {}, lymph node {}.".format(self.sample.sample_name, key))

            result_folder = os.path.join(self.main_result_folder, "{}".format(key))

            if (
                len(self.sample.he_slides[key].params["registration"].keys()) == 0
            ):  # Is it really necessary ? Yes we need padding information
                raise Exception("Do registration before computing features.")

            he_patch_size, stride = self.he_grid_in_pixels(key)
            self.he_patch_size_per_ln[key] = he_patch_size
            if self.he_patch_size_um is not None:
                mpp_registered = float(np.mean(self.sample.he_slides[key].slide.info.mpp[:2]))
                print(
                    "Patch grid for {}: {} px at {:.4f} um/px = {:.1f} um (stride {} px).".format(
                        key, he_patch_size, mpp_registered, he_patch_size * mpp_registered, stride
                    )
                )

            print("Start to compute H&E features.")
            # HE slide padding is already done in the high res wrapper
            self.sample.he_slides[key].result_folder = os.path.join(self.sample.result_folder, result_folder)
            os.makedirs(self.sample.he_slides[key].result_folder, exist_ok=True)
            self.sample.he_slides[key].patches_features_pipeline(
                patch_size=he_patch_size,
                result_folder=None,
                level=self.level,
                min_mask_ratio=self.min_mask_ratio,
                stride=stride,
            )

            he_patch_df = self.sample.he_slides[key].patch_extractor.locations_df.copy()
            # Not need the rest of the info because it concerns only the H&E patches
            if "annotation" in he_patch_df.columns:
                he_patch_df = he_patch_df[["x", "y", "annotation"]]
            else:
                he_patch_df = he_patch_df[["x", "y"]]

            print("Start to compute microCT features.")
            # No need to filter discarded slide because of microct.get_optimal_z_patches
            # No need to rescale intensity because of preprocess_intensity at the loading time

            # tialtoolbox/openslide have the same order of the axis as SimpleITK (width, height, depth) = (x, y, z)
            downsampling_factor = (
                np.array(self.sample.microct_volumes[key].data.GetSpacing()[:2]) * 1e3 / self.sample.he_slides[key].slide.info.mpp[:2]
            ).mean()

            if self.sample.he_slides[key].debug:
                self.sample.plot_he_ct_img(with_landmarks=False, whole_he_slide=True, ln_key=key)

            self.sample.microct_volumes[key].result_folder = os.path.join(self.sample.result_folder, result_folder)
            self.sample.microct_volumes[key].patches_features_pipeline(
                he_patch_df,
                downsampling_factor,
                he_patch_size,
                self.ct_patch_size_in_he_patches,
                no_overlap=not (self.ct_patch_overlap),
                full_size_z=self.full_size_z,
                result_folder=None,
            )

            bbox_whole_block = self.sample.microct_volume.params["lymph_nodes"][key]["bounding_box"]
            self.sample.microct_volumes[key].convert_to_whole_block_coord(bbox_whole_block, padding_whole_block)
            self.sample.microct_volumes[key].save_patch_locations()

            if key in self.sample.lsfm_volumes.keys():
                print("Add LSFM features to microct patch locations.")
                spacing_he = self.sample.he_slide.slide.info.mpp[::-1].mean()
                self.sample.microct_volumes[key].patch_locations, self.sample.microct_volumes[key].patches_info = self.sample.lsfm_volumes[
                    key
                ].set_patch_location_from_ct(microct_ln=self.sample.microct_volumes[key], spacing_he=spacing_he, scale_ind=1)
                self.sample.microct_volumes[key].save_patch_locations()

            if self.sample.he_slides[key].annotation is not None:
                print("Add annotation to microct patch locations.")
                self.sample.microct_volumes[key].patch_locations = self.sample.he_slides[key].add_annotation_to_df(
                    df=self.sample.microct_volumes[key].patch_locations, patch_size=he_patch_size * self.ct_patch_size_in_he_patches
                )
                self.sample.microct_volumes[key].save_patch_locations()

            self.visualize_patches_extraction(
                ln_key=key, saving_path=os.path.join(self.sample.result_folder, result_folder, "patches_visualization_{}.pdf".format(key))
            )

            self.all_patch_locations.append(self.sample.microct_volumes[key].patch_locations)

            # Shallow merge; right dict wins on key conflicts
            self.all_patches_info = self.all_patches_info | self.sample.microct_volumes[key].patches_info

            # Put back the result folder to the sample level
            self.sample.he_slides[key].result_folder = self.sample.result_folder
            self.sample.microct_volumes[key].result_folder = self.sample.result_folder

            print("End features pipeline for lymph node {}.".format(key))

        self._put_all_patches_in_one_csv()
        self._save_all_patches_info_in_one_json()

        if self.sample.he_slide.debug:
            self.annotation_fraction_per_patch_distribution()

        print("End features pipeline for sample {}.".format(self.sample.sample_name))
        end_time = time.time()
        print("Time for patch extraction: {:.2f} seconds".format(end_time - start_time))

    def lymph_nodes_to_exclude(self):
        """Lymph nodes to skip, with the reason, from the registration QC of the sample.

        Returns:
            dict: lymph node key -> reason.

        Raises:
            RuntimeError: The QC table is missing or out of date, typically because the QC failed: which lymph
                nodes to skip is then unknown. Fix and rerun Sample.registration_qc, or pass
                ``exclude_implausible_deformation=False`` to extract every lymph node.
        """
        if not self.exclude_implausible_deformation:
            return {}
        # Imported here: the QC module imports the image classes, which import this pipeline
        from hist3d.registration.stage_qc import (
            DEFORMATION_FLAG,
            deformation_qc_problem,
            implausibly_deformed_lymph_nodes,
        )

        problem = deformation_qc_problem(self.sample.result_folder)
        if problem is not None:
            raise RuntimeError(
                "Patch extraction of {} stopped: {}. Fix and rerun Sample.registration_qc, or pass "
                "exclude_implausible_deformation=False to extract every lymph node.".format(self.sample.sample_name, problem)
            )
        flagged = implausibly_deformed_lymph_nodes(self.sample.result_folder)
        return {key: "deformable H&E–micro-CT field folds inside the lymph node ({})".format(DEFORMATION_FLAG) for key in flagged}

    def _put_all_patches_in_one_csv(self):
        print("Save all patch locations in one csv file.")
        save_json(self.excluded_lymph_nodes, os.path.join(self.sample.result_folder, self.main_result_folder, "excluded_lymph_nodes.json"))
        if not self.all_patch_locations:
            raise ValueError("No lymph node of {} left to extract patches from.".format(self.sample.sample_name))
        self.all_patch_locations = pd.concat(self.all_patch_locations, ignore_index=True)

        self.all_patch_locations["sample_name"] = self.sample.sample_name

        # Keep only microct patches that cover at least one third of the corresponding he patches
        self.all_patch_locations = self.all_patch_locations[
            self.all_patch_locations["he_patches_number"] >= self.he_patches_number_threshold
        ]

        path = os.path.join(self.sample.result_folder, self.main_result_folder, "all_patch_locations.csv")
        self.all_patch_locations.to_csv(path, index=False)
        print("Save all patch locations to {}.".format(path))

    def _save_all_patches_info_in_one_json(self):
        print("Save all patch information in one json file.")
        path = os.path.join(self.sample.result_folder, self.main_result_folder, "patch_infos.json")
        save_json(self.all_patches_info, path)

    def annotation_fraction_per_patch_distribution(self, ln_key=None):
        if "annotation" not in self.all_patch_locations.columns:
            raise Exception("No annotation in the patch locations dataframe. Cannot plot the distribution.")

        if ln_key is not None:
            df_plot = self.all_patch_locations[self.all_patch_locations["ln_key"] == ln_key]
        else:
            df_plot = self.all_patch_locations

        annot_keys = df_plot["annotation"].iloc[0].keys()
        expanded_cols = pd.json_normalize(df_plot["annotation"])
        df_plot = pd.concat([df_plot.drop("annotation", axis=1), expanded_cols], axis=1)

        fig, ax = plt.subplots(ncols=4, nrows=2, layout="constrained", figsize=(15, 8))
        ax = ax.reshape(-1)

        for i, key in enumerate(annot_keys):
            df_plot[key].hist(bins=50, ax=ax[i])
            ax[i].set_title("{}".format(key))
        fig.suptitle("Distribution of fraction of annotation from each extracted patch")
        plt.show()

    def matched_plane_z_index(self, ln_key):
        """A Z index in the micro-CT volume of ``ln_key`` that lands on the H&E-matched plane.

        The plane is oblique so no slice is exactly it, and the figure only needs one that shows the
        tissue: the median of the per-patch Z does that. Those Z (``z_refinement`` when the patch
        z-refinement ran, otherwise the ``z_plane_*`` corners) are written in the *full* lymph-node Z
        frame, the same frame as the bounding box. The volume, on the other hand, is left by the
        registration pipeline either cropped to that bounding box or spanning the full block Z range
        (the z-refinement step reloads it with ``crop_z_range=False``), so the offset between the two is
        picked from the volume depth. Getting that offset wrong is what put the old figure on an empty
        paraffin slice near the top of the block.

        Args:
            ln_key (str): Key of the lymph node.

        Returns:
            int: Z index into ``self.sample.microct_volumes[ln_key].data``.
        """
        volume = self.sample.microct_volumes[ln_key]
        depth = volume.data.GetSize()[2]
        patch_locations = volume.patch_locations

        if "z_refinement" in patch_locations.columns:
            z_cols = ["z_refinement"]
        else:
            z_cols = [c for c in ("z_plane_tl", "z_plane_tr", "z_plane_br", "z_plane_bl") if c in patch_locations.columns]

        z_plane = np.nanmedian(patch_locations[z_cols].to_numpy(dtype=float)) if z_cols and len(patch_locations) > 0 else np.nan
        if not np.isfinite(z_plane):
            # Without a plane-to-volume registration the volume already starts at the matched slide.
            return 0

        bbox = self.sample.microct_volume.params["lymph_nodes"][ln_key]["bounding_box"]
        z_origin = bbox["z_min"] if depth == bbox["z_max"] - bbox["z_min"] else 0

        # The refinement can push the plane a few slices past the crop decided before it; the nearest
        # slice in range is close enough for a visualization.
        return int(np.clip(round(z_plane - z_origin), 0, depth - 1))

    def visualize_patches_extraction(self, ln_key, saving_path=None):
        if self.sample.microct_volumes[ln_key].patch_locations is None or self.sample.he_slides[ln_key].patch_extractor is None:
            raise Exception("No patches were extracted. Please run the patches_extraction_pipeline first.")

        # Show the slice the H&E was matched to, so the patches are overlaid on the plane they come from
        ind = self.matched_plane_z_index(ln_key)
        self.sample.microct_volumes[ln_key].set_current_slide(ind)

        scale_factor = (
            self.sample.microct_volumes[ln_key].current_slide.data.GetSize()
            / self.sample.he_slides[ln_key].slide.slide_dimensions(0, units="level")
        ).mean()

        # ``x``/``y`` are the top-left corner of a patch, so plotting them straight makes the cloud
        # look shifted up-left by half a patch against the tissue. Both panels are in micro-CT pixels,
        # so both offsets are half a patch length there.
        half_he_patch_in_ct = self.he_patch_size_per_ln.get(ln_key, self.he_patch_size) * scale_factor / 2
        half_ct_patch = self.sample.microct_volumes[ln_key].patches_info["ct_patch_size"] / 2

        he_locations = self.sample.he_slides[ln_key].patch_extractor.locations_df
        he_locations["x_ct"] = he_locations["x"] * scale_factor + half_he_patch_in_ct
        he_locations["y_ct"] = he_locations["y"] * scale_factor + half_he_patch_in_ct

        ct_locations = self.sample.microct_volumes[ln_key].patch_locations.copy()
        ct_locations["x_ct"] = ct_locations["x_ct"] + half_ct_patch
        ct_locations["y_ct"] = ct_locations["y_ct"] + half_ct_patch

        level = min(6, self.sample.he_slides[ln_key].slide.info.level_count - 2)
        slide_arr = self.sample.he_slides[ln_key].slide.slide_thumbnail(level, "level")
        slide_arr = cv2.resize(slide_arr, dsize=self.sample.microct_volumes[ln_key].current_slide.data.GetSize())

        microct_arr = sitk.GetArrayFromImage(self.sample.microct_volumes[ln_key].current_slide.data)

        fig, ax = plt.subplots(2, 2, figsize=(15, 10))

        ax[0, 0].imshow(slide_arr)
        sns.scatterplot(he_locations, x="x_ct", y="y_ct", s=20, linewidth=0, alpha=0.5, ax=ax[0, 0])
        ax[0, 0].set_title("H&E patch centres on HE slide")
        ax[0, 0].axis("off")

        ax[0, 1].imshow(microct_arr, cmap="grey")
        sns.scatterplot(he_locations, x="x_ct", y="y_ct", s=20, linewidth=0, alpha=0.5, ax=ax[0, 1])
        ax[0, 1].set_title("H&E patch centres on microCT slide")
        ax[0, 1].axis("off")

        ax[1, 0].imshow(slide_arr)
        sns.scatterplot(ct_locations, x="x_ct", y="y_ct", s=20, linewidth=0, alpha=0.5, ax=ax[1, 0])
        ax[1, 0].set_title("MicroCT patch centres on HE slide")
        ax[1, 0].axis("off")

        ax[1, 1].imshow(microct_arr, cmap="grey")
        sns.scatterplot(ct_locations, x="x_ct", y="y_ct", s=20, linewidth=0, alpha=0.5, ax=ax[1, 1])
        ax[1, 1].set_title("MicroCT patch centres on microCT slide")
        ax[1, 1].axis("off")

        fig.suptitle("Visualization of extracted patches for lymph node {}, microct slice {}".format(ln_key, ind))

        if saving_path is None:
            plt.show()
        else:
            plt.savefig(saving_path, bbox_inches="tight")
            plt.close()
            print("Save plot to {}.".format(saving_path))
