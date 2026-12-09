import os
import traceback

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from hist3d.helper.monitor import RESOURCES_FILE, ResourceMonitor, monitored
from hist3d.helper.utils import add_project_root
from hist3d.pipeline.patch_extraction import PatchExtractionPipeline
from hist3d.pipeline.preprocessing import PreprocessingPipeline
from hist3d.pipeline.registration import RegistrationPipeline

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


class Sample:
    def __init__(
        self,
        microct_volume,
        he_slide,
        lsfm_volumes,
        sample_name,
        patient_name,
        result_folder=add_project_root("results"),
        meta_data=dict(),
        landmark_files=None,
    ):
        self.microct_volume = microct_volume
        self.he_slide = he_slide
        self.lsfm_volumes = lsfm_volumes
        self.microct_volumes = dict()
        self.he_slides = dict()
        self.sample_name = sample_name
        self.patient_name = patient_name
        self.result_folder = result_folder
        os.makedirs(self.result_folder, exist_ok=True)
        self.meta_data = meta_data
        # Landmarks put to register H&E and micro-CT, from the database: {"he": {ln: QuPath file}, "microct": {ln: napari file}}
        self.landmark_files = landmark_files or {"he": {}, "microct": {}}

        # The raw inputs, kept for the quality control: the pipeline later points the H&E slide to its warped
        # copy and the micro-CT volume to a saved volume.
        # Set by full_pipeline(monitor_resources=True): time and memory of each stage, see hist3d.helper.monitor
        self.resource_monitor = None
        self.raw_he_path = he_slide.path if he_slide is not None else None
        annotation = getattr(he_slide, "annotation", None)
        self.raw_he_annotation_file = getattr(annotation, "geojson_path", None)
        self.raw_microct_path = microct_volume.path if microct_volume is not None else None
        self.raw_microct_spacing_um = (
            float(np.asarray(microct_volume.spacing)[0]) * 1e3
            if microct_volume is not None and microct_volume.spacing is not None
            else None
        )

        # TODO: is it the best way ?
        # Delete the registration parameters if not the same fixed modality as in the params is loaded in the sample
        if self.he_slide is not None and self.microct_volume is not None:
            self.he_slide.delete_registration_params(fixed_modality=self.microct_volume.type_str.replace("microct", "microct_slide"))

    def full_pipeline(
        self,
        delete_slide=True,
        only_affine=True,
        segment_lsfm_microct=True,
        ln_microct_segmentation_2d=True,
        raw_he_ln=False,
        reembedded_data=False,
        plane_to_volume=False,
        he_annotation_warp_mode="accurate",
        z_refinement=False,
        qc=True,
        qc_similarity=True,
        qc_landmark_dirs=None,
        monitor_resources=False,
    ):
        """Preprocessing, registration (with its QC) and patch extraction of the sample.

        With ``monitor_resources``, the wall time, CPU time, peak RAM and peak GPU memory of the whole pipeline and of
        each of its stages are written to ``<result_folder>/full_pipeline/resources.csv`` (see
        hist3d.helper.monitor.ResourceMonitor), also when the pipeline fails. Run one sample per process and per GPU
        for the values to be the sample's own.
        """
        if monitor_resources:
            self.resource_monitor = ResourceMonitor()
        try:
            with monitored(self.resource_monitor, "full_pipeline"):
                with monitored(self.resource_monitor, "preprocessing"):
                    self.preprocessing_pipeline(reset_data=True, reembedded_data=reembedded_data)
                self.registration_pipeline(
                    only_affine=only_affine,
                    segment_lsfm_microct=segment_lsfm_microct,
                    ln_microct_segmentation_2d=ln_microct_segmentation_2d,
                    raw_he_ln=raw_he_ln,
                    plane_to_volume=plane_to_volume,
                    he_annotation_warp_mode=he_annotation_warp_mode,
                    z_refinement=z_refinement,
                    qc=qc,
                    qc_similarity=qc_similarity,
                    qc_landmark_dirs=qc_landmark_dirs,
                )
                with monitored(self.resource_monitor, "patch_extraction"):
                    self.patches_extraction_pipeline()
                if delete_slide:
                    self.delete_saved_slide()
                self.microct_volume.reset_data()  # Get rid of the block padding from registration with H&E
        finally:
            if self.resource_monitor is not None:
                self.save_resources()

    def save_resources(self, path=None):
        """Write the stages measured by the resource monitor, by default to ``<result_folder>/full_pipeline/resources.csv``."""
        path = path or os.path.join(self.result_folder, "full_pipeline", RESOURCES_FILE)
        self.resource_monitor.save(
            path,
            sample=self.sample_name,
            n_lymph_nodes=len(self.microct_volume.params.get("lymph_nodes", {})) if self.microct_volume is not None else None,
            n_lsfm_volumes=len(self.lsfm_volumes),
            microct_spacing_um=self.raw_microct_spacing_um,
        )
        self.resource_monitor.close()
        print("Resources saved to {}.".format(path))

    def preprocessing_pipeline(
        self,
        downsampling_factor=None,
        volume_fraction_metric=1.0,
        segment_microct=False,
        add_sobel=False,
        dino_model_weights="facebook/dinov3-vits16plus-pretrain-lvd1689m",
        metric_weights={"radon": 0.3, "mi": 0.2, "ssim": 0.1, "dino_cls": 0.1, "dino_patches": 0.3},
        reset_data=False,
        agg_method="median",
        reembedded_data=False,
    ):
        if downsampling_factor is None:
            downsampling_factor = 7 if reembedded_data else 3
        preprocessing_pipeline = PreprocessingPipeline(
            sample=self,
            downsampling_factor=downsampling_factor,
            volume_fraction_metric=volume_fraction_metric,
            segment_microct=segment_microct,
            add_sobel=add_sobel,
            dino_model_weights=dino_model_weights,
            metric_weights=metric_weights,
            agg_method=agg_method,
            reembedded_data=reembedded_data,
        )
        preprocessing_pipeline.run(reset_data=reset_data)

    def registration_pipeline(
        self,
        only_affine=True,
        segment_lsfm_microct=True,
        ln_microct_segmentation_2d=True,
        raw_he_ln=False,
        plane_to_volume=False,
        he_annotation_warp_mode="accurate",
        z_refinement=False,
        qc=True,
        qc_similarity=True,
        qc_landmark_dirs=None,
    ):
        reg_pipeline = RegistrationPipeline(
            sample=self,
            only_affine=only_affine,
            segment_lsfm_microct=segment_lsfm_microct,
            ln_microct_segmentation_2d=ln_microct_segmentation_2d,
            raw_he_ln=raw_he_ln,
            plane_to_volume=plane_to_volume,
            he_annotation_warp_mode=he_annotation_warp_mode,
            z_refinement=z_refinement,
            qc=qc,
            qc_similarity=qc_similarity,
            qc_landmark_dirs=qc_landmark_dirs,
        )
        reg_pipeline.run()

    def registration_qc(self, he=True, lsfm=True, landmark_dirs=None, similarity=True):
        """Quality control of the registration of this sample, from what the registration saved.

        Writes the tables in ``<result_folder>/registration/qc`` and the metrics in
        ``<result_folder>/registration/metrics.csv``, see hist3d.registration.stage_qc.he_microct_block_qc and
        hist3d.registration.lsfm_evaluation.lsfm_block_qc. Never raises: a QC that fails is reported, so that it
        cannot fail the registration it follows.

        Args:
            he (bool, optional): Score the H&E–micro-CT registration. Defaults to True.
            lsfm (bool, optional): Score the LSFM–micro-CT registration. Defaults to True.
            landmark_dirs (tuple, optional): (H&E landmark folder, micro-CT landmark folder) for the landmark
                errors. Defaults to None: the landmark files of the database (``landmark_files``), the lymph nodes
                that have both an H&E and a micro-CT file.
            similarity (bool, optional): Compute the per-stage image similarity of the H&E QC (~20 s per lymph
                node). Defaults to True.
        """
        # Imported here: the QC modules import the image classes, which this module's importers load first
        from hist3d.registration.lsfm_evaluation import lsfm_block_qc
        from hist3d.registration.stage_qc import he_microct_block_qc

        if he:
            try:
                if self.raw_he_path is None or self.raw_microct_path is None:
                    raise ValueError("the sample has no H&E slide or no micro-CT volume")
                # The QC maps through the raw micro-CT voxels: a volume resampled to another resolution
                # (align_microct_resolution) was registered in other voxels
                data = getattr(self.microct_volume, "data", None)
                if data is not None and abs(data.GetSpacing()[0] * 1e3 - self.raw_microct_spacing_um) > 1e-3:
                    raise NotImplementedError(
                        "micro-CT resampled from {:.4f} to {:.4f} um".format(self.raw_microct_spacing_um, data.GetSpacing()[0] * 1e3)
                    )
                # The micro-CT may have been loaded from, and saved to, a volume file next to its slices
                ct_folder = self.raw_microct_path if os.path.isdir(self.raw_microct_path) else os.path.dirname(self.raw_microct_path)
                landmark_pairs = None
                if landmark_dirs is None:
                    he_files, ct_files = self.landmark_files.get("he", {}), self.landmark_files.get("microct", {})
                    landmark_pairs = [(self.sample_name, ln, ct_files[ln], he_files[ln]) for ln in sorted(set(he_files) & set(ct_files))]
                he_microct_block_qc(
                    self.result_folder,
                    self.raw_he_path,
                    ct_folder,
                    self.raw_microct_spacing_um,
                    sample=self.sample_name,
                    similarity=similarity,
                    landmark_dirs=landmark_dirs,
                    landmark_pairs=landmark_pairs,
                    annotation_file=self.raw_he_annotation_file,
                )
            except Exception:
                print("H&E–micro-CT QC of {} failed:\n{}".format(self.sample_name, traceback.format_exc()))
        if lsfm:
            try:
                lsfm_block_qc(self.result_folder, sample=self.sample_name)
            except Exception:
                print("LSFM–micro-CT QC of {} failed:\n{}".format(self.sample_name, traceback.format_exc()))

    def he_microct_block_registration_pipeline(self, only_affine=True):
        reg_pipeline = RegistrationPipeline(sample=self, only_affine=only_affine)
        reg_pipeline.he_microct_block_registration_pipeline()

    def patches_extraction_pipeline(self):
        patch_extraction_pipeline = PatchExtractionPipeline(sample=self)
        patch_extraction_pipeline.patches_features_extraction()

    def delete_saved_slide(self):
        for key in self.he_slides.keys():
            self.he_slides[key].slide = None
            os.remove(self.he_slides[key].path)
            print("Removed slide: {}".format(self.he_slides[key].name))
            self.he_slides[key].path = None

        self.he_slide.reset_non_registered_slide(remove_registered_slide=True)

    def plot_he_ct_img(self, with_landmarks=False, whole_he_slide=False, ln_key=None, title=""):
        fig, ax = plt.subplots(ncols=2, figsize=(10, 5))

        if ln_key is not None:
            he_slide = self.he_slides[ln_key]
            microct_volume = self.microct_volumes[ln_key]
            microct_volume.set_current_slide(0)
        else:
            he_slide = self.he_slide
            microct_volume = self.microct_volume

        if not whole_he_slide:
            img_he_np = sitk.GetArrayViewFromImage(he_slide.data)
        else:
            width, height = microct_volume.data.GetSize()[:2]
            img_he_np = he_slide.get_resized_array_from_slide(width=width, height=height, level=4)

        ax[0].imshow(img_he_np, cmap="gray")
        ax[0].set_title("H&E")

        img_ct_np = sitk.GetArrayViewFromImage(microct_volume.current_slide.data)
        ax[1].imshow(img_ct_np, cmap="gray")
        ax[1].set_title("MicroCT")

        if with_landmarks and microct_volume.current_slide.landmarks_df is not None and he_slide.landmarks_df is not None:
            # Generate a colormap
            colormap = plt.cm.get_cmap("tab10", len(he_slide.landmarks_df))
            # Plot landmarks with corresponding colors
            for idx, (he_row, ct_row) in enumerate(
                zip(he_slide.landmarks_df.iterrows(), microct_volume.current_slide.landmarks_df.iterrows())
            ):
                color = colormap(idx)
                ax[0].scatter(he_row[1]["width"], he_row[1]["height"], color=color)
                ax[1].scatter(ct_row[1]["width"], ct_row[1]["height"], color=color)

        fig.suptitle(title)
        plt.show()
