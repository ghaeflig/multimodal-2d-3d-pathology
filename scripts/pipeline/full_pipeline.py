import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import os

import ray

from hist3d.data.dataset import DatasetFromDB
from hist3d.helper.monitor import summarize_resources
from hist3d.helper.path import PROJECT_ROOT
from hist3d.helper.ray_pipeline import RayPipelineScript
from hist3d.helper.utils import add_project_root, str2bool
from hist3d.pipeline.registration_qc import (
    add_qc_arguments,
    aggregate_registration_qc,
    landmark_dirs_of,
)

os.environ["MATPLOTLIB_BACKEND"] = "Agg"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

LYMPH_NODES = None

parser = argparse.ArgumentParser(description="Full pipeline script")

parser.add_argument("--dataset", "-d", type=str, default=add_project_root("database/3dhist_reembedded.json"), help="Database path (JSON)")
parser.add_argument("--skip_lsfm", "-sl", type=str2bool, default=False, help="Ignore lsfm data.")
parser.add_argument("--with_cassette", "-wc", type=str2bool, default=False, help="Use microct with cassette")
parser.add_argument("--reembedded_data", "-re", type=str2bool, default=True, help="Use reembedded microct")
parser.add_argument(
    "--align_microct_resolution", "-amr", type=str2bool, default=False, help="Align microCT resolution to the lowest resolution"
)
parser.add_argument("--delete_slide", "-ds", type=str2bool, default=True, help="Delete the saved slide after the patch extraction")
parser.add_argument(
    "--only_affine", "-oa", type=str2bool, default=False, help="Only do affine registration without deformable registration"
)
parser.add_argument(
    "--segment_lsfm_microct", "-slm", type=str2bool, default=True, help="Segment the LSFM and microCT volume before registration"
)
parser.add_argument(
    "--ln_microct_segmentation_2d",
    "-lns2d",
    type=str2bool,
    default=True,
    help="Segment background of the individual lymph node microCT volume 2D registration with H&E",
)
parser.add_argument("--raw_he_ln", "-rln", type=str2bool, default=False, help="Use raw H&E lymph node")
parser.add_argument(
    "--plane_to_volume", "-ptv", type=str2bool, default=True, help="Align plane to volume for H&E and microCT lymph node registration"
)
parser.add_argument(
    "--z_refinement", "-zr", type=str2bool, default=True, help="Use patch z-refinement for H&E and microCT lymph node registration"
)
parser.add_argument(
    "--he_annotation_warp_mode",
    type=str,
    default="fast",
    choices=["fast", "accurate"],
    help="Annotation deformable warp mode used in H&E high-resolution warping",
)

parser.add_argument(
    "--monitor_resources",
    "-mr",
    type=str2bool,
    default=False,
    help="Record the time, RAM and GPU memory of each stage (full_pipeline/resources.csv). Run one sample at a time.",
)
parser.add_argument(
    "--result_folder",
    "-rf",
    type=str,
    default=None,
    help="Result folder (under the project root); defaults to a name built from the options",
)

add_qc_arguments(parser)
parser.add_argument("--gpus", "-g", type=int, default=1.0, help="Number of GPUs")
parser.add_argument("--num_gpus_per_task", "-ng", type=float, default=1.0, help="Number of GPUs per task")

args = parser.parse_args()

result_folder = "results_align_res" if args.align_microct_resolution else "results"
if not args.reembedded_data:
    result_folder += "_unreembedded"
if args.raw_he_ln:
    result_folder += "_raw"
if not args.ln_microct_segmentation_2d:
    result_folder += "_no_ln_segmentation_2d"
if not args.segment_lsfm_microct:
    result_folder += "_no_lsfm_microct_segmentation"
if args.result_folder is not None:
    result_folder = args.result_folder


class FullPipelineScript(RayPipelineScript):
    def build_dataset(self):
        if not self.args.dataset.endswith(".json"):
            raise ValueError("--dataset must be the path of a JSON database")
        self.dataset = self.get_dataset_for_worker()
        self.reload_dataset_inside_func = True

    def get_dataset_for_worker(self):
        return DatasetFromDB(
            database=self.args.dataset,
            lymph_node_blocks=LYMPH_NODES,
            microct_with_cassette=self.args.with_cassette,
            result_folder=add_project_root(result_folder),
            align_microct_resolution=self.args.align_microct_resolution,
            reembedded=self.args.reembedded_data,
            debug=False,
        )

    def get_log_dir(self, sample):
        return os.path.join(sample.result_folder, "full_pipeline")

    def run_sample(self, sample, index_data):
        sample.full_pipeline(
            delete_slide=self.args.delete_slide,
            only_affine=self.args.only_affine,
            segment_lsfm_microct=self.args.segment_lsfm_microct,
            ln_microct_segmentation_2d=self.args.ln_microct_segmentation_2d,
            raw_he_ln=self.args.raw_he_ln,
            reembedded_data=self.args.reembedded_data,
            plane_to_volume=self.args.plane_to_volume,
            he_annotation_warp_mode=self.args.he_annotation_warp_mode,
            z_refinement=self.args.z_refinement,
            qc=self.args.qc,
            qc_similarity=self.args.qc_similarity,
            qc_landmark_dirs=landmark_dirs_of(self.args),
            monitor_resources=self.args.monitor_resources,
        )

    def after_all_samples(self):
        if self.args.qc:
            aggregate_registration_qc(add_project_root(result_folder))
        if self.args.monitor_resources:
            summarize_resources(add_project_root(result_folder))

    def _dispatch(self, dataset):
        return [_remote_process_sample.remote(index_data, self.args, dataset) for index_data in range(len(self.dataset))]


# max_calls=1: a fresh worker process per sample, so that no memory of a previous sample is counted in its
# resources (the process peak RSS only ever grows) and nothing leaks from one sample to the next.
@ray.remote(
    num_gpus=args.num_gpus_per_task,
    max_calls=1,
    runtime_env={"env_vars": {"PYTHONPATH": str(PROJECT_ROOT), "MATPLOTLIB_BACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen"}},
)
def _remote_process_sample(index_data, args, dataset):
    script = FullPipelineScript(args)
    return script.process_sample_inner(index_data, dataset)


if __name__ == "__main__":
    FullPipelineScript(args).run()
