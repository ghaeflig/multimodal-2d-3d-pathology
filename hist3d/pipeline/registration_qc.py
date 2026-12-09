"""Quality control of the registration across all the samples of a result folder.

The registration pipeline scores each sample at the end of RegistrationPipeline.run (Sample.registration_qc), so in
the full pipeline too, which writes the
tables of the block in ``<result folder>/<block>/registration/qc`` and its metrics in
``<result folder>/<block>/registration/metrics.csv``. :func:`aggregate_registration_qc` gathers them once every
sample is done; it only reads those files, so it can also be run on its own at any time.
"""

import glob
import os

import pandas as pd

from hist3d.helper.utils import str2bool
from hist3d.registration import lsfm_evaluation, stage_qc
from hist3d.registration.landmarks import (
    REFERENCE_STAGES,
    STAGES,
    summarize_landmark_errors,
)

SUMMARY_DIR = "registration_qc_summary"
# Per-block table -> cohort table, both in the same format
TABLES = {
    stage_qc.QC_PER_LN_FILE: "he_qc_per_ln.csv",
    stage_qc.SIMILARITY_FILE: "he_similarity_per_stage.csv",
    stage_qc.LANDMARK_FILE: "landmark_errors.csv",
    lsfm_evaluation.QC_PER_STAGE_FILE: "lsfm_qc_per_stage.csv",
    lsfm_evaluation.QC_FIELD_FILE: "lsfm_qc_deformable_field.csv",
}


def add_qc_arguments(parser):
    """The QC options of the pipeline scripts: --qc, --qc_similarity, --landmark_he_dir, --landmark_ct_dir."""
    parser.add_argument(
        "--qc",
        type=str2bool,
        default=True,
        help="Score each sample at the end of its registration (<block>/registration/qc) and gather all of them at the end",
    )
    parser.add_argument("--qc_similarity", type=str2bool, default=True, help="Include the per-stage H&E image similarity (~20 s per LN)")
    parser.add_argument("--landmark_he_dir", type=str, default=None, help="QuPath H&E landmark files <block>_<ln>.tsv, for the QC")
    parser.add_argument("--landmark_ct_dir", type=str, default=None, help="napari micro-CT landmark files <block>_<ln>.csv, for the QC")


def landmark_dirs_of(args):
    """(H&E, micro-CT) landmark folders of the parsed QC options, None unless both are given."""
    if getattr(args, "landmark_he_dir", None) and getattr(args, "landmark_ct_dir", None):
        return args.landmark_he_dir, args.landmark_ct_dir
    return None


def collect_block_tables(result_folder, file_name):
    """One per-block QC table of every block of a result folder, concatenated; empty when no block has it."""
    paths = sorted(glob.glob(os.path.join(result_folder, "*", "registration", stage_qc.QC_DIR, file_name)))
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True) if paths else pd.DataFrame()


def stage_medians(table, stage_order):
    """Median over lymph nodes of every numeric column, per stage, in the order of the pipeline."""
    medians = table.groupby("stage").median(numeric_only=True)
    medians.insert(0, "n_ln", table.groupby("stage").size())
    return medians.reindex([s for s in stage_order if s in medians.index])


def aggregate_registration_qc(result_folder, output_dir=None):
    """Gather the QC tables of every block of a result folder and summarise them per stage.

    Writes in ``output_dir`` (default ``<result_folder>/registration_qc_summary``):

    - the per-block tables concatenated (``he_qc_per_ln.csv``, ``he_similarity_per_stage.csv``,
      ``landmark_errors.csv``, ``lsfm_qc_per_stage.csv``, ``lsfm_qc_deformable_field.csv``);
    - ``metrics.csv``: every block's metrics.csv in one long table;
    - per-stage medians over lymph nodes: ``he_similarity_medians.csv``, ``landmark_errors_per_ln.csv`` and
      ``landmark_medians.csv``, ``lsfm_qc_medians.csv``.

    Returns:
        dict: File name -> table, of the tables written.
    """
    output_dir = output_dir or os.path.join(result_folder, SUMMARY_DIR)
    os.makedirs(output_dir, exist_ok=True)
    tables = {name: collect_block_tables(result_folder, block_file) for block_file, name in TABLES.items()}

    metric_paths = sorted(glob.glob(os.path.join(result_folder, "*", "registration", "metrics.csv")))
    if metric_paths:
        tables["metrics.csv"] = pd.concat([pd.read_csv(path) for path in metric_paths], ignore_index=True)
    if len(tables["he_similarity_per_stage.csv"]):
        tables["he_similarity_medians.csv"] = stage_medians(tables["he_similarity_per_stage.csv"], STAGES).reset_index()
    if len(tables["landmark_errors.csv"]):
        per_ln = summarize_landmark_errors(tables["landmark_errors.csv"])
        tables["landmark_errors_per_ln.csv"] = per_ln
        tables["landmark_medians.csv"] = stage_medians(per_ln, STAGES + REFERENCE_STAGES).reset_index()
    if len(tables["lsfm_qc_per_stage.csv"]):
        tables["lsfm_qc_medians.csv"] = stage_medians(tables["lsfm_qc_per_stage.csv"], lsfm_evaluation.QC_STAGES).reset_index()

    written = {name: table for name, table in tables.items() if len(table)}
    for name, table in written.items():
        table.to_csv(os.path.join(output_dir, name), index=False)
    print("Registration QC of {} blocks gathered in {}: {}.".format(len(metric_paths), output_dir, ", ".join(sorted(written))))
    return written
