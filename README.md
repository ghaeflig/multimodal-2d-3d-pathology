# A Practical Multimodal 2D-3D Pathology Workflow Integrating Histology, Micro-CT, and 3D Light-Sheet Fluorescence Microscopy

Code for the registration workflow of the manuscript. Starting
from a database of H&E slides, micro-CT volumes and LSFM volumes of the same paraffin blocks,
`scripts/pipeline/full_pipeline.py` runs, for each block:

| Step | Paper |
|---|---|
| 1. **Preprocessing**: micro-CT intensity calibration and segmentation of the block and the lymph nodes in each modality | Sections 2.3 and 2.6.1; Additional file 1, S4 |
| 2. **Matching plane estimation**: the micro-CT plane that corresponds to the H&E section | Section 2.6.3 |
| 3. **Whole-block H&E–micro-CT registration** | Section 2.6.3 |
| 4. **Local plane refinement** for each lymph node | Section 2.6.4 |
| 5. **Lymph node H&E–micro-CT registration** (affine + deformable, with patch-level axial refinement) | Section 2.6.4 |
| 6. **Lymph node LSFM–micro-CT registration** (initial alignment, bounded affine, deformable) | Section 2.6.5 |
| 7. **Aligned patch extraction** across the three modalities | Section 2.6.6 |

An overview of the stages is given in Section 2.6.2, and the full parameters of every stage in Additional file 1, S5.

A landmark-free registration QC (Dice, average symmetric surface distance and normalized gradient field; Section 2.6.7)
is computed per sample and aggregated at the end (`--qc`, on by default).

![Registration workflow](img/figure_registration_workflow.png)

*Registration workflow: whole-block plane matching and H&E–micro-CT registration, per lymph node plane refinement and
H&E–micro-CT / LSFM–micro-CT registration, then patch-level axial refinement and extraction of co-registered patches.*

Examples of the aligned patches extracted by the pipeline are shown in the paper: H&E and the matching micro-CT
plane in Figure 3, and all three modalities, with the LSFM channels, in Figure 5.

## Installation

```bash
conda env create -f environment.yml
conda activate mmpath
```

The matching plane estimation uses DINOv3 (`facebook/dinov3-vits16plus-pretrain-lvd1689m`), a gated model on Hugging Face:
accept its licence on the model page, then run `huggingface-cli login` once.

## Data

The images used in the paper are not distributed with this repository (see the Availability of data and materials
statement of the paper). The pipeline reads a JSON database (`database/`) that lists, for every block, the H&E slide, the micro-CT volume and the
LSFM volumes with their paths and metadata. The `path` entries must point to where the images are stored on your machine.

[`database/example_database.json`](database/example_database.json) shows the expected format with one virtual block
(one H&E slide, one micro-CT volume and two lymph nodes, each with an LSFM volume). Its values are made up and the
images it points to are not provided. Relative paths are resolved from the directory the pipeline is run from. The
`patients` table is optional and only needs `patient_id`.

See [`database/README.md`](database/README.md) for the supported image formats (H&E, micro-CT, LSFM) and a
description of every database table and field. File formats and storage are discussed in Additional file 1, Sections S3 and S7.5.1 (Figure S9).

## Computational requirements

These are the values reported in the paper (Section 3.1; Additional file 1, Sections S3, S6 and S7.5.3, and Figure S10).
Measured per block, one block at a time, on a server with two Intel Xeon Silver 4314 CPUs (32 cores, 64 threads),
251 GB RAM and an NVIDIA A100 GPU (80 GB), with raw data read from a NAS over NFS and results written to a local disk:

| | Median per block | Range |
|---|---|---|
| Wall time (full pipeline) | 31 min | 15–115 min |
| Peak RAM | 46 GB | 29–87 GB |
| Peak GPU memory | 9.5 GB | 5–33 GB |

- **H&E–micro-CT registration** used at most 12 GB of GPU memory (mostly the whole-block registration; under 3.4 GB for
  the lymph node steps). Without LSFM data (`--skip_lsfm true`), a GPU with 16 GB is enough.
- **LSFM–micro-CT registration** is the most demanding step, with peaks of 40–87 GB RAM and up to 33 GB of GPU
  memory. It needs a high-memory GPU (40 GB or more).
  In the two blocks with LSFM volumes, the median time per block was 23 min for the orientation search with affine
  registration and 17 min for the deformable registration.
- **QC and patch extraction** take under 1 min per block each.
- Time grows with the number of lymph nodes and patches in a block (about 1 min per lymph node for the affine and
  deformable registration; the patch-wise z-refinement takes longer).

Time and peak memory of every stage are logged for each block in `<block>/full_pipeline/resources.csv` and summarised
in `resources_summary/` at the end of a run.

## Running

Run from the repository root:

```bash
python scripts/pipeline/full_pipeline.py --dataset database/my_database.json
```

Relative paths, both `--dataset` and the image paths inside the database, are resolved from the directory you run
from. Results are written to `results/` in the repository (change with `--result_folder`; options that change
the pipeline add a suffix, e.g. `results_unreembedded/` with `--reembedded_data false`). Run
`--help` for all options.

The registrations are optimised without a fixed seed, so two runs give slightly different transforms.

## Outputs

```
results/
├── <block>/
│   ├── preprocessing/        segmentation and plane matching figures (micro-CT intensity normalisation,
│   │                         matching-plane metrics, per lymph node plane matching)
│   ├── registration/
│   │   ├── pipeline/         one folder per registration, e.g. he_slide_microct_slide_wo_cassette (whole block),
│   │   │                     he_slide_ln_0_microct_wo_cassette_ln_0, lsfm_volume_ln_0_microct_wo_cassette_ln_0,
│   │   │                     with one subfolder per stage (initial_guesser, plane_to_volume, affine, deformable,
│   │   │                     patch_z_refinement): fitted parameters, training logs and the warped H&E
│   │   │                     (warped_pyvips.tiff)
│   │   ├── qc/               registration QC tables of the block
│   │   └── metrics.csv       registration metrics (e.g. Jacobian folding of the deformable fields)
│   ├── patches_features/<patch size>um_<n>/
│   │   ├── all_patch_locations.csv      every aligned patch of the block
│   │   ├── excluded_lymph_nodes.json    lymph nodes left out of the extraction
│   │   └── ln_<i>/patch_locations.csv   per lymph node: patch position in the H&E (x, y), micro-CT
│   │                                    (x_ct, y_ct, z range) and LSFM (x_lsfm, y_lsfm, z_lsfm), with the
│   │                                    fraction of each annotation class in the patch
│   ├── params/               saved state of each image (crop, orientation, transforms), reused by later runs
│   └── full_pipeline/        log of the run and resources.csv
├── registration_qc_summary/  QC of all blocks (with --qc)
└── resources_summary/        time and memory per stage over all blocks
```

`registration_qc_summary/` contains:

| File | Content |
|---|---|
| `he_qc_per_ln.csv`, `he_similarity_per_stage.csv` | Landmark-free H&E–micro-CT QC per lymph node and image similarity after each registration stage |
| `he_similarity_medians.csv` | Median similarity per stage over lymph nodes |
| `landmark_errors.csv`, `landmark_errors_per_ln.csv`, `landmark_medians.csv` | Target registration error at the manual landmarks, per landmark, per lymph node and median per stage (only when landmarks are given) |
| `lsfm_qc_per_stage.csv`, `lsfm_qc_medians.csv` | LSFM–micro-CT QC after each stage, and its medians |
| `lsfm_qc_deformable_field.csv` | Regularity of the LSFM–micro-CT deformable fields |
| `metrics.csv` | The `metrics.csv` of every block in one table |

The landmark errors use the `landmark_files` of the database by default; `--landmark_he_dir` and `--landmark_ct_dir`
give other landmark folders instead (files named `<block>_<ln>.tsv` and `<block>_<ln>.csv`).

## Tests

```bash
pytest hist3d/test
```

The tests that run on real data are skipped unless the `"test"` entry of `settings.json` at the repository root
points to your own blocks. Copy [`settings.example.json`](settings.example.json) to `settings.json` (it is ignored
by git) and fill in, under `"test"`:

| Key | Content |
|---|---|
| `he_blocks`, `he_result_folder` | Block ids for the H&E alignment tests, and the result folder of their run |
| `lsfm_block`, `lsfm_database`, `lsfm_result_folder` | A block with an LSFM registration, its database JSON and its result folder |
| `lsfm_runs` | `result_folder` / `block` pairs with LSFM registrations |

## License

BSD 3-Clause, see [LICENSE](LICENSE). DINOv3 is distributed by Meta under its own license.

## Citation

If you use this code, please cite the paper (see [CITATION.cff](CITATION.cff)):

> Haefliger G, Coelho Tavares G, Kouchakan P, et al. A Practical Multimodal 2D-3D Pathology Workflow Integrating
> Histology, Micro-CT, and 3D Light-Sheet Fluorescence Microscopy. Manuscript under review.

The code is archived on Zenodo: [10.5281/zenodo.25182811](https://doi.org/10.5281/zenodo.25182811) (v1.0.0), or
[10.5281/zenodo.25182810](https://doi.org/10.5281/zenodo.25182810) for all versions.