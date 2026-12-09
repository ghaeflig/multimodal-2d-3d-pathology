# Database format

The pipeline reads one JSON file that describes the data: which blocks exist, and where their H&E slide, micro-CT
volume and LSFM volumes are stored. [`example_database.json`](example_database.json) is a complete example with one
virtual block (one H&E slide, one micro-CT volume, two lymph nodes each with an LSFM volume). Copy it and replace the
values with your own.

## Supported image formats

| Data | `path` points to | Notes |
|---|---|---|
| **H&E** | A whole-slide image file readable by [TIAToolbox](https://tia-toolbox.readthedocs.io) / OpenSlide: `.mrxs`, `.svs`, `.ndpi`, `.scn`, pyramidal `.tif`/`.tiff`, OME-TIFF, ... | The paper used **`.mrxs`** (3DHISTECH). The lymph node annotation (`annotation_file`) is only read for `.mrxs` slides, so the per-lymph-node steps need `.mrxs`. The resolution is read from the file. |
| **Micro-CT** | Either a **folder of 2D slices**, or a **single 3D volume file** | Folder: DICOM (`.dcm`), read as one series, or TIFF slices (`.tif`), stacked in file-name order. If the folder holds any `.dcm`, it is read as DICOM. Single file: any format [SimpleITK](https://simpleitk.readthedocs.io) reads (`.nii`/`.nii.gz`, `.mha`/`.mhd`, `.nrrd`, ...). A single `.tif` volume must carry its spacing in its metadata as a `spacing=<mm>` entry; for every other format, the spacing comes from `resolution_um`. |
| **LSFM** | An **OME-Zarr** folder (`.ome.zarr`) | Either one multichannel OME-Zarr image (`CZYX`), or one OME-Zarr image per channel, in subfolders named `0`, `1`, ... or `channel_0`, `channel_1`, .... The multiscale pyramid, the resolution and the channel names are read from the OME-Zarr metadata. Convert other formats (e.g. TIFF stacks, `.ims`) to OME-Zarr first, for example with [bioformats2raw](https://github.com/glencoesoftware/bioformats2raw). |

## Running with a database

```bash
# from the repository root
python scripts/pipeline/full_pipeline.py --dataset database/my_database.json
```

The file is a [TinyDB](https://tinydb.readthedocs.io) database: each top-level key is a table, and each table maps a
document number (`"1"`, `"2"`, ...) to an entry. Tables are linked by `patient_id`, `lymph_node_block_id` and
`lymph_node_id`.

```
patients ──< lymph_node_blocks ──< lymph_nodes
                    │
                    ├── he_images        (1 per block)
                    ├── microct_volumes  (1 per block, per with/without cassette)
                    └── lsfm_volumes     (1 per lymph node)
```

A block is processed when it has both an H&E slide and a micro-CT volume. LSFM volumes are optional: without them,
only the H&E–micro-CT steps run.

**Paths** are used as written. Relative paths are resolved from the directory the pipeline is run from, so absolute
paths are the safer choice for your own data.

In the tables below, **Used** means the pipeline reads the field. Fields marked *info* are not read by the pipeline;
they document the data and can be left out or set to `null`.

---

## `patients` (optional)

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | yes | Patient identifier, referenced by the other tables. |

Any other field (age, staging, survival, ...) is copied into the sample's metadata and otherwise ignored. Only add
clinical fields to files you do not publish. A block whose patient is missing from this table still runs.

## `lymph_node_blocks`

One entry per paraffin block. This table is the list of samples the pipeline iterates over.

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | yes | Patient the block comes from. |
| `lymph_node_block_id` | str | yes | Unique block identifier. Links the block to its images, and names its result folder (`<results>/<lymph_node_block_id>/`). |

## `lymph_nodes`

One entry per lymph node of a block.

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | info | Patient. |
| `lymph_node_block_id` | str | info | Block containing the lymph node. |
| `lymph_node_id` | str | info | Lymph node identifier, `ln_0`, `ln_1`, ... (see [Lymph node numbering](#lymph-node-numbering)). |

## `he_images`

One H&E whole-slide image per block.

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | info | Patient. |
| `lymph_node_block_id` | str | yes | Block the slide was cut from. |
| `path` | str | yes | Whole-slide image, any format TIAToolbox/OpenSlide reads (`.mrxs`, `.svs`, `.ndpi`, `.tif`, ...). |
| `annotation_file` | str or null | yes | QuPath GeoJSON export of the slide, with one polygon per lymph node classified as `Lymph node`. Gives the lymph node regions for the per-lymph-node steps. Only read for `.mrxs` slides, whose QuPath coordinates are relative to the slide bounds. |
| `double_he` | object or null | yes | Only for a glass slide holding two sections: `{"x_min", "y_min", "x_max", "y_max"}` (level-0 pixels) of the section to use. `null` otherwise. |
| `landmark_files` | object | yes | Optional manual landmarks for the QC, `{"ln_0": "<file>.tsv", ...}`. QuPath TSV with `x`, `y` columns in level-0 pixels relative to the slide bounds. Paired by lymph node with the micro-CT `landmark_files` to compute the target registration error. `{}` when there are none. |
| `primary_tumor_id` | str | info | Reserved for primary tumour samples. `""` for lymph node blocks. |
| `distant_metastasis_id` | str | info | Reserved for distant metastasis samples. `""` for lymph node blocks. |
| `axis_order` | str | info | Axis order of `shape`, `"WH"`. |
| `resolution_um` | [float, float] | info | Pixel size at level 0, in µm. Read from the file itself. |
| `shape` | [int, int] | info | Level-0 size in pixels. |
| `pyramid` | [float] | info | Downsampling factor of each pyramid level. |
| `uncompressed_size_gb`, `size_gb` | float | info | Size of the image, uncompressed and on disk. |
| `bounding_box` | object | info | `{"x_min", "y_min", "x_max", "y_max"}` of the scanned region in level-0 pixels. Recomputed from the `.mrxs` file. |
| `acquisition_site` | str | info | Where the slide was scanned. |
| `version` | str | info | Data version, e.g. `"reembedded"` for blocks re-embedded before scanning. |

## `microct_volumes`

One micro-CT volume per block (and per cassette setting, see `with_cassette`).

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | info | Patient. |
| `lymph_node_block_id` | str | yes | Block that was scanned. |
| `path` | str | yes | Either a folder of 2D slices (`.tif` or DICOM `.dcm`, sorted by file name), or a single volume file SimpleITK reads. |
| `resolution_um` | [float, float, float] | yes | Voxel size in µm (x, y, z). Sets the volume spacing, except for a single `.tif` volume whose spacing is read from its metadata. |
| `with_cassette` | bool | yes | Whether the block was scanned inside its plastic cassette. The pipeline uses the volumes matching `--with_cassette` (default: without). |
| `crop` | object | yes | Optional crop applied at loading, in voxels: `{"x": [x0, x1], "y": [y0, y1], "z": [z0, z1]}`, any subset of the keys. `{}` for no crop. |
| `intensity_calibration` | object or null | yes | `{"air": <value>, "paraffin": <value>}`, the raw intensities of air and paraffin, used to normalise the volume. `null` to estimate them from the histogram (the default); set them only for a scan where that estimation fails. |
| `z_orientation` | `"auto"`, 0 or -1 | yes* | Orientation of the z axis: `0` as stored, `-1` flipped. \*Only read when automatic orientation is turned off; by default the pipeline detects it. |
| `landmark_files` | object | yes | Optional manual landmarks for the QC, `{"ln_0": "<file>.csv", ...}`. napari points CSV with `axis-0`, `axis-1`, `axis-2` columns (z, y, x voxels). `{}` when there are none. |
| `primary_tumor_id`, `distant_metastasis_id` | str | info | As for `he_images`. |
| `axis_order` | str | info | Axis order of `shape`, `"WHD"`. |
| `shape` | [int, int, int] | info | Volume size in voxels. |
| `size_gb` | float | info | Size on disk. |
| `is_stored_3d` | bool | info | `true` for a single volume file, `false` for a folder of 2D slices. |
| `acquisition_site` | str | info | Where the volume was acquired. |
| `version` | str | info | Data version, as for `he_images`. |

## `lsfm_volumes`

One light-sheet volume per lymph node.

| Field | Type | Used | Description |
|---|---|---|---|
| `patient_id` | int | info | Patient. |
| `lymph_node_block_id` | str | yes | Block the lymph node was taken from. |
| `lymph_node_id` | str | yes | Lymph node imaged, `ln_0`, `ln_1`, ... Must match the H&E numbering (see below). Each lymph node can have only one LSFM volume. |
| `path` | str | yes | OME-Zarr volume (`.ome.zarr`). Channel names, resolution and pyramid are read from its metadata. |
| `lymph_node_bounding_box_um` | object or null | yes | Only when one volume contains several lymph nodes: the region of this one, in µm, `{"z_min", "z_max", "y_min", "y_max", "x_min", "x_max"}` (`z_min`/`z_max` may be `null` for the full depth). Give one entry per lymph node, all with the same `path`. `null` when the volume holds a single lymph node. |
| `primary_tumor_id`, `distant_metastasis_id` | str | info | As for `he_images`. |
| `axis_order` | str | info | Axis order of `shape` and `resolution_um`, `"CZYX"`. |
| `resolution_um` | [float, float, float, float] | info | Voxel size, in the order of `axis_order` (1.0 for the channel axis). |
| `shape` | [int, int, int, int] | info | Volume size. |
| `channels` | [str] | info | Channel names (e.g. excitation wavelengths). |
| `scale_number` | int | info | Number of pyramid levels in the OME-Zarr. |
| `acquisition_site` | str | info | Where the volume was acquired. |

The channel used to register LSFM to micro-CT is chosen on the command line, not in the database (default `CD3`,
falling back to the channel of index 1 when the volume has no channel of that name).

---

## Lymph node numbering

Lymph nodes are numbered `ln_0`, `ln_1`, ... in the order of their position on the H&E slide, starting from the top
left. The `lymph_node_id` of each LSFM volume and the keys of `landmark_files` must follow the same numbering, so that
each LSFM volume is registered to the right lymph node.
