import argparse
import ast
import base64
import io
import json
import os
import re
import struct

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image

from hist3d.helper.path import PROJECT_ROOT

# --- Micro-CT paraffin calibration -------------------------------------------------------------
# MicroCTVolume.normalize_to_paraffin rescales every volume so that the air and paraffin histogram
# modes land on fixed values, which makes intensities comparable across samples. The volume is then
# stored as uint16: the calibrated range fits exactly and costs half the memory of float32, which
# matters because the largest blocks are ~8.7e9 voxels.
#
# The gain (paraffin -> 4000 rather than -> 100) exists only so the integer grid is finer than the
# raw acquisition grid, i.e. so uint16 storage is lossless. It is an internal storage detail: the
# extracted patches are written back on the legacy air=0 / paraffin=100 / max=255 scale, so every
# patch-level consumer (radiomics thresholds, ct_to_uint8_rgb windowing, trained checkpoints) is
# unaffected. Only code that thresholds the *volume* directly has to go through
# `microct_intensity`.
MICROCT_AIR_VALUE = 0
MICROCT_PARAFFIN_VALUE = 4000
# Same relative window as the legacy scale: 255/100 = 2.55x the paraffin value.
MICROCT_OUTPUT_MAX = 10200
# The scale patches are written on, and that every downstream threshold is expressed in.
MICROCT_LEGACY_PARAFFIN_VALUE = 100
MICROCT_GAIN = MICROCT_PARAFFIN_VALUE / MICROCT_LEGACY_PARAFFIN_VALUE


def microct_intensity(legacy_value):
    """Convert an intensity from the legacy (air=0, paraffin=100, max=255) scale to the stored one.

    Use this for any threshold applied to a `MicroCTVolume.data` array, which is stored on the
    calibrated uint16 scale. Thresholds applied to extracted patches need no conversion.

    Args:
        legacy_value (float): Intensity on the air=0 / paraffin=100 / max=255 scale.

    Returns:
        float: The same physical intensity on the stored air=0 / paraffin=4000 / max=10200 scale.
    """
    return legacy_value * MICROCT_GAIN


def save_json(dictionnary, saving_path):
    try:
        # Written next to the target then renamed, so a process reading it in parallel never sees half a file.
        tmp_path = "{}.{}.tmp".format(saving_path, os.getpid())
        with open(tmp_path, "w") as file:
            json.dump(dictionnary, file, indent=4)
        os.replace(tmp_path, saving_path)
        print("Save dictionnary to {}.".format(saving_path))
    except Exception as e:
        print("Problem to save json to {}: {}".format(saving_path, e))


def load_json(path):
    try:
        with open(path, "r") as file:
            loaded_dict = json.load(file)
        return loaded_dict
    except Exception as e:
        print("Problem to load json file: {}.".format(e))


def save_csv(df, saving_path):
    try:
        df.to_csv(saving_path, compression="infer")
        print("Save dataframe to {}.".format(saving_path))
    except Exception as e:
        print("Problem to save dataframe to {}: {}".format(saving_path, e))


def add_project_root(*paths):
    """
    Join multiple paths together, ensuring the result is an absolute path.

    Args:
        *paths: Paths to join.

    Returns:
        str: The joined absolute path.
    """
    return str(PROJECT_ROOT.joinpath(*paths))


def get_outlier_threshold(data_list):
    q1, q3 = np.percentile(data_list, [25, 75])
    iqr = q3 - q1
    threshold_inf = q1 - 1.5 * iqr
    threshold_sup = q3 + 1.5 * iqr
    return threshold_inf, threshold_sup


def plot_to_image(figure):
    """Converts the matplotlib plot specified by 'figure' to a PNG image and
    returns it as a PyTorch tensor. The supplied figure is closed and inaccessible after this call."""

    # Save the plot to a PNG in memory.
    buf = io.BytesIO()
    plt.savefig(buf, format="png")

    # Closing the figure prevents it from being displayed directly inside
    # the notebook.
    plt.close(figure)
    buf.seek(0)

    # Convert PNG buffer to PIL Image
    image = Image.open(buf)

    # Convert PIL Image to NumPy array
    image = np.array(image)

    # Convert NumPy array to PyTorch tensor
    image = torch.tensor(image, dtype=torch.uint8)

    # Add the batch dimension and permute to (C, H, W)
    image = image.permute(2, 0, 1)

    return image


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def list_ome_zarr_channel_dirs(path):
    """List the per-channel subdirectories of an OME-Zarr image stored one channel per group.

    Supports both numeric naming (``0``, ``1``, ...) and ``channel_<n>`` naming (``channel_0``,
    ``channel_1``, ...), each subdirectory being an independent OME-Zarr image.

    Args:
        path (str): Path to the OME-Zarr root.

    Returns:
        list: (channel_index, dir_name) pairs sorted by channel index. Empty when ``path`` is not a
            directory or holds no per-channel subgroup, i.e. when the image is a single multichannel
            OME-Zarr.
    """
    if not os.path.isdir(path):
        return []

    channel_dirs = []
    for name in os.listdir(path):
        if not os.path.isdir(os.path.join(path, name)):
            continue
        if name.isdigit():
            channel_dirs.append((int(name), name))
            continue
        match = re.fullmatch(r"channel_(\d+)", name)
        if match:
            channel_dirs.append((int(match.group(1)), name))
    return sorted(channel_dirs, key=lambda x: x[0])


def show_slide(slide, title=""):
    if isinstance(slide, np.ndarray):
        plt.imshow(slide, cmap="gray")
    else:
        plt.imshow(sitk.GetArrayFromImage(slide), cmap="gray")
    plt.title(title)
    plt.show()


def get_bounding_box(mask_array):
    rows = np.any(mask_array, axis=1)
    cols = np.any(mask_array, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    if len(mask_array.shape) == 3:
        z = np.any(mask_array, axis=(0, 1))
        zmin, zmax = np.where(z)[0][[0, -1]]
        return rmin, rmax, cmin, cmax, zmin, zmax
    else:
        return rmin, rmax, cmin, cmax


def ncc(a, b):
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float(np.mean(a * b))


def md_float(reader, i, tag):
    """Read and convert the private metadata from dicom image.

    Args:
        reader (sitk.ImageFileReader): The SimpleITK image file reader.
        i (int): The index of the image.
        tag (str): The metadata tag to read.

    Returns:
        float: The converted float value or None if not found.
    """
    if not reader.HasMetaDataKey(i, tag):
        return None
    v = reader.GetMetaData(i, tag)
    # Try base64 first (handles embedded NULs)
    try:
        raw = base64.b64decode(v, validate=True)
        # Try text DS with possible NUL and multi-values
        try:
            s = raw.decode("utf-8", errors="ignore")
            s = s.split("\\")[0].split("\x00")[0].strip()
            if s:
                return float(s)
        except Exception:
            pass
        # Else assume little-endian double (FD)
        if len(raw) >= 8:
            return struct.unpack("<d", raw[:8])[0]
    except Exception:
        # Not base64, plain DS string
        s = v.split("\\")[0].split("\x00")[0].strip()
        return float(s)
    return None


def parse_annotation_cell(cell):
    """Parse an annotation cell stored as a string in the patch locations CSV.

    Some older CSVs were written with numpy scalars inside the annotation dict, which numpy 2.x
    reprs as e.g. "np.float64(0.5)". These are function calls, not literals, so ast.literal_eval
    rejects them. Strip the numpy wrappers before parsing so such files remain loadable.
    """
    if not isinstance(cell, str):
        return cell
    cleaned = re.sub(r"np\.(?:float|int|uint)\d*\(([^)]*)\)", r"\1", cell)
    return ast.literal_eval(cleaned)
