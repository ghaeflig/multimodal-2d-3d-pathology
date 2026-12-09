# To run: python -m pytest -q hist3d/test/test_slide_transform_extractor.py
# Only the alignment regression test (needs raw WSIs on the NAS): python -m pytest -q -m integration \
#     hist3d/test/test_slide_transform_extractor.py -k coord_warper_matches_registered_warped_slide
import os
import shutil

import numpy as np
import pytest

from hist3d.helper.real_data_settings import load_test_settings
from hist3d.registration.slide_transform_extractor import SlideTransformExtractor

TEST_DATABASE = "test/3dhist_reembedded.json"
TEST_RESULT_RAW = "test/results_project_reembedded_raw"
TEST_RESULT_NON_RAW = "test/results_project_reembedded"

# Real data used by the coord_warper <-> registered-slide alignment regression test below.
# These live on the NAS, so the test skips cleanly wherever they are not mounted.
REAL_DATABASE = "database/3dhist_reembedded.json"
# Result folder of the run, "he_result_folder" in the "test" entry of settings.json (default: the pipeline default "results").
REAL_RESULT_FOLDER = load_test_settings().get("he_result_folder", "results")
REAL_PATCH_FOLDER = "patches_features/1200um_1"

# coord_warper.extract_patch must reproduce the registered warped H&E slide it inverts to within
# a couple of CT voxels. One block used to carry a ~23 CT-voxel Y shift caused by an
# orientation bug in HESlide.adapt_padding under a 90 degree pre-registration rotation (the block
# padding was scaled by a wrong up_factor); another had a smaller (~3 vox) variant of the
# same bug. Both are fixed and aligned; keep one anisotropic and one near-isotropic block bbox so a
# regression in the padding orientation shows up here.
MAX_ALIGNMENT_SHIFT_CT_VOX = 5.0
# The block ids are not in the repository: they are read from "he_blocks" in the "test" entry of settings.json (one
# anisotropic, one near-isotropic block). The first one is also the block of the test database. The tests
# that need them are skipped without them.
REAL_HE_BLOCKS = load_test_settings().get("he_blocks", [])
WARPED_ALIGNMENT_CASES = [pytest.param(block, "ln_0", id=f"{block}-ln_0") for block in REAL_HE_BLOCKS] or [
    pytest.param(None, None, marks=pytest.mark.skip(reason="Fill in he_blocks in the 'test' entry of settings.json to run this test"))
]


class _FakeSlideInfo:
    def __init__(self, level_downsamples=None):
        self.level_downsamples = [1.0] if level_downsamples is None else list(level_downsamples)


class _FakeSlide:
    def __init__(self, level_downsamples=None):
        self.info = _FakeSlideInfo(level_downsamples=level_downsamples)

    def slide_dimensions(self, level, units="level"):
        return (10000, 10000)

    def read_region(self, location, level, size):
        # Minimal synthetic RGB region used by unit tests.
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)


def _identity_theta_2d():
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def _make_extractor(raw_he_ln=True, save_level=2, rotation=False, clockwise=True, level=0, level_downsamples=None):
    rotation_block = None
    if rotation:
        rotation_block = {"angle": np.pi / 2, "clockwise": clockwise}

    return SlideTransformExtractor(
        slide=_FakeSlide(level_downsamples=level_downsamples),
        theta_block=_identity_theta_2d(),
        theta_ln={"ln_0": _identity_theta_2d()},
        patch_size=np.array([2, 3]),
        bounding_box_block={"x_min": 0, "x_max": 200, "y_min": 0, "y_max": 100},
        bounding_box_ln_dict={"ln_0": {"x_min": 1000, "x_max": 1160, "y_min": 2000, "y_max": 2120}},
        padding_block=[[0, 0], [0, 0]],
        padding_ln_dict={"ln_0": [[0, 0], [0, 0]]},
        rotation_block=rotation_block,
        level=level,
        raw_he_ln=raw_he_ln,
        save_from_pyramid_level=save_level,
        debug=False,
    )


def _expected_grid(top_left, patch_shape):
    dy, dx = patch_shape
    y = np.arange(dy, dtype=float)
    x = np.arange(dx, dtype=float)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    grid = np.stack([yy.flatten(), xx.flatten()], axis=-1)
    return grid + np.array(top_left, dtype=float)


def _load_sample(result_folder, tmp_path):
    # Keep this import local so unit tests can run even if full dataset deps are unavailable.
    from hist3d.data.dataset import DatasetFromDB
    from hist3d.helper.utils import add_project_root

    if not REAL_HE_BLOCKS:
        pytest.skip("Fill in he_blocks in the 'test' entry of settings.json to run this test")
    db_path = add_project_root(TEST_DATABASE)
    result_path = add_project_root(result_folder)

    if not os.path.exists(db_path):
        pytest.skip(f"Missing test database: {db_path}")
    if not os.path.exists(result_path):
        pytest.skip(f"Missing test result folder: {result_path}")

    # Loading a sample rewrites its params: load it on a copy, so the frozen fixture stays as committed
    shutil.copytree(result_path, tmp_path, dirs_exist_ok=True)
    dataset = DatasetFromDB(
        database=db_path,
        lymph_node_blocks=[REAL_HE_BLOCKS[0]],
        microct_with_cassette=False,
        result_folder=str(tmp_path),
        debug=False,
        reembedded=True,
    )
    try:
        return dataset.get_data_from_index(index=0, skip_lsfm=True)
    except FileNotFoundError as exc:
        # The raw WSI referenced by the test database is not mounted here.
        pytest.skip(f"Raw imaging data unavailable: {exc}")


def _assert_metastasis_fraction_positive(fraction_dict):
    # Be robust to potential key casing differences.
    key = None
    for k in fraction_dict.keys():
        if str(k).lower() == "metastasis":
            key = k
            break

    if key is None:
        pytest.fail(f"No 'metastasis' key found in fraction_dict keys: {list(fraction_dict.keys())}")

    assert fraction_dict[key] > 0


@pytest.mark.unit
def test_get_ln_shape_in_registration_space_raw_with_rotation_and_scale():
    extractor = _make_extractor(raw_he_ln=True, save_level=2, rotation=True, clockwise=True)
    # Raw LN shape at level 0 is (H=120, W=160).
    # In registration space at save level 2: (30, 40).
    # With raw-LN pre-rotation, affine shape must be swapped -> (40, 30).
    ln_shape = extractor._get_ln_shape_in_registration_space("ln_0")
    np.testing.assert_array_equal(ln_shape, np.array([40, 30]))


@pytest.mark.integration
def test_real_sample_raw_mode(tmp_path):
    sample = _load_sample(TEST_RESULT_RAW, tmp_path)

    ln_key = "ln_0"
    patch_size = np.array([512, 512])  # Always in term of the registered LN level 0
    point = np.array((8000, 5000))  # Always in term of the registered LN level 0

    sample.he_slide.set_coord_warper(patch_size=patch_size, level=0, only_block=False, raw_he_ln=True)

    res = sample.he_slide.coord_warper.extract_patch(top_left=point, ln_key=ln_key, return_patch=True, use_annotation=True)
    patch, mask, fraction_dict, extraction_mins, extraction_maxs = res

    np.testing.assert_array_equal(extraction_mins, np.array([262658, 62446]))
    np.testing.assert_array_equal(extraction_maxs, np.array([265191, 64966]))
    assert patch.shape == (2048, 2048, 3)
    assert mask.shape == (2048, 2048)
    _assert_metastasis_fraction_positive(fraction_dict)


@pytest.mark.integration
def test_real_sample(tmp_path):
    sample = _load_sample(TEST_RESULT_NON_RAW, tmp_path)

    ln_key = "ln_0"
    patch_size = np.array([512, 512])  # Always in term of the registered LN level 0
    point = np.array((8000, 5000))  # Always in term of the registered LN level 0

    sample.he_slide.set_coord_warper(patch_size=patch_size, level=0, only_block=False, raw_he_ln=False)

    res = sample.he_slide.coord_warper.extract_patch(top_left=point, ln_key=ln_key, return_patch=True, use_annotation=True)
    patch, mask, fraction_dict, extraction_mins, extraction_maxs = res

    np.testing.assert_array_equal(extraction_mins, np.array([263167, 61108]))
    np.testing.assert_array_equal(extraction_maxs, np.array([265856, 63596]))
    assert patch.shape == (2048, 2048, 3)
    assert mask.shape == (2048, 2048)
    _assert_metastasis_fraction_positive(fraction_dict)


def _load_real_sample(sample_name, tmp_path):
    """Load a full sample of the current run (REAL_RESULT_FOLDER) without writing into it.

    Loading a sample rewrites its params, so the sample is loaded on a temporary result folder holding a copy of
    its params and links to its registration and patch folders, which are only read.
    Skips (rather than errors) whenever the database, the sample's result folder, or the
    raw WSI on the NAS is not available, so the test is inert off the data host.
    """
    import shutil

    from hist3d.data.dataset import DatasetFromDB
    from hist3d.helper.utils import add_project_root

    db_path = add_project_root(REAL_DATABASE)
    sample_folder = os.path.join(add_project_root(REAL_RESULT_FOLDER), sample_name)
    if not os.path.exists(db_path):
        pytest.skip(f"Missing real database: {db_path}")
    if not os.path.exists(sample_folder):
        pytest.skip(f"Missing result folder {sample_folder}")

    copy = os.path.join(tmp_path, sample_name)
    shutil.copytree(os.path.join(sample_folder, "params"), os.path.join(copy, "params"))
    for folder in ["registration", "patches_features"]:
        if os.path.exists(os.path.join(sample_folder, folder)):
            os.symlink(os.path.join(sample_folder, folder), os.path.join(copy, folder))

    dataset = DatasetFromDB(
        database=db_path,
        lymph_node_blocks=[sample_name],
        microct_with_cassette=False,
        result_folder=str(tmp_path),
        reembedded=True,
        debug=False,
    )
    try:
        return dataset.get_data_from_index(index=0, skip_lsfm=True)
    except FileNotFoundError as exc:
        pytest.skip(f"Raw imaging data unavailable for {sample_name}: {exc}")


def _median_alignment_shift_ct_vox(sample, sample_name, ln_key, n_patches=8, compare_size=128):
    """Median |(dy, dx)| between coord_warper patches and the registered warped slide, in CT voxels.

    The coord_warper reconstructs the registered H&E by inverse-mapping registered-LN coordinates
    back to the raw WSI. The forward result of that same registration is cached as
    ``deformable/warped_pyvips.tiff`` (this is exactly ``he_slides[key].data`` at save-pyramid
    resolution, the H&E the CT was matched against). Same modality and content, so phase
    correlation of their grayscale silhouettes recovers any residual misalignment directly.
    """
    import cv2
    import pandas as pd
    from skimage.registration import phase_cross_correlation
    from tiatoolbox.wsicore import wsireader

    from hist3d.helper.utils import add_project_root, load_json

    result_path = add_project_root(REAL_RESULT_FOLDER)
    warp_path = os.path.join(
        result_path,
        sample_name,
        f"registration/pipeline/he_slide_{ln_key}_microct_wo_cassette_{ln_key}/deformable/warped_pyvips.tiff",
    )
    info_path = os.path.join(result_path, sample_name, REAL_PATCH_FOLDER, "patch_infos.json")
    csv_path = os.path.join(result_path, sample_name, REAL_PATCH_FOLDER, "all_patch_locations.csv")
    for path in (warp_path, info_path, csv_path):
        if not os.path.exists(path):
            pytest.skip(f"Missing registration artefact: {path}")

    patch_info = load_json(info_path)
    he_ps = int(patch_info["he_patch_size"] * patch_info["he_patches_number_in_one_ct_patch_length"])
    ct_ps = int(patch_info["ct_patch_size"])

    df = pd.read_csv(csv_path)
    df = df[df["ln_key"] == ln_key].reset_index(drop=True)
    if len(df) == 0:
        pytest.skip(f"No patches for {sample_name} {ln_key}")

    # prepare_dataset picks the H&E level from the scan resolution so every patch is 625x625.
    mpp0 = sample.he_slide.slide.info.mpp[0]
    he_level = 4 if mpp0 < 0.15 else 3 if mpp0 < 0.35 else 2
    sample.he_slide.set_coord_warper(patch_size=(he_ps, he_ps), level=he_level, only_block=False, raw_he_ln=False)
    coord_warper = sample.he_slide.coord_warper

    warp_reader = wsireader.WSIReader.open(warp_path)

    def _gray(img):
        return cv2.cvtColor(cv2.resize(img, (compare_size, compare_size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(
            np.float32
        )

    shifts = []
    for idx in np.linspace(0, len(df) - 1, min(n_patches, len(df))).astype(int):
        row = df.iloc[idx]
        x, y = int(round(row["x"])), int(round(row["y"]))

        reference = np.array(warp_reader.read_region((x, y), 0, (he_ps, he_ps)))[..., :3]
        res = coord_warper.extract_patch(top_left=np.array([y, x]), ln_key=ln_key, return_patch=True, use_annotation=False)
        warped = res[0] if isinstance(res, tuple) else res
        if warped is None:
            continue

        ref_g, warp_g = _gray(reference), _gray(warped[..., :3])
        if (ref_g < 220).sum() < 50 or (warp_g < 220).sum() < 50:
            continue  # mostly-glass patch: no structure to correlate

        shift, _, _ = phase_cross_correlation(ref_g, warp_g, upsample_factor=20)
        shifts.append(np.abs(np.array(shift)) * ct_ps / compare_size)  # comparison px -> CT voxels

    if not shifts:
        pytest.skip(f"No tissue patches to compare for {sample_name} {ln_key}")

    return float(np.median(np.hypot(*np.array(shifts).T)))


@pytest.mark.integration
@pytest.mark.parametrize("sample_name,ln_key", WARPED_ALIGNMENT_CASES)
def test_coord_warper_matches_registered_warped_slide(sample_name, ln_key, tmp_path):
    """coord_warper.extract_patch must reproduce the registered warped H&E slide it inverts.

    A systematic translation here means the inverse transform chain in SlideTransformExtractor
    disagrees with the forward HighResolutionWarper that produced the reference — which is what
    shifts the H&E patches in scripts/metastasis_classification/prepare_dataset.py relative to the
    CT. See the he-coord-warper-shift diagnostic.
    """
    sample = _load_real_sample(sample_name, tmp_path)
    median_shift = _median_alignment_shift_ct_vox(sample, sample_name, ln_key)
    assert median_shift < MAX_ALIGNMENT_SHIFT_CT_VOX, (
        f"{sample_name} {ln_key}: coord_warper patches are misaligned with the registered warped slide "
        f"by a median of {median_shift:.1f} CT voxels (tolerance {MAX_ALIGNMENT_SHIFT_CT_VOX})."
    )
