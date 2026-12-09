import numpy as np
import pytest
import SimpleITK as sitk

from hist3d.image.mask import Mask
from hist3d.image.microct import MicroCTSlide

PARAFFIN = 100.0
TISSUE = 1.5 * PARAFFIN
SPACING_MM = 0.06  # 600 um block border = 10 px


def make_cracked_slide(reembedded):
    """Block surrounded by air, split edge to edge by an air crack, with one tissue blob per piece.

    The upper piece is smaller than the lower one, so keeping only the largest component drops it.
    """
    array = np.zeros((200, 200), dtype=np.float32)
    array[10:190, 10:190] = PARAFFIN
    array[78:82, :] = 0  # crack
    yy, xx = np.mgrid[:200, :200]
    upper_blob = (yy - 45) ** 2 + (xx - 100) ** 2 < 12**2
    lower_blob = (yy - 135) ** 2 + (xx - 100) ** 2 < 12**2
    array[upper_blob] = TISSUE
    array[lower_blob] = TISSUE

    slide = MicroCTSlide.__new__(MicroCTSlide)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((SPACING_MM, SPACING_MM))
    slide.data = image
    slide.reembedded = reembedded
    slide.debug = False
    slide.z_index = 0
    return slide, upper_blob, lower_blob


@pytest.mark.unit
def test_unreembedded_cracked_block_keeps_the_tissue_of_both_pieces():
    slide, upper_blob, lower_blob = make_cracked_slide(reembedded=False)

    mask = sitk.GetArrayFromImage(slide.paraffin_threshold_segmentation(return_mask=True)) > 0

    assert mask[upper_blob].mean() > 0.9
    assert mask[lower_blob].mean() > 0.9


@pytest.mark.unit
def test_reembedded_cracked_block_keeps_only_the_largest_piece():
    slide, upper_blob, lower_blob = make_cracked_slide(reembedded=True)

    mask = sitk.GetArrayFromImage(slide.paraffin_threshold_segmentation(return_mask=True)) > 0

    assert not mask[upper_blob].any()
    assert mask[lower_blob].mean() > 0.9


@pytest.mark.unit
def test_keep_large_components_drops_small_components():
    array = np.zeros((100, 100), dtype=np.uint8)
    array[5:45, 5:95] = 1  # 3600 px
    array[55:85, 5:95] = 1  # 2700 px
    array[92:95, 92:95] = 1  # speck
    mask = sitk.GetImageFromArray(array)

    kept = sitk.GetArrayFromImage(Mask(mask=mask).keep_large_components(min_fraction_of_largest=0.2)) > 0

    assert kept[5:45, 5:95].all()
    assert kept[55:85, 5:95].all()
    assert not kept[92:95, 92:95].any()


@pytest.mark.unit
def test_keep_large_components_of_an_empty_mask_is_empty():
    mask = sitk.GetImageFromArray(np.zeros((20, 20), dtype=np.uint8))

    kept = sitk.GetArrayFromImage(Mask(mask=mask).keep_large_components())

    assert not kept.any()
