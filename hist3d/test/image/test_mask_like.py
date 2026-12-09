import numpy as np
import pytest
import SimpleITK as sitk

from hist3d.image.mask import keep_largest_tissue_component, mask_like


@pytest.mark.unit
def test_the_image_keeps_its_values_inside_the_segmentation_and_its_grid():
    image = sitk.GetImageFromArray(np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4))
    image.SetSpacing((0.5, 0.5, 2.0))
    segmented = np.zeros((2, 3, 4), dtype=np.float32)
    segmented[1, 1:, 2:] = 7.0

    masked = mask_like(image, sitk.GetImageFromArray(segmented))

    expected = np.where(segmented > 0, sitk.GetArrayFromImage(image), 0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(masked), expected)
    assert masked.GetSpacing() == image.GetSpacing()


@pytest.mark.unit
def test_a_segmentation_of_another_grid_is_refused():
    image = sitk.GetImageFromArray(np.ones((2, 3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        mask_like(image, sitk.GetImageFromArray(np.ones((2, 3, 5), dtype=np.float32)))


@pytest.mark.unit
def test_only_the_largest_tissue_component_is_kept():
    array = np.zeros((6, 6, 6), dtype=np.float32)
    array[1:4, 1:4, 1:4] = 2.0
    array[5, 5, 5] = 3.0
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.5, 0.5, 2.0))

    kept = keep_largest_tissue_component(image)

    expected = array.copy()
    expected[5, 5, 5] = 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(kept), expected)
    assert kept.GetSpacing() == image.GetSpacing()
