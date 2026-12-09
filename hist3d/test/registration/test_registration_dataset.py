import numpy as np
import pandas as pd
import pytest
import torch

from hist3d.registration.dataset import RegistrationDataset


def make_dataset(rng, **kwargs):
    config = dict(
        fixed_img=rng.random((10, 30, 24)).astype(np.float32),
        moving_img=rng.random((16, 20, 27)).astype(np.float32),
        fixed_mask=(rng.random((10, 30, 24)) > 0.5).astype(np.float32),
        moving_mask=(rng.random((16, 20, 27)) > 0.5).astype(np.float32),
        is_3d=True,
        interpolation_mode="trilinear",
        padding=np.min,
        center_padding=True,
    )
    config.update(kwargs)
    return RegistrationDataset(**config)


def assert_same_sample(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], torch.Tensor):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        else:
            assert a[key] == b[key]


def test_full_resolution_is_prepared_once_across_scale_factors(monkeypatch):
    dataset = make_dataset(np.random.default_rng(0))
    calls = []
    align = dataset.align_images_with_padding
    monkeypatch.setattr(dataset, "align_images_with_padding", lambda *args: calls.append(1) or align(*args))

    for scale in (0.25, 0.5, 1, 0.25, 0.5):
        dataset.set_new_scale_factor(scale)
        dataset[0]

    assert len(calls) == 1


@pytest.mark.parametrize("scale", [0.25, 0.5, 1])
def test_sample_does_not_depend_on_the_scale_factors_visited_before(scale):
    visited = make_dataset(np.random.default_rng(0), max_cache_size=1)
    for previous in (1, 0.25, 0.5):
        visited.set_new_scale_factor(previous)
        visited[0]
    visited.set_new_scale_factor(scale)

    fresh = make_dataset(np.random.default_rng(0), current_scale_factor=scale)

    assert_same_sample(visited[0], fresh[0])


def test_replacing_an_image_without_clearing_the_cache_rebuilds_it():
    # What initial_alignment_3d.py does with the permuted moving volume.
    dataset = make_dataset(np.random.default_rng(0), current_scale_factor=0.5)
    dataset[0]
    permuted = np.random.default_rng(1).random((12, 22, 25)).astype(np.float32)
    dataset.moving_img = [permuted]

    fresh = make_dataset(np.random.default_rng(0), current_scale_factor=0.5)
    fresh.moving_img = [permuted]

    assert_same_sample(dataset[0], fresh[0])


def test_padding_info_needs_no_sample_and_matches_the_full_resolution_one():
    dataset = make_dataset(np.random.default_rng(0), current_scale_factor=0.25)
    dataset[0]
    dataset.release_full_resolution()
    dataset.clear_cache()

    info = dataset.get_padding_info(0)

    assert dataset._prepared == {} and dataset._cache == {}
    dataset.set_new_scale_factor(1)
    sample = dataset[0]
    assert info["final_shape"] == sample["fixed_img"].shape
    assert info["fixed_pad"] == sample["fixed_pad"]
    assert info["moving_pad"] == sample["moving_pad"]
    assert info["fixed_input_shape"] == (10, 30, 24)
    assert info["moving_input_shape"] == (16, 20, 27)


def test_uncached_full_resolution_sample_is_a_copy():
    dataset = make_dataset(np.random.default_rng(0), max_cache_size=0, current_scale_factor=1)
    first = dataset[0]["moving_img"].clone()

    dataset[0]["moving_img"].zero_()

    torch.testing.assert_close(dataset[0]["moving_img"], first, rtol=0, atol=0)


def test_landmarks_are_scaled_from_the_padded_ones_without_accumulating():
    rng = np.random.default_rng(0)
    fixed_landmarks = pd.DataFrame({"height": [1.0, 5.0], "width": [2.0, 6.0], "z": [3.0, 4.0]})
    moving_landmarks = pd.DataFrame({"height": [2.0, 3.0], "width": [4.0, 5.0], "z": [1.0, 2.0]})
    dataset = make_dataset(rng, fixed_landmarks=fixed_landmarks, moving_landmarks=moving_landmarks)

    dataset.set_new_scale_factor(1)
    full = dataset[0]["fixed_landmarks"]
    for scale in (0.5, 0.5, 0.25):
        dataset.set_new_scale_factor(scale)
        torch.testing.assert_close(dataset[0]["fixed_landmarks"], full * scale)

    # The caller's landmarks are not modified.
    assert fixed_landmarks["height"].tolist() == [1.0, 5.0]


def test_get_tensor_normalizes_integer_images_like_the_float64_formula():
    img = np.random.default_rng(0).integers(100, 60000, (7, 9, 11), dtype=np.uint16)

    expected = ((img - img.min()) / (img.max() - img.min())).astype(np.float32)

    np.testing.assert_array_equal(RegistrationDataset.get_tensor(img, is_3d=True)[0].numpy(), expected)
    # The input is left untouched.
    assert img.dtype == np.uint16
