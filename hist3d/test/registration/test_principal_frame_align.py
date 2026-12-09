import numpy as np
import pytest
import SimpleITK as sitk
import torch

from hist3d.registration.initial_alignment_3d import (
    PrincipalFrameAlign3D,
    clean_binary_mask,
    isolate_main_object,
)


def ellipsoid(shape=(40, 70, 80), radii=(9, 26, 16), centre=None):
    """A binary ellipsoid, anisotropic enough that a wrong orientation is visible."""
    centre = centre if centre is not None else [size // 2 for size in shape]
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    inside = ((z - centre[0]) / radii[0]) ** 2 + ((y - centre[1]) / radii[1]) ** 2 + ((x - centre[2]) / radii[2]) ** 2 <= 1
    return inside.astype(np.float32)


def to_sitk(array, spacing_mm=0.0075):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((spacing_mm,) * 3)
    return image


@pytest.mark.unit
def test_clean_binary_mask_keeps_the_node_and_drops_what_hangs_off_it():
    mask = ellipsoid()
    # a thin bridge to a lump of tissue, the shape the LSFM segmentation hands over
    mask[18:22, 20:60, 60:64] = 1
    mask[14:26, 10:30, 62:78] = 1

    cleaned = clean_binary_mask(mask, radius=3)

    assert cleaned.sum() < mask.sum()
    # the node is kept, the lump on the other side of the bridge is gone
    assert cleaned[20, 35, 40] == 1
    assert cleaned[20, 20, 70] == 0


@pytest.mark.unit
def test_clean_binary_mask_is_a_no_op_without_a_radius():
    mask = ellipsoid()

    assert np.array_equal(clean_binary_mask(mask, radius=0), mask)


@pytest.mark.unit
def test_clean_binary_mask_keeps_the_mask_when_the_opening_empties_it():
    mask = ellipsoid(radii=(2, 3, 2))

    # an opening larger than the object would leave nothing to align, so the mask comes back as it is
    assert clean_binary_mask(mask, radius=8).sum() == mask.sum()


@pytest.mark.unit
def test_isolate_main_object_drops_the_lump_but_keeps_the_node_whole():
    # What the affine needs: the node at the size the segmentation drew it, without the tissue the
    # opening detaches. clean_binary_mask returns it eroded, which is right for reading an
    # orientation off it and wrong for placing a boundary.
    mask = ellipsoid()
    mask[18:22, 20:60, 60:64] = 1
    mask[14:26, 10:30, 62:78] = 1

    isolated = isolate_main_object(mask, radius=3)
    eroded = clean_binary_mask(mask, radius=3)

    assert isolated[20, 20, 70] == 0  # the lump on the other side of the bridge is gone
    assert isolated.sum() > eroded.sum()  # but the node keeps its own border
    assert np.all(isolated <= mask)  # and nothing is invented


@pytest.mark.unit
def test_isolate_main_object_is_a_no_op_without_a_radius():
    mask = ellipsoid()

    assert np.array_equal(isolate_main_object(mask, radius=0), mask)


@pytest.mark.unit
def test_isolate_main_object_keeps_the_mask_when_the_opening_empties_it():
    mask = ellipsoid(radii=(2, 3, 2))

    assert isolate_main_object(mask, radius=8).sum() == mask.sum()


@pytest.mark.unit
def test_candidate_rotations_are_the_24_proper_rotations_without_reflection():
    aligner = PrincipalFrameAlign3D(fixed_img=to_sitk(ellipsoid()), moving_img=to_sitk(ellipsoid()), allow_reflection=False)
    volume = torch.as_tensor(ellipsoid(), dtype=torch.float32, device=aligner.device)[None, None]

    candidates = aligner.candidate_rotations(volume, volume)

    assert len(candidates) == 24
    for rotation, scale in candidates:
        assert torch.allclose(rotation @ rotation.T, torch.eye(3, device=rotation.device), atol=1e-4)
        assert torch.det(rotation) > 0  # a reflection is not a rigid motion
        assert scale.shape == (3,)


@pytest.mark.unit
def test_alignment_recovers_a_rotation_far_outside_the_sign_search_range(tmp_path):
    # 120 degrees about z: reachable by a principal-frame candidate, not by a 90 degree permutation
    # plus the 20 degree clamp of the sign search, which is what some of our nodes need.
    fixed = ellipsoid()
    moving = np.rot90(fixed, k=1, axes=(1, 2))
    moving = np.pad(moving, ((0, 0), (0, 0), (0, max(0, fixed.shape[2] - moving.shape[2]))))[:, : fixed.shape[1], : fixed.shape[2]]

    aligner = PrincipalFrameAlign3D(
        fixed_img=to_sitk(fixed),
        moving_img=to_sitk(moving.copy()),
        clean_radius_um=0.0,
        refine_steps=60,
        log_dir=str(tmp_path / "guesser"),
    )
    model = aligner.run()

    assert aligner.best_loss < 0.15
    assert model.best_perm_xyz == [0, 1, 2]
    assert model.affine_matrix.shape == (1, 3, 4)


@pytest.mark.unit
def test_alignment_reuses_its_checkpoint_only_for_the_same_data(tmp_path):
    fixed, moving = ellipsoid(), ellipsoid(radii=(8, 24, 15))
    kwargs = dict(clean_radius_um=0.0, refine_steps=20, candidates_to_refine=4, log_dir=str(tmp_path / "guesser"))

    first = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), **kwargs)
    first.run()

    # same data: the saved transform comes back instead of being searched again
    again = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), **kwargs)
    again.run()
    assert again.all_results == []

    # other data: a stale checkpoint must not be handed back, the way the z-refinement one was
    other = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(ellipsoid(shape=(40, 70, 82))), **kwargs)
    other.run()
    assert other.all_results != []


@pytest.mark.unit
def test_candidate_scales_respect_the_anisotropy_bound():
    # The moving node is twice as thick as the fixed one along z only: unbounded, the candidate
    # scales would differ by a factor of about 2 between axes.
    fixed, moving = ellipsoid(radii=(9, 26, 16)), ellipsoid(radii=(18, 26, 16))
    aligner = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), max_anisotropy=1.3)
    as_tensor = lambda array: torch.as_tensor(array, dtype=torch.float32, device=aligner.device)[None, None]  # noqa: E731

    for _, scale in aligner.candidate_rotations(as_tensor(fixed), as_tensor(moving)):
        assert (scale.max() / scale.min()).item() <= 1.3 + 1e-4
        assert scale.min().item() >= 0.6 - 1e-4 and scale.max().item() <= 1.6 + 1e-4


@pytest.mark.unit
def test_refined_scale_respects_the_anisotropy_bound(tmp_path):
    fixed, moving = ellipsoid(radii=(9, 26, 16)), ellipsoid(radii=(18, 26, 16))
    aligner = PrincipalFrameAlign3D(
        fixed_img=to_sitk(fixed),
        moving_img=to_sitk(moving),
        clean_radius_um=0.0,
        refine_steps=40,
        candidates_to_refine=4,
        max_anisotropy=1.3,
        log_dir=str(tmp_path / "guesser"),
    )
    aligner.run()

    scale = np.asarray(torch.load(tmp_path / "guesser" / "final_parameters.pth", weights_only=False)["state_dict"]["scale_xyz"])
    assert scale.max() / scale.min() <= 1.3 + 1e-3


@pytest.mark.unit
def test_checkpoint_above_the_anisotropy_bound_is_searched_again(tmp_path):
    fixed, moving = ellipsoid(), ellipsoid(radii=(8, 24, 15))
    kwargs = dict(clean_radius_um=0.0, refine_steps=20, candidates_to_refine=4, log_dir=str(tmp_path / "guesser"))

    # a checkpoint written without the bound, the way the runs before it were
    PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), max_anisotropy=None, **kwargs).run()
    path = tmp_path / "guesser" / "final_parameters.pth"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["state_dict"]["scale_xyz"] = [0.72, 1.03, 1.6]
    torch.save(checkpoint, path)

    again = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), max_anisotropy=1.3, **kwargs)
    again.run()
    assert again.all_results != []


@pytest.mark.unit
def test_checkpoint_within_the_anisotropy_bound_is_reused(tmp_path):
    fixed, moving = ellipsoid(), ellipsoid(radii=(8, 24, 15))
    kwargs = dict(clean_radius_um=0.0, refine_steps=20, candidates_to_refine=4, log_dir=str(tmp_path / "guesser"))

    # written without the bound but within it, as in our data: kept as it is
    PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), max_anisotropy=None, **kwargs).run()
    path = tmp_path / "guesser" / "final_parameters.pth"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["state_dict"]["scale_xyz"] = [0.965, 1.008, 1.185]
    torch.save(checkpoint, path)

    again = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), max_anisotropy=1.3, **kwargs)
    again.run()
    assert again.all_results == []


def chiral_node(shape=(40, 70, 80)):
    """An ellipsoid with two bumps placed so that it differs from its mirror image."""
    node = ellipsoid(shape=shape)
    node = np.maximum(node, ellipsoid(shape=shape, radii=(6, 8, 8), centre=(20, 35, 52)))
    node = np.maximum(node, ellipsoid(shape=shape, radii=(5, 7, 7), centre=(26, 58, 40)))
    return node


@pytest.mark.unit
def test_candidates_include_the_24_reflections_by_default():
    aligner = PrincipalFrameAlign3D(fixed_img=to_sitk(ellipsoid()), moving_img=to_sitk(ellipsoid()))
    volume = torch.as_tensor(ellipsoid(), dtype=torch.float32, device=aligner.device)[None, None]

    determinants = [torch.det(rotation).item() for rotation, _ in aligner.candidate_rotations(volume, volume)]

    assert len(determinants) == 48
    assert sum(det < 0 for det in determinants) == 24
    assert np.allclose(np.abs(determinants), 1, atol=1e-4)


@pytest.mark.unit
def test_alignment_recovers_a_mirrored_volume(tmp_path):
    # The LSFM volume is the mirror image of the micro-CT node, which no rotation fits.
    fixed = chiral_node()
    moving = fixed[:, :, ::-1].copy()
    kwargs = dict(clean_radius_um=0.0, refine_steps=60)

    mirrored = PrincipalFrameAlign3D(fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), log_dir=str(tmp_path / "with"), **kwargs)
    mirrored.run()
    rotations_only = PrincipalFrameAlign3D(
        fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), allow_reflection=False, log_dir=str(tmp_path / "without"), **kwargs
    )
    rotations_only.run()

    stored = torch.load(tmp_path / "with" / "final_parameters.pth", weights_only=False)["state_dict"]
    assert np.linalg.det(stored["rotation"]) < 0
    assert mirrored.best_loss < 0.05
    assert mirrored.best_loss < rotations_only.best_loss - 0.02


@pytest.mark.unit
def test_alignment_keeps_a_rotation_when_the_volume_is_not_mirrored(tmp_path):
    fixed = chiral_node()
    moving = np.rot90(fixed, k=2, axes=(1, 2)).copy()  # 180 degrees about z, no mirror

    aligner = PrincipalFrameAlign3D(
        fixed_img=to_sitk(fixed), moving_img=to_sitk(moving), clean_radius_um=0.0, refine_steps=60, log_dir=str(tmp_path)
    )
    aligner.run()

    stored = torch.load(tmp_path / "final_parameters.pth", weights_only=False)["state_dict"]
    assert np.linalg.det(stored["rotation"]) > 0
    assert aligner.best_loss < 0.05
