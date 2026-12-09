import numpy as np
import pytest
import torch

from hist3d.registration.affine import AffineInstanceOptimization


def blob(shape=(24, 40, 52), radii=(7, 14, 18)):
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    centre = [s // 2 for s in shape]
    inside = ((z - centre[0]) / radii[0]) ** 2 + ((y - centre[1]) / radii[1]) ** 2 + ((x - centre[2]) / radii[2]) ** 2 <= 1
    return inside.astype(np.float32)


def build(affine_matrix=None, **kwargs):
    return AffineInstanceOptimization(
        fixed_img=blob(),
        moving_img=blob(),
        is_3d=True,
        interpolation_mode="trilinear",
        resolution_schedule=[(0, 1.0)],
        random_noise_factor_param_init=0.0,
        affine_matrix=affine_matrix,
        **kwargs,
    )


def voxel_scale(model):
    """Singular values of the transform in voxel space, which are its physical scale factors."""
    matrix = model._get_combined_affine_matrix()[0, :, :3].detach()
    conjugation = model.conjugation
    return np.linalg.svd((conjugation @ matrix @ torch.linalg.inv(conjugation)).numpy(), compute_uv=False)


@pytest.mark.unit
def test_free_affine_is_unchanged_when_no_bounds_are_given():
    model = build()

    assert model.similarity_bounds is None
    assert isinstance(model.affine_matrix, torch.nn.Parameter)
    assert model.affine_matrix.shape == (1, 3, 4)


def physical_guess(shape, rotation, translation=(0.1, -0.2, 0.05)):
    """A rotation of the volume, written in the normalized coordinates affine_grid works in."""
    depth, height, width = shape
    half = np.diag([(width - 1) / 2.0, (height - 1) / 2.0, (depth - 1) / 2.0])
    linear = np.linalg.inv(half) @ rotation @ half
    return torch.as_tensor(np.concatenate([linear, np.array(translation)[:, None]], axis=1)[None], dtype=torch.float32)


@pytest.mark.unit
def test_bounded_affine_starts_from_the_initial_guess():
    # A rotation of the volume, with no scale, has to be reproduced and not perturbed: the affine
    # refines the alignment the guesser found, it does not restart the search.
    angle = np.deg2rad(30.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    guess = physical_guess(blob().shape, rotation)

    model = build(affine_matrix=guess, similarity_bounds=(0.7, 1.5))

    assert torch.allclose(model._get_combined_affine_matrix(), guess, atol=1e-4)


@pytest.mark.unit
def test_a_rotation_of_the_volume_is_not_clipped_by_the_anisotropy_bound():
    # The same rotation written straight into the normalized matrix, the way _build_rigid_affine_matrix
    # does, is a 1.3:1 stretch of the volume on a grid this far from cubic. The bound is on the
    # physical scale, so it must accept the first and not the second.
    angle = np.deg2rad(30.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    shape = blob().shape

    physical = voxel_scale(build(affine_matrix=physical_guess(shape, rotation), similarity_bounds=(0.5, 2.0)))
    naive = torch.as_tensor(np.concatenate([rotation, np.zeros((3, 1))], axis=1)[None], dtype=torch.float32)
    normalized = voxel_scale(build(affine_matrix=naive, similarity_bounds=(0.5, 2.0)))

    assert np.allclose(physical, 1.0, atol=1e-3)
    assert normalized.max() / normalized.min() > 1.25


@pytest.mark.unit
def test_bounded_affine_projects_a_guess_that_is_too_anisotropic():
    # The guesser has its own scale bounds and can hand over 1.7:1; the affine must not inherit it.
    guess = torch.eye(3, 4)[None].clone()
    guess[0, 0, 0], guess[0, 1, 1], guess[0, 2, 2] = 1.6, 1.0, 0.7

    model = build(affine_matrix=guess, similarity_bounds=(0.5, 2.0), max_anisotropy=1.3)
    scale = voxel_scale(model)

    assert scale.max() / scale.min() <= 1.3 + 1e-4


@pytest.mark.unit
@pytest.mark.parametrize("bounds", [(0.8, 1.2), (0.9, 1.1)])
def test_scale_stays_inside_its_bounds_however_the_parameters_move(bounds):
    model = build(affine_matrix=torch.eye(3, 4)[None].clone(), similarity_bounds=bounds)

    with torch.no_grad():
        model.log_scale += torch.tensor([5.0, -5.0, 0.0])  # a step no optimizer would take, but nothing forbids it
    scale = voxel_scale(model)

    assert scale.min() >= bounds[0] - 1e-4
    assert scale.max() <= bounds[1] + 1e-4


@pytest.mark.unit
def test_bounded_affine_cannot_shear():
    # Equal scale factors mean the transform is a rotation times a scalar, so a mask cannot be
    # skewed onto whatever tissue clings to it, which is what the free matrix does.
    model = build(affine_matrix=torch.eye(3, 4)[None].clone(), similarity_bounds=(0.9, 1.1), max_anisotropy=1.0)

    with torch.no_grad():
        model.rotation_angles += torch.tensor([0.1, -0.05, 0.2])
        model.log_scale += torch.tensor([1.0, -1.0, 0.5])
    matrix = model._get_combined_affine_matrix()[0, :, :3].detach()
    conjugation = model.conjugation
    physical = (conjugation @ matrix @ torch.linalg.inv(conjugation)).numpy()

    scale = np.linalg.svd(physical, compute_uv=False)
    assert np.allclose(scale, scale[0], atol=1e-4)
    # a rotation times a scalar keeps angles: M M^T is a multiple of the identity
    assert np.allclose(physical @ physical.T, scale[0] ** 2 * np.eye(3), atol=1e-3)


@pytest.mark.unit
def test_rotation_refinement_is_bounded():
    model = build(affine_matrix=torch.eye(3, 4)[None].clone(), similarity_bounds=(0.8, 1.2), max_rotation_deg=10.0)

    with torch.no_grad():
        model.rotation_angles += torch.tensor([3.0, -3.0, 3.0])
    model._get_combined_affine_matrix()

    assert torch.all(model.rotation_angles.abs() <= np.deg2rad(10.0) + 1e-6)


@pytest.mark.unit
def test_the_optimizer_only_gets_the_bounded_parameters():
    model = build(affine_matrix=torch.eye(3, 4)[None].clone(), similarity_bounds=(0.8, 1.2))

    groups = model.configure_optimizers()["optimizer"].param_groups
    names = {id(p) for group in groups for p in group["params"]}

    assert names == {id(model.rotation_angles), id(model.log_scale), id(model.translation)}


@pytest.mark.unit
def test_checkpoint_carries_the_combined_matrix_downstream():
    # Everything after the affine reads state_dict["affine_matrix"], so the bounded mode has to
    # write it there the way the free and rigid modes do.
    model = build(affine_matrix=torch.eye(3, 4)[None].clone(), similarity_bounds=(0.8, 1.2))
    checkpoint = {"state_dict": {}}

    model.on_save_checkpoint(checkpoint)

    assert checkpoint["state_dict"]["affine_matrix"].shape == (1, 3, 4)
    for name in ("rotation_angles", "log_scale", "translation"):
        assert name in checkpoint["state_dict"]


@pytest.mark.unit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to mix devices")
def test_bounded_affine_accepts_a_guess_that_is_already_on_the_gpu():
    # The initial guesser runs on the GPU and returns its matrix there, so the decomposition has to
    # bring it back rather than assume where it lives.
    guess = torch.eye(3, 4)[None].clone().cuda()

    model = build(affine_matrix=guess, similarity_bounds=(0.8, 1.2))
    model = model.cuda()

    assert model._get_combined_affine_matrix().device.type == "cuda"


@pytest.mark.unit
def test_bounded_affine_keeps_the_mirror_of_the_initial_guess():
    # Some LSFM volumes are mirror images of the micro-CT, which the initial alignment
    # answers with a reflection. Dropping it onto the nearest rotation would undo that alignment.
    angle = np.deg2rad(30.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    guess = physical_guess(blob().shape, rotation @ np.diag([1.0, 1.0, -1.0]))

    model = build(affine_matrix=guess, similarity_bounds=(0.7, 1.5))
    matrix = model._get_combined_affine_matrix()

    assert torch.allclose(matrix, guess, atol=1e-4)
    assert torch.det(matrix[0, :, :3]) < 0
