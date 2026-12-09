import numpy as np
import pytest
import torch

from hist3d.registration.deformable_spline import DeformableSplineInstanceOptimization


def _volumes():
    """A flat slab as the fixed node and a domed one as the moving node, with a speck next to it."""
    rng = np.random.default_rng(0)
    fixed = np.zeros((16, 16, 16), dtype=np.float32)
    fixed[5:10, 3:13, 3:13] = 1 + rng.random((5, 10, 10))
    moving = np.zeros_like(fixed)
    moving[4:10, 3:13, 3:13] = 1 + rng.random((6, 10, 10))
    moving[4, 3:5, 3:13] = 0  # the dome: the top slice only covers the middle
    moving[4, 11:13, 3:13] = 0
    return fixed, moving


def _model(**kwargs):
    fixed, moving = _volumes()
    model = DeformableSplineInstanceOptimization(
        fixed_img=fixed,
        moving_img=moving,
        pixel_spacing_um=100.0,
        affine_matrix=torch.eye(3, 4).unsqueeze(0),
        is_3d=True,
        resolution_schedule=[1.0],
        loss_name="masked_mi",
        reg_loss_name="diffusion",
        reg_loss_coeff=5e4,
        control_point_spacing_um=500.0,
        save_hyperparameters=False,
        **kwargs,
    )
    torch.manual_seed(0)
    with torch.no_grad():
        model.cp_grid.normal_(0, 0.01)
    model.log = lambda *args, **kwargs: None
    return model


def _batch(model):
    return {key: value.unsqueeze(0) for key, value in model.dataset[0].items() if key in ("fixed_img", "moving_img")}


@pytest.mark.unit
def test_the_defaults_give_the_loss_of_the_intersection_without_shape_term():
    # What every H&E/micro-CT deformable and the round 6 LSFM deformable compute, written out.
    model = _model()
    batch = _batch(model)
    warped = model.forward(batch["moving_img"])
    fixed_valid, warped_valid = model._get_validity_masks(batch)
    sim = model.loss_func(batch["fixed_img"], warped, mask=fixed_valid & warped_valid)
    field = model._get_dense_field(batch["moving_img"].size()).permute(0, 4, 1, 2, 3)
    expected = sim + model.reg_loss_coeff * model.reg_loss(field)

    assert torch.allclose(model.training_step(batch, 0), expected)


@pytest.mark.unit
def test_the_union_counts_where_the_outlines_differ():
    intersection = _model()
    union = _model(overlap_mask_mode="union")

    assert not torch.allclose(intersection.training_step(_batch(intersection), 0), union.training_step(_batch(union), 0))


@pytest.mark.unit
def test_the_shape_loss_is_zero_on_the_same_outline_and_pulls_the_control_points_otherwise():
    model = _model(shape_loss_coeff=1.0)
    with torch.no_grad():
        model.cp_grid.zero_()
    batch = _batch(model)

    same_outline = {"fixed_img": batch["fixed_img"], "moving_img": batch["fixed_img"]}
    assert model._compute_shape_loss(same_outline).item() == pytest.approx(0, abs=1e-6)
    loss = model._compute_shape_loss(batch)
    loss.backward()
    assert loss.item() > 0
    assert model.cp_grid.grad.abs().sum() > 0


@pytest.mark.unit
def test_an_unknown_overlap_mask_mode_is_refused():
    with pytest.raises(ValueError):
        _model(overlap_mask_mode="both")
