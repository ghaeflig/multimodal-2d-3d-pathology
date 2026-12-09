"""Tests for the joint per-patch H&E <-> micro-CT refinement.

The volume is synthetic but the geometry is the real one: an H&E plane is cut out of a CT volume
at a known depth and displaced by a known in-plane transform, and the optimiser has to recover it.
"""

import numpy as np
import pytest
import torch

from hist3d.registration.patch_z_refinement import (
    PatchPlaneToVolRefinement,
    build_patch_locations_from_he,
)

CT_PATCH_SIZE = 32
Z_SEARCH_BELOW = 6
Z_SEARCH_ABOVE = 2


def _synthetic_volume(shape=(24, 160, 160), seed=0):
    """A CT-like volume whose texture changes smoothly with z.

    Each slice holds a different blob pattern, so matching the wrong z is measurably worse and
    the z search has a well-defined optimum.
    """
    rng = np.random.default_rng(seed)
    D, H, W = shape
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    volume = np.zeros(shape, dtype=np.float32)
    for z in range(D):
        img = np.zeros((H, W), dtype=np.float32)
        for _ in range(12):
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
            radius = rng.uniform(6, 16)
            img += np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius**2)))
        # Blend neighbouring z so the volume is smooth in depth, like real tissue.
        volume[z] = img
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    volume = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, volume)

    volume -= volume.min()
    volume /= volume.max()
    return (volume * 255.0).astype(np.float32)


def _plane_at(volume, z, shift=(0, 0)):
    """Extract an axis-aligned plane at integer depth ``z``, shifted in-plane by ``shift`` (dx, dy).

    The shift is applied so that the H&E sits at ``+shift`` relative to the CT: recovering it
    requires the model's in-plane translation to converge to ``-shift``.
    """
    dx, dy = shift
    return np.roll(np.roll(volume[z], dy, axis=0), dx, axis=1).astype(np.float32)


def _patch_df(he_np, mask_np, z_plane, ct_patch_size=CT_PATCH_SIZE):
    """Patch locations on a regular grid, with every corner at the same known plane z."""

    class _FlatMapper:
        """Stand-in for PlaneCoordinateMapper: a flat, non-oblique plane at ``z_plane``."""

        def map_points_plane_to_volume(self, points_yx):
            out = np.zeros((len(points_yx), 3), dtype=np.float64)
            out[:, 0] = points_yx[:, 1]
            out[:, 1] = points_yx[:, 0]
            out[:, 2] = z_plane
            return out

    return build_patch_locations_from_he(
        he_np=he_np,
        mask_np=mask_np,
        plane_mapper=_FlatMapper(),
        ct_patch_size=ct_patch_size,
        tissue_threshold=0.0,
        z_offset=0.0,
        step=ct_patch_size,
    )


def _build(he_np, ct_np, patch_df, **kwargs):
    defaults = dict(
        ct_patch_size=CT_PATCH_SIZE,
        z_search_below=Z_SEARCH_BELOW,
        z_search_above=Z_SEARCH_ABOVE,
        loss_name="lncc",
        lr=5e-2,
        batch_size=16,
        smoothness_weight=0.0,
        occupancy_weight=0.0,
    )
    defaults.update(kwargs)
    return PatchPlaneToVolRefinement(he_np=he_np, ct_np=ct_np, patch_locations_df=patch_df, **defaults)


@pytest.fixture(scope="module")
def volume():
    return _synthetic_volume()


def test_slab_covers_search_range_and_is_smaller_than_the_volume(volume):
    """The slab spans exactly the search range, not the whole volume."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df)
    slab = model._dataset.ct_slab

    assert slab.shape[0] == Z_SEARCH_BELOW + Z_SEARCH_ABOVE + 1
    assert slab.shape[1:] == volume.shape[1:]  # full x/y extent is kept
    assert slab.nbytes < volume.nbytes
    assert model._dataset.z_slab_origin == z_true - Z_SEARCH_BELOW


def test_slab_spans_the_union_of_anchors_in_legacy_mode(volume):
    """Without a global z-reference the slab still works — it just spans every anchor."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)
    # Give patches different plane depths so their anchors differ.
    patch_df.loc[: len(patch_df) // 2, ["z_plane_tl", "z_plane_tr", "z_plane_br", "z_plane_bl"]] = z_true - 3

    model = _build(he_np, volume, patch_df, use_global_z_reference=False)
    anchors = model._dataset.z_anchor

    assert anchors.min() < anchors.max()  # legacy mode really does vary the anchor
    expected_depth = int(anchors.max() - anchors.min()) + Z_SEARCH_BELOW + Z_SEARCH_ABOVE + 1
    assert model._dataset.ct_slab.shape[0] == expected_depth


def test_identity_transform_reproduces_the_patch_footprint(volume):
    """At identity, slab sampling returns exactly the patch's axis-aligned CT footprint."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)
    model = _build(he_np, volume, patch_df, normalize=False)

    idx = torch.tensor([3], dtype=torch.long)
    identity = {
        "tz": torch.zeros(1),
        "txy": torch.zeros(1, 2),
        "rz": torch.zeros(1, 1),
        "s": torch.ones(1, 1),
    }
    with torch.no_grad():
        sampled = model._sample_ct_slice(idx, override=identity)[0, 0].numpy()

    row = model.patch_locations_df.iloc[3]
    x0, y0 = int(row["x_ct"]), int(row["y_ct"])
    expected = volume[z_true, y0 : y0 + CT_PATCH_SIZE, x0 : x0 + CT_PATCH_SIZE]

    np.testing.assert_allclose(sampled, expected, atol=1e-3)


def test_translation_reads_real_ct_not_replicated_border(volume):
    """A shifted patch reads the neighbouring CT, which is what makes tx/ty well-posed.

    This is the property the old fixed-size cube could not provide: with a per-patch cube the
    shifted sample would come back as replicated edge voxels.
    """
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)
    model = _build(he_np, volume, patch_df, normalize=False)

    idx = torch.tensor([3], dtype=torch.long)
    shift = 5.0
    override = {
        "tz": torch.zeros(1),
        "txy": torch.tensor([[shift, 0.0]]),
        "rz": torch.zeros(1, 1),
        "s": torch.ones(1, 1),
    }
    with torch.no_grad():
        sampled = model._sample_ct_slice(idx, override=override)[0, 0].numpy()

    row = model.patch_locations_df.iloc[3]
    x0, y0 = int(row["x_ct"]), int(row["y_ct"])
    expected = volume[z_true, y0 : y0 + CT_PATCH_SIZE, x0 + int(shift) : x0 + int(shift) + CT_PATCH_SIZE]

    np.testing.assert_allclose(sampled, expected, atol=1e-3)


def test_grid_search_recovers_known_depth(volume):
    """The z-only initialisation finds the depth the H&E was cut from."""
    z_true = 14
    z_plane = 18  # the plane-to-volume estimate is 4 voxels too deep
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_plane)

    model = _build(he_np, volume, patch_df)
    model._initialize_delta_z_from_grid_search()

    recovered_z = model._absolute_z().detach().numpy()
    assert np.abs(np.median(recovered_z) - z_true) <= 1.0


def test_joint_optimisation_recovers_inplane_translation(volume):
    """The joint step recovers a known in-plane shift on top of a known depth."""
    z_true = 14
    # Within the +/-10% bound (+/-3.2 vox at ct_patch_size=32): the model must converge to -shift.
    shift = (2, -2)
    he_np = _plane_at(volume, z_true, shift=shift)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df, transform_model=("tz", "tx", "ty"))
    model.run(max_epochs=60, saving_dir="/tmp/claude-1020/lightning_logs_test", enable_checkpointing=False, devices=1)

    t = model.inplane_translation.detach().numpy()
    # Interior patches only: patches on the tissue border see the volume edge.
    df = model.patch_locations_df
    interior = (
        (df["x_ct"] > CT_PATCH_SIZE)
        & (df["x_ct"] < he_np.shape[1] - 2 * CT_PATCH_SIZE)
        & (df["y_ct"] > CT_PATCH_SIZE)
        & (df["y_ct"] < he_np.shape[0] - 2 * CT_PATCH_SIZE)
    ).values

    assert np.abs(np.median(t[interior, 0]) - (-shift[0])) < 1.5
    assert np.abs(np.median(t[interior, 1]) - (-shift[1])) < 1.5


def test_bounds_are_respected(volume):
    """Parameters stay inside their bounds under hard clamping."""
    z_true = 14
    he_np = _plane_at(volume, z_true, shift=(20, 20))  # far beyond the translation bound
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(
        he_np,
        volume,
        patch_df,
        inplane_translation_bounds_fraction=0.1,
        use_soft_constraints=False,
    )
    model.run(max_epochs=15, saving_dir="/tmp/claude-1020/lightning_logs_test", enable_checkpointing=False, devices=1)

    t_max = 0.1 * CT_PATCH_SIZE
    t = model.inplane_translation.detach().numpy()
    assert t.min() >= -t_max - 1e-4
    assert t.max() <= t_max + 1e-4

    dz = model.delta_z.detach().numpy()
    assert dz.min() >= -Z_SEARCH_BELOW - 1e-4
    assert dz.max() <= Z_SEARCH_ABOVE + 1e-4


def test_disabled_parameters_stay_at_identity(volume):
    """transform_model excludes parameters from the optimiser and pins them at identity."""
    z_true = 14
    he_np = _plane_at(volume, z_true, shift=(3, 3))
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df, transform_model=("tz", "tx", "ty"))
    model.run(max_epochs=10, saving_dir="/tmp/claude-1020/lightning_logs_test", enable_checkpointing=False, devices=1)

    # rz and s were disabled: untouched at identity.
    np.testing.assert_allclose(model.inplane_rotation.detach().numpy(), 0.0)
    np.testing.assert_allclose(model.inplane_scale.detach().numpy(), 1.0)

    # ...and absent from the refined output.
    refined = model.get_refined_patch_locations()
    np.testing.assert_allclose(refined["rz_deg"].values, 0.0)
    np.testing.assert_allclose(refined["scale"].values, 1.0)


def test_quality_flags_are_reported_not_dropped(volume):
    """Every patch survives; low-confidence ones are flagged."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df)
    model._initialize_delta_z_from_grid_search()

    refined = model.get_refined_patch_locations()

    assert len(refined) == len(patch_df)  # nothing silently dropped
    for col in (
        "quality_score",
        "psr",
        "low_psr",
        "outlier",
        "bound_saturated",
        "low_confidence",
        "tx",
        "ty",
        "rz_deg",
        "scale",
        "z_refined",
    ):
        assert col in refined.columns
    assert refined["low_confidence"].dtype == bool


def test_psr_threshold_is_wired_up(volume):
    """The absolute gate flags on the correct side: PSR is a ratio, so higher is better."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    # A PSR bar every patch clears -> the PSR gate flags nothing.
    model = _build(he_np, volume, patch_df, psr_threshold=-1e9, quality_robust_k=None)
    model._initialize_delta_z_from_grid_search()
    assert not model.compute_patch_quality()["low_psr"].any()

    # A PSR bar no patch can clear -> the PSR gate flags everything.
    model.psr_threshold = 1e9
    quality = model.compute_patch_quality()
    assert quality["low_psr"].all()
    assert quality["low_confidence"].all()


def test_psr_is_higher_at_the_correct_depth(volume):
    """A patch locked onto the right depth has a sharper trough than a misplaced one."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df)
    model._initialize_delta_z_from_grid_search()
    psr_aligned = model.compute_psr()

    # Force every patch to a wrong depth; the trough is no longer where we are looking.
    with torch.no_grad():
        model.delta_z.data.fill_(-float(Z_SEARCH_BELOW))
    psr_misaligned = model.compute_psr()

    assert np.median(psr_aligned) > np.median(psr_misaligned)


def test_psr_is_near_zero_for_a_textureless_patch(volume):
    """The failure an absolute metric cut inverts: a flat patch must score badly, not well.

    A featureless region has no distinguishable depth, so its profile is flat and its PSR ~0 —
    whereas a raw similarity metric (and SSIM especially) would call two flat images a great match.
    """
    z_true = 14
    flat_volume = np.full_like(volume, 100.0)
    he_np = _plane_at(flat_volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, flat_volume, patch_df)
    psr = model.compute_psr()

    assert np.allclose(psr, 0.0), f"flat patches should have no depth confidence, got PSR up to {psr.max()}"


def test_psr_transfers_across_a_contrast_change(volume):
    """PSR survives a change that shifts the raw metric — the whole point of using a ratio.

    Rescaling CT intensities is the kind of between-sample difference that moves an absolute
    metric without making the registration any better or worse. PSR normalises by the profile's
    own spread, so it should be far more stable than the raw metric.
    """
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    def psr_and_metric(vol):
        model = _build(he_np, vol, patch_df, loss_name="mi", normalize=False)
        model._initialize_delta_z_from_grid_search()
        quality = model.compute_patch_quality()
        return np.median(quality["psr"].values), np.median(quality["quality_score"].values)

    psr_a, metric_a = psr_and_metric(volume)
    psr_b, metric_b = psr_and_metric(volume * 0.5 + 20.0)

    metric_shift = abs(metric_b - metric_a) / (abs(metric_a) + 1e-9)
    psr_shift = abs(psr_b - psr_a) / (abs(psr_a) + 1e-9)
    assert psr_shift < metric_shift, f"PSR shifted {psr_shift:.3f} vs raw metric {metric_shift:.3f}"


def test_lncc_kernel_from_um_is_odd_and_scale_matched():
    """The um kernel lands on the nearest odd voxel count, so physical scale tracks spacing."""
    resolve = PatchPlaneToVolRefinement._resolve_lncc_kernel_size

    # Same physical size at the two extremes of the database's CT spacing.
    assert resolve(9, 100.0, 9.23) == 11  # 100/9.23 = 10.8 -> 11 (101.5 um)
    assert resolve(9, 100.0, 15.50) == 7  # 100/15.5 = 6.5 -> 7 (108.5 um)

    # Always odd, never below 3.
    for spacing in (9.23, 11.0, 12.1, 15.5, 400.0):
        k = resolve(9, 100.0, spacing)
        assert k % 2 == 1 and k >= 3

    # Voxel-based behaviour is untouched when no um size is requested.
    assert resolve(9, None, 11.0) == 9

    with pytest.raises(ValueError):
        resolve(9, 100.0, None)


def test_lncc_kernel_um_reaches_the_loss(volume):
    """A um kernel actually changes the kernel the loss uses, rather than being stored and ignored."""
    z_true = 14
    he_np = _plane_at(volume, z_true)
    patch_df = _patch_df(he_np, np.ones_like(he_np), z_plane=z_true)

    model = _build(he_np, volume, patch_df, loss_name="lncc", lncc_kernel_size_um=100.0, ct_spacing_um=15.5)
    assert model.lncc_kernel_size == 7
    assert model._loss_fn.kernel_size == 7
