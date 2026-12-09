"""Channel names of a multichannel LSFM zarr, with and without labels in its metadata."""

from types import SimpleNamespace

import numpy as np

from hist3d.image.lsfm import LSFMVolume


def volume_with_metadata(metadata, channels=4):
    zarr = SimpleNamespace(metadata=metadata, data=[np.zeros((channels, 2, 2, 2))])
    return SimpleNamespace(per_channel_zarr=False, data_ome_zarr=zarr)


def test_labels_of_the_channel_axis():
    volume = volume_with_metadata({"axes": [{"name": "c", "labels": ["488", "520", "590", "638"]}]})
    assert LSFMVolume.get_channel_names(volume) == ["488", "520", "590", "638"]


def test_omero_labels_when_the_axis_has_none():
    metadata = {"axes": [{"name": "c"}], "omero": {"channels": [{"label": "A"}, {"label": "B"}]}}
    assert LSFMVolume.get_channel_names(volume_with_metadata(metadata, channels=2)) == ["A", "B"]


def test_channel_index_names_without_labels():
    # Volume with no labels anywhere in the metadata
    assert LSFMVolume.get_channel_names(volume_with_metadata({"axes": [{"name": "c"}]})) == [f"Channel_{i}" for i in range(4)]
