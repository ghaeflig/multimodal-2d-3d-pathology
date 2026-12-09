import glob
import os
import warnings

import dask.array as da
import matplotlib.pyplot as plt
import napari
import numpy as np
import SimpleITK as sitk
import torch
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader

from hist3d.helper.utils import add_project_root, list_ome_zarr_channel_dirs
from hist3d.image.image_3d import ImageData3D
from hist3d.registration.dask_transform_extractor import DaskTransformExtractor


class LSFMVolume(ImageData3D):
    def __init__(
        self,
        path=None,
        result_folder=add_project_root("results"),
        channel_registration="autofluo",
        lymph_node_id=None,
        lymph_node_bbox_um=None,
        debug=False,
    ):
        """LSFM volume of one lymph node.

        A volume can hold several lymph nodes. In that case one instance is built per lymph node,
        each with the ``lymph_node_bbox_um`` of its own lymph node, and everything downstream
        (cropping, segmentation, registration, patch extraction) is restricted to that region so the
        instance behaves like a volume holding a single lymph node.

        Args:
            path (str, optional): Path to the OME-Zarr volume. Defaults to None.
            result_folder (str, optional): Folder to save results. Defaults to add_project_root("results").
            channel_registration (str, optional): Name of the channel to register with. Defaults to "autofluo".
            lymph_node_id (str, optional): Id of the lymph node this instance represents, e.g. "ln_1".
                Required when lymph_node_bbox_um is given, since it is what tells the instances built
                from one shared volume apart. Defaults to None.
            lymph_node_bbox_um (dict, optional): Region of this lymph node inside the volume, in
                physical micrometers, with z_min/z_max/y_min/y_max/x_min/x_max keys. z_min and z_max
                may be None, meaning the full depth is kept, which is what a napari rectangle gives.
                None means the volume holds this lymph node alone. Defaults to None.
            debug (bool, optional): Debug mode. Defaults to False.
        """
        volume_name = path.split("/")[-1].split(".")[0]

        if lymph_node_bbox_um is not None and lymph_node_id is None:
            raise ValueError("lymph_node_id is required for {}: a shared volume holds several lymph nodes.".format(path))

        # Instances sharing a volume must not share a params file nor a registration folder, so a
        # shared volume is identified by its lymph node rather than by its file name.
        type_str = "lsfm_volume_{}".format(volume_name if lymph_node_bbox_um is None else lymph_node_id)
        super().__init__(path=path, type_str=type_str, result_folder=result_folder, debug=debug)
        self.name = path.split("/")[-2] + "_" + (volume_name.split("_quarter")[0] if lymph_node_bbox_um is None else lymph_node_id)
        self.path = path

        self.lymph_node_id = lymph_node_id
        self.lymph_node_bbox_um = lymph_node_bbox_um

        self.high_res_preprocessed = False
        # True once crop_zarr/high_res_preprocessing has cropped all channels into the registration
        # channel's raw pixel space, so their per-channel translation offset no longer applies.
        self.channel_arrays_aligned = False

        # Flags to track data structure
        self.per_channel_zarr = False
        self.data_ome_zarr = None
        self.data_ome_zarr_dict = None

        if os.path.exists(self.path):
            self.load_data()
        else:
            raise FileNotFoundError(f"Path {self.path} does not exist. Please check the path.")

        try:
            self.channel_index_registration = self.get_channel_index(channel_registration)
            self.channel_registration_found = True
            print(
                f"Channel '{channel_registration}' found in LSFM data. Using it for registration with index {self.channel_index_registration}."
            )
        except Exception as e:
            warnings.warn(str(e))
            print(f"Channel '{channel_registration}' not found in LSFM data. Using second channel as default.")
            self.channel_index_registration = 1  # Should be the autofluo channel if no annotation
            self.channel_registration_found = False

    def _list_channel_dirs(self):
        """List per-channel subdirectories mapped to integer channel indices.

        Supports both numeric naming (``0``, ``1``, ...) and ``channel_<n>``
        naming (``channel_0``, ``channel_1``, ...).

        Returns:
            list[tuple[int, str]]: (channel_index, dir_name) pairs sorted by channel index.
        """
        return list_ome_zarr_channel_dirs(self.path)

    def _is_per_channel_structure(self):
        """Check if the path contains a per-channel OME-Zarr structure.

        A per-channel structure has one subdirectory per channel, named either
        numerically (``0``, ``1``, ...) or as ``channel_<n>`` (``channel_0``, ...),
        each being an independent OME-Zarr image.

        Returns:
            bool: True if per-channel structure, False otherwise.
        """
        try:
            channel_dirs = self._list_channel_dirs()
            if not channel_dirs:
                return False

            # Check that the first channel directory looks like a zarr group
            first_channel_path = os.path.join(self.path, channel_dirs[0][1])
            return any(f.endswith(".zarray") or f.endswith("zarr.json") for f in os.listdir(first_channel_path))
        except Exception:
            return False

    def load_data(self):
        """Load OME-Zarr data. Supports both multichannel and per-channel structures."""
        if self._is_per_channel_structure():
            self._load_per_channel_data()
        else:
            self._load_multichannel_data()

    def _load_multichannel_data(self):
        """Load multichannel OME-Zarr data (original structure)."""
        self.per_channel_zarr = False
        reader = Reader(parse_url(self.path))
        self.data_ome_zarr = list(reader())
        if len(self.data_ome_zarr) > 1:
            warnings.warn("Multiple nodes found in the OME-Zarr file. Using the first node for processing.")
        self.data_ome_zarr = self.data_ome_zarr[0]  # Limit to first node for simplicity

    def _load_per_channel_data(self):
        """Load per-channel OME-Zarr data (new structure with separate directories per channel)."""
        self.per_channel_zarr = True
        self.data_ome_zarr_dict = {}

        # Get channel directories (numeric "0"/"1"/... or "channel_0"/"channel_1"/...)
        channel_dirs = self._list_channel_dirs()

        # Load each channel
        for channel_idx, channel_dir in channel_dirs:
            channel_path = os.path.join(self.path, channel_dir)
            reader = Reader(parse_url(channel_path))
            channel_data = list(reader())
            if len(channel_data) > 1:
                warnings.warn(f"Multiple nodes found in channel {channel_dir}. Using the first node for processing.")
            self.data_ome_zarr_dict[channel_idx] = channel_data[0]

        if not self.data_ome_zarr_dict:
            raise ValueError(f"No channel data found in per-channel structure at {self.path}")

    def get_spacing(self, scale_ind=0, transpose=False):
        """Get the voxel spacing for a specific scale level.

        Args:
            scale_ind (int, optional): The scale index to get spacing for. Defaults to 0.
            transpose (bool, optional): Whether to transpose the spacing based on params["permutation"]["order"]. Defaults to False.

        Returns:
            np.ndarray: The voxel spacing for the specified scale level.
        """
        if self.per_channel_zarr:
            # For per-channel, get from any channel (they should all have the same spacing)
            node = next(iter(self.data_ome_zarr_dict.values()))
        else:
            node = self.data_ome_zarr

        spacing = np.array(node.metadata["coordinateTransformations"][scale_ind][0]["scale"])

        if transpose:
            transpose_order = self.get_numpy_order_axis_permutation()
            spacing = spacing[transpose_order]
        return spacing

    def get_spacing_all_scales(self):
        """Get the voxel spacing for all scales.

        Returns:
            list: A list of voxel spacings for each scale level. From highest to lowest resolution.
        """
        if self.per_channel_zarr:
            # For per-channel, use first channel
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            num_scales = len(self.data_ome_zarr.data)

        spacings = []
        for scale_ind in range(num_scales):
            spacing = self.get_spacing(scale_ind=scale_ind, transpose=self.high_res_preprocessed)
            spacings.append(spacing)
        return spacings

    def get_translation(self, scale_ind=0, channel_index=None, transpose=False):
        """Get the coordinateTransformations translation for a specific scale level.

        Unlike spacing, the translation can differ between channels for per-channel LSFM data
        (e.g. a physical detector-to-detector offset between channel pairs), so the channel must
        be specified for per-channel structures.

        Args:
            scale_ind (int, optional): The scale index to get the translation for. Defaults to 0.
            channel_index (int, optional): The channel directory index for per-channel structures. Required
                when per_channel_zarr is True. Ignored for multichannel structures. Defaults to None.
            transpose (bool, optional): Whether to transpose the translation based on params["permutation"]["order"]. Defaults to False.

        Returns:
            np.ndarray: The translation for the specified scale level.
        """
        node = self._get_node(channel_index)
        transforms = node.metadata["coordinateTransformations"][scale_ind]
        # The translation is optional in OME-Zarr, absent means no offset.
        scale = next(t["scale"] for t in transforms if "scale" in t)
        translation = np.array(next((t["translation"] for t in transforms if "translation" in t), np.zeros(len(scale))), dtype=float)

        if transpose:
            transpose_order = self.get_numpy_order_axis_permutation()
            translation = translation[transpose_order]
        return translation

    def get_channel_pixel_offset(self, scale_ind, channel_index, reference_channel_index=None):
        """Get the per-channel pixel offset between a channel and the registration channel's raw pixel space.

        Different channels can carry a different physical translation (e.g. a detector-to-detector
        alignment offset between channel pairs). All cropping/segmentation/registration is done in the
        registration channel's raw pixel space, so any code reading another channel with the same raw
        index needs to add this offset first, or it silently samples the wrong physical location.

        Args:
            scale_ind (int): Scale index to compute spacing/translation for.
            channel_index: The channel to convert a coordinate into.
            reference_channel_index (optional): The channel whose raw pixel space the input coordinate is
                expressed in. Defaults to self.channel_index_registration, the channel used throughout for
                cropping/segmentation/registration.

        Returns:
            np.ndarray: Integer pixel offset (z, y, x) to add to a coordinate expressed in the reference
                channel's raw pixel space to get the corresponding coordinate in `channel_index`'s raw pixel space.
        """
        if reference_channel_index is None:
            reference_channel_index = self.channel_index_registration

        spacing = self.get_spacing(scale_ind=scale_ind)
        reference_translation = self.get_translation(scale_ind=scale_ind, channel_index=reference_channel_index)
        channel_translation = self.get_translation(scale_ind=scale_ind, channel_index=channel_index)
        if not self.per_channel_zarr:
            spacing = spacing[1:]
            reference_translation = reference_translation[1:]
            channel_translation = channel_translation[1:]

        return np.round((reference_translation - channel_translation) / spacing).astype(int)

    def _align_channel_array(self, array, offset, target_shape):
        """Re-index a per-channel dask array so index i matches the registration channel's index i.

        Shifts `array` by `offset` (from get_channel_pixel_offset) along each axis and crops/zero-pads
        it to `target_shape`. Regions with no corresponding data in this channel (the offset shifts past
        this channel's own extent) are filled with zeros.

        Args:
            array (dask.array): The channel's raw dask array.
            offset (np.ndarray): Per-axis pixel offset from get_channel_pixel_offset.
            target_shape (tuple): The registration channel's array shape to align to.

        Returns:
            dask.array: The re-indexed array, with shape == target_shape.
        """
        crop_front = [max(int(o), 0) for o in offset]
        pad_front = [max(-int(o), 0) for o in offset]

        array = array[tuple(slice(c, None) for c in crop_front)]
        if any(pad_front):
            array = da.pad(array, [(p, 0) for p in pad_front], mode="constant", constant_values=0)

        array = array[tuple(slice(0, s) for s in target_shape)]
        pad_end = [max(t - s, 0) for t, s in zip(target_shape, array.shape)]
        if any(pad_end):
            array = da.pad(array, [(0, p) for p in pad_end], mode="constant", constant_values=0)

        return array

    def _get_dask_array(self, scale_ind=0, channel_index=1):
        """Get dask array for a specific scale and channel.

        Args:
            scale_ind (int): Scale index. Defaults to 0.
            channel_index (int): Channel index. For per-channel structure, this should correspond to channel directory. Defaults to 1.

        Returns:
            dask.array: The dask array for the specified scale and channel.
        """
        if self.per_channel_zarr:
            # Per-channel: channel_index is the key in the dict
            node = self.data_ome_zarr_dict[channel_index]
            # Per-channel data has no channel dimension, so indexing is directly [scale_ind][z][y][x]
            return node.data[scale_ind]
        else:
            # Multichannel: data is [scale_ind][channel_index][z][y][x]
            return self.data_ome_zarr.data[scale_ind][channel_index]

    def get_number_of_scales(self):
        """Get the number of scales in the OME-Zarr data.

        Returns:
            int: The number of scales.
        """
        if self.per_channel_zarr:
            return len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            return len(self.data_ome_zarr.data)

    def _get_node(self, channel_index=None):
        """Get the OME-Zarr node for a specific channel or first available.

        Args:
            channel_index (int, optional): Channel index. For per-channel, this is the channel directory number. Defaults to None (first channel).

        Returns:
            OME-Zarr node object.
        """
        if self.per_channel_zarr:
            if channel_index is None:
                channel_index = min(self.data_ome_zarr_dict.keys())
            return self.data_ome_zarr_dict[channel_index]
        else:
            return self.data_ome_zarr

    def get_channel_names(self):
        """Get channel names from the OME-Zarr metadata.

        Returns:
            list: List of channel names.
        """
        if self.per_channel_zarr:
            # For per-channel structure, get channel name from multiscale.name in each channel
            channel_names = []
            for channel_idx in sorted(self.data_ome_zarr_dict.keys()):
                node = self.data_ome_zarr_dict[channel_idx]
                try:
                    # Try to get the channel name from the multiscale name
                    multiscale_name = node.metadata.get("name", f"Channel_{channel_idx}")
                    channel_names.append(multiscale_name)
                except Exception:
                    channel_names.append(f"Channel_{channel_idx}")
            return channel_names
        else:
            # Multichannel structure: from the labels of the channel axis, else the omero channels, else
            # Channel_<index> (some volumes have neither)
            labels = self.data_ome_zarr.metadata.get("axes", [{}])[0].get("labels")
            if labels:
                return list(labels)
            omero = self.data_ome_zarr.metadata.get("omero") or {}
            labels = [channel.get("label") for channel in omero.get("channels", [])]
            number = self.data_ome_zarr.data[0].shape[0]
            if len(labels) == number and all(labels):
                return labels
            return [f"Channel_{channel_idx}" for channel_idx in range(number)]

    def get_channel_index(self, channel_name):
        """Get the index of a channel by its name.

        Args:
            channel_name (str): The name of the channel.

        Returns:
            int: The index of the channel.
        """
        channel_name_search = channel_name.lower().split("_")[0]
        channel_names = self.get_channel_names()
        channel_names_lower = [name.lower().split("_")[0] for name in channel_names]

        if channel_name_search in channel_names_lower:
            channel_idx = channel_names_lower.index(channel_name_search)

            # For per-channel structure, return the actual channel directory number
            if self.per_channel_zarr:
                return sorted(self.data_ome_zarr_dict.keys())[channel_idx]
            else:
                return channel_idx
        else:
            raise ValueError(f"Channel '{channel_name}' not found. Available channels: {channel_names}")

    def _crop_array_to_lymph_node(self, array, scale_ind, channel_index=None, crop=True):
        """Restrict one channel's array at one scale to this instance's lymph node region.

        The array is returned untouched, with the translation read from the OME metadata, when the
        volume holds this lymph node alone, when the arrays have already been cropped to it by
        crop_zarr/high_res_preprocessing, or when `crop` is False.

        Args:
            array (dask.array): The (z, y, x) array of one channel at `scale_ind`.
            scale_ind (int): Scale index `array` comes from.
            channel_index (optional): The channel `array` belongs to, whose own raw pixel space the crop
                is computed in. Defaults to the registration channel.
            crop (bool, optional): Whether to crop at all. Defaults to True.

        Returns:
            tuple[dask.array, np.ndarray]: The array and the physical (z, y, x) position of its first
                voxel, ready to be given to napari as `translate`.
        """
        translation = self.get_translation(scale_ind=scale_ind, channel_index=channel_index)
        spacing = self.get_spacing(scale_ind=scale_ind)
        if not self.per_channel_zarr:
            translation = translation[1:]  # drop channel-axis entry
            spacing = spacing[1:]  # drop channel-axis entry

        if not crop or self.lymph_node_bbox_um is None or self.channel_arrays_aligned:
            return array, translation

        bbox = self.get_lymph_node_pixel_bbox(scale_ind=scale_ind, channel_index=channel_index)
        cropped = array[
            bbox["z_min"] : bbox["z_max"],
            bbox["y_min"] : bbox["y_max"],
            bbox["x_min"] : bbox["x_max"],
        ]
        # The crop moves the first voxel, so the layer has to be translated to where that voxel is.
        origin = translation + np.array([bbox["z_min"], bbox["y_min"], bbox["x_min"]]) * spacing
        return cropped, origin

    def has_lymph_node_depth_extent(self):
        """Whether this instance's lymph node region is delimited along z as well as in (y, x).

        A napari shape is drawn on a single slice, so a lymph node only gets a depth extent once the
        z bounds are filled in the bounding box file.

        Returns:
            bool: True when lymph_node_bbox_um carries both z bounds.
        """
        if self.lymph_node_bbox_um is None:
            return False

        return self.lymph_node_bbox_um.get("z_min") is not None and self.lymph_node_bbox_um.get("z_max") is not None

    def _add_lymph_node_bbox_layer(self, viewer, z_spacing):
        """Outline this instance's lymph node region in napari, to check it covers the right node.

        Two layers, since napari shows a shape on the slices it spans and nothing tells the whole
        story on its own:

        - the (y, x) extent, as a 2D shape in physical micrometers, so it is drawn on every z slice.
          Being 2D it takes no part in the z axis, and so cannot disturb the z slider.
        - the two slices the lymph node starts and ends on, as 3D shapes, so scrolling z shows where
          it begins and ends and the 3D view shows the slab. Only when the z bounds are known.

        Args:
            viewer (napari.Viewer): The viewer to add the outline to.
            z_spacing (float): Depth of one displayed slice in micrometers, see add_z_slice_scale.
        """
        bbox_um = self.lymph_node_bbox_um
        corners = [
            [bbox_um["y_min"], bbox_um["x_min"]],
            [bbox_um["y_min"], bbox_um["x_max"]],
            [bbox_um["y_max"], bbox_um["x_max"]],
            [bbox_um["y_max"], bbox_um["x_min"]],
        ]
        # Shape coordinates are already physical, so the edge width is in micrometers too.
        edge_width = 0.01 * max(bbox_um["y_max"] - bbox_um["y_min"], bbox_um["x_max"] - bbox_um["x_min"])

        if self.has_lymph_node_depth_extent():
            name = "{} bbox (z {:.0f}-{:.0f} um)".format(self.lymph_node_id, bbox_um["z_min"], bbox_um["z_max"])
        else:
            name = "{} bbox (full depth)".format(self.lymph_node_id)

        viewer.add_shapes(
            [np.array(corners)],
            shape_type="rectangle",
            name=name,
            edge_color="yellow",
            face_color="transparent",
            edge_width=edge_width,
        )

        if not self.has_lymph_node_depth_extent():
            return

        # z is given in slices, so that this layer steps along z exactly like the image layers.
        viewer.add_shapes(
            [np.array([[z / z_spacing] + corner for corner in corners]) for z in [bbox_um["z_min"], bbox_um["z_max"]]],
            shape_type="rectangle",
            name="{} z bounds".format(self.lymph_node_id),
            edge_color="cyan",
            face_color="transparent",
            edge_width=edge_width,
            scale=(z_spacing, 1, 1),
        )

        # Land inside the lymph node rather than on the first slice of the volume.
        viewer.dims.set_point(0, 0.5 * (bbox_um["z_min"] + bbox_um["z_max"]))

    def get_displayed_z_spacing(self, scale_ind):
        """Depth of one slice of the arrays view() displays, in micrometers.

        Every 3D layer added to the viewer has to carry this as its z scale. napari steps the z
        slider by the smallest z scale among the layers, so a layer left at the default scale of one
        makes the slider step by a micrometer instead of by a slice: the slice count then no longer
        matches the data, and the slider position no longer counts slices.

        Args:
            scale_ind (int or str): The scale level being displayed, or "all" for a multiscale view,
                whose scale is that of its finest level.

        Returns:
            float: The z spacing in micrometers.
        """
        spacing = self.get_spacing(scale_ind=0 if scale_ind == "all" else scale_ind)
        if not self.per_channel_zarr:
            spacing = spacing[1:]  # drop channel-axis entry

        return float(spacing[0])

    def view(
        self,
        channel_colors=["red", "green", "blue", "magenta"],
        scale_ind="all",
        patch=None,
        crop_to_lymph_node=True,
        show_lymph_node_bbox=True,
    ):
        """View the LSFM ome-zarr data in napari.

        When the volume holds several lymph nodes, only this instance's lymph node is shown by
        default, so what is displayed is what every downstream step works on.

        Args:
            channel_colors (list, optional): The colors to use for each channel. Defaults to ["red", "green", "blue", "magenta"].
            scale_ind (str, optional): The scale index to view. Defaults to "all".
            patch (tuple, optional): The patch to view instead of the full volume. Defaults to None.
            crop_to_lymph_node (bool, optional): Whether to restrict the view to this instance's
                lymph_node_bbox_um. Set to False to see the whole volume, with the lymph node region
                outlined, which is the way to check the region is the right one. Has no effect when
                the volume holds this lymph node alone, when a patch is given, or once
                crop_zarr/high_res_preprocessing has cropped the arrays. Defaults to True.
            show_lymph_node_bbox (bool, optional): Whether to outline the lymph node region when the
                view is not cropped to it. Defaults to True.

        Returns:
            napari.Viewer: The viewer. In Jupyter, napari.run() does not block, so it stays usable in
                later cells, e.g. to read back a rectangle drawn on a shapes layer added from the
                napari window, for extract_patch_from_napari_rectangle. Give such a layer the z scale
                of the image layers, see get_displayed_z_spacing, or the z slider stops counting
                slices.
        """
        viewer = napari.Viewer()

        crop_to_lymph_node = (
            crop_to_lymph_node and patch is None and self.lymph_node_bbox_um is not None and not self.channel_arrays_aligned
        )

        if crop_to_lymph_node:
            print(
                "Showing lymph node {} of {}, at scale 0 in pixels: {}".format(
                    self.lymph_node_id, self.path, self.get_lymph_node_pixel_bbox(scale_ind=0)
                )
            )

        try:
            channel_names = self.get_channel_names()
        except Exception as e:
            warnings.warn(str(e))
            if self.per_channel_zarr:
                channel_names = [f"Channel_{i}" for i in sorted(self.data_ome_zarr_dict.keys())]
            else:
                channel_names = [f"Channel {i+1}" for i in range(next(iter(self.data_ome_zarr.data[0].shape)))]

        if self.per_channel_zarr:
            # For per-channel structure, visualize each channel separately
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)

            if (scale_ind == "all") and (num_scales > 1) and (patch is None):
                # For multiscale data, create list of arrays for each scale level
                # napari infers the relative scale between pyramid levels from the array shapes,
                # so only the finest level's scale/translation needs to be given explicitly
                # (same simplification used by napari-ome-zarr).
                for ch_idx, (ch_key, ch_node) in enumerate(self.data_ome_zarr_dict.items()):
                    multiscale_data = []
                    translation = None
                    for scale_level in range(len(ch_node.data)):
                        array, origin = self._crop_array_to_lymph_node(
                            ch_node.data[scale_level], scale_ind=scale_level, channel_index=ch_key, crop=crop_to_lymph_node
                        )
                        multiscale_data.append(array)
                        if scale_level == 0:
                            translation = origin

                    viewer.add_image(
                        multiscale_data,
                        name=channel_names[ch_idx],
                        multiscale=True,
                        colormap=channel_colors[ch_idx % len(channel_colors)],
                        blending="additive",
                        scale=tuple(self.get_spacing(scale_ind=0)),
                        translate=tuple(translation),
                    )
            else:
                if num_scales == 1:
                    scale_ind = 0

                for ch_idx, (ch_key, ch_node) in enumerate(self.data_ome_zarr_dict.items()):
                    if patch is None:
                        dask_array, translation = self._crop_array_to_lymph_node(
                            ch_node.data[scale_ind], scale_ind=scale_ind, channel_index=ch_key, crop=crop_to_lymph_node
                        )
                    else:
                        dask_array = patch[ch_idx, :]
                        translation = self.get_translation(scale_ind=scale_ind, channel_index=ch_key)

                    viewer.add_image(
                        dask_array,
                        name=channel_names[ch_idx],
                        multiscale=False,
                        colormap=channel_colors[ch_idx % len(channel_colors)],
                        blending="additive",
                        scale=tuple(self.get_spacing(scale_ind=scale_ind)),
                        translate=tuple(translation),
                    )
        else:
            # Multichannel structure (original)
            if (scale_ind == "all") and (len(self.data_ome_zarr.data) > 1) and (patch is None):
                # For multiscale data, create list of arrays for each scale level
                multiscale_data = []
                for scale_level in range(len(self.data_ome_zarr.data)):
                    multiscale_data.append(self.data_ome_zarr.data[scale_level])

                spacing = self.get_spacing(scale_ind=0)[1:]  # drop channel-axis entry

                # Add each channel with multiscale support
                for i in range(multiscale_data[0].shape[0]):  # Loop through all channels
                    # Extract channel i from all scale levels
                    channel_multiscale = []
                    translation = None
                    for scale_level, scale_data in enumerate(multiscale_data):
                        array, origin = self._crop_array_to_lymph_node(
                            scale_data[i], scale_ind=scale_level, channel_index=i, crop=crop_to_lymph_node
                        )
                        channel_multiscale.append(array)
                        if scale_level == 0:
                            translation = origin

                    viewer.add_image(
                        channel_multiscale,
                        name=channel_names[i],
                        multiscale=True,  # Enable multiscale
                        colormap=channel_colors[i],
                        blending="additive",
                        scale=tuple(spacing),
                        translate=tuple(translation),
                    )
            else:
                if len(self.data_ome_zarr.data) == 1:
                    scale_ind = 0

                if patch is None:
                    dask_array = self.data_ome_zarr.data[scale_ind]
                else:
                    dask_array = patch

                spacing = self.get_spacing(scale_ind=scale_ind)[1:]  # drop channel-axis entry

                # Since the data is very large, visualize each channel with downsampling

                for i in range(dask_array.shape[0]):  # Loop through all 4 channels
                    channel_array, translation = self._crop_array_to_lymph_node(
                        dask_array[i], scale_ind=scale_ind, channel_index=i, crop=crop_to_lymph_node
                    )

                    # Add the channel to napari with appropriate color
                    viewer.add_image(
                        channel_array,
                        name=channel_names[i],
                        multiscale=False,
                        colormap=channel_colors[i],
                        blending="additive",  # Use 'additive' for better multi-channel visualization
                        scale=tuple(spacing),
                        translate=tuple(translation),
                    )

        z_spacing = self.get_displayed_z_spacing(scale_ind)

        # Outlining the region only makes sense next to the rest of the volume: cropped to it, the
        # outline is the border of the view.
        if show_lymph_node_bbox and self.lymph_node_bbox_um is not None and not crop_to_lymph_node:
            self._add_lymph_node_bbox_layer(viewer, z_spacing)

        napari.run()

        return viewer

    def downsample_slicing(self, target_resolution, channel_index=1, scale_ind=0):
        """Downsample LSFM data to match microCT resolution for registration

        Args:
            target_resolution (float): The target resolution to match.
            channel_index (int, optional): The index of the channel to downsample. Defaults to 1.
            scale_ind (int, optional): The scale index to use. Defaults to 0.

        Returns:
            tuple: The downsampled array and the achieved resolution.
        """

        # Get original dask array
        dask_array = self._get_dask_array(scale_ind=scale_ind, channel_index=channel_index)

        # Get current spacing
        current_spacing = self.get_spacing()[1:] if not self.per_channel_zarr else self.get_spacing()
        print(f"Original spacing: {current_spacing}")

        # Calculate downsampling factors
        downsample_factors = []

        for dim in range(len(current_spacing)):
            factor = max(1, int(round(target_resolution / current_spacing[dim])))
            downsample_factors.append(factor)

        print(f"Downsampling factors: {downsample_factors}")

        # Apply downsampling
        slices = tuple(slice(None, None, factor) for factor in downsample_factors)
        downsampled = dask_array[slices]

        # Calculate actual achieved resolution
        achieved_resolution = [s * f for s, f in zip(current_spacing, downsample_factors)]
        print(f"Achieved resolution: {achieved_resolution} mpp")

        return downsampled, achieved_resolution

    def downsample_coarsening(self, target_resolution, channel_index=1, scale_ind=0):
        """Downsample LSFM data using coarsen for better quality and flexible factors

        Args:
            target_resolution (float): The target resolution to match.
            channel_index (int, optional): The index of the channel to downsample. Defaults to 1.
            scale_ind (int, optional): The scale index to use. Defaults to 0.

        Returns:
            tuple: The downsampled array and the achieved resolution.
        """

        # Get original dask array
        dask_array = self._get_dask_array(scale_ind=scale_ind, channel_index=channel_index)

        # Get current spacing
        current_spacing = self.get_spacing()[1:] if not self.per_channel_zarr else self.get_spacing()
        print(f"Original spacing: {current_spacing}")

        # Calculate ideal downsampling factors (don't need to be integers)
        ideal_factors = []
        for dim in range(len(current_spacing)):
            ideal_factors.append(target_resolution / current_spacing[dim])

        # For coarsen, factors must be integers and dimensions must be divisible by them
        # Find closest integer factors that divide array dimensions
        coarsen_factors = {}
        achieved_factors = []  # For tracking actual factors used

        for dim in range(len(current_spacing)):
            # Get dimension size
            dim_size = dask_array.shape[dim]

            # Find largest integer factor <= ideal factor that divides dimension size
            factor = int(ideal_factors[dim])
            while factor > 1 and dim_size % factor != 0:
                factor -= 1

            coarsen_factors[dim] = factor
            achieved_factors.append(factor)

        print(f"Coarsen factors: {coarsen_factors}")

        # Apply coarsening with mean aggregation
        downsampled = da.coarsen(np.mean, dask_array, coarsen_factors, trim_excess=True)

        # Calculate actual achieved resolution
        achieved_resolution = [s * f for s, f in zip(current_spacing, achieved_factors)]
        print(f"Achieved resolution: {achieved_resolution} mpp")

        return downsampled, achieved_resolution

    def get_closest_higher_scale_index(self, target_resolution):
        """Get the index of the scale closest to the target resolution but not lower.

        Args:
            target_resolution (list or np.ndarray): Target resolution in microns (z, y, x).

        Returns:
            int: Index of the closest higher scale.
        """
        target_resolution = np.array(target_resolution)  # in microns

        # Get number of scales
        if self.per_channel_zarr:
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            num_scales = len(self.data_ome_zarr.data)

        if num_scales > 1:
            all_spacings = np.array(self.get_spacing_all_scales())
            all_spacings_zyx = all_spacings if self.per_channel_zarr else all_spacings[:, 1:]
            diff = target_resolution - all_spacings_zyx
            diff = diff.sum(axis=1)
            diff[diff < 0] = np.inf
            scale_ind = diff.argmin()
            print(f"Selected scale index: {scale_ind} with spacing {all_spacings_zyx[scale_ind]}")
            return scale_ind
        else:
            raise ValueError("Data is not multiscale. Cannot get scale index.")

    def convert_to_sitk(self, target_resolution, downsampling_method="slicing"):
        """Convert the image to SimpleITK format but only the channel used for registration. If dask ome zarr is multiscale, it selects the scale
        closest to the target resolution but not lower. If not multiscale, it downsamples the high resolution dask array to the target resolution
        using the specified method.

        When the volume holds several lymph nodes, only this instance's region is converted, so
        self.data holds this lymph node alone and can be viewed with launch_napari.

        Args:
            target_resolution (list or np.ndarray): Target resolution in microns (z, y, x).
            downsampling_method (str, optional): Method to downsample the high resolution dask array if not multiscale. Defaults to "slicing".
        """
        target_resolution = np.array(target_resolution)  # in microns

        # Get number of scales
        if self.per_channel_zarr:
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            num_scales = len(self.data_ome_zarr.data)

        # If multiscale, select the scale closest to the target resolution but not lower
        if num_scales > 1:
            scale_ind = self.get_closest_higher_scale_index(target_resolution)
            downsampled_data = self._get_dask_array(scale_ind=scale_ind, channel_index=self.channel_index_registration)
            achieved_resolution = self.get_spacing(scale_ind=scale_ind)
            if not self.per_channel_zarr:
                achieved_resolution = achieved_resolution[1:]  # skip channel dimension for multichannel
        elif downsampling_method == "slicing":
            downsampled_data, achieved_resolution = self.downsample_slicing(
                target_resolution=int(target_resolution[0]), channel_index=self.channel_index_registration
            )
        elif downsampling_method == "coarsening":
            downsampled_data, achieved_resolution = self.downsample_coarsening(
                target_resolution=int(target_resolution[0]), channel_index=self.channel_index_registration
            )
        else:
            raise ValueError(f"Unknown downsampling method: {downsampling_method}")

        # Restrict to this instance's lymph node, unless crop_zarr already did it for every channel.
        if self.lymph_node_bbox_um is not None and not self.channel_arrays_aligned:
            scale_of_bbox = scale_ind if num_scales > 1 else 0
            bbox = self.get_lymph_node_pixel_bbox(scale_ind=scale_of_bbox)
            if num_scales == 1:
                # downsample_slicing/coarsening reduce the raw scale-0 grid, so the scale-0 box has to
                # be reduced by the same factor to index the result.
                factor = np.array(achieved_resolution) / self.get_spacing(scale_ind=0)[-3:]
                bbox = {key: int(np.round(value / factor[{"z": 0, "y": 1, "x": 2}[key[0]]])) for key, value in bbox.items()}
            print("Restricting {} to lymph node {}: {}".format(self.name, self.lymph_node_id, bbox))
            downsampled_data = downsampled_data[
                bbox["z_min"] : bbox["z_max"],
                bbox["y_min"] : bbox["y_max"],
                bbox["x_min"] : bbox["x_max"],
            ]

        # To numpy array
        downsampled_data_np = downsampled_data.compute()

        # To simpleITK
        self.data = sitk.GetImageFromArray(downsampled_data_np)
        self.data.SetSpacing(np.array(achieved_resolution[::-1]) * 1e-3)  # Convert to mm

    def set_slide_to_discard(self, axis=2):
        """Set the slides to discard based on the number of zeros in each slide along the specified axis.

        Args:
            axis (int, optional): The axis to set. Defaults to 2.
        """
        self.current_axis = axis

        list_number_of_zeros = self.compute_slide_0(axis=axis)
        median = np.median(list_number_of_zeros)
        threshold = median + median * 0.5
        self.slide_to_discard = np.where(np.array(list_number_of_zeros) > threshold)[0]
        self.slide_to_discard = sorted([int(i) for i in self.slide_to_discard])

        if self.debug:
            x_range = np.arange(0, len(list_number_of_zeros))
            plt.plot(x_range, list_number_of_zeros)
            plt.title("Slide number of zeros, axis {}".format(axis))
            plt.show()
            plt.boxplot(list_number_of_zeros)
            plt.title("Slide number of zeros, axis {}".format(axis))
            plt.show()

        key = self.params_axis_keys[axis]
        self.update_params({"slide_to_discard": self.slide_to_discard}, base_dict=self.params[key])

    def convert_bbox_to_highres(self, scale_ind=0, current_spacing=None):
        """
        Convert bounding box coordinates from downsampled sitk to high-resolution coordinates.

        Args:
            scale_ind (int, optional): The scale index to use for getting the spacing. Defaults to 0.
            current_spacing (list, np.ndarray, optional): The current spacing in microns (z, y, x) of the sitk data used for cropping the bounding box. If None, the self.data spacing is used. Default is None.

        Returns:
            dict: bounding box in high-resolution coordinates
        """
        if current_spacing is None:
            current_spacing = np.array(self.data.GetSpacing())[::-1] * 1e3  # in microns and zyx

        spacing = self.get_spacing(scale_ind=scale_ind, transpose=False)
        highres_resolution = spacing if self.per_channel_zarr else spacing[1:]  # [z, y, x]

        bbox_downsampled = self.params["crop"]["bounding_box"]

        # Calculate scaling factors for each dimension
        scale_z = current_spacing[0] / highres_resolution[0]  # z dimension
        scale_y = current_spacing[1] / highres_resolution[1]  # y dimension
        scale_x = current_spacing[2] / highres_resolution[2]  # x dimension

        print(f"Scaling factors - Z: {scale_z:.4f}, Y: {scale_y:.4f}, X: {scale_x:.4f}")

        # Convert bounding box coordinates
        bbox_highres = {
            "x_min": int(np.round(bbox_downsampled["x_min"] * scale_x)),
            "x_max": int(np.round(bbox_downsampled["x_max"] * scale_x)),
            "y_min": int(np.round(bbox_downsampled["y_min"] * scale_y)),
            "y_max": int(np.round(bbox_downsampled["y_max"] * scale_y)),
            "z_min": int(np.round(bbox_downsampled["z_min"] * scale_z)),
            "z_max": int(np.round(bbox_downsampled["z_max"] * scale_z)),
        }

        print(f"Original bbox: {bbox_downsampled}")
        print(f"High-res bbox: {bbox_highres}")

        return bbox_highres

    def get_high_res_padding(self, scale_ind=0):
        """Get the high-resolution padding for the specified scale from the downsampled sitk data padding.

        Args:
            scale_ind (int, optional): The scale index to use. Defaults to 0.

        Returns:
            tuple: The high-resolution padding for the specified scale.
        """
        if "padding" not in self.params["registration"]:
            raise ValueError("Padding not set in registration parameters. Please set padding before getting high-res padding.")
        padding = self.params["registration"]["padding"]
        spacing_pad = self.params["registration"]["resolution_um_zyx"]
        # Transpose = True because padding was defined on the transposed data
        spacing_array = self.get_spacing(scale_ind=scale_ind, transpose=True)
        spacing_high_res = np.array(
            spacing_array if self.per_channel_zarr else spacing_array[1:]
        )  # skip channel dimension for multichannel
        factor_down = np.array([spacing_pad[i] / spacing_high_res[i] for i in range(3)])

        padding = (
            self.preprocess_odd_padding(factor_down[0], index=0),
            self.preprocess_odd_padding(factor_down[1], index=1),
            self.preprocess_odd_padding(factor_down[2], index=2),
        )

        return padding

    def get_numpy_order_axis_permutation(self):
        """Get the numpy order axis permutation for the image.

        The order has one entry per axis of the arrays: (z, y, x) when each channel is a separate
        image, (c, z, y, x) when they share one. The axes were only permuted if the initial alignment
        had to permute them, so no order in the params means the identity.

        Returns:
            list: The numpy order axis permutation.
        """
        identity = [0, 1, 2] if self.per_channel_zarr else [0, 1, 2, 3]

        try:
            order = self.params["permutation"]["order"]
        except KeyError:
            print("No permutation order found in params. Using default order.")
            return identity

        if self.params["permutation"]["axis_convention"] == "XYZ":
            order = -(np.array(order[::-1]) - 2) + 1

        if self.per_channel_zarr:
            return (order - 1).tolist()  # No channel dimension in per-channel structure

        order = order.tolist()  # Convert numpy array to list
        final_order = [0]  # Add channel dimension first
        final_order.extend(order)

        return final_order

    def get_lymph_node_pixel_bbox(self, scale_ind=0, channel_index=None):
        """Convert this instance's lymph node region into a pixel bounding box.

        The box is expressed at ``scale_ind`` in the registration channel's raw pixel space, the
        space every crop of this class works in. Returns None when the volume holds this lymph node
        alone and there is nothing to restrict.

        Args:
            scale_ind (int, optional): Scale index the pixel box should be expressed at. Defaults to 0.
            channel_index (optional): The channel whose raw pixel space to express the box in. Channels
                can carry different translations, so a box read with one channel does not index another
                one. Defaults to the registration channel, the space every crop of this class works in.

        Returns:
            dict: z_min, z_max, y_min, y_max, x_min and x_max in pixels, clipped to the array, or
                None when self.lymph_node_bbox_um is not set.
        """
        if self.lymph_node_bbox_um is None:
            return None

        # The conversion reads the OME translation of the uncropped arrays, so it is only meaningful
        # before crop_zarr/high_res_preprocessing have cropped them into the lymph node's frame.
        if self.channel_arrays_aligned:
            raise RuntimeError(
                "The arrays of {} are already cropped to lymph node {}, so its region cannot be located again.".format(
                    self.name, self.lymph_node_id
                )
            )

        if channel_index is None:
            channel_index = self.channel_index_registration

        bbox_um = self.lymph_node_bbox_um
        shape = self._get_dask_array(scale_ind=scale_ind, channel_index=channel_index).shape

        # A napari rectangle only carries the z of the slice it was drawn on, so an absent depth
        # extent means the lymph node spans the whole depth of the volume.
        planar = bbox_um.get("z_min") is None or bbox_um.get("z_max") is None or bbox_um["z_min"] == bbox_um["z_max"]
        corners = [
            [0.0 if planar else bbox_um["z_min"], bbox_um["y_min"], bbox_um["x_min"]],
            [0.0 if planar else bbox_um["z_max"], bbox_um["y_max"], bbox_um["x_max"]],
        ]
        top_left, size = self.get_pixel_bbox_from_world_coords(corners, scale_ind=scale_ind, channel_index=channel_index)

        bbox = dict()
        for axis_ind, axis in enumerate(["z", "y", "x"]):
            if axis == "z" and planar:
                bbox["z_min"], bbox["z_max"] = 0, int(shape[0])
                continue
            bbox[axis + "_min"] = max(int(top_left[axis_ind]), 0)
            bbox[axis + "_max"] = min(int(top_left[axis_ind] + size[axis_ind]), int(shape[axis_ind]))

        for axis in ["z", "y", "x"]:
            if bbox[axis + "_max"] <= bbox[axis + "_min"]:
                raise ValueError(
                    "Lymph node {} of {} falls outside channel {} along {} at scale {}: {}.".format(
                        self.lymph_node_id, self.path, channel_index, axis, scale_ind, bbox
                    )
                )

        return bbox

    def crop_background(self, largest_cc=False, level=3):
        """Crop the background of the LSFM data. The LSFM contain a lot of background which are composed of vessels and other tissues."""
        if "crop" not in self.params.keys() or "bounding_box" not in self.params["crop"].keys():
            # Deep copy of the data
            data_tmp = None
            if self.data is not None:
                data_tmp = sitk.Image(self.data)

            dask_array = self._get_dask_array(scale_ind=level, channel_index=self.channel_index_registration)

            # When the volume holds several lymph nodes, restrict the search to this one before
            # segmenting, otherwise the largest connected component can belong to a neighbour.
            lymph_node_bbox = self.get_lymph_node_pixel_bbox(scale_ind=level)
            if lymph_node_bbox is not None:
                print("Restricting {} to lymph node {}: {}".format(self.name, self.lymph_node_id, lymph_node_bbox))
                dask_array = dask_array[
                    lymph_node_bbox["z_min"] : lymph_node_bbox["z_max"],
                    lymph_node_bbox["y_min"] : lymph_node_bbox["y_max"],
                    lymph_node_bbox["x_min"] : lymph_node_bbox["x_max"],
                ]

            self.data = sitk.GetImageFromArray(dask_array.compute())
            spacing = self.get_spacing(scale_ind=level, transpose=False)
            if not self.per_channel_zarr:
                spacing = spacing[1:]  # skip channel dimension for multichannel
            self.data.SetSpacing(np.array(spacing[::-1]) * 1e-3)

            self.replace_discarded_slides(pixel_value=0, axis=2)
            self.replace_discarded_slides(pixel_value=0, axis=1)
            self.replace_discarded_slides(pixel_value=0, axis=0)

            # Crop where there are 0
            _ = self.remove_empty_planes_all_axes(threshold=0, min_percent=0.001, margin=25)
            first_bbox = self.params["crop"]["bounding_box"]

            self.preprocess_intensity(exclude_zeros=True, log_transform=True)

            # Segmentation
            # min_foreground_ratio lower because LSFM data can be very sparse due to the background vessels and tissues
            self.segmentation(close=True, min_foreground_ratio=0.02)

            if largest_cc:
                # Center threshold is set to inf because the LN is not always in the center of the image for LSFM data
                self.segmentation_mask.mask = self.segmentation_mask.keep_largest_centered_cc(
                    center_threshold=np.inf, do_erosion=True, erosion_radius=3
                )
                self.data = self.segmentation_mask.apply_mask(self.data)

            # Filter empty planes
            _ = self.remove_empty_planes_all_axes(threshold=0, min_percent=0.001, margin=25)
            second_bbox = self.params["crop"]["bounding_box"]

            final_bbox = {
                "x_min": (first_bbox["x_min"] + second_bbox["x_min"]),
                "x_max": (first_bbox["x_min"] + second_bbox["x_max"]),
                "y_min": (first_bbox["y_min"] + second_bbox["y_min"]),
                "y_max": (first_bbox["y_min"] + second_bbox["y_max"]),
                "z_min": (first_bbox["z_min"] + second_bbox["z_min"]),
                "z_max": (first_bbox["z_min"] + second_bbox["z_max"]),
            }

            # first_bbox and second_bbox are relative to the lymph node region the segmentation ran
            # on, so shift them back into the pixel space of the whole volume, which is what
            # adapt_bbox_to_high_res and crop_zarr expect.
            if lymph_node_bbox is not None:
                for axis in ["x", "y", "z"]:
                    final_bbox[axis + "_min"] += lymph_node_bbox[axis + "_min"]
                    final_bbox[axis + "_max"] += lymph_node_bbox[axis + "_min"]
                self.update_params(
                    {"lymph_node_bounding_box": lymph_node_bbox, "lymph_node_bbox_scale_ind": level},
                    base_dict=self.params["crop"],
                )

            self.update_params({"bounding_box": final_bbox}, base_dict=self.params["crop"])
            spacing_for_bbox = self.get_spacing(scale_ind=level, transpose=False)
            if not self.per_channel_zarr:
                spacing_for_bbox = spacing_for_bbox[1:]
            self.adapt_bbox_to_high_res(current_spacing=spacing_for_bbox)  # in microns and zyx
        else:
            print("Using existing data for cropping background.")
            data_tmp = self.data

        # Crop raw sitk data
        if data_tmp is not None:
            spacing = self.get_spacing(scale_ind=level, transpose=False)
            if not self.per_channel_zarr:
                spacing = spacing[1:]
            scale_factor = np.array(spacing[::-1]) * 1e-3 / np.array(self.data.GetSpacing())
            bbox = self.params["crop"]["bounding_box"]
            bbox = {k: int(np.round(v * scale_factor[{"x": 0, "y": 1, "z": 2}[k[0]]])) for k, v in bbox.items()}
            self.data = data_tmp[bbox["x_min"] : bbox["x_max"], bbox["y_min"] : bbox["y_max"], bbox["z_min"] : bbox["z_max"]]
        else:
            self.data = None

    def crop_zarr(self):
        """Crop the ome zarr multiscale dask arrays based on self.params["crop"]["bounding_box_per_scale"]."""
        if self.per_channel_zarr:
            # For per-channel structure, crop each channel separately
            for ch_idx, ch_node in self.data_ome_zarr_dict.items():
                for scale, arr in enumerate(ch_node.data):
                    bbox = self.params["crop"]["bounding_box_per_scale"][str(scale)]
                    target_shape_zyx = (
                        bbox["z_max"] - bbox["z_min"],
                        bbox["y_max"] - bbox["y_min"],
                        bbox["x_max"] - bbox["x_min"],
                    )
                    current_shape_zyx = arr.shape

                    # registration_preprocessing can be called more than once on the same object.
                    # In that case, zarr data may already be cropped and should not be cropped again.
                    if current_shape_zyx == target_shape_zyx:
                        continue

                    # bbox is expressed in the registration channel's raw pixel space; shift it into
                    # this channel's own raw pixel space before cropping.
                    offset = self.get_channel_pixel_offset(scale_ind=scale, channel_index=ch_idx)
                    ch_node.data[scale] = arr[
                        bbox["z_min"] + offset[0] : bbox["z_max"] + offset[0],
                        bbox["y_min"] + offset[1] : bbox["y_max"] + offset[1],
                        bbox["x_min"] + offset[2] : bbox["x_max"] + offset[2],
                    ]
        else:
            # Multichannel structure (original)
            for scale, arr in enumerate(self.data_ome_zarr.data):
                bbox = self.params["crop"]["bounding_box_per_scale"][str(scale)]
                target_shape_zyx = (
                    bbox["z_max"] - bbox["z_min"],
                    bbox["y_max"] - bbox["y_min"],
                    bbox["x_max"] - bbox["x_min"],
                )
                current_shape_zyx = arr.shape[1:]

                # registration_preprocessing can be called more than once on the same object.
                # In that case, zarr data may already be cropped and should not be cropped again.
                if current_shape_zyx == target_shape_zyx:
                    continue

                self.data_ome_zarr.data[scale] = arr[
                    :, bbox["z_min"] : bbox["z_max"], bbox["y_min"] : bbox["y_max"], bbox["x_min"] : bbox["x_max"]
                ]

        self.channel_arrays_aligned = True

    def registration_preprocessing(self, target_spacing, level=4):
        """Do registration preprocessing before registering with microCT.

        Args:
            target_spacing (tuple, list, array): The spacing to reach for the sitk lsfm. Convention sitk (x, y, z) and mm.
            level (int, optional): The scale level to use for cropping the background. Defaults to 4.
        """
        level = min(level, self.get_number_of_scales() - 1)  # Ensure level is within bounds

        print("Starting registration preprocessing with channel index {} and level {}".format(self.channel_index_registration, level))

        # Try to isolate the LN from the background
        self.crop_background(largest_cc=True, level=level)

        self.crop_zarr()

        target_spacing = np.array(target_spacing)
        target_spacing_microns_zyx = target_spacing[::-1] * 1e3  # in microns and zyx

        if self.data is None:
            warnings.warn("Data is not loaded. Downsampling the high resolution volume can take long.")
            self.convert_to_sitk(target_spacing_microns_zyx, downsampling_method="slicing")

        # resampling to target resolution
        self.data = self.resample_data(new_size=None, new_spacing=target_spacing, padding_value=0)
        self.update_params({"resolution_um_zyx": list(target_spacing_microns_zyx)}, base_dict=self.params["registration"])

        # TODO: rescaling_based_on_mask is better ? ln_0 intensity well distributed ofr 0-255 but for ln_1 and ln_2, they are some low intensity and then the majority of the values are between 150 and 250.
        self.preprocess_intensity(exclude_zeros=True, log_transform=True)

        non_seg_data = sitk.Image(self.data)

        # Segmentation
        # min_foreground_ratio lower because LSFM data can be very sparse due to the background vessels and tissues
        self.segmentation(close=False, min_foreground_ratio=0.02)

        return non_seg_data

    def check_registration_channel(self):
        """Refuse to reuse results computed on another channel than the one asked for now.

        The crop of the volume is kept in its params and the initial alignment and affine are
        reloaded from their checkpoints, none of which tells which channel it was computed on, so a
        run on a new channel would silently carry the previous channel's results.

        The channel recorded is the one at the time of the check, the one of the crop and the affine:
        a later change_channel_registration, e.g. to another channel for the deformable registration,
        does not and must not update it.
        """
        channel = self.channel_index_registration
        previous = self.params.get("channel_index_registration")
        if previous is not None and previous != channel:
            raise ValueError(
                "LSFM {} was registered on the channel of index {} in {}, asked for index {} now (channels {}). Delete "
                "its params ({}) and its registration/pipeline/{}_* folder to start again on the new channel.".format(
                    self.name, previous, self.result_folder, channel, self.get_channel_names(), self.params_path, self.type_str
                )
            )
        self.update_params({"channel_index_registration": channel})

    def change_channel_registration(self, new_channel_index, final_segmentation=False):
        """Change the channel for registration. For example if not the same channel is used for affine than for deformable registration.

        Args:
            new_channel_index (int): New channel index.
            final_segmentation (bool, optional): If the image should be tissue segmented. Defaults to False.
        """
        self.channel_index_registration = new_channel_index
        print(f"Changing channel for registration to index {new_channel_index}")

        target_spacing = self.params["registration"]["resolution_um_zyx"]

        self.convert_to_sitk(target_spacing)

        # resampling to target resolution
        target_spacing_sitk = np.array(target_spacing)[::-1] * 1e-3  # from zyx microns to sitk convention (xyz mm)
        self.data = self.resample_data(new_size=None, new_spacing=target_spacing_sitk, padding_value=0)

        self.preprocess_intensity(exclude_zeros=True, log_transform=True)

        if final_segmentation:
            # Segmentation
            # min_foreground_ratio lower because LSFM data can be very sparse due to the background vessels and tissues
            self.segmentation(close=False, min_foreground_ratio=0.02)

        perm = self.get_permutation_order()
        if perm != [0, 1, 2]:
            print("Permutation of axes found: {}".format(perm))
            self.data = self.permute_axes([int(i) for i in perm])

    def adapt_bbox_to_high_res(self, current_spacing=None):
        """Adapt the bounding box to high-resolution for each scale. Save them to params.

        Args:
            current_spacing (list, np.ndarray): The current spacing in microns (z, y, x) of the sitk data used for cropping the bounding box. If None, the self.data spacing is used. Default is None.
        """
        bbox_per_scale = dict()
        bbox_per_scale["bounding_box_per_scale"] = dict()

        # Get number of scales
        if self.per_channel_zarr:
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            num_scales = len(self.data_ome_zarr.data)

        for scale in range(num_scales):
            bbox_per_scale["bounding_box_per_scale"][str(scale)] = self.convert_bbox_to_highres(
                scale_ind=scale, current_spacing=current_spacing
            )

        self.update_params(bbox_per_scale, base_dict=self.params["crop"])

    def adapt_padding_to_high_res(self):
        """Adapt the bounding box and padding to high-resolution for each scale. Save them to params."""
        padding_per_scale = dict()
        padding_per_scale["padding_per_scale"] = dict()

        # Get number of scales
        if self.per_channel_zarr:
            num_scales = len(next(iter(self.data_ome_zarr_dict.values())).data)
        else:
            num_scales = len(self.data_ome_zarr.data)

        for scale in range(num_scales):
            padding_per_scale["padding_per_scale"][str(scale)] = self.get_high_res_padding(scale_ind=scale)

        self.update_params(padding_per_scale, base_dict=self.params["registration"])

    def get_pixel_bbox_from_world_coords(self, world_coords, scale_ind=0, channel_index=None):
        """Convert physical (z, y, x) coordinates into a pixel-space bounding box in a channel's raw pixel space.

        Meant for coordinates coming from a napari Shapes layer drawn on top of the view() output, since
        view() displays each channel with `scale=`/`translate=` set from the OME metadata -- so shape
        vertices read back from napari are already in the same physical units (e.g. micrometers) as
        get_spacing()/get_translation(), as long as the Shapes layer itself is left at scale one.

        Args:
            world_coords (array-like): Nx3 array of (z, y, x) physical coordinates, e.g. a napari
                rectangle's `shapes_layer.data[i]` (4 corners, all sharing the same z -- the slice it was
                drawn on).
            scale_ind (int, optional): Scale index the pixel bbox should be expressed at. Defaults to 0.
            channel_index (optional): The channel whose raw pixel space to convert into. Defaults to
                self.channel_index_registration -- leave at the default when composing with extract_patch,
                since that's the pixel space it expects coordinates in.

        Returns:
            tuple[np.ndarray, np.ndarray]: (top_left, size), both integer (z, y, x) arrays.
        """
        if channel_index is None:
            channel_index = self.channel_index_registration

        coords = np.asarray(world_coords, dtype=float)
        translation = self.get_translation(scale_ind=scale_ind, channel_index=channel_index)
        spacing = self.get_spacing(scale_ind=scale_ind)
        if not self.per_channel_zarr:
            translation = translation[1:]
            spacing = spacing[1:]

        pixel_coords = (coords - translation) / spacing
        top_left = np.floor(pixel_coords.min(axis=0)).astype(int)
        bottom_right = np.ceil(pixel_coords.max(axis=0)).astype(int)
        return top_left, bottom_right - top_left

    def get_high_res_coords(self, coords, scale_ind=0, resolution_um=None, transpose=True):
        """Get the coordinates in high resolution from the low resolution coordinates.

        Args:
            coords (np.ndarray): The low resolution coordinates (z, y, x).
            scale_ind (int): The scale index of the high resolution coordinates. Default is 0 (highest resolution).
            resolution_um (list, np.ndarray): The resolution in micrometers (um) for coords, axis convention (z, y, x). If None, the resolution from params["registration"]["resolution_um_zyx"] is used. Default is None.
            transpose (bool): If True, the spacing is transposed based on the params["permutation"]["order"]. Default is False.

        Returns:
            np.ndarray: The high resolution coordinates (z, y, x).
        """
        if resolution_um is None:
            resolution_um = self.params["registration"]["resolution_um_zyx"]

        spacing = self.get_spacing(scale_ind=scale_ind, transpose=transpose)
        high_res = spacing if self.per_channel_zarr else spacing[1:]  # Skip channel dimension for multichannel

        high_res_coords = coords.copy()
        high_res_coords[0] = int(np.round(coords[0] * resolution_um[0] / high_res[0]))
        high_res_coords[1] = int(np.round(coords[1] * resolution_um[1] / high_res[1]))
        high_res_coords[2] = int(np.round(coords[2] * resolution_um[2] / high_res[2]))

        return high_res_coords

    def set_patch_location_from_ct(self, microct_ln, spacing_he, scale_ind=1):
        """Set the patch location from the CT coordinates.

        Args:
            microct_ln (MicroCTVolume): The MicroCTVolume object from the same lymph node as the LSFM data.
            spacing_he (float): The mean spacing (average of x and y) of the HE data in microns.
            scale_ind (int, optional): The scale index to use for the LSFM data. Defaults to 1. 1 is the highest isotropic resolution.
        """
        df = microct_ln.patch_locations

        crop_box = microct_ln.params["crop"]["bounding_box"]
        padding = microct_ln.params["registration"]["padding"]
        # The micro-CT lymph node of the LSFM registration can start above the H&E plane the patches are counted from.
        lsfm_z_offset = microct_ln.params["registration"].get("lsfm_z_offset", 0)

        # Coordinates from the registered LSFM to microCT space (microCT LN cropped and padded space) = the space to use in DaskTransformExtractor
        df["z_lsfm"] = df["z_ct_min"] + lsfm_z_offset - crop_box["z_min"] + padding[0][0]
        df["y_lsfm"] = df["y_ct"] - crop_box["y_min"] + padding[1][0]
        df["x_lsfm"] = df["x_ct"] - crop_box["x_min"] + padding[2][0]

        resolution_um = self.params["registration"]["resolution_um_zyx"]  # Same that microCT
        spacing_full = self.get_spacing(scale_ind=scale_ind, transpose=True)
        high_res = spacing_full if self.per_channel_zarr else spacing_full[1:]  # Skip channel dimension for multichannel
        scale_zyx = np.array(resolution_um, dtype=float) / np.array(high_res, dtype=float)

        # Ensure numeric dtype, then round and cast
        df["z_lsfm"] = np.rint(df["z_lsfm"].astype(float) * scale_zyx[0]).astype(int)
        df["y_lsfm"] = np.rint(df["y_lsfm"].astype(float) * scale_zyx[1]).astype(int)
        df["x_lsfm"] = np.rint(df["x_lsfm"].astype(float) * scale_zyx[2]).astype(int)

        microct_ln.patches_info["lsfm_scale_ind"] = scale_ind

        spacing_full = self.get_spacing(scale_ind=scale_ind, transpose=True)
        spacing = spacing_full if self.per_channel_zarr else spacing_full[1:]
        down_factor = spacing / spacing_he
        patch_size_lsfm = (
            microct_ln.patches_info["he_patch_size"] * microct_ln.patches_info["he_patches_number_in_one_ct_patch_length"] / down_factor
        )
        lsfm_patch_size = np.rint(patch_size_lsfm).astype(np.int64).tolist()
        microct_ln.patches_info["lsfm_patch_size"] = [int(v) for v in lsfm_patch_size]

        microct_ln.patches_info["downsampling_factor_lsfm_ct"] = list(resolution_um / spacing)  # z,y,x

        return df, microct_ln.patches_info

    def get_info_for_dask_transform_extractor(self, patch_size, top_left, scale_ind=0, resolution_um=None):
        """Get the information needed for the affine dask patch extractor.

        Args:
            patch_size (tuple): The size of the patch (depth, height, width).
            top_left (np.ndarray): The top-left coordinates of the patch (z, y, x).
            scale_ind (int): The scale index of the high resolution coordinates. Default is 0 (highest resolution).
        """
        info_dict = {}

        info_dict["patch_size"] = self.get_high_res_coords(patch_size, scale_ind=scale_ind, resolution_um=resolution_um, transpose=True)
        info_dict["top_left"] = self.get_high_res_coords(top_left, scale_ind=scale_ind, resolution_um=resolution_um, transpose=True)

        info_dict["padding"] = self.params["registration"]["padding_per_scale"][str(scale_ind)]

        if not self.high_res_preprocessed:
            info_dict["bounding_box"] = self.params["crop"]["bounding_box_per_scale"][str(scale_ind)]
            axis_trans = self.get_numpy_order_axis_permutation()
            info_dict["axis_transposition"] = axis_trans if self.per_channel_zarr else np.array(axis_trans[1:]) - 1

        path = sorted(
            glob.glob(
                os.path.join(
                    self.result_folder,
                    "registration/pipeline/{}_{}/affine/*/checkpoints/*.ckpt".format(
                        self.params["registration"]["moving_modality"], self.params["registration"]["fixed_modality"]
                    ),
                )
            )
        )
        assert len(path) == 1, "More than one or no affine checkpoint found. Please check the registration folder."
        info_dict["affine_matrix"] = torch.load(path[0], map_location="cpu")["state_dict"]["affine_matrix"][0]

        deformable_path = sorted(
            glob.glob(
                os.path.join(
                    self.result_folder,
                    "registration/pipeline/{}_{}/deformable/*/checkpoints/*.ckpt".format(
                        self.params["registration"]["moving_modality"], self.params["registration"]["fixed_modality"]
                    ),
                )
            )
        )

        assert len(deformable_path) <= 1, "More than one deformable checkpoint found. Please check the registration folder."
        info_dict["deformable_model"] = deformable_path[0] if len(deformable_path) > 0 else None

        return info_dict

    def set_coord_warper(self, patch_size, scale_ind=0, channel_index=None, buffer_window=4):
        """Set the coord warper for the LSFM data.

        Args:
            patch_size (tuple): The size of the patch (depth, height, width).
            scale_ind (int): The scale index of the high resolution coordinates. Default is 0 (highest resolution).
            channel_index (int, optional): The index of the channel to extract. If None, all channels are extracted. Defaults to None.
            buffer_window (int, optional): The buffer window to use for the affine dask extractor. Defaults to 4.
        """

        info_dict = self.get_info_for_dask_transform_extractor(patch_size, top_left=np.array([0, 0, 0]), scale_ind=scale_ind)

        # DaskTransformExtractor applies one shared bounding_box/theta to every channel in the stack.
        # If high_res_preprocessing/crop_zarr already ran, channels were cropped into the registration
        # channel's frame and are already aligned. Otherwise the raw per-channel arrays still need to be
        # shifted into that frame here, or non-registration channels would be sampled from the wrong location.
        if isinstance(channel_index, int):
            if self.per_channel_zarr:
                dask_array = self._get_dask_array(scale_ind=scale_ind, channel_index=channel_index)
                if not self.channel_arrays_aligned and channel_index != self.channel_index_registration:
                    reference_array = self._get_dask_array(scale_ind=scale_ind, channel_index=self.channel_index_registration)
                    offset = self.get_channel_pixel_offset(scale_ind=scale_ind, channel_index=channel_index)
                    dask_array = self._align_channel_array(dask_array, offset, reference_array.shape)
            else:
                dask_array = self.data_ome_zarr.data[scale_ind][channel_index, :]
        else:
            if self.per_channel_zarr:
                # Stack all channels, aligned to the registration channel's raw pixel space
                reference_array = self._get_dask_array(scale_ind=scale_ind, channel_index=self.channel_index_registration)
                dask_arrays = []
                for ch_idx in sorted(self.data_ome_zarr_dict.keys()):
                    arr = self._get_dask_array(scale_ind=scale_ind, channel_index=ch_idx)
                    if not self.channel_arrays_aligned and ch_idx != self.channel_index_registration:
                        offset = self.get_channel_pixel_offset(scale_ind=scale_ind, channel_index=ch_idx)
                        arr = self._align_channel_array(arr, offset, reference_array.shape)
                    dask_arrays.append(arr)
                dask_array = da.stack(dask_arrays, axis=0)
            else:
                dask_array = self.data_ome_zarr.data[scale_ind]

        self.coord_warper = DaskTransformExtractor(
            dask_array=dask_array,
            theta=info_dict["affine_matrix"],
            patch_size=info_dict["patch_size"],
            bounding_box=info_dict["bounding_box"]
            if "bounding_box" in info_dict.keys()
            else None,  # No bounding box, already cropped in reg_pipeline
            axis_transposition=info_dict["axis_transposition"] if "axis_transposition" in info_dict.keys() else None,
            invert_theta=False,
            padding=info_dict["padding"],  # Padding used during registration
            buffer_window=buffer_window,
            deformable_model=info_dict["deformable_model"],
            debug=self.debug,
        )
