import sys

sys.path.append("../../")
import copy

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from shapely.geometry import Polygon
from tiatoolbox.annotation.storage import Annotation, DictionaryStore

from hist3d.helper.utils import load_json

#: The annotation classes and their integer codes, as they are rasterised into every mask PNG.
#: Module-level so that a consumer of those PNGs (an error-analysis figure, a QC panel) can name and
#: colour the codes without instantiating a ``GeoJsonHE``, which needs a GeoJSON file on disk.
DEFAULT_CATEGORY_DICT = {
    "Lymph node": 1,
    "Metastasis": 2,
    "Germinal center": 3,
    "Vessels": 4,
    "Primary tumor": 5,
    "Tumor deposits": 6,
    "Primary tissue": 7,
    "Background": 0,
}

#: RGB shown for each class, everywhere annotations are drawn. One table, so a mask in a paper
#: figure carries the same colours as the same mask in the debug viewer.
CATEGORY_COLORS = {
    0: (50, 50, 50),  # Background (Dark gray)
    1: (229, 100, 84),  # Lymph node (Coral red/salmon)
    2: (117, 173, 81),  # Metastasis (Medium green)
    3: (234, 40, 241),  # Germinal center (Bright magenta/pink)
    4: (106, 29, 125),  # Vessels (Purple)
    5: (54, 90, 113),  # Primary tumor (Navy blue)
    6: (212, 185, 60),  # Tumor deposits (Golden yellow)
    7: (234, 40, 241),  # Primary tissue (Bright magenta/pink) - Note: Same as Germinal center
}


class GeoJsonHE:
    """
    A class to represent a geojson annotation from H&E. Some functionnalities are inspired or copied from view_annotations.ipynb from Javier Garcia Baroja (UniBern).
    """

    def __init__(
        self,
        geojson_path,
        slide_dim_level_0,
        origin=(0, 0),
        category_dict=DEFAULT_CATEGORY_DICT,
        reorder_lymph_nodes=True,
        ln_order=None,
        mpp=None,
        min_ln_area_um2=50000,
    ):
        """
        Initialize the GeoJsonHE with a GeoJSON object.

        :param geojson: A GeoJSON object representing the heatmap.
        :param mpp: Microns per pixel at level 0, used to convert contour areas to physical units.
            Required to enable the ``min_ln_area_um2`` filter; if None the filter is disabled.
        :param min_ln_area_um2: Minimum physical area (in um^2) for a "Lymph node" contour to be kept.
            Drops tiny spurious annotations consistently at every level. Set to None to disable.
        """
        self.geojson_path = geojson_path
        self.geojson = load_json(self.geojson_path)
        self.slide_dim_level_0 = slide_dim_level_0
        self.origin = origin  # (x, y) coordinates of the top-left corner of the slide in level 0 coordinates
        self.backup_origin = origin  # Backup of the original origin
        self.category_dict = category_dict
        self.colormap = dict(CATEGORY_COLORS)
        self.preprocessed_contours = dict()
        self.reorder_lymph_nodes = reorder_lymph_nodes
        self.ln_order = ln_order
        self.mpp = mpp
        self.min_ln_area_um2 = min_ln_area_um2

        if self.min_ln_area_um2 is not None and self.mpp is None:
            print("Warning: mpp not provided to GeoJsonHE. Minimum lymph node area filter is disabled.")

        self.verify_level_in_preprocessed_contours(level=0)  # Preprocess contours at level 0

    @staticmethod
    def remove_duplicate_points(contour):
        contour = contour.reshape(-1, 2)  # (N, 1, 2) → (N, 2)
        seen = set()
        mask = []

        for pt in map(tuple, contour):
            if pt not in seen:
                seen.add(pt)
                mask.append(True)
            else:
                mask.append(False)

        unique_contour = contour[mask]
        # add original first point to the end
        if len(unique_contour) > 0 and not np.array_equal(unique_contour[0], unique_contour[-1]):
            unique_contour = np.vstack([unique_contour, unique_contour[0]])
        unique_contour = unique_contour.reshape(-1, 1, 2).astype(np.int32)
        return unique_contour

    @staticmethod
    def sort_LN_by_position(ln_contours):
        """
        Sort lymph nodes based on their position in the slide, starting from the top-left corner.
        Nodes that appear higher (smaller y-min) are prioritized.
        For nodes at similar heights, the leftmost node (smaller x-min) comes first.

        Args:
            ln_contours (list): List of the lymph node contours.

        Returns:
            list: Sorted indices of lymph nodes
        """
        # Calculate bounding box for each contour
        bboxes = []
        for i, contour in enumerate(ln_contours):
            x, y, w, h = cv2.boundingRect(contour)
            # No need to convert to level 0 coordinates (*level_downsampling, + self.origin)
            # Store the index, y_min (top), and x_min (left) for each LN
            bboxes.append((i, y, x))

        # Sort nodes into "rows" based on their y-coordinate
        # Then sort within each row by x-coordinate
        sorted_indices = [item[0] for item in sorted(bboxes, key=lambda bbox: (bbox[1], bbox[2]))]

        return sorted_indices

    def keep_only_central_LN(self):
        """Filter the lymph nodes in the annotation by keeping only the most central-located one."""

        diff_from_center = {}
        for i, feature in enumerate(self.geojson["features"]):
            if "classification" in feature["properties"]:
                category = feature["properties"]["classification"]["name"]
            elif "type" in feature["properties"]:
                category = feature["properties"]["type"]

            if category != "Lymph node":
                continue

            mean_loc = np.array(feature["geometry"]["coordinates"][0]).mean(axis=0)
            diff_from_center[i] = np.linalg.norm(mean_loc - np.array([self.slide_dim_level_0[0] / 2, self.slide_dim_level_0[1] / 2]))

        if not diff_from_center:
            return  # No lymph nodes found

        central_ln_index = min(diff_from_center, key=diff_from_center.get)

        # Keep only features that are either the central LN or not LNs at all
        self.geojson["features"] = [
            feature for i, feature in enumerate(self.geojson["features"]) if i not in diff_from_center or i == central_ln_index
        ]

    def get_only_LN_geojson(self):
        """Filter the annotation to have only the lymph nodes annotation.

        Returns:
            geojson: A GeoJSON object containing only lymph nodes.
        """
        ln_geojson = copy.deepcopy(self.geojson)
        ln_geojson["features"] = [
            feature
            for feature in ln_geojson["features"]
            if ("classification" in feature["properties"] and feature["properties"]["classification"]["name"] == "Lymph node")
            or ("type" in feature["properties"] and feature["properties"]["type"] == "Lymph node")
        ]
        return ln_geojson

    def _is_lymph_node_too_small(self, outer_coordinates_level0):
        """Whether a lymph node contour falls below the minimum physical area.

        The area is computed from the original level-0 coordinates (before the per-level
        integer downsampling) so the keep/drop decision is identical at every pyramid level.
        Without this, tiny spurious annotations only collapse and get dropped at high levels
        (e.g. the >3-unique-points check at level >= 6), producing a phantom extra lymph node
        at levels 0-5. Requires mpp to convert px^2 to um^2; disabled when mpp is None.

        Args:
            outer_coordinates_level0 (list): Outer ring coordinates in level-0 pixels.

        Returns:
            bool: True if the contour should be discarded as too small.
        """
        mpp = getattr(self, "mpp", None)
        min_ln_area_um2 = getattr(self, "min_ln_area_um2", None)
        if mpp is None or min_ln_area_um2 is None:
            return False
        contour = np.array(outer_coordinates_level0, dtype=np.float32)
        area_um2 = cv2.contourArea(contour) * (mpp**2)
        return area_um2 < min_ln_area_um2

    def extract_contours_from_geojson(self, level=0):
        """Extract the contours of every feature, grouped by category.

        Holes are kept aligned with the outer contour they belong to: ``dict_of_hole_contour_lists[cat][i]``
        holds the holes of ``dict_of_outer_contour_lists[cat][i]``. Pooling all the holes of a category
        together would subtract a hole from every polygon of that class, and would erase the tissue islands
        that are stored as separate features inside the hole of a larger one.
        """
        dict_of_outer_contour_lists = {k: [] for k in self.category_dict.values()}
        dict_of_hole_contour_lists = {k: [] for k in self.category_dict.values()}

        downsampling_factor = 2**level

        for feature in self.geojson["features"]:
            if "classification" in feature["properties"]:
                category = feature["properties"]["classification"]["name"]
            elif "type" in feature["properties"]:
                category = feature["properties"]["type"]
            else:
                continue
            if category not in self.category_dict.keys():
                continue
            category = self.category_dict[category]
            coordinates = feature["geometry"]["coordinates"]

            if len(coordinates) == 0:
                continue
            elif len(coordinates) >= 1 and isinstance(coordinates[0][0], (int, float)):
                coordinates = [coordinates]

            # Drop tiny spurious lymph node annotations based on their physical area (level-independent)
            if category == self.category_dict["Lymph node"] and self._is_lymph_node_too_small(coordinates[0]):
                continue

            outer_contour = np.array(coordinates[0], dtype=np.int32) // downsampling_factor
            outer_contour = self.remove_duplicate_points(outer_contour)
            if np.unique(outer_contour, axis=0).shape[0] > 3:
                # remove duplicates keeping the same order
                dict_of_outer_contour_lists[category].append(outer_contour)
            else:
                continue

            holes = []
            for hole in coordinates[1:]:
                hole = np.array(hole, dtype=np.int32) // downsampling_factor
                hole = self.remove_duplicate_points(hole)
                if np.unique(hole, axis=0).shape[0] > 3:
                    holes.append(hole)
            dict_of_hole_contour_lists[category].append(holes)

        if self.reorder_lymph_nodes:
            # Reorder the lymph nodes based on their position to match the lsfm numbering convention
            ln_cat = self.category_dict["Lymph node"]
            self.ln_order = self.sort_LN_by_position(dict_of_outer_contour_lists[ln_cat])
            dict_of_outer_contour_lists[ln_cat] = [dict_of_outer_contour_lists[ln_cat][i] for i in self.ln_order]
            dict_of_hole_contour_lists[ln_cat] = [dict_of_hole_contour_lists[ln_cat][i] for i in self.ln_order]

        return dict_of_outer_contour_lists, dict_of_hole_contour_lists

    def verify_level_in_preprocessed_contours(self, level):
        if level not in self.preprocessed_contours:
            dict_of_outer_contour_lists, dict_of_hole_contour_lists = self.extract_contours_from_geojson(level)
            self.preprocessed_contours[level] = {"outer": dict_of_outer_contour_lists, "hole": dict_of_hole_contour_lists}

    def create_patch_mask_from_contours(self, patch_x, patch_y, patch_size, level=0, order=None, category_filter=None):
        """
        Create a mask for a specific patch using pre-extracted contour lists. Can also be used to create a mask for the whole slide by
        setting patch_size to None and patch_x, patch_y to 0; be careful to increase the level_downsampling to not use too much memory.
        Be careful for mrxs file the annotation coordinates are in level 0 coordinates from bounds.

        Args:
            dict_of_outer_contour_lists (dict): Dictionary mapping category IDs to lists of contours
            dict_of_hole_contour_lists (dict): Dictionary mapping category IDs to lists of hole contours
            patch_x (int): X-coordinate of patch top-left corner (in level 0 coordinates without bounds)
            patch_y (int): Y-coordinate of patch top-left corner (in level 0 coordinates without bounds)
            patch_size (tuple): Size of the patch (width, height) in level 0. If None, the whole slide shape is used.
            level (int): Level used used when extracting the contours (downsampling factor = 2 ** level)
            order (list): List specifying category priority (lower indices have higher priority)

        Returns:
            np.ndarray: Mask for the specific patch with annotation categories
        """
        self.verify_level_in_preprocessed_contours(level)
        downsampling_factor = 2**level

        patch_x = int(patch_x - self.origin[0])
        patch_y = int(patch_y - self.origin[1])

        if patch_size is None:
            patch_size = (self.slide_dim_level_0[0], self.slide_dim_level_0[1])

        # Create empty mask for the patch
        mask_shape = (int(np.round(patch_size[1] / downsampling_factor)), int(np.round(patch_size[0] / downsampling_factor)))
        mask = np.zeros(mask_shape, dtype=np.uint8)

        # Convert patch bounds to downsampled coordinates
        patch_x_ds = patch_x // downsampling_factor
        patch_y_ds = patch_y // downsampling_factor
        patch_w_ds = patch_size[0] // downsampling_factor
        patch_h_ds = patch_size[1] // downsampling_factor

        # Filter and adjust contours for this patch, keeping each outer contour with its own holes
        filtered_features = {}

        category_filter = (
            [self.category_dict[cat.lower().replace("_", " ").capitalize()] for cat in category_filter]
            if category_filter is not None
            else None
        )
        all_categories = self.preprocessed_contours[level]["outer"].keys() if category_filter is None else category_filter

        offset = np.array([[[patch_x_ds, patch_y_ds]]], dtype=np.int32)

        for cat in all_categories:
            filtered_features[cat] = []

            outer_contours = self.preprocessed_contours[level]["outer"][cat]
            hole_contours = self.preprocessed_contours[level]["hole"][cat]

            for contour, holes in zip(outer_contours, hole_contours):
                # Use bounding box check for intersection instead of cv2.intersectConvexConvex
                x, y, w, h = cv2.boundingRect(contour)

                # Check if the bounding box of the contour overlaps with the patch
                if x < patch_x_ds + patch_w_ds and x + w > patch_x_ds and y < patch_y_ds + patch_h_ds and y + h > patch_y_ds:
                    # Adjust contour coordinates relative to patch
                    filtered_features[cat].append((contour - offset, [hole - offset for hole in holes]))

        # Draw filtered contours
        if order is None:
            order = filtered_features.keys()

        for cat in filtered_features.keys():
            # Create a temporary mask to properly handle contours that extend outside
            temp_mask = np.zeros_like(mask)

            for contour, holes in filtered_features[cat]:
                self._draw_feature(temp_mask, contour, holes)

            # Apply the temporary mask to the final mask
            mask[temp_mask == 1] = cat

        return mask

    @staticmethod
    def _draw_feature(temp_mask, outer_contour, holes):
        """Rasterize a single polygon (outer ring minus its own holes) onto ``temp_mask`` in place.

        Every ring is filled with its own ``cv2.fillPoly`` call, restricted to the bounding box of the
        outer ring. Passing several polygons to a single ``fillPoly`` call would rasterize them with an
        even-odd rule rather than a union, so a polygon drawn twice cancels out to its 1-pixel outline and a
        polygon nested in another punches a hole in it. Confining the holes to their own feature's bounding
        box likewise stops them from eating into neighbouring polygons of the same category.

        Args:
            temp_mask (np.ndarray): Binary mask of the patch, modified in place.
            outer_contour (np.ndarray): Outer ring, already expressed in patch coordinates.
            holes (list): Hole rings belonging to this outer ring, in patch coordinates.
        """
        x, y, w, h = cv2.boundingRect(outer_contour)

        # Clip the bounding box to the patch; contours may extend outside of it
        x_min, y_min = max(x, 0), max(y, 0)
        x_max, y_max = min(x + w, temp_mask.shape[1]), min(y + h, temp_mask.shape[0])
        if x_max <= x_min or y_max <= y_min:
            return

        sub_mask = np.zeros((y_max - y_min, x_max - x_min), dtype=temp_mask.dtype)
        sub_offset = np.array([[[x_min, y_min]]], dtype=np.int32)

        cv2.fillPoly(sub_mask, [outer_contour - sub_offset], 1)
        for hole in holes:
            cv2.fillPoly(sub_mask, [hole - sub_offset], 0)

        # Union with what is already drawn, so islands stored as separate features are not overwritten
        region = temp_mask[y_min:y_max, x_min:x_max]
        np.maximum(region, sub_mask, out=region)

    def plot_mask(self, mask, ax=None):
        annotation_mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        for key, color in self.colormap.items():
            annotation_mask_rgb[mask == key] = color

        return_axis = ax is not None
        if ax is None:
            fig, ax = plt.subplots()

        ax.imshow(annotation_mask_rgb)
        ax.set_title("Annotation Mask")

        if return_axis:
            return ax
        plt.show()

    def debug_full_mask(self, level=6, title="Full annotation mask", include_ln_bbox_coord=False, category_filter=None):
        self.preprocessed_contours = dict()  # Reset preprocessed contours to force re-extraction
        self.verify_level_in_preprocessed_contours(0)

        if include_ln_bbox_coord:
            ln_contours = self.preprocessed_contours[0]["outer"][1]
            for ln_number, contour in enumerate(ln_contours):
                x, y, w, h = self.bbox_individual_LN(ln_number, margin_factor=0, min_size=None)
                coord = [x, y, w, h]
                print("Box {}: ".format(ln_number))
                print("x,y,w,h = {}".format(coord))

        mask = self.create_patch_mask_from_contours(
            patch_x=self.origin[0], patch_y=self.origin[1], patch_size=None, level=level, category_filter=category_filter
        )

        fig, ax = plt.subplots(figsize=(10, 10))
        self.plot_mask(mask, ax=ax)
        ax.set_title(title)
        plt.show()

    def reload_geojson(self):
        """
        Reload the GeoJSON file and reset preprocessed contours.
        """
        self.geojson = load_json(self.geojson_path)
        self.preprocessed_contours = dict()
        self.origin = self.backup_origin  # Reset the origin to the original value

    def apply_affine_transformation(self, affine_matrix):
        """
        Apply an affine transformation to all contours in the GeoJSON.

        Args:
            affine_matrix (numpy.array): A 2x3 or 3x3 numpy array representing an affine transformation.
                                        If 2x3, it's in the form [[a, b, c], [d, e, f]] where:
                                            x' = a*x + b*y + c
                                            y' = d*x + e*y + f
                                        If 3x3, it's in homogeneous coordinates with the last row assumed to be [0, 0, 1]

                                        Common transformations:
                                        - Translation by (tx, ty): [[1, 0, tx], [0, 1, ty]]
                                        - Scaling by (sx, sy): [[sx, 0, 0], [0, sy, 0]]
                                        - Rotation by angle θ: [[cos(θ), -sin(θ), 0], [sin(θ), cos(θ), 0]]
        """
        # Ensure we have a 2x3 matrix for cv2.transform
        if affine_matrix.shape == (3, 3):
            affine_matrix = affine_matrix[:2]

        # Iterate through all features in the GeoJSON
        for feature in self.geojson["features"]:
            if feature["geometry"]["type"] != "Polygon":
                continue

            coordinates = feature["geometry"]["coordinates"]

            if len(coordinates) == 0:
                continue

            # Check if this is a simple polygon (list of points) vs polygon with holes
            if isinstance(coordinates[0][0], (int, float)):
                # This is a simple polygon format (list of points)
                # Convert to numpy array for transformation
                points = np.array(coordinates, dtype=np.float32).reshape(-1, 1, 2)

                # Apply the transformation
                transformed_points = cv2.transform(points, affine_matrix)

                # Convert back to the format expected by GeoJSON
                feature["geometry"]["coordinates"] = transformed_points.reshape(-1, 2).tolist()
            else:
                # This is a polygon with possibly multiple rings (outer ring + holes)
                transformed_coordinates = []

                for ring in coordinates:
                    # Convert to numpy array for transformation
                    points = np.array(ring, dtype=np.float32).reshape(-1, 1, 2)

                    # Apply the transformation
                    transformed_points = cv2.transform(points, affine_matrix)

                    # Convert back to list format
                    transformed_coordinates.append(transformed_points.reshape(-1, 2).tolist())

                # Update the feature's coordinates
                feature["geometry"]["coordinates"] = transformed_coordinates

        # Reset the preprocessed contours to ensure they are recalculated
        self.preprocessed_contours = dict()

    def apply_deformable_displacement(self, src_points, fwd_dx_samples, fwd_dy_samples):
        """Apply a deformable displacement to the annotation by interpolating the provided displacements at the annotation points.
        Uses the combined backward source map (same one that pyvips mapim uses for perfect image warping) and inverts it via scattered
        interpolation to get an accurate forward map for annotation points.

        Args:
            src_points (np.ndarray): An (M, 2) array of source points where the displacements are defined.
            fwd_dx_samples (np.ndarray): An (M,) array of forward x-displacements corresponding to src_points.
            fwd_dy_samples (np.ndarray): An (M,) array of forward y-displacements corresponding to src_points.
        """
        # Build interpolators once. Rebuilding a Delaunay triangulation per ring is
        # expensive; evaluating all vertices in one batch is substantially faster.
        linear_dx = LinearNDInterpolator(src_points, fwd_dx_samples, fill_value=np.nan)
        linear_dy = LinearNDInterpolator(src_points, fwd_dy_samples, fill_value=np.nan)

        ring_infos = []
        all_points = []

        for feature_idx, feature in enumerate(self.geojson["features"]):
            if feature["geometry"]["type"] != "Polygon":
                continue

            coordinates = feature["geometry"]["coordinates"]
            if len(coordinates) == 0:
                continue

            single_ring = isinstance(coordinates[0][0], (int, float))
            coords_list = [coordinates] if single_ring else coordinates

            for ring_idx, ring in enumerate(coords_list):
                points = np.array(ring, dtype=np.float64)
                if points.size == 0:
                    continue

                ring_infos.append(
                    {
                        "feature_idx": feature_idx,
                        "ring_idx": ring_idx,
                        "single_ring": single_ring,
                        "n_points": points.shape[0],
                    }
                )
                all_points.append(points)

        if all_points:
            stacked_points = np.concatenate(all_points, axis=0)

            dx = np.asarray(linear_dx(stacked_points), dtype=np.float64)
            dy = np.asarray(linear_dy(stacked_points), dtype=np.float64)

            missing = np.isnan(dx) | np.isnan(dy)
            if np.any(missing):
                nearest_dx = NearestNDInterpolator(src_points, fwd_dx_samples)
                nearest_dy = NearestNDInterpolator(src_points, fwd_dy_samples)
                dx[missing] = np.asarray(nearest_dx(stacked_points[missing]), dtype=np.float64)
                dy[missing] = np.asarray(nearest_dy(stacked_points[missing]), dtype=np.float64)

            warped_points = stacked_points.copy()
            warped_points[:, 0] += dx
            warped_points[:, 1] += dy

            feature_updates = {}
            start = 0
            for info in ring_infos:
                end = start + info["n_points"]
                warped_ring = warped_points[start:end].tolist()
                start = end

                feature_idx = info["feature_idx"]
                if feature_idx not in feature_updates:
                    feature_updates[feature_idx] = {
                        "single_ring": info["single_ring"],
                        "rings": {},
                    }

                feature_updates[feature_idx]["rings"][info["ring_idx"]] = warped_ring

            for feature_idx, update in feature_updates.items():
                feature = self.geojson["features"][feature_idx]
                if update["single_ring"]:
                    feature["geometry"]["coordinates"] = update["rings"][0]
                else:
                    original = feature["geometry"]["coordinates"]
                    new_coords = []
                    for ring_idx, ring in enumerate(original):
                        if ring_idx in update["rings"]:
                            new_coords.append(update["rings"][ring_idx])
                        else:
                            new_coords.append(ring)
                    feature["geometry"]["coordinates"] = new_coords

        self.preprocessed_contours = dict()

    def rotate_90(self, clockwise=False):
        # Store dimensions and origin before rotation
        old_width, old_height = self.slide_dim_level_0
        old_x, old_y = self.origin

        # Swap dimensions based on rotation direction
        self.slide_dim_level_0 = (self.slide_dim_level_0[1], self.slide_dim_level_0[0])
        self.origin = (old_y, old_x)

        # Create transformation matrix and update origin based on rotation direction
        if clockwise:
            affine_mat = np.array([[0, -1, old_height - 1], [1, 0, 0]], dtype=np.float32)
        else:
            affine_mat = np.array([[0, 1, 0], [-1, 0, old_width - 1]], dtype=np.float32)

        # Apply transformation and debug
        self.apply_affine_transformation(affine_mat)

    def flip(self, horizontal=False, vertical=False):
        """Flip the annotation horizontally and/or vertically within the current canvas.

        Args:
            horizontal (bool): If True, flip left-right (mirror along vertical axis).
            vertical (bool): If True, flip up-down (mirror along horizontal axis).
        """
        if not horizontal and not vertical:
            return

        width, height = self.slide_dim_level_0

        if horizontal:
            flip_h_mat = np.array([[-1, 0, width - 1], [0, 1, 0]], dtype=np.float32)
            self.apply_affine_transformation(flip_h_mat)

        if vertical:
            flip_v_mat = np.array([[1, 0, 0], [0, -1, height - 1]], dtype=np.float32)
            self.apply_affine_transformation(flip_v_mat)

    def pad(self, padding):
        """Pad the annotation by translating coordinates and expanding canvas.

        Args:
            padding (tuple): ((top, bottom), (left, right))
        """
        top, bottom = padding[0]
        left, right = padding[1]

        # For left/top padding, we need to translate the annotation coordinates
        if left > 0 or top > 0:
            translation_matrix = np.array([[1, 0, left], [0, 1, top]], dtype=np.float32)
            self.apply_affine_transformation(translation_matrix)

        # Update canvas dimensions (this always works for all padding directions)
        new_width = self.slide_dim_level_0[0] + left + right
        new_height = self.slide_dim_level_0[1] + top + bottom
        self.slide_dim_level_0 = (new_width, new_height)

        # Do not update the origin because we already translated the coordinates

    def scale(self, scale_x, scale_y=None, debug=False):
        """Scale annotation coordinates and canvas dimensions.

        Args:
            scale_x (float): Horizontal scaling factor.
            scale_y (float, optional): Vertical scaling factor. If None, isotropic scaling is used.
            debug (bool, optional): Print debug information about scaling. Defaults to False.
        """
        if scale_y is None:
            scale_y = scale_x

        if scale_x <= 0 or scale_y <= 0:
            raise ValueError("scale factors must be > 0")

        old_dim = self.slide_dim_level_0
        old_origin = self.origin

        scale_mat = np.array([[scale_x, 0, 0], [0, scale_y, 0]], dtype=np.float32)
        self.apply_affine_transformation(scale_mat)

        self.slide_dim_level_0 = (
            int(np.round(self.slide_dim_level_0[0] * scale_x)),
            int(np.round(self.slide_dim_level_0[1] * scale_y)),
        )
        self.origin = (
            int(np.round(self.origin[0] * scale_x)),
            int(np.round(self.origin[1] * scale_y)),
        )

        # Coordinates are now in a downsampled space, so each pixel covers more physical distance.
        # Update mpp accordingly so the physical-area filter stays consistent (area invariant under scaling).
        if getattr(self, "mpp", None) is not None:
            self.mpp = self.mpp / float(np.sqrt(scale_x * scale_y))

        if debug:
            print(
                "Annotation scale applied: sx={:.4f}, sy={:.4f}, dim {} -> {}, origin {} -> {}".format(
                    scale_x,
                    scale_y,
                    old_dim,
                    self.slide_dim_level_0,
                    old_origin,
                    self.origin,
                )
            )

    def translation(self, absolute_bbox):
        translation_x = absolute_bbox["x_min"] - self.origin[0]
        translation_y = absolute_bbox["y_min"] - self.origin[1]
        translation_matrix = np.array([[1, 0, -translation_x], [0, 1, -translation_y]], dtype=np.float32)
        self.apply_affine_transformation(translation_matrix)
        self.origin = (absolute_bbox["x_min"], absolute_bbox["y_min"])
        self.slide_dim_level_0 = (absolute_bbox["x_max"] - absolute_bbox["x_min"], absolute_bbox["y_max"] - absolute_bbox["y_min"])

    def crop(self, crop_box):
        """Crop the annotation to the specified bounding box.

        Args:
            crop_box (dict): A dictionary with keys "x_min", "x_max", "y_min", "y_max" defining the crop area.
        """
        origin = (crop_box["x_min"] - self.origin[0], crop_box["y_min"] - self.origin[1])
        if origin != (0, 0):
            self.translation(crop_box)
            self.origin = (0, 0)
        else:
            self.origin = origin
            width = int(crop_box["x_max"] - crop_box["x_min"])
            height = int(crop_box["y_max"] - crop_box["y_min"])
            self.slide_dim_level_0 = (width, height)

    def number_of_LNs(self):
        self.verify_level_in_preprocessed_contours(0)
        cat = self.category_dict["Lymph node"]
        return len(self.preprocessed_contours[0]["outer"][cat])

    def center_of_LNs(self, level=0):
        """
        Compute the center coordinates of each lymph node in the annotation.

        Returns:
            list: List of (x, y) center coordinates for each lymph node, in level 0 coordinates
        """
        self.verify_level_in_preprocessed_contours(level)

        # Get the lymph node category
        ln_cat = self.category_dict["Lymph node"]

        # Get the contours for lymph nodes
        ln_contours = self.preprocessed_contours[level]["outer"][ln_cat]

        centers = []
        for contour in ln_contours:
            # Calculate moments of the contour
            M = cv2.moments(contour)

            # Check if the area is not zero to avoid division by zero
            if M["m00"] != 0:
                # Calculate centroid using moments
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Convert back to level 0 coordinates
                cx = cx + self.origin[0]
                cy = cy + self.origin[1]

                centers.append((cx, cy))
            else:
                # If the area is zero (unlikely but possible), use the mean of points
                mean_x = np.mean(contour[:, 0, 0])
                mean_y = np.mean(contour[:, 0, 1])

                # Convert back to level 0 coordinates
                mean_x = mean_x + self.origin[0]
                mean_y = mean_y + self.origin[1]

                centers.append((int(mean_x), int(mean_y)))

        return centers

    def bbox_individual_LN(self, ln_number, margin_factor=0, min_size=None):
        """
        Create a bounding box for an individual lymph node at level 0.

        Args:
            ln_number (int): Index of the lymph node to mask (0-based)
            margin_factor (float): Margin factor around the lymph node to include in the mask without downsampling, factor of the bounding box size
            min_size (int): Minimum size (width and height) of the bounding box. If the calculated size is smaller, it will be expanded to this size.

        Returns:
            tuple: (mask, (x, y, width, height)) where mask is the binary mask and the tuple contains the region in level 0 coordinates
        """
        self.verify_level_in_preprocessed_contours(0)

        # Get the lymph node category
        ln_cat = self.category_dict["Lymph node"]

        # Get the contours for lymph nodes, need level 0 coordinates for create_patch_mask_from_contours
        ln_contours = self.preprocessed_contours[0]["outer"][ln_cat]

        if ln_number < 0 or ln_number >= len(ln_contours):
            raise ValueError(f"Invalid lymph node number. Should be between 0 and {len(ln_contours)-1}")

        # Get the specific contour
        contour = ln_contours[ln_number]

        # Get the bounding rectangle of the contour
        x, y, w, h = cv2.boundingRect(contour)

        margin_w = int(np.round(margin_factor * w))
        margin_h = int(np.round(margin_factor * h))

        # Convert to level 0 coordinates
        x = x + self.origin[0] - np.round(margin_w / 2)
        y = y + self.origin[1] - np.round(margin_h / 2)
        w = w + margin_w
        h = h + margin_h

        if min_size is not None:
            if w < min_size:
                diff_w = min_size - w
                x = x - diff_w // 2
                w = min_size
            if h < min_size:
                diff_h = min_size - h
                y = y - diff_h // 2
                h = min_size

        return x, y, w, h

    def get_fraction_of_pixels_per_category(self, mask):
        """
        Calculate the fraction of pixels in the mask for each category.

        Args:
            mask (np.ndarray): The mask array where each pixel value corresponds to a category ID.

        Returns:
            dict: A dictionary with category names as keys and their corresponding
                pixel fractions as values, ordered according to category_dict.
        """
        # Count pixels by category ID
        total_pixels = mask.size
        unique, counts = np.unique(mask, return_counts=True)

        # Create counts dictionary
        count_by_id = dict(zip(unique, counts))

        # Initialize result dictionary
        fractions = dict()

        # Fill in fractions in the order of category_dict
        for name, id_val in self.category_dict.items():
            count = count_by_id.get(id_val, 0)
            # Cast to Python float so the dict serializes as a plain literal (numpy 2.x reprs
            # np.float64 as "np.float64(...)", which ast.literal_eval cannot parse on reload).
            fractions[name] = float(count / total_pixels)

        return fractions

    def create_filtered_instance_for_ln(self, crop_box):
        """
        Create a new GeoJsonHE instance filtered to contain only data within the specified bounding box.
        The coordinates are translated so that the new origin becomes (0, 0).

        Args:
            crop_box (dict): A dictionary with keys "x_min", "x_max", "y_min", "y_max" defining the crop area.

        Returns:
            GeoJsonHE: A new GeoJsonHE instance with filtered data.
        """
        if self.origin != (0, 0):
            crop_box = {
                "x_min": crop_box["x_min"] - self.origin[0],
                "x_max": crop_box["x_max"] - self.origin[0],
                "y_min": crop_box["y_min"] - self.origin[1],
                "y_max": crop_box["y_max"] - self.origin[1],
            }

        # Create a deep copy of the current geojson to avoid modifying the original
        filtered_geojson = copy.deepcopy(self.geojson)

        # Calculate the translation offset to move crop_box to origin (0,0)
        translation_x = crop_box["x_min"]
        translation_y = crop_box["y_min"]

        # Filter features based on the bounding box and translate coordinates
        filtered_features = []

        for feature in filtered_geojson["features"]:
            if feature["geometry"]["type"] != "Polygon":
                filtered_features.append(feature)
                continue

            coordinates = feature["geometry"]["coordinates"]
            if len(coordinates) == 0:
                continue

            # Get the category of this feature
            if "classification" in feature["properties"]:
                category_name = feature["properties"]["classification"]["name"]
            elif "type" in feature["properties"]:
                category_name = feature["properties"]["type"]
            else:
                continue

            if category_name not in self.category_dict.keys():
                continue

            # Check if this is a simple polygon or has holes
            if isinstance(coordinates[0][0], (int, float)):
                # Simple polygon format
                points = np.array(coordinates, dtype=np.float32)

                # Check if any part of the polygon is within the crop box
                x_coords = points[:, 0]
                y_coords = points[:, 1]

                # Check for intersection with crop box
                if (
                    x_coords.max() >= crop_box["x_min"]
                    and x_coords.min() <= crop_box["x_max"]
                    and y_coords.max() >= crop_box["y_min"]
                    and y_coords.min() <= crop_box["y_max"]
                ):
                    # Translate coordinates to new origin (0, 0)
                    translated_points = points.copy()
                    translated_points[:, 0] -= translation_x
                    translated_points[:, 1] -= translation_y

                    new_feature = copy.deepcopy(feature)
                    new_feature["geometry"]["coordinates"] = translated_points.tolist()
                    filtered_features.append(new_feature)
            else:
                # Polygon with holes
                new_coordinates = []
                has_valid_ring = False

                for ring in coordinates:
                    ring_points = np.array(ring, dtype=np.float32)
                    ring_x_coords = ring_points[:, 0]
                    ring_y_coords = ring_points[:, 1]

                    # Check intersection for each ring
                    if (
                        ring_x_coords.max() >= crop_box["x_min"]
                        and ring_x_coords.min() <= crop_box["x_max"]
                        and ring_y_coords.max() >= crop_box["y_min"]
                        and ring_y_coords.min() <= crop_box["y_max"]
                    ):
                        # Translate coordinates to new origin (0, 0)
                        translated_ring = ring_points.copy()
                        translated_ring[:, 0] -= translation_x
                        translated_ring[:, 1] -= translation_y
                        new_coordinates.append(translated_ring.tolist())
                        has_valid_ring = True

                if has_valid_ring:
                    new_feature = copy.deepcopy(feature)
                    new_feature["geometry"]["coordinates"] = new_coordinates
                    filtered_features.append(new_feature)

        # Update the filtered geojson with the new features
        filtered_geojson["features"] = filtered_features

        # Calculate new dimensions
        width = int(crop_box["x_max"] - crop_box["x_min"])
        height = int(crop_box["y_max"] - crop_box["y_min"])

        # Create a new GeoJsonHE instance with the filtered data
        new_instance = GeoJsonHE.__new__(GeoJsonHE)
        new_instance.geojson_path = self.geojson_path  # Keep reference to original
        new_instance.geojson = filtered_geojson
        new_instance.slide_dim_level_0 = (width, height)
        new_instance.origin = (
            crop_box["x_min"] + self.origin[0],
            crop_box["y_min"] + self.origin[1],
        )  # Update origin to the top-left corner of the crop box in level 0 coordinates
        new_instance.slide_dim_level_0 = (crop_box["x_max"] - crop_box["x_min"], crop_box["y_max"] - crop_box["y_min"])
        new_instance.category_dict = self.category_dict.copy()
        new_instance.colormap = self.colormap.copy()
        new_instance.preprocessed_contours = dict()
        new_instance.reorder_lymph_nodes = False  # No need to reorder because there is only one LN
        new_instance.ln_order = None  # Will be recalculated if needed
        new_instance.mpp = self.mpp  # Preserve resolution so the minimum lymph node area filter keeps working
        new_instance.min_ln_area_um2 = self.min_ln_area_um2

        # Keep only the central LN if multiple are present
        new_instance.keep_only_central_LN()

        # Preprocess contours at level 0
        new_instance.verify_level_in_preprocessed_contours(level=0)

        return new_instance

    def to_tiatoolbox_annotation_store(self, only_ln=False):
        """
        Convert the GeoJSON annotation to a TIAToolbox AnnotationStore.

        Args:
            only_ln (bool): If True, only include lymph node annotations

        Returns:
            DictionaryStore: TIAToolbox annotation store containing all annotations
        """
        store = DictionaryStore()

        if only_ln:
            geojson_to_use = self.get_only_LN_geojson()
        else:
            geojson_to_use = self.geojson

        for feature in geojson_to_use["features"]:
            if feature["geometry"]["type"] != "Polygon":
                continue

            coordinates = feature["geometry"]["coordinates"]
            if len(coordinates) == 0:
                continue

            # Get category
            if "classification" in feature["properties"]:
                category = feature["properties"]["classification"]["name"]
            elif "type" in feature["properties"]:
                category = feature["properties"]["type"]
            else:
                category = "Unknown"

            # Handle simple polygon vs polygon with holes
            if isinstance(coordinates[0][0], (int, float)):
                # Simple polygon
                coords = coordinates
            else:
                # Polygon with possible holes
                coords = coordinates[0]  # Outer ring

            # Adjust coordinates by origin
            adjusted_coords = [(x + self.origin[0], y + self.origin[1]) for x, y in coords]

            # Create Shapely polygon
            polygon = Polygon(adjusted_coords)

            # Create TIAToolbox annotation
            properties = {"type": category}
            annotation = Annotation(geometry=polygon, properties=properties)

            store.append(annotation)

        return store
