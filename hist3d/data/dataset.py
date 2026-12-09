import os

import numpy as np

from hist3d.data.database import Database
from hist3d.helper.utils import add_project_root
from hist3d.image.he import HESlide
from hist3d.image.lsfm import LSFMVolume
from hist3d.image.microct import MicroCTVolume
from hist3d.sample import Sample


class DatasetFromDB:
    # TODO: Get rid of the lymph_node_blocks when the whole dataset will be available (lymph_node_blocks=None) + update when other samples become available!
    def __init__(
        self,
        database,
        lymph_node_blocks=None,
        microct_with_cassette=True,
        reembedded=False,
        result_folder=add_project_root("results"),
        align_microct_resolution=False,
        z_orientation_auto=True,
        auto_crop_border=True,
        lsfm_channel_registration="autofluo",
        debug=False,
    ):
        """Load the dataset from a tinyDB database.

        Args:
            database (str): Json file containing the database.
            lymph_node_blocks (list, optional): List of lymph nodes ids to consider or list of lymph nodes entries. Defaults to None.
            microct_with_cassette (bool, optional): If True, use the microCT with cassette. Defaults to True.
            reembedded (bool, optional): Whether to use re-embedded data. Defaults to False.
            result_folder (str, optional): Folder where to save results. Defaults to "<repo>/results".
            z_orientation_auto (bool, optional): If True, automatically determine the z orientation of the microCT volume. Defaults to True.
            auto_crop_border (bool, optional): If True, automatically detect the paraffin block on the middle
                micro-CT slice and crop away the surrounding dark air border. Useful for unclipped volumes
                whose border artifacts otherwise mislead the initial orientation guesser. Defaults to False.
            lsfm_channel_registration (str or dict, optional): Name of the LSFM channel the registration
                with micro-CT runs on, e.g. "autofluo" or "CD3", or a dict giving it per lymph node block id,
                since the stains differ between samples. The default "autofluo" falls back to the channel of
                index 1 when the volume has no such channel; a channel given any other way has to exist.
                Defaults to "autofluo".
            debug (bool, optional): Debug mode. Defaults to False.

        """
        if isinstance(database, str):
            self.database = Database(
                root_data_folder="",
                file=database,
                delete_existing=False,
                microct_version="with_cassette" if microct_with_cassette else "without_cassette",
                reembedded=reembedded,
            )
        else:
            self.database = database

        self.result_folder = result_folder
        self.debug = debug
        self.microct_with_cassette = microct_with_cassette
        self.z_orientation_auto = z_orientation_auto
        self.reembedded = reembedded
        self.auto_crop_border = auto_crop_border
        self.lsfm_channel_registration = lsfm_channel_registration

        # TODO: To be adapted when other sort of tissue will be added than LNs
        if lymph_node_blocks is None:
            self.lymph_node_blocks = self.database.get_lymph_node_block_with_images(
                must_have_he=True, must_have_microct=True, must_have_lsfm=False
            )
            print(f"Found {len(self.lymph_node_blocks)} lymph nodes in the database.")
        else:
            if isinstance(lymph_node_blocks[0], str):
                self.lymph_node_blocks = self.database.tables["lymph_node_blocks"].search(
                    self.database.query.lymph_node_block_id.one_of(lymph_node_blocks)
                )
            else:
                self.lymph_node_blocks = lymph_node_blocks
        self.lymph_node_blocks = sorted(self.lymph_node_blocks, key=lambda x: x["lymph_node_block_id"])

        self.lowest_resolution_microct = None
        if align_microct_resolution:
            self.lowest_resolution_microct = self.database.get_lowest_resolution_mm_microct()

    def __len__(self):
        return len(self.lymph_node_blocks)

    def verify_images_dict(self, images_dict, index):
        for key in images_dict.keys():
            if key == "lsfm":
                print("{} LSFM lymph nodes found from the block.".format(len(images_dict[key])))
            elif len(images_dict[key]) > 1:
                raise ValueError(
                    "Multiple images found for lymph_node_block_id {}!".format(self.lymph_node_blocks[index]["lymph_node_block_id"])
                )
            elif len(images_dict[key]) == 0:
                images_dict[key] = {}
            else:
                images_dict[key] = images_dict[key][0]
        return images_dict

    def get_data_from_index(self, index, skip_he=False, skip_microct=False, skip_lsfm=False):
        images_dict = self.database.get_imaging_data_by_specific_key(
            self.lymph_node_blocks[index]["lymph_node_block_id"], key="lymph_node_block_id"
        )
        images_dict = self.verify_images_dict(images_dict, index=index)

        result_folder = os.path.join(self.result_folder, self.lymph_node_blocks[index]["lymph_node_block_id"])
        os.makedirs(result_folder, exist_ok=True)

        he_slide = None
        if not skip_he:
            he_slide = HESlide(
                path=images_dict["he"]["path"],
                annotation_file=images_dict["he"]["annotation_file"],
                double_he=images_dict["he"].get("double_he", None),
                debug=self.debug,
                result_folder=result_folder,
            )

        microct_volume = None
        if not skip_microct:
            microct_key = "microct_cassette" if self.microct_with_cassette else "microct_wo_cassette"
            microct_volume = MicroCTVolume(
                path=images_dict[microct_key]["path"],
                spacing=np.array(images_dict[microct_key]["resolution_um"]) * 1e-3,
                with_cassette=images_dict[microct_key]["with_cassette"],
                reembedded=self.reembedded,
                debug=self.debug,
                result_folder=result_folder,
                z_orientation="auto" if self.z_orientation_auto else images_dict[microct_key]["z_orientation"],
                add_slope_slide_to_discard=True,  # work better with 3dhist data
                initial_crop=images_dict[microct_key]["crop"],
                auto_crop_border=self.auto_crop_border,
                intensity_calibration=images_dict[microct_key].get("intensity_calibration", None),
            )
            if self.lowest_resolution_microct is not None and microct_volume.spacing[0] != self.lowest_resolution_microct[0]:
                print("Resampling microCT volume from {} to {} spacing.".format(microct_volume.spacing, self.lowest_resolution_microct))
                microct_volume.data = microct_volume.resample_data(
                    new_size=None, new_spacing=self.lowest_resolution_microct, padding_value=0, adapt_landmarks=False
                )

        lsfm_volumes = {}
        if not skip_lsfm:
            block_id = self.lymph_node_blocks[index]["lymph_node_block_id"]
            channel_registration = self.lsfm_channel_registration
            if isinstance(channel_registration, dict):
                channel_registration = channel_registration.get(block_id, "autofluo")
            for img in images_dict["lsfm"]:
                lymph_node_id = img["lymph_node_id"]
                if lymph_node_id in lsfm_volumes:
                    raise ValueError(
                        "Lymph node {} of block {} has more than one LSFM volume in the database.".format(
                            lymph_node_id, self.lymph_node_blocks[index]["lymph_node_block_id"]
                        )
                    )
                # A volume holding several lymph nodes gives one LSFMVolume per lymph node, each
                # restricted to its own region of the volume.
                lsfm_volumes[lymph_node_id] = LSFMVolume(
                    path=img["path"],
                    channel_registration=channel_registration,
                    lymph_node_id=lymph_node_id,
                    lymph_node_bbox_um=img.get("lymph_node_bounding_box_um", None),
                    debug=self.debug,
                    result_folder=result_folder,
                )
                # Only the default may fall back to another channel: a channel asked for and not
                # found, e.g. a typo, would otherwise register on a stain nobody chose.
                if channel_registration != "autofluo" and not lsfm_volumes[lymph_node_id].channel_registration_found:
                    raise ValueError(
                        "LSFM channel {!r} asked for block {} not found in {}. Available channels: {}.".format(
                            channel_registration, block_id, img["path"], lsfm_volumes[lymph_node_id].get_channel_names()
                        )
                    )

        patient_id = self.lymph_node_blocks[index]["patient_id"]
        patient_meta = self.database.tables["patients"].search(self.database.query.patient_id == patient_id)
        if len(patient_meta) == 1:
            patient_meta = patient_meta[0]
        elif len(patient_meta) > 1:
            raise ValueError(f"Multiple patients with the same ID {patient_id} found in the database.")
        else:
            patient_meta = dict()
        meta_data = {"patient": patient_meta, "lymph_node": self.lymph_node_blocks[index]}
        return Sample(
            microct_volume=microct_volume,
            he_slide=he_slide,
            lsfm_volumes=lsfm_volumes,
            sample_name=self.lymph_node_blocks[index]["lymph_node_block_id"],
            patient_name=patient_id,
            result_folder=result_folder,
            meta_data=meta_data,
            landmark_files={
                "he": images_dict["he"].get("landmark_files", {}) if not skip_he else {},
                "microct": images_dict[microct_key].get("landmark_files", {}) if not skip_microct else {},
            },
        )
