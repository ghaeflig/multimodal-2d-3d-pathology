import sys

sys.path.append("../../")


from tinydb import Query, TinyDB

from hist3d.helper.utils import add_project_root

# Which version a database takes: the first of the list a block has. Re-embedded data is all re-embedded; otherwise
# the second H&E scan (St2) when a block was scanned twice, else the archival one, with the unre-embedded micro-CT.
REEMBEDDED_VERSIONS = {"he": ["reembedded"], "microct": ["reembedded"]}
ARCHIVAL_VERSIONS = {"he": ["st2", "archival"], "microct": ["unreembedded"]}


class Database:
    def __init__(
        self,
        root_data_folder,
        file=add_project_root("database/3dhist_reembedded.json"),
        delete_existing=False,
        microct_version="without_cassette",
        reembedded=True,
        versions=None,
    ):
        """TinyBD database for 3Dhist data.

        Args:
            root_data_folder (str or dict): Path to the root data folder or dictionnary with one root path for each modality (he, microct, lsfm).
            file (str, optional): Path to the database file. Defaults to "<repo>/database/3dhist_reembedded.json".
            delete_existing (bool, optional): Erase the database if the database file was not empty. Defaults to False.
            microct_version (str, optional): Which microct data to take: "with_cassette" or "without_cassette". Defaults to "without_cassette".
            reembedded (bool, optional): Whether to use re-embedded data. Defaults to True.
            versions (dict, optional): Data versions to take, {"he": [...], "microct": [...]}, each the folder names
                of HE_VERSIONS / MICROCT_VERSIONS in order of preference: a block takes the first it has. Defaults to
                REEMBEDDED_VERSIONS when ``reembedded``, else ARCHIVAL_VERSIONS.
        """
        self.db = TinyDB(file, indent=4, separators=(",", ": "))  # , sort_keys=True)
        if delete_existing:
            self.db.drop_tables()
        # Tables for each data type
        self.tables = {}
        self.tables["patients"] = self.db.table("patients")
        self.tables["lymph_node_blocks"] = self.db.table("lymph_node_blocks")
        self.tables["lymph_nodes"] = self.db.table("lymph_nodes")
        self.tables["primary_tumors"] = self.db.table("primary_tumors")
        self.tables["distant_metastases"] = self.db.table("distant_metastases")
        self.tables["he_images"] = self.db.table("he_images")
        self.tables["microct_volumes"] = self.db.table("microct_volumes")
        self.tables["lsfm_volumes"] = self.db.table("lsfm_volumes")

        self.query = Query()

        self.root_data_folder = root_data_folder
        if isinstance(self.root_data_folder, str):
            self.root_data_folder = {"he": self.root_data_folder, "microct": self.root_data_folder, "lsfm": self.root_data_folder}

        self.microct_version = microct_version
        self.reembedded = reembedded
        self.versions = versions or (REEMBEDDED_VERSIONS if reembedded else ARCHIVAL_VERSIONS)

    def get_lymph_node_block_with_images(self, must_have_he=True, must_have_microct=True, must_have_lsfm=False):
        """Retrieve all lymph node blocks that have at least one associated image (microCT, H&E, or LSFM).

        Args:
            must_have_he (bool): Require H&E image. Defaults to True.
            must_have_microct (bool): Require microCT volume. Defaults to True.
            must_have_lsfm (bool): Require LSFM volume. Defaults to False.

        Returns:
            list: A list of lymph node block entries with required images.
        """
        lymph_node_blocks_with_images = []

        for lymph_node_block in self.tables["lymph_node_blocks"].all():
            lymph_node_block_id = lymph_node_block["lymph_node_block_id"]

            # Check if there are any associated images
            has_he = self.tables["he_images"].contains(self.query.lymph_node_block_id == lymph_node_block_id)
            has_microct = self.tables["microct_volumes"].contains(self.query.lymph_node_block_id == lymph_node_block_id)
            has_lsfm = self.tables["lsfm_volumes"].contains(self.query.lymph_node_block_id == lymph_node_block_id)

            # Build condition based on requirements
            conditions = []
            if must_have_he:
                conditions.append(has_he)
            if must_have_microct:
                conditions.append(has_microct)
            if must_have_lsfm:
                conditions.append(has_lsfm)

            # If no requirements specified, require at least one image type
            if not conditions:
                condition = has_he or has_microct or has_lsfm
            else:
                condition = all(conditions)

            if condition:
                lymph_node_blocks_with_images.append(lymph_node_block)

        return lymph_node_blocks_with_images

    def get_imaging_data_by_specific_key(self, key_id, key="lymph_node_block_id"):
        he_images = self.tables["he_images"].search(self.query[key] == key_id)
        microct_volumes_cassette = self.tables["microct_volumes"].search((self.query[key] == key_id) & (self.query.with_cassette == True))
        microct_volumes_wo_cassette = self.tables["microct_volumes"].search(
            (self.query[key] == key_id) & (self.query.with_cassette == False)
        )
        lsfm_volumes = self.tables["lsfm_volumes"].search(self.query[key] == key_id)
        return {
            "he": he_images,
            "microct_cassette": microct_volumes_cassette,
            "microct_wo_cassette": microct_volumes_wo_cassette,
            "lsfm": lsfm_volumes,
        }

    def get_lowest_resolution_mm_microct(self):
        """Get the lowest resolution microCT volume for a given lymph node id."""
        if self.microct_version in ["with_cassette", "without_cassette"]:
            microct_volumes = self.tables["microct_volumes"].search(self.query.with_cassette == (self.microct_version == "with_cassette"))
        else:
            microct_volumes = self.tables["microct_volumes"].all()

        if not microct_volumes:
            raise Exception("No microCT data found.")

        # Sort by resolution (assuming lower values mean higher resolution)
        microct_volumes.sort(key=lambda x: -x["resolution_um"][0] * x["resolution_um"][1] * x["resolution_um"][2])
        return [r * 1e-3 for r in microct_volumes[0]["resolution_um"]]  # Convert to mm
