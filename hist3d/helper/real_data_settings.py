"""Settings of the tests that run on real data, read from the "test" entry of settings.json at the repository root.

settings.json holds block identifiers and tokens and is not committed (see .gitignore): copy settings.example.json
to settings.json and fill in your own blocks. Without its "test" entry, the real-data tests are skipped.
"""

import json
import os

from hist3d.helper.utils import add_project_root

SETTINGS_FILE = "settings.json"
TEST_SETTINGS_KEY = "test"


def load_test_settings():
    """The "test" entry of settings.json, or an empty dict when the file or the entry does not exist."""
    path = add_project_root(SETTINGS_FILE)
    if not os.path.exists(path):
        return {}
    with open(path) as file:
        return json.load(file).get(TEST_SETTINGS_KEY, {})
