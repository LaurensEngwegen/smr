import os
import sys
import json
import shutil

# Paths
alltest_folder = "unimals_100/test"
testdest_folder = "unimals_100/test70"
valdest_folder = "unimals_100/val30"

# Robot names of the test/val split, so the split is the same on every machine
split_file = "configs/test_val_split.json"

if not os.path.exists(split_file):
    print(f"{split_file} not found, nothing was changed.")
    sys.exit(0)
with open(split_file) as f:
    split = json.load(f)

# All test robots
items = [x.split(".")[0] for x in os.listdir(os.path.join(alltest_folder, "metadata"))]

# Check the split before removing anything from the destination folders
missing = set(split["test70"] + split["val30"]) - set(items)
assert not missing, f"Robots in {split_file} missing from {alltest_folder}: {sorted(missing)}"
assert not set(split["test70"]) & set(split["val30"]), f"Test and val robots overlap in {split_file}"

for dest_folder, robots in [(testdest_folder, split["test70"]), (valdest_folder, split["val30"])]:
    for suffix, ext in [("metadata", ".json"), ("xml", ".xml")]:
        # Create destination folder and remove possibly present content
        folder = os.path.join(dest_folder, suffix)
        os.makedirs(folder, exist_ok=True)
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        for robot in robots:
            shutil.copy(os.path.join(alltest_folder, suffix, robot+ext), os.path.join(folder, robot+ext))
