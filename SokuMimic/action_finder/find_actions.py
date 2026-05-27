"""
Development tool script for finding all valid action IDs.
Using the .xml files exported by PinkySmile's FDE, parse through all of them and find ALL valid action IDs.
Except we still miss object action IDs of the object-spawning System cards. woe.
"""

import os
import xml.etree.ElementTree as ET
from SokuMimic.config_manager import PARENT_DIR

directory = str(PARENT_DIR / "CHAR_XML")
action_ids = set()

for filename in os.listdir(directory):
    if filename.endswith(".xml"):
        filepath = os.path.join(directory, filename)
        try:
            # IDs can be under <move> or <clone>
            tree = ET.parse(filepath)
            root = tree.getroot()

            # Extract ids from <move>
            for move in root.findall('.//move'):
                move_id = move.attrib.get("id")
                if move_id is not None:
                    action_ids.add(move_id)

            # Extract ids from <clone>
            for clone in root.findall('.//clone'):
                clone_id = clone.attrib.get("id")
                if clone_id is not None:
                    action_ids.add(clone_id)

        except ET.ParseError as e:
            print(f"Error parsing {filename}: {e}")

# Print it out sorted
sorted_ids = sorted(action_ids, key=int)
sorted_ids = [int(id) for id in sorted_ids]
print("Unique move IDs:")
print(sorted_ids)
