"""
Utility script to find all the names used within a dataset.
As Dataset creation requires defining a set of names you "target" and some players like to change their names constantly,
this allows for easy analysis.

Mind that the ReGex is not without flaws and some names featuring weird characters can't be properly found.
"""

import os
import re

from SokuMimic.logger import get_logger, set_logger, PURPLE
logger = get_logger()
if logger is None:
    set_logger("MISC", PURPLE)
    logger = get_logger()

from SokuMimic.config_manager import MODELDATA_DIR


def extract_players(filename):
    # Pattern for Format 1: e.g. 2023-06-05_15-56-43_SUN.(yuyuko)_091214.(remilia).rep
    # Format when downloading from delthas, sokureplays
    pattern1 = re.compile(
        r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_'
        r'([\w\[\]~\- ]+)[\.\(].+?_'
        r'([\w\[\]~\- ]+)[\.\(]',
        re.UNICODE
    )
    # Pattern for Format 2: e.g. 12h24m - SUN(yuyuko) vs 091214(remilia).rep
    # "Default" pattern from vanilla Soku
    pattern2 = re.compile(
        r'\d+h\d+m\s*-\s*'
        r'([\w\[\]~\- ]+)[\.\(].+?vs\s+'
        r'([\w\[\]~\- ]+)[\.\(]',
        re.UNICODE
    )
    # Pattern for Format 3: e.g. 24-11-15_17-26-29_Slen(suika)_fluury(chirno)_(2-0_Win).rep
    # Pattern with one of the Replay Organizer mods included in lots of more modern mod packs.
    pattern3 = re.compile(
        r'\d{2}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_'
        r'([\w\[\]~\- ]+)[\.\(].+?_'
        r'([\w\[\]~\- ]+)[\.\(]',
        re.UNICODE
    )

    for pattern in (pattern1, pattern2, pattern3):
        match = pattern.search(filename)
        if match:
            return match.group(1).strip(), match.group(2).strip()
    # If no patterns match, return None for both
    logger.warning("NO PATTERNS MATCH FOR REPLAY NAME: "+str(filename))
    return None, None


def main(folder_path):
    left_players = []
    right_players = []
    unique_left = set()
    unique_right = set()
    unique_all = set()

    for f in os.listdir(folder_path):
        if f.endswith('.rep') or f.endswith('.state'):
            left, right = extract_players(f)
            if left and right:
                left_players.append(left)
                right_players.append(right)
                logger.info(f"File: {f}\n  Left Player: {left}\n  Right Player: {right}\n")
            else:
                logger.warning(f"File: {f} did not match any known format.\n")

    # Extract for unique
    for name in left_players:
        unique_left.add(name)
        unique_all.add(name)
    for name in right_players:
        unique_right.add(name)
        unique_all.add(name)

    logger.info("All unique left players: "+str(unique_left))
    logger.info("All unique right players: "+str(unique_right))
    logger.info("All unique total: "+str(unique_all))


if __name__ == "__main__":
    # Change this to the path of your folder containing the replay files
    folder_path = MODELDATA_DIR / "data" / "Liusem" / "training_replays"
    main(folder_path)
