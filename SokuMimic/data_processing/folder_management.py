"""
Collection of folder management utility functions.
"""

from SokuMimic.config_manager import get_config
import os
import uuid
import json


def create_unique_folder(base_path):
    unique_id = str(uuid.uuid4())
    folder_path = os.path.join(base_path, unique_id)
    os.makedirs(folder_path, exist_ok=True)
    return unique_id, folder_path

def metadata_map(max_replays, data_seq_len, label_smoothing_size, label_smoothing_sigma, data_seq_split_steps_list, target_chars_list, target_opponent_chars_list):
    return {
        "REPLAY_AMOUNT": max_replays,
        "DATA_SEQUENCE_LENGTH": data_seq_len,
        "LABEL_SMOOTHING_SIZE": label_smoothing_size,
        "LABEL_SMOOTHING_SIGMA": label_smoothing_sigma,
        "DATA_SEQUENCE_SPLIT_STEPS_DYNAMIC": data_seq_split_steps_list,
        "TARGET_CHARACTERS": target_chars_list,
        "TARGET_OPPONENT_CHARACTERS": target_opponent_chars_list
    }

def update_metadata(METADATA_FILE, folder_id, replay_amount):
    metadata = {}
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r') as f:
            metadata = json.load(f)

    config = get_config()
    metadata[folder_id] = metadata_map(max_replays=replay_amount,
                                       data_seq_len=config["DATA_SETTINGS"]["DATA_SEQUENCE_LENGTH"],
                                       label_smoothing_size=config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIZE"],
                                       label_smoothing_sigma=config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIGMA"],
                                       data_seq_split_steps_list=config["DATA_SETTINGS"]["DATA_SEQUENCE_SPLIT_STEPS_DYNAMIC"],
                                       target_chars_list=config["DATA_SETTINGS"]["TARGET_CHARACTERS"],
                                       target_opponent_chars_list=config["DATA_SETTINGS"]["TARGET_OPPONENT_CHARACTERS"])

    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=4)

def find_matching_folder(metadata, desired_settings):
    for folder_id, settings in metadata.items():
        # Check if all desired settings match the current entry's settings
        match = True
        for key, value in desired_settings.items():
            if key not in settings or settings[key] != value:
                match = False
                break
        if match:
            return folder_id
    return None
