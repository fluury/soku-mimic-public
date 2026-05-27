"""
Collection of utility functions during Dataset creation.
"""

from SokuMimic.config_manager import get_config
import torch
import numpy as np

from SokuMimic.data_processing.Tags import EXPERT_TAGS_LIST, VALUE_TO_NAME
from SokuMimic.game.Character import value_to_character


def data_to_sequences(value_dicts_list, input_lists_list): # ----------------------------------------------------------
    config = get_config()
    DATA_SEQUENCE_LENGTH = config["DATA_SETTINGS"]["DATA_SEQUENCE_LENGTH"]
    DATA_SEQUENCE_DYNAMIC_STEPS = config["DATA_SETTINGS"]["DATA_SEQUENCE_SPLIT_STEPS_DYNAMIC"]
    FUTURE_LABEL_SEQ_LEN = config["MODEL_SETTINGS"]["PREDICTION_SEQUENCE_LENGTH"]

    data_sequences = []
    label_sequences = []
    i = 0
    while i <= (len(value_dicts_list) - FUTURE_LABEL_SEQ_LEN - DATA_SEQUENCE_LENGTH + 1):
        # Determine the step size based on the last frame's tags
        last_frame_tags = value_dicts_list[i + (DATA_SEQUENCE_LENGTH - 1)]["tags"]
        step = DATA_SEQUENCE_DYNAMIC_STEPS["DEFAULT"] # Default step in case no matching tag is found

        # Check for fitting tags in the order they are defined
        for tag, step_size in DATA_SEQUENCE_DYNAMIC_STEPS.items():
            if tag in last_frame_tags:
                step = step_size
                break

        # Extract a slice from the value dict list. This is the base data sequence.
        data_sequences.append(value_dicts_list[i:i + DATA_SEQUENCE_LENGTH])

        # Get a slice of future labels
        slice_start = (i + DATA_SEQUENCE_LENGTH - 1)
        slice_end = (slice_start + FUTURE_LABEL_SEQ_LEN)
        label_sequences.append(input_lists_list[slice_start:slice_end])

        # Increment by the determined step size
        i += step

    # Final Result is a List of Lists which contain a sequence of dictionaries describing the game state
    # and a List of Lists which contain a sequence of lists which contain the inputs pressed
    return data_sequences, label_sequences

def tensorfy_samples(data_pairs, has_label=True, has_weight=True, metadata=None):
    tensor_dicts = []
    for data_pair in data_pairs:
        tag_values = [tag.value for tag in data_pair["tags"]]
        if metadata is not None:
            # Determine Metadata
            metadata_dict = {
                "character": value_to_character[data_pair["characters"][0]],
                "opponent_character": value_to_character[data_pair["characters"][1]],
            }

            # Use many-hot encoding for each of the expert tags. Allows for easier filtering later.
            for expert_tag in EXPERT_TAGS_LIST:
                metadata_dict[VALUE_TO_NAME[expert_tag]] = expert_tag in tag_values

            # Metadata with index N corresponds to LMDB entry of index N.
            metadata.append(metadata_dict)

        # Stack already-tensor features directly
        numerical_features = torch.stack([item["numerical_features"] for item in data_pair["feature_seq"]])
        boolean_features = torch.stack([item["boolean_features"] for item in data_pair["feature_seq"]])
        action_features = torch.stack([item["action_features"] for item in data_pair["feature_seq"]])
        proj_blob_action_features = torch.stack([item["proj_blob_action_features"] for item in data_pair["feature_seq"]])
        card_features = torch.stack([item["card_features"] for item in data_pair["feature_seq"]])
        weather_features = torch.stack([item["weather_features"] for item in data_pair["feature_seq"]])

        # Convert the remaining non-tensor items as before
        item_dict = {
            "numerical_features": numerical_features,
            "boolean_features": boolean_features,
            "action_features": action_features,
            "proj_blob_action_features": proj_blob_action_features,
            "card_features": card_features,
            "weather_features": weather_features,
            "tags": torch.from_numpy(np.array(tag_values, dtype=np.float32)),
            "weight": torch.from_numpy(np.array([[data_pair["weight"]]], dtype=np.float32)) if has_weight else None,
            "label_seq": torch.from_numpy(np.array(data_pair["label_seq"], dtype=np.float32)) if has_label else None,
            "characters": torch.from_numpy(np.array([data_pair["characters"]], dtype=np.int64)).expand(numerical_features.size(0), -1), # Expand to shape [seq_len, 2] early on...
            "opponent_character": torch.from_numpy(np.array(data_pair["characters"][1], dtype=np.float32))
        }
        tensor_dicts.append(item_dict)
    return tensor_dicts

def move_to_device(batch, device):
    return {key: tensor.to(device=device, non_blocking=True) for key, tensor in batch.items() if isinstance(tensor, torch.Tensor)}
