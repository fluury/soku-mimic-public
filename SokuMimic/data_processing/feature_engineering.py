"""
Collection of feature engineering functions used during Dataset creation and inference.
Processes game frames.
"""

from collections import Counter
import torch

from SokuMimic.logger import get_logger, set_logger, PURPLE
logger = get_logger()
if logger is None:
    set_logger("MISC", PURPLE)
    logger = get_logger()

from SokuMimic.config_manager import get_config
from SokuMimic.game.Action import BLOCKING_ACTION_IDS, KNOCKDOWN_ACTION_IDS, HITSTUN_ACTION_IDS, \
    REMAPPED_ACTION_IDS, REMAPPED_OBJECT_ACTION_IDS
from SokuMimic.game.Card import REMAPPED_CARD_IDS
from SokuMimic.data_processing.tagging import tag_game_frame
from itertools import groupby
import numpy as np


def parse_char_header(file):
    result = {
        "char_id": int.from_bytes(file.read(4), "little"),
        "deck_size": int.from_bytes(file.read(4), "little"),
        "deck": []
    }
    while len(result["deck"]) != result["deck_size"]:
        card = int.from_bytes(file.read(2), "little")
        result["deck"].append(card)
    return result

def make_header(file):
    header = {
        "left": parse_char_header(file),
        "right": parse_char_header(file)
    }
    return header


def game_frame_feature_engineer(game_frame_mapped, target_side='left', prev_frame_info=None, button_inputs=None):
    """
    Function to feature engineer the base dictionary received from recv_frame.
    Separates categorical and continuous data for easy processing later on.

    prev_frame (if there is a prev frame) is a dictionary that contains "counter" information to keep track of
    how long it's been since a certain last state (used to inform model more accurately + oversampling stuff)

    Returns -1 if we come across malformed categorical data, indicating that the replay/statefile is corrupt.
    """
    # --- PREAMBLE ----------------------------------------------------------------------------------------------------
    left_state = game_frame_mapped["left"]
    left_objs  = game_frame_mapped["left_objs"]
    right_state = game_frame_mapped["right"]
    right_objs  = game_frame_mapped["right_objs"]
    weather = game_frame_mapped["weather"]

    left_inputs  = button_inputs["left_inputs"]  if button_inputs is not None else None
    right_inputs = button_inputs["right_inputs"] if button_inputs is not None else None

    if target_side == 'left':
        state_dicts = [(left_state, left_objs), (right_state, right_objs)]
        target_statedict = left_state
        opponent_statedict = right_state
        target_inputs = left_inputs
        side = "left"
        opponent_side = "right"
    else:
        state_dicts = [(right_state, right_objs), (left_state, left_objs)]
        target_statedict = right_state
        opponent_statedict = left_state
        target_inputs = right_inputs
        side = "right"
        opponent_side = "left"

    numerical_features = []
    boolean_features = []
    action_features = []  # ActionID and ActionBlockID
    card_features = []
    proj_blob_action_features = []
    weather_features = [] # Displayed, Active

    remapped_card_ids   = REMAPPED_CARD_IDS
    remapped_action_ids = REMAPPED_ACTION_IDS
    blocking_ids        = BLOCKING_ACTION_IDS
    knockdown_ids       = KNOCKDOWN_ACTION_IDS
    hitstun_ids         = HITSTUN_ACTION_IDS

    info_dict_left = None
    info_dict_right = None

    # --- PROCESS STATE TUPLE -----------------------------------------------------------------------------------------
    for state_tuple in state_dicts:
        dict = state_tuple[0]
        proj_list = state_tuple[1]

        blob_list = blobify_objects(proj_list)
        if blob_list == -1:
            return -1

        # Numerical Data is dumped straight into this list. Will be scaled later on.
        cardGauge = dict["cardGauge"]
        if weather["active"] == 11:
            # In case Mountain Vapor is active, set cardGauge to -1 to prevent weird behavior from StandardScaler
            cardGauge = -1
        numerical_features.extend([dict["opponentRelativePos.x"], dict["opponentRelativePos.y"],
                                   dict["distToLeftCorner"], dict["distToRightCorner"], dict["distToGround"],
                                   dict["animationCounter"], dict["animationSubFrame"], dict["frameCount"],
                                   dict["spirit"], dict["untech"], dict["airDashCount"], cardGauge,
                                   dict["comboDamage"], dict["comboLimit"], dict["hp"],
                                   dict["healingCharm"], dict["score"], dict["fanLevel"],
                                   dict["objectCount"]])

        # Append numerical proj_blob data
        for blob in blob_list:
            numerical_features.extend(blob["numerical_features"])

        # Cards
        # list(bytes) converts the bytes into integers automatically
        card_numbers = list(dict["hand"])
        try:
            mapped_cards = [remapped_card_ids[num] for num in card_numbers]
        except KeyError:
            logger.error("ERROR: INVALID CARD ID: "+str(card_numbers))
            return -1
        card_features.extend(mapped_cards)

        # Skills
        skills = dict["skills"]
        num_skill_levels = []
        skill_statuses  = []
        for lvl in skills: # List of the 15 skill statuses (1 = active, 0 otherwise. Just a check for 255)
            if lvl == 255: # Not learned = 255
                num_skill_levels.append(-1)
                skill_statuses.append(0)
            else:
                num_skill_levels.append(lvl)
                skill_statuses.append(1)
        numerical_features.extend(num_skill_levels)

        # Action & action-block data
        action_id = int(dict["action"])
        is_blocking     = 1 if action_id in blocking_ids   else 0
        is_knocked_down = 1 if action_id in knockdown_ids  else 0
        is_in_hitstun   = 1 if action_id in hitstun_ids    else 0

        # Set counter values from prev_frame_info if available
        if prev_frame_info is not None:
            counters = prev_frame_info["counter_features"][side]
            frames_since_blocking     = 0 if is_blocking     else (counters["frames_since_blocking"] + 1)
            frames_since_knocked_down = 0 if is_knocked_down else (counters["frames_since_knocked_down"] + 1)
            frames_since_hitstun      = 0 if is_in_hitstun   else (counters["frames_since_hitstun"] + 1)
        else:
            frames_since_blocking = frames_since_knocked_down = frames_since_hitstun = 600

        info_dict = {
            "frames_since_blocking": frames_since_blocking,
            "frames_since_hitstun": frames_since_hitstun,
            "frames_since_knocked_down": frames_since_knocked_down
        }
        if side == "left":
            info_dict_left = info_dict
        else:
            info_dict_right = info_dict

        # Boolean Data also gets its own list. Does not get scaled.
        boolean_features.extend([int(dict["airBorne"]), int(dict["direction"] == 1), int(dict["direction"] == -1),
                                 is_blocking, is_knocked_down, is_in_hitstun])
        # Add skill statuses to boolean features
        boolean_features.extend(skill_statuses)

        # Append boolean proj_blob data
        for blob in blob_list:
            boolean_features.extend(blob["boolean_features"])

        # Categorical Data is handled individually due to the need for embeddings.
        try:
            action_features.extend([remapped_action_ids[dict["action"]], dict["actionBlockId"]])
        except KeyError:
            logger.error("ERROR: INVALID ACTION ID FOUND: "+str(dict["action"]))
            return -1

        # Blob action features
        for blob in blob_list:
            proj_blob_action_features.append(blob["action_feature"])

        if side == "left":
            side = "right"
        else:
            side = "left"

    frame_info_dict = {
        "left": info_dict_left,
        "right": info_dict_right
    }

    # Weather
    numerical_features.append(weather["timer"])
    weather_is_active = int(weather["displayed"] == weather["active"])
    boolean_features.append(weather_is_active) # Flag if weather is active (displayed and active match)
    weather_features.extend([weather["displayed"], weather["active"]])

    # Model Inputs
    # Since the model has trouble "remembering" what buttons its already holding down, note them down as bool flags
    # And just glue them at the end of the boolean_features list
    if target_inputs is not None:
        boolean_features.extend([int(val) for val in list(target_inputs.values())])
    else:
        # print("NO BUTTON INPUTS PROVIDED: PRETENDING NONE WERE PRESSED...")
        boolean_features.extend([0,0,0,0,0,0,0,0,0,0])

    # Tag the game frame
    tags = tag_game_frame(target_statedict=target_statedict,
                          opponent_statedict=opponent_statedict,
                          target_counter_info=frame_info_dict[target_side],
                          opponent_counter_info=frame_info_dict[opponent_side])

    # Lists of direct values
    return {"numerical_features": torch.from_numpy(np.array(numerical_features, dtype=np.float32)),
            "boolean_features": torch.from_numpy(np.array(boolean_features, dtype=np.float32)),
            "action_features": torch.from_numpy(np.array(action_features, dtype=np.int64)),
            "proj_blob_action_features": torch.from_numpy(np.array(proj_blob_action_features, dtype=np.int64)),
            "card_features": torch.from_numpy(np.array(card_features, dtype=np.int64)),
            "weather_features": torch.from_numpy(np.array(weather_features, dtype=np.int64)),
            "counter_features": frame_info_dict,
            "tags": tags}


def blobify_objects(proj_list):
    """
    Takes object list and tries to "summarize" objects of the same Soku Action ID into a "blob"
    Each player has N "blob" slots. E.g. if we have 3 bullets scattered around a similar place and they are all
    of the same type, they are summarized using their min/max x/y positions and communicated as one, single "blob"
    of objects. Every blob has:
    - An X1,X2,Y1,Y2 (Drawing a rectangle of activity, min/max X,Y values respectuvely)
    - A direction (Boolean flag, simply take the most common direction within the group)
    - A Soku ActionID (Categorical data, handled separately via. embeddings)
    """
    config = get_config()
    BLOB_AMOUNT = config["OBJECT_SETTINGS"]["BLOB_AMOUNT"]
    BLOB_PAD_VALUE = config["OBJECT_SETTINGS"]["BLOB_PAD_VALUE"]

    # Sort proj_list by action for incoming blobification
    sorted_proj_list = sorted(proj_list, key=lambda x: x["action"])
    action_groups = {}
    for action_value, group_items in groupby(sorted_proj_list, key=lambda x: x["action"]):
        action_groups[action_value] = list(group_items)

    # Pre-create a list of placeholders.
    placeholder = {
        "numerical_features": [BLOB_PAD_VALUE] * 8,
        "boolean_features": [-1, -1, 0],
        "action_feature": REMAPPED_OBJECT_ACTION_IDS[9999]
    }
    blob_list = [placeholder.copy() for _ in range(BLOB_AMOUNT)]

    blob_id = 0
    for action_value, items in action_groups.items():
        # Get most common direction
        directions = [d["direction"] for d in items]
        direction_counts = Counter(directions)
        most_common_dir = direction_counts.most_common(1)[0][0]

        # Min/Max of pos
        owner_rel_x = [d["ownerRelPos.x"] for d in items]
        owner_rel_y = [d["ownerRelPos.y"] for d in items]
        opp_rel_x = [d["ownerOppRelPos.x"] for d in items]
        opp_rel_y = [d["ownerOppRelPos.y"] for d in items]

        try:
            blob_list[blob_id] = {
                "numerical_features": [min(owner_rel_x), min(owner_rel_y), max(owner_rel_x), max(owner_rel_y), min(opp_rel_x), min(opp_rel_y), max(opp_rel_x), max(opp_rel_y)],
                "boolean_features": [int(most_common_dir == 1), int(most_common_dir == -1), 1], # Right, Left, Is_valid
                "action_feature": REMAPPED_OBJECT_ACTION_IDS[action_value]
            }
        except KeyError:
            logger.error("ERROR: INVALID OBJECT ACTION ID: "+str(action_value))
            return -1

        blob_id += 1
        if blob_id >= BLOB_AMOUNT:
            break

    return blob_list


def player_inputs_to_numerical(player_inputs, target_side='left'):
    """
    Convert mapped player_inputs into numerical representation.
    Only takes target side inputs, as these make up our labels.
    """
    # Only interested in the inputs of the target side!
    playerinput_dict = player_inputs[target_side + "_inputs"]

    # Convert Playerinputs to numerical representation
    # IMPORTANT: As these will act as target labels, their numerical representation needs to land
    # between 0 or 1! The default Behavior of H/V ranging from -1 to 1 causes BCELoss to explode.
    # Proposed fix: modified input dict where left/right/up/down are individual fields
    # instead of H/V being a single one.

    playerinput_list = list(playerinput_dict.values())
    playerinput_list = [int(x) for x in playerinput_list]

    return playerinput_list