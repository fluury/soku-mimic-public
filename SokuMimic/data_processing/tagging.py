"""
Collection of tagging functions. Used to categorize samples into specific situations, and also to determine what head
during inference/training deals with the sequence.

Practical tests have shown that tagging a sequence by simply using the last frame's tags works best.
"""

from SokuMimic.data_processing.Tags import Tags
from SokuMimic.game.Action import BLOCKING_ACTION_IDS, KNOCKDOWN_ACTION_IDS, HITSTUN_ACTION_IDS
from collections import Counter
from SokuMimic.config_manager import get_config


def count_all_tags(data):
    all_tags = [tag.name for entry in data for tag in entry["tags"]]
    tag_counts = Counter(all_tags)
    tag_counts_dict = dict(tag_counts)
    print("Absolute tag counts:", tag_counts_dict)


def sample_weight_based_on_tags(sample_tags):
    """
    Gets a list of tags and calculates the weight for the sample based on them.
    E.g. the tag for "ENEMY HIT" may receive a higher weight to penalize mistakes during combos more.
    """
    config = get_config()
    tag_weights = config["DATA_SETTINGS"]["TAG_LOSS_ADD_WEIGHTS"]
    defined_tags = [tag for tag, weight_value in tag_weights.items()]
    weight = 1
    for tag in sample_tags:
        if tag.name in defined_tags:
            weight += tag_weights[tag.name]
    return weight


def tag_sequence(sequence):
    """
    input = [SEQ_LEN,DICT]
    Inspects the given gameplay sequence and returns a list of applicable tags for range, meta-game state etc.
    Also fills to max with padding.
    """
    config = get_config()
    # Flatten
    all_tags = [tag.name for entry in sequence for tag in entry["tags"]]
    # Count
    tag_counts = Counter(all_tags)
    # Get top tags
    top_tags = tag_counts.most_common(config["DATA_SETTINGS"]["TAGGING_SEQUENCE_TAG_AMOUNT"])

    TAG_THRESHOLD = config["DATA_SETTINGS"]["TAGGING_SEQUENCE_TAG_THRESHOLD"]
    # Filter out tags below the threshold
    filtered_top = [(tag_name, count) for tag_name, count in top_tags if count >= TAG_THRESHOLD]

    # Convert the top tag names back to their corresponding Enum members
    top_enums = [Tags[tag_name] for tag_name, _ in filtered_top]

    return top_enums

def tag_sequence_most_recent(sequence):
    """
    Simply tags the sequence with the tags of the most recent frame.
    Also fills to max padding.
    """
    # Get most recent frame
    freshest_frame = sequence[-1]
    freshest_tags = freshest_frame["tags"]

    # Copy list
    sequence_tags = freshest_tags[:]

    return sequence_tags


def hindsight_tags_apply_to_past(game_frames, TAG_RANGE, index, tag):
    for i in range(max(0, index - TAG_RANGE), index):
        game_frames[i]["tags"].append(tag)


def hindsight_tags(game_frames):
    """
    Function that iterates over the entire replay and whenever an interesting event happens, gives the N tags before
    the event the corresponding tag. Lets us mark states that "lead up" to meaningful hits.
    """
    config = get_config()
    TAG_RANGE = config["DATA_SETTINGS"]["TAGGING_LEAD_TO_RANGE"]
    prev_tags = -1
    for index, frame in enumerate(game_frames):
        if prev_tags != -1:
            # Hit Events
            if Tags.HIT_ATTACKER_CLOSE in frame["tags"] and Tags.HIT_ATTACKER_CLOSE not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_HIT_ATTACKER_CLOSE)
            if Tags.HIT_ATTACKER_FAR in frame["tags"] and Tags.HIT_ATTACKER_FAR not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_HIT_ATTACKER_FAR)
            if Tags.HIT_DEFENDER in frame["tags"] and Tags.HIT_DEFENDER not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_HIT_DEFENDER)

            # Block Events
            if Tags.PRESSURE_ATTACKER_CLOSE in frame["tags"] and Tags.PRESSURE_ATTACKER_CLOSE not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_PRESSURE_ATTACKER_CLOSE)
            if Tags.PRESSURE_ATTACKER_FAR in frame["tags"] and Tags.PRESSURE_ATTACKER_FAR not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_PRESSURE_ATTACKER_FAR)
            if Tags.PRESSURE_DEFENDER in frame["tags"] and Tags.PRESSURE_DEFENDER not in prev_tags:
                hindsight_tags_apply_to_past(game_frames=game_frames, TAG_RANGE=TAG_RANGE, index=index, tag=Tags.LEADS_TO_PRESSURE_DEFENDER)

        prev_tags = frame["tags"]
    return game_frames



def tag_game_frame(target_statedict, opponent_statedict, target_counter_info=None, opponent_counter_info=None):
    """
    Function that returns tags for frames for reference later.
    This function also kind of arbitrarily decides what counts as close, mid and far range.
    Adjust with care, as this has massive repurcussions in model performance.
    """
    tags = []

    # --- Horizontal Positioning Tag ----------------------------------------------------------------------------------
    if abs(target_statedict["opponentRelativePos.x"]) <= 150:
        tags.append(Tags.H_VERY_CLOSE_RANGE)
    elif abs(target_statedict["opponentRelativePos.x"]) <= 300:
        tags.append(Tags.H_CLOSE_RANGE)
    elif abs(target_statedict["opponentRelativePos.x"]) <= 500:
        tags.append(Tags.H_MID_RANGE)
    elif abs(target_statedict["opponentRelativePos.x"]) <= 750:
        tags.append(Tags.H_LONG_RANGE)
    else:
        tags.append(Tags.H_VERY_LONG_RANGE)

    # --- Vertical Positioning Tag ------------------------------------------------------------------------------------
    if abs(target_statedict["opponentRelativePos.y"]) <= 150:
        tags.append(Tags.V_CLOSE_RANGE)
    elif abs(target_statedict["opponentRelativePos.y"]) <= 300:
        tags.append(Tags.V_MID_RANGE)
    else:
        tags.append(Tags.V_LONG_RANGE)

    # --- Screen Position Tag -----------------------------------------------------------------------------------------
    if abs(target_statedict["distToLeftCorner"]) <= 200 or abs(target_statedict["distToRightCorner"]) <= 200:
        tags.append(Tags.CORNERED_PLAYER)
    elif abs(target_statedict["distToLeftCorner"]) <= 400 or abs(target_statedict["distToRightCorner"]) <= 400:
        tags.append(Tags.CLOSE_CORNER_PLAYER)
    else:
        tags.append(Tags.MIDSCREEN_PLAYER)

    if abs(opponent_statedict["distToLeftCorner"]) <= 200 or abs(opponent_statedict["distToRightCorner"]) <= 200:
        tags.append(Tags.CORNERED_OPPONENT)
    elif abs(opponent_statedict["distToLeftCorner"]) <= 400 or abs(opponent_statedict["distToRightCorner"]) <= 400:
        tags.append(Tags.CLOSE_CORNER_OPPONENT)
    else:
        tags.append(Tags.MIDSCREEN_OPPONENT)

    # --- Game "Meta" State Tag ---------------------------------------------------------------------------------------
    target_action_id = int(target_statedict["action"])
    target_is_blocking = int(target_action_id in BLOCKING_ACTION_IDS)
    target_is_knocked_down = int(target_action_id in KNOCKDOWN_ACTION_IDS)
    target_is_in_hitstun = int(target_action_id in HITSTUN_ACTION_IDS)
    opponent_action_id = int(opponent_statedict["action"])
    opponent_is_blocking = int(opponent_action_id in BLOCKING_ACTION_IDS)
    opponent_is_knocked_down = int(opponent_action_id in KNOCKDOWN_ACTION_IDS)
    opponent_is_in_hitstun = int(opponent_action_id in HITSTUN_ACTION_IDS)

    if (target_counter_info is not None) and (opponent_counter_info is not None):
        # If counter info is available, apply carryover tagging to prevent necessary heads from turning off too
        # Quickly (e.g. pressure head turning off because of like a single frame gap in a blockstring...)
        config = get_config()
        if config["DATA_SETTINGS"]["TAG_CARRYOVER_ACTIVE"]:
            opponent_is_in_hitstun = opponent_is_in_hitstun or (opponent_counter_info["frames_since_hitstun"] < config["DATA_SETTINGS"]["TAG_CARRYOVER_TIMES"]["HIT_ATTACKER_CLOSE"])
            opponent_is_blocking = opponent_is_blocking or (opponent_counter_info["frames_since_blocking"] < config["DATA_SETTINGS"]["TAG_CARRYOVER_TIMES"]["PRESSURE_ATTACKER_CLOSE"])
            opponent_is_knocked_down = opponent_is_knocked_down or (opponent_counter_info["frames_since_knocked_down"] < config["DATA_SETTINGS"]["TAG_CARRYOVER_TIMES"]["OKI_ATTACKER"])

            target_is_knocked_down = target_is_knocked_down or (target_counter_info["frames_since_knocked_down"] < config["DATA_SETTINGS"]["TAG_CARRYOVER_TIMES"]["OKI_DEFENDER"])
            target_is_blocking = target_is_blocking or (target_counter_info["frames_since_blocking"] < config["DATA_SETTINGS"]["TAG_CARRYOVER_TIMES"]["PRESSURE_DEFENDER"])

    is_neutral = True
    if opponent_is_in_hitstun:
        if (Tags.H_CLOSE_RANGE in tags) or (Tags.H_VERY_CLOSE_RANGE in tags):
            tags.append(Tags.HIT_ATTACKER_CLOSE)
        else:
            tags.append(Tags.HIT_ATTACKER_FAR)
        is_neutral = False
    if target_is_in_hitstun:
        tags.append(Tags.HIT_DEFENDER)
        is_neutral = False
    if opponent_is_blocking:
        if (Tags.H_CLOSE_RANGE in tags) or (Tags.H_VERY_CLOSE_RANGE in tags):
            tags.append(Tags.PRESSURE_ATTACKER_CLOSE)
        else:
            tags.append(Tags.PRESSURE_ATTACKER_FAR)
        is_neutral = False
    if target_is_blocking:
        tags.append(Tags.PRESSURE_DEFENDER)
        is_neutral = False
    if opponent_is_knocked_down:
        tags.append(Tags.OKI_ATTACKER)
        is_neutral = False
    if target_is_knocked_down:
        tags.append(Tags.OKI_DEFENDER)
        is_neutral = False

    if is_neutral:
        if (Tags.H_CLOSE_RANGE in tags) or (Tags.H_VERY_CLOSE_RANGE in tags):
            tags.append(Tags.NEUTRAL_CLOSE)
        else:
            tags.append(Tags.NEUTRAL_FAR)

    return tags
