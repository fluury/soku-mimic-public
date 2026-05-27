"""
Collection of functions to determine "meta-stats" of a dataset.
Statistics such as Matchup spread, used characters, used decks.
"""

import json

from SokuMimic.logger import get_logger, set_logger, PURPLE
logger = get_logger()
if logger is None:
    set_logger("MISC", PURPLE)
    logger = get_logger()

from SokuMimic.config_manager import get_config, MODELDATA_DIR
from pathlib import Path
from SokuMimic.replay_processing.find_names import extract_players
from SokuMimic.data_processing.feature_engineering import make_header
from SokuMimic.game.Character import value_to_character
from collections import defaultdict, Counter
import pprint
import ast

def record_game(stats, player, character, opponent_character, deck):
    # Increment the number of games played by this player as this character.
    stats[player][character]["games"] += 1
    # Record the matchup: how many times this character faced opponent_character.
    stats[player][character]["matchups"][opponent_character] += 1
    # Record the deck usage. Convert deck list to tuple for immutability and hashability.
    deck_key = tuple(deck)
    stats[player][character]["decks"][deck_key] += 1

def collect_meta_stats(folder_path, stats):
    config = get_config()
    directory = Path(folder_path)

    target_names = config["DATA_SETTINGS"]["TARGET_NAMES"]

    # --- NAME CONTAINERS ---------------------------------------------------------------------------------------------
    left_players = []
    right_players = []
    unique_left = set()
    unique_right = set()
    unique_all = set()

    # --- START PROCESSING --------------------------------------------------------------------------------------------
    for replay_file in directory.glob("*.state"):
        state_file = replay_file.with_suffix(".state")
        if state_file.exists():
            # --- FIND NAMES ------------------------------------------------------------------------------------------
            left_name, right_name = extract_players(str(replay_file))
            left_players.append(left_name)
            right_players.append(right_name)

            # --- FIND TARGET PLAYER SIDE -----------------------------------------------------------------------------
            if right_name in target_names:
                target_player_side = "right"
                opponent_player_side = "left"
            elif left_name in target_names:
                target_player_side = "left"
                opponent_player_side = "right"
            else:
                logger.warning(f"Couldn't find {left_name} or {right_name} to be in target_names, skipping...")
                continue

            # --- GET HEADER ------------------------------------------------------------------------------------------
            with open(state_file, 'rb') as file:
                header = make_header(file)

            # --- RECORD GAME -----------------------------------------------------------------------------------------
            record_game(stats=stats,
                        player=target_names[0],
                        character=value_to_character[header[target_player_side]["char_id"]],
                        opponent_character=value_to_character[header[opponent_player_side]["char_id"]],
                        deck=header[target_player_side]["deck"])
        else:
            logger.warning(f"No matching state file for: {replay_file}, skipping...")


def convert_decks(stats):
    # Convert decks so I can save this stuff as JSON
    converted = {}
    for player, char_data in stats.items():
        converted[player] = {}
        for character, data in char_data.items():
            converted[player][character] = {
                "games": data["games"],
                "matchups": dict(data["matchups"]),
                "decks": {str(deck): count for deck, count in data["decks"].items()}
            }
    return converted

def load_meta_stats(filename):
    with open(filename, "r") as f:
        stats_dict = json.load(f)

    # Reconstruct the nested dictionary structure with defaultdicts and Counters.
    stats = defaultdict(lambda: defaultdict(lambda: {"games": 0, "matchups": Counter(), "decks": Counter()}))

    for player, char_data in stats_dict.items():
        for character, data in char_data.items():
            stats[player][character]["games"] = data["games"]
            stats[player][character]["matchups"] = Counter(data["matchups"])

            # Convert deck keys from string back to tuple.
            stats[player][character]["decks"] = Counter({
                ast.literal_eval(deck_str): count
                for deck_str, count in data["decks"].items()
            })
    return stats

def get_matchup_counts(stats):
    # Initialize a Counter to hold aggregated matchup counts
    matchup_counts = Counter()

    # Iterate over each player's stats
    for player, char_data in stats.items():
        for character, data in char_data.items():
            # Each 'data["matchups"]' is a Counter with opponent characters as keys
            for opponent, count in data["matchups"].items():
                # Use a tuple (character, opponent) as the key and add the counts
                matchup_counts[(character, opponent)] += count

    return matchup_counts

def meta_stats(folder_path):
    # --- COLLECT STATS -----------------------------------------------------------------------------------------------
    stats = defaultdict(lambda: defaultdict(lambda: {
        "games": 0,
        "matchups": Counter(),
        "decks": Counter()
    }))
    collect_meta_stats(folder_path, stats)

    # --- PRINT -------------------------------------------------------------------------------------------------------
    pprint.pprint(dict(stats))

    # --- SAVE --------------------------------------------------------------------------------------------------------
    stats_serializable = convert_decks(stats)
    save_file = folder_path / "meta_stats.json"
    with open(save_file, "w") as f:
        json.dump(stats_serializable, f, indent=2)
    logger.info("Saved Replay Meta Stats: "+str(save_file))

    return save_file


if __name__ == "__main__":
    folder_path = MODELDATA_DIR / "data" / "Liusem" / "training_replays"
    save_file = meta_stats(folder_path)

    # --- LOAD --------------------------------------------------------------------------------------------------------
    stats = load_meta_stats(save_file)

    # --- MU COUNTS ---------------------------------------------------------------------------------------------------
    matchup_counts = get_matchup_counts(stats)