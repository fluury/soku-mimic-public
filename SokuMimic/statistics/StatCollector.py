"""
Main Stat Collection class.
Collects stats of a dataset and during inference, such as the amount of times a move is used, buttons pressed etc.
"""

from SokuMimic.data_processing.feature_engineering import game_frame_feature_engineer
from SokuMimic.game.Action import Action
from SokuMimic.config_manager import MODELDATA_DIR
from SokuMimic.statistics.utils import stat_dict, keys
from SokuMimic.statistics.process_stat_action import process_action, process_opponent_action
from SokuMimic.statistics.process_stat_buttons import process_button_inputs
from SokuMimic.statistics.process_stat_state import process_state, process_tags

MODELS_FOLDER = MODELDATA_DIR / "models"
DATA_FOLDER = MODELDATA_DIR / "data"

# --- STAT COLLECTOR --------------------------------------------------------------------------------------------------
class StatCollector:
    # Whenever a list is held, each value X at index Y corresponds to game number Y
    current_game_number = -1
    # Meta Statistics
    winner = []  # 1 = left side, 2 = right side
    scores = []  # tuple of (Number-Number) with left number left score, right number right score
    ticks_per_game = []  # List of ticks taken per game. Index 0 would be the ticks for game 1, etc.

    # Action Groups for identification of "fail" button presses
    action_group_melee = [Action._5A, Action.F5A, Action._6A, Action._2A, Action._3A, Action._66A, Action.J5A,
                          Action.J6A, Action.J2A, Action.J8A, Action.F2A, Action._5AA, Action._5AAA, Action._5AAAA,
                          Action._5AAAAA, Action._5AAA3A, Action.J5AA, Action._4A]
    action_group_light_bullet = [Action._5B, Action._6B, Action._2B, Action._3B, Action.J5B, Action.J6B, Action.J2B,
                                 Action._4B, Action._66B, Action.J4B]
    action_group_heavy_bullet = [Action._5C, Action._6C, Action._2C, Action._4C, Action.J5C, Action.J6C, Action.J2C,
                                 Action.J1C, Action._66C]
    action_group_movement = [Action.FLY, Action.NEUTRAL_HIGH_JUMP, Action.NEUTRAL_HIGH_JUMP_FROM_GROUND_DASH,
                             Action.FORWARD_HIGH_JUMP, Action.FORWARD_HIGH_JUMP_FROM_GROUND_DASH,
                             Action.BACKWARD_HIGH_JUMP, Action.FORWARD_DASH, Action.BACKDASH]

    action_group_blocking = [Action.RIGHTBLOCK_HIGH_SMALL_BLOCKSTUN, Action.RIGHTBLOCK_HIGH_MEDIUM_BLOCKSTUN,
                             Action.RIGHTBLOCK_HIGH_BIG_BLOCKSTUN, Action.RIGHTBLOCK_HIGH_HUGE_BLOCKSTUN,
                             Action.RIGHTBLOCK_LOW_SMALL_BLOCKSTUN, Action.RIGHTBLOCK_LOW_MEDIUM_BLOCKSTUN,
                             Action.RIGHTBLOCK_LOW_BIG_BLOCKSTUN, Action.RIGHTBLOCK_LOW_HUGE_BLOCKSTUN,
                             Action.AIR_GUARD,
                             Action.WRONGBLOCK_HIGH_SMALL_BLOCKSTUN, Action.WRONGBLOCK_HIGH_MEDIUM_BLOCKSTUN,
                             Action.WRONGBLOCK_HIGH_BIG_BLOCKSTUN, Action.WRONGBLOCK_HIGH_HUGE_BLOCKSTUN,
                             Action.WRONGBLOCK_LOW_SMALL_BLOCKSTUN, Action.WRONGBLOCK_LOW_MEDIUM_BLOCKSTUN,
                             Action.WRONGBLOCK_LOW_BIG_BLOCKSTUN, Action.WRONGBLOCK_LOW_HUGE_BLOCKSTUN]

    # Temporal helper variables to determine some other statistics (such as if a button was newly pressed etc.
    prev_game_frame = -1
    prev_game_frame_processed = None
    prev_button_inputs = -1

    # "Fail Inputs" are Inputs that don't lead into anything
    # E.g. "A" while D is held, or C while backdashing etc.
    # This isn't the most accurate thing in the world but for our intents and purposes, an input has "failed"
    # If after 2 frames (our "buffer") the corresponding button hasn't lead into the corresponding action.
    button_fail_buffer = 3
    button_A_fail_counter = 0
    button_B_fail_counter = 0
    button_C_fail_counter = 0
    button_D_fail_counter = 0

    stats = {
        "ALL": stat_dict(),
        "NEUTRAL": stat_dict(),
        "HIT_ATTACKER_CLOSE": stat_dict(),
        "PRESSURE_ATTACKER_CLOSE": stat_dict()
    }

    save_folder = None
    data_folder = None
    model_folder = "unknown"
    model_name = "model.pth"

    # --- INIT --------------------------------------------------------------------------------------------------------
    def __init__(self, model_folder="unknown", model_name="model.pth", replay_folder=None):
        self.model_folder = model_folder
        self.model_name = model_name
        self.save_folder = MODELS_FOLDER / model_folder
        if replay_folder is not None:
            self.data_folder = DATA_FOLDER / replay_folder

    # --- PROCESS GAME FRAME ------------------------------------------------------------------------------------------
    def process_game_frame(self, game_frame, button_inputs, directions_separate=False, target_side="left"):
        if target_side == "left":
            target_player_state = game_frame["left"]
            target_player_objs = game_frame["left_objs"]
            opponent_player_state = game_frame["right"]
            opponent_player_objs = game_frame["right_objs"]
            opponent_side = "right"
        else:
            target_player_state = game_frame["right"]
            target_player_objs = game_frame["right_objs"]
            opponent_player_state = game_frame["left"]
            opponent_player_objs = game_frame["left_objs"]
            opponent_side = "left"

        target_player_action = target_player_state["action"]
        opponent_player_action = opponent_player_state["action"]
        if self.prev_game_frame != -1 and self.prev_button_inputs != -1:
            prev_target_player_action = self.prev_game_frame[target_side]["action"]
            prev_opponent_player_action = self.prev_game_frame[opponent_side]["action"]

            # No button inputs are passed here, this is mostly for the tags (+ carryover tags)
            # This shouldn't be a problem. Surely.
            # TODO: Horrible solution. Incredibly slow. Most contexts where we call this already has a feature engineered frame, just pass it.
            processed_frame = game_frame_feature_engineer(game_frame, target_side=target_side,
                                                          prev_frame_info=self.prev_game_frame_processed)

            self.prev_game_frame_processed = processed_frame

            original_tags = processed_frame["tags"]
            tags = [tag.name for tag in original_tags]
            select_tags = [tag for tag in tags if tag in self.stats.keys()]
            select_tags.append("ALL")

            for parent_tag in select_tags:
                process_action(self, target_player_action, prev_target_player_action, parent_tag=parent_tag, frame_tags=original_tags)
                process_opponent_action(self, opponent_player_action, opponent_prev_action=prev_opponent_player_action, parent_tag=parent_tag, frame_tags=original_tags)

                process_tags(self, tags=original_tags, parent_tag=parent_tag)

                process_button_inputs(stat_collector=self, button_inputs=button_inputs, directions_separate=directions_separate,
                                           current_action=target_player_action, parent_tag=parent_tag)
                process_state(self, target_player_state,self.prev_game_frame[target_side], opponent_state=opponent_player_state, opponent_prev_state=self.prev_game_frame[opponent_side], frame_tags=original_tags)

        self.prev_game_frame = game_frame
        self.prev_button_inputs = button_inputs

    # --- NEW GAME SETUP ----------------------------------------------------------------------------------------------
    def new_game_setup(self):
        # Function to call when a game resets. Sets the stat collector up to collect stats for a new game.
        self.prev_game_frame = -1
        self.prev_button_inputs = -1

        self.current_game_number += 1

        self.ticks_per_game.append(0)

        for parent_tag in self.stats.keys():
            for key in keys:
                self.stats[parent_tag][key].append(0)

        self.winner.append(0)
        self.scores.append((0, 0))