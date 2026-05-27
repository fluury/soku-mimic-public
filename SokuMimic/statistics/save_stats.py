"""
Utility function used in conjunction with the StatCollector.
Saves collected statistics.
"""

import pandas as pd
from SokuMimic.config_manager import MODELDATA_DIR

MODELS_FOLDER = MODELDATA_DIR / "models"

def save_stats(stat_collector,  save_folder, file_prefix=""):
    # Convert to dictionary where keys are columns and values are lists
    stats = stat_collector.stats
    winner = stat_collector.winner
    ticks_per_game = stat_collector.ticks_per_game
    scores = stat_collector.scores
    for parent_tag in stats.keys():
        data = {
            "winner": winner,
            "ticks": ticks_per_game,
            "score": scores,

            "A_button_down": stats[parent_tag]["button_A_down"],
            "B_button_down": stats[parent_tag]["button_B_down"],
            "C_button_down": stats[parent_tag]["button_C_down"],
            "D_button_down": stats[parent_tag]["button_D_down"],
            "SC_button_down": stats[parent_tag]["button_SC_down"],
            "SW_button_down": stats[parent_tag]["button_SW_down"],
            "UP_button_down": stats[parent_tag]["button_UP_down"],
            "DOWN_button_down": stats[parent_tag]["button_DOWN_down"],
            "LEFT_button_down": stats[parent_tag]["button_LEFT_down"],
            "RIGHT_button_down": stats[parent_tag]["button_RIGHT_down"],

            "A_button_press": stats[parent_tag]["button_A_press"],
            "B_button_press": stats[parent_tag]["button_B_press"],
            "C_button_press": stats[parent_tag]["button_C_press"],
            "D_button_press": stats[parent_tag]["button_D_press"],
            "SC_button_press": stats[parent_tag]["button_SC_press"],
            "SW_button_press": stats[parent_tag]["button_SW_press"],
            "UP_button_press": stats[parent_tag]["button_UP_press"],
            "DOWN_button_press": stats[parent_tag]["button_DOWN_press"],
            "LEFT_button_press": stats[parent_tag]["button_LEFT_press"],
            "RIGHT_button_press": stats[parent_tag]["button_RIGHT_press"],

            "A_button_fail": stats[parent_tag]["button_A_fail"],
            "B_button_fail": stats[parent_tag]["button_B_fail"],
            "C_button_fail": stats[parent_tag]["button_C_fail"],
            "D_button_fail": stats[parent_tag]["button_D_fail"],

            "A+B_button_down": stats[parent_tag]["button_AB_down"],
            "A+C_button_down": stats[parent_tag]["button_AC_down"],
            "A+D_button_down": stats[parent_tag]["button_AD_down"],
            "B+C_button_down": stats[parent_tag]["button_BC_down"],
            "B+D_button_down": stats[parent_tag]["button_BD_down"],
            "C+D_button_down": stats[parent_tag]["button_CD_down"],

            "idle_time": stats[parent_tag]["action_idle_time"],
            "crouched_time": stats[parent_tag]["action_crouched_time"],
            "walk_forward_time": stats[parent_tag]["action_walk_forward_time"],
            "walk_backward_time": stats[parent_tag]["action_walk_backward_time"],
            "falling_time": stats[parent_tag]["action_falling_time"],
            "any_hitstun_time": stats[parent_tag]["action_any_hitstun_time"],
            "opponent_any_hitstun_time": stats[parent_tag]["action_opponent_any_hitstun_time"],
            "neutral_jump_count": stats[parent_tag]["action_neutral_jump_count"],
            "forward_jump_count": stats[parent_tag]["action_forward_jump_count"],
            "backward_jump_count": stats[parent_tag]["action_backward_jump_count"],
            "knocked_down_time": stats[parent_tag]["action_knocked_down_time"],
            "opponent_knocked_down_time": stats[parent_tag]["action_opponent_knocked_down_time"],
            "crushed_count": stats[parent_tag]["action_crushed_count"],
            "blocking_time": stats[parent_tag]["action_blocking_time"],
            "opponent_blocking_time": stats[parent_tag]["action_opponent_blocking_time"],
            "forward_tech_count": stats[parent_tag]["action_forward_tech_count"],
            "backward_tech_count": stats[parent_tag]["action_backward_tech_count"],
            "neutral_tech_count": stats[parent_tag]["action_neutral_tech_count"],
            "forward_air_tech_count": stats[parent_tag]["action_forward_air_tech_count"],
            "backward_air_tech_count": stats[parent_tag]["action_backward_air_tech_count"],
            "forward_dash_time": stats[parent_tag]["action_forward_dash_time"],
            "forward_dash_count": stats[parent_tag]["action_forward_dash_count"],
            "backward_dash_count": stats[parent_tag]["action_backward_dash_count"],
            "forward_airdash_count": stats[parent_tag]["action_forward_airdash_count"],
            "backward_airdash_count": stats[parent_tag]["action_backward_airdash_count"],
            "neutral_high_jump_count": stats[parent_tag]["action_neutral_high_jump_count"],
            "forward_high_jump_count": stats[parent_tag]["action_forward_high_jump_count"],
            "backward_high_jump_count": stats[parent_tag]["action_backward_high_jump_count"],
            "fly_time": stats[parent_tag]["action_fly_time"],
            "2BE_count": stats[parent_tag]["action_2BE_count"],
            "1BE_count": stats[parent_tag]["action_1BE_count"],
            "4BE_count": stats[parent_tag]["action_4BE_count"],
            "6BE_count": stats[parent_tag]["action_6BE_count"],
            "j6BE_count": stats[parent_tag]["action_j6BE_count"],
            "j4BE_count": stats[parent_tag]["action_j4BE_count"],
            "5A_count": stats[parent_tag]["action_5A_count"],
            "f5A_count": stats[parent_tag]["action_f5A_count"],
            "6A_count": stats[parent_tag]["action_6A_count"],
            "2A_count": stats[parent_tag]["action_2A_count"],
            "3A_count": stats[parent_tag]["action_3A_count"],
            "66A_count": stats[parent_tag]["action_66A_count"],
            "j5A_count": stats[parent_tag]["action_j5A_count"],
            "j6A_count": stats[parent_tag]["action_j6A_count"],
            "j2A_count": stats[parent_tag]["action_j2A_count"],
            "j8A_count": stats[parent_tag]["action_j8A_count"],
            "f2A_count": stats[parent_tag]["action_f2A_count"],
            "5AA_count": stats[parent_tag]["action_5AA_count"],
            "5AAA_count": stats[parent_tag]["action_5AAA_count"],
            "4A_count": stats[parent_tag]["action_4A_count"],
            "5B_count": stats[parent_tag]["action_5B_count"],
            "6B_count": stats[parent_tag]["action_6B_count"],
            "2B_count": stats[parent_tag]["action_2B_count"],
            "j5B_count": stats[parent_tag]["action_j5B_count"],
            "j6B_count": stats[parent_tag]["action_j6B_count"],
            "j2B_count": stats[parent_tag]["action_j2B_count"],
            "4B_count": stats[parent_tag]["action_4B_count"],
            "66B_count": stats[parent_tag]["action_66B_count"],
            "5C_count": stats[parent_tag]["action_5C_count"],
            "6C_count": stats[parent_tag]["action_6C_count"],
            "2C_count": stats[parent_tag]["action_2C_count"],
            "j5C_count": stats[parent_tag]["action_j5C_count"],
            "j6C_count": stats[parent_tag]["action_j6C_count"],
            "j2C_count": stats[parent_tag]["action_j2C_count"],
            "66C_count": stats[parent_tag]["action_66C_count"],
            "hit_count": stats[parent_tag]["action_any_hitstun_count"],
            "hit_count_close": stats[parent_tag]["action_any_hitstun_count_close"],
            "hit_count_far": stats[parent_tag]["action_any_hitstun_count_far"],
            "hit_opponent_count": stats[parent_tag]["action_opponent_any_hitstun_count"],
            "hit_opponent_count_close": stats[parent_tag]["action_opponent_any_hitstun_count_close"],
            "hit_opponent_count_far": stats[parent_tag]["action_opponent_any_hitstun_count_far"],
            "limit_count": stats[parent_tag]["combo_limit_reached"],
            "combo_count": stats[parent_tag]["combo_count"],
            "combo_damage_amount": stats[parent_tag]["combo_damage_amount"],
            "combo_nonconvert_count": stats[parent_tag]["combo_nonconvert_count"],
            "hit_during_melee": stats[parent_tag]["hit_during_melee"],
            "hit_during_idle": stats[parent_tag]["hit_during_idle"],
            "hit_during_movement": stats[parent_tag]["hit_during_movement"],
            "hit_during_light_bullet": stats[parent_tag]["hit_during_light_bullet"],
            "hit_during_heavy_bullet": stats[parent_tag]["hit_during_heavy_bullet"],
            "hit_during_else": stats[parent_tag]["hit_during_else"],
            "tag_neutral_far": stats[parent_tag]["tag_neutral_far"],
            "tag_neutral_close": stats[parent_tag]["tag_neutral_close"],
            "tag_oki_attacker": stats[parent_tag]["tag_oki_attacker"],
            "tag_oki_defender": stats[parent_tag]["tag_oki_defender"],
            "tag_pressure_attacker_far": stats[parent_tag]["tag_pressure_attacker_far"],
            "tag_pressure_attacker_close": stats[parent_tag]["tag_pressure_attacker_close"],
            "tag_pressure_defender": stats[parent_tag]["tag_pressure_defender"],
            "tag_hit_attacker_far": stats[parent_tag]["tag_hit_attacker_far"],
            "tag_hit_attacker_close": stats[parent_tag]["tag_hit_attacker_close"],
            "tag_hit_defender": stats[parent_tag]["tag_hit_defender"],
        }

        # To Dataframe
        dataframe = pd.DataFrame(data)

        # Save as .csv
        save_path = save_folder / (str(file_prefix) + str(parent_tag) + "_" +"stats.csv")

        dataframe.to_csv(save_path, index=False)
        print("SAVED TO:", str(save_path))