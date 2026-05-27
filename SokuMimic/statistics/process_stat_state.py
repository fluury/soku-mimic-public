"""
Utility function used in conjunction with the StatCollector.
Logs and processes "Meta States", such as "being in neutral", "comboing" etc.
"""

from SokuMimic.data_processing.Tags import Tags
from SokuMimic.game.Action import Action
from SokuMimic.statistics.process_stat_action import HITSTUN_ACTIONS

def process_state(stat_collector, state, prev_state, opponent_state, opponent_prev_state, frame_tags, parent_tag="ALL"):
    i = stat_collector.current_game_number

    # Check if the Combo has reached Limit
    if (prev_state["comboLimit"] < 100) and (state["comboLimit"] >= 100):
        stat_collector.stats[parent_tag]["combo_limit_reached"][i] += 1

    # Check if Combo has started (ComboDamage goes up from 0 to >0)
    if (prev_state["comboDamage"] <= 0) and (state["comboDamage"] > 0):
        stat_collector.stats[parent_tag]["combo_count"][i] += 1

    # Amount total combo damage to later calc. avg combo damage
    # A combo is considered "done" if the comboDamage field reduces itself
    # This only happens if the field is set to 0, or if another combo is started
    if state["comboDamage"] < prev_state["comboDamage"]:
        stat_collector.stats[parent_tag]["combo_damage_amount"][i] += prev_state["comboDamage"]

    # Combo Non-Converts
    # Considers hits that dont convert into a kd at close range as a fail
    if Tags.H_VERY_CLOSE_RANGE in frame_tags or Tags.H_CLOSE_RANGE in frame_tags:
        if (opponent_prev_state["action"] in HITSTUN_ACTIONS) and (opponent_state["action"] not in HITSTUN_ACTIONS and
                                                                   opponent_state["action"] not in {Action.KNOCKED_DOWN, Action.KNOCKED_DOWN_STATIC}):
            stat_collector.stats[parent_tag]["combo_nonconvert_count"][i] += 1

def process_tags(stat_collector, tags, parent_tag="ALL"):
    i = stat_collector.current_game_number

    if Tags.NEUTRAL_FAR in tags:
        stat_collector.stats[parent_tag]["tag_neutral_far"][i] += 1
    if Tags.NEUTRAL_CLOSE in tags:
        stat_collector.stats[parent_tag]["tag_neutral_close"][i] += 1

    if Tags.OKI_ATTACKER in tags:
        stat_collector.stats[parent_tag]["tag_oki_attacker"][i] += 1
    if Tags.OKI_DEFENDER in tags:
        stat_collector.stats[parent_tag]["tag_oki_defender"][i] += 1

    if Tags.PRESSURE_DEFENDER in tags:
        stat_collector.stats[parent_tag]["tag_pressure_defender"][i] += 1
    if Tags.PRESSURE_ATTACKER_CLOSE in tags:
        stat_collector.stats[parent_tag]["tag_pressure_attacker_close"][i] += 1
    if Tags.PRESSURE_ATTACKER_FAR in tags:
        stat_collector.stats[parent_tag]["tag_pressure_attacker_far"][i] += 1

    if Tags.HIT_DEFENDER in tags:
        stat_collector.stats[parent_tag]["tag_hit_defender"][i] += 1
    if Tags.HIT_ATTACKER_FAR in tags:
        stat_collector.stats[parent_tag]["tag_hit_attacker_far"][i] += 1
    if Tags.HIT_ATTACKER_CLOSE in tags:
        stat_collector.stats[parent_tag]["tag_hit_attacker_close"][i] += 1

