"""
Utility function used in conjunction with the StatCollector.
Logs and processes actions.
"""

from SokuMimic.game.Action import Action
from SokuMimic.data_processing.Tags import Tags

# --- ACTION GROUPS --------------------------------------------------------------------------------------------------
HITSTUN_ACTIONS = {
    Action.AIR_HIT_BIG_HITSTUN, Action.AIR_HIT_BIG_HITSTUN4, Action.AIR_HIT_HUGE_HITSTUN, Action.CROUCH_GROUND_HIT_HUGE_HITSTUN,
    Action.CROUCH_GROUND_HIT_BIG_HITSTUN_ALT, Action.CROUCH_GROUND_HIT_BIG_HITSTUN_ALT_2, Action.AIR_HIT_MEDIUM_HITSTUN,
    Action.AIR_HIT_SMALL_HITSTUN, Action.STAND_GROUND_HIT_BIG_HITSTUN, Action.STAND_GROUND_HIT_BIG_HITSTUN_ALT,
    Action.STAND_GROUND_HIT_BIG_HITSTUN_ALT_2, Action.STAND_GROUND_HIT_BIG_HITSTUN_2, Action.STAND_GROUND_HIT_HUGE_HITSTUN,
    Action.STAND_GROUND_HIT_HUGE_HITSTUN_2, Action.STAND_GROUND_HIT_BIG_HITSTUN_2_ALT, Action.STAND_GROUND_HIT_BIG_HITSTUN_2_ALT_2,
    Action.STAND_GROUND_HIT_MEDIUM_HITSTUN, Action.STAND_GROUND_HIT_MEDIUM_HITSTUN_2, Action.STAND_GROUND_HIT_SMALL_HITSTUN,
    Action.STAND_GROUND_HIT_SMALL_HITSTUN_2, Action.CROUCH_GROUND_HIT_BIG_HITSTUN, Action.CROUCH_GROUND_HIT_MEDIUM_HITSTUN,
    Action.CROUCH_GROUND_HIT_SMALL_HITSTUN, Action.AIR_HIT_DIRECT_KNOCKDOWN, Action.AIR_HIT_WILL_GROUND_SLAM,
    Action.AIR_HIT_CAN_WALL_SLAM, Action.AIR_HIT_WALL_SLAMMED, Action.AIR_HIT_WALL_SLAMMED2, Action.AIR_HIT_GROUND_SLAMMED
}

BLOCKING_ACTIONS = {
    Action.RIGHTBLOCK_HIGH_SMALL_BLOCKSTUN, Action.RIGHTBLOCK_HIGH_MEDIUM_BLOCKSTUN, Action.RIGHTBLOCK_HIGH_BIG_BLOCKSTUN,
    Action.RIGHTBLOCK_HIGH_HUGE_BLOCKSTUN, Action.RIGHTBLOCK_LOW_SMALL_BLOCKSTUN, Action.RIGHTBLOCK_LOW_MEDIUM_BLOCKSTUN,
    Action.RIGHTBLOCK_LOW_BIG_BLOCKSTUN, Action.RIGHTBLOCK_LOW_HUGE_BLOCKSTUN, Action.AIR_GUARD, Action.AIR_GUARD_2,
    Action.WRONGBLOCK_HIGH_SMALL_BLOCKSTUN, Action.WRONGBLOCK_HIGH_MEDIUM_BLOCKSTUN, Action.WRONGBLOCK_HIGH_BIG_BLOCKSTUN,
    Action.WRONGBLOCK_HIGH_HUGE_BLOCKSTUN, Action.WRONGBLOCK_LOW_SMALL_BLOCKSTUN, Action.WRONGBLOCK_LOW_MEDIUM_BLOCKSTUN,
    Action.WRONGBLOCK_LOW_BIG_BLOCKSTUN, Action.WRONGBLOCK_LOW_HUGE_BLOCKSTUN,
}

JUMP_ACTIONS = {
    Action.NEUTRAL_JUMP: "action_neutral_jump_count",
    Action.BACKWARD_JUMP: "action_backward_jump_count",
    Action.FORWARD_JUMP: "action_forward_jump_count",
}

TECH_ACTIONS = {
    Action.FORWARD_TECH: "action_forward_tech_count",
    Action.FORWARD_AIRTECH: "action_forward_air_tech_count",
    Action.BACKWARD_TECH: "action_backward_tech_count",
    Action.BACKWARD_AIRTECH: "action_backward_air_tech_count",
    Action.NEUTRAL_TECH: "action_neutral_tech_count",
}

BE_ACTIONS = {
    Action.BE2: "action_2BE_count",
    Action.BE1: "action_1BE_count",
    Action.BE4: "action_4BE_count",
    Action.BE6: "action_6BE_count",
    Action.JBE4: "action_j4BE_count",
    Action.JBE6: "action_j6BE_count",
}

MELEE_ACTIONS = {
    Action._5A: "action_5A_count",
    Action.F5A: "action_f5A_count",
    Action._6A: "action_6A_count",
    Action._2A: "action_2A_count",
    Action._3A: "action_3A_count",
    Action._66A: "action_66A_count",
    Action._66B: "action_66B_count",
    Action._66C: "action_66C_count",
    Action.J5A: "action_j5A_count",
    Action.J6A: "action_j6A_count",
    Action.J2A: "action_j2A_count",
    Action.J8A: "action_j8A_count",
    Action.F2A: "action_f2A_count",
    Action._5AA: "action_5AA_count",
    Action._5AAA: "action_5AAA_count",
    Action._4A: "action_4A_count"
}

LIGHT_BULLET_ACTIONS = {
    Action._5B: "action_5B_count",
    Action._6B: "action_6B_count",
    Action._2B: "action_2B_count",
    Action.J5B: "action_j5B_count",
    Action.J6B: "action_j6B_count",
    Action.J2B: "action_j2B_count"
}

HEAVY_BULLET_ACTIONS = {
    Action._5C: "action_5C_count",
    Action._6C: "action_6C_count",
    Action._2C: "action_2C_count",
    Action.J5C: "action_j5C_count",
    Action.J6C: "action_j6C_count",
    Action.J2C: "action_j2C_count"
}

MOVEMENT_ACTIONS = {
    Action.NEUTRAL_JUMP, Action.FORWARD_JUMP, Action.BACKWARD_JUMP, Action.WALK_FORWARD, Action.WALK_BACKWARD,
    Action.FLOATING, Action.FORWARD_DASH, Action.BACKDASH, Action.FORWARD_AIRDASH, Action.BACKWARD_AIRDASH,
    Action.NEUTRAL_HIGH_JUMP, Action.NEUTRAL_HIGH_JUMP_FROM_GROUND_DASH, Action.FORWARD_HIGH_JUMP,
    Action.FORWARD_HIGH_JUMP_FROM_GROUND_DASH, Action.FLY, Action.HARDLAND
}

# --- PROCESS OPPONENT ACTION -----------------------------------------------------------------------------------------
def process_opponent_action(stat_collector, opponent_action, opponent_prev_action, frame_tags, parent_tag="ALL"):
    i = stat_collector.current_game_number

    # --- HITSTUN ACTIONS ---------------------------------------------------------------------------------------------
    if opponent_action in HITSTUN_ACTIONS:
        stat_collector.stats[parent_tag]["action_opponent_any_hitstun_time"][i] += 1
        if opponent_prev_action not in HITSTUN_ACTIONS:
            stat_collector.stats[parent_tag]["action_opponent_any_hitstun_count"][i] += 1
            if Tags.H_VERY_CLOSE_RANGE in frame_tags or Tags.H_CLOSE_RANGE in frame_tags:
                stat_collector.stats[parent_tag]["action_opponent_any_hitstun_count_close"][i] += 1
            else:
                stat_collector.stats[parent_tag]["action_opponent_any_hitstun_count_far"][i] += 1


    # --- BLOCKING ACTIONS --------------------------------------------------------------------------------------------
    elif opponent_action in BLOCKING_ACTIONS:
        stat_collector.stats[parent_tag]["action_opponent_blocking_time"][i] += 1
        if Tags.H_VERY_CLOSE_RANGE in frame_tags or Tags.H_CLOSE_RANGE in frame_tags:
            stat_collector.stats[parent_tag]["action_opponent_blocking_time_close"][i] += 1

    # --- KNOCKDOWN ACTIONS -------------------------------------------------------------------------------------------
    elif opponent_action in {Action.KNOCKED_DOWN, Action.KNOCKED_DOWN_STATIC}:
        stat_collector.stats[parent_tag]["action_opponent_knocked_down_time"][i] += 1
        if opponent_prev_action not in {Action.KNOCKED_DOWN, Action.KNOCKED_DOWN_STATIC}:
            stat_collector.stats[parent_tag]["action_opponent_knocked_down_count"][i] += 1

# --- PROCESS PLAYER ACTION -------------------------------------------------------------------------------------------
def process_action(stat_collector, action, prev_action, frame_tags, parent_tag="ALL"):
    i = stat_collector.current_game_number

    # --- TIME ACCUMULATION ACTIONS -----------------------------------------------------------------------------------
    if action == Action.IDLE:
        stat_collector.stats[parent_tag]["action_idle_time"][i] += 1
    elif action in {Action.CROUCHED, Action.CROUCHING}:
        stat_collector.stats[parent_tag]["action_crouched_time"][i] += 1
    elif action == Action.WALK_FORWARD:
        stat_collector.stats[parent_tag]["action_walk_forward_time"][i] += 1
    elif action == Action.WALK_BACKWARD:
        stat_collector.stats[parent_tag]["action_walk_backward_time"][i] += 1
    elif action == Action.FALLING:
        stat_collector.stats[parent_tag]["action_falling_time"][i] += 1
    elif action == Action.FLY:
        stat_collector.stats[parent_tag]["action_fly_time"][i] += 1
    elif action == Action.FORWARD_DASH:
        stat_collector.stats[parent_tag]["action_forward_dash_time"][i] += 1
        if prev_action != Action.FORWARD_DASH:
            stat_collector.stats[parent_tag]["action_forward_dash_count"][i] += 1
    elif action == Action.BACKDASH and prev_action != Action.BACKDASH:
        stat_collector.stats[parent_tag]["action_backward_dash_count"][i] += 1
    elif action == Action.FORWARD_AIRDASH and prev_action != Action.FORWARD_AIRDASH:
        stat_collector.stats[parent_tag]["action_forward_airdash_count"][i] += 1
    elif action == Action.BACKWARD_AIRDASH and prev_action != Action.BACKWARD_AIRDASH:
        stat_collector.stats[parent_tag]["action_backward_airdash_count"][i] += 1

    # --- HITSTUN ACTIONS ---------------------------------------------------------------------------------------------
    elif action in HITSTUN_ACTIONS:
        stat_collector.stats[parent_tag]["action_any_hitstun_time"][i] += 1
        if prev_action not in HITSTUN_ACTIONS:
            stat_collector.stats[parent_tag]["action_any_hitstun_count"][i] += 1
            if Tags.H_VERY_CLOSE_RANGE in frame_tags or Tags.H_CLOSE_RANGE in frame_tags:
                stat_collector.stats[parent_tag]["action_any_hitstun_count_close"][i] += 1
            else:
                stat_collector.stats[parent_tag]["action_any_hitstun_count_far"][i] += 1

            # During what did we get hit?
            if prev_action == Action.IDLE or prev_action == Action.CROUCHED or prev_action == Action.CROUCHING:
                stat_collector.stats[parent_tag]["hit_during_idle"][i] += 1
            elif prev_action in list(MELEE_ACTIONS.keys()):
                stat_collector.stats[parent_tag]["hit_during_melee"][i] += 1
            elif prev_action in MOVEMENT_ACTIONS:
                stat_collector.stats[parent_tag]["hit_during_movement"][i] += 1
            elif prev_action in list(LIGHT_BULLET_ACTIONS.keys()):
                stat_collector.stats[parent_tag]["hit_during_light_bullet"][i] += 1
            elif prev_action in list(HEAVY_BULLET_ACTIONS.keys()):
                stat_collector.stats[parent_tag]["hit_during_heavy_bullet"][i] += 1
            else:
                stat_collector.stats[parent_tag]["hit_during_else"][i] += 1

    # --- JUMP ACTIONS ------------------------------------------------------------------------------------------------
    elif action in JUMP_ACTIONS:
        if prev_action != action:
            stat_field = JUMP_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1

    # --- KNOCKDOWN ACTIONS -------------------------------------------------------------------------------------------
    elif action in {Action.KNOCKED_DOWN, Action.KNOCKED_DOWN_STATIC}:
        stat_collector.stats[parent_tag]["action_knocked_down_time"][i] += 1
        if prev_action not in {Action.KNOCKED_DOWN, Action.KNOCKED_DOWN_STATIC}:
            stat_collector.stats[parent_tag]["action_knocked_down_count"][i] += 1

    # --- CRUSHED ACTIONS ---------------------------------------------------------------------------------------------
    elif action in {Action.AIR_CRUSHED, Action.GROUND_CRUSHED}:
        if prev_action not in {Action.AIR_CRUSHED, Action.GROUND_CRUSHED}:
            stat_collector.stats[parent_tag]["action_crushed_count"][i] += 1

    # --- BLOCKING ACTIONS --------------------------------------------------------------------------------------------
    elif action in BLOCKING_ACTIONS:
        stat_collector.stats[parent_tag]["action_blocking_time"][i] += 1

    # --- TECH ACTIONS ------------------------------------------------------------------------------------------------
    elif action in TECH_ACTIONS:
        if prev_action != action:
            stat_field = TECH_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1

    # --- HIGH JUMPS --------------------------------------------------------------------------------------------------
    elif action in {Action.NEUTRAL_HIGH_JUMP, Action.NEUTRAL_HIGH_JUMP_FROM_GROUND_DASH}:
        if prev_action not in {Action.NEUTRAL_HIGH_JUMP, Action.NEUTRAL_HIGH_JUMP_FROM_GROUND_DASH}:
            stat_collector.stats[parent_tag]["action_neutral_high_jump_count"][i] += 1

    elif action in {Action.FORWARD_HIGH_JUMP, Action.FORWARD_HIGH_JUMP_FROM_GROUND_DASH}:
        if prev_action not in {Action.FORWARD_HIGH_JUMP, Action.FORWARD_HIGH_JUMP_FROM_GROUND_DASH}:
            stat_collector.stats[parent_tag]["action_forward_high_jump_count"][i] += 1

    elif action == Action.BACKWARD_HIGH_JUMP and prev_action != Action.BACKWARD_HIGH_JUMP:
        stat_collector.stats[parent_tag]["action_backward_high_jump_count"][i] += 1

    # --- BE ACTIONS --------------------------------------------------------------------------------------------------
    elif action in BE_ACTIONS:
        if prev_action != action:
            stat_field = BE_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1

    # --- MELEE ACTIONS -----------------------------------------------------------------------------------------------
    elif action in MELEE_ACTIONS:
        if prev_action != action:
            stat_field = MELEE_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1

    # --- LIGHT BULLET ACTIONS ----------------------------------------------------------------------------------------
    elif action in LIGHT_BULLET_ACTIONS:
        if prev_action != action:
            stat_field = LIGHT_BULLET_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1

    # --- HEAVY BULLET ACTIONS ----------------------------------------------------------------------------------------
    elif action in HEAVY_BULLET_ACTIONS:
        if prev_action != action:
            stat_field = HEAVY_BULLET_ACTIONS[action]
            stat_collector.stats[parent_tag][stat_field][i] += 1