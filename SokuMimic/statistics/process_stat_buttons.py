"""
Utility function used in conjunction with the StatCollector.
Logs and processes button inputs.
"""

def process_button_inputs(stat_collector, button_inputs, current_action, directions_separate=False, parent_tag="ALL"):
    # button_inputs = {A: True, B: False,...,H: -1, V: 0}
    i = stat_collector.current_game_number

    if button_inputs["A"]:
        stat_collector.stats[parent_tag]["button_A_down"][i] += 1
        if not stat_collector.prev_button_inputs["A"]:
            stat_collector.stats[parent_tag]["button_A_press"][i] += 1
            stat_collector.button_A_fail_counter = stat_collector.button_fail_buffer

    if button_inputs["B"]:
        stat_collector.stats[parent_tag]["button_B_down"][i] += 1
        if not stat_collector.prev_button_inputs["B"]:
            stat_collector.stats[parent_tag]["button_B_press"][i] += 1
            stat_collector.button_B_fail_counter = stat_collector.button_fail_buffer

    if button_inputs["C"]:
        stat_collector.stats[parent_tag]["button_C_down"][i] += 1
        if not stat_collector.prev_button_inputs["C"]:
            stat_collector.stats[parent_tag]["button_C_press"][i] += 1
            stat_collector.button_C_fail_counter = stat_collector.button_fail_buffer

    if button_inputs["D"]:
        stat_collector.stats[parent_tag]["button_D_down"][i] += 1
        if not stat_collector.prev_button_inputs["D"]:
            stat_collector.stats[parent_tag]["button_D_press"][i] += 1
            stat_collector.button_D_fail_counter = stat_collector.button_fail_buffer

    if button_inputs["A"] and button_inputs["B"]:
        stat_collector.stats[parent_tag]["button_AB_down"][i] += 1

    if button_inputs["A"] and button_inputs["D"]:
        stat_collector.stats[parent_tag]["button_AD_down"][i] += 1

    if button_inputs["A"] and button_inputs["C"]:
        stat_collector.stats[parent_tag]["button_AC_down"][i] += 1

    if button_inputs["B"] and button_inputs["C"]:
        stat_collector.stats[parent_tag]["button_BC_down"][i] += 1

    if button_inputs["B"] and button_inputs["D"]:
        stat_collector.stats[parent_tag]["button_BD_down"][i] += 1

    if button_inputs["C"] and button_inputs["D"]:
        stat_collector.stats[parent_tag]["button_CD_down"][i] += 1

    if button_inputs["SC"]:
        stat_collector.stats[parent_tag]["button_SC_down"][i] += 1
        if not stat_collector.prev_button_inputs["SC"]:
            stat_collector.stats[parent_tag]["button_SC_press"][i] += 1

    if button_inputs["SW"]:
        stat_collector.stats[parent_tag]["button_SW_down"][i] += 1
        if not stat_collector.prev_button_inputs["SW"]:
            stat_collector.stats[parent_tag]["button_SW_press"][i] += 1

    if not directions_separate:
        if button_inputs["H"] == -1:
            stat_collector.stats[parent_tag]["button_LEFT_down"][i] += 1
            if stat_collector.prev_button_inputs["H"] != -1:
                stat_collector.stats[parent_tag]["button_LEFT_press"][i] += 1

        if button_inputs["H"] == 1:
            stat_collector.stats[parent_tag]["button_RIGHT_down"][i] += 1
            if stat_collector.prev_button_inputs["H"] != 1:
                stat_collector.stats[parent_tag]["button_RIGHT_press"][i] += 1

        if button_inputs["V"] == -1:
            stat_collector.stats[parent_tag]["button_UP_down"][i] += 1
            if stat_collector.prev_button_inputs["V"] != -1:
                stat_collector.stats[parent_tag]["button_UP_press"][i] += 1

        if button_inputs["V"] == 1:
            stat_collector.stats[parent_tag]["button_DOWN_down"][i] += 1
            if stat_collector.prev_button_inputs["V"] != 1:
                stat_collector.stats[parent_tag]["button_DOWN_press"][i] += 1
    else:
        if button_inputs["left"]:
            stat_collector.stats[parent_tag]["button_LEFT_down"][i] += 1
            if not stat_collector.prev_button_inputs["left"]:
                stat_collector.stats[parent_tag]["button_LEFT_press"][i] += 1

        if button_inputs["right"]:
            stat_collector.stats[parent_tag]["button_RIGHT_down"][i] += 1
            if not stat_collector.prev_button_inputs["right"]:
                stat_collector.stats[parent_tag]["button_RIGHT_press"][i] += 1

        if button_inputs["up"]:
            stat_collector.stats[parent_tag]["button_UP_down"][i] += 1
            if not stat_collector.prev_button_inputs["up"]:
                stat_collector.stats[parent_tag]["button_UP_press"][i] += 1

        if button_inputs["down"]:
            stat_collector.stats[parent_tag]["button_DOWN_down"][i] += 1
            if not stat_collector.prev_button_inputs["down"]:
                stat_collector.stats[parent_tag]["button_DOWN_press"][i] += 1

    if stat_collector.button_A_fail_counter > 0:
        stat_collector.button_A_fail_counter -= 1
        if stat_collector.button_A_fail_counter <= 0 and ((current_action not in stat_collector.action_group_melee) and (
                current_action not in stat_collector.action_group_blocking)):
            stat_collector.stats[parent_tag]["button_A_fail"][i] += 1
    if stat_collector.button_B_fail_counter > 0:
        stat_collector.button_B_fail_counter -= 1
        if stat_collector.button_B_fail_counter <= 0 and ((current_action not in stat_collector.action_group_light_bullet) and (
                current_action not in stat_collector.action_group_blocking)):
            stat_collector.stats[parent_tag]["button_B_fail"][i] += 1
    if stat_collector.button_C_fail_counter > 0:
        stat_collector.button_C_fail_counter -= 1
        if stat_collector.button_C_fail_counter <= 0 and ((current_action not in stat_collector.action_group_heavy_bullet) and (
                current_action not in stat_collector.action_group_blocking)):
            stat_collector.stats[parent_tag]["button_C_fail"][i] += 1
    if stat_collector.button_D_fail_counter > 0:
        stat_collector.button_D_fail_counter -= 1
        if stat_collector.button_D_fail_counter <= 0 and ((current_action not in stat_collector.action_group_movement) and (
                current_action not in stat_collector.action_group_blocking)):
            stat_collector.stats[parent_tag]["button_D_fail"][i] += 1