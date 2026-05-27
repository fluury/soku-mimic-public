"""
Collect of scripts to visualize the collected stats to more efficiently cross-compare models between each other and
against the data itself.
"""

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

from SokuMimic.config_manager import MODELDATA_DIR
MODELS_FOLDER = MODELDATA_DIR / "models"
DATA_FOLDER = MODELDATA_DIR / "data"

# --- GROUPS ------------------------------------------------------------------------------------------------------
MELEE_USAGE = ["j5A_count", "j2A_count", "2A_count", "5A_count", "6A_count", "j6A_count", "3A_count",
               "5AA_count", "66A_count", "66B_count", "66C_count", "5AAA_count", "j8A_count", "f5A_count",
               "4A_count"]
BULLET_USAGE = ["5B_count", "2B_count", "j5B_count", "j2B_count", "5C_count", "2C_count", "6C_count",
                "j5C_count", "j2C_count", "j6C_count"]
BE_USAGE = ["1BE_count", "2BE_count", "6BE_count", "4BE_count", "j6BE_count", "j4BE_count"]
TECH_USAGE = ["neutral_tech_count", "forward_tech_count", "backward_tech_count", "forward_air_tech_count",
              "backward_air_tech_count"]
MOVEMENT_USAGE = ["forward_high_jump_count", "neutral_high_jump_count", "forward_airdash_count",
                  "backward_airdash_count", "backward_high_jump_count", "forward_jump_count",
                  "backward_jump_count", "neutral_jump_count", "backward_dash_count", "forward_dash_count"]
MOVEMENT_TIME = ["idle_time", "crouched_time", "walk_forward_time", "walk_backward_time", "falling_time",
                 "forward_dash_time", "fly_time"]
BUTTONS_DOWN = ["A_button_down", "B_button_down", "C_button_down", "D_button_down", "SC_button_down",
                "SW_button_down", "UP_button_down", "DOWN_button_down", "LEFT_button_down", "RIGHT_button_down",
                "A+B_button_down", "A+C_button_down", "A+D_button_down", "B+C_button_down", "B+D_button_down",
                "C+D_button_down"]
BUTTONS_PRESS = ["A_button_press", "B_button_press", "C_button_press", "D_button_press", "SC_button_press",
                 "SW_button_press", "UP_button_press", "DOWN_button_press", "LEFT_button_press",
                 "RIGHT_button_press"]
BUTTONS_FAIL = ["A_button_fail", "B_button_fail", "C_button_fail", "D_button_fail"]
HIT_DURING = ["hit_during_melee", "hit_during_idle", "hit_during_movement", "hit_during_light_bullet",
              "hit_during_heavy_bullet", "hit_during_else"]
TAG_PRESENCE = ["tag_neutral_far", "tag_neutral_close", "tag_oki_attacker", "tag_oki_defender", "tag_pressure_attacker_far",
                "tag_pressure_attacker_close", "tag_pressure_defender", "tag_hit_attacker_far", "tag_hit_attacker_close", "tag_hit_defender"]
MISC_DATA = [["Avg. Length"], ["P1 Winrate"], ["Avg. Rounds"], ["Melee/1kF"], ["Bullet/1kF"], ["C.Hit/1kF"],
             ["F.Hit/1kF"], ["C.OppHit/1kF"], ["F.OppHit/1kF"], ["C-LimitRate"], ["Avg. C-Dmg"], ["C-Fail Rate"],
             ["Grade"]]

# --- PLOT BAR CHART --------------------------------------------------------------------------------------------------
def plot_barchart(slot, total_data, stat_files_count, bar_size, labels, title, xlabel, ylabel):
    melee_y = np.arange(len(total_data[0]))
    for i, data in enumerate(total_data):
        data = data.sort_values()
        offset = (i - (stat_files_count - 1) / 2) * bar_size
        slot.barh(melee_y + offset, data.values, height=bar_size, label=labels[i])
    slot.set_yticks(melee_y)
    slot.set_yticklabels(total_data[0].sort_values().index)
    slot.set_title(title)
    slot.set_xlabel(xlabel)
    slot.set_ylabel(ylabel)
    slot.legend()

# --- STATE PIE CHART -------------------------------------------------------------------------------------------------
def state_piechart(stat_file_path):
    # Load file
    file = stat_file_path
    df = pd.read_csv(file)

    # Average game length in ticks
    ticks_each_game = df["ticks"]

    # Fraction spent in hitstun
    hitstun_fraction_each_game = df["any_hitstun_time"] / ticks_each_game
    mean_hitstun_fraction_each_game = hitstun_fraction_each_game.mean()

    # Fraction spent knocked down
    kd_fraction_each_game = df["knocked_down_time"] / ticks_each_game
    mean_kd_fraction_each_game = kd_fraction_each_game.mean()

    # Fraction spent blocking
    block_fraction_each_game = df["blocking_time"] / ticks_each_game
    mean_block_fraction_each_game = block_fraction_each_game.mean()

    # Fraction OPPONENT spent in hitstun
    hitstun_opponent_fraction_each_game = df["opponent_any_hitstun_time"] / ticks_each_game
    mean_hitstun_opponent_fraction_each_game = hitstun_opponent_fraction_each_game.mean()

    # Fraction OPPONENT spent in blockstun
    blocking_opponent_fraction_each_game = df["opponent_blocking_time"] / ticks_each_game
    mean_blocking_opponent_fraction_each_game = blocking_opponent_fraction_each_game.mean()

    # Fraction OPPONENT spent knocked down
    kd_opponent_fraction_each_game = df["opponent_knocked_down_time"] / ticks_each_game
    mean_kd_opponent_fraction_each_game = kd_opponent_fraction_each_game.mean()

    fractions = [1 - (
            mean_hitstun_opponent_fraction_each_game + mean_blocking_opponent_fraction_each_game + mean_kd_opponent_fraction_each_game + mean_hitstun_fraction_each_game + mean_block_fraction_each_game + mean_kd_fraction_each_game),
                 mean_hitstun_opponent_fraction_each_game,
                 mean_blocking_opponent_fraction_each_game,
                 mean_kd_opponent_fraction_each_game,
                 mean_hitstun_fraction_each_game,
                 mean_block_fraction_each_game,
                 mean_kd_fraction_each_game]
    labels = ["Neutral", "Hitstun Opponent", "Blocking Opponent", "Knocked Down Opponent",
              "Hitstun Player", "Blocking Player", "Knocked Down Player"]

    # Creating the pie chart
    plt.pie(fractions, labels=labels, autopct='%1.1f%%', startangle=140)

    # Adding a title
    plt.title('Training Data States')

    # Display the chart
    plt.show()

# --- PROCESSING ------------------------------------------------------------------------------------------------------
def process_stats_file(stats_path):
    df = pd.read_csv(stats_path)
    c = {
        "melee_usage": MELEE_USAGE[:],
        "bullet_usage": BULLET_USAGE[:],
        "BE_usage": BE_USAGE[:],
        "tech_usage": TECH_USAGE[:],
        "movement_usage": MOVEMENT_USAGE[:],
        "movement_time": MOVEMENT_TIME[:],
        "buttons_down": BUTTONS_DOWN[:],
        "buttons_press": BUTTONS_PRESS[:],
        "buttons_fail": BUTTONS_FAIL[:],
        "hit_during": HIT_DURING[:],
        "tag_presence": TAG_PRESENCE[:]
    }

    # --- CALCULATE MOVE AVERAGES -------------------------------------------------------------------------------------
    melee_data_sum = df[c["melee_usage"]].sum().sum()
    melee_data = df[c["melee_usage"]].sum() / max(0.00001, melee_data_sum)

    hit_during_data_sum = df[c["hit_during"]].sum().sum()
    hit_during_data = df[c["hit_during"]].sum() / max(0.00001, hit_during_data_sum)
    hit_during_data.index = ["Melee", "Idle", "Mov", "C-Bullet", "H-Bullet", "Misc."]

    bullet_data_sum = df[c["bullet_usage"]].sum().sum()
    bullet_data = df[c["bullet_usage"]].sum() / max(0.00001, bullet_data_sum)

    BE_data_sum = df[c["BE_usage"]].sum().sum()
    BE_data = df[c["BE_usage"]].sum() / max(0.00001, BE_data_sum)

    tech_data_sum = df[c["tech_usage"]].sum().sum()
    tech_data = df[c["tech_usage"]].sum() / max(0.00001, tech_data_sum)
    tech_data.index = ["5", "6", "4", "j6", "j4"]

    movement_data_sum = df[c["movement_usage"]].sum().sum()
    movement_data = df[c["movement_usage"]].sum() / max(0.00001, movement_data_sum)
    movement_data.index = ["D9", "D8", "j66", "j44", "D7", "9", "7", "8", "44", "66"]

    movement_time_data_sum = df[c["movement_time"]].sum().sum()
    movement_time_data = df[c["movement_time"]].sum() / max(0.00001, movement_time_data_sum)
    movement_time_data.index = ["Idle", "2", "6", "4", "Fall", "D6", "Fly"]

    button_down_data_sum = df[c["buttons_down"]].sum().sum()
    button_down_data = df[c["buttons_down"]].sum() / max(0.00001, button_down_data_sum)
    button_down_data.index = button_down_data.index.str.replace("_button", "")

    button_press_data_sum = df[c["buttons_press"]].sum().sum()
    button_press_data = df[c["buttons_press"]].sum() / max(0.00001, button_press_data_sum)
    button_press_data.index = button_press_data.index.str.replace("_button", "")

    button_fail_data_sum = df[c["buttons_fail"]].sum().sum()
    button_fail_data = df[c["buttons_fail"]].sum() / max(0.00001, button_fail_data_sum)
    button_fail_data.index = button_fail_data.index.str.replace("_button", "")

    tag_data_sum = df[c["tag_presence"]].sum().sum()
    tag_data = df[c["tag_presence"]].sum() / max(0.00001, tag_data_sum)
    tag_data.index = ["NFAR", "NCLOSE", "OKIATK", "OKIDEF", "PATKF", "PATKC", "PDEF", "HITATKF", "HITATKC", "HITDEF"]

    # --- MISC DATA ---------------------------------------------------------------------------------------------------
    # Average game length in ticks
    ticks_each_game = df["ticks"]
    avg_ticks = ticks_each_game.mean()

    # Fraction spent in hitstun
    hitstun_fraction_each_game = df["any_hitstun_time"] / ticks_each_game
    mean_hitstun_fraction_each_game = hitstun_fraction_each_game.mean()

    # Fraction spent knocked down
    kd_fraction_each_game = df["knocked_down_time"] / ticks_each_game
    kd_fraction_each_game = kd_fraction_each_game.mean()

    # Fraction spent blocking
    block_fraction_each_game = df["blocking_time"] / ticks_each_game
    block_fraction_each_game = block_fraction_each_game.mean()

    # Left Winrate
    left_winrate = (df["winner"] == 1).mean()

    # Avg. Rounds Played
    df[['left_wins', 'right_wins']] = df['score'].str.extract(r'\((\d), (\d)\)').astype(int)
    df["total_rounds"] = df["left_wins"] + df["right_wins"]
    avg_total_rounds = df["total_rounds"].mean()

    # 1kF usage rates
    melee_1kF = max(0.0001, round((melee_data_sum / ticks_each_game.sum()) * 1000, 2))
    bullet_1kF = max(0.0001, round((bullet_data_sum / ticks_each_game.sum()) * 1000, 3))
    BE_1kF = max(0.0001, round((BE_data_sum / ticks_each_game.sum()) * 1000, 3))
    hit_close_1kF = max(0.0001, round((df["hit_count_close"].sum() / ticks_each_game.sum()) * 1000, 3))
    hit_far_1kF = max(0.0001, round((df["hit_count_far"].sum() / ticks_each_game.sum()) * 1000, 3))
    hit_opponent_close_1kF = max(0.0001, round((df["hit_opponent_count_close"].sum() / ticks_each_game.sum()) * 1000, 3))
    hit_opponent_far_1kF = max(0.0001, round((df["hit_opponent_count_far"].sum() / ticks_each_game.sum()) * 1000, 3))
    combo_limit_fraction = max(0.0001, round((df["limit_count"].sum() / df["combo_count"].sum()), 3))
    avg_combo_damage =  max(0.0001, round((df["combo_damage_amount"].sum() / df["combo_count"].sum())))
    combo_fail_rate = max(0.0001, round((df["combo_nonconvert_count"].sum() / df["combo_count"].sum()), 3))

    # Remove suffixes
    melee_data.index = melee_data.index.str.replace('_count', '')
    bullet_data.index = bullet_data.index.str.replace('_count', '')
    BE_data.index = BE_data.index.str.replace('_count', '')
    button_down_data.index = button_down_data.index.str.replace('_down', '')
    button_press_data.index = button_press_data.index.str.replace('_press', '')
    button_fail_data.index = button_fail_data.index.str.replace('_fail', '')

    return {
        "melee_data": melee_data,
        "bullet_data": bullet_data,
        "BE_data": BE_data,
        "tech_data": tech_data,
        "movement_data": movement_data,
        "movement_time_data": movement_time_data,
        "button_down_data": button_down_data,
        "button_press_data": button_press_data,
        "button_fail_data": button_fail_data,
        "avg_ticks": round(avg_ticks, 2),
        "avg_total_rounds": round(avg_total_rounds, 2),
        "mean_hitstun_fraction_each_game": round(mean_hitstun_fraction_each_game, 2),
        "kd_fraction_each_game": round(kd_fraction_each_game, 2),
        "block_fraction_each_game": round(block_fraction_each_game, 2),
        "left_winrate": round(left_winrate, 2),
        "melee_1kF": round(melee_1kF, 2),
        "bullet_1kF": round(bullet_1kF, 2),
        "BE_1kF": round(BE_1kF, 2),
        "hit_close_1kF": round(hit_close_1kF, 2),
        "hit_far_1kF": round(hit_far_1kF, 2),
        "hit_opponent_close_1kF": round(hit_opponent_close_1kF, 2),
        "hit_opponent_far_1kF": round(hit_opponent_far_1kF, 2),
        "hit_during": hit_during_data,
        "combo_limit_fraction": combo_limit_fraction,
        "avg_combo_damage": avg_combo_damage,
        "combo_fail_rate": combo_fail_rate,
        "tag_data": tag_data
    }

# -- LIKENESS SCORE ---------------------------------------------------------------------------------------------------
def compute_likeness(ref, current, alpha=10.0):
    mse = ((ref - current) ** 2).mean()
    return 1 / (1 + alpha * math.sqrt(mse))

# -- NUMBER EXTRACTOR 3000 -------------------------------------------------------------------------------------------
def extract_number(filename):
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else float('-inf')

# -- TIME SERIES OVERVIEW ---------------------------------------------------------------------------------------------
def epoch_series_overview(model_folder, training_data_path, name="NAME", dont_show=False):
    # --- FIND ALL STAT FILES IN THE FOLDER --------------------------------------------------------------------------
    directory = Path(model_folder)
    extension = ".csv"
    files = sorted([f for f in directory.glob(f'*{extension}') if "ALL" in f.name], key=lambda f: extract_number(f.name))
    epoch_numbers = sorted([extract_number(f.name) for f in files])

    # --- SETUP PLOT --------------------------------------------------------------------------------------------------
    nrows = 2
    ncols = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 9))

    data = {
        "avg_ticks": [],
        "left_winrate": [],
        "melee_1kF": [],
        "bullet_1kF": [],
        "combo_limit_fraction": [],
        "avg_combo_damage": [],
        "combo_fail_rate": [],
        "hit_close_1kF": []
    }
    key_list = list(data.keys())
    field_counter = 0

    for key in key_list:
        all_data = []
        ref_data = process_stats_file(stats_path=training_data_path)[key]

        # --- PROCESS ALL STAT FILES --------------------------------------------------------------------------------------
        for stats_path in files:
            processed_stats = process_stats_file(stats_path=stats_path)
            ps = processed_stats
            all_data.append(ps[key])

        x = field_counter % ncols
        y = field_counter // ncols
        slot = axes[y][x]
        slot.plot(epoch_numbers, all_data, marker='o', linestyle='-')
        slot.axhline(y=ref_data, color='r', linestyle='-', linewidth=2)
        slot.set_title(key)

        field_counter += 1

    # ---MISC PLOT SETTINGS -------------------------------------------------------------------------------------------
    plt.subplots_adjust(left=0.05, right=0.95, top=0.925, bottom=0.05)
    plt.suptitle(name, fontsize=16)

    # --- SAVE AND SHOW PLOT ------------------------------------------------------------------------------------------
    if model_folder != "unknown":
        plt.savefig(MODELS_FOLDER / model_folder / (name[:-4] + "_series.png"), dpi=120)

    if not dont_show:
        plt.show()

# --- OVERVIEW --------------------------------------------------------------------------------------------------------
def overview(stats_file_paths, model_folder, model_name, overview_name="PLACEHOLDER TITLE", labels=None, dont_show=False):
    stat_files_count = len(stats_file_paths)

    total_melee_data = []
    total_bullet_data = []
    total_BE_data = []
    total_tech_data = []
    total_movement_data = []
    total_movement_time_data = []
    total_buttons_down_data = []
    total_buttons_press_data = []
    total_buttons_fail_data = []
    total_hit_during_data = []
    total_tag_data = []
    misc_data = copy.deepcopy(MISC_DATA)

    data_id = 0
    overall_grade = -1

    # --- PROCESS ALL STAT FILES --------------------------------------------------------------------------------------
    for stats_path in stats_file_paths:
        processed_stats = process_stats_file(stats_path=stats_path)
        ps = processed_stats

        # Add misc values next to their labels
        misc_data[0].append(ps["avg_ticks"])
        misc_data[1].append(ps["left_winrate"])
        misc_data[2].append(ps["avg_total_rounds"])
        misc_data[3].append(ps["melee_1kF"])
        misc_data[4].append(ps["bullet_1kF"])
        misc_data[5].append(ps["hit_close_1kF"])
        misc_data[6].append(ps["hit_far_1kF"])
        misc_data[7].append(ps["hit_opponent_close_1kF"])
        misc_data[8].append(ps["hit_opponent_far_1kF"])
        misc_data[9].append(ps["combo_limit_fraction"])
        misc_data[10].append(ps["avg_combo_damage"])
        misc_data[11].append(ps["combo_fail_rate"])

        # Add processed stats to total list of data points
        total_melee_data.append(ps["melee_data"])
        total_hit_during_data.append(ps["hit_during"])
        total_bullet_data.append(ps["bullet_data"])
        total_BE_data.append(ps["BE_data"])
        total_movement_data.append(ps["movement_data"])
        total_movement_time_data.append(ps["movement_time_data"])
        total_tech_data.append(ps["tech_data"])
        total_buttons_down_data.append(ps["button_down_data"])
        total_buttons_press_data.append(ps["button_press_data"])
        total_buttons_fail_data.append(ps["button_fail_data"])
        total_tag_data.append(ps["tag_data"])

        # --- CALCULATE "LIKENESS" SCORE AND GRADE --------------------------------------------------------------------
        if data_id > 0:
            # Calculate "Likeness" score for each category using Mean Squared Error
            # Compares against data_id = 0, which is being assumed to be training data.
            melee_score = compute_likeness(ref=total_melee_data[0], current=ps["melee_data"])
            bullet_score = compute_likeness(ref=total_bullet_data[0], current=ps["bullet_data"])
            BE_score = compute_likeness(ref=total_BE_data[0], current=ps["BE_data"])
            tech_score = compute_likeness(ref=total_tech_data[0], current=ps["tech_data"])
            movement_score = compute_likeness(ref=total_movement_data[0], current=ps["movement_data"])
            movement_time_score = compute_likeness(ref=total_movement_time_data[0], current=ps["movement_time_data"])
            buttons_down_score = compute_likeness(ref=total_buttons_down_data[0], current=ps["button_down_data"])
            buttons_press_score = compute_likeness(ref=total_buttons_press_data[0], current=ps["button_press_data"])
            buttons_fail_score = compute_likeness(ref=total_buttons_fail_data[0], current=ps["button_fail_data"])
            hit_during_score = compute_likeness(ref=total_hit_during_data[0], current=ps["hit_during"])
            tag_score = compute_likeness(ref=total_tag_data[0], current=ps["tag_data"])

            # Compute an "Overall Grade" to vaguely estimate the overall competency level of the model
            overall_grade = 0.2 * ps["left_winrate"]  # Just wants the winrate to be 100%
            overall_grade += 0.15 * (min(1, abs(ps["avg_ticks"] - float(misc_data[1][1])) / 4000))
            overall_grade += 0.0675 * (min(1, abs(ps["melee_1kF"] - float(misc_data[3][1])) / 2))
            overall_grade += 0.0675 * (min(1, abs(ps["bullet_1kF"] - float(misc_data[4][1])) / 2))
            overall_grade += 0.1 * melee_score
            overall_grade += 0.1 * bullet_score
            overall_grade += 0.01 * BE_score
            overall_grade += 0.01 * tech_score
            overall_grade += 0.15 * movement_time_score
            overall_grade += 0.125 * movement_score
            overall_grade += 0.02 * buttons_down_score

            # Add overall grade to misc_data field
            misc_data[12].append(str(round(overall_grade, 3)))
        else:
            # In case it's the training data, overall grade will be 1.
            misc_data[12].append("1")
        data_id += 1

    # --- SETUP PLOT --------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16, 9))  # rows, cols, figsize

    # Determine bar size based on the amount of datasets we are comparing.
    bar_size = 0.66 / len(total_melee_data)

    # --- PLOT BAR CHARTS ---------------------------------------------------------------------------------------------
    # Melee
    plot_barchart(slot=axes[0][0], total_data=total_melee_data, stat_files_count=stat_files_count, bar_size=bar_size, labels=labels, title="Melee Usage", xlabel="Fraction", ylabel="Melee Attack")

    # Bullet
    plot_barchart(slot=axes[0][1], total_data=total_bullet_data, stat_files_count=stat_files_count,bar_size=bar_size, labels=labels, title="Bullet Usage", xlabel="Fraction", ylabel="Bullet Attack")

    # Movement
    plot_barchart(slot=axes[0][2], total_data=total_movement_data, stat_files_count=stat_files_count, bar_size=bar_size, labels=labels, title="Movement (Count)", xlabel="Fraction", ylabel="Movement Type")

    # Movement (Time)
    plot_barchart(slot=axes[0][3], total_data=total_movement_time_data, stat_files_count=stat_files_count, bar_size=bar_size, labels=labels, title="Movement (Time)", xlabel="Fraction (Frames)", ylabel="Movement Type")

    # Button Held Down
    plot_barchart(slot=axes[1][0], total_data=total_buttons_down_data, stat_files_count=stat_files_count, bar_size=bar_size, labels=labels, title="Buttons Held Down", xlabel="Fraction (Ticks Held)", ylabel="Button")

    # Button Pressed
    plot_barchart(slot=axes[1][1], total_data=total_buttons_press_data, stat_files_count=stat_files_count, bar_size=bar_size, labels=labels, title="Buttons Pressed", xlabel="Fraction", ylabel="Button")

    # Tags
    plot_barchart(slot=axes[1][2], total_data=total_tag_data, stat_files_count=stat_files_count,bar_size=bar_size, labels=labels, title="Tags", xlabel="Fraction", ylabel="Tag")

    # --- MISC INFO SETUP ---------------------------------------------------------------------------------------------
    collabels = ["Type"]
    collabels.extend(labels)
    table = axes[1][3].table(cellText=np.array(misc_data), colLabels=collabels, loc="center", cellLoc="center",
                             bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    axes[1][3].axis("off")

    print(misc_data)

    # Color the cells in
    for i in range(len(misc_data)):
        table_row = i + 1
        base_value = float(misc_data[i][1])

        # Iterate over columns, skipping the first (textual) column
        for j in range(1, len(collabels)):
            cell = table[(table_row, j)]
            if j == 1:
                # Base cell (Training Data) gets green always
                color = plt.cm.RdYlGn(1.0)
                cell.set_facecolor(color)
            else:
                # Other cells
                cell_value = float(misc_data[i][j])
                diff = abs(cell_value - base_value)
                max_diff = max(0.00001,cell_value*0.25)
                color_factor = 1.0 - (min(max_diff,diff)/max_diff)

                # 1.0 = Green, 0.0 = Red
                color = plt.cm.RdYlGn(color_factor)
                cell.set_facecolor(color)

    # ---MISC PLOT SETTINGS -------------------------------------------------------------------------------------------
    plt.subplots_adjust(left=0.05, right=0.95, top=0.925, bottom=0.05)
    plt.suptitle(overview_name, fontsize=16)

    # --- SAVE AND SHOW PLOT ------------------------------------------------------------------------------------------
    if model_folder != "unknown":
        plt.savefig(MODELS_FOLDER / model_folder / (model_name[:-4] + "_overview.png"), dpi=120)

    if not dont_show:
        plt.show()

    return overall_grade

# --- DEBUG PLAYGROUND ------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    SHOW_EPOCH_SERIES = True
    SHOW_OVERVIEW = False

    model_folder = "52009_Sun_Yuyuko"
    model_name = "model.pth"  # Used for file name for savefig, thats all
    stats_file_paths = [str(DATA_FOLDER / "Replays_sun(yuyu)_ayu(remi)" /  "ALL_stats.csv"),
                        str(MODELS_FOLDER / model_folder / "model_e61_ALL_stats.csv"),
                        str(MODELS_FOLDER / model_folder / "model_e67_ALL_stats.csv"),
                        str(MODELS_FOLDER / model_folder / "model_e74_ALL_stats.csv"),
                        str(MODELS_FOLDER / model_folder / "model_e84_ALL_stats.csv")]

    if SHOW_OVERVIEW:
        overview(stats_file_paths=[str(DATA_FOLDER / "Replays_sun(yuyu)_ayu(remi)" /  "ALL_stats.csv"),str(MODELS_FOLDER / model_folder / "model_ALL_stats.csv")],
                 overview_name="Metrics", labels=["Training Data", "333371"], dont_show=False, model_folder=model_folder, model_name=model_name)

    if SHOW_EPOCH_SERIES:
        epoch_series_overview(model_folder=(MODELS_FOLDER / model_folder),
                              training_data_path=str(DATA_FOLDER / "Replays_sun(yuyu)_ayu(remi)" / "ALL_stats.csv"),
                              name=model_name)
