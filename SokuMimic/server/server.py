"""
Basic TCP Socket Server to interface with Hisoutensoku+TrainingMod.dll by PinkySmile/Gegel85
https://github.com/Gegel85/SokuAI

- Sets up connectivity with the game and the interface process.
- Contains and handles main game loop (!)

Parts of this code are heavily based on Code created by PinkySmile for their SokuAI Project:
https://github.com/PinkySmile/SokuAI/blob/07e863d1fac9a8ff7a6c360dadef598120764950/Training/AITrainerScriptPY/GameManager.py
"""
import pickle
import socket
import struct
import subprocess
import threading
import random
import time
import json
import sys

from SokuMimic.logger import set_logger, get_logger, BLUE
set_logger("SERVER", infocolor=BLUE)
logger = get_logger()

from SokuMimic.game.Game import Game
from SokuMimic.game.ActionHandler import ActionHandler
from SokuMimic.game.Character import Character, CHARACTERS_LIST, value_to_character
from SokuMimic.config_manager import MAIN_DIR, PARENT_DIR,MODELS_FOLDER,PROFILE_FOLDER_PATH
from SokuMimic.game.extract_cards_from_profile import parse_decks
from SokuMimic.replay_processing.meta_stats import load_meta_stats
from SokuMimic.statistics.StatCollector import StatCollector
from SokuMimic.statistics.neuron_activation_metrics import activation_stats, hook_to_forwards
from SokuMimic.statistics.save_stats import save_stats

OPCODE_HELLO = 0
OPCODE_GOODBYE = 1
OPCODE_SPEED = 2
OPCODE_DISPLAY = 3
OPCODE_SOUND = 4
OPCODE_START_GAME = 5
OPCODE_FAULT = 6
OPCODE_ERROR = 7
OPCODE_GAME_FRAME = 8
OPCODE_GAME_INPUTS = 9
OPCODE_GAME_CANCEL = 10
OPCODE_GAME_ENDED = 11
OPCODE_OK = 12
OPCODE_SET_HEALTH = 13
OPCODE_SET_POSITION = 14
OPCODE_SET_WEATHER = 15

errors = [
    "INVALID_OPCODE",
    "INVALID_PACKET",
    "INVALID_LEFT_DECK",
    "INVALID_LEFT_CHARACTER",
    "INVALID_LEFT_PALETTE",
    "INVALID_RIGHT_DECK",
    "INVALID_RIGHT_CHARACTER",
    "INVALID_RIGHT_PALETTE",
    "INVALID_MUSIC",
    "INVALID_STAGE",
    "INVALID_MAGIC",
    "HELLO_NOT_SENT",
    "STILL_PLAYING",
    "POSITION_OUT_OF_BOUND",
    "INVALID_HEALTH",
    "INVALID_WEATHER",
    "INVALID_WEATHER_TIME",
    "NOT_IN_GAME"
]

SERVER_PRINT_GAME_FRAME = False

SOKU_PATH = PARENT_DIR / "HISOUTENSOKU" / "Touhou 12.3 - Hisoutensoku" / "th123.exe"
SOKU_PORT = 10800


def init_interface():
    """
    Initialize connection with the interface process. Port used is 10801.
    Returns related socket data.
    """
    # Create Server Socket
    logger.info("INIT: Creating Interface Server Socket...")
    serv_sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
        proto=0
    )
    logger.info("INIT: Binding to 127.0.0.1:10801...")
    serv_sock.bind(('127.0.0.1', 10801))
    logger.info("INIT: Waiting for Interface to connect...")
    serv_sock.listen(1)

    client_sock, client_addr = serv_sock.accept()
    logger.info("INIT: New connection from " + str(client_addr))

    return serv_sock, client_sock, client_addr


def handle_character_argument(model_character, paras_used=None):
    VALID_CHARACTER_NAMES_LIST = ["REIMU", "MARISA", "SAKUYA", "ALICE", "PATCHOULI", "YOUMU", "REMILIA",
                                  "YUYUKO", "YUKARI", "SUIKA", "REISEN", "AYA", "KOMACHI", "IKU", "TENSHI",
                                  "SANAE", "CIRNO", "MEILING", "UTSUHO", "SUWAKO", "RANDOM",
                                  "TARGET_CHARACTER"]
    if model_character not in VALID_CHARACTER_NAMES_LIST:
        logger.error(f"{model_character} is not is not a valid character.")
        return -1
    elif model_character == "RANDOM":
        # Pick a random one. Does not use the in-game one since we need to know what character it is before the game starts.
        logger.info("RANDOM selected as character. The randomly chosen character is:")
        random_character_id = random.choice(CHARACTERS_LIST)
        random_character_name = value_to_character[random_character_id]
        character_id_to_use = random_character_id
        logger.info(f"{random_character_name} !!")
    elif model_character == "TARGET_CHARACTER":
        # Pick the one specified under "TARGET_CHARACTER" in the parameters_used.json file within the model folder
        target_character = paras_used["DATA_SETTINGS"]["TARGET_CHARACTERS"][0]
        character_id_to_use = Character[target_character].value
    else:
        # Pick the one specified
        character_id_to_use = Character[model_character].value
    return character_id_to_use

def get_setup_params(model_char_id, model_deck, opponent_char_id, opponent_deck, model_folder=None, model_name=None, inference_threshold=0.5,
                     model2_char_id=None, model2_deck=None, model2_folder=None, model2_name=None, inference_threshold2=0.5, gamemode=None):

    if gamemode in ("0", "1"):
        # In the gamemodes vsMODEL and vsCOM, the model takes up the LEFT slot.
        left_character = model_char_id
        left_deck = model_deck
        left_uses_model = True
        left_model_folder = model_folder
        left_model_name = model_name
        left_inference_threshold = inference_threshold

        # MODELvsMODEL Settings
        if gamemode == "0":
            right_character = model2_char_id
            right_deck = model2_deck
            right_uses_model = True
            right_model_folder = model2_folder
            right_model_name = model2_name
            right_inference_threshold = inference_threshold2
        else:
            right_character = opponent_char_id
            right_deck = opponent_deck
            right_uses_model = False
            right_model_folder = None
            right_model_name = None
            right_inference_threshold = None
    else:
        # In the gamemode vsPLAYER, the model takes up the RIGHT slot.
        left_character = opponent_char_id
        left_deck = opponent_deck
        left_uses_model = False
        left_model_folder = None
        left_model_name = None
        left_inference_threshold = None

        right_character = model_char_id
        right_deck = model_deck
        right_uses_model = True
        right_model_folder = model_folder
        right_model_name = model_name
        right_inference_threshold = inference_threshold

    # The model is Left Side if The gamemode is vsCOM or vsCODE, vsPLAYER has model right side.
    left_char_params = {
        "character": left_character,
        "palette": 0,
        "deck": left_deck,
        "uses_model": left_uses_model,
        "model_folder": left_model_folder,
        "model_name": left_model_name,
        "inference_threshold": left_inference_threshold}

    right_char_params = {
        "character": right_character,
        "palette": 1,
        "deck": right_deck,
        "uses_model": right_uses_model,
        "model_folder": right_model_folder,
        "model_name": right_model_name,
        "inference_threshold": right_inference_threshold}

    params = {
        "stage": random.randint(0, 19),
        "music": random.randint(0, 19),
        "left": left_char_params,
        "right": right_char_params
    }

    return params

def handle_model_parameters(model_folder, model_name, model_character, model_deck_rank, opponent_character, inf_threshold):
    r = {}

    # Model Folder Handling
    r["folder_path"] = MODELS_FOLDER / model_folder
    if not r["folder_path"].exists() or not r["folder_path"].is_dir():
        logger.error("Specified folder does not exist.")
        return -1

    # Load Paras Used
    parameters_used_path = r["folder_path"] / "parameters_used.json"
    with open(parameters_used_path, "r") as f:
        paras_used = json.load(f)
    r["paras_used"] = paras_used

    # Load meta stats for deck/MU info
    meta_stats_file = r["folder_path"] / "meta_stats.json"
    meta_stats_locked_and_loaded = load_meta_stats(meta_stats_file)
    r["meta_stats"] = meta_stats_locked_and_loaded

    # Model File Handling
    model_file_path = r["folder_path"] / model_name
    if not model_file_path.exists() or not model_file_path.is_file():
        logger.error("Specified model file does not exist.")
        return -1
    r["model_file_path"] = model_file_path

    # Model Character Handling
    character_id_to_use = handle_character_argument(model_character, paras_used)
    if character_id_to_use == -1:
        return -1
    r["character_id_to_use"] = character_id_to_use

    # Model Deck Handling
    if not isinstance(model_deck_rank, int):
        logger.error("Model Deck has to be a number (Rank of most used decks)")
        return -1
    # Dictionary of Decks used. Key is Deck, value is use amount.
    character_decks = meta_stats_locked_and_loaded[paras_used["DATA_SETTINGS"]["TARGET_NAMES"][0]][
        value_to_character[character_id_to_use]]["decks"]
    # Sort the dictionary items by use count in descending order.
    sorted_decks = sorted(character_decks.items(), key=lambda item: item[1], reverse=True)
    target_deck = sorted_decks[int(model_deck_rank - 1)]
    target_deck = list(target_deck[0])
    r["target_deck"] = target_deck

    # Opponent Character Handling
    if opponent_character is not None:
        if opponent_character == "MOST_EXPERIENCED":
            matchup_info = meta_stats_locked_and_loaded[paras_used["DATA_SETTINGS"]["TARGET_NAMES"][0]][
                value_to_character[character_id_to_use]]["matchups"]
            opponent_character_id_to_use = Character[matchup_info.most_common(1)[0][0]].value
        else:
            opponent_character_id_to_use = handle_character_argument(opponent_character, paras_used)
        if opponent_character_id_to_use == -1:
            return -1
        r["opponent_character_id_to_use"] = opponent_character_id_to_use

        # Opponent Deck Handling
        # Using the first deck we find in profilep1.pt for that character.
        # Should definitely communicate to players that they should stick to profilep1 as their profile.
        decks = parse_decks(profile_file_path=(PROFILE_FOLDER_PATH / "profile1p.pf"))
        opponent_deck = decks[opponent_character_id_to_use][0]
        r["opponent_deck"] = opponent_deck
    else:
        r["opponent_character_id_to_use"] = None
        r["opponent_deck"] = None

    # Inf. Threshold
    inference_threshold = float(inf_threshold)
    r["inference_threshold"] = inference_threshold

    return r

def listen_interface(interface_client_sock, gameInstance, monitor_sock, gamemode):
    """
    Handle commands and listen to the interface process.
    'Passes' data on from the interface to Hisoutensoku if the command requires it.
    Starts main game loop and initializes actionHandlers.
    """
    logger.info("LISTEN_CLIENT_INTERFACE: Starting to listen for " + str(interface_client_sock))

    while True:
        data = interface_client_sock.recv(2048)
        if not data:
            break
        logger.info("LISTEN_CLIENT_INTERFACE: Received data from Interface: " + str(data))

        # Pass data received to Hisoutensoku client
        packet = pickle.loads(data)
        command = packet[0]

        if command == "send":
            argument = packet[1][0]
            data = bytes.fromhex(argument)
            logger.info("[SEND]: Sending: " + str(data.hex()))
            gameInstance.client_sock.send(data)
            opcode = gameInstance.client_sock.recv(1)
            if opcode == OPCODE_ERROR:
                logger.error(f"Received ERROR: {errors[gameInstance.client_sock.recv(1)[0]]}")
            if opcode == OPCODE_OK:
                logger.info("Received OK")


        elif command == "start" or command == "evaluate":
            logger.info("RECEIVED: "+ str(packet[1]))

            # Parse
            model_folder = packet[1][0]
            model_name = packet[1][1]
            model_character = packet[1][2]
            model_deck_rank = packet[1][3]
            opponent_character = packet[1][4]
            inf_threshold = packet[1][5]
            result = handle_model_parameters(model_folder=model_folder, model_name=model_name,
                                             model_character=model_character, model_deck_rank=model_deck_rank,
                                             opponent_character=opponent_character, inf_threshold=inf_threshold)
            if result == -1:
                continue
            else:
                character_id_to_use = result["character_id_to_use"]
                target_deck = result["target_deck"]
                opponent_character_id_to_use = result["opponent_character_id_to_use"]
                opponent_deck = result["opponent_deck"]
                inference_threshold = result["inference_threshold"]
                paras_used = result["paras_used"]

            # Monitor
            monitor_status = bool(packet[1][6])

            if gamemode == "0":
                # Model 2 para handling
                start_index = 7
                if command == "evaluate":
                    start_index = 11

                model2_folder = packet[1][start_index]
                model2_name = packet[1][start_index+1]
                model2_character = packet[1][start_index+2]
                model2_deck_rank = packet[1][start_index+3]
                inf_threshold2 = packet[1][start_index+4]
                result2 = handle_model_parameters(model_folder=model2_folder, model_name=model2_name,
                                                 model_character=model2_character, model_deck_rank=model2_deck_rank,
                                                 opponent_character=None, inf_threshold=inf_threshold2)
                if result2 == -1:
                    continue
                else:
                    character_id_to_use2 = result2["character_id_to_use"]
                    target_deck2 = result2["target_deck"]
                    inference_threshold2 = result2["inference_threshold"]
            else:
                model2_folder = None
                model2_name = None
                model2_character = None
                model2_deck_rank = None
                inf_threshold2 = None
                character_id_to_use2 = None
                target_deck2 = None
                inference_threshold2 = None

            # Set Params
            params = get_setup_params(model_char_id=character_id_to_use, model_deck=target_deck,
                                      model_folder=model_folder, inference_threshold=inference_threshold,
                                      model_name=model_name,
                                      # Opponent stuff
                                      opponent_char_id=opponent_character_id_to_use, opponent_deck=opponent_deck,
                                      # 2nd Model for ModelvsModel
                                      model2_char_id=character_id_to_use2, model2_deck=target_deck2,
                                      model2_folder=model2_folder, model2_name= model2_name,
                                      inference_threshold2=inference_threshold2,
                                      # Gamemode
                                      gamemode=gamemode)

            game_count = 1 # Default
            if command == "evaluate": # --- EVAL EXCLUSIVE ARGS -------------------------------------------------------
                game_count = int(packet[1][7])
                tps = int(packet[1][8])
                display = bool(packet[1][9])
                volume = int(packet[1][10])

                # Setting TPS
                tps_packet = struct.pack('<BI', OPCODE_SPEED, tps)
                gameInstance.client_sock.send(tps_packet)
                response = gameInstance.client_sock.recv(1)
                if response == OPCODE_ERROR:
                    logger.error("Failed setting game TPS, received ERROR: "+str(errors[gameInstance.client_sock.recv(1)[0]]))

                # Setting Display
                display_packet = struct.pack('<B?', OPCODE_DISPLAY, display)
                gameInstance.client_sock.send(display_packet)
                response = gameInstance.client_sock.recv(1)
                if response == OPCODE_ERROR:
                    logger.error("Failed setting display, received ERROR: "+str(errors[gameInstance.client_sock.recv(1)[0]]))

                # Setting Volume
                volume_packet = struct.pack('<BBB', OPCODE_SOUND, volume, volume)
                gameInstance.client_sock.send(volume_packet)
                response = gameInstance.client_sock.recv(1)
                if response == OPCODE_ERROR:
                    logger.error("Failed setting volume, received ERROR: "+str(errors[gameInstance.client_sock.recv(1)[0]]))

            current_game_number = 0

            if command == "evaluate":
                stat_collector = StatCollector(model_folder=model_folder, model_name=model_name)
            else:
                stat_collector = None

            while current_game_number < game_count:
                if command == "evaluate":
                    logger.info("Starting Game...")

                if stat_collector is not None:
                    stat_collector.new_game_setup()

                result = start_game(params, stat_collector=stat_collector,monitor_sock=monitor_sock, monitor_status=monitor_status)

                if command == "evaluate":
                    logger.info(f"Waiting for game {current_game_number} to finish...")
                    result.join()

                if command == "evaluate":
                    logger.info(f"Game {current_game_number} finished!")

                current_game_number += 1
                time.sleep(1)
                if opponent_character == "RANDOM":
                    # Reroll character in case opponent is random (Only Relevant for Auto-Eval)
                    opponent_character_id_to_use = handle_character_argument(opponent_character, paras_used)
                    decks = parse_decks(profile_file_path=(PROFILE_FOLDER_PATH / "profile1p.pf"))
                    opponent_deck = decks[opponent_character_id_to_use][0]
                    params["right"]["character"] = opponent_character_id_to_use
                    params["right"]["deck"] = opponent_deck

            if command == "evaluate":
                logger.info("All games successfully played.")

            if stat_collector is not None:
                logger.info("Saving collected stats...")
                save_stats(stat_collector=stat_collector, save_folder=(MODELS_FOLDER / model_folder),
                           file_prefix=str(model_name[:-4] + "_"))
                logger.info("Saving neuron activation metrics...")
                activation_stats(save_folder=MODELS_FOLDER / model_folder)


def start_game(params, stat_collector=None, monitor_sock=None, monitor_status=True):
    # Start game
    logger.info(f"START_GAME PARAMS: {params}")

    response = gameInstance.start_game(params)
    if response == OPCODE_OK:
        # Create ActionHandler with the params that were used to start the game
        actionHandlerLeft = ActionHandler(char=params["left"]["character"], palette=params["left"]["palette"],
                                          deck=params["left"]["deck"], opponent_char=params["right"]["character"],
                                          has_model=params["left"]["uses_model"], target_side="left",
                                          model_folder=params["left"]["model_folder"], model_name=params["left"]["model_name"], use_train_config=False,
                                          inference_threshold=params["left"]["inference_threshold"], monitor_status=monitor_status)
        actionHandlerRight = ActionHandler(params["right"]["character"], params["right"]["palette"],
                                           params["right"]["deck"], opponent_char=params["left"]["character"],
                                           has_model=params["right"]["uses_model"], target_side="right",
                                           model_folder=params["right"]["model_folder"], model_name=params["right"]["model_name"], use_train_config=False,
                                           inference_threshold=params["right"]["inference_threshold"], monitor_status=monitor_status)

        # Hook for neuron activation metrics
        if stat_collector is not None:
            if actionHandlerLeft.model is not None:
                hook_to_forwards(actionHandlerLeft.model)
            if actionHandlerRight.model is not None:
                hook_to_forwards(actionHandlerRight.model)

        # If this worked out, start the game_loop on a different thread.
        game_loop_thread = threading.Thread(target=game_loop, args=(gameInstance, actionHandlerLeft,
                                                                    actionHandlerRight, stat_collector, monitor_sock, monitor_status), daemon=True)
        game_loop_thread.start()
        return game_loop_thread
    if response == OPCODE_ERROR:
        logger.error("start_game FAILED, received Error: "+str(errors[gameInstance.client_sock.recv(1)[0]]))


def game_loop(gameInstance, actionHandlerLeft, actionHandlerRight, stat_collector=None, monitor_sock=None, monitor_status=True):
    """
    Function that handles the main game loop.
    Receives a game frame, sends an action, etc.
    left_inputs and right_inputs as a secondary list could be used in the future for input_delay simulation,
    see AITrainerScriptPY/GameManager run_once() for reference.
    """
    logger.info("GAME_LOOP: Initiating game_loop...")
    left_inputs = []
    right_inputs = []
    frame_counter = 0

    while True:
        # Receive game frame
        frame = gameInstance.recv_game_frame()  # Game frame with Python Values {left,right,weather...}

        # Check if frame is invalid (Game ended, crashed etc.)
        if type(frame) is tuple:
            if stat_collector is not None:
                stat_collector.winner[stat_collector.current_game_number] = frame[0]
                stat_collector.scores[stat_collector.current_game_number] = (frame[1], frame[2])
            logger.info("GAME HAS ENDED! TERMINATING GAME_LOOP THREAD...")
            break

        # Map game frame
        frame_mapped = gameInstance.map_game_frame(frame)

        # Determine Input to perform
        model_button_inputs = -1
        if actionHandlerLeft.model is not None:
            model_output = actionHandlerLeft.get_model_inputs(frame_mapped)
            model_button_inputs = model_output["input"]
            left_inputs.append(model_button_inputs)
        else:
            left_inputs.append(actionHandlerLeft.get_random_inputs(frame["left"]))

        if actionHandlerRight.model is not None:
            model_output = actionHandlerRight.get_model_inputs(frame_mapped)
            model_button_inputs = model_output["input"]
            right_inputs.append(model_button_inputs)
        else:
            right_inputs.append(actionHandlerRight.get_random_inputs(frame["right"]))

        # Monitor
        if monitor_status and (monitor_sock is not None):
            packet = pickle.dumps((model_output["soft_preds"], model_output["expert_label"], model_output["seq_num"], model_output["forward_time"]))
            monitor_sock.sendall(packet)

        # Statistics (Only enabled during evaluate)
        if stat_collector is not None:
            # Advance Tick Counter
            stat_collector.ticks_per_game[stat_collector.current_game_number] += 1
            # Pass game frame for processing
            stat_collector.process_game_frame(game_frame=frame_mapped, button_inputs=model_button_inputs)

        left_input = left_inputs.pop(0)
        right_input = right_inputs.pop(0)

        # Pass inputs to Hisoutensoku
        gameInstance.tick({
            "left": left_input,
            "right": right_input,
        })

        frame_counter += 1


if __name__ == "__main__":
    gamemode = sys.argv[1]

    logger.info("LAUNCHING SERVER...")

    # Launch Hisoutensoku w/ TrainingMod
    port = str(SOKU_PORT)
    path = str(SOKU_PATH)
    soku = subprocess.Popen(path + " " + port, stdout=subprocess.PIPE)

    # Setup Hisoutensoku
    gameInstance = Game()
    gameInstance.init()

    # Setup Model Monitor
    # Start Monitor Process
    monitor_path = MAIN_DIR / "monitor" / "monitor.py"
    monitor = subprocess.Popen([sys.executable, str(monitor_path)])
    # Connect to monitor
    time.sleep(1)
    monitor_sock = socket.create_connection(('127.0.0.1', '10802'))

    # Setup Interface Connection (On THIS thread - also keeps it alive!)
    interface_socket_data = init_interface()
    interface_client_sock = interface_socket_data[1]
    listen_interface(interface_client_sock, gameInstance, monitor_sock, gamemode=gamemode)
