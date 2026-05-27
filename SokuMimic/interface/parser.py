"""
CLI Command Parser used in association with the interface.
"""

import argparse
import pickle
import shlex

def default_parser_arguments(parser, gamemode, monitor_default=1):
    model_parser_arguments(parser)

    # In Model vs. Model, models play their characters, and character cannot be chosen. This argument is ignored.
    parser.add_argument("--opponent_character", default="MOST_EXPERIENCED", help="Name of character the opponent should play (default: MOST_EXPERIENCED)")

    # Monitor only checks one model (Left one).
    parser.add_argument("--monitor", type=int, default=monitor_default, help="If the Monitor should be active")

    # 2nd Model for model vs. model
    if gamemode == "0":
        model_parser_arguments(parser, suffix="2")
    return parser

def model_parser_arguments(parser, suffix=""):
    parser.add_argument(f"--model{suffix}_folder", required=True, help="Folder containing the model")
    parser.add_argument(f"--model{suffix}_name", required=True, help="Model file name")
    parser.add_argument(f"--model{suffix}_character", default="TARGET_CHARACTER", help="Name of character the model should play (default: TARGET_CHARACTER)")
    parser.add_argument(f"--model{suffix}_deck", type=int, default=1, help="Deck number model should use, number represents rank of most used (default: 1)")
    parser.add_argument(f"--inf_threshold{suffix}", type=float, default=0.5, help="Inference threshold (default: 0.5)")

def create_parser(gamemode):
    parser = argparse.ArgumentParser(add_help=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- START SUBPARSER ---------------------------------------------------------------------------------------------
    start_parser = subparsers.add_parser("start", help="Start a game with the model.")
    default_parser_arguments(start_parser, gamemode)

    # --- EVALUATE SUBPARSER ------------------------------------------------------------------------------------------
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the model")
    default_parser_arguments(eval_parser, gamemode, monitor_default=0)
    # Eval exclusive commands
    eval_parser.add_argument("--game_count", type=int, default=10, help="Number of games (default: 10)")
    eval_parser.add_argument("--tps", type=int, default=9999, help="Ticks per second (default: 9999)")
    eval_parser.add_argument("--display", type=int, default=1, help="Display flag (default: 1)")
    eval_parser.add_argument("--volume", type=int, default=1, help="Volume (default: 1)")

    # --- SEND SUBPARSER ----------------------------------------------------------------------------------------------
    send_parser = subparsers.add_parser("send", help="Send a hex string")
    send_parser.add_argument("--hex_string", required=True, help="Hex string to send")

    # --- CANCEL SUBPARSER --------------------------------------------------------------------------------------------
    subparsers.add_parser("cancel", help="Cancel the current operation")

    # --- HELP SUBPARSER ----------------------------------------------------------------------------------------------
    subparsers.add_parser("help", help="Display help information")

    # --- QUIT/EXIT ---------------------------------------------------------------------------------------------------
    subparsers.add_parser("quit", help="Quit the application")
    subparsers.add_parser("exit", help="Exit the application")

    return parser

def get_parsed_defaults(parsed):
    return [parsed.model_folder, parsed.model_name, parsed.model_character, parsed.model_deck, parsed.opponent_character, parsed.inf_threshold, parsed.monitor]

def parse_input(input_string, client_socket_interface, parser, gamemode):
    if not input_string.strip():
        return
    # Tokenize input
    args = shlex.split(input_string)
    try:
        parsed = parser.parse_args(args)
    except SystemExit:
        return

    # --- HELP ------------------------------------------------------------------------------------------------
    if parsed.command == "help":
        display_help()

    # --- START -----------------------------------------------------------------------------------------------
    elif parsed.command == "start":
        argument_list = get_parsed_defaults(parsed)
        if gamemode == "0":
            argument_list.extend([parsed.model2_folder, parsed.model2_name, parsed.model2_character, parsed.model2_deck, parsed.inf_threshold2])

        packet = pickle.dumps(("start", argument_list))
        client_socket_interface.sendall(packet)

    # --- EVALUATE --------------------------------------------------------------------------------------------
    elif parsed.command == "evaluate":
        argument_list = get_parsed_defaults(parsed)
        argument_list.extend([parsed.game_count, parsed.tps, parsed.display, parsed.volume])
        if gamemode == "0":
            argument_list.extend([parsed.model2_folder, parsed.model2_name, parsed.model2_character, parsed.model2_deck,parsed.inf_threshold2])

        packet = pickle.dumps((
            "evaluate", argument_list
        ))
        client_socket_interface.sendall(packet)

    # --- SEND ------------------------------------------------------------------------------------------------
    elif parsed.command == "send":
        if len(parsed.hex_string) % 2 != 0:
            print("ERROR: Invalid Hex Input")
        else:
            packet = pickle.dumps(("send", [parsed.hex_string]))
            client_socket_interface.sendall(packet)

    # --- CANCEL ----------------------------------------------------------------------------------------------
    elif parsed.command == "cancel":
        packet = pickle.dumps(("send", ["0A"]))
        client_socket_interface.sendall(packet)

    # --- QUIT ------------------------------------------------------------------------------------------------
    elif parsed.command in ("quit", "exit"):
        client_socket_interface.close()
        exit()

    else:
        print("ERROR: Unknown command.")

def display_help():
    print("All packets are formed of a single byte of opcode followed by opcode specific data.")
    print("All numbers are stored in little endian, LSBF.")
    print("Expected Input Format: [ACTION] [ARGUMENT]")
    print("COMMANDS: ")
    print("  evaluate --model_folder MODELDIR [--model_name NAME] [--inf_threshold THRESH] [--game_count COUNT] [--tps TPS] [--display DISPLAY] [--volume VOL]: Starts an evaluation of the model by running multiple games and collecting data.")
    print("  start --model_folder MODELDIR [--model_name NAME] [--inf_threshold THRESH] [--model_character CHARNAME] [--MODEL_DECK_RANK RANK] [--opponent_character CHARNAME]: Initiates the game with the specified model.")
    print("  send --hex_string HEX: Sends an arbitrary byte packet to the client. Omit the 0x at the start. EXAMPLE: send --hex_string 002A9D6EF5 (Hello(0x00) + Hello Keyword)")
    print("  cancel: (Tries) to cancel whatever is running at the moment.")
    print("  quit/exit: Closes Hisoutensoku and Server.")
    print("  help: Displays commands and input format.")