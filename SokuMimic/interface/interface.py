"""
CLI Process for entering commands.
"Main" Script that launches everything and is also interfaced with using the CL.
Has a Pipe connection with the server and the other way around.
"""
from SokuMimic.logger import set_logger, get_logger, GREEN

set_logger("INTERFACE", infocolor=GREEN)
logger = get_logger()

import socket
import sys
import time

from SokuMimic.interface.GUI import main_GUI
from SokuMimic.interface.parser import create_parser, parse_input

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

def connect_to_server():
    # Connect to Server
    logger.info("LAUNCHING INTERFACE...")
    logger.info("Connecting to Server...")
    not_connected = True
    client_socket_interface = -1
    while not_connected:
        try:
            client_socket_interface = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket_interface.connect(('127.0.0.1', 10801))
            not_connected = False
        except ConnectionRefusedError:
            logger.warning("Failed to connect to Server. Retrying...")
            time.sleep(0.5)
    logger.info("Successfully connected!")
    return client_socket_interface

def main(client_socket_interface, gamemode):
    # Enter Command Line Zone
    print("-------------------------------")
    print("| SOKU TRAINING MOD INTERFACE |")
    print("-------------------------------")
    print("Type 'help' for an overview of all commands.")

    parser = create_parser(gamemode)

    while True:
        try:
            input_string = input(">> ")
            parse_input(input_string=input_string, parser=parser, client_socket_interface=client_socket_interface, gamemode=gamemode)

        except KeyboardInterrupt:
            logger.info("\nExiting...")
            client_socket_interface.close()
            exit()

if __name__ == "__main__":
    client_socket_interface = connect_to_server()
    # If called with "nogui" argument, launch CLI version. Otherwise, GUI one.
    gamemode = sys.argv[1]
    if len(sys.argv) > 2 and (sys.argv[2] == "nogui"):
        main(client_socket_interface, gamemode)
    else:
        main_GUI(client_socket_interface, gamemode)

