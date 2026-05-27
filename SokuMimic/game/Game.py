"""
Class that manages the Game instance.
Sends and receives information from it.

Parts of this code are heavily based on Code created by PinkySmile for their SokuAI Project:
https://github.com/PinkySmile/SokuAI/blob/07e863d1fac9a8ff7a6c360dadef598120764950/Training/AITrainerScriptPY/GameInstance.py
"""

import socket
import struct

from SokuMimic.logger import get_logger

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

CHARACTER_STATE_STRUCT = struct.Struct('<b2ffffHHHHIHH?HBHHHHHB5sH15sBHHHHHHHHHHHB')
WEATHER_STRUCT = struct.Struct('<IIH')
OBJ_STRUCT = struct.Struct('<bffffHI')

logger = get_logger()

def unpack_character_state(packet):
    return CHARACTER_STATE_STRUCT.unpack(packet)


def bytestring_to_bits_tuple(data):
    return tuple(bool(byte & (1 << i)) for byte in data for i in range(7, -1, -1))


class Game:
    serv_sock = None
    client_sock = None
    client_addr = None
    state_elems_names = [
        "direction",
        "opponentRelativePos.x",
        "opponentRelativePos.y",
        "distToLeftCorner",
        "distToRightCorner",
        "distToGround",
        "action",  # these are game actions as in Actions.hpp, e.g. ACTION_IBUKI_GOURD, ACTION_HANGEKI etc.
        "actionBlockId",
        "animationCounter",
        "animationSubFrame",
        "frameCount",
        "comboDamage",
        "comboLimit",
        "airBorne",
        "hp",
        "airDashCount",
        "spirit",
        "maxSpirit",
        "untech",
        "healingCharm",
        "swordOfRapture",
        "score",
        "hand",
        "cardGauge",
        "skills",
        "fanLevel",
        "dropInvulTimeLeft",
        "superArmorTimeLeft",
        "superArmorHp",
        "milleniumVampireTimeLeft",
        "philosoferStoneTimeLeft",
        "sakuyasWorldTimeLeft",
        "privateSquareTimeLeft",
        "orreriesTimeLeft",
        "mppTimeLeft",
        "kanakoCooldown",
        "suwakoCooldown",
        "objectCount"
    ]
    obj_elem_names = [
        "direction",
        "ownerRelPos.x",
        "ownerRelPos.y",
        "ownerOppRelPos.x",
        "ownerOppRelPos.y",
        "action",
        "image",
    ]
    weather_elem_name = [
        "displayed",
        "active",
        "timer"
    ]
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

    def init(self, port=10800):
        # Create Server Socket
        logger.info("INIT: Creating Hisoutensoku Server Socket...")
        self.serv_sock = socket.socket(
            socket.AF_INET,  # Protocol Family = Internet (INET)
            socket.SOCK_STREAM,  # Socket Type = Stream (TCP)
            proto=0  # Set to default protocol ID (For TCP, IP)
        )

        # TrainingMod establishes connection with localhost, so bind to it
        logger.info("INIT: Binding to 127.0.0.1:10800...")
        self.serv_sock.bind(('127.0.0.1', port))
        logger.info("INIT: Waiting for Hisoutensoku to connect...")
        self.serv_sock.listen(1)  # Server Socket set to listening mode

        # Wait for TrainingMod.dll to establish connection, blocks further progress
        # Accept new connection
        self.client_sock, self.client_addr = self.serv_sock.accept()
        logger.info("INIT: New connection from " + str(self.client_addr))

        # Send HELLO Magic Number
        logger.info("INIT: Sending HELLO...")
        hello_message = b'\x00\x2A\x9D\x6E\xF5'
        self.client_sock.send(hello_message)
        response = self.client_sock.recv(6)

    def tick(self, inputs):
        l = inputs["left"]
        r = inputs["right"]
        left = ((l["A"] & 1) << 0) | \
               ((l["B"] & 1) << 1) | \
               ((l["C"] & 1) << 2) | \
               ((l["D"] & 1) << 3) | \
               ((l["SC"] & 1) << 4) | \
               ((l["SW"] & 1) << 5) | \
               ((((l["H"] > 0) - (l["H"] < 0)) & 3) << 6) | \
               ((((l["V"] > 0) - (l["V"] < 0)) & 3) << 8)
        right = ((r["A"] & 1) << 0) | \
                ((r["B"] & 1) << 1) | \
                ((r["C"] & 1) << 2) | \
                ((r["D"] & 1) << 3) | \
                ((r["SC"] & 1) << 4) | \
                ((r["SW"] & 1) << 5) | \
                ((((r["H"] > 0) - (r["H"] < 0)) & 3) << 6) | \
                ((((r["V"] > 0) - (r["V"] < 0)) & 3) << 8)
        self.client_sock.send(struct.pack('<BHH', OPCODE_GAME_INPUTS, left, right))

    def recv_game_frame(self, file=None):
        """
        Receives and parses the game frame.
        Returns a map with the data parsed as a tuple of python values.
        If file is passed, parses the information directly instead of using the socket, and also checks for inputs.
        """
        if file is None:
            sock = self.client_sock
            opcode = sock.recv(1)
            op = opcode[0]
            if op == OPCODE_GAME_ENDED:
                info = sock.recv(3)
                winner, left_score, right_score = info[0], info[1], info[2]
                logger.info(f"{winner} won with a score of {left_score} - {right_score} !")
                return winner, left_score, right_score  # Simply send a tuple to differentiate :thumbsup:
            if op == OPCODE_ERROR:
                error_code = sock.recv(1)[0]
                logger.info("Game has responded with ERROR: "+str(self.errors[error_code]))
            if op != OPCODE_GAME_FRAME:
                logger.info("Game has responded with a packet of malformed size (No Game Frame Opcode)")
            received_data = sock.recv(206)
            if len(received_data) != 206:
                logger.info("Game has responded with a packet of malformed size: "+str(received_data))
            left_inputs = -1
            right_inputs = -1
        else:
            # If we read from a .state file, inputs are included. These need to be cut-out separately and then
            # removed from the bytestring so the rest of the operations work as normal.
            received_data = file.read(210)
            if len(received_data) != 210:
                return -1
            left_inputs = bytestring_to_bits_tuple(received_data[97:99])
            right_inputs = bytestring_to_bits_tuple(received_data[197:199])
            received_data = received_data[:97] + received_data[99:197] + received_data[199:]

        # Memoryview technology to avoid slicing overhead
        view = memoryview(received_data)

        left_state = CHARACTER_STATE_STRUCT.unpack_from(view, 0)
        right_state = CHARACTER_STATE_STRUCT.unpack_from(view, 98)
        weather = WEATHER_STRUCT.unpack_from(view, 196)

        result = {
            "left": left_state,
            "right": right_state,
            "weather": weather,
            "left_objs": [],
            "right_objs": [],
            "left_inputs": left_inputs,
            "right_inputs": right_inputs
        }

        reader = self.client_sock.recv if file is None else file.read

        left_obj_count = left_state[-1]
        right_obj_count = right_state[-1]

        # Use list comprehension with the precompiled OBJ_STRUCT to process object data.
        result["left_objs"] = [OBJ_STRUCT.unpack(reader(23)) for _ in range(left_obj_count)]
        result["right_objs"] = [OBJ_STRUCT.unpack(reader(23)) for _ in range(right_obj_count)]

        return result

    def map_game_frame(self, game_frame_python_values):
        result = {
            "left": dict(zip(self.state_elems_names, game_frame_python_values['left'])),
            "right": dict(zip(self.state_elems_names, game_frame_python_values['right'])),
            "weather": dict(zip(self.weather_elem_name, game_frame_python_values['weather'])),
            "left_objs": [dict(zip(self.obj_elem_names, i)) for i in game_frame_python_values['left_objs']],
            "right_objs": [dict(zip(self.obj_elem_names, i)) for i in game_frame_python_values['right_objs']]
        }
        return result

    def start_game(self, params):
        """
        Format explanation:
        < = Specify Endianness of entire byestring, here it's little endian
        B = Python Integer -> Unsigned char C-Type (1 Byte)
        I = Python Integer -> Unsigned int C-Type (4 Bytes)
        Ns = Python bytes -> char[] C-Type (Typically with N before, maps a single N-byte string to or from a single Python string, pads)
        Number before any of these: Repeat shorthand OR length of byte string in the case of s
        """
        packet = struct.pack(
            '<BBBI20sB32sI20sB32s',
            OPCODE_START_GAME,  # B (1 Byte)
            params["stage"],  # B (1 Byte)
            params["music"],  # B (1 Byte)
            params["left"]["character"],  # I (Character ID, 4 Bytes)
            bytes(params["left"]["deck"]),  # 20s (Map 20-Byte deck string to char[], 20 Bytes)
            params["left"]["palette"],  # B (1 Byte)
            bytes("Alice", 'utf-8'),  # P1 Name (32 Byte)
            params["right"]["character"],  # I (Character ID, 4 Bytes)
            bytes(params["right"]["deck"]),  # 20s (Map 20-Byte deck string to char[], 20 Bytes)
            params["right"]["palette"],  # B (1 Byte)
            bytes("Bob", 'utf-8')  # P2 Name (32 Byte)
        )
        self.client_sock.send(packet)
        response = self.client_sock.recv(1)[0]  # Even if we dont check this for now, still need to do this to clear
        return response
