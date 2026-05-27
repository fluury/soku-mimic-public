"""
Class to determine what Actions and Inputs a character should take.
Holds a record of all actions and associated action_buffers, as well as a list of buffered inputs.
Key class during inference to get Model inputs.

Parts of this code are heavily based on Code created by PinkySmile for their SokuAI Project:
https://github.com/PinkySmile/SokuAI/blob/07e863d1fac9a8ff7a6c360dadef598120764950/Training/AITrainerScriptPY/BaseAI.py
"""
import random
from contextlib import nullcontext

import torch
import time
from torch.amp import autocast

from SokuMimic.logger import get_logger

logger = get_logger()

from SokuMimic.config_manager import get_config, load_config, DEVICE, MODELDATA_DIR, MAIN_DIR, set_device
from SokuMimic.data_processing.utils import tensorfy_samples, move_to_device
from SokuMimic.model.model import get_model
from SokuMimic.data_processing.feature_engineering import game_frame_feature_engineer
from SokuMimic.data_processing.tagging import tag_sequence_most_recent
from SokuMimic.data_processing.Tags import VALUE_TO_NAME
from pathlib import Path

ACTIONHANDLER_PRINT_RECEIVED_NUM_REP = False
ACTIONHANDLER_PRINT_MODEL_OUTPUT_LOGITS = False
ACTIONHANDLER_PRINT_MODEL_OUTPUT_BUTTONS = False

MODEL_DIRECTORY = MODELDATA_DIR / "models"

class ActionHandler:
    DOWN = 1
    UP = -1
    BACK = -1
    FRONT = 1
    NEUTRAL = 0
    EMPTY = {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
    buffered_input = []
    actions = [
        "nothing",
        "forward",
        "backward",
        "block_low",
        "forward_jump",
        "backward_jump",
        "neutral_jump",
        "forward_highjump",
        "backward_highjump",
        "neutral_highjump",
        "forward_dash",
        "backward_dash",
        "forward_fly",
        "backward_fly",
        "switch_to_card_1",
        "switch_to_card_2",
        "switch_to_card_3",
        "switch_to_card_4",
        "use_current_card",
        "upgrade_skillcard",
        "be1",
        "be2",
        "be4",
        "be6",
        "1a",
        "2a",
        "3a",
        "4a",
        "5a",
        "6a",
        "8a",
        "66a",
        "2b",
        "3b",
        "4b",
        "5b",
        "6b",
        "66b",
        "1c",
        "2c",
        "3c",
        "4c",
        "5c",
        "6c",
        "66c",
        "236b",
        "236c",
        "623b",
        "623c",
        "214b",
        "214c",
        "421b",
        "421c",
        "22b",
        "22c",
    ]
    actions_buffers = {
        "1a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN}
        ],
        "2a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN}
        ],
        "3a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN}
        ],
        "4a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL}
        ],
        "5a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
        ],
        "6a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL}
        ],
        "8a": [
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
        ],
        "66a": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": True, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "2b": [
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN}
        ],
        "3b": [
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN}
        ],
        "4b": [
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL}
        ],
        "5b": [
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
        ],
        "6b": [
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL}
        ],
        "66b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "1c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN}
        ],
        "2c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN}
        ],
        "3c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN}
        ],
        "4c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL}
        ],
        "5c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
        ],
        "6c": [
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL}
        ],
        "66c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "236b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN},
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "236c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN},
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "623b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN},
        ],
        "623c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": FRONT, "V": DOWN},
        ],
        "214b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN},
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
        ],
        "214c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN},
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
        ],
        "421b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN},
        ],
        "421c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN},
        ],
        "22b": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            EMPTY,
            {"A": False, "B": True, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
        ],
        "22c": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            EMPTY,
            {"A": False, "B": False, "C": True, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
        ],
        "nothing": [EMPTY],
        "forward": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL}
        ],
        "backward": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL}
        ],
        "block_low": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN}
        ],
        "forward_jump": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": UP}
        ],
        "backward_jump": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": UP}
        ],
        "neutral_jump": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": UP}
        ],
        "forward_highjump": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": FRONT, "V": UP}
        ],
        "backward_highjump": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": UP}
        ],
        "neutral_highjump": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": NEUTRAL, "V": UP}
        ],
        "forward_dash": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "backward_dash": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
        ],
        "forward_fly": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL}
        ],
        "backward_fly": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL}
        ],
        "be1": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": DOWN},
        ],
        "be2": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": NEUTRAL, "V": DOWN},
        ],
        "be4": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": BACK, "V": NEUTRAL},
        ],
        "be6": [
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
            {"A": False, "B": False, "C": False, "D": True, "SC": False, "SW": False, "H": FRONT, "V": NEUTRAL},
        ],
        "switch_to_card_1": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
        ],
        "switch_to_card_2": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
        ],
        "switch_to_card_3": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
        ],
        "switch_to_card_4": [
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
            EMPTY,
            {"A": False, "B": False, "C": False, "D": False, "SC": False, "SW": True, "H": NEUTRAL, "V": NEUTRAL},
        ],
        "use_current_card": [
            {"A": False, "B": False, "C": False, "D": False, "SC": True, "SW": False, "H": NEUTRAL, "V": NEUTRAL}
        ],
        "upgrade_skillcard": [
            {"A": False, "B": False, "C": False, "D": False, "SC": True, "SW": False, "H": BACK, "V": NEUTRAL}
        ]
    }

    # ---------------
    # |    INIT     | -------------------------------------------------------------------------------------------------
    # ---------------
    def __init__(self, char, palette, deck, opponent_char, has_model=True, model_folder=None,
                 model_name="model.pth", use_train_config=False, inference_threshold=0.5,
                 target_side="left", monitor_status=False):

        # Gameplay
        self.chr = char
        self.opp_chr =opponent_char
        self.palette = palette
        self.deck = deck
        self.target_side = target_side

        # Model
        self.inference_threshold = inference_threshold
        self.model = None
        self.scale_variables = -1
        self.standard_scale_paras = -1

        self.config = None

        self.frame_sequence = []
        self.input_sequence = []
        self.used_expert_head = "NONE"
        self.prev_frame = None
        self.prev_inputs = None
        self.pass_encoder_state_counter = 0
        self.last_tags = None

        self.monitor_enabled = False

        # --- MODEL SET -----------------------------------------------------------------------------------------------
        if has_model:
            if model_name is None:
                logger.error("ERROR: Please provide Model name for ActionHandler! Aborting...")
                exit()
            else:
                self.config = get_config()
                if self.config["INFERENCE_SETTINGS"]["FORCE_CPU_DEVICE"]:
                    logger.info("FORCING CPU DEVICE...")
                    set_device("cpu")

                self.encoder_reuse_hidden = True # Forces the model encoder to repeatedly reuse encoder hidden state

                logger.info("MODEL_DIRECTORY:"+str(MODEL_DIRECTORY))
                logger.info("model_folder:"+str(model_folder))

                config = MODEL_DIRECTORY / model_folder / "parameters_used.json"
                if use_train_config:
                    config = Path(MAIN_DIR / "train_config.json")

                # Create/Load the actual model
                self.model = get_model(device=DEVICE, use_existing=True, remember_last_shared_out=True, encoder_reuse_hidden=self.encoder_reuse_hidden,
                                             model_folder_name=model_folder, model_name=model_name, config_path=config)

                # Load model-associated standard scale/misc variables
                loaded_checkpoint = torch.load(f=str(MODEL_DIRECTORY / model_folder / model_name), weights_only=False, map_location=torch.device(DEVICE))
                self.standard_scale_paras = loaded_checkpoint["scaler_state_dict"]
                load_config(config)
                self.scale_mean = torch.tensor(self.standard_scale_paras["mean"], dtype=torch.float32).view(1, 1, -1)
                self.scale_scale = torch.tensor(self.standard_scale_paras["scale"], dtype=torch.float32).view(1, 1, -1)

                logger.info(f"MODEL SANITY CHECK: target_side={str(self.target_side)}, chr={self.chr}, opp_chr={self.opp_chr}")

                # Load some model-related hyperparameters
                self.DATA_SEQUENCE_LENGTH = self.config["DATA_SETTINGS"]["DATA_SEQUENCE_LENGTH"]
                self.PREDICTION_LENGTH = self.config["MODEL_SETTINGS"]["PREDICTION_SEQUENCE_LENGTH"]
                self.USE_MIXED_PREDICTION = self.config["TRAINING_SETTINGS"]["USE_MIXED_PRECISION"]
                self.monitor_enabled = monitor_status

    # ---------------------------
    # |    GET_MODEL_INPUTS     | -------------------------------------------------------------------------------------
    # ---------------------------
    def get_model_inputs(self, game_frame_mapped):
        """
        Consults the model for inputs.
        Expected input is the "raw" Python values map values, straight from recv_game_frame.
        """
        # --- Convert mapped game frame to feature-engineered, sorted dict --------------------------------------------
        processed_frame = game_frame_feature_engineer(game_frame_mapped, target_side=self.target_side, prev_frame_info=self.prev_frame, button_inputs=self.prev_inputs)
        feature_dict = processed_frame
        self.prev_frame = processed_frame

        self.frame_sequence = [feature_dict]

        # --- Consult the model ---------------------------------------------------------------------------------------
        pass_encoder_state = False
        if self.pass_encoder_state_counter <= 0:
            pass_encoder_state = True
            self.pass_encoder_state_counter = self.PREDICTION_LENGTH

        self.model.eval()
        context = autocast(device_type=DEVICE) if self.USE_MIXED_PREDICTION else nullcontext()
        elapsed_ms = -1
        with torch.inference_mode(), context:
            # --- TAG FRAME ------------------------------------------------------------------------------------
            sequence_tags = tag_sequence_most_recent(self.frame_sequence)

            # --- MODEL INPUT -------------------------------------------------------------------------------------
            dummy_dict = {
                "feature_seq": self.frame_sequence,
                "tags": sequence_tags,
                "characters": [self.chr, self.opp_chr]
            }

            # Turn into tensors
            input_data = tensorfy_samples(data_pairs=[dummy_dict], has_label=False, has_weight=False)
            input_data = input_data[0]

            # Add batch dimension
            for key, value in input_data.items():
                if value is not None:
                    input_data[key] = value.unsqueeze(0)

            # Scale numerical data
            input_data["numerical_features"] = (input_data["numerical_features"] - self.scale_mean) / self.scale_scale

            # Separately save tags
            tags = input_data["tags"]
            if pass_encoder_state:
                # Only update tags every time we pass encoder state
                self.last_tags = tags

            # Move to GPU
            input_data = move_to_device(batch=input_data, device=DEVICE)

            # Ask model for new inputs
            if self.monitor_enabled:
                start = time.perf_counter()

            model_output, expert_head = self.model(x=input_data,
                                      seq_length=self.PREDICTION_LENGTH, # Also technically not relevant to pass, as we are stepping.
                                      expert_tags=self.last_tags,
                                      pass_encoder_state=pass_encoder_state)

            self.used_expert_head = VALUE_TO_NAME[int(expert_head)]

            if self.monitor_enabled:
                end = time.perf_counter()
                elapsed_ms = (end - start) * 1000

            self.pass_encoder_state_counter -= 1

            # Get rid of batch dimension
            model_output = model_output.squeeze()  # [seq_len,features]

            # Activate Logits to get proper values
            predictions = torch.sigmoid(model_output).cpu().numpy()
            predictions_soft = predictions
            predictions = (predictions > self.inference_threshold).astype(int)

        # --- Convert Modified Input string to proper format ----------------------------------------------------------
        button_input = self.preds_to_input(predictions)

        # --- LOG AS PREV ---------------------------------------------------------------------------------------------
        self.log_preds_as_prev(predictions)

        # --- OUTPUT --------------------------------------------------------------------------------------------------
        output = {
            "input": button_input,
            "soft_preds": predictions_soft.tolist(),
            "expert_label": self.used_expert_head,
            "seq_num": self.pass_encoder_state_counter,
            "forward_time": elapsed_ms
        }

        return output

    def preds_to_input(self, predictions):
        # Convert predictions into button inputs.
        input = {
            "A": predictions[0].astype(bool),
            "B": predictions[1].astype(bool),
            "C": predictions[2].astype(bool),
            "D": predictions[3].astype(bool),
            "SC": predictions[4].astype(bool),
            "SW": predictions[5].astype(bool),
            "H": 0,
            "V": 0,
        }

        if predictions[6] == 1:
            input["H"] = -1
        if predictions[7] == 1:
            input["H"] = 1
        if predictions[8] == 1:
            input["V"] = -1
        if predictions[9] == 1:
            input["V"] = 1
        return input

    def log_preds_as_prev(self, predictions):
        prev_inputs = {"A": predictions[0],
                       "B": predictions[1],
                       "C": predictions[2],
                       "D": predictions[3],
                       "SC": predictions[4],
                       "SW": predictions[5],
                       "left": predictions[6],
                       "right": predictions[7],
                       "up": predictions[8],
                       "down": predictions[9]}

        self.prev_inputs = {
            "left_inputs": prev_inputs,
            "right_inputs": prev_inputs
        }

    def get_random_inputs(self, me):
        """
        Selects a random action, which is then converted into inputs.
        Expected input is the "raw" Python values map values, straight from recv_game_frame.
        Only gets new inputs once the buffered inputs are empty, e.g. '236b' will occupy
        at least 3 frames.
        """
        if not len(self.buffered_input):
            self.buffered_input = ActionHandler.actions_buffers[random.choice(ActionHandler.actions)].copy()
            for i, v in enumerate(self.buffered_input):
                self.buffered_input[i] = v.copy()
                self.buffered_input[i]["H"] *= me[0]  # Adjust direction of input based on the dir char is facing
        return self.buffered_input.pop(0)

    def convert_to_inputs(self, input_tuple, me, directions_separate=False):
        """
        Takes an input boolean of size 16 and converts it to the input format used by the ActionHandler
        Intended for converting the input bool from recv_game_frame (from a statefile parse) to readable values
        [UP,DOWN,LEFT,RIGHT,A,B,C,D,A+B(Switch Card),B+C(Use Card), 6 padding bits]
        !! INDIVIDUAL BYTES ARE IN LITTLE ENDIAN !!
        """

        up = input_tuple[7]
        down = input_tuple[6]
        vertical = self.NEUTRAL
        if (up and not down) or (up and down):
            vertical = self.UP
        elif down and not up:
            vertical = self.DOWN

        left = input_tuple[5]
        right = input_tuple[4]
        horizontal = self.NEUTRAL
        if (left and not right) or (left and right):
            horizontal = -1
        elif right and not left:
            horizontal = 1

        if not directions_separate:
            return {"A": input_tuple[3],
                    "B": input_tuple[2],
                    "C": input_tuple[1],
                    "D": input_tuple[0],
                    "SC": input_tuple[14],
                    "SW": input_tuple[15],
                    "H": horizontal,
                    "V": vertical}
        else:
            return {"A": input_tuple[3],
                    "B": input_tuple[2],
                    "C": input_tuple[1],
                    "D": input_tuple[0],
                    "SC": input_tuple[14],
                    "SW": input_tuple[15],
                    "left": left,
                    "right": right,
                    "up": up,
                    "down": down}

    def map_inputs(self, game_frame, directions_separate=False):
        """
        Utility function for statefile parsing
        Gets a game frame with the inputs in boolean form and returns a map with left and right mapped input values
        in the format used by ActionHandler
        Directions_seperatae
        """
        result = {
            "left_inputs": self.convert_to_inputs(game_frame["left_inputs"], game_frame["left"], directions_separate),
            "right_inputs": self.convert_to_inputs(game_frame["right_inputs"], game_frame["right"], directions_separate)
        }
        return result
