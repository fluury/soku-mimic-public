"""
Config Manager.
Handles the config used by the model and other scripts as a "single source of truth".
Also holds some shortcut variables for PATHs and used DEVICE.
"""

import json
from pathlib import Path
import torch
import inspect

from SokuMimic.logger import get_logger, set_logger, PURPLE

logger = get_logger()
if logger is None:
    set_logger("CONFIG_MAN", PURPLE)
    logger = get_logger()

MAIN_DIR = Path(__file__).resolve().parent
PARENT_DIR = MAIN_DIR.parent
MODELDATA_DIR = PARENT_DIR / "ModelData"
MODELS_FOLDER = MODELDATA_DIR / "models"
DEFAULT_CONFIG_FILE_PATH = Path(MAIN_DIR / "train_config.json")
SOKU_PATH = PARENT_DIR / "HISOUTENSOKU" / "Touhou 12.3 - Hisoutensoku"
PROFILE_FOLDER_PATH = SOKU_PATH / "profile"

_SCALE_MEAN = -1
_SCALE_SCALE = -1

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info("Using Device: "+str(DEVICE))

_config_data = None

def set_scaler_tensors(mean_para, scale_para):
    logger.info("SETTING SCALER VARIABLES")
    global _SCALE_MEAN
    global _SCALE_SCALE
    # [1,1,num_num_features]
    _SCALE_MEAN = torch.tensor(mean_para, dtype=torch.float32).view(1, 1, -1)
    _SCALE_SCALE = torch.tensor(scale_para, dtype=torch.float32).view(1, 1, -1)

def get_scaler_tensors():
    global _SCALE_MEAN
    global _SCALE_SCALE
    # [1,1,num_num_features]
    return _SCALE_MEAN, _SCALE_SCALE


def get_caller():
    stack = inspect.stack()
    caller_frame = stack[1]
    module = inspect.getmodule(caller_frame.frame)
    return module.__name__


def load_config(config_path=DEFAULT_CONFIG_FILE_PATH):
    # Load config from file + sets global config var.
    global _config_data
    logger.info(f"{get_caller()} Loading Config: {str(config_path)}")
    with open(config_path, "r") as f:
        _config_data = json.load(f)


def get_config():
    # Get the config file currently loaded in memory.
    if _config_data is None:
        logger.error("ERROR: Config data has not been loaded yet!")
        return None
    return _config_data


def set_config(new_config):
    # Manually override _config_data in memory with something else.
    global _config_data
    _config_data = new_config

def set_device(new_device):
    # Manually set device if you want to force a particular one (usually CPU)
    logger.info("set_device called, setting device to: "+str(new_device))
    global DEVICE
    DEVICE = new_device


# Loading default config (train_config) at import time just to have something...
load_config()
