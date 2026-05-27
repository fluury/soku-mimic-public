"""
Logger Class used across scripts for fancier debug outputs.
Also, colors :)
"""

import logging

logger = None

GREY = "\x1b[38;20m"
YELLOW = "\x1b[33;20m"
RED = "\x1b[31;20m"
BOLD_RED = "\x1b[31;1m"
RESET = "\x1b[0m"
BLUE = "\x1b[1;34m"
GREEN = "\x1b[1;32m"
LIGHT_YELLOW = "\x1b[1;33m"
PURPLE = "\x1b[35m"

class CustomFormatter(logging.Formatter):
    def __init__(self, name, infocolor):
        super().__init__()

        self.name = name

        format = "[%(asctime)s][%(levelname)s][%(name)s]: %(message)s (%(filename)s:%(lineno)d)"
        info_format = "[%(asctime)s][%(levelname)s][%(name)s]: %(message)s"

        INFO_COLOR = infocolor

        self.FORMATS = {
            logging.DEBUG: GREY + format + RESET,
            logging.INFO: INFO_COLOR + info_format + RESET,
            logging.WARNING: YELLOW + format + RESET,
            logging.ERROR: RED + format + RESET,
            logging.CRITICAL: BOLD_RED + format + RESET,
        }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)

def create_logger(name, infocolor):
    _logger = logging.getLogger(name)
    _logger.setLevel(logging.DEBUG)

    # create console handler with a higher log level
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)

    ch.setFormatter(CustomFormatter(name, infocolor))

    _logger.addHandler(ch)

    return _logger

def set_logger(name, infocolor):
    global logger
    logger = create_logger(name, infocolor)

def get_logger():
    global logger
    return logger