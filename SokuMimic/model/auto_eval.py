"""
Incredibly Hacky "Auto-Eval" script that is meant to be launched on its own.
Will rapidly "evaluate" a specified model folder in high-TPS games while collecting stats. Automatically generates
statistical overview images.

Keep in mind that some variables will need to be manually set, such as the model folder and data to cross-reference
with.
"""

import subprocess
import threading
import sys
import time
import atexit
import signal
import os

from SokuMimic.logger import get_logger, set_logger, PURPLE

logger = get_logger()
if logger is None:
    set_logger("CONFIG_MAN", PURPLE)
    logger = get_logger()

from SokuMimic.statistics.visualization import overview
from SokuMimic.config_manager import PARENT_DIR, MAIN_DIR, MODELDATA_DIR, get_config

LAUNCH_SCRIPT = PARENT_DIR / "launch.py"
command = ["python", LAUNCH_SCRIPT, "nogui"]


class AutoEvalShell:
    launch_process = -1
    stdout_thread = -1
    stderr_thread = -1
    soku_launched = False
    soku_evaluating = False

    def __init__(self):
        # Change working directory to upper one
        os.chdir(PARENT_DIR)

        # Register termination functions
        atexit.register(self.terminate_process)
        signal.signal(signal.SIGINT, self.signal_handler)

        self.launch_process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            universal_newlines=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )

        # Change back...
        os.chdir(MAIN_DIR)

        # Start threads to read stdout and stderr
        self.stdout_thread = threading.Thread(target=self.read_output, args=(self.launch_process.stdout, "STDOUT"))
        self.stderr_thread = threading.Thread(target=self.read_output, args=(self.launch_process.stderr, "STDERR"))
        self.stdout_thread.start()
        self.stderr_thread.start()

    def read_output(self, pipe, pipe_name):
        for line in iter(pipe.readline, ''):
            logger.info(f"{line}")
            if "Successfully connected!" in line:
                self.soku_launched = True
        pipe.close()

    def send_command(self, cmd):
        if self.launch_process.stdin:
            logger.info(f"Sending command: {cmd}")
            self.launch_process.stdin.write(cmd + '\n')
            self.launch_process.stdin.flush()
        else:
            logger.error("Subprocess stdin is not available.")

    def terminate_process(self):
        if self.launch_process.poll() is None:
            logger.info("Terminating the subprocess...")
            self.launch_process.terminate()
            try:
                self.launch_process.wait(timeout=5)
                logger.info("Subprocess terminated.")
            except subprocess.TimeoutExpired:
                logger.warning("Subprocess did not terminate in time. Killing it...")
                self.launch_process.kill()

    def force_kill_process(self, pid: int):
        subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"])

    def signal_handler(self, sig, frame):
        logger.info("Received interrupt signal. Exiting...")
        self.terminate_process()
        sys.exit(0)


def auto_eval(model_folder, data_folder, model_name="model.pth"):
    config = get_config()
    EVAL_GAMES = config["TRAINING_SETTINGS"]["AUTO_EVAL_GAME_COUNT"]
    EVAL_TICKRATE = config["TRAINING_SETTINGS"]["AUTO_EVAL_TPS"]
    TIMEOUT_THRESHOLD = (config["TRAINING_SETTINGS"]["AUTO_EVAL_MAX_TIME_PER_GAME"] * EVAL_GAMES) + 60  # In Seconds
    MODEL_STATS_FILE = MODELDATA_DIR / "models" / model_folder / (str(model_name[:-4]) + "_ALL_" + "stats.csv")

    # Create AutoEval Process
    shell = AutoEvalShell()
    time.sleep(2)
    shell.send_command("1")

    start_time = time.time()
    timed_out = False

    score = -1

    while True:
        # Check for a launched soku -> Start Eval
        if shell.soku_launched and not shell.soku_evaluating:
            time.sleep(1)
            shell.send_command(
                "evaluate" + " --model_folder " + str(model_folder) + " --model_name " + str(model_name) + " --inf_threshold " + "0.66" + " --game_count " + str(EVAL_GAMES) + " --tps " + str(EVAL_TICKRATE) + " --display 1 --volume 1 --opponent_character "+config["TRAINING_SETTINGS"]["AUTO_EVAL_OPPONENT_CHARACTER"])
            time.sleep(1)
            shell.soku_evaluating = True

        # Check for created stat file -> It's done chief, terminate.
        if shell.soku_evaluating:
            if MODEL_STATS_FILE.exists():
                logger.info("Statfile detected!")
                logger.info("Killing Eval Processes...")
                time.sleep(2)
                shell.force_kill_process(shell.launch_process.pid)
                time.sleep(2)
                break

        # Check for timeout
        elapsed = time.time() - start_time
        if elapsed > TIMEOUT_THRESHOLD:
            logger.warning("TIMEOUT REACHED; Killing everyone. Too bad!")
            shell.force_kill_process(shell.launch_process.pid)
            timed_out = True
            time.sleep(2)
            break

        time.sleep(1)

    # Ran through, create overview
    if not timed_out:
        training_stats_file_path = str(MODELDATA_DIR / "data" / data_folder / "ALL_stats.csv") # <---- Ensure that this is in your Data Folder
        model_stats_file_path = str(MODEL_STATS_FILE)
        labels = ["Training Data", model_name]
        score = overview(stats_file_paths=[training_stats_file_path, model_stats_file_path],
                              overview_name="Evaluation Metrics",
                              labels=labels,
                              dont_show=True,
                        model_folder=model_folder, model_name=model_name)
    return score


if __name__ == "__main__":
    MODEL_FOLDER = "52103_Fluury_Cirno" # <---- Set this to the Model Folder you want
    SUPER_PATH = MODELDATA_DIR / "models" / MODEL_FOLDER
    extension = ".pth"
    files = SUPER_PATH.glob(f'*{extension}')
    data_folder = "Fluury" # <----- Set this to the relevant data folder
    scores = []
    for model in files:
        logger.info(str(os.path.basename(model)))
        score = auto_eval(model_folder=MODEL_FOLDER, model_name=str(os.path.basename(model)), data_folder=data_folder)
        logger.info(str(os.path.basename(model))+ " WITH SCORE "+str(score))
        scores.append(score)