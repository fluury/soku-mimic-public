"""
Launch script for:
1. Server/Game (Connects to Hisoutensoku + Interface process, handles connections and passing of commands)
2. Interface (Console to enter commands into)
"""
import os
import subprocess
import sys
from pathlib import Path

# --- PREAMBLE --------------------------------------------------------------------------------------------------------

# Path to the venv's Python interpreter
venv_python = Path("venv/Scripts/python.exe")

# Setup SWRSToys.ini for intended mode
SWRSToys_path = Path("HISOUTENSOKU/Touhou 12.3 - Hisoutensoku/SWRSToys.ini")

# Determine if nogui flag was passed
nogui = False
if len(sys.argv) > 1 and sys.argv[1] == "nogui":
    nogui = True

# --- CLI -------------------------------------------------------------------------------------------------------------
print("Select Gamemode:")
print("0: Model vs. Model")
print("1: Model vs. Game CPU")
print("2: Model vs. Player")
print("3: Launch Soku normally")

mode = -1
while mode == -1:
    mode = input("> ").strip()
    if mode not in {"0", "1", "2", "3"}:
        print("Invalid Input. Valid Inputs are 0,1,2 or 3.")
        mode = -1

# Update SWRSToys.ini file
if SWRSToys_path.exists():
    with open(SWRSToys_path, "r") as file:
        lines = file.readlines()

    for i, line in enumerate(lines):
        if "TrainingMod=modules/TrainingMod/TrainingMod.dll" in line:
            lines[i] = line.lstrip("; ") if mode == "0" else "; " + line.lstrip("; ")
        elif "SokuAITrainerVSCom=modules/SokuAITrainerVSCom/SokuAITrainerVSCom.dll" in line:
            lines[i] = line.lstrip("; ") if mode == "1" else "; " + line.lstrip("; ")
        elif "SokuAIOfflinePlayer=modules/SokuAIOfflinePlayer/SokuAIOfflinePlayer.dll" in line:
            lines[i] = line.lstrip("; ") if mode == "2" else "; " + line.lstrip("; ")
        elif "ReplayInputView=modules/ReplayInputView/ReplayInputView+.dll" in line:
            lines[i] = line.lstrip("; ") if mode != "0" else "; " + line.lstrip("; ")

    with open(SWRSToys_path, "w") as file:
        file.writelines(lines)
else:
    print("ERROR: SWRSToys.ini does not exist.")

PARENT_DIR = Path(__file__).parent.resolve()
os.environ["PYTHONPATH"] = str(PARENT_DIR)

# --- LAUNCH STUFF ----------------------------------------------------------------------------------------------------

# Just Launch Soku and ignore everything else
if mode == "3":
    # Launches english version for convenience sake
    SOKU_PATH = PARENT_DIR / "HISOUTENSOKU" / "Touhou 12.3 - Hisoutensoku" / "th123e.exe"
    subprocess.Popen(str(SOKU_PATH), stdout=subprocess.PIPE)
    exit()

# --- SERVER ----------------------------------------------------------------------------------------------------------
# Launch Server (First waits for Interface, then Soku)
server_path = Path("SokuMimic/server/server.py")
# "start /wait cmd /k [...]" if error messages need to be kept up
server = subprocess.Popen(f"start /wait cmd /k {venv_python} {server_path} {mode}", shell=True, env=os.environ)

# --- INTERFACE -------------------------------------------------------------------------------------------------------
interface_path = Path("SokuMimic/interface/interface.py")
command = [venv_python, str(interface_path), mode]
if nogui:
    command.append("nogui")
interface = subprocess.Popen(command)

# --- WAIT ------------------------------------------------------------------------------------------------------------
server.wait()
interface.wait()