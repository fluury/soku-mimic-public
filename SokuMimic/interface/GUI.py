"""
Simple and Barebones Graphical User Interface to bypass the CLI.
Creates a command and visualizes Model information like MU spread.
"""

import json
from tkinter import ttk
import tkinter as tk
from tkinter.constants import DISABLED, NORMAL, END

from SokuMimic.config_manager import MODELS_FOLDER
from SokuMimic.game.Character import CHARACTERS_STRINGS

from SokuMimic.interface.parser import create_parser, parse_input
from SokuMimic.replay_processing.meta_stats import load_meta_stats, get_matchup_counts


class GUI:
    def __init__(self, root, models_folder, parser, client_socket_interface, gamemode):
        self.models_folder = models_folder

        self.gamemode = gamemode

        row_counter = 0
        pady = 4

        self.left_body = ttk.Frame(root, padding=1)
        self.left_body.grid(row=0, column=0, pady=10, padx=0, sticky="n")

        # --- ICON + LABEL --------------------------------------------------------------------------------------------
        icon = tk.PhotoImage(file="assets/SokuMimicIcon.png")
        root.iconphoto(False, icon)
        image_label = tk.Label(self.left_body, image=icon)
        image_label.grid(row=row_counter, column=0, padx=1, pady=0, sticky="n")
        image_label.image = icon

        tk.Label(self.left_body, text="Soku Mimic V0.1",font=("Segoe UI", 12)).grid(row=row_counter, column=1, columnspan=2)

        self.parser = parser
        self.client_socket_interface = client_socket_interface

        # Retrieve model folders using pathlib
        self.model_folders = self.get_model_folders()
        if not self.model_folders:
            self.model_folders = ['NO FOLDERS FOUND']

        # --- Model Folder Dropdown -----------------------------------------------------------------------------------
        row_counter += 1
        tk.Label(self.left_body, text="Model Folder:").grid(row=row_counter, column=0, pady=pady, padx=5, sticky="n")
        self.model_folder_var = tk.StringVar(value=self.model_folders[0])
        self.model_folder_combobox = ttk.Combobox(self.left_body, textvariable=self.model_folder_var,values=self.model_folders, state="readonly")
        self.model_folder_combobox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=2)
        # Bind the event so that when a folder is selected, the model files update.
        self.model_folder_combobox.bind("<<ComboboxSelected>>", self.on_model_folder_selected)
        self.model_folder_combobox.bind("<Enter>", self.on_enter)
        self.model_folder_combobox.bind("<Leave>", self.on_leave)

        # --- Model File Dropdown (Dynamically Updated) ---------------------------------------------------------------
        row_counter += 1
        tk.Label(self.left_body, text="Model File:").grid(row=row_counter, column=0, pady=pady, padx=5, sticky="n")
        initial_files = self.get_model_files(self.model_folders[0])
        if not initial_files:
            initial_files = ['NO VALID FILES FOUND']
        self.model_file_var = tk.StringVar(value=initial_files[0])
        self.model_file_combobox = ttk.Combobox(self.left_body, textvariable=self.model_file_var,values=initial_files, state="readonly")
        self.model_file_combobox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=2)
        self.model_file_combobox.bind("<Enter>", self.on_enter)
        self.model_file_combobox.bind("<Leave>", self.on_leave)

        if gamemode == "0":
            # --- Model 2 Folder Dropdown -----------------------------------------------------------------------------
            row_counter += 1
            tk.Label(self.left_body, text="Model 2 Folder:").grid(row=row_counter, column=0, pady=pady, padx=5, sticky="n")
            self.model2_folder_var = tk.StringVar(value=self.model_folders[0])
            self.model2_folder_combobox = ttk.Combobox(self.left_body, textvariable=self.model2_folder_var, values=self.model_folders, state="readonly")
            self.model2_folder_combobox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=2)
            # Bind the event so that when a folder is selected, the model files update.
            self.model2_folder_combobox.bind("<<ComboboxSelected>>", self.on_model_folder_selected)
            self.model2_folder_combobox.bind("<Enter>", self.on_enter)
            self.model2_folder_combobox.bind("<Leave>", self.on_leave)

            # --- Model 2 File Dropdown (Dynamically Updated) ---------------------------------------------------------
            row_counter += 1
            tk.Label(self.left_body, text="Model 2 File:").grid(row=row_counter, column=0, pady=pady, padx=5, sticky="n")
            self.model2_file_var = tk.StringVar(value=initial_files[0])
            self.model2_file_combobox = ttk.Combobox(self.left_body, textvariable=self.model2_file_var, values=initial_files, state="readonly")
            self.model2_file_combobox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=2)
            self.model2_file_combobox.bind("<Enter>", self.on_enter)
            self.model2_file_combobox.bind("<Leave>", self.on_leave)
        else:
            self.model2_folder_combobox = None
            self.model2_file_combobox = None

        # --- Opponent Character Dropdown -----------------------------------------------------------------------------
        if gamemode != "0":
            row_counter += 1
            tk.Label(self.left_body, text="Vs. Character:").grid(row=row_counter, column=0, pady=pady, padx=5, sticky="n")
            opponent_options = CHARACTERS_STRINGS[:]
            opponent_options.append("MOST_EXPERIENCED")
            self.opponent_var = tk.StringVar(value=opponent_options[len(opponent_options)-1])
            self.opponent_combobox = ttk.Combobox(self.left_body, textvariable=self.opponent_var,values=opponent_options, state="readonly")
            self.opponent_combobox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=2)
            self.opponent_combobox.bind("<Enter>", self.on_enter)
            self.opponent_combobox.bind("<Leave>", self.on_leave)
        else:
            self.opponent_combobox = None
            self.opponent_var = None

        # --- Monitor Check -------------------------------------------------------------------------------------------
        row_counter += 1
        self.monitor_status = tk.IntVar(value=1)
        self.monitor_checkbox = tk.Checkbutton(self.left_body, text="Toggle Monitor", variable=self.monitor_status, command=self.toggle_monitor)
        self.monitor_checkbox.grid(row=row_counter, column=1, padx=5, pady=pady, columnspan=1, sticky="n")
        self.monitor_checkbox.bind("<Enter>", self.on_enter)
        self.monitor_checkbox.bind("<Leave>", self.on_leave)

        # --- Start Button --------------------------------------------------------------------------------------------
        row_counter += 1
        self.start_button = tk.Button(self.left_body, text="Start", command=self.start_command)
        self.start_button.grid(row=row_counter, column=0, sticky="ssew", padx=10, pady=10)
        self.start_button.bind("<Enter>", self.on_enter)
        self.start_button.bind("<Leave>", self.on_leave)

        # --- Cancel Button -------------------------------------------------------------------------------------------
        self.cancel_button = tk.Button(self.left_body, text="Cancel", command=self.cancel_command)
        self.cancel_button.grid(row=row_counter, column=1, sticky="ssew", padx=20, pady=10)
        self.cancel_button.bind("<Enter>", self.on_enter)
        self.cancel_button.bind("<Leave>", self.on_leave)

        # --- Quit Button ---------------------------------------------------------------------------------------------
        self.quit_button = tk.Button(self.left_body, text="Quit", command=self.quit_command)
        self.quit_button.grid(row=row_counter, column=2, sticky="ssew", padx=10, pady=10)
        self.quit_button.bind("<Enter>", self.on_enter)
        self.quit_button.bind("<Leave>", self.on_leave)

        # --- Explanation Field ---------------------------------------------------------------------------------------
        self.explanation_field = tk.Text(root, width=50, height=15, wrap="word")
        self.explanation_field.grid(row=0, column=4, rowspan=row_counter, padx=10, pady=10, sticky="nsew")
        self.explanation_field.insert(END, self.get_tutorial_text("DEFAULT"))
        self.explanation_field.config(state=DISABLED)

        # --- Model Info Labels ---------------------------------------------------------------------------------------
        self.details_body = ttk.Frame(root, padding=1)
        self.details_body.grid(row=0, column=5, rowspan=5, pady=2, padx=0, sticky="w")

        self.model_name_label = tk.Label(self.details_body, text="Model Name: -")
        self.model_name_label.grid(row=0, column=0, pady=1, padx=0, sticky="w")

        self.model_player_label = tk.Label(self.details_body, text="Source Player: -")
        self.model_player_label.grid(row=1, column=0, pady=1, padx=0, sticky="w")

        self.model_character_label = tk.Label(self.details_body, text="Character: -")
        self.model_character_label.grid(row=2, column=0, pady=1, padx=0, sticky="w")

        self.model_replaycount_label = tk.Label(self.details_body, text="Replay Amount: -")
        self.model_replaycount_label.grid(row=3, column=0, pady=1, padx=0, sticky="w")

        # --- MU Bars -------------------------------------------------------------------------------------------------
        # Uses the same colors as the Mizuumi Wiki :)
        self.char_color_map = {
            "ALICE": "#ff9e9e",
            "AYA": "#6b004a",
            "IKU": "#4221ff",
            "KOMACHI": "#597dff",
            "MARISA": "#ffec42",
            "PATCHOULI": "#9502ff",
            "REIMU": "#ff1e29",
            "REISEN": "#d896ff",
            "REMILIA": "#740400",
            "SAKUYA": "#9196ff",
            "SUIKA": "#ff793f",
            "TENSHI": "#b2e8ff",
            "YOUMU": "#cccccc",
            "YUKARI": "#ffe0aa",
            "YUYUKO": "#ffe0aa",
            "CIRNO": "#adf9ff",
            "MEILING": "#adf9ff",
            "SANAE": "#3cf28b",
            "SUWAKO": "#3cf28b",
            "UTSUHO": "#13003d",
        }

        self.bar_data = []

        self.bar_body = ttk.Frame(self.details_body, padding=0)
        self.bar_body.grid(row=4, column=0, pady=0, padx=0, sticky="w")

        self.update_model_details(selected_folder=self.model_folder_var.get())

    def bar_data_map(self, target_character, mu_info):
        data = [
            (p2, count, self.char_color_map.get(p2, 'gray'))
            for (p1, p2), count in mu_info.items()
            if p1.upper() == target_character.upper()
        ]

        data.sort(key=lambda x: x[1], reverse=True)

        self.bar_data = data
        return data

    def draw_bars(self, parent, data):
        MAX_BAR_WIDTH = 100
        BAR_HEIGHT = 3
        PADDING_Y = 0
        FONT_SIZE = 8

        # Clear Bars
        for widget in parent.winfo_children():
            widget.destroy()

        # Scaling Factor
        max_games = max(g for _, g, _ in data)
        scale = MAX_BAR_WIDTH / max_games

        for row, (name, games, color) in enumerate(data):
            tk.Label(parent, text=name[:3], width=4,font=("Segoe UI", FONT_SIZE), anchor="w").grid(row=row, column=0, padx=(0, 0))

            # Bar (Canvas)
            w = int(games * scale)
            c = tk.Canvas(parent, width=MAX_BAR_WIDTH, height=BAR_HEIGHT, highlightthickness=0)
            c.grid(row=row, column=1)
            c.create_rectangle(0, 0, w, BAR_HEIGHT, fill=color, width=0)

            # Games Count
            tk.Label(parent, text=str(games), width=4, anchor="e",font=("Segoe UI", FONT_SIZE)).grid(row=row, column=2, padx=(0, 0))

            parent.grid_rowconfigure(row, pad=PADDING_Y)

    def get_model_folders(self):
        try:
            return [entry.name for entry in self.models_folder.iterdir() if entry.is_dir()]
        except Exception as e:
            print(f"Error accessing {self.models_folder}: {e}")
            return []

    def get_tutorial_text(self, key):
        if key == "DEFAULT":
            _text = "Welcome to Soku Mimic!"
            if self.gamemode == "2":
                # Player vs. Model
                _text += "\nSelected Game Mode: [Player vs. Model]"
                _text += "\nHOW TO USE:"
                _text += "\n1. Navigate to 'vs. Player' In-game using the keyboard."
                _text += "\n2. Using the keyboard, set the profiles of both players to the one that has your controls."
                _text += "\n3. The characters you pick in this screen do not matter. Using the keyboard, press the confirm button for P1 twice to get them into the ready state."
                _text += "\n4. Using the device you want to play with, press the confirm button ONCE for P2."
                _text += "\n5. Select Model Folder,the Model File you want to play against, your character and press 'Start'"
            elif self.gamemode == "1":
                # Model vs. CPU
                _text += "\nSelected Game Mode: [Model vs. CPU]"
                _text += "\nHOW TO USE:"
                _text += "\n1. Select the Model Folder, Model File and character you want to see playing against the In-game CPU."
                _text += "\n2. Press Start."
            else:
                # Model vs. Model
                _text += "\nSelected Game Mode: [Model vs. Model]"
                _text += "\nHOW TO USE:"
                _text += "\n1. Select the Model Folder, Model File of Model 1."
                _text += "\n2. Select the Model Folder, Model File of Model 2."
                _text += "\n3. Press Start."

            return _text
        elif key == "QUIT":
            return "Quit the application. Goodbye!"
        elif key == "CANCEL":
            return "(Tries) to cancel the ongoing match."
        elif key == "START":
            return "Starts the match with the selected settings."
        elif key == "MODEL_FOLDER":
            return "The model folder that contains the model you'd like to use."
        elif key == "MODEL_FILE":
            return "The model file you'd like to use."
        elif key == "OPPONENT":
            return "The character that will play AGAINST the model. 'MOST_EXPERIENCED' will automatically pick the character the model has the most experience against."
        elif key == "MONITOR":
            return "Toggle the Monitor which measures Model button signals. Disabling this may help performance."
        else:
            return ""

    def get_model_files(self, selected_folder: str):
        folder_path = self.models_folder / selected_folder
        try:
            return [
                file.name for file in folder_path.iterdir()
                if file.is_file() and file.suffix.lower() == '.pth' and 'model' in file.name.lower()
            ]
        except Exception as e:
            print(f"Error accessing files in {folder_path}: {e}")
            return []

    def on_model_folder_selected(self, event):
        # Triggered when Model Folder selection changes, dynamically updates model files available within the folder.
        widget = event.widget
        if widget == self.model_folder_combobox:
            selected_folder = self.model_folder_var.get()
            var_to_set = self.model_file_var
            combobox_to_update = self.model_file_combobox
        else:
            selected_folder = self.model2_folder_var.get()
            var_to_set = self.model2_file_var
            combobox_to_update = self.model2_file_combobox

        model_files = self.get_model_files(selected_folder)
        if model_files:
            combobox_to_update['values'] = model_files
            var_to_set.set(model_files[0])
        else:
            combobox_to_update['values'] = ['NO VALID FILES FOUND']
            var_to_set.set('NO VALID FILES FOUND')

        self.update_model_details(selected_folder=selected_folder)

    def update_model_details(self, selected_folder):
        # Set Model Info Stuff
        info_path = self.models_folder / selected_folder / "info.json"
        if info_path.exists() and info_path.is_file():
            with open(info_path, "r") as f:
                info = json.load(f)
            self.model_name_label.config(text="Model Name: "+info["MODEL_ID"])
            self.model_replaycount_label.config(text="Replay Amount: "+info["REPLAY_AMOUNT"])
            self.model_player_label.config(text="Source Player: "+info["SOURCE_PLAYER"])
            self.model_character_label.config(text="Character: "+info["CHARACTER"])
        else:
            self.model_name_label.config(text="Model Name: -")
            self.model_replaycount_label.config(text="Replay Amount: -")
            self.model_player_label.config(text="Source Player: -")
            self.model_character_label.config(text="Character: -")

        meta_stats_path = self.models_folder / selected_folder / "meta_stats.json"

        if meta_stats_path.exists() and meta_stats_path.is_file():
            stats = load_meta_stats(meta_stats_path)
            matchup_counts = get_matchup_counts(stats)

            self.bar_data_map(target_character=info["CHARACTER"], mu_info=matchup_counts)
            self.draw_bars(parent=self.bar_body, data=self.bar_data)


    def toggle_monitor(self):
        pass

    def start_command(self):
        # Build command based on entry and send it.
        selected_folder = self.model_folder_var.get()
        model_file = self.model_file_var.get()
        command = f"start --model_folder {selected_folder} --model_name {model_file} --monitor {int(self.monitor_status.get())}"

        if self.opponent_var is not None:
            opponent_character = self.opponent_var.get()
            command += f" --opponent_character {opponent_character}"

        if self.gamemode == "0":
            selected_folder2 = self.model2_folder_var.get()
            model_file2 = self.model2_file_var.get()
            command += f" --model2_folder {selected_folder2} --model2_name {model_file2}"

        parse_input(input_string=command, parser=self.parser, client_socket_interface=self.client_socket_interface, gamemode=self.gamemode)

    def cancel_command(self):
        parse_input(input_string="cancel", parser=self.parser, client_socket_interface=self.client_socket_interface, gamemode=self.gamemode)

    def quit_command(self):
        parse_input(input_string="quit", parser=self.parser, client_socket_interface=self.client_socket_interface, gamemode=self.gamemode)

    def on_enter(self, event):
        self.explanation_field.config(state=NORMAL)
        self.explanation_field.delete("1.0", END)

        key_to_use = ""
        widget = event.widget
        if widget == self.quit_button:
            key_to_use = "QUIT"
        elif widget == self.cancel_button:
            key_to_use = "CANCEL"
        elif widget == self.start_button:
            key_to_use = "START"
        elif widget == self.model_folder_combobox:
            key_to_use = "MODEL_FOLDER"
        elif widget == self.model2_folder_combobox:
            key_to_use = "MODEL_FOLDER"
        elif widget == self.model_file_combobox:
            key_to_use = "MODEL_FILE"
        elif widget == self.model2_file_combobox:
            key_to_use = "MODEL_FILE"
        elif widget == self.opponent_combobox:
            key_to_use = "OPPONENT"
        elif widget == self.monitor_checkbox:
            key_to_use = "MONITOR"

        self.explanation_field.insert(END, self.get_tutorial_text(key_to_use))
        self.explanation_field.config(state=DISABLED)

    def on_leave(self, event):
        self.explanation_field.config(state=NORMAL)
        self.explanation_field.delete("1.0", END)
        self.explanation_field.insert(END, self.get_tutorial_text("DEFAULT"))
        self.explanation_field.config(state=DISABLED)

def main_GUI(client_socket_interface, gamemode):
    parser = create_parser(gamemode)

    root = tk.Tk()
    root.title("Soku Mimic V0.1")

    app = GUI(root, MODELS_FOLDER, client_socket_interface=client_socket_interface, parser=parser, gamemode=gamemode)
    root.mainloop()