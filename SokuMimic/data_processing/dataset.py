"""
Dataset class file.
Creates dataset from on-disk .state files and processes them into the expected form.
"""

import os
import shutil
import time
import lmdb
import io

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from SokuMimic.logger import get_logger, set_logger, PURPLE

logger = get_logger()
if logger is None:
    set_logger("DATASET", PURPLE)
    logger = get_logger()

from SokuMimic.data_processing.lmdb_utils import flush_batch, mark_lmdb_sparse
from SokuMimic.config_manager import get_config, load_config, MODELDATA_DIR
from SokuMimic.data_processing.Tags import Tags
from SokuMimic.data_processing.feature_engineering import game_frame_feature_engineer, player_inputs_to_numerical, make_header
from SokuMimic.data_processing.folder_management import \
    find_matching_folder, create_unique_folder, update_metadata, metadata_map
from SokuMimic.game.Game import Game
from SokuMimic.game.ActionHandler import ActionHandler
from SokuMimic.game.Character import Character
from SokuMimic.replay_processing.meta_stats import meta_stats
from SokuMimic.data_processing.label_smoothing import smooth_labels_conv1d
from SokuMimic.data_processing.tagging import sample_weight_based_on_tags, hindsight_tags, tag_sequence_most_recent
import torch
from torch.utils.data import Dataset, DataLoader
from SokuMimic.data_processing.utils import data_to_sequences, tensorfy_samples
from SokuMimic.data_processing.oversampling import create_target_quota_dataset
from SokuMimic.replay_processing.find_names import extract_players
from SokuMimic.statistics.StatCollector import StatCollector
from SokuMimic.statistics.save_stats import save_stats
import json
from pathlib import Path
from more_itertools import peekable


class GameStateDataset(Dataset):
    def __init__(self, max_replays=None, data_folder=None, label_smoothing=True, check_for_existing=True, oversampling=True):
        # ------------
        # | PREAMBLE |-------------------------------------------------------------------------------------------------
        # ------------
        self.valid_keys = []
        config = get_config()
        METADATA_FILE = data_folder / "processed_data" / "metadata.json"

        # Check if a Dataset with the same specifications already exists
        if check_for_existing and self.check_for_existing(max_replays=max_replays, data_folder=data_folder, METADATA_FILE=METADATA_FILE, config=config):
            return

        logger.info("No previous dataset with specified settings found.")
        logger.info("Starting Processing of all .state files...")
        logger.info("Maximum replays to process set to: "+str(max_replays))

        # ---------------
        # | DEFINITIONS | ---------------------------------------------------------------------------------------------
        # ---------------
        # List of weights for each sample (for the loss function, to e.g. make certain samples "more valuable")
        self.positive_weights = -1
        # Scaling parameters for numerical values
        self.standard_scale_paras = -1

        game_tools = Game()

        directory = Path(data_folder)
        extension = ".state"
        files = peekable(directory.glob(f'*{extension}')) # glob will ignore subfolders!
        statefile_counter = 0

        COLLECT_STATS = config["DATA_SETTINGS"]["COLLECT_STATS"]
        if COLLECT_STATS:
            stat_collector = StatCollector(replay_folder=config["DATA_SETTINGS"]["DATA_DIRECTORY"])
        else:
            stat_collector = None

        # List of files which have fucked up and malformed categorical data (Desync bug?)
        fucked_up_files = []

        try:
            SAVE_LOCATION = data_folder / "processed_data"
            FOLDER_ID, FOLDER_PATH = create_unique_folder(SAVE_LOCATION)
            update_metadata(METADATA_FILE=METADATA_FILE, folder_id=FOLDER_ID, replay_amount=max_replays)

            # What player to get inputs from?
            TARGET_CHARACTER_IDS = [Character[cid].value for cid in config["DATA_SETTINGS"]["TARGET_CHARACTERS"]]
            TARGET_OPPONENT_CHARACTER_IDS = [Character[cid].value for cid in config["DATA_SETTINGS"]["TARGET_OPPONENT_CHARACTERS"]]
            TARGET_NAMES = config["DATA_SETTINGS"]["TARGET_NAMES"]

            # Flag whether or not to export stringfile (human readable debug file) as well
            EXPORT_STRINGFILE = config["DATA_SETTINGS"]["EXPORT_STRINGFILE"]

            REPLAY_BATCH_SIZE = config["DATA_SETTINGS"]["REPLAY_SEQUENCE_PROCESS_BATCH_SIZE"]
            replay_file_counter = 0
            replay_batch_file_index = 0
            replay_batch_save_path = data_folder / "temp"
            os.makedirs(str(replay_batch_save_path), exist_ok=True)

            pos_weights_total_count = 0
            pos_weights_positive_sum = None
            scaler = StandardScaler()

            max_replays_reached = False

            # --- COLLECT REPLAY META STATS ---------------------------------------------------------------------------
            meta_stats(data_folder)

            # --- FILE LOOP START -------------------------------------------------------------------------------------
            total_value_dicts_list = []  # Non-sequence list of all game frame dicts
            total_inputs_list = []  # Non-sequence list of all game frame inputs
            indiv_value_dicts_list = [] # List of lists of indiv replays
            indiv_inputs_list = [] # List of lists of indiv replay inputs
            indiv_characters_list = [] # List of each replay's characters, ordered [target, opponent]
            for statefile in files:
                if max_replays_reached:
                    break
                # --- INDIV FILE PROCESSING ---------------------------------------------------------------------------
                with open(statefile, 'rb') as file:
                    header = make_header(file)
                    left_name, right_name = extract_players(str(statefile))

                    # Search for target side to consider the target player to clone
                    if (left_name in TARGET_NAMES) and (header["left"]["char_id"] in TARGET_CHARACTER_IDS) and (header["right"]["char_id"] in TARGET_OPPONENT_CHARACTER_IDS):
                        target_side = 'left'
                        opposite_side = 'right'
                    elif (right_name in TARGET_NAMES) and (header["right"]["char_id"] in TARGET_CHARACTER_IDS) and (header["left"]["char_id"] in TARGET_OPPONENT_CHARACTER_IDS):
                        target_side = 'right'
                        opposite_side = 'left'
                    else:
                        # print("ERROR: NEITHER NAME OF PLAYERS IS PRESENT IN TARGET_NAMES OR CHARACTER DOESNT MATCH, SKIPPING...")
                        continue

                    logger.info("Processing "+ str(statefile_counter)+ ": "+ str(statefile))

                    replay_characters = [header[target_side]["char_id"], header[opposite_side]["char_id"]]

                    # Input is probably irrelevant here, but just in case...
                    action_handler_tools = ActionHandler(char=header["left"]["char_id"], palette=0,
                                                         deck=header["left"]["deck"], opponent_char=header["right"]["char_id"],
                                                         has_model=False, target_side="left",
                                                         use_train_config=True)
                    if COLLECT_STATS:
                        stat_collector.new_game_setup()

                    # Parse Frames
                    value_dicts_list = []
                    input_list = []
                    frame_counter = 1
                    prev_frame = None
                    stringdump_name = str(statefile)[:-6] + ".txt"

                    if EXPORT_STRINGFILE:
                        with open(stringdump_name, "w") as stringdump:
                            print(header, "\n", file=stringdump)

                    # --- PROCESS OF INDIVIDUAL FILE START ------------------------------------------------------------
                    while True:
                        if EXPORT_STRINGFILE:
                            with open(stringdump_name, "a") as stringdump:
                                print("#### FRAME " + str(frame_counter) + " #########################",
                                      file=stringdump)

                        # Get the game frame as a map of python values (left,right,weather, inputs etc.)
                        game_frame = game_tools.recv_game_frame(file)

                        # If last frame of file, convert collected information into data/label sequences
                        if game_frame == -1:
                            # --- LAST FRAME OF FILE PROCESSING -------------------------------------------------------
                            # Smooth out inputs to make hitting neighboring frames less punishing
                            if label_smoothing:
                                input_list = smooth_labels_conv1d(input_list)

                            # Add "Hindsight" Tags to emphasize special events (hits)
                            # Is passed the ENTIRE value_dicts_list
                            value_dicts_list = hindsight_tags(game_frames=value_dicts_list)

                            # Add "non-sequence" data to list as-is (For Standard Scaling, positive weights etc)
                            total_value_dicts_list.extend(value_dicts_list)
                            total_inputs_list.extend(input_list)
                            # Log individually as list
                            indiv_value_dicts_list.append(value_dicts_list)
                            indiv_inputs_list.append(input_list)
                            # Log characters
                            indiv_characters_list.append(replay_characters)
                            statefile_counter += 1

                            # --- EXIT COND FOR MAX REPLAY LIMIT ------------------------------------------------------
                            if (max_replays is not None) and (statefile_counter > max_replays):
                                logger.info("Max amount of replays reached, stopping processing...")
                                max_replays_reached = True

                            # --- BATCH SAVE --------------------------------------------------------------------------
                            if (replay_file_counter >= REPLAY_BATCH_SIZE) or (files.peek(None) is None) or (max_replays_reached):
                                replay_file_counter = 0
                                logger.info("Batch size limit, last file or max_replays reached. Saving in temp file...")
                                to_save = {
                                    "total_value_dicts_list": total_value_dicts_list,
                                    "total_inputs_list": total_inputs_list,
                                    "indiv_value_dicts_list": indiv_value_dicts_list,
                                    "indiv_inputs_list": indiv_inputs_list,
                                    "indiv_characters_list": indiv_characters_list
                                }
                                torch.save(obj=to_save,
                                           f=str(replay_batch_save_path / f"temp_batch{replay_batch_file_index}.pt"))
                                replay_batch_file_index += 1

                                # --- POS WEIGHTS RUNNING COUNT -------------------------------------------------------
                                pw_batch_labels = torch.tensor(total_inputs_list)
                                pw_batch_count = pw_batch_labels.size(0)
                                pw_batch_pos = pw_batch_labels.sum(dim=0)
                                if pos_weights_positive_sum is None:
                                    pos_weights_positive_sum = pw_batch_pos
                                else:
                                    pos_weights_positive_sum += pw_batch_pos
                                pos_weights_total_count += pw_batch_count

                                # --- STANDARD SCALE PARTIAL FIT ------------------------------------------------------
                                scale_batch_numerical = np.array([d["numerical_features"] for d in total_value_dicts_list])
                                scaler.partial_fit(scale_batch_numerical)

                                # --- CLEAR MEMORY --------------------------------------------------------------------
                                total_value_dicts_list.clear()
                                total_inputs_list.clear()
                                indiv_value_dicts_list.clear()
                                indiv_inputs_list.clear()
                                indiv_characters_list.clear()
                            else:
                                replay_file_counter += 1
                            break # --- END INDIVIDUAL FILE -----------------------------------------------------------
                        else:
                            frame_counter += 1

                        # --- MAP GAME FRAME INFO TO STRINGS ----------------------------------------------------------
                        game_frame_mapped = game_tools.map_game_frame(game_frame)
                        inputs_mapped = action_handler_tools.map_inputs(game_frame, directions_separate=True)

                        # --- HUMAN READABLE DEBUG FILE ---------------------------------------------------------------
                        if EXPORT_STRINGFILE:
                            with open(stringdump_name, "a") as stringdump:
                                print("GAME FRAME:", game_frame_mapped, file=stringdump)
                                # print("INPUTS RECORDED:", game_frame["left_inputs"], game_frame["right_inputs"], file=stringdump)
                                print("INPUTS RECORDED, MAPPED:", inputs_mapped["left_inputs"],
                                      inputs_mapped["right_inputs"],
                                      file=stringdump)

                        # --- PROCESS + LOG GAME FRAME ----------------------------------------------------------------
                        processed_frame = game_frame_feature_engineer(game_frame_mapped, target_side=target_side,
                                                                      prev_frame_info=prev_frame, button_inputs=inputs_mapped)

                        if processed_frame == -1:
                            logger.error("ERROR: Replay/Statefile has malformed categorical data. Cancelling processing of this replay and skipping to next...")
                            fucked_up_files.append(str(statefile))
                            break

                        logged_frame = processed_frame
                        prev_frame = processed_frame
                        value_dicts_list.append(logged_frame) # Log Game Frame

                        # Convert button inputs to numerical, then log
                        input_list.append(player_inputs_to_numerical(inputs_mapped, target_side=target_side)) # Log Inputs

                        # --- STAT COLLECTION -------------------------------------------------------------------------
                        if COLLECT_STATS:
                            # Check if anyone's score is 2 to determine winner/score of match
                            if stat_collector.winner[stat_collector.current_game_number] == 0:
                                # TODO: Always have target on left
                                score_left = game_frame_mapped["left"]["score"]
                                score_right = game_frame_mapped["right"]["score"]
                                if score_left == 2 or score_right == 2:
                                    stat_collector.winner[stat_collector.current_game_number] = 1 if (
                                            score_left == 2) else 2
                                    stat_collector.scores[stat_collector.current_game_number] = (score_left, score_right)

                            # Advance Tick Counter
                            stat_collector.ticks_per_game[stat_collector.current_game_number] += 1
                            # Pass game frame for processing
                            stat_collector.process_game_frame(game_frame=game_frame_mapped,
                                                              button_inputs=inputs_mapped[target_side + "_inputs"],
                                                              directions_separate=True)

            # --- LOG FUCKED UP FILES TO QUARANTINE/INSPECT LATER -----------------------------------------------------
            if len(fucked_up_files) > 0:
                logger.warning("There were malformed replay/statefiles. Please reference fucked_up_files_log.txt for more information.")
                with open(str(directory / "fucked_up_files_log.txt"), "w") as fucked_up_files_log:
                    print(fucked_up_files, file=fucked_up_files_log)

            # --- ALL FILES PROCESS FINISH ----------------------------------------------------------------------------
            logger.info("Statefiles successfully processed.")
            # Compute positive weights for Labels
            logger.info("Calculating positive weights for Labels...")
            epsilon = 0.00001
            self.positive_weights = (pos_weights_total_count - pos_weights_positive_sum) / (pos_weights_positive_sum + epsilon)

            # Compute Standard Scaling Parameters
            logger.info("Calculating scaler parameters...")
            self.standard_scale_paras = {"mean": scaler.mean_, "scale": scaler.scale_}
            self.scale_mean = torch.tensor(self.standard_scale_paras["mean"], dtype=torch.float32).view(1, -1)
            self.scale_scale = torch.tensor(self.standard_scale_paras["scale"], dtype=torch.float32).view(1, -1)

            # Save replays stats
            if COLLECT_STATS:
                logger.info("Saving collected replay stats...")
                save_stats(stat_collector=stat_collector, save_folder=data_folder)
                # Clear Stat Collector Memory
                del stat_collector

            # Save positive weights/Standard Scale Paras
            logger.info("Saving positive_weights, standard scale paras...")
            torch.save({"positive_weights": self.positive_weights,
                        "standard_scaling_parameters": self.standard_scale_paras},
                       str(Path(FOLDER_PATH) / "scale_variables.pt"))

            del game_tools # Surely this reduces memory footprint
            # -----------------------
            # | SEQUENCE PROCESSING |----------------------------------------------------------------------------------
            # -----------------------
            logger.info("Starting sequence processing...")
            batch_id = 0
            lmdb_index = 0
            lmdb_path = Path(FOLDER_PATH) / "data_lmdb"
            # Open/Create LMDB environment
            self.env = lmdb.open(str(lmdb_path),
                                 map_size=8*(1024 ** 3), # Start with 8GB as the minimum
                                 writemap=True,
                                 map_async=True,
                                 metasync=False,
                                 sync=False
                                 )

            # Mark LMDB as sparse so it doesn't take up all space on Windows
            mark_lmdb_sparse(env=self.env, path=(lmdb_path / "data.mdb"))

            # List we store the metadata of for every sample
            metadata = []

            # Find all temp files
            directory = Path(replay_batch_save_path)
            extension = ".pt"
            temp_files = directory.rglob(f'*{extension}')

            # Process replays into sequences in batches of REPLAY_BATCH_SIZE
            for temp_file in temp_files:
                logger.info("Processing batch "+str(batch_id) +"...")
                logger.info("Loading batch file: "+str(temp_file))
                batch_dict = torch.load(f=temp_file, weights_only=False)
                logger.info("Finished loading "+str(temp_file))
                batch_values = batch_dict["indiv_value_dicts_list"]
                batch_inputs = batch_dict["indiv_inputs_list"]
                batch_characters = batch_dict["indiv_characters_list"]
                # List of dictionaries that contain a sequence, its corresponding labels, tags, id and sample weight
                data_pairs = []
                for i in range(len(batch_values)):
                    replay_values = batch_values[i]
                    replay_inputs = batch_inputs[i]
                    replay_characters = batch_characters[i]
                    # Process to sequences
                    X, y = data_to_sequences(replay_values, replay_inputs)
                    # Create dictionary
                    combined_sublist = [{"feature_seq": seq, "label_seq": label, "characters": replay_characters} for seq, label in zip(X, y)]
                    # Extend data_pairs for this batch
                    data_pairs.extend(combined_sublist)
                logger.info(f"Sequence creation finished for batch {batch_id}...")

                # --- PAIR TAGGING/WEIGHTING --------------------------------------------------------------------------
                logger.info(f"Tagging sequences for batch {batch_id}...")
                id = 0
                for pair in data_pairs:
                    tags = tag_sequence_most_recent(pair["feature_seq"])

                    if config["DATA_SETTINGS"]["TAG_LOSS_WEIGHTS_ACTIVE"]:
                        sample_weight = sample_weight_based_on_tags(tags)
                    else:
                        sample_weight = 1

                    # Cull/Pad to ensure tag limit is respected
                    tag_target = config["DATA_SETTINGS"]["TAGGING_SEQUENCE_TAG_AMOUNT"]
                    pair["tags"] = (tags + [Tags.NONE] * tag_target)[:tag_target]

                    pair["id"] = id
                    pair["weight"] = sample_weight
                    id += 1

                # --- OVERSAMPLING ------------------------------------------------------------------------------------
                if oversampling:
                    # Return Tag Stats
                    logger.info("Data Pairs: "+str(len(data_pairs)))

                    data_pairs = create_target_quota_dataset(data_pairs=data_pairs)
                    logger.info("NEW DATA PAIRS SIZE POST OVERSAMPLE: "+str(len(data_pairs)))

                # --- TENSORFICATION + METADATA -----------------------------------------------------------------------
                # Now that all the processing is done, convert the Dataset to tensors for fast processing during training.
                logger.info("Tensorfication in progress for batch "+str(batch_id)+"...")
                tensor_dicts = tensorfy_samples(data_pairs=data_pairs, metadata=metadata)

                # --- SAVE --------------------------------------------------------------------------------------------
                logger.info("Saving Batch "+str(batch_id)+"...")
                logger.info("BATCH SAMPLE COUNT: "+str(len(tensor_dicts)))

                LMDB_BATCH_SIZE = 32768
                keys, datas = [], []

                # Collect in batches
                for sample in tensor_dicts:
                    # Serialize dictionary into byte blob
                    buf = io.BytesIO()
                    torch.save(sample, buf)
                    data_bytes = buf.getvalue()

                    # Use index as key
                    key = str(lmdb_index).encode('utf-8')

                    # Connect to Metadata entry
                    metadata[lmdb_index]["sample_id"] = lmdb_index
                    lmdb_index += 1

                    # Append buffer to batch
                    keys.append(key)
                    datas.append(data_bytes)

                    if len(keys) >= LMDB_BATCH_SIZE:
                        # If batch_size is full, commit
                        flush_batch(env=self.env, keys=keys, datas=datas, logger=logger)
                        keys.clear()
                        datas.clear()

                # flush any remainder at the end
                if keys:
                    flush_batch(env=self.env, keys=keys, datas=datas, logger=logger)

                # --- ID INCREASE -------------------------------------------------------------------------------------
                # Does this help with GC? Who knows??
                tensor_dicts = None
                data_pairs = None
                batch_dict = None
                batch_id += 1

            # Final sync on disk
            self.env.sync()

            # --- METADATA SAVE ---------------------------------------------------------------------------------------
            logger.info("Converting metadata to DataFrame...")
            meta_df = pd.DataFrame(metadata)
            meta_df.set_index("sample_id", inplace=True)

            # Categorize
            meta_df["character"] = meta_df["character"].astype("category")
            meta_df["opponent_character"] = meta_df["opponent_character"].astype("category")

            self.metadata = meta_df

            # Save
            meta_df.to_pickle(str(Path(FOLDER_PATH) / "metadata.pkl"))

            logger.info("Finished Dataset creation!")
            self.total_samples = lmdb_index
            logger.info(f"TOTAL_SAMPLES: {lmdb_index}")
            logger.info("LMDB STATS:")
            with self.env.begin() as txn:
                stat = txn.stat()
                psize = stat['psize']
                used_pages = stat['branch_pages'] + stat['leaf_pages'] + stat['overflow_pages']
                used_bytes = used_pages * psize
                logger.info(f"Actual data usage: {used_bytes / (1024 ** 3):.2f} GB")

            # Apply Dataset filter
            self.filter_keys(metadata=self.metadata, config=config)

            # Clean up temp files now that we're all done
            shutil.rmtree(replay_batch_save_path)
            logger.info(f"Nuked {replay_batch_save_path} from existence.")

        except Exception as e:
            logger.error(f"ERROR DURING DATASET CREATION: {e}")
            logger.error("Cleaning up folder & Metadata entry...")

            if self.env is not None:
                self.env.close()

            # Clean up Data folder
            shutil.rmtree(FOLDER_PATH)

            # Remove entry from metadata file
            if os.path.exists(METADATA_FILE):
                with open(METADATA_FILE, 'r') as f:
                    metadata = json.load(f)

            if FOLDER_ID in metadata:
                del metadata[FOLDER_ID]

            with open(METADATA_FILE, "w") as f:
                json.dump(metadata, f, indent=4)

            logger.info("Cleanup finished. Exiting.")


    def __len__(self):
        return len(self.valid_keys)

    def __getitem__(self, idx):
        valid_key = self.valid_keys[idx]
        with self.env.begin() as txn:
            key = str(valid_key).encode('utf-8')
            data_bytes = txn.get(key)
        buffer = io.BytesIO(data_bytes)
        sample = torch.load(buffer, weights_only=False)
        # Scale numerical data
        sample["numerical_features"] = (sample["numerical_features"] - self.scale_mean) / self.scale_scale
        return sample

    def check_for_existing(self, max_replays, data_folder, METADATA_FILE, config):
        settings_to_look_for = metadata_map(max_replays=max_replays,
                                       data_seq_len=config["DATA_SETTINGS"]["DATA_SEQUENCE_LENGTH"],
                                       label_smoothing_size=config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIZE"],
                                       label_smoothing_sigma=config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIGMA"],
                                       data_seq_split_steps_list=config["DATA_SETTINGS"]["DATA_SEQUENCE_SPLIT_STEPS_DYNAMIC"],
                                       target_chars_list=config["DATA_SETTINGS"]["TARGET_CHARACTERS"],
                                       target_opponent_chars_list=config["DATA_SETTINGS"]["TARGET_OPPONENT_CHARACTERS"])
        logger.info("Checking if an already processed dataset is available...")
        with open(METADATA_FILE, 'r') as f:
            metadata = json.load(f)
        matching_folder = find_matching_folder(metadata=metadata, desired_settings=settings_to_look_for)
        if matching_folder is not None:
            logger.info(f"Using pre-processed state data in {matching_folder},Loading...")
            matching_folder = Path(data_folder / "processed_data" / matching_folder)
            scale_variables = torch.load(str(matching_folder / "scale_variables.pt"), weights_only=False)
            self.env = lmdb.open(str(Path(matching_folder) / "data_lmdb"))
            self.metadata = pd.read_pickle(str(Path(matching_folder) / "metadata.pkl"))
            with self.env.begin() as txn:
                stat = txn.stat()
                self.total_samples = stat['entries']
            self.positive_weights = scale_variables["positive_weights"]
            self.standard_scale_paras = scale_variables["standard_scaling_parameters"]
            self.scale_mean = torch.tensor(self.standard_scale_paras["mean"], dtype=torch.float32).view(1, -1)
            self.scale_scale = torch.tensor(self.standard_scale_paras["scale"], dtype=torch.float32).view(1, -1)
            self.filter_keys(metadata=self.metadata, config=config)
            return True
        return False

    def filter_keys(self, metadata, config):
        """
        Uses the DATA_FILTER_SETTINGS to filter the dataset for targeted traits, such as character picks or tags.
        Also includes a "REPLAY_BUFFER_FRACTION" option that makes sure to contain "normal" (random) samples of everything
        else, to make sure the model doesn't forget the other shit.
        """
        FILTER_SETTINGS = config["DATA_FILTER_SETTINGS"]
        DATA_FILTER_ACTIVE = FILTER_SETTINGS["DATA_FILTER_ACTIVE"]
        if DATA_FILTER_ACTIVE:
            VALID_CHARACTERS = FILTER_SETTINGS["VALID_CHARACTERS"]
            VALID_OPPONENT_CHARACTERS = FILTER_SETTINGS["VALID_OPPONENT_CHARACTERS"]
            FORCIBLY_INCLUDED_TAGS = FILTER_SETTINGS["FORCIBLY_INCLUDED_TAGS"] # at least ONE of these tags must be included.

            REPLAY_BUFFER_FRACTION = FILTER_SETTINGS["REPLAY_BUFFER_FRACTION"]
            REPLAY_BUFFER_CONSIDER_CHARACTERS = FILTER_SETTINGS["REPLAY_BUFFER_CONSIDER_CHARACTERS"]
            REPLAY_BUFFER_CONSIDER_OPPONENT_CHARACTERS = FILTER_SETTINGS["REPLAY_BUFFER_CONSIDER_OPPONENT_CHARACTERS"]
            REPLAY_BUFFER_CONSIDER_INCLUDED_TAGS = FILTER_SETTINGS["REPLAY_BUFFER_CONSIDER_INCLUDED_TAGS"]

            # Filter for characters
            character_filtered_df = metadata[metadata["character"].isin(VALID_CHARACTERS) & metadata["opponent_character"].isin(VALID_OPPONENT_CHARACTERS)]

            # Filter for tags
            tag_mask = character_filtered_df[FORCIBLY_INCLUDED_TAGS].any(axis=1)
            valid_samples = character_filtered_df[tag_mask]
            valid_samples_count = len(valid_samples.index.tolist())
            logger.info(f"FILTER_KEYS: Added {valid_samples_count} Samples of to valid samples that meet the filter criteria.")

            to_concat = [valid_samples]

            # Get all samples of the replay buffer characters
            if REPLAY_BUFFER_FRACTION > 0:
                replay_buffer_size = round(valid_samples_count*REPLAY_BUFFER_FRACTION) # Amount of replays for the buffer
                replay_candidates = metadata.drop(valid_samples.index)

                # Build a mask based on inversion
                conditions = []

                if REPLAY_BUFFER_CONSIDER_CHARACTERS:
                    # For replay samples, include those whose "character" is NOT in VALID_CHARACTERS
                    conditions.append(~replay_candidates["character"].isin(VALID_CHARACTERS))
                if REPLAY_BUFFER_CONSIDER_OPPONENT_CHARACTERS:
                    # Include those whose "opponent_character" is NOT in VALID_OPPONENT_CHARACTERS
                    conditions.append(~replay_candidates["opponent_character"].isin(VALID_OPPONENT_CHARACTERS))
                if REPLAY_BUFFER_CONSIDER_INCLUDED_TAGS:
                    # Include those that do NOT have at least one of the forced tags.
                    conditions.append(~replay_candidates[FORCIBLY_INCLUDED_TAGS].any(axis=1))

                if conditions:
                    # Add using bitwise OR.
                    replay_mask = conditions[0]
                    for cond in conditions[1:]:
                        replay_mask = replay_mask | cond
                    replay_candidates = replay_candidates[replay_mask]

                # Sample replay_buffer_size examples from the candidates if there are enough
                if len(replay_candidates) >= replay_buffer_size and replay_buffer_size > 0:
                    replay_buffer_samples = replay_candidates.sample(n=replay_buffer_size)
                else:
                    # Use whatever we have if there arent enough.
                    replay_buffer_samples = replay_candidates

                to_concat.append(replay_buffer_samples)
                logger.info(f"FILTER_KEYS: Added {len(replay_buffer_samples)} Replay Buffer Samples.")

            # Combine the valid samples and replay buffer samples.
            final_samples = pd.concat(to_concat)
            self.valid_keys = final_samples.index.tolist()
            logger.info(f"FILTER_KEYS: Final sample count is {len(self.valid_keys)}")
        else:
            # Accept all samples
            logger.info("DATA FILTER DISABLED, ACCEPTING ALL SAMPLES")
            self.valid_keys = metadata.index.tolist()


# ---------------
# |  TEST ZONE  | -----------------------------------------------------------------------------------------------------
# ---------------
if __name__ == "__main__":
    start_time = time.time()

    load_config()
    config = get_config()
    DATA_DIRECTORY = MODELDATA_DIR / "data" / config["DATA_SETTINGS"]["DATA_DIRECTORY"]
    # Playground for Test Purposes
    dataset = GameStateDataset(max_replays=10, data_folder=(DATA_DIRECTORY / "training_replays"), check_for_existing=True, oversampling=config["DATA_SETTINGS"]["TAG_QUOTAS_ACTIVE"])

    end_time = time.time()

    print("--- DATASET TEST ------------------------------------------------------------------------------------------")

    print("DATASET TIME:", end_time - start_time)

    print("DATASET SIZE:", len(dataset))

    print("ITEM: ", dataset[16])
    print("ITEM LENGTH: ", len(dataset[16]))
    print("ITEM TYPE: ", type(dataset[16]))

    print("FEATURE: ", dataset[16]["numerical_features"])
    print("FEATURE LENGTH: ", len(dataset[16]["numerical_features"]))
    print("FEATURE TYPE: ", type(dataset[16]["numerical_features"]))

    print("LABEL: ", dataset[16]["label_seq"])
    print("LABEL LENGTH: ", len(dataset[16]["label_seq"]))
    print("LABEL TYPE: ", type(dataset[16]["label_seq"]))

    print("WEIGHT: ", dataset[16]["weight"])
    print("WEIGHT TYPE: ", type(dataset[16]["weight"]))

    print("TAGS: ", dataset[16]["tags"])
    print("TAGS LENGTH: ", len(dataset[16]["tags"]))
    print("TAGS TYPE: ", type(dataset[16]["tags"]))

    print("CHARACTERS: ", dataset[16]["characters"])
    print("CHARACTERS LENGTH: ", len(dataset[16]["characters"]))
    print("CHARACTERS TYPE: ", type(dataset[16]["characters"]))

    print("OPPONENT CHARACTER: ", dataset[16]["opponent_character"])
    print("OPPONENT CHARACTER TYPE: ", type(dataset[16]["opponent_character"]))

    # In this context, dataset is directly holding it! No need to load the file
    # set_scaler_tensors(mean_para=dataset.standard_scale_paras["mean"], scale_para=dataset.standard_scale_paras["scale"])

    data_loader = DataLoader(dataset,
                             batch_size=4,
                             shuffle=True)

    for data in data_loader:
        # Input_batch is a dictionary with 3 tensors with shape [batch_size, seq_len, specific_feature_type_len]
        # label_batch is a standard tensor with shape [batch_size, future_seq_len, num_labels]
        # input_batch, label_batch, weight_batch, tags_batch = data
        print(type(data))
        for key in list(data.keys()):
            print(key, data[key].shape)
        break

    print("--- TEST END ----------------------------------------------------------------------------------------------")