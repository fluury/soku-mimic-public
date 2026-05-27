<div align="center">
    <h1>
        <img src="assets/SokuMimicIcon.png" alt="SokuMimic Icon" width="64" style="vertical-align: middle;"> Soku Mimic
    </h1>
        <img src="assets/GUI_Preview.png" alt="GUI Preview" width="640" style="vertical-align: middle;">
</div>

A collection of various Python scripts for training, evaluating and running PyTorch machine learning models to play Touhou 12.3 Hisoutensoku using imitation learning, creating a digital approximation of real player behavior.

## What is this?

This project was initially developed for my Bachelor's in Computer Science, and should be considered an amateur project. This project uses Behavior Cloning: it should not be viewed as an agent that is capable of learning. It just tries to guess what its "original player" would do in the given situation.

A video of the model in action can be viewed [here](https://youtu.be/tUqvPy5IdGo) (Yuyuko is the model)

## Prerequisites

- Windows Operating System
- An existing Touhou Hisoutensoku installation with access to the folder.
- A system-wide working [Python installation](https://www.python.org/downloads/) is required. Note that this was developed using Python 3.11, but it appears to work just fine with newer versions.
- A fairly high-performance machine. For better performance and in case an NVIDIA-GPU is available, [PyTorch](https://pytorch.org/) [CUDA](https://developer.nvidia.com/cuda-zone) can be installed, instead of the non-cuda version specified in the venv. This is 100% optional, however.

## Installation

1. Clone or otherwise download the repository.

2. Navigate to the folder and execute the 'setup_venv.bat' file. This will create the virtual python environment for this project, as well as download all the requirements needed for the scripts to function.

3. Copy the contents of your existing folder that has your current Hisoutensoku executable into the ".\HISOUTENSOKU\Touhou 12.3 - Hisoutensoku" folder. Do NOT overwrite the SWRSToys.ini file.

4. Execute 'launch.py' with your system's Python installation. Any further processes created by it should use the venv created by the previous installation script. 

5. It's probably a good idea to launch the game normally and set your profile up, if not already set.

6. Downloaded models go in .\ModelData\models. Download one, and have fun!

## Model Downloads

- [Cirno Ghost based on Fluury](https://drive.google.com/file/d/1C6mmh3X86em8b5sFHI-maG45vDtsD2sI/view?usp=sharing) (that's me): 
- [Reisen Ghost based on Aquatic](https://drive.google.com/file/d/15jBy2kXIWMoIv13gTxm20ZbzBA4oDcBM/view?usp=sharing)
- [Utsuho Ghost based on Yun](https://drive.google.com/file/d/1Cw0xdyY9x66nckwyruIZLWaVGI7m1GkU/view?usp=sharing)
- [Yuyuko Ghost based on Sun](https://drive.google.com/file/d/1oeLtVF9WChv0deTHjK7vU1wRi_4Qy-Uj/view?usp=sharing)
- [Suika Ghost based on Slen](https://drive.google.com/file/d/1NtZFLGKaqvBbu2pyKWPGCwnsNtH9XK8A/view?usp=sharing)
- [Remi Ghost based on LIuSEM](https://drive.google.com/file/d/1VCaOJmwDibcXURTeuF9zhwzDs6ADsMlT/view?usp=sharing)

## How to use: Playing

Instructions on what to do in each gamemode can be read within the application's UI.

#### Model vs. Model

A gamemode in which you can let two models play against each other. Select the model folder and model file of each of the models and press Start.

#### Model vs. COM

A gamemode in which you can watch a model play against the in-game CPU. Select the model folder and model file as well as what character the CPU should play, and press Start.

#### Model vs. Player

A gamemode in which you can play against a model. Usage is slightly more complicated than usual:
1. Navigate to 'vs. Player' In-game using the keyboard.
2. Using the keyboard, set the profiles of both players to the one that has your controls.
3. The characters you pick in this screen do not matter. Using the keyboard, press the confirm button for P1 twice to get them into the ready state.
4. Using the device you want to play with, press the confirm button ONCE for P2.
5. Select Model Folder,the Model File you want to play against, your character and press 'Start'

After playing a round, exit the vs. Player menu and re-enter it to reset the set players.

#### Launch Soku Normally

Launches Soku normally. Useful if you want to change button inputs, decks and more. Launching the game through this option is recommended as it will automatically turn off the mods that otherwise restrict access to menus and more.

###  General Usage Notes
- Before playing, it's recommended to launch Soku normally (Option 3) and set your button bindings/decks.
- The intended profile to use is profilep1. Please change your button inputs and Decks in that profile, and do not rename it.
- Decks used are the first one for each character from profilep1.
- In Model vs. Player, your character and deck selection in-game does not matter and gets overwritten when pressing "Start" in the GUI.

## How to Use: Training

This repository also contains the tools necessary to develop your own models.
1. Collect a bunch of replays. It is heavily recommended that the replays are of the same player, playing the same character. For good performance, 1500 is a good number.
2. Edit `SWRSToys.ini` and disable everything except the `ReplayExport` module.
3. Create a folder that contains all of your replays, place it within the `HISOUTENSOKU` folder and drag it over the game's executable. The `ReplayExport` mod should now create `.state` files of each of your replays. This may take a while.
4. Navigate to the `ModelData/data` folder and copy and paste the `Folder_Structure_Template` folder.
5. Rename the copy (e.g. `Playername_ReplayNumber_Character` for example)
6. Take all the `.state` files and place them under the `training_replays` folder of the newly renamed folder. Some `.state` files can also be placed in the `test_replays` folder, but it's optional.
7. Navigate to `soku-mimic/SokuMimic` and edit `train_config.json`. Reference the Hyperparameter section below for details.
8. Launch the training process by either opening a console within the `soku-mimic` folder and typing `python -m SokuMimic.model.train_model` or by launching `train_wrapper.py`

Any newly created models as well as related information can be found within `ModelData/models`. 

## Training Settings

### The Very Important Ones

Settings to change if you want to just train a new model with the default settings.

| Setting                | Default     | Description                                                                                                                                                                                                         |
|------------------------|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `DATA_DIRECTORY`       | `Test_Data` | The name of the directory within `ModelData` that contains `training_replays` and `test_replays`, each containing all your `.state` files.                                                                          |
| `TARGET_NAMES`         | [`fluury`]  | A list of names in string form of your target player. These names are checked for within the replay and statefile names.                                                                                            |
| `TARGET_CHARACTERS`    | [`CIRNO`]   | A list of character names to target. The current model architecture can theoretically support multiple characters, but model performance isn't promising. For good performance, keep this to a single one.          |
| `MODEL_FOLDER_NAME`    | `MyModel`   | The name of your new model.                                                                                                                                                                                         |
| `MAX_TRAINING_REPLAYS` | `1500`      | The max amount of training replays to use, the more, the better.                                                                                                                                                    |
| `BATCH_SIZE`           | `1024`      | The amount of samples that shall be simultanously handled by your GPU. With default settings, a value of 2024 can use up to almost 16GB. Adjust based on your hardware. Higher = Faster training.                   |
| `OPTIMIZER_LEARN_RATE` | `0.0012`    | Learn rate used during training. `0.0012` has shown good performance with 1500 Replays. Usually, the more data you have, the lower you set this, and the other way around with less. When in doubt, leave it as is. |
| `MAX_EPOCHS`           | `96`        | The maximum amount of epochs to train for. When in doubt, leave it as it is.                                                                                                                                        |

- If you are unsure what names your target player has taken on, you can try the `find_names.py` script which will report all names used within the replay files.
- Valid character names are: `REIMU, MARISA, SAKUYA, ALICE, PATCHOULI, YOUMU, REMILIA, YUYUKO, YUKARI, SUIKA, REISEN, AYA, KOMACHI, IKU, TENSHI, SANAE, CIRNO, MEILING, UTSUHO, SUWAKO`

### The Other Ones

The many other Hyperparameters. If a setting is inside the `train_config.json` file, but not listed here, consider it deprecated.

### OBJECT_SETTINGS

| Setting          | Default | Description                                                  |
|------------------|---------|--------------------------------------------------------------|
| `BLOB_AMOUNT`    | `3`     | The maximum amount of "Object Blobs" to consider.            |
| `BLOB_PAD_VALUE` | `0`     | The value to pad "Object Blobs" with in case they are empty. |

An "Object Blob" is a "Blob of Objects" belonging to a certain character. More often than not, it's a "summary" of a group of projectiles. E.g. Sakuya 5B would summarize all the knives into a single "Blob" to be communicated to the model.

### DATA_FILTER_SETTINGS

| Setting                                      | Default | Description                                                                                                                |
|----------------------------------------------|---------|----------------------------------------------------------------------------------------------------------------------------|
| `DATA_FILTER_ACTIVE`                         | `false` | Whether or not to use a Data Filter during training. If set to `false`, all settings below are ignored.                    |
| `VALID_CHARACTERS`                           | `n/a`   | A list of characters played by the target player to filter the data to.                                                    |
| `VALID_OPPONENT_CHARACTERS`                  | `n/a`   | A list of characters played by the opponents of the target player to filter the data to.                                   |
| `FORCIBLY_INCLUDED_TAGS`                     | `n/a`   | A list of tags to be forcibly included in each of the samples.                                                             |
| `REPLAY_BUFFER_FRACTION`                     | `0.5`   | The amount of non-filter-conforming replays to contain in the Dataset as Replay Buffer to prevent catastrophic forgetting. |
| `REPLAY_BUFFER_CONSIDER_CHARACTERS`          | `false` | Whether or not the replay buffer should consider the `VALID_CHARACTERS` setting.                                           |
| `REPLAY_BUFFER_CONSIDER_OPPONENT_CHARACTERS` | `false` | Whether or not the replay buffer should consider the `VALID_OPPONENT_CHARACTERS` setting.                                  |
| `REPLAY_BUFFER_CONSIDER_INCLUDED_TAGS`       | `true`  | Whether or not the replay buffer should consider the `FORCIBLY_INCLUDED_TAGS` setting.                                     |

- Datasets are intended to be created using all Data available. The Data Filter may then be used to do curriculum training, or train an already experienced models on new characters.
Testing has shown that this had mixed results, however, and was not very useful in the times attempted.
- All available Tags to filter to may be seen under `Tags.py`
- The Replay Buffer will look for replays that actively invert the filter settings. So if the data filter is meant to filter for replays that only contain the target player playing against `PATCHOULI`, then the replay buffer section will look for all replays that do not contain her as an opponent.

### DATA_SETTINGS

| Setting                              | Default                     | Description                                                                                                                                                                                                |
|--------------------------------------|-----------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `DATA_DIRECTORY`                     | `Test_Data`                 | The name of the directory within `ModelData` that contains `training_replays` and `test_replays`, each containing all your `.state` files.                                                                 |
| `DATA_SEQUENCE_LENGTH`               | `60`                        | The total sequence length of game frames for each sample. In a way, the total amount of past game-context the model is trained on, and has during inference.                                               |
| `DATA_SEQUENCE_SPLIT_STEPS_DYNAMIC`  | [`DEFAULT:5`]               | How many game states we shift into the future until we consider it a new sample.                                                                                                                           |
| `REPLAY_SEQUENCE_PROCESS_BATCH_SIZE` | `256`                       | The maximum amount of replays loaded into memory during processing before saving it temporarily on disk.                                                                                                   |
| `TARGET_NAMES`                       | [`fluury`]                  | A list of names in string form of your target player. These names are checked for within the replay and statefile names.                                                                                   |
| `TARGET_CHARACTERS`                  | [`CIRNO`]                   | A list of character names to target. The current model architecture can theoretically support multiple characters, but model performance isn't promising. For good performance, keep this to a single one. |
| `TARGET_OPPONENT_CHARACTERS`         | [`REIMU`, `MARISA`, ...]    | A list of valid opponent characters. By default, all characters are considered.                                                                                                                            |
| `EXPORT_STRINGFILE`                  | `false`                     | Debug option to dump the feature engineered game frames as a .txt file. It's very big.                                                                                                                     |
| `LABEL_SMOOTHING_SIZE`               | `1`                         | How labels (Button inputs) are smoothed across time steps. Testing has shown that Label Smoothing generally decreases model performance. Not recommended to change.                                        |
| `LABEL_SMOOTHING_SIGMA`              | `1.0`                       | How labels (Button inputs) are smoothed across time steps. Again, not recommended to change.                                                                                                               |
| `TAGGING_SEQUENCE_TAG_AMOUNT`        | `10`                        | The max amount of tags a sequence/sample can have.                                                                                                                                                         |
| `TAGGING_LEAD_TO_RANGE`              | `32`                        | After certain events (such as getting hit), the range we go back into the past and apply `LEAD_TO_<EVENT>` tags to.                                                                                        |
| `TAG_CARRYOVER_ACTIVE`               | `true`                      | Whether or not we have certain tags "carry over" despite the tag condition no longer being met.                                                                                                            | 
| `TAG_CARRYOVER_TIMES`                | {`OKI_ATTACKER`: `16`, ...} | The amount of time each tag should "carry over" until it decays.                                                                                                                                           |
| `COLLECT_STATS`                      | `true`                      | Whether to collect stats of the data in `.csv` form. Allows you to cross compare your model performance to the original data for evaluation.                                                               |

- The point of "Tag Carryover" is to still consider very small gaps within a pressure situation as a pressure situation, rather than immediately going back to considered it as a close range neutral.

### MODEL_SETTINGS

| Setting                      | Default      | Description                                                                                                                              |
|------------------------------|--------------|------------------------------------------------------------------------------------------------------------------------------------------|
| `LSTM_LAYERS`                | `2`          | Amount of Layers each LSTM Cell should have for the Encoder and Shared Decoder.                                                          |
| `LSTM_HIDDEN_SIZE`           | `768`        | Amount of hidden units per layer.                                                                                                        | 
| `LSTM_DROPOUT_RATE`          | `0.25`       | Dropout rate between LSTM Layers.                                                                                                        |
| `PREDICTION_SEQUENCE_LENGTH` | `10`         | The amount of button inputs to make "into the future after seeing a full data sequence. Headswitches happen at an interval of this, too. |
| `MODEL_FOLDER_NAME`          | `MyModel`    | The name of your new model.                                                                                                              |
| `EXPERT_LSTM_LAYERS`         | `2`          | Amount of Layers each LSTM Cell of the Expert Heads should have.                                                                         |
| `USE_SEED_MODEL`             | `false`      | Whether to use an already existing model as initialization for the new one.                                                              |
| `SEED_MODEL_FOLDER`          | `FolderName` | The folder name of the seed model.                                                                                                       |
| `SEED_MODEL_FILE`            | `model.pth`  | The name of the file that should be used as the seed model within the folder.                                                            |

### TRAINING_SETTINGS

| Setting                                | Default  | Description                                                                                                                                                                                                         |
|----------------------------------------|----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `RANDOM`                               | `true`   | Whether or not the seed should be random, or not.                                                                                                                                                                   |
| `RANDOM_SEED`                          | `42`     | The seed to use in case `RANDOM` is set to `false`.                                                                                                                                                                 |
| `MAX_TRAINING_REPLAYS`                 | `1500`   | The max amount of training replays to use, the more, the better.                                                                                                                                                    |
| `USE_TEST_REPLAYS`                     | `false`  | Whether to use the `test_replays` folder, and do a test run each epoch on unseen data.                                                                                                                              |
| `MAX_TEST_REPLAYS`                     | `256`    | The amount of test replays to use.                                                                                                                                                                                  |
| `BATCH_SIZE`                           | `1024`   | The amount of samples that shall be simultanously handled by your GPU. With default settings, a value of 2024 can use up to almost 16GB VRAM. Adjust based on your hardware. Higher = Faster training.              |
| `OPTIMIZER_LEARN_RATE`                 | `0.0012` | Learn rate used during training. `0.0012` has shown good performance with 1500 Replays. Usually, the more data you have, the lower you set this, and the other way around with less. When in doubt, leave it as is. |
| `OPTIMIZER_WEIGHT_DECAY`               | `0.0001` | Weight decay intensity.                                                                                                                                                                                             |
| `MAX_EPOCHS`                           | `96`     | The maximum amount of epochs to train for. When in doubt, leave it as it is.                                                                                                                                        |
| `EARLY_STOPPING_IMPROVEMENT_THRESHOLD` | `0.005`  | The minimum amount of train loss improvement to be met to not cancel the training process after a certain threshold of epochs have passed.                                                                          |
| `EARLY_STOPPING_EPOCH_THRESHOLD`       | `32`     | The amount of epochs that must have passed for the training process to be halted provided a minimum improvement isn't met.                                                                                          |
| `LR_SCHEDULING_ACTIVE`                 | `true`   | Whether Learning Rate scheduling should be used (Cosine Annealing in this implementation)                                                                                                                           |
| `MIN_LOSS_SNAPSHOT_SAVE_THRESHOLD`     | `0.1`    | The minimum loss difference to save a snapshot of the model during training.                                                                                                                                        |
| `AUTO_EVAL_GAME_COUNT`                 | `16`     | The amount of games to be played when using the `auto_eval.py` script to rapidly evaluate the model.                                                                                                                |
| `AUTO_EVAL_TPS`                        | `99999`  | The ticks per second to use for the `auto_eval.py` games.                                                                                                                                                           |
| `AUTO_EVAL_MAX_TIME_PER_GAME`          | `60`     | The maximum amount of time to give each game before cancelling the `auto_eval.py` procedure. Prevents softlocks.                                                                                                    |
| `AUTO_EVAL_OPPONENT_CHARACTER`         | `RANDOM` | The model CPU opponent character during the `auto_eval.py` games.                                                                                                                                                   |
| `USE_MIXED_PRECISION`                  | `false`  | Whether to use mixed precision. Don't use it.                                                                                                                                                                       |
| `RECORD_RUN`                           | `true`   | Whether to record the run using Tensorboard or not.                                                                                                                                                                 |
| `RECORD_GRADIENTS`                     | `false`  | Whether to record gradient statistics and to write them to Tensorboard. Can get very large.                                                                                                                         |

- Experiments have shown that the information gained from the test loss isn't particular useful or conclusive to actual model inference performance.

### INFERENCE_SETTINGS

| Setting            | Default | Description                                                              |
|--------------------|---------|--------------------------------------------------------------------------|
| `FORCE_CPU_DEVICE` | `false` | Whether to force the CPU to be used during inference.                    |
| `ENABLE_MONITOR`   | `true`  | Whether to use the monitor or not. Mostly toggled using the GUI anyways. |



## Attribution

- App icon heavily based on the original Icon of TH12.3 Hisoutensoku
- [PinkySmile](https://github.com/PinkySmile) for basically making this entire project possible due to developing the tools necessary to communicate with the game. A lot of code related to extracting information from the game and communicating to it is taken from their [SokuAI](https://github.com/PinkySmile/SokuAI) project. Please refer to the code comments for specifics. Additional thanks for developing the necessary mods to the game to make this work (TrainingMod, SokuAITrainerVSCom, SokuAIOfflinePlayer, ReplayExport for the generation of the .state files).
