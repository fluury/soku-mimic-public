"""
Collection of functions used to train the model.
Launching this script standalone will train the model using the hyperparameters defined in train_config.json
"""

import datetime
import json
from contextlib import nullcontext
import os
from pathlib import Path

import numpy.random
import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm.auto import tqdm
import shutil
import traceback

from SokuMimic.logger import set_logger, get_logger, BLUE

set_logger("TRAIN_MODEL", infocolor=BLUE)
logger = get_logger()

from SokuMimic.model.checkpointing import save_checkpoint, load_checkpoint

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Shut tensorflow up about oneDNN
from torch.amp import autocast, GradScaler

from SokuMimic.data_processing.utils import move_to_device
from SokuMimic.model.model import get_model, save_model
from SokuMimic.model.auto_eval import auto_eval
from SokuMimic.config_manager import get_config, load_config, MODELDATA_DIR, DEVICE, MAIN_DIR, PARENT_DIR, \
    set_scaler_tensors
from SokuMimic.data_processing.dataset import GameStateDataset

logger.info("INIT train_model.py - Module scope")

# -------------------
# |    FUNCTIONS    | -------------------------------------------------------------------------------------------------
# -------------------
def log_gradient_norms(model, log_step, writer):
    if writer is not None:
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.detach().data.norm(2).item()
                writer.add_scalar(f"GradNorm/{name}", grad_norm, log_step)


def train_step(model, trainloader, loss_fn, optimizer, scaler=None, log_writer=None, log_step=0,
               use_mixed_precision=False, gradient_clipping=False,gradient_clip_norm=1.0, log_gradients=False):

    train_loss = 0
    model.train()
    context = autocast(device_type=DEVICE) if use_mixed_precision else nullcontext()
    for data in trainloader:
        # Input_batch is a dictionary with 3 tensors with shape [batch_size, seq_len, specific_feature_type_len]
        # label_batch is a standard tensor with shape [batch_size, future_seq_len, num_labels]
        data = move_to_device(batch=data, device=DEVICE)
        input_batch = data
        label_batch = data["label_seq"]
        weight_batch = data["weight"]
        tags_batch = data["tags"]

        with context:
            # Forward Pass (Raw Logits)
            outputs, _ = model(input_batch, data["label_seq"].shape[1], # FUTURE_LABEL_SEQ_LEN
                            expert_tags=tags_batch)
            # Calc loss
            per_element_loss = loss_fn(outputs, label_batch)
            weighted_loss = per_element_loss * weight_batch
            loss = weighted_loss.mean()

        train_loss += loss.item()

        # Zero Grad
        optimizer.zero_grad()

        # Backwards Propegation + Optimizer Step/Update model paras
        scaler.scale(loss).backward()
        if gradient_clipping:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        if log_gradients:
            log_gradient_norms(model, log_step, log_writer)
        scaler.step(optimizer)
        scaler.update()

        log_step += 1

    # Divide total train loss by len of trainloader
    train_loss /= len(trainloader)

    return train_loss, log_step


def test_step(model, testloader, loss_fn, use_mixed_precision=False):
    test_loss = 0

    # L1/L2 distance variables
    # L1 = Manhattan Distance =  sum of absolute differences between corresponding components of two vectors.
    # L2 = Euclidean Distance = straight-line distance between two points in eucldiean space.
    N_BUTTONS = 10
    real_counts = np.zeros(N_BUTTONS)
    pred_counts = np.zeros(N_BUTTONS)
    total_steps = 0
    INFERENCE_THRESHOLD = 0.75

    # Hamming Distance Variables
    # Number of positions at which corresponding elements are different.
    total_distance = 0
    total_sequences = 0

    model.eval()
    with torch.inference_mode():
        context = autocast(device_type=DEVICE) if use_mixed_precision else nullcontext()
        for data in testloader:
            data = move_to_device(batch=data, device=DEVICE)
            input_batch = data
            label_batch = data["label_seq"]
            weight_batch = data["weight"]
            tags_batch = data["tags"]
            np_label_batch = label_batch.cpu().numpy()

            with context:
                outputs, _ = model(input_batch, label_batch.shape[1], expert_tags=tags_batch)
                per_element_loss = loss_fn(outputs, label_batch)
                weighted_loss = per_element_loss * weight_batch
                loss = weighted_loss.mean()

            test_loss += loss.item()

            # Make Predictions
            predictions_soft = torch.sigmoid(outputs).cpu().numpy()
            predictions_hard = (predictions_soft > INFERENCE_THRESHOLD).astype(int)

            # Sum over Batch and Time for L1/L2 Metrics
            real_counts += np_label_batch.sum(axis=(0,1))
            pred_counts += predictions_hard.sum(axis=(0,1))
            total_steps += np_label_batch.shape[0] * np_label_batch.shape[1]

            # Calc Hamming for each seq in batch
            batch_size = np_label_batch.shape[0]
            for i in range(batch_size):
                dist_i = np.sum(np_label_batch[i] != predictions_hard[i])
                total_distance += dist_i
                total_sequences += 1

    test_loss /= len(testloader)
    avg_hamming_dist = total_distance / total_sequences
    # Convert to freqs
    freq_real = real_counts / total_steps
    freq_pred = pred_counts / total_steps

    # Now compute L1, L2, KL once
    l1 = np.sum(np.abs(freq_real - freq_pred))
    l2 = np.sqrt(np.sum((freq_real - freq_pred) ** 2))
    return {
        "test_loss": test_loss,
        "avg_hamming_dist": avg_hamming_dist,
        "l1": l1,
        "l2": l2
    }

# -------------------
# |      MAIN       | -------------------------------------------------------------------------------------------------
# -------------------
def main():
    logger.info(f"Using Device {DEVICE}")

    # --- LOAD CONFIG -------------------------------------------------------------------------------------------------
    load_config()
    config = get_config()

    # --- SET RANDOM SEED ---------------------------------------------------------------------------------------------
    RANDOM = config["TRAINING_SETTINGS"]["RANDOM"]
    RANDOM_SEED = config["TRAINING_SETTINGS"]["RANDOM_SEED"]  # Only considered if RANDOM is False
    if not RANDOM:
        seed = RANDOM_SEED
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        numpy.random.seed(seed)

    # --- HYPERPARAMETERS ---------------------------------------------------------------------------------------------
    MODEL_BATCH_SIZE = config["TRAINING_SETTINGS"]["BATCH_SIZE"]
    OPTIMIZER_LEARN_RATE = config["TRAINING_SETTINGS"]["OPTIMIZER_LEARN_RATE"]
    OPTIMIZER_WEIGHT_DECAY = config["TRAINING_SETTINGS"]["OPTIMIZER_WEIGHT_DECAY"]
    NUM_EPOCHS = config["TRAINING_SETTINGS"]["MAX_EPOCHS"]
    EARLY_STOPPING_IMPROVEMENT_THRESHOLD = config["TRAINING_SETTINGS"]["EARLY_STOPPING_IMPROVEMENT_THRESHOLD"]
    EARLY_STOPPING_EPOCH_THRESHOLD = config["TRAINING_SETTINGS"]["EARLY_STOPPING_EPOCH_THRESHOLD"]
    LR_SCHEDULER_ACTIVE = config["TRAINING_SETTINGS"]["LR_SCHEDULING_ACTIVE"]
    AUTO_EVAL_ACTIVE = config["TRAINING_SETTINGS"]["AUTO_EVAL_ACTIVE"]
    USE_MIXED_PRECISION = config["TRAINING_SETTINGS"]["USE_MIXED_PRECISION"]
    USE_GRADIENT_CLIPPING = config["TRAINING_SETTINGS"]["GRADIENT_CLIPPING"]
    GRADIENT_CLIPPING_MAX_NORM = config["TRAINING_SETTINGS"]["GRADIENT_CLIPPING_MAX_NORM"]
    MAX_TRAINING_REPLAYS = config["TRAINING_SETTINGS"]["MAX_TRAINING_REPLAYS"]
    MAX_TEST_REPLAYS = config["TRAINING_SETTINGS"]["MAX_TEST_REPLAYS"]
    USE_TEST_DATASET = config["TRAINING_SETTINGS"]["USE_TEST_REPLAYS"]
    RECORD_GRADIENTS = config["TRAINING_SETTINGS"]["RECORD_GRADIENTS"]

    USE_SEED_MODEL = config["MODEL_SETTINGS"]["USE_SEED_MODEL"]
    SEED_MODEL_FOLDER = config["MODEL_SETTINGS"]["SEED_MODEL_FOLDER"]
    SEED_MODEL_FILE = config["MODEL_SETTINGS"]["SEED_MODEL_FILE"]

    # --- PREPARE DIRECTORIES -----------------------------------------------------------------------------------------
    MODELS_FOLDER = MODELDATA_DIR / "models"
    SOKU_DATA_DIRECTORY = MODELDATA_DIR / "data" / config["DATA_SETTINGS"]["DATA_DIRECTORY"]

    # Create model path
    model_name = config["MODEL_SETTINGS"]["MODEL_FOLDER_NAME"]
    logger.info("MODEL NAME: "+str(model_name))
    MODEL_PATH = MODELS_FOLDER / model_name
    is_new_model = True

    # If MODEL_PATH already exists, we continue training from where we left off using the checkpoint.pt
    checkpoint_file_path = MODEL_PATH / "checkpoint.pt"
    if MODEL_PATH.exists() and checkpoint_file_path.is_file():
        logger.info("MODEL_PATH already exists with valid checkpoint file - continuing training from where we left off!")
        is_new_model = False
    else:
        logger.info("MODEL_PATH does not exist. Creating new folder and starting training from scratch!")
        MODEL_PATH.mkdir(parents=True, exist_ok=False)

    try:
        # --- TENSORBOARD WRITER --------------------------------------------------------------------------------------
        RECORD_RUN = config["TRAINING_SETTINGS"]["RECORD_RUN"]
        RECORD_RUN_PATH = (PARENT_DIR / "runs" / model_name)
        if RECORD_RUN:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=RECORD_RUN_PATH)
        else:
            writer = None

        if is_new_model:
            # --- Save parameters used for reference later ------------------------------------------------------------
            with open(str(MODEL_PATH / "parameters_used.json"), "w") as file:
                json.dump(config, file, indent=4)

            #
            start_datetime = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(MODELS_FOLDER / model_name / "log.txt", "a") as f:
                f.write(start_datetime)

            logger.info("SAVED USED PARAMETERS UNDER: "+str(MODEL_PATH / "parameters_used.json"))

        # Get Dataset / Setup DataLoader
        if USE_TEST_DATASET:
            test_dataset = GameStateDataset(max_replays=MAX_TEST_REPLAYS,
                                            data_folder=SOKU_DATA_DIRECTORY / "test_replays",
                                            label_smoothing=False,
                                            oversampling=False)

        dataset = GameStateDataset(max_replays=MAX_TRAINING_REPLAYS,
                                   data_folder=SOKU_DATA_DIRECTORY / "training_replays",
                                   label_smoothing=True,
                                   oversampling=config["DATA_SETTINGS"]["TAG_QUOTAS_ACTIVE"])

        # Copy meta_stats.json from dataset generation over for easy reference
        if is_new_model:
            meta_source_file = SOKU_DATA_DIRECTORY / "training_replays" / "meta_stats.json"
            shutil.copy(str(meta_source_file), str(MODEL_PATH))
            logger.info("COPIED META STATS FILE TO MODEL DIRECTORY")

        # In this context, dataset is directly holding it! No need to load the file
        set_scaler_tensors(mean_para=dataset.standard_scale_paras["mean"], scale_para=dataset.standard_scale_paras["scale"])

        # Define Sampler
        logger.info("CHECKING MAX_SAMPLES...")
        MAX_SAMPLES = config["TRAINING_SETTINGS"]["MAX_SAMPLES"]
        if MAX_SAMPLES <= 0:
            MAX_SAMPLES = None

        logger.info(f"MAX_SAMPLES: {MAX_SAMPLES}")

        if USE_TEST_DATASET:
            test_indices = torch.randperm(len(test_dataset))[:MAX_SAMPLES]
            test_subset = Subset(test_dataset, test_indices)
            # test_sampler = RandomSampler(test_dataset, replacement=False, num_samples=MAX_SAMPLES)
            test_loader = DataLoader(test_subset,
                                     batch_size=MODEL_BATCH_SIZE,
                                     pin_memory=True,
                                     shuffle=True)

        # data_sampler = RandomSampler(dataset, replacement=False, num_samples=MAX_SAMPLES)
        all_indices = torch.randperm(len(dataset))[:MAX_SAMPLES]
        subset = Subset(dataset, all_indices)
        data_loader = DataLoader(subset,
                                 batch_size=MODEL_BATCH_SIZE,
                                 pin_memory=True,
                                 shuffle=True)

        # --- BUILD MODEL ---------------------------------------------------------------------------------------------
        # In case the model is not new, it will load from "model.pth", which is the most recent one.
        model_folder_name = None if is_new_model else MODEL_PATH
        model_file_name = "model.pth" # Default

        # Seed Model Stuff
        if USE_SEED_MODEL:
            target_file_path = MODELS_FOLDER / SEED_MODEL_FOLDER / SEED_MODEL_FILE
            if target_file_path.exists() and target_file_path.is_file():
                logger.info("USING SEEDED MODEL:", target_file_path)
            else:
                logger.error(f"ERROR USING SEEDED MODEL UNDER PATH: {target_file_path} FOLDER OR FILE MIGHT NOT EXIST.")

            model_file_name = SEED_MODEL_FILE
            model_folder_name = MODELS_FOLDER / SEED_MODEL_FOLDER

        model = get_model(device=DEVICE, use_existing=((not is_new_model) or USE_SEED_MODEL),
                          config_path=Path(MAIN_DIR / "train_config.json"), model_folder_name=model_folder_name, model_name = model_file_name)

        # --- Define Loss Function/Optimizer --------------------------------------------------------------------------
        loss_fn = nn.BCEWithLogitsLoss(reduction="none",
                                       pos_weight=dataset.positive_weights.to(dtype=torch.float32, device=DEVICE))

        optimizer = optim.AdamW(model.parameters(),
                               lr=OPTIMIZER_LEARN_RATE,
                               weight_decay=OPTIMIZER_WEIGHT_DECAY)

        # GradScaler for Mixed Precision Training
        scaler = GradScaler(enabled=USE_MIXED_PRECISION)

        # Learn rate scheduler
        if LR_SCHEDULER_ACTIVE:
            scheduler = CosineAnnealingLR(optimizer=optimizer,
                                          T_max=NUM_EPOCHS, eta_min=0)
        else:
            scheduler = None

        # ## TRAINING LOOP START ######################################################################################
        at_least_one_worked = False
        num_epochs = NUM_EPOCHS
        iteration = 0
        best_iteration = 0
        best_loss = 100000
        iterations_with_no_improvement = 0
        log_step = 0
        start_epoch = 0

        # --- LOAD CHECKPOINT IF AVAILABLE ----------------------------------------------------------------------------
        if not is_new_model:
            checkpoint = load_checkpoint(filepath=checkpoint_file_path, optimizer=optimizer, scheduler=scheduler, device=DEVICE)
            logger.info(f"Loaded Checkpoint, resuming from epoch {checkpoint['epoch']} with loss {checkpoint['loss']}")
            iteration = checkpoint['epoch']
            best_iteration = checkpoint['best_iteration']
            best_loss = checkpoint['best_loss']
            log_step = checkpoint['log_step']
            start_epoch = iteration + 1

        for epoch in tqdm(range(start_epoch, num_epochs), initial=start_epoch, total=num_epochs):
            # Training
            train_loss, log_step = train_step(model=model,
                                    trainloader=data_loader,
                                    optimizer=optimizer,
                                    loss_fn=loss_fn,
                                    scaler=scaler,
                                    log_writer=writer,
                                    log_step=log_step,
                                    use_mixed_precision=USE_MIXED_PRECISION,
                                    gradient_clipping=USE_GRADIENT_CLIPPING,
                                    gradient_clip_norm=GRADIENT_CLIPPING_MAX_NORM,
                                    log_gradients=RECORD_GRADIENTS)

            # Testing
            if USE_TEST_DATASET:
                test_results = test_step(model=model,
                                      testloader=test_loader,
                                      loss_fn=loss_fn,
                                      use_mixed_precision=USE_MIXED_PRECISION)
            else:
                # Just barf some shit on here
                test_results = {
                    'test_loss': 0,
                    'l1': 0,
                    'l2': 0,
                    'avg_hamming_dist': 0,
                }

            # Print out whats happening
            if scheduler is not None:
                sched_last_lr = scheduler.get_last_lr()
            else:
                sched_last_lr = -1

            logger.info(f"Epoch: {epoch} | Train loss: {train_loss:.4f} | Test loss: {test_results['test_loss']:.4f} "
                  f"| L1: {test_results['l1']:.4f} | L2: {test_results['l2']:.4f} | Avg. Ham. Dist.: {test_results['avg_hamming_dist']:.4f} | Sched-LR: {sched_last_lr}")

            # Tensorboard Logging
            if writer is not None:
                writer.add_scalars('Loss', {"Train": train_loss, "Test": test_results['test_loss']}, iteration)
                writer.add_scalar('L1', test_results['l1'], iteration)
                writer.add_scalar('L2', test_results['l2'], iteration)
                writer.add_scalar('Avg. Ham. Dist.', test_results['avg_hamming_dist'], iteration)

            # --- CHECKPOINTING ---------------------------------------------------------------------------------------
            checkpoint_path = str(MODEL_PATH / "checkpoint.pt")
            save_checkpoint(filepath=checkpoint_path,optimizer=optimizer, scheduler=scheduler, epoch=iteration, loss=train_loss,
                            best_loss=best_loss, best_iteration=best_iteration, log_step=log_step)

            # Early Stopping
            if (train_loss + EARLY_STOPPING_IMPROVEMENT_THRESHOLD) < best_loss:
                logger.info(f"NEW BEST ITERATION: {iteration} WITH LOSS {train_loss}")
                logger.info("SAVING MODEL...")
                best_iteration = iteration
                best_loss = train_loss
                iterations_with_no_improvement = 0
                model_file = "model.pth"
                if train_loss < config["TRAINING_SETTINGS"]["MIN_LOSS_SNAPSHOT_SAVE_THRESHOLD"]:
                    logger.info("SAVING SNAPSHOT OF THIS MODEL...")
                    model_file = "model_e" + str(iteration) + ".pth"

                save_model(model=model, scaler_dict=dataset.standard_scale_paras, save_path=(MODEL_PATH / model_file))

                # Evaluate
                if AUTO_EVAL_ACTIVE and (train_loss < config["TRAINING_SETTINGS"]["MIN_LOSS_SNAPSHOT_SAVE_THRESHOLD"]):
                    logger.info("EVALUATING...")
                    # -1 if auto_eval fails for some reason, something number 0.3324623 otherwise.
                    score = auto_eval(model_folder=model_name, model_name=model_file)  # Genius Naming Scheme
                    logger.info("EVALUATION SCORE: "+str(score))
            else:
                iterations_with_no_improvement += 1
                if iterations_with_no_improvement > EARLY_STOPPING_EPOCH_THRESHOLD:
                    logger.info("NO IMPROVEMENT COULD BE MADE WITHIN "+str(EARLY_STOPPING_EPOCH_THRESHOLD) +" EPOCHS")
                    logger.info("EARLY STOPPING AT ITERATION: "+str(iteration))
                    break

            # ALWAYS save the most recent model as "model.pth"
            save_model(model=model, scaler_dict=dataset.standard_scale_paras, save_path=(MODEL_PATH / "model.pth"))

            # Learning rate scheduler
            if LR_SCHEDULER_ACTIVE and (scheduler is not None):
                scheduler.step()

            iteration += 1

            # Mark that at least one epoch went through
            at_least_one_worked = True
        # ## TRAINING LOOP END ########################################################################################

        with open(MODELS_FOLDER / model_name / "log.txt", "a") as f:
            f.write("   "+str(best_loss))

        logger.info("END OF TRAINING LOOP REACHED.")
        logger.info("MOST RECENT, BEST MODEL CAN BE FOUND UNDER: "+str(MODEL_PATH / "model.pth"))
        logger.info("EXITING...")
        if writer is not None:
            writer.close()
    except Exception as e:
        logger.error(f"ERROR DURING DATASET CREATION: {e}")
        traceback.print_exc()

        # Only clean up if:
        # - It's a new model folder
        # - Not a single epoch made it through/we don't have a valid model saved
        if is_new_model and not at_least_one_worked:
            logger.info("CLEANING UP...")
            # Clean up folder
            shutil.rmtree(MODEL_PATH)
            # Clean up run
            shutil.rmtree(RECORD_RUN_PATH)
            logger.info("CLEANUP FINISHED... EXITING...")


if __name__ == "__main__":
    main()