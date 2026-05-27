"""
Playground file to test model metrics for a test loop.
May be outdated/deprecated, haven't used it in a while.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from SokuMimic.data_processing.dataset import GameStateDataset
from SokuMimic.config_manager import get_config, load_config, MODELDATA_DIR, DEVICE, MAIN_DIR, PARENT_DIR, \
    set_scaler_tensors
from SokuMimic.model.model import get_model


def compute_marginal_frequencies(y_data):
    """
    y_data: [batch_size, seq_len, buttons]
    Returns 1D array [batch_size] of average usage for each button
    """
    batch_size, seq_len, buttons = y_data.shape
    # Sum across all sequences and timesteps for each button
    total_counts = np.sum(y_data, axis=(0, 1))  # shape [batch_size]
    # Divide by total number of timesteps across all sequences
    freq = total_counts / (batch_size * seq_len)
    return freq


def metric_marginal_distribution(y_test,y_pred):
    """
    y_test = real button press sequences from test set [batch_size, seq_len, buttons]
    y_pred = predicted button sequences from model [batch_size, seq_len, buttons]
    Expects multi-hot encoded arrays.
    """
    freq_real = compute_marginal_frequencies(y_test) # [batch_size]
    freq_pred = compute_marginal_frequencies(y_pred) # [batch_size]

    # L1 Distance (0 = identical dist, 2 = "opposite" dists. E.g. 1 = half of preds are mismatched)
    # Sensitive to all differences (including small ones)
    l1_dist = np.sum(np.abs(freq_real - freq_pred))
    # L2 Distance (0 to sqrt(2), penalizes large differences more)
    # Sensitive to LARGE errors (squaring magnifies outliers)
    l2_dist = np.sqrt(np.sum((freq_real - freq_pred) ** 2))
    return l1_dist, l2_dist


if __name__ == "__main__":
    load_config()
    config = get_config()
    SOKU_DATA_DIRECTORY = MODELDATA_DIR / "data" / config["DATA_SETTINGS"]["DATA_DIRECTORY"]
    MODEL_DIRECTORY = MODELDATA_DIR / "models"
    INFERENCE_THRESHOLD = 0.75

    # Load Test Data
    test_dataset = GameStateDataset(max_replays=config["TRAINING_SETTINGS"]["MAX_TEST_REPLAYS"], data_folder=SOKU_DATA_DIRECTORY / "test_replays", label_smoothing=False)
    set_scaler_tensors(mean_para=test_dataset.standard_scale_paras["mean"], scale_para=test_dataset.standard_scale_paras["scale"])
    test_loader = DataLoader(test_dataset,
                             batch_size=config["TRAINING_SETTINGS"]["BATCH_SIZE"],
                             shuffle=True)

    # Load Test Model
    model_folder = "model_200000"
    model_name = "model_e79.pth"
    test_model = get_model(device=DEVICE, use_existing=True, config_path=Path(MAIN_DIR / "train_config.json"),
                           model_folder_name=model_folder, model_name=model_name)
    loaded_checkpoint = torch.load(f=str(MODEL_DIRECTORY / model_folder / model_name), weights_only=False, map_location=torch.device(DEVICE))
    standard_scale_paras = loaded_checkpoint["scaler_state_dict"]

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=test_dataset.positive_weights.to(dtype=torch.float32, device=DEVICE))

    # Test Metrics
    test_loss = 0
    test_model.eval()

    # L1/L2 distance variables
    # L1 = Manhattan Distance =  sum of absolute differences between corresponding components of two vectors.
    # L2 = Euclidean Distance = straight-line distance between two points in eucldiean space.
    N_BUTTONS = 10
    real_counts = np.zeros(N_BUTTONS)
    pred_counts = np.zeros(N_BUTTONS)
    total_steps = 0

    # Hamming Distance Variables
    # Number of positions at which corresponding elements are different.
    total_distance = 0
    total_sequences = 0

    with torch.inference_mode():
        for data in test_loader:
            # Run data through Model
            input_batch = data
            label_batch = data["label_seq"]
            weight_batch = data["weight"]
            tags_batch = data["tags"]
            np_label_batch = label_batch.cpu().numpy()
            outputs, _ = test_model(input_batch, config["MODEL_SETTINGS"]["PREDICTION_SEQUENCE_LENGTH"])

            # Calculate Loss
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

        test_loss /= len(test_loader)
        print("test_loss", test_loss)

        avg_hamming_dist = total_distance / total_sequences
        print("Avg. Hamming Distance:", avg_hamming_dist)

        # Convert to freqs
        freq_real = real_counts / total_steps
        freq_pred = pred_counts / total_steps

        # Now compute L1, L2, KL once
        l1 = np.sum(np.abs(freq_real - freq_pred))
        l2 = np.sqrt(np.sum((freq_real - freq_pred) ** 2))
        print(l1, l2)