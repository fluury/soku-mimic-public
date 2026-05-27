"""
Collection of scaling functions used during Dataset creation and inference.
Scales numerical values so large values don't blow up gradients, and also calculates positive weights for "rare"
button inputs.
"""

from sklearn.preprocessing import StandardScaler
import numpy as np


def calculate_pos_weights(labels):
    """
    Calculcates pos_weights for the labels for BCEWithLogitsLoss, aka how much "missing" positive ones should be
    weighted in the Loss.
    """
    positive_counts = labels.sum(dim=0)
    total_counts = labels.size(0)
    negative_counts = total_counts - positive_counts

    positive_weights = negative_counts / (positive_counts + 0.00001)
    return positive_weights


def calculate_scaler_parameters(inputs):
    # Extract numerical features
    numerical_features = np.array([d["numerical_features"] for d in inputs])

    # Fit the StandardScaler
    scaler = StandardScaler()
    scaler.fit(numerical_features)
    mean = scaler.mean_
    scale = scaler.scale_

    # Return scaling parameters
    # These are just numpy arrays
    return {"mean": mean, "scale": scale}
