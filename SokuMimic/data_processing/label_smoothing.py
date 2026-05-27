"""
Collection of label_smoothing functions.
Originally used under the idea that "smoothing out" the button inputs across timesteps could help the model learn.
Practical tests have however shown that this just makes the model, so I don't recommend using this.
"""

from SokuMimic.config_manager import get_config
import torch
import torch.nn.functional as F


def gaussian_kernel(smooth_window, smooth_sigma):
    """
    Helper function to return a 1D Gaussian kernel of shape (kernel_size) normalized to sum 1.
    """
    # Create array centered around 0
    x = torch.arange(smooth_window).float() - (smooth_window - 1) / 2
    # Compute 1D Gaussian
    g = torch.exp(-x.pow(2) / (2 * smooth_sigma ** 2))
    # Normalize to 1
    g = g / g.sum()
    return g


def smooth_labels_conv1d(labels_list):
    """
    "Smooths" out input labels for each replay to make it require less accuracy to get less loss.
    """
    config = get_config()
    LABEL_SMOOTH_WINDOW = config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIZE"]
    LABEL_SMOOTH_SIGMA = config["DATA_SETTINGS"]["LABEL_SMOOTHING_SIGMA"]

    labels = torch.tensor(labels_list, dtype=torch.float32)  # [all_labels_len, label_n]
    seq_len, n_buttons = labels.shape

    # Reshape: to [1(batch), n_buttons, seq_len]
    labels_t = labels.T.unsqueeze(0)

    # Construct Gaussian kernel for 1DConv
    g = gaussian_kernel(LABEL_SMOOTH_WINDOW, LABEL_SMOOTH_SIGMA)  # Shape [kernel_size]
    g = g.view(1, 1, -1)  # [1, 1, kernel_size]
    g = g.expand(n_buttons, 1, LABEL_SMOOTH_WINDOW)  # [n_buttons, 1, kernel_size]

    # Apply grouped conv
    # Groups = n_buttons, meaning every "channel" gets its own filter
    pad = (LABEL_SMOOTH_WINDOW - 1) // 2

    smoothed = F.conv1d(labels_t, g, padding=pad, groups=n_buttons)  # shape: [1, n_buttons, seq_len]

    # Reshape back to [seq_len, n_buttons]
    smoothed = smoothed.squeeze(0).T

    # Turn back into a list
    smoothed = smoothed.tolist()

    return smoothed
