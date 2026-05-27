"""
Utility Script to monitor neuron activation statistics of a model to determine if extra hidden_units help out.
"""

import torch
import numpy as np

from SokuMimic.logger import get_logger, set_logger, PURPLE

logger = get_logger()
if logger is None:
    set_logger("NEURON_ACTIVATION_STATS", PURPLE)
    logger = get_logger()

from SokuMimic.data_processing.Tags import EXPERT_TAGS_LIST, VALUE_TO_NAME

activations = {}

def get_activation(name):
    def hook(model, input, output):
        # Extract hidden state - ignoring cell for uuuuhhhh convenience
        tensor = output[0].detach().cpu()
        # Append to tensor and build shit up over inference
        if name in activations:
            activations[name].append(tensor)
        else:
            activations[name] = [tensor]
    return hook

def analyze_activation(act_list):
    flat_activations = torch.cat([act.view(-1, act.size(-1)) for act in act_list], dim=0)
    mean_val = flat_activations.mean(dim=0).numpy()
    std_val = flat_activations.std(dim=0).numpy()
    return mean_val, std_val

def activation_stats(save_folder, threshold_std=1e-3):
    path = str(save_folder / "neuron_activation_stats.txt")
    logger.info("Writing neuron_activation_stats to: "+str(path))
    with open(path, "w") as neuron_stats:
        for key, act_list in activations.items():
            mean_val, std_val = analyze_activation(act_list)
            print(f"Activation stats for {key}:", file=neuron_stats)
            print("Mean per hidden unit: "+str(mean_val), file=neuron_stats)
            print("Std per hidden unit: "+str(std_val), file=neuron_stats)

            # Check which ones are probably dead neurons
            inactive_units = np.sum(std_val < threshold_std)
            total_units = std_val.size
            print(f"Inactive/low-variance units (std < {threshold_std}): {inactive_units}/{total_units}\n", file=neuron_stats)

def hook_to_forwards(model):
    model.encoder.lstm.register_forward_hook(get_activation("encoder"))
    model.decoder.shared_decoder.lstm.register_forward_hook(get_activation("shared_decoder"))

    for val in EXPERT_TAGS_LIST:
        model.decoder.expert_heads[str(val)].lstm.register_forward_hook(get_activation(str(VALUE_TO_NAME[val])))