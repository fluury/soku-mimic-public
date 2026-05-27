"""
Collection of Save/Load for model checkpoints.
Used to save the current training process and load in case of unexpected terminations.
"""

import torch

def save_checkpoint(optimizer, scheduler, epoch, loss, filepath, best_loss, best_iteration, log_step):
    checkpoint = {
        'epoch': epoch,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'loss': loss,
        'torch_random_state': torch.get_rng_state(),
        "best_loss": best_loss,
        "best_iteration": best_iteration,
        "log_step": log_step
    }
    torch.save(checkpoint, filepath)

def load_checkpoint(filepath, optimizer, scheduler, device):
    checkpoint = torch.load(filepath, weights_only=False, map_location=torch.device(device))
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint