"""Ignore synthetic episode-end action padding, including short corrections."""
import torch


def reduce_action_losses(losses, padding=None):
    if padding is None:
        valid = torch.ones_like(losses[..., 0], dtype=torch.bool)
    else:
        if tuple(padding.shape) != tuple(losses.shape[:2]):
            raise ValueError('action_is_pad shape must match the predicted action chunk')
        valid = ~padding.to(device=losses.device, dtype=torch.bool)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError('Training sample contains no real action labels')
    masked = losses * valid.unsqueeze(-1)
    per_sample = masked.sum(dim=(1, 2)) / (counts * losses.shape[-1])
    per_dim = masked.sum(dim=(0, 1)) / counts.sum()
    return per_sample, per_dim
