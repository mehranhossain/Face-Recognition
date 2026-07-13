import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += value * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count else 0.0


def accuracy(logits, target):
    pred = logits.argmax(dim=1)
    return (pred == target).float().mean().item()


def save_checkpoint(path, backbone, head, class_to_idx, config, epoch, best_val_acc):
    torch.save(
        {
            "backbone_state": backbone.state_dict(),
            "head_state": head.state_dict(),
            "class_to_idx": class_to_idx,
            "config": config,
            "epoch": epoch,
            "best_val_acc": best_val_acc,
        },
        path,
    )


def load_checkpoint(path, map_location=None):
    return torch.load(path, map_location=map_location, weights_only=False)
