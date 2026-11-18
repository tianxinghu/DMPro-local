"""Device selection and temporary random state."""

from contextlib import contextmanager

import torch


def resolve_device(device):
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


@contextmanager
def seeded_rng(seed, device):
    """Seed training while restoring the caller's random states."""
    cuda_devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.manual_seed_all(seed)
        yield
