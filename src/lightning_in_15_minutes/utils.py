"""学習と推論の両方で使う関数."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Python の random, NumPy, PyTorch の乱数シードを固定する."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
