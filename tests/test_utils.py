import torch

from lightning_in_15_minutes.utils import set_seed


def test_set_seed_gives_same_random_numbers():
    # Arrange & Act
    set_seed(0)
    first = torch.rand(3)
    set_seed(0)
    second = torch.rand(3)

    # Assert
    assert torch.equal(first, second)
