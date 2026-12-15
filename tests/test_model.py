import pytest
import torch

from lightning_in_15_minutes.model import LitAutoEncoder


@pytest.fixture
def model() -> LitAutoEncoder:
    torch.manual_seed(0)
    return LitAutoEncoder()


@pytest.mark.parametrize("batch_size", [1, 8])
def test_encoder_output_shape(model, batch_size):
    # Arrange
    images = torch.rand(batch_size, 1, 28, 28)

    # Act
    latent = model.encoder(images.view(batch_size, -1))

    # Assert
    assert latent.shape == (batch_size, 3)


def test_loss_is_non_negative(model):
    # Arrange
    images = torch.rand(4, 1, 28, 28)

    # Act
    loss = model.compute_loss(images)

    # Assert
    assert loss.item() >= 0.0
