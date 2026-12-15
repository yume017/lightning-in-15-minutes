"""MNIST 画像を圧縮・復元するオートエンコーダ."""

import lightning
import torch
from torch import nn, optim


class LitAutoEncoder(lightning.LightningModule):
    """28x28 の画像を 3 次元のベクトルに圧縮し, 元の画像に復元するモデル.

    Args:
        hidden_dim: 中間層のユニット数.
        latent_dim: 圧縮後のベクトルの次元数.
        learning_rate: 学習率.
    """

    def __init__(self, hidden_dim: int = 64, latent_dim: int = 3, learning_rate: float = 1e-3) -> None:
        super().__init__()
        self.learning_rate = learning_rate
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 28 * 28),
        )

    def compute_loss(self, images: torch.Tensor) -> torch.Tensor:
        """画像を圧縮・復元し, 元の画像との差 (平均二乗誤差) を返す."""
        images_flat = images.view(images.size(0), -1)
        latent = self.encoder(images_flat)
        reconstructed = self.decoder(latent)
        return nn.functional.mse_loss(reconstructed, images_flat)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        images, _labels = batch
        loss = self.compute_loss(images)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self) -> optim.Optimizer:
        return optim.Adam(self.parameters(), lr=self.learning_rate)
