"""MNIST でオートエンコーダを学習するスクリプト (チュートリアルのステップ3・4).

実行方法:
    uv run python scripts/train.py

学習の記録と学習済みモデルは lightning_logs/ に保存される.
"""

import lightning
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from lightning_in_15_minutes.model import LitAutoEncoder
from lightning_in_15_minutes.utils import set_seed

SEED = 42
DATA_DIR = "data"
MAX_EPOCHS = 1
LIMIT_TRAIN_BATCHES = 100

set_seed(SEED)

dataset = MNIST(DATA_DIR, download=True, transform=ToTensor())
train_loader = DataLoader(dataset)

model = LitAutoEncoder()
trainer = lightning.Trainer(limit_train_batches=LIMIT_TRAIN_BATCHES, max_epochs=MAX_EPOCHS)
trainer.fit(model=model, train_dataloaders=train_loader)
