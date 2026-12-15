"""学習済みモデルを読み込み, 画像を3次元のベクトルに変換するスクリプト (チュートリアルのステップ5).

実行方法 (先に scripts/train.py で学習しておく):
    uv run python scripts/use_model.py
"""

import torch

from lightning_in_15_minutes.model import LitAutoEncoder
from lightning_in_15_minutes.utils import set_seed

SEED = 42
CHECKPOINT_PATH = "lightning_logs/version_0/checkpoints/epoch=0-step=100.ckpt"
NUM_IMAGES = 4

set_seed(SEED)

model = LitAutoEncoder.load_from_checkpoint(CHECKPOINT_PATH)
encoder = model.encoder
encoder.eval()

fake_images = torch.rand(NUM_IMAGES, 28 * 28, device=model.device)
embeddings = encoder(fake_images)

print(f"{NUM_IMAGES} 枚の画像を3次元のベクトルに変換しました:")
print(embeddings)
