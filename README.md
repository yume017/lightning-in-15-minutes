# 人工知能応用特論Ⅰの期末課題

Lightning in 15 minutes (https://lightning.ai/docs/pytorch/stable/home/introduction) のコードを書き直したもの

## 実行方法

```bash
uv sync
uv run pytest
uv run python scripts/train.py
uv run python scripts/use_model.py
uv run tensorboard --logdir .
```