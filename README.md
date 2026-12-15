# lightning-in-15-minutes

PyTorch Lightning 公式チュートリアル「[Lightning in 15 minutes](https://lightning.ai/docs/pytorch/stable/home/introduction)」のステップ1〜6を、講義で学んだ内容を使って書き直したものです。
変更前のコードは `docs/original_tutorial.md` にあります。

## 動かし方

```bash
uv sync                              # ライブラリを入れる
uv run pytest                        # テストする
uv run python scripts/train.py       # 学習する (MNIST は data/ に自動でダウンロードされる)
uv run python scripts/use_model.py   # 学習済みモデルを使う
uv run tensorboard --logdir .        # 学習の様子を見る (http://localhost:6006/)
```

## 変更点

- uv でライブラリを管理した
- ファイルを役割ごとに分けた
- 型ヒントを付け、変数名をわかりやすくし、Ruff でチェックした
- 乱数シードを固定した
- pytest でテストを書いた
