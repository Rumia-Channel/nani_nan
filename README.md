# Nani Nan
[n5-suzukiさんのpyopenjtalk](https://github.com/n5-suzuki/pyopenjtalk)で取り入れられていた「何」を「なに」か「なん」と読むかを判定するscikit-learnモデルを、[pyopenjtalk-plus](https://github.com/tsukumijima/pyopenjtalk-plus)で実装されていたonnx変換スクリプトをベースに、rust の ort クレートでも動作するように ZipMap を使わないように変更したものです。

## 使い方

1. uv sync
2. uv run python main.py

