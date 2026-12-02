
# SVD Image Compression

## 1. プロジェクト概要

本プロジェクトは、特異値分解（Singular Value Decomposition: SVD）
を用いた画像圧縮を行うPythonプログラムである。

NumPy公式チュートリアルをもとに、人工知能応用特論Ⅰの講義で
学んだ内容を活用し、コードの可読性、保守性、再利用性および
解析の再現性を向上させることを目的として改善を行った。

## 2. 改善元のコード

- NumPy公式チュートリアル
- Linear algebra on n-dimensional arrays
- https://numpy.org/numpy-tutorials/tutorial-svd/

元コードのリポジトリ：
https://github.com/numpy/numpy-tutorials

元のチュートリアルおよび実行用に変換したコードは
`original/` ディレクトリに保存している。

## 3. 主な改善内容

1. uvによるPythonの実行環境および依存関係の管理
2. Gitによるソースコードの変更履歴の管理
3. ディレクトリ構造の整理
4. 画像処理、SVD、可視化、結果保存のモジュール化
5. 型ヒントおよびdocstringの追加
6. 縮約SVDの利用と対角行列の明示的な生成の省略
7. pytestによる自動テストの導入
8. Ruffによるコード品質および書式の統一
9. コマンドライン引数による解析条件の指定
10. 特異値、寄与率、累積寄与率、再構成誤差の計算・保存
11. JSON形式による解析条件と実行環境の記録
12. READMEによる実行手順の明文化

## 4. ディレクトリ構造

    ai-final-report/
    ├── original/
    │   ├── tutorial-svd.md
    │   └── svd_original.py
    ├── src/
    │   └── ai_final_report/
    │       ├── __init__.py
    │       ├── image.py
    │       ├── svd.py
    │       ├── visualization.py
    │       └── results.py
    ├── scripts/
    │   └── run_svd.py
    ├── tests/
    │   ├── test_image.py
    │   ├── test_svd.py
    │   └── test_results.py
    ├── outputs/
    ├── pyproject.toml
    ├── uv.lock
    ├── .gitignore
    └── README.md

- `original/`：改善前のコード
- `src/`：解析に使用する関数およびモジュール
- `scripts/`：解析を実行するスクリプト
- `tests/`：自動テスト用のコード
- `outputs/`：解析結果の保存先（実行時に生成）
- `pyproject.toml`：プロジェクトの設定
- `uv.lock`：依存関係のバージョン情報

## 5. 実行環境

動作確認に使用した環境は以下のとおりである。

| Software | Version |
|---|---|
| OS | Windows |
| Python | 3.13.16 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

パッケージ管理にはuvを使用する。

## 6. 環境構築

Gitおよびuvが利用可能な環境を用意する。

リポジトリを取得した後、プロジェクトのルートディレクトリで
以下のコマンドを実行する。

```bash
uv sync --locked
```

## 7. 解析の実行方法

### 基本的な実行方法

```bash
uv run python scripts/run_svd.py
```

デフォルトでは上位10個の特異成分を使用して画像を再構成する。

### 成分数を指定する場合

```bash
uv run python scripts/run_svd.py --k 50
```

### グラフを表示せずに保存する場合

```bash
uv run python scripts/run_svd.py --k 10 --no-show
```

### 保存先を指定する場合

```bash
uv run python scripts/run_svd.py --k 10 --output-dir outputs
```

### コマンドライン引数の確認

```bash
uv run python scripts/run_svd.py --help
```

| 引数 | 説明 | デフォルト値 |
|---|---|---|
| --k | 再構成に使用する成分数 | 10 |
| --output-dir | 解析結果の保存先 | outputs |
| --no-show | グラフの表示を省略 | 無効 |

使用データはSciPyが提供するサンプル画像
`scipy.datasets.face` である。
初回実行時にはインターネット接続が必要となる。

## 8. 出力ファイル

解析結果は成分数ごとに異なるディレクトリに保存される。

例えば、k = 10の場合は以下の構成となる。

    outputs/k_10/
    ├── original_color.png
    ├── original_grayscale.png
    ├── reconstructed_grayscale_k10.png
    ├── reconstructed_color_k10.png
    ├── singular_values.png
    ├── contribution_ratios.png
    ├── singular_values.csv
    ├── metrics.csv
    └── config.json

| ファイル | 内容 |
|---|---|
| original_color.png | 元のカラー画像 |
| original_grayscale.png | グレースケール画像 |
| reconstructed_grayscale_k10.png | 再構成した白黒画像 |
| reconstructed_color_k10.png | 再構成したカラー画像 |
| singular_values.png | 特異値のグラフ |
| contribution_ratios.png | 個別・累積寄与率のグラフ |
| singular_values.csv | 特異値と寄与率の数値データ |
| metrics.csv | 成分数、累積寄与率、相対再構成誤差 |
| config.json | 解析条件および実行環境の情報 |

同一の成分数および保存先で再実行した場合、
既存の出力ファイルは上書きされる。

## 9. 評価指標と解析結果

各特異成分の寄与率は、特異値の二乗を
全特異値の二乗和で除することで算出した。

また、再構成画像と元画像との差をFrobeniusノルムで評価し、
元画像のFrobeniusノルムで正規化した値を
相対再構成誤差として用いた。

グレースケール画像に対して上位10成分を使用した場合、
以下の結果が得られた。

| 評価項目 | 結果 |
|---|---:|
| 画像サイズ | 768 × 1024 |
| 全特異成分数 | 768 |
| 使用成分数 | 10 |
| 累積寄与率 | 95.4855% |
| 相対再構成誤差 | 0.212472 |

なお、本解析では画像データの中心化を行っていないため、
寄与率は行列の二乗ノルムに対する各特異成分の寄与を表す。

また、評価指標はグレースケール画像を対象としている。

## 10. 自動テスト

以下のコマンドでテストを実行できる。

```bash
uv run pytest -v
```

テスト内容は以下のとおりである。

- 画像の正規化
- グレースケール変換
- SVDによる特異値の計算
- 全成分および一部成分による行列の再構成
- 寄与率と再構成誤差の計算
- 寄与率と再構成誤差の数学的関係
- 不正な入力に対する例外処理
- CSVおよびJSONファイルの保存

全19項目のテストが成功することを確認した。

## 11. コード品質の確認

Ruffによるコードのチェック：

```bash
uv run ruff check .
```

自動修正：

```bash
uv run ruff check . --fix
```

コードの整形：

```bash
uv run ruff format .
```

改善前のコードを保持するため、
originalディレクトリはRuffの対象から除外している。

## 12. 再現性への配慮

- uv.lockによる依存関係の管理
- Gitによる変更履歴の管理
- 相対パスによる出力先の指定
- コマンドライン引数による解析条件の管理
- CSVによる数値データの保存
- JSONによる解析条件と実行環境の保存
- pytestによる計算結果の検証

本解析のSVD計算には乱数を使用していない。

## 13. 参考資料

- NumPy Tutorials:
  https://numpy.org/numpy-tutorials/tutorial-svd/
- NumPy:
  https://numpy.org/
- SciPy:
  https://scipy.org/
- uv:
  https://docs.astral.sh/uv/
- pytest:
  https://docs.pytest.org/
- Ruff:
  https://docs.astral.sh/ruff/


## 14. ライセンス

本プロジェクトは、NumPy公式チュートリアル
「Linear algebra on n-dimensional arrays」をもとに
改変・改善を行ったものである。

Original source:
https://github.com/numpy/numpy-tutorials/blob/main/content/tutorial-svd.md

Copyright (c) 2005-2023, NumPy Developers.

元コードはBSD 3-Clause Licenseに基づいて公開されている。
元コードの著作権表示およびライセンス条文は
LICENSE.txtに保持している。

本プロジェクトでは、講義課題としてモジュール化、
型ヒントの追加、自動テスト、コード品質の改善、
解析条件および結果の保存機能の追加などを行った。
