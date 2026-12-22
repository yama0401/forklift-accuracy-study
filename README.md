# カメラ設置前の検知率向上テスト

カメラを設置する前に、公開データだけでフォークリフトと手押し系（ハンドパレット、電動歩行式など）の検知率をどこまで上げられるかを試し、報告書を作るためのスクリプト一式です。GPU付きのPC（Windows / Linux）で実行します。

## 試す内容

公開データ [LOCO](https://github.com/tum-fml/loco) は5か所の倉庫で撮影されています。同じ場所の似た画像で試験しないように、倉庫ごとに分けて使います。

| 用途 | 倉庫 | 画像 | フォークリフト | 手押し系 |
|---|---|---|---|---|
| 学習 | 1・3・5 | 2,825枚 | 341枠 | 2,037枠 |
| 調整（段階の比較、信頼度の決定） | 2 | 1,070枚 | 138枠 | 231枠 |
| 最終試験 | 4 | 1,202枚 | 119枠 | 559枠 |

| 段階 | 内容 | 入力の大きさ |
|---|---|---|
| s0 | 学習済みモデルのまま（比較の基準） | 標準 |
| s1 | フォークリフトと手押し系を追加学習 | 512 |
| s2 | 入力画像を大きくする | 704 |
| s3 | 明るさ・向き・隠れ方の変化を加える | 704 |
| s4 | 他の公開画像を追加 | 704 |

各段階は、前の段階の設定に1つずつ改善を足したものです。信頼度は段階ごとに自動で決め、信頼度0.5のままの再現率も報告書に並べます。モデルは RF-DETR（Small、Apache 2.0）です。

## 準備

Python 3.10以上（3.11か3.12を推奨）と、20GB以上の空き容量が必要です。GPUのメモリは8GB以上を推奨します。

**Windows（PowerShell）**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

続けて、[PyTorchの公式ページ](https://pytorch.org/get-started/locally/)で「Windows / Pip / Python / CUDA」を選び、表示されたコマンドを実行します。**この手順を飛ばすと、GPUを使えない版が入ります。** そのあと次を実行します。

```powershell
pip install -r requirements.txt
python run.py check
```

`Activate.ps1` が拒否された場合は、`Set-ExecutionPolicy -Scope Process RemoteSigned` を実行してからやり直してください。

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py check
```

## 実行

最初に、ダミー画像で一連の流れが動くかを確かめます。本番のデータや結果には影響しません。

```bash
python run.py selftest
```

成功したら、本番をまとめて実行します。データの取得（約800MB）から、段階0〜4の学習と評価、最終試験、報告書の作成まで進みます。

```bash
python run.py all
```

- 途中で止まっても、同じコマンドで続きから再開します。
- 学習中は1周（Epoch）ごとの残り時間が表示されます。1段階は最大40周で、10周続けて改善しなければ早めに終わります。最初の1周の時間から、全体の長さを見積もれます。
- 段階が1つ終わるたびに報告書を更新するので、途中でも `report/report.html` で確認できます。

### 手押し系の機種を分ける

LOCOの正解は、ハンドパレット、電動歩行式、乗るタイプを区別していません。機種別の検知率を出すには、画像を見て分ける作業が必要です。

```bash
python run.py label
python run.py report
```

ブラウザが開くので、1〜4のキーで分類します。最終試験用は559件です。1件ごとに保存されるため、途中でやめても続きから始められます。`--split both` を付けると、調整用の231件も分類できます。学習をやり直す必要はなく、学習の前後どちらに行っても構いません。

### 結果

| ファイル | 内容 |
|---|---|
| `report/report.html` | 報告書。検知率の比較表、大きさ別・機種別の結果、検知例と見逃し例 |
| `report/results.csv` | 同じ数値の一覧。Excelで開けます |
| `runs/s1` など | 学習したモデル |

報告書を渡すときは、画像も含まれる `report` フォルダーごと渡してください。

### 手持ちの画像や動画で試す

```bash
python run.py predict --source 動画またはフォルダーのパス
```

最も良かった段階のモデルでフォークリフトと手押し系を、学習済みモデルで乗用車・トラック・バス・バイクを検知し、枠を付けて `results/predict` に保存します。フォークリフトと重なる `truck` の枠は取り違えとみなして消します。

## 個別に実行する

```bash
python run.py download
python run.py prepare
python run.py eval --stage s0
python run.py train --stage s1
python run.py eval --stage s1
python run.py final
```

設定を変えて試す場合は、独自の名前を付けます。たとえば段階2の設定で、入力だけをさらに大きくする場合は次のとおりです。

```bash
python run.py train --stage s2_large --base s2 --resolution 832
python run.py eval --stage s2_large
```

- `--model nano|small|medium`: モデルの大きさ。段階を比べるときは同じ大きさにそろえてください。
- `--min-precision 0.8`: 信頼度を決めるときの適合率の下限。見逃しを減らすことを優先するなら下げます。`eval`、`final`、`report` で同じ値を使ってください。

**`final` は最後に1回だけ実行してください。** 最終試験の結果を見て設定を選び直すと、実力より高い数値になります。比較は `eval`（調整用の倉庫）で行います。

### 追加データを増やす

段階4では、[forklift-object-detection](https://huggingface.co/datasets/keremberke/forklift-object-detection)（421枚、CC BY 4.0）を自動で追加します。このデータには手押し系の正解がありません。

手押し系を含むデータを足す場合は、COCO形式で書き出したフォルダーを `data/extra/好きな名前/` に置き、`prepare` を実行してから段階4を学習します。`pallet truck` や `pallet jack` などのクラス名は、手押し系に自動で対応づけます。使う前にライセンスを確認してください。

## 困ったとき

**GPUを使えないと表示されたら**: `nvidia-smi` でGPUが見えるかを確認します。見えない場合はNVIDIAのドライバーを入れ直します。見える場合はGPUを使えない版のPyTorchが入っているので、`pip uninstall torch torchvision` のあと、公式ページのコマンドで入れ直します。

**`out of memory` と表示されたら**: `python run.py all --batch 4` のように枚数を減らします。それでも足りなければ2、1と下げるか、`--model nano` にします。止まった段階を違うモデルでやり直すときは、`runs` の中のその段階のフォルダーを消してください。

**画像をダウンロードできない場合**: <https://go.mytum.de/239870> をブラウザで開いて保存し、`data/downloads/loco_dataset.zip` という名前で置いて再実行します。

## 結果を読むときの注意

- LOCOは人が歩きながら撮った画像で、固定カメラとは高さと角度が違います。現地での検知率を保証するものではありません。
- 段階0のフォークリフトは、`car`・`truck`・`bus` のどれかで検知できれば正解と数えます。手押し系に当たるクラスはないため、0%として扱います。
- 機種別に出せるのは再現率だけです。モデルは手押し系を1種類として検知するため、機種別の適合率とAP50は計算できません。
- 乗用車やトラックの検知率は、LOCOに正解がないため測っていません。

## 開発者向け

```bash
pip install pytest
python -m pytest tests
```
