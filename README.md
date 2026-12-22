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
| s4 | 両クラスの注釈付き追加画像があるときのみ実施 | 704 |

各段階は前の段階の設定に変更を1つずつ加え、同じ種類の学習済みモデルから別々に学習します。RF-DETR（既定はSmall、Apache 2.0）を使用します。s0はCOCO車両4種だけ、学習後はこの車両検知と追加学習モデルを併用します。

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

成功したら、実験名を決めて実行します。`all` はLOCOの取得（約800MB）、分割、s0の測定、s1〜s3の学習と調整用評価、報告書作成を行います。条件を満たす追加データがあればs4も実行します。機種分けが済んでいれば最終試験まで進みます。

```bash
python run.py all --experiment trial1
```

- 途中で止まったら同じコマンドを再実行します。中断した学習は `last.ckpt` があれば再開します。
- 学習中は1周（Epoch）ごとの残り時間が表示されます。1段階は最大40周で、10周続けて改善しなければ早めに終わります。最初の1周の時間から、全体の長さを見積もれます。
- 段階ごとに `experiments/trial1/report/report.html` を更新します。未分類が残っているときは途中結果までで止まります。

### 手押し系の機種を分ける

LOCOの正解は、ハンドパレット、電動歩行式、乗るタイプを区別していません。調整用・試験用の両方を分類します。画像と分類結果は実験間で共有され、学習のやり直しは不要です。

```bash
python run.py label --split both
```

ブラウザで1〜4のキーを使い、ハンドパレット・電動歩行式・乗るタイプ・判別不能に分類します。調整用231件、試験用559件です。1件ごとに `labels/hand_truck_types.csv` に保存し、中断後は未分類の枠から再開します。完了したらターミナルで Ctrl+C を押し、次を実行します。

```bash
python run.py final --experiment trial1
```

分類途中の状況は `python run.py report --experiment trial1` で確認できます。未分類は「判別不能」と区別し、機種別・対象2機種の値は暫定とします。

### 選定条件

調整用だけで、両クラスそれぞれの適合率が下限（既定0.8）以上になる範囲で再現率が最大となる信頼度を選びます。下限未達の場合のF1最大値は参考用です。さらにフォークリフト再現率の下限（既定0.5）を満たす段階から、**ハンドパレットと電動歩行式を合算したクラス一致再現率**が最大のものを選びます。同点なら2クラスの誤検知数/画像の合計、次に推論時間が小さいものを優先します。既定の下限は設定例で、測定実績ではありません。

対象2機種が調整用にない場合や、選定条件を満たす段階がない場合は採用せず、試験用での検知も行いません。最終試験前に `selection.json` へ採用段階と信頼度を固定します。試験結果を見てから選び直すと測定が偏るため、同じ実験での再選定・再学習・機種分けの変更は受け付けません。`final` の再実行は中断からの再開や保存済み結果の確認用です。

### 結果

以下は `experiments/trial1/` からの相対パスです。`--experiment` を省略した場合は `experiments/default/` を使います。旧版の直下の `runs`・`results` は読み込みません。

| ファイル | 内容 |
|---|---|
| `report/report.html` | 報告書。検知率の比較表、大きさ別・機種別の結果、検知例と見逃し例 |
| `report/results.csv` | 同じ数値の一覧。Excelで開けます |
| `runs/s1` など | 学習したモデル |
| `experiment.json` / `selection.json` | 実験条件・データの照合情報 / 最終試験の固定条件 |

報告書を渡すときは、画像も含まれる `report` フォルダーごと渡してください。

### 手持ちの画像や動画で試す

```bash
python run.py predict --experiment trial1 --source 動画またはフォルダーのパス
```

最終試験と同じモデル、信頼度、重複除去を使い、枠を付けて `experiments/trial1/results/predict` に保存します。乗用車・トラック・バス・バイクは信頼度0.5で検知し、追加学習モデルの枠とIoUが0.5以上の車両枠は除きます。確定前の試用には `--stage s1` などを指定できます。

## 個別に実行する

```bash
python run.py download
python run.py prepare
python run.py eval --stage s0
python run.py train --stage s1
python run.py eval --stage s1
python run.py label --split both
python run.py final
```

最終試験の前に設定を変えて試す場合は、独自の名前を付けます。たとえば段階2の設定で、入力だけをさらに大きくする場合は次のとおりです。

```bash
python run.py train --stage s2_large --base s2 --resolution 832
python run.py eval --stage s2_large
```

- 独自段階は自動選定に含めません。明示的に `final --stage s2_large` とした場合も選定条件は適用します。
- `--model nano|small|medium`、`--min-precision 0.8`、`--min-forklift-recall 0.5` は実験の初回に指定します。後続コマンドでは同じ実験名を指定すれば復元します。
- モデル、データ、選定条件を変えるときは別の `--experiment` 名を使います。学習設定を変えるときは別の実験名または独自段階を使います。重み・検知条件が一致しない結果は再利用しません。

実験名を変えても、同じ倉庫で繰り返した最終試験は独立した検証にはなりません。比較は `eval`（調整用の倉庫）で行います。

### 追加データを増やす

段階4用のデータは自動取得しません。利用条件と両クラスの注釈漏れを確認したCOCO形式のデータを、実験開始前に次のように置いてください。

```text
data/extra/好きな名前/train/_annotations.coco.json
data/extra/好きな名前/train/画像ファイル
```

`prepare`（または `all`）は各データの `train` だけを読み、`valid` と `test` は使いません。`forklift` と、`hand_truck`・`pallet truck`・`pallet jack` などに対応する有効な正解枠が両方あるデータだけを採用します。変換結果と枚数を確認してください。LOCOやほかの追加画像とのバイト単位の重複は拒否しますが、再圧縮・切り抜き・連続フレームの重複や画像ごとの注釈漏れは自動判定できません。

## 困ったとき

**GPUを使えないと表示されたら**: `nvidia-smi` でGPUが見えるかを確認します。見えない場合はNVIDIAのドライバーを入れ直します。見える場合はGPUを使えない版のPyTorchが入っているので、`pip uninstall torch torchvision` のあと、公式ページのコマンドで入れ直します。

**`out of memory` と表示されたら**: `python run.py all --experiment trial2 --batch 4` のように別名で枚数を減らします。それでも足りなければ2、1と下げるか、`--model nano` にします。

**画像をダウンロードできない場合**: <https://go.mytum.de/239870> をブラウザで開いて保存し、`data/downloads/loco_dataset.zip` という名前で置いて再実行します。

## 結果を読むときの注意

- LOCOは人が歩きながら撮った画像で、固定カメラとは高さと角度が違います。現地での検知率を保証するものではありません。
- 存在検知率は出力枠のクラスを問わず、正解枠とのIoUが0.5以上なら検知とします。全クラスをまとめて信頼度順に1対1で照合します。クラス一致再現率は別に正しいクラス同士で照合します。s0は両クラスともクラス一致非対応で、HTMLは「—」、CSVは空欄です。
- 機種別に出せるのは再現率だけです。モデルは手押し系を1種類として検知するため、機種別の適合率とAP50は計算できません。
- 車系の正解がないため、車系を含む全体の適合率・誤検知率は測れません。推論時間は各画像のモデル処理と枠の統合の合計の中央値です。先頭5枚を除き、入出力と描画は含めません。

## 開発者向け

```bash
pip install pytest
python -m pytest tests
```
