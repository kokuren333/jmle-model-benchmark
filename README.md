# MedGemma 2 / Gemma 4 ローカルベンチ（JMedQA・医師国家試験）

Google の医療特化モデル **MedGemma 2** と、その素のベースモデル **Gemma 4** を、日本の医師国家試験問題 **JMedQA（2018–2026、3,556問）** で比較するローカル実行ベンチマークです。

評価プロトコルは旧リポジトリ [jev-jmle-benchmark](https://github.com/kokuren333/jev-jmle-benchmark) で確立したものをそのまま引き継ぎ、データ読込・採点（`scripts/score.py`）・統計処理は無改変で使用しています。本リポジトリの対象は「ローカルモデルを同じ物差しで測る」拡張部分だけです。jev 本体の論文・結果は旧リポジトリを見てください。

> **留保（著者指示による明記）**
> 著者は途中で飽きて検証し切れていません。R 条件（推論あり）の本検証（層化抽出300問）は未実施であり、推論効果に関する記述はすべて dev 20問の速報に基づく仮説です。推論予算 dev の第2段は途中で中断しています。完了しているのは D 条件（推論なし）の全件評価と、推論予算 dev の第1段までです。

## 旧リポジトリ（jev）との比較

| | jev（旧リポジトリ） | 本ベンチ |
|---|---|---|
| 対象モデル | Jev（`typesafe/jev-1.13`、クラウド API） | MedGemma 2 / Gemma 4（ローカル実行、llama.cpp） |
| 問題集合 | JMedQA 3,556問（2018–2026） | **同一の 3,556問** |
| 確率の取得 | API が返す選択肢ごとのネイティブ確率 | 回答位置の次トークン logprob から選択肢集合内で復元・正規化 |
| 主結果（exact-set 正答率） | **88.58%**（3,150/3,556） | 61.00% – 80.76%（モデルによる。下表） |
| 実行環境 | クラウド API | RTX 3080 20GB 1台 |

jev の 88.58% は別モデル・別条件（API ネイティブ確率）の参考値であり、同条件の直接比較ではありません。本ベンチの狙いは「同一データセット・同一採点で、ローカルモデル同士（とくに医療特化 vs 素のベース）を比べる」ことです。

## 主結果：D 条件（推論なし）全件 3,556問

D 条件ではモデルに生成させず、プロンプト＋回答接頭辞「回答：**」の直後にある選択肢ラベル（a–e）の確率を読み取って予測とします。1問あたり1回の forward で、較正指標（NLL / Brier / ECE）まで計算できます。

| モデル | 精度 | exact-set | Wilson 95% CI | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| Gemma 4 26B A4B | Q4_K_M | **80.76%** | [79.44, 82.03] | 1.0320 | 0.2557 | 0.1192 |
| MedGemma 2 26B A4B | Q4_K_M | 77.02% | [75.61, 78.38] | 0.8438 | 0.2969 | 0.1308 |
| Gemma 4 E4B | BF16 | 63.02% | [61.42, 64.59] | 1.2713 | 0.5116 | 0.1986 |
| MedGemma 2 E4B | BF16 | 61.00% | [59.38, 62.59] | 1.2714 | 0.5201 | 0.1949 |

同一問題での paired 解析でも、**素の Gemma 4 が医療特化の MedGemma 2 を両サイズで有意に上回りました**（E4B：−2.02pt [−3.19, −0.86]、p=0.00078／26B：Gemma が +3.74pt [+2.59, +4.90]、p=2.9e-10）。全モデルとも自信過剰です（ECE 0.119–0.199）。

## dev 速報：R 条件（推論あり）

推論を生成させてから同じ確率抽出で採点する R 条件は、予算 dev の第1段（20問）までしか測っていません。この20問では MedGemma が両サイズで +15pt、Gemma が 0〜+5pt と、「特化の恩恵は思考させて初めて現れる」可能性が示唆されましたが、**n=20 の速報であり仮説です**。また MedGemma 2 E4B は 8,192 トークンの推論予算でも 6割の問題で思考が閉じませんでした（再考を繰り返すタイプ）。

本検証（全モデル共通の層化抽出300問、`splits/reasoning_eval_300_v1`）は未実施です。再開手順は中間報告に記載しています。

## 生成速度（実務値）

llama.cpp / RTX 3080 20GB での推論生成速度の実測です。

| モデル | 生成速度（中央値） |
|---|---|
| MedGemma 2 E4B（BF16） | 61.3 tok/s |
| Gemma 4 E4B（BF16） | 61.4 tok/s |
| MedGemma 2 26B A4B（Q4_K_M） | 125.3 tok/s |
| Gemma 4 26B A4B（Q4_K_M） | 125.4 tok/s |

D 条件は生成を伴わないため全件でも数分で終わります（1問あたり E4B 約80ms / 26B 約134ms）。

## 詳細

- 中間報告（数値の出典・条件定義・完了状態・再開手順）：[reports/INTERIM_REPORT.md](reports/INTERIM_REPORT.md)
- ローカルランナーの設計メモ：[docs/LOCAL_RUNNER_NOTES.md](docs/LOCAL_RUNNER_NOTES.md)、[protocol/MEDGEMMA2_EXTENSION.md](protocol/MEDGEMMA2_EXTENSION.md)
- 実行結果の生データ：`runs/`（各ランの items.jsonl / summary.json / manifest.json、paired 解析 `runs/paired_d_analysis.json`）

## 再現手順

前提：NVIDIA GPU（20GB 級を想定）、Python 3.12、ビルド済み llama.cpp。

1. **環境構築**
```bash
python3.12 -m venv.venv &&.venv/bin/pip install -r environment/requirements-lock.txt
```
2. **データ取得**（JMedQA は上流から取得します。本リポジトリは問題文・画像を再配布しません）
```bash
.venv/bin/python scripts/download_data.py
```
3. **llama.cpp**：commit `017c3a785bf2118947b3593f5f7696d4225f0306` を CUDA 有効でビルドしてください。
4. **モデルの取得と GGUF 変換**：Hugging Face から元ウェイト（BF16 safetensors）を取得します。MedGemma 2 は HAI-DEF の利用条件への同意が必要です（モデル重み自体は本リポジトリに含みません）。
```bash
# 例：E4B（BF16 のまま変換）
python convert_hf_to_gguf.py <model_dir> --outfile <model>-BF16.gguf --outtype bf16
# 例：26B（BF16 をマスターとして Q4_K_M に量子化）
llama-quantize <model>-BF16.gguf <model>-Q4_K_M.gguf Q4_K_M
```
5. **実行**：`configs/` の本番用 config を使います。**`image_mode: both` が必須**です（これが jev primary の 3,556問を再現する設定です）。
```bash
.venv/bin/python scripts/run_local_benchmark.py --config configs/prod_d_e4b_pair.yaml
.venv/bin/python scripts/score.py <run_dir> # 採点は旧リポジトリと同一の無改変スクリプト
```
ランナーには resume があり、中断したランは同じコマンドで続きから再開できます。各ランの manifest に重み・テンプレート・問題ID集合のハッシュが記録されます。

## ライセンスと出典

- コードは MIT、ドキュメントは CC BY 4.0（旧リポジトリのライセンスを継承。`LICENSE-CODE` / `LICENSE-DOCS`）。
- 本リポジトリは [jev-jmle-benchmark](https://github.com/kokuren333/jev-jmle-benchmark) のコードベースをフォークし、ローカルモデル用ランナーとその結果を追加したものです。
- JMedQA の問題文・画像は再配布していません。収録しているのは識別子・予測確率・正誤・レイテンシ等の派生データのみです（推論テキストを含む `raw/` は問題文を含むため公開から除外しています）。
- MedGemma 2 の重みは HAI-DEF の利用条件に従います。本リポジトリには重みを含みません。
