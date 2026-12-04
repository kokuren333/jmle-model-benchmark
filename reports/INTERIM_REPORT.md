# 中間報告：MedGemma 2 / Gemma 4 の JMedQA ローカル評価（作業中断時点）

> **留保（著者指示による明記）**
> 著者は途中で飽きて検証し切れていません。R 条件の本検証（層化300問）は未実施であり、推論効果に関する記述はすべて dev 20問の速報に基づく仮説です。予算 dev 第2段は途中で中断しています。

- 対象リポジトリ: kokuren333/jev-jmle-benchmark（jev の JMedQA ベンチをローカルモデルへ拡張）
- ブランチ: `feat/local-runner`
- 実施期間: 2026-12-04 〜 2026-12-05（中断）
- 実行環境: RTX 3080 20GB（driver 595.99.02）、Ubuntu、llama.cpp（commit `017c3a785bf2118947b3593f5f7696d4225f0306`、ビルド表記 `b1-017c3a7`）、Python 3.12.16
- データセット: JMedQA 医師国家試験 2018–2026、primary 3,556問（jev 本家と同一集合。数値自由回答の25問は対象外）

## 条件の定義

- **D 条件（Direct）**: モデルに生成させない。プロンプト＋回答接頭辞 **P01「回答：**」** を入力し、回答位置の次トークン確率分布から選択肢ラベル（a–e）の logprob を取得し、選択肢集合内で正規化して予測とする。1問あたり1回の forward で、較正指標（NLL / Brier / ECE）をそのまま計算できる。接頭辞 P01 は確率質量（option_probability_mass）の基準で選定したもので、正答率では選んでいない（dev-100 で mass 中央値 99.96%、最小 99.21%）。
- **R 条件（Reasoned）**: まず推論（thinking）を greedy で生成し（予算＝上限トークン数）、生成したトークン列を保持したまま末尾に P01 を連結し、D と同一の確率抽出で採点する二段方式。再テンプレートはしない。
- 採点は本家 `scripts/score.py` を無改変で使用（exact-set 正答率）。推論の有効化は chat template の `enable_thinking` による。

## D 条件：全件結果（3,556問、完了）

| モデル | 精度 | exact-set | Wilson 95% CI | 単一選択 (n=3,097) | 複数選択 (n=459) | NLL | Brier | ECE | latency 平均 / p50 |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B A4B (Q4_K_M) | Q4_K_M | **80.76%** (2,872) | [79.44, 82.03] | 86.12% | 44.66% | 1.0320 | 0.2557 | 0.1192 | 134.2ms / 110.6ms |
| MedGemma 2 26B A4B (Q4_K_M) | Q4_K_M | 77.02% (2,739) | [75.61, 78.38] | 82.18% | 42.27% | 0.8438 | 0.2969 | 0.1308 | 134.5ms / 111.3ms |
| Gemma 4 E4B (BF16) | BF16 | 63.02% (2,241) | [61.42, 64.59] | 67.00% | 36.17% | 1.2713 | 0.5116 | 0.1986 | 80.8ms / 68.8ms |
| MedGemma 2 E4B (BF16) | BF16 | 61.00% (2,169) | [59.38, 62.59] | 65.45% | 30.94% | 1.2714 | 0.5201 | 0.1949 | 79.3ms / 66.8ms |

- NLL / Brier / ECE は単一選択問題に対する値（各ランの `summary.json` の `single_select_nll` 等）。ECE は top-1 confidence の10ビン探索値。
- 参考値：jev 本家の主結果 88.58% は別モデル・別条件（クラウド API のネイティブ確率）の値であり、同条件の比較ではない。
- 全モデルとも自信過剰（ECE 0.119–0.199）。全ラン status=ok 3,556/3,556、確率取得・境界検証の失敗ゼロ。
- 数値の出典：各ラン `runs/<run_id>/summary.json`（exact-set、CI、NLL/Brier/ECE、latency）と `runs/<run_id>/items.jsonl`（単一/複数選択の内訳。summary の合計と一致することを確認済み）。
- 精度構成：E4B ペアは BF16 同士、26B ペアは Q4_K_M 同士で揃えてある（26B の BF16 は約52GB で 20GB GPU に載らないため）。サイズ間比較には量子化の交絡がある。

### paired 解析（同一 3,556問、`runs/paired_d_analysis.json`）

| 比較 | 差 | 95% CI（paired） | McNemar exact p | 両方正解 / 両方不正解 / 前者のみ / 後者のみ |
|---|---|---|---|---|
| 医療特化効果 E4B（MedGemma − Gemma） | **−2.02pt** | [−3.19, −0.86] | 0.00078 | 1,981 / 1,127 / 188 / 260 |
| 医療特化効果 26B（Gemma − MedGemma） | **+3.74pt** | [+2.59, +4.90] | 2.9×10⁻¹⁰ | 2,583 / 528 / 289 / 156 |
| サイズ効果 MedGemma（26B − E4B） | +16.03pt | [+14.44, +17.62] | 2.5×10⁻⁸⁴ | 1,994 / 642 / 745 / 175 |
| サイズ効果 Gemma（26B − E4B） | +17.74pt | [+16.15, +19.34] | 1.9×10⁻¹⁰¹ | 2,083 / 526 / 789 / 158 |

**D 条件では、医療特化した MedGemma 2 より素の Gemma 4 の方が両サイズとも有意に高い。** これが本ベンチで確定している主結果である。

## R 条件：予算 dev 第1段（20問 × 4予算 × 4モデル、完了）

予算 dev の目的は推論予算の技術的選定（思考が予算内に閉じるか）であり、**正答率は選定根拠にしていない**。以下の Δpt は同一20問に対する D との paired 参考値で、n=20 のため ±20pt 級のノイズを含む。**推論効果の本検証ではない（仮説生成段階）。**

### 思考の閉包率（予算内に思考が閉じた割合、`runs/budgetdev_stage1_summary.json`）

| モデル | 512 | 1,024 | 2,048 | 8,192 |
|---|---|---|---|---|
| MedGemma 2 E4B (BF16) | 5% | 15% | 35% | **40%**（12/20 が 8,192 でも未閉包） |
| Gemma 4 E4B (BF16) | 5% | 15% | 90% | 100% |
| MedGemma 2 26B (Q4_K_M) | 5% | 30% | 80% | 100% |
| Gemma 4 26B (Q4_K_M) | 5% | 10% | 75% | 95% |

### 正答率の変化 Δpt（対 D、同一20問。items.jsonl から算出）

| モデル | 512 | 1,024 | 2,048 | 8,192 |
|---|---|---|---|---|
| MedGemma 2 E4B | −5（改善3/悪化4） | ±0（4/4） | +10（5/3） | +15（5/2） |
| Gemma 4 E4B | −25（2/7） | −20（2/6） | ±0（2/2） | +5（2/1） |
| MedGemma 2 26B | −20（3/7） | +10（3/1） | +15（4/1） | +15（4/1） |
| Gemma 4 26B | −35（1/8） | −35（0/7） | ±0（2/2） | ±0（1/1） |

### 観察（いずれも dev 20問の範囲）

- 正答率の変化は閉包率とほぼ連動する。**思考が途中で切断されると採点が大きく劣化する**（Gemma 勢で −20〜−35pt）。
- 閉じる思考の自然長は概ね 2,000 トークン以下（閉包した思考の長さ中央値：Gemma E4B 1,410、MedGemma 26B 1,371、Gemma 26B 1,441、MedGemma E4B 1,239。p90 は 1,840〜3,298、最大 6,154）。
- **MedGemma 2 E4B は 8,192 トークンでも 60% の思考が閉じない**。内容は退化した反復ではなく「Wait, let me think about X again」型の再考ループで収束しない。それでも 8,192 での Δpt は +15 であった。
- 決定性チェック：全80トレースで、閉包した思考の長さは予算に依存せず、切断は正確に予算位置で起きた（greedy の再現性を確認）。

## 生成速度 tok/s（実務用実測）

items.jsonl の `reasoning_tokens ÷ generation_ms` を問題ごとに算出した分布。llama.cpp、RTX 3080 20GB、単一リクエスト逐次実行。

| モデル | 中央値 | 範囲（min–max） | n | 出典ラン |
|---|---|---|---|---|
| MedGemma 2 E4B (BF16) | 61.3 tok/s | 59.9–61.7 | 80 | 予算 dev 第1段（4予算×20問） |
| Gemma 4 E4B (BF16) | 61.4 tok/s | 60.2–61.7 | 80 | 予算 dev 第1段（4予算×20問） |
| MedGemma 2 26B (Q4_K_M) | 125.3 tok/s | 112.9–128.9 | 156 | 予算 dev 第1段 80 ＋ 第2段部分 76 |
| Gemma 4 26B (Q4_K_M) | 125.4 tok/s | 113.3–128.8 | 80 | 予算 dev 第1段（4予算×20問） |

- MoE の 26B（アクティブ約3.8B）の方が dense な E4B より約2倍速い。実務上、推論ありの処理時間は「予算トークン数 ÷ tok/s」で見積もれる（例：26B で 2,048 トークン ≒ 16秒/問、E4B で 8,192 トークン ≒ 134秒/問）。
- D 条件は生成を伴わないため tok/s ではなく上表の latency（79–135ms/問）が目安。全 3,556問でも 6–10分で終わる。

## 完了状態（中断時点）

| 項目 | 状態 |
|---|---|
| D 条件 全件 × 4モデル（3,556問） | ✅ 完了 |
| 予算 dev 第1段（20問 × 4予算 × 4モデル = 320生成） | ✅ 完了 |
| 予算 dev 第2段（残り80問 × {2048, 4096} × 4モデル = 8エントリ・640生成） | ⏸ **1エントリ目（MedGemma 2 26B・予算2048）が 76/80 件で中断**。残り7エントリは未着手 |
| R-300 本検証（層化抽出300問 × 4モデル） | ❌ 未実施（config 未作成） |
| 量子化感度 Tier-3（E4B Q8_0、26B の精度間比較） | ❌ 未実施 |
| 計算問題42問の追加評価 | ❌ 未実施 |

## 同梱アーティファクトと除外

公開コミットに含めたもの（`runs/` は通常 gitignore のため force-add）：

- D 4ラン：`summary.json` / `manifest.json` / `items.jsonl` / `excluded.json` / `by_*.csv`
- `runs/paired_d_analysis.json`
- 予算 dev 第1段 16ラン：`items.jsonl` / `manifest.json` / `excluded.json`、`runs/budgetdev_stage1_summary.json`
- 予算 dev 第2段 部分ラン（76件）：`items.jsonl` / `manifest.json` / `excluded.json` / 温度ログ csv、`runs/stage2_driver.log`

**除外したもの**：各ランの `raw/` ディレクトリ。`raw/*.json` には採点用テキストとして **JMedQA の問題文そのものが含まれている**ため、本リポジトリの方針（問題文を再配布しない）に従い公開しない。Phase 0 の検証フォルダ、smoke / example ラン、モックで生成された無効ラン（`runs/_mock/`）も同梱しない。

## 再現手順

1. リポジトリを取得し、本ブランチを使う。
   ```bash
   git clone https://github.com/kokuren333/jev-jmle-benchmark
   cd jev-jmle-benchmark
   git checkout feat/local-runner
   ```
2. Python 環境（3.12系）。
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r environment/requirements-lock.txt
   ```
3. データ取得（問題文は上流から取得する。本リポジトリは再配布しない）。
   ```bash
   .venv/bin/python scripts/download_data.py
   ```
4. llama.cpp を commit `017c3a785bf2118947b3593f5f7696d4225f0306` で CUDA 有効ビルドする（`llama-server`、`llama-quantize`、`convert_hf_to_gguf.py` を使用）。
5. モデルを Hugging Face から取得する。
   - `google/medgemma-2-E4B-it`、`google/medgemma-2-26B-A4B-it`（**MedGemma は HAI-DEF 利用条件への同意がモデルページで必要**。重みは本リポジトリに含まない）
   - `google/gemma-4-E4B-it`、`google/gemma-4-26B-A4B-it`
6. GGUF 変換。
   ```bash
   # BF16（全モデル共通の変換元）
   python convert_hf_to_gguf.py <HFモデルディレクトリ> --outtype bf16 --outfile <モデル名>-BF16.gguf
   # 26B のみ Q4_K_M を作る（E4B は BF16 のまま使う）
   llama-quantize <モデル名>-BF16.gguf <モデル名>-Q4_K_M.gguf Q4_K_M
   ```
7. config のモデルパスを自分の GGUF 配置に合わせて書き換える。**注意：`image_mode: both` が必須**。`no-image` では対象が 2,582問になり primary 3,556問を再現しない。
8. 実行と集計。
   ```bash
   .venv/bin/python scripts/run_local_benchmark.py --config configs/prod_d_medgemma2_26b.yaml
   .venv/bin/python scripts/score.py --run runs/medgemma2-26b-q4km-llamacpp-direct-p01
   ```
   （D の config は `configs/prod_d_*.yaml`、予算 dev 第1段は `configs/budget_dev_stage1.yaml` / `budget_dev_stage1b.yaml` / `budget_dev_stage1_natural.yaml`。）

## 再開手順

- **予算 dev 第2段の残り**：ランナーは完了済み問題をスキップして再開する（resume 前提）。
  ```bash
  bash scripts/run_budgetdev_stage2.sh
  ```
  ドライバが8エントリを順に実行する（中断した MedGemma 26B・予算2048 は 76/80 から再開）。熱暴走ガード（84°C が30秒継続で停止）と初回レコード検証（`scripts/verify_first_record.py`）が組み込み済み。個別実行も可能：`.venv/bin/python scripts/run_local_benchmark.py --config configs/budget_dev_stage2_<モデル>_r<予算>.yaml`。
- **R-300 本検証**：config は未作成。`splits/reasoning_eval_300_v1.ids.txt` を `questions.ids_file` に指定し、`condition: reasoned`、`ctx_size: 16384`、`image_mode: both`、接頭辞 P01 で新規作成する。推論予算（2048 か 4096 か）は dev の閉包率から未決定であり、再開時に決めること。MedGemma E4B はどの予算でも大半が未閉包になる前提で、切断時の扱いを条件定義として明記する必要がある。

## 注意

- 公開済みの医師国家試験問題は学習データに含まれている可能性を排除できない（汚染の可能性）。絶対値の解釈にはこの留保が付く。
- 26B は Q4_K_M 量子化で測定している。BF16 との差（量子化感度）は未測定。
- 本報告の D 数値は全件・確定値、R に関する数値はすべて dev 20問の速報であり、R-300 未実施のため推論効果は結論ではない。
