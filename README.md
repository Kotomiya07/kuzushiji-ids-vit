# kuzushiji-ids-vit

くずし字単文字画像（`128×128`）から2段階の Encoder-Decoder ViT モデルで **IDS（漢字構成記述文字列）** を生成し、漢字クラス（4,141 クラス）を分類するための研究用実装リポジトリです。

## ドキュメント

- [`docs/research_plan.md`](docs/research_plan.md)：研究目的・RQ・データ分割（Seen / Tail / Zero-Shot）・アブレーション実験計画・評価指標
- [`docs/architecture_spec.md`](docs/architecture_spec.md)：Stage 1 / Stage 2 の数理仕様・40スロット三分木・Prefix-LM マスク・テンソル形状一覧
- [`docs/experiment_playbook.md`](docs/experiment_playbook.md)：学習前 Sanity Check・2フェーズ学習手順・くずし字エラー分析プロトコル・論文用図表リスト
- [`docs/sanity_check_1_report.md`](docs/sanity_check_1_report.md)：`cjkvi-ids` 実データによる再帰展開あり／なしの深さ比較レポート
- [`docs/hf_dataset_ids_analysis.md`](docs/hf_dataset_ids_analysis.md)：`Kotomiya07/kuzushiji-dataset-characters`（全 1,086,160 サンプル / 漢字 4,141 クラス）の IDS 定量分析

## アーキテクチャ概要

1. **Stage 1: 構造推定モデル (`StructureViT`)**
   - 入力: `128×128` 単文字画像（ViT Encoder, patch size `8×8` → 256 トークン）
   - 出力: 深さ上限 `3`（デフォルト）の完全三分木（最大 40 スロット）に対する非自己回帰（NAR）一括分類
   - 語彙: 12 種の構造文字（`⿰`〜`⿻`）+ `<BLANK>` + `<EMPTY>`
   - 推論時にトップダウンの分岐数制約を適用し、文法的に妥当な構造木を 100% 保証します。
2. **Stage 2: 部首推定モデル (`RadicalARViT`)**
   - Encoder 入力: `128×128` 単文字画像（Stage 1 とは独立した ViT Encoder）
   - Decoder 入力: `<BLANK>` を含む構造スケルトン（Prefix-LM 双方向 Attention）
   - 出力: 各 `<BLANK>` に対応する部首（葉ノード）を自己回帰（AR）で左から順番に推論
   - 各生成ステップに対応する `<BLANK>` スロットの Tree Positional Embedding を加算します。
3. **Stage 3: 文字クラス分類 (`IDSMatcher`)**
   - 辞書制約付き探索（Trie）および系列編集距離によるフォールバックで、生成 IDS を文字クラスへマッピングします。
4. **比較ベースライン (`src/kuzushiji_ids/models/baselines.py`)**
   - **B1 (`DirectViTClassifier`)**：直接文字クラス分類 ViT
   - **B2 (`OneStageARViT`)**：構造文字と部首を 1 つの AR Decoder で一括生成する ViT

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## テスト実行（IDS ロジック検証）

```bash
python3 -m unittest discover -s tests -v
```

## 実験の実行手順（`Kotomiya07/kuzushiji-dataset-characters`・漢字 4,141 クラス・`d=3`）

```bash
# 1. cjkvi-ids データの取得
mkdir -p data/raw
curl -sSL https://raw.githubusercontent.com/cjkvi/cjkvi-ids/master/ids.txt -o data/raw/ids.txt

# 2. 漢字限定 Seen (Head/Medium/Tail) + 厳密 Zero-Shot (300字) 分割と語彙の構築
python3 scripts/prepare_hf_splits.py \
  --source hf \
  --ids-file data/raw/ids.txt \
  --max-depth 3 \
  --num-zeroshot-classes 300 \
  --out-dir data/processed_hf_d3

# 3. 学習前 Sanity Check 2（1バッチ過学習テスト）
python3 scripts/sanity_check_overfit.py --config configs/default.yaml

# 4. 提案手法の学習・評価（Stage 1 -> Stage 2 -> End-to-End）
python3 scripts/train_stage1.py --config configs/default.yaml
python3 scripts/train_stage2.py --config configs/default.yaml
python3 scripts/evaluate.py --config configs/default.yaml --split seen
python3 scripts/evaluate.py --config configs/default.yaml --split zeroshot

# 5. ベースライン比較（B1 / B2）
python3 scripts/train_baseline_b1.py --config configs/default.yaml
python3 scripts/train_baseline_b2.py --config configs/default.yaml --split seen
python3 scripts/train_baseline_b2.py --config configs/default.yaml --split zeroshot
```
