# kuzushiji-ids-vit

くずし字単文字画像（`128×128`）から2段階の Encoder-Decoder ViT モデルで **IDS（漢字構成記述文字列）** を生成し、文字クラスを分類するための研究用実装リポジトリです。

## ドキュメント

研究推進・実装・実験運用の詳細は `docs/` 配下にまとめています。

- [`docs/research_plan.md`](docs/research_plan.md)：研究目的・RQ・データ分割（Seen / Tail / Zero-Shot）・アブレーション実験計画・評価指標
- [`docs/architecture_spec.md`](docs/architecture_spec.md)：Stage 1 / Stage 2 の数理仕様・40スロット三分木・Prefix-LM マスク・テンソル形状一覧
- [`docs/experiment_playbook.md`](docs/experiment_playbook.md)：学習前 Sanity Check・2フェーズ学習手順・くずし字エラー分析プロトコル・論文用図表リスト

## アーキテクチャ概要

1. **Stage 1: 構造推定モデル (`StructureViT`)**
   - 入力: `128×128` 単文字画像（ViT Encoder, patch size `8×8` → 256 トークン）
   - 出力: 深さ上限 `3` の完全三分木（最大 40 スロット）に対する非自己回帰（NAR）一括分類
   - 語彙: 12 種の構造文字（`⿰`〜`⿻`）+ `<BLANK>` + `<EMPTY>`
   - 推論時にトップダウンの分岐数制約を適用し、文法的に妥当な構造木を 100% 保証します。
2. **Stage 2: 部首推定モデル (`RadicalARViT`)**
   - Encoder 入力: `128×128` 単文字画像（Stage 1 とは独立した ViT Encoder）
   - Decoder 入力: `<BLANK>` を含む構造スケルトン（Prefix-LM 双方向 Attention）
   - 出力: 各 `<BLANK>` に対応する部首（葉ノード）を自己回帰（AR）で左から順番に推論
   - 各生成ステップに対応する `<BLANK>` スロットの Tree Positional Embedding を加算し、構造位置と画像上の空間位置を対応付けます。
3. **Stage 3: 文字クラス分類 (`IDSMatcher`)**
   - 辞書制約付き探索（Trie）および系列編集距離によるフォールバックで、生成 IDS を文字クラスへマッピングします。

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## あなたの GitHub リポジトリへプッシュする手順

手元の環境で本アーカイブを展開し、`gh` コマンドでそのままプッシュできます。

```bash
unzip kuzushiji-ids-vit.zip
cd kuzushiji-ids-vit
git init -b main
git add .
git commit -m "Initial commit: 2-stage IDS ViT and research docs"
gh repo create kuzushiji-ids-vit --private --source=. --remote=origin --push
```

## テスト実行（IDS ロジック検証）

```bash
python3 -m unittest discover -s tests -v
```

## 学習・評価の基本フロー

```bash
# 1. cjkvi-ids データから深さ3正規化済み辞書と語彙を構築
python3 scripts/prepare_ids_vocab.py \
  --ids-file data/ids.txt \
  --max-depth 3 \
  --out-dir data/processed

# 2. Stage 1（構造推定モデル）の学習
python3 scripts/train_stage1.py --config configs/default.yaml

# 3. Stage 2（部首推定モデル）の学習
python3 scripts/train_stage2.py --config configs/default.yaml

# 4. End-to-End 評価（Seen / Zero-Shot）
python3 scripts/evaluate.py --config configs/default.yaml --split seen
python3 scripts/evaluate.py --config configs/default.yaml --split zeroshot
```
