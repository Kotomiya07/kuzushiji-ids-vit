# 実装・実験運用プレイブック（Experiment Playbook）

## 1. 事前 Sanity Check（本格学習前に必ず実施）

本格的な GPU 学習を回す前に、以下の3点を確認することで実装バグやデータ不備による手戻りを防ぎます。

### チェック1：IDS 辞書の衝突率と語彙サイズ確認
`scripts/prepare_ids_vocab.py` を実行し、`data/processed/vocab_stats.json` を確認する。
- `stage2_vocab_size` が想定範囲（概ね 500〜2,000 語彙）に収まっているか。
- `colliding_ids_groups`（深さ3打ち切り後に同一 IDS へ衝突する文字グループ数）が全体の数%以内に収まっているか。衝突が多い場合は、対象文字種の旧字体／異体字マッピングを見直す。

### チェック2：単一バッチ過学習テスト（Overfit 1-Batch Test）
16〜32サンプルだけの極小マニフェストを作り、Stage 1 と Stage 2 をそれぞれ 100〜200 ステップ学習させる。
- **合格基準**：Stage 1 の `val_struct_EM` と Stage 2 の `val_radical_tok_acc` がともに `0.99` 以上に到達すること。到達しない場合はデータ正規化・マスク・ラベルシフト（`plen - 1`）を再点検する。

### チェック3：Oracle 構造による Stage 2 上限確認
Stage 1 の予測を通さず、正解構造（GT skeleton）を Stage 2 に入力したときの End-to-End 精度を測定する。
- これにより、全体のボトルネックが **Stage 1（構造推定）** にあるのか **Stage 2（部首推定）** にあるのかを定量的に切り分けられる。

## 2. 学習の進め方（推奨プロトコル）

1. **Stage 1 学習**：
   - `scripts/train_stage1.py --config configs/default.yaml` を実行。
   - `empty_loss_weight` は `0.25` を起点とし、`<BLANK>` の予測漏れが多い場合は `0.15` に下げ、逆に過剰展開が多い場合は `0.4` に上げる。
2. **Stage 2 学習（2フェーズ推奨）**：
   - **フェーズ A（安定化）**：`structure_noise_prob: 0.0` で正解構造のみを使って学習し、部首と視覚特徴の対応を確立する。
   - **フェーズ B（ロバスト化）**：`structure_noise_prob: 0.2`（または Stage 1 の OOF 予測 `pred_slots` をマニフェストに付与）で 10〜15 エポック追加ファインチューニングする。
3. **End-to-End 評価**：
   - `scripts/evaluate.py --config configs/default.yaml --split seen`
   - `scripts/evaluate.py --config configs/default.yaml --split zeroshot`
   - `--no-trie` オプションあり／なしで比較し、辞書制約の寄与を記録する。

## 3. くずし字特有のエラー分析プロトコル

検証セットの誤認識サンプルを最低 100 件サンプリングし、以下の 4 カテゴリに分類して比率を集計する。

| エラー分類 | 典型例 | 優先的な改善アクション |
| :--- | :--- | :--- |
| **Type A：構造誤り（Stage 1）** | `⿰` と `⿱` の取り違え、囲み（`⿸`/`⿺`）の誤認 | パッチ解像度維持（`8×8`）、`empty_loss_weight` 調整、Stage 1 の Top-2 構造候補を Stage 2 に渡すマルチパス推論 |
| **Type B：部首誤り（Stage 2）** | 視覚的に似た部首（`木`/`禾`、`日`/`目`）の混同 | ラベルスムージング、高頻度・低頻度部首のサンプリング調整、Cross-Attention の空間正則化 |
| **Type C：異体字・旧字体ズレ** | 画像は「國（`⿴囗或`）」だがラベルは「国（`⿴囗玉`）」 | `char_to_ids.json` に古典籍異体字 IDS を複数登録し、Multi-GT 学習・評価へ拡張 |
| **Type D：草書体による極端な省略** | 筆画が1本の曲線に融合し部品境界が消失 | 連続文字文脈の併用（将来課題）、または編集距離フォールバック時の文字事前確率（言語モデル重み）導入 |

## 4. 論文・発表資料に載せるべき推奨図表

1. **図1（アーキテクチャ全体図）**：`128×128` 画像 → Stage 1（40スロット並列生成＋文法修復）→ Stage 2（Prefix-LM 構造入力＋AR部首推論）→ Stage 3（Trie／編集距離マッチング）の全体フロー。
2. **表1（メイン比較表）**：Direct ViT (B1) / 1-Stage AR ViT (B2) / 提案手法 (E0) の Head / Medium / Tail / Zero-Shot 別 Top-1・Top-5 精度と推論速度。
3. **表2（アブレーション表）**：文法修復・Prefix-LM・Slot PosEmb・構造ノイズ・Trie 制約の寄与度。
4. **図2（Cross-Attention 可視化）**：Stage 2 が各 `<BLANK>` ステップでくずし字画像上のどの空間領域（偏・旁・冠など）にアテンションを向けているかのヒートマップ。
5. **図3（定性結果）**：Zero-Shot 未知文字の成功例と、Type A〜D の代表的な失敗例。
