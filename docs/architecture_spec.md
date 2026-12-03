# アーキテクチャ・数理仕様書（Architecture Specification）

本ドキュメントは `src/kuzushiji_ids/` に実装された2段階 Encoder-Decoder ViT モデルの構造・テンソル形状・数理定義をまとめた仕様書です。

## 1. 共通ビジュアルエンコーダ（`ViTEncoder`）

Stage 1 と Stage 2 はそれぞれ独立した重みを持つ `ViTEncoder` を使用する（大域レイアウト抽出と局所部品識別で注目すべき特徴が異なるため）。

- **入力**：$X \in \mathbb{R}^{B \times C \times 128 \times 128}$（デフォルト $C=1$）
- **パッチ分割**：カーネルサイズ `8×8`、ストライド `8` の 2D 畳み込みにより $16 \times 16 = 256$ 個のパッチ埋め込みを生成。
- **位置埋め込み**：学習可能 1D 位置埋め込み $P_{\text{img}} \in \mathbb{R}^{1 \times 256 \times d}$（デフォルト $d=384$）を加算。
- **エンコーダ層**：Pre-LN Transformer Encoder（デフォルト 6 層, 6 ヘッド, FFN 1536, GELU）。
- **出力メモリ**：$M \in \mathbb{R}^{B \times 256 \times d}$

## 2. Stage 1：非自己回帰構造推定モデル（`StructureViT`）

### 2.1 深さ3の完全三分木 40 スロット表現
12種の構造文字（IDC）は二項演算子（10種）と三項演算子（2種：`⿲`, `⿳`）から成るため、深さ上限 $D=3$ の任意の構造木は、ノード数 $1 + 3 + 9 + 27 = 40$ の完全三分木配列 $S = (s_0, s_1, \dots, s_{39})$ に一意に埋め込める。

- 親スロット $i$ の $k$ 番目の子（$k \in \{0, 1, 2\}$）のインデックス：
  $$\text{child}(i, k) = 3i + 1 + k$$
- 各スロットのラベル空間 $\mathcal{V}_{\text{struct}}$（14クラス）：
  - 12種の IDC（`⿰`〜`⿻`）
  - `<BLANK>`（葉ノード＝Stage 2 で部首を埋める位置）
  - `<EMPTY>`（未使用スロット）

### 2.2 Tree Slot Queries と並列デコード
- 学習可能な 40 個のスロットクエリ $Q_{\text{slot}} \in \mathbb{R}^{1 \times 40 \times d}$ に、各スロットの深さ埋め込み $E_{\text{depth}}(\text{depth}(i))$ と子順序埋め込み $E_{\text{order}}(\text{order}(i))$ を加算する。
- Transformer Decoder（4層）にクエリを入力し、Cross-Attention で画像メモリ $M$ を参照して、全40スロットのロジット $Z^{(1)} \in \mathbb{R}^{B \times 40 \times 14}$ を1回のフォワードパスで並列出力する。

### 2.3 損失関数と推論時文法保証
- **損失関数**：`<EMPTY>` スロットが多数を占めるため、`<EMPTY>` のクラス重みを $w_{\text{empty}} = 0.25$（他クラスは `1.0`）とした重み付き Cross-Entropy Loss を最小化する。
- **推論時文法保証（`repair_slot_predictions`）**：
  1. ルート（スロット `0`）からトップダウンに走査する。
  2. アクティブなノードでは `<EMPTY>` を除外した argmax を選択する。
  3. 深さ `3` に到達したアクティブノードは必ず `<BLANK>` とする。
  4. 選択されたトークンがアリティ $a \in \{2, 3\}$ の IDC であれば子 $0 \dots a-1$ のみを再帰的に有効化し、残りの子孫はすべて `<EMPTY>` に固定する。

## 3. Stage 2：構造条件付き自己回帰部首推定モデル（`RadicalARViT`）

### 3.1 Prefix-LM 入力系列とマスク設計
Stage 1 で確定した構造スケルトン（前置記法列、例：`[⿰, <BLANK>, ⿱, <BLANK>, <BLANK>]`）と、対応する `<BLANK>` のスロットインデックス列 $(b_1, b_2, \dots, b_K)$ を用いて、以下の連結系列を構成する。

$$\text{Input} = [\underbrace{\text{BOS}, \text{skel}_1, \dots, \text{skel}_P, \text{SEP}}_{\text{Prefix（長さ } L_p \text{）}}, \underbrace{r_1, r_2, \dots, r_{K-1}}_{\text{AR 生成部}}]$$

$$\text{Target} = [\underbrace{-100, \dots, -100}_{L_p - 1 \text{ 個}}, r_1, r_2, \dots, r_K, \text{EOS}]$$

Self-Attention マスク $A \in \{0, 1\}^{L \times L}$（`True` = マスク／参照禁止）は、キー位置 $j$ とクエリ位置 $i$ に対して次式で定義される（**Prefix-LM マスク**）：

$$A_{i, j} = \mathbb{I}[j > i] \land \mathbb{I}[j \ge L_p]$$

これにより、構造プロンプト全体（$j < L_p$）はどの生成ステップからも双方向に参照できつつ、部首生成部（$j \ge L_p$）は自己回帰の因果律を保つ。

### 3.2 スロット位置対応付け（`step_slot_ids`）
ステップ $t = L_p - 1 + m$（$m \in \{0, \dots, K-1\}$）は $m+1$ 番目の部首 $r_{m+1}$ を予測する位置である。この位置のトークン埋め込みに対して、対応する `<BLANK>` の三分木スロット埋め込み $E_{\text{slot}}(b_{m+1})$ を加算する。これにより、Decoder は「次に生成すべき部首が木のどの枝（空間領域）に属するか」を直接識別できる。

### 3.3 推論時の制約付きビームサーチ（Trie Constrained Beam Search）
`generate_radicals()` は、予測された構造スケルトンに一致する辞書内の有効な部首列群からプレフィックス木（Trie）を動的に構築し、各ステップで有効な次部首のみに確率分布を制限してビーム探索を行う。辞書に該当スケルトンが存在しない場合（構造予測誤り時）は自動的に全許容部首語彙へフォールバックする。

## 4. テンソル形状サマリー（デフォルト設定）

| コンポーネント | 入力テンソル | 出力テンソル | 備考 |
| :--- | :--- | :--- | :--- |
| `ViTEncoder` | `(B, 1, 128, 128)` | `(B, 256, 384)` | `patch_size=8` |
| `StructureViT` | `(B, 1, 128, 128)` | `(B, 40, 14)` | 40スロット並列出力 |
| `RadicalARViT` | `img: (B, 1, 128, 128)`, `dec_in: (B, L)` | `(B, L, V_s2)` | Prefix-LM マスク適用 |
| `TwoStageIDSPipeline` | `(1, 1, 128, 128)` | `PredictionResult` | Top-K 文字候補 + 編集距離 |
