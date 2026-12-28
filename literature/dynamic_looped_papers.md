# Dynamic Looped Transformer の実験設計に効く10本

2026年12月28日確認。年は arXiv 初出。表題から書誌、節・表から確認した本文へ移動できる。各項目の「試す」は本プロジェクト向けの提案で、手元での実測は含まない。

**先に判断したいこと**　固定ループが同じ重み数・同じ学習トークン数で Dense を上回っても、学習費用が増えている可能性がある。まず固定モデルで追加周回の価値を測り、次にゲートがその価値を予測できるかを調べる。最後に、KV 更新を含めても速いかを測る。

課題番号は ① 固定ループ事前学習、② 停止制御・位置偏り、③ KV・実時間、④ 潜在推論・分布外汎化。以下、K は共有ブロックの適用回数。

## 固定ループの勝ち筋

### 1. [How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](https://arxiv.org/abs/2604.21106)　①

Kristian Schwethelm、Daniel Rueckert、Georgios Kaissis（2026）

- **結果**　実効深さを揃えた実験で、共有部分の等価パラメータ数は約 `K^0.46 × 共有重み数`。同じ計算量では非共有モデルが優勢だった。K=4 の一条件で入力再注入なしは学習に失敗し、加算注入と学習可能な線形注入の差は後者に有利な 0.004 nats だった。[§4・付録C.2 表5](https://arxiv.org/html/2604.21106v4#A3.SS2)
- **試す**　前段出力を e とし、まず `h₀=0, uₖ=hₖ+e`、次に `h₀=e, uₖ=W[e;hₖ]` を比較。後者の W は [I, 0] で初期化する。短い K では全周回に逆伝播し、W の重み・FLOPs も集計する。指数を200Mの性能保証に使わない。

### 2. [ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals](https://arxiv.org/abs/2611.05234)　①

Yuekun Yao、Yupei Du、Dawei Zhu、Huan Sun（2026）

- **結果**　過去の残差をブロック単位で保持し、深さ方向の attention で選択する。140M・FineWeb-Edu 11.2B tokens で、K=3 の検証 PPL は通常の PreNormLoop が 16.91、ARLoop が 16.38。ARLoop 自身の K=1 は 18.26。同一トークン数の比較で、K が増えると計算も増える。[§3–4・表1](https://arxiv.org/html/2611.05234v1)
- **試す**　加算注入が頭打ちなら、1周を残差ブロック2個に区切り、入力と直近のブロックを選べるようにする。K=3 固定で通常残差と比較し、PPL に加えて逆伝播時のピークメモリを記録する。

### 3. [Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA](https://arxiv.org/abs/2410.20672)　①

Sangmin Bae、Adam Fisch、Hrayr Harutyunyan、Ziwei Ji、Seungyeon Kim、Tal Schuster（2024、ICLR 2025）

- **結果**　学習済み Dense を共有化し、元の各層と共有重みの差を低ランク分解して周回別 LoRA を初期化する。[SVD 初期化・付録G](https://arxiv.org/html/2410.20672v3)。一方、ゼロから学習した [MoR 付録H.2 表16](https://arxiv.org/html/2507.10524v3) では小ランク LoRA や周回出力への乗算型埋め込みの改善は限定的だった。
- **試す**　Dense の対応する重みがある場合は差分 SVD を優先。ゼロからなら完全共有を起点に、周回別 RMSNorm の scale、周回番号埋め込み、LoRA を一つずつ追加する。追加重み込みで比較し、未学習の周回番号を使う外挿実験は分ける。

## 動的化と位置ショートカット

### 4. [Adaptive-Depth Is a Finishing Stage](https://arxiv.org/abs/2610.14252)　①②

Andrei Piterbarg、Sean McLeish、Dhruv Pai、Benjamin Keigwin（2026）

- **結果**　200M・数学コーパス 2.52B tokens で、更新の最初の67%を K=2、残りを K=1〜16 の一様抽選にした。全期間一様抽選に対し、推定学習 FLOPs は45.3%減、推論深さ別の平均 NLL の差は0.5%以内。深さは更新単位で選ぶ。[§3 図2](https://arxiv.org/html/2610.14252v1#S3)
- **試す**　Phase 1 で K=2 の途中チェックポイントから、固定継続と K=1〜4 の一様抽選に分岐する。全期間抽選も対照に置く。範囲を狭めた際の削減率とトークン別ゲートの効果は別に測る。

### 5. [Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts](https://arxiv.org/abs/2607.20519)　②

Andrei Cristian Popescu、Haitz Sáez de Ocáriz Borde、Pietro Liò（2026）

- **結果**　ゲートが各深さの損失重みも決めると、中間表現の育ち方まで変わる。合成課題では各深さを固定重みで監督してから確信度で止める方法が有力だった。Ouro の評価でも学習済みゲートが常に最良とは限らない。[§3.3–3.4・実験](https://arxiv.org/html/2607.20519v2)
- **試す**　Step C では各周回の次トークン交差エントロピーを等重みで平均する。本体を凍結し、同じ出力列上で上位2候補の logit 差、予測エントロピー、線形ゲートを同一平均 K で比べる。全語彙投影の時間も後で計上する。

### 6. [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)（Ouro）　②④

Rui-Jie Zhu、Zixuan Wang、Kai Hua ほか（2025）

- **結果**　初期は停止深さ分布のエントロピーを高く保ちながら同時学習する。その後は本体を凍結し、直前の周回で得た損失改善から継続確率の教師を作る。[§3.3–3.4、式5–6](https://arxiv.org/pdf/2510.25741#page=7)
- **試す**　全深さを走らせた訓練データで、`max(0, CEₖ₋₁ − CEₖ)` を勾配から切り離し、閾値付き sigmoid で軟らかい継続ラベルにする。ゲートは現在までの隠れ状態だけを入力し、二値交差エントロピーで学習。正解トークンは教師作成にのみ使う。閾値は検証用データで予算に合わせる。

### 7. [Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers](https://arxiv.org/abs/2612.32628)　①②

Yihao Fang、Boxing Chen（2026）

- **結果**　ルーターが深い経路に送っても、表現を大きく更新する必要はない。追加周回の残差係数をゼロ初期化する ReZero は、1.07B tokens の比較で最大 K=3、4、6 のいずれも通常の Token-choice MoR より NLL が低かった。[§3.3・表3](https://arxiv.org/html/2612.32628v1)
- **試す**　初回を維持し、2周目以降の各層を `x + αₖ(F(x) − x)` にする。まず周回ごとにスカラー1個を共有。深さ別の利用率と相対更新量を併記し、深く回っても出力が変わらないケースを検出する。凍結済みモデルへの後付けではなく学習時に比較する。

**位置ショートカットの検証案**　採録論文がこの症状の解消を実証したわけではない。位置だけから継続を予測する対照を作り、同じ平均 K で隠れ状態を使うゲートと比較する。さらに同一文書をパック内で移動し、文書間 attention を遮断して文脈を保つ。位置帯ごとの停止率、同一トークンの停止深さの変化、追加1周の実測利得 `CEₖ − CEₖ₊₁` を併記する。位置を変えて利得が同じなのに停止だけが変われば、位置依存を疑う。RoPE の一律シフトだけでは相対位置が変わらない点に注意する。

## KV と推論時の深さ

### 8. [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://arxiv.org/abs/2507.10524)（MoR）　①②③

Sangmin Bae、Yujin Kim、Reza Bayat ほか（2025）

- **結果**　前後の層を独立させ、中間ブロックを反復する Middle-Cycle が有力。各周回の active token だけを残す KV と、初回の全 KV を再利用する方式を比較した。KV 共有の効果はルーター方式に依存する。**速度測定から KV の格納・更新時間を除外**している。[§2.2・§4・付録E末尾](https://arxiv.org/html/2507.10524v3#A5)
- **試す**　最初は各トークンが自分の深さを決める token-choice を使う。周回別 KV では元の順序と位置 ID を保って active token を集約し、出力を元位置に戻す。初回 KV 共有ではクエリ（Q）のみ集約し、元位置で因果マスクを張る。両方式は参照できる過去が異なるため、各方式のマスク版と集約版の logits を照合する。

### 9. [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)（Huginn）　③④

Jonas Geiping、Sean McLeish、Neel Jain ほか（2025）

- **結果**　前段出力を毎周注入し、学習時に反復数を変える。3.5B モデルでは推論時の追加反復の効果が課題ごとに異なる。早期終了による欠損 KV には、その過去トークンで計算済みの最深 KV を使う。[図1・Remark 6.1・§6.2](https://arxiv.org/html/2502.05171v2#S6)
- **試す**　過去トークン j の終了深さを dⱼ とし、周回 k の欠損は同じ共有層の `KV[j, min(k, dⱼ)]` で補う。MoR の2方式と合わせて比較する。全深さ計算と同値とは限らないので、実際の逐次生成経路で NLL を再測定する。

### 10. [Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](https://arxiv.org/abs/2606.29983)　②④

Hsun-Yu Kuo、El Mahdi Chayti、Patrik Reizinger、Wieland Brendel、Martin Jaggi（2026）

- **結果**　二進加算や Dyck-1 などで、入力長と反復数の固定的な対応を崩すと、分布外精度の seed 間のばらつきが減った。学習型の確率的停止でも、誤った計算のまま安定する場合がある。[§4.2–4.3](https://arxiv.org/html/2606.29983v2)
- **試す**　二進加算で桁数と繰り上がり連鎖長を独立に制御する。学習時は固定 K と同じ平均のランダム K を比較。評価は既知・未知の桁数と既知・未知の K を交差させ、完全一致率、追加周回での正解→誤答率、seed 間の幅を報告する。

## 今の実験に効くトップ3

1. **Step C で停止判断を切り分ける。** 固定重みの中間監督 → 本体凍結 → 位置のみ・確信度・改善量を教師にしたゲートを同一平均 K で比較。位置対照に勝てるかを確認してから STE などの同時学習に進む。
2. **Phase 1 200M と TRC 申請に共通の比較を置く。** 50M で入力注入を絞り、200M は同規模 Dense、K=2 固定、途中から K=1〜4 抽選を比較する。同一トークン数と同一学習 FLOPs の2地点で NLL を記録。TRC には構成ごとの「実測 FLOPs/token × 学習トークン数 × seed 数」と、長さ×深さの外挿評価費用を分けて示す。
3. **RTX 4060 Ti では KV 更新込みで測る。** 固定・マスクのみ・active 集約を、同じ精度形式・入出力長で比較。バッチ1と複数系列を分け、ウォームアップと GPU 同期後に prefill 時間、decode の ms/token（中央値・p95）、総 tokens/s、ピーク VRAM、NLL を記録する。集約・復元・ルーター・KV 更新の時間を含め、同等品質で速くなる条件を探す。
