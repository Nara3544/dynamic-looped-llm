# 100M Looped の実験分岐 B → A・A+B → C

対象は [提案書](../literature/novel_dynamic_looped_approaches.md) の第1・6・7・8・12節。既存の学習、推論、蒸留ファイルから新規コードを呼ぶ箇所はない。学習と独立に実行する。

## 接続と保存

1. 学習側が保存を完了した **800M** または **1.6B** の各保存点を別ディレクトリに固定する。各コピーの `metrics.tokens`、`signature.variant=looped`、元ファイルの SHA-256 を記録する。実行中の可変な latest.pt を参照し続けない。下の例のディレクトリ名は仮名。
2. b53a44a 形式の `signature.config` と `model` を既存の `infer_100m.load_model` で復元する。CPU、weights_only、厳密な state_dict 照合で読み、元の optimizer・scheduler・乱数状態には触れない。B/C はさらに manifest と val ファイルのハッシュを検証。既存蒸留の gate.pt は本体ハッシュの一致を要求する。各保存点で別々に蒸留・校正する。ゲート未蒸留の動作試験には `--gate ...` を `--threshold 0` に置き換えられる。初期ゲートの成績は採否に使わない。
3. まず B を測り、同じ保存点から A と A+B を分岐する。新しい reader / writer と optimizer は実験ごとに別ファイルへ保存し、元の学習再開には使わない。C は既存の決定的な2出口に直接接続する。A の確率方策は C の対象外。

共通の入力と正解は `[B,T]` の token ID、初周特徴 z は `[B,T,D]`、各出力は `[B,T,V]`。標準値は D=1024、V=16384、16 query heads、4 KV heads、head 幅64。共有第2周4層と最終層の公開 K,V は各 `[B,4,T,64]`。CE は nats。時刻は0始まり。

## B　causal_diag_100m.py

```sh
python causal_diag_100m.py --checkpoint snapshots/800M/latest.pt --gate gates/800M/gate.pt --data data --group general --budget 1.60 --windows 2 --samples 8 --out runs/800M/B
```

`general`、`modern_phil`、`classic_phil` を個別に測る。既存の `examples` と同じ1語シフト、独立窓、末尾実長を使う。`--windows` は対象窓数、`--samples` は窓ごとの内点抽出数。省略時は全窓・全位置。全再生は高価なので小標本から始める。0標本なら対照だけを計測する。出力は causal.json と causal.md。

- 固定深度ごとの全窓 CE 平均を Lₖ、実測停止比率を fₖ、p=平均K−1 とする。**L12=(1−p)L₁+pL₂、L_hist=Σₖ fₖLₖ**。全有効トークンで加重する。現行2出口では二つは一致する。多深度の既存集計は `window_lotteries` にも渡せる。ゲート CE から引いた差が負ならゲート優位。窓抽選が揃えるのは期待予算で、各窓の消費量は異なる。
- 教師強制で位置 t のみを浅く／深くし、後続は元の quota を残枠 b／b−1 で再生する。後続列を u⁰／u¹ とし、差は1位置 j。**D=ℓₜ⁰−ℓₜ¹**。Fsc(u) は t の共有第2周記憶 S を枝 s、最終層記憶 C を枝 c から取り、以後を再計算した CE の和。共有4層は枝 s で再実行し、最終層入力の t だけを枝 c に差し替える。後続に対しては当該 KV の交換と等価。混成枝の現在 logit は使わない。
- F=F(u⁰) で **φS=(F00−F10+F01−F11)/2、φC=(F00−F01+F10−F11)/2**。交互作用は F00−F10−F01+F11。**Ω=F11(u¹)−F11(u⁰)、Y=D+φS+φC−Ω**。JSON の u1 は逆基準で Ω=F00(u¹)−F00(u⁰)。強制位置は後続固定で D, φS, φC のみ比較し j, Ω, Y は null。

窓ごとの内点数を N、実際に抽出した内点数を k とすると、各標本の抽出確率は k/N。各行の `weight` は N/k、全数調査の内点は1、強制位置は0とする。`interior_mean` は D、φS、φC、交互作用、Ω、Y について、標本の加重和を全窓の内点総数 `interior_count` で割った推定値。JSON と Markdown に標本数 `sampled_count` とともに出力し、内点または標本がゼロなら平均を null（表では —）とする。窓抽選の CE は抽出にかかわらず全有効トークンを使う。

## A と A+B　exact_loop_100m.py

### 公開記憶と行動

`ExactLoopLM` が元の LoopedLM を保持し、ゲートを読出し用と書込み用に独立複製する。初周 z と既存 quota で書込み w を先に決める。各行で長さ T、追加周回 R、深い書込み W、0≤W≤R≤T。書込み以外の候補は M=T−W、読出し枠 H=R−W。残り候補数は「残り位置数−残り書込み数」で因果的に既知。

|行動|現在の出口|未来へ渡す各層の KV|消費|
|---|---|---|---|
|0 停止|浅い|初周 z から投影|なし|
|1 私的読出し|深い|初周 z から投影|H を1|
|2 書込み|深い|当該層の深い入力から投影|W を1|

過去は公開 KV のみを読み、自位置はその層の入力から作った KV で読む。`_read` が softmax 前の対角要素を置換し、加重和に対角重み×(私的V−公開V) を加える。キーとクエリは元位置の RoPE。W=0 が A、W=R かつ同じ票なら既存 routed_head。低ランク補正なし。固定入力・固定 w で私的選択が未来に漏れず、浅深2表が全経路で共通になる。

### BF16 と autocast

既存の `inference_model` と同じく、BF16 化の対象は本体とし、ゲートと RoPE 周波数は元の FP32 を保持する。reader・writer は複製時に FP32 とし、票と writer 教師回帰の計算中は autocast を無効にする。全体を FP64 にした検証では FP64 を保つ。ラッパー全体の BF16 変換はゲート重みも丸めるため避ける。

公開側は各層で既存の `routed_head` と同じ入力列を一括で QKV 投影し、書込み位置は同じ SDPA を使う。W=R なら選択後の全位置がこの経路を通る。私的読出しは投影・RoPE 後に autocast を切り、スコア・softmax・V の加重和・対角補正まで FP32（倍精度検証では FP64）で計算し、出力投影の直前に SDPA の出力型に戻す。私的読出しと逐次推論は演算順が異なり、BF16 の僅差で順位が変わり得る。CPU の BF16 本体と autocast で W=R の票・logit・argmax の完全一致を検査する。異なるデバイスやカーネル間でのビット一致は保証しない。

### 厳密な条件付き期待 CE

候補の周辺確率 `[B,M]` を次のどちらかで求める。どちらも残枠の計算は FP64。書込み位置の p=1、他は対応する周辺確率を置き、**J=Σ[(1−p)ℓ浅+pℓ深]/(BT)**。書込み列の全組合せや自由生成の分岐は平均しない。

- **DP**（第6節）では残位置 n、整数残枠 b に対し q=σ(score+logit(b/n))。b=0 で0、b=n で1。初期 μ(H)=1、各状態で μ(1−q) を b へ、μq を b−1 へ送る。p=Σμq。時間 O(M(H+1))。
- **linear**（第12.4節）では実数残枠 b=H から開始し l=max(0,b−n+1)、u=min(1,b)、x=l+(u−l)σ(score+logit((b/n−l)/(u−l)))。l=u なら x=l。p=x として b←b−x を微分可能なまま更新する。時間 O(M)、順方向の残枠は1行1値。これは DP とは別の方策。`sample` は累積の床・天井に従う逐次丸めで全行ちょうど H 回を実現する。いずれの計算量も **2表計算後の集計のみ**。参照 attention は O(B×heads×T²) のスコアを保持する。

linear の区間分岐は b<1 と b>n−1 のときだけ端の式を使い、等号は中央の式で微分する。全スコア0、M=4、H=2 のとき、0始まりで ∂x[2]/∂score[1]=−0.125 となる。

`train_step` は reader 専用。H=0（R=0 や W=R を含む）または H=M では全ての読出しが確定する。損失と勾配は計算するが、渡された optimizer の step 全体を省略し、AdamW の重み減衰・モーメント・ステップ数を更新しない。

```python
import torch
from exact_loop_100m import ExactLoopLM, train_step, oracle_ce

# ids, y は訓練用のパディングなし [B,512]。短い末尾は実長ごとに分ける。
net = ExactLoopLM.from_checkpoint("snapshots/800M/latest.pt")
opt = torch.optim.AdamW(net.reader.parameters(), lr=3e-4)
loss = train_step(net, opt, ids, y, total=154, write_slots=32, threshold=0., method="linear")
logits, actions = net.sample(ids, 154, write_slots=32, threshold=0.)
bound = oracle_ce(net(ids, write_slots=32, threshold=0.), y, 154)
```

A は `write_slots=0`。A+B では事前に**訓練窓だけ**で B の `intervention` を計算し、その1窓の行リストを `net.writer_loss(ids, rows)` に渡す。φS+φC を Huber 回帰して writer のみ更新し、独立な校正集合で閾値を決める。上の0は動作例。評価 CLI の出力を学習に流用しない。読出し学習中は writer に勾配を流さない。固定列を検査する場合は `write_slots` の代わりに `writes=bool_mask` を渡す。oracle は非書込み位置の真の改善上位 H 件を強制採用した診断下限で、配備には使えない。

## C　speculative_kv_100m.py

```sh
python speculative_kv_100m.py --checkpoint snapshots/800M/latest.pt --gate gates/800M/gate.pt --data data --budget 1.60 --ctx 128 512 --prompts 3 --steps 128 --width 8 --caps 1 2 4 --repeats 4 --device cpu
```

`SpeculativeKV` は B=1 の KVDecoder を継承。確定済みの末尾 ID と同じ ID の直近の出現箇所から続きをコピーし、一致なしなら1入力。候補 `[1,L]` を窓末までに制限し、前段・初周を一括実行。残枠と元の窓末で quota 票 a を得て、**v=max{i | Σⱼ≤ᵢ aⱼ≤m}**。有効な深い行のみを最大 m 件に詰め、停止位置は KV 投影のみ、最終層は先頭 v 件のみ処理する。可変長の参照実装で固定タイル最適化は含まない。

固定2周対照は全票が深いので、窓末までに制限した候補長 L に対し v=min(L,m) を初周前に決める。既存の `KVDecoder.push` で連続する先頭 v 件だけを全10層に通し、ゲート、nonzero、行の gather/scatter を省く。計測値は first=second=final=v とし、枠制限は v<L で数える。

最初の不一致位置までの予測を確定し、その予測 ID を次の未処理入力にする。全一致なら v 件、EOS 指定時はそこまで。全10層の有効範囲は `[:pos]` だけで、未確定の領域は次の attention 前に上書きする。減算は確定分のみ。prefill と生成の予算窓は既存 generate と同じ。

RTX 4060 Ti 計測時の指定は `--device cuda`。出力はプロンプト別 JSON Lines。固定2周・動的それぞれの逐次、同一候補器で各 m と m=L の投機をウォームアップ後に交互順で比較。生成 ID・深度の逐次版との不一致は例外。生成速度は確定数÷総時間で、候補作成・棄却・同期込み。prefill が最初の1語を返し、以後 steps 語を計時する。入力込み時間、論理 K、破棄込み物理 K、検証回数、枠制限回数、却下位置数、メモリも記録する。BF16 の閾値・順位境界での一致は実機で再検査する。

## 検証と棄却

`phase4_scale100m` で `python -m pytest -q`。新規テストは CPU 上で全列挙と CE・勾配、KV 交換、全有効キャッシュ、生成・予算、実寸ランダム重みの保存形式を検査する。800M / 1.6B の学習済み品質や GPU 速度は未測定。

- B は等予算両端差と Y の不一致、全後続停止で φS≠0 なら実装を棄却。未見集合で D 単独や窓抽選に勝てなければ複雑な教師を採用しない。
- A は記憶漏洩、全列挙との差が 1e−5 超、または oracle でも強い対照に負ければ中止。A+B は同等総費用で内点が W=0 と W=R の両端に勝てなければ単純化する。
- C は逐次との不一致で棄却。同じ候補器の固定2周と m=L の動的投機を超えなければ深い枠の速度効果を主張しない。品質・p95・複数文脈を含む最終判定は提案書第5・13節に従う。
