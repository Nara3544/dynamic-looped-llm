# Phase 4 · 100M Looped / Dense LM と英語哲学評価

このディレクトリのみで動く。準備したのは学習・整形・評価コード、Kaggle用の雛形、独自の英語64問。原文、本番シャード、学習済み重みは含まない。所要時間とGPUメモリは実機の Section 0 で判定する。

## 構成

- 6個の独立した pre-RMSNorm decoder block。先頭1層、共有4層をK回、末尾1層。K=2で実効10層。RoPE、因果SDPA、GQA 16 query / 4 KV heads、head幅64、SwiGLU、隠れ幅1,024、共有入出力語彙16,384。シーケンス長512。
- FFN幅3,072だと91,311,235個。幅をGPU向けに256の倍数で選び、3,584で **100,748,419個**。内訳は共有埋め込み16,777,216、6ブロック81,801,216、入力注入2,097,152、深さ4,096、最終Norm 1,024、ReZero 2、ゲート67,713。ゲートは事前学習中凍結。
- Dense対照は6層を各1回だけ実行し、先頭・末尾のFFN幅3,680、中間4層3,712。全 **100,742,144個** が学習対象。Loopedとの総数差は6,275個（約0.0062%）。
- 2周目から先頭層の出力を W[h,base] で再注入し、Wを [I,0] に初期化。各周の深さ埋め込みを加える。最初の2周は通常更新。3、4周目は h + αₖ(Fₖ(h) − h) を使い、α₃=α₄=0 で開始する。注入・深さも残差内に含めるので初期K=2,3,4の出力は同じ。
- 蒸留する場合は学習済み本体を eval にし、`model.gate.requires_grad_(True)` とゲート専用Optimizerで `model.distill_loss(ids)` を最小化する。教師は第1周の語彙分布エントロピー、学生はLayerNormと幅64のMLP。閾値は検証セットで選び `model.gated(ids, threshold)` がlogitsと各位置のK=1/2を返す。動的Kの事前学習とゲート蒸留は別工程。混在時は停止した位置を第1周の出力に固定する。参照評価では共有層ごとに状態を保持し、キャッシュ推論ではその状態から各共有層の KV だけを一度再投影する。

## ローカルで検査

Python 3.11以上。以下はすべてこのディレクトリで実行。既存の仮想環境を利用できる。新設時は `python3 -m venv .venv`、`source .venv/bin/activate`、`python -m pip install -r requirements.txt`。

```bash
export TMPDIR="$PWD/.tmp" HF_HOME="$PWD/.cache/huggingface"
mkdir -p "$TMPDIR"
python -m pytest -q test_phase4.py test_gate_100m.py
python -m phil_eval.eval_philosophy --blind --out blind.jsonl
```

実寸モデルの短系列forward/backwardをCPUで検査する。長いリレー、全Kの因果性、ReZero、ゲート勾配、採点、SFT、Kaggle梱包は縮小データで検査する。GPUでの速度・メモリ・ビット一致をこの試験から推定しない。

## RTX 4060 Ti での試走と本番

### 10M の独立した試走

下記の原文3種を用意して実行する。10Mちょうどのシャードを1枚作り、2B用WSDを1/200に縮めて減衰まで確認する。最終更新は5,760トークン。試走と本番のmanifestは別なので、試走の重みは本番に引き継がない。

```bash
python prepare_shards_1b.py --input-dir raw --out data10m --num-shards 1 --shard-tokens 10000000
python train_section.py --data data10m --out run10m --variant looped --amp bf16 --compile --micro 1 \
  --lr-schedule wsd --warmup-tokens 200000 --decay-start-tokens 8000000 --decay-end-tokens 10000000 --minutes 0
```

CUDA対応のPyTorchとTorchInductorを実行できる環境を使う。初回のコンパイル時間も通常ログの速度に含む。`metrics.jsonl` の最終行で tokens=10000000、complete=true、CE、rank0_peak_allocated_mib、rank0_peak_reserved_mib を確認する。比較用には `--variant dense --out run10m-dense` に差し替える。FP16 の場合は初回から `--amp fp16` を指定する。コンパイルを切り替えても重みとOptimizerは読み込める。カーネルの違いによる数値差はあり得る。

### 2B の本番例

200M × 10枚を生成し、8枚目の完了時点で分岐する。最後の2枚を現代10%・古典5%に増やす例。省略時は全枚で一般95%・現代3.5%・古典1.5%。前半も `--modern-pct` と `--classic-pct` で変更できる。比率は各windowで整数トークンになる値を指定する。後半の開始は1始まりで、既定は分岐直後。分岐位置は完了したシャード数で指定する。配合と分岐は独立に設定できる。

```bash
python prepare_shards_1b.py --input-dir raw --out data2b --num-shards 10 --branch-after 8 \
  --finish-from 9 --finish-modern-pct 10 --finish-classic-pct 5
# Bash。各区間の完了後だけ次へ進む。再開時は中断した区間にその latest.pt を渡す。
base=(python train_section.py --data data2b --variant looped --amp bf16 --compile --micro 1 --lr-schedule wsd --minutes 0)
"${base[@]}" --section 1 --out run1
# section 2〜8 の例。中断時には以降の実行を止める。
for i in {2..8}; do
  "${base[@]}" --section "$i" --resume "run$((i-1))/latest.pt" --out "run$i" || break
done
# run8 の complete=true を確認し、同じチェックポイントから2経路を作る。
"${base[@]}" --section 9 --branch fixed --resume run8/latest.pt --out run9f
"${base[@]}" --section 9 --branch dynamic --resume run8/latest.pt --out run9d
"${base[@]}" --section 10 --branch dynamic --resume run9d/latest.pt --out run10d
```

- 上の配合では一般1.86B、現代96M、古典44M。10周上限なら重複と検証分を除いた哲学原文が各9.6M、4.4M以上必要。全シャードを通した反復回数を検査し、各シャードの配合は manifest の `shards[].per_window` に保存する。
- `--lr-schedule wsd` は既定で40Mまで線形ウォームアップ、1.6Bまで一定、2Bまでcosine減衰、以降はピークの10%。成功した更新の有効ラベル数で進む。従来の `--lr-schedule cosine` が既定。Denseはfixed専用で全区間K=1。検証と哲学評価はチェックポイントからモデル種別を読む。
- 3Bまたは5Bへの延長を視野に入れる場合は、学習前に `--num-shards 15` または `25` で必要な最大量を生成する。学習中のmanifest差し替えは不可。例として5Bを用意して1.6B時点で3B完走を選ぶなら、section 9以降に `--decay-start-tokens 2600000000 --decay-end-tokens 3000000000` を加え、section 15で止める。5Bなら4.6B→5B、section 25まで。旧・新両方の減衰開始時点を越える前に予定を変更する。減衰済みの重みから変更する場合は減衰前の保存点に戻す。
- 既存の本番シャードを使って試走をそのまま継続する場合は、section 1に `--max-updates 305` を付けると既定バッチで9,994,240トークン。続きは同じsectionに `--resume run1/latest.pt` を付け、更新数制限を外す。

## 800M での出口診断と実生成ベンチ

以下は 10 枚構成の例。完了した section 4 の保存点を読み、学習チェックポイントは更新しない。5 枚構成ならデータ名を `data` に変更する。

```bash
python distill_gate_100m.py --data data2b --checkpoint run4/latest.pt --device cuda --teacher entropy --out run4-entropy
python distill_gate_100m.py --data data2b --checkpoint run4/latest.pt --device cuda --teacher delta_ce --out run4-delta
python infer_100m.py --data data2b --checkpoint run4/latest.pt --gate run4-entropy/gate.pt --device cuda --ctx 128 512 --steps 128 --budget 1.30 1.40 1.50 1.60 1.80 1.98
```

- 凍結した本体から第1周の特徴を取り、エントロピーまたは CE(K=1) − CE(K=2) を標準化してゲートだけを学習する。本体の SHA-256 を前後で照合する。section 1 の先頭256窓を蒸留用、末尾64窓を校正用にし、各区分の `val_*.bin` 全体を最終評価に使う。範囲の重複と分割間の同一入力窓・ラベル窓を拒否する。小規模データは `--train-windows` と `--cal-windows` で調整する。
- `REPORT.md` と `results.json` に一般・現代哲学・古典哲学の固定 K=1 出口診断と6予算の判定を出す。K=2 比 ΔCE ≤ +0.020 を各区分で判定する。校正分位点を3区分で共用し、窓ごとに継続数を最も近い整数に丸め、残り枠が尽きた時と全枠が必要な時だけ判断を補正する。位置別の校正 ΔCE 上位を使う固定対照、同数を無作為に割り当てる対照と比較する。
- `gate.pt` は元のチェックポイントの SHA-256 と対応する。ベンチは B=1。CUDA では閾値校正・評価・生成で本体 BF16、ゲートと RoPE 角度は FP32。CPU は全て FP32。プロンプトと生成区間に別々に予算を割り当て、ウォームアップとプロンプト処理を除き、実ゲート・KV更新・語彙射影・greedy 選択込みの生成速度、実測平均K、固定2比、PyTorch のピーク確保・予約 MiB を JSON 行で出す。Windows の共有 GPU メモリは計測直後のプロセス別スナップショットで、取得不能時は `null`。速度と品質は別々に確認する。
- Python では `KVDecoder(model, capacity, k=1)`、`k=2`、または `threshold=cut` を指定して `push(ids)` に形状 [1,T] の新規入力を渡す。`generate(model, prompt, steps, threshold=cut)` は次のIDと予測元の深度を順に返す。`target_k` 省略時は閾値だけで停止する。

## 1.6B から分岐 D を学習する

10 枚構成、WSD、section 8 完了後の例。上の本番例と同じ micro 1、activation checkpoint 有効で開始する。出力先を分け、固定経路との比較用に section 8 を残す。

```bash
python train_section.py --data data2b --lr-schedule wsd --amp bf16 --micro 1 --checkpoint --section 9 --branch dynamic --k-schedule branch_d --resume run8/latest.pt --out run9-branch-d
# 別設定（例 micro 2、--no-checkpoint）で section 9 を中断し、メモリを節約して再開する場合のみ
python train_section.py --data data2b --lr-schedule wsd --amp bf16 --micro 1 --checkpoint --allow-memory-config-change --section 9 --branch dynamic --k-schedule branch_d --resume run9-branch-d/latest.pt --out run9-branch-d
# section 9 完了後。直前と同じメモリ設定で続ける
python train_section.py --data data2b --lr-schedule wsd --amp bf16 --micro 1 --checkpoint --section 10 --branch dynamic --k-schedule branch_d --resume run9-branch-d/latest.pt --out run10-branch-d
```

- 既定の dynamic は従来どおり更新ごとの一様抽選。`branch_d` は `--k-probs 0.4,0.3,0.2,0.1` と同じで、区間単位で件数を丸め、平均 K=2、端数更新 K=2 を保って並べ替える。任意比率は合計1の4値で指定する。分岐後の比率変更は拒否する。
- `--allow-memory-config-change` で緩和するのは micro と activation checkpoint の照合だけ。global batch、seq、world、精度等は維持し、累計有効ラベル数、WSD、Optimizer、次のデータ位置を引き継ぐ。勾配の加算順が変わると丸め差が生じ得る。
- 分布指定時は各成功更新を `metrics.jsonl` に記録する。K別の累計更新数 `k_hist`、有効ラベル数 `k_tokens`、今回と累計の推定学習 FLOPs（`step_flops`、`train_flops`）を保存点にも残す。推定は各深度で使う線形層・語彙射影・因果注意の順伝播と逆伝播が対象。再計算、パディング、失敗更新を除く。

## 原文の準備と既定の1B生成

1. 英語の現代哲学解説と古典原典を別々に収集し、使用条件、出典、言語、同一作品の異版を確認する。例は英語Wikipediaの解説記事や、利用可能なProject Gutenbergの英訳・英語古典。事前選別したJSONLを直接 `raw/modern_phil.jsonl` と `raw/classic_phil.jsonl` に置ける。各行は最低 `{"text":"...","language":"en"}`。出典・許諾・帰属は元データとともに保管する。
2. 記事ダンプと選定済みの古典テキスト群から作る場合は下記の任意コマンドが使える。記事は title, text, url 等の英語JSONL。キーワードによる候補抽出なので採用前に標本を点検する。古典側は指定フォルダのUTF-8の txt 全件を英語として取り込む。
3. `raw/general.jsonl` が無ければ HuggingFaceFW/fineweb-edu の sample-10BT をストリーミングする。再現性を優先するなら事前に固定した同じスナップショットをJSONLで渡す。全入力で空白と大小文字を正規化した文書重複を除き、評価シナリオ・正答の冒頭最大12語を含む文書を拒否する。言い換えや部分重複、外部トークナイザの学習履歴には効かない。
4. 検証用に各ソースの先頭から文書単位で取り分け、最大65,536トークンずつ保存する。作品単位の分割が必要なら入力を1作品1行にする。残りからByteLevel BPEを学習。既存の互換トークナイザは `--tokenizer path/to/tokenizer.json` で指定できる。EOSは0。
5. 一般文は950Mの非反復ストリーム。重複除去・検証用除外後に現代哲学3.5M、古典1.5M以上の原文トークンを用意する。既定の `--max-passes 10` を超えるとエラー。哲学は最大2,048トークンの断片にして周回ごとに再シャッフルする。100万トークンごとに一般950k、現代35k、古典15kを混ぜる。1Bの物理ファイルはlittle-endian uint16で合計2GB。生成完了後に限り manifest.json があり、各SHA-256、配合、検証長、プール量、実効反復数を含む。出力先には新しいディレクトリ名を指定する。

```bash
# 原文を直接置いた場合は最初のコマンドを省略
python collect_philosophy.py --articles english_articles.jsonl --classics english_books --out raw
python prepare_shards_1b.py --input-dir raw --out data
```

## 既定の1B計算計画とリレー

|区間|物理シャードと累計|K|哲学の内訳（現代＋古典）|16,000 tokens/s と仮定した計算時間|
|---|---|---|---|---|
|0|1の冒頭を試走、学習進捗に算入せず|2|同一の混合ストリーム|約45秒＋初期化|
|1|1、0→200M|2|7M＋3M|3.47h|
|2|2、200→400M|2|7M＋3M|3.47h|
|3|3、400→600M|2|7M＋3M|3.47h|
|4|4、600→800M|2|7M＋3M|3.47h|
|5 固定|5前半、800→900M|2|3.5M＋1.5M|1.74h|
|5 動的|同じ5前半、同じ800Mから|更新ごとに1〜4を一様抽選|3.5M＋1.5M|同速なら1.74h|
|5b|選択した分岐だけで5後半、900M→1B|選択を継承|3.5M＋1.5M|同速なら1.74h|

1経路は1B、両方を比較して片方を完走すると延べ1.1B。上表の仮定なら17.36h / 19.10h。動的側の平均Kは2.5で速度が落ち得る。起動、保存、評価、再試行は別。200Mを3〜4時間で処理するには約18,519〜13,889 tokens/s、1Bを17時間で処理するには約16,340 tokens/sが必要。時間は tokens ÷ 実測tokens/s ÷ 3600 で再計算する。週30h・各回12hを計画上の上限とし、開始前に残枠を確認する。比較込みなら余裕を見て合計27h以内を目安とする。遅いときは同じ区間を次回に繰り越す。

```bash
# T4 ×2。2更新のウォームアップ後20更新を測定。保存なし
torchrun --standalone --nproc_per_node=2 train_section.py --data data --benchmark 20 --amp fp16
# RTX 4060 Ti 8GB。メモリ節約のため1系列ずつ蓄積
python train_section.py --data data --benchmark 20 --amp bf16 --micro 1
# 例として同一の2 GPU構成で進める
torchrun --standalone --nproc_per_node=2 train_section.py --data data --section 1 --out run1
torchrun --standalone --nproc_per_node=2 train_section.py --data data --section 2 --resume run1/latest.pt --out run2
# 3、4も直前の完了済みlatest.ptを指定
torchrun --standalone --nproc_per_node=2 train_section.py --data data --section 5 --branch fixed --resume run4/latest.pt --out run5f
torchrun --standalone --nproc_per_node=2 train_section.py --data data --section 5 --branch dynamic --resume run4/latest.pt --out run5d
python validate_lm.py --checkpoint run5d/latest.pt --data data --device cuda --k 1 2 3 4
python validate_lm.py --checkpoint run5f/latest.pt --data data --device cuda --k 2
# 例として動的分岐を選んだ場合
torchrun --standalone --nproc_per_node=2 train_section.py --data data --section 5b --branch dynamic --resume run5d/latest.pt --out run1b
```

- `--benchmark 20` は有効トークンの合計速度、全rank中最大のPyTorch確保・予約メモリMiB、区間、200M、1Bの推定時間をJSON出力。約2分は目標。T4の実測が優先。K=4側の余裕は800M到達後に動的側のコマンドにも `--benchmark 20` を加えて再確認する。計測は初期化、ファイル保存、CUDAコンテキスト等の外部メモリを含まない。
- 既定はブロック単位のactivation checkpoint、FP32重み、AMP自動選択、FP16時GradScaler、global batch 32,768、micro 2、AdamW、2%ウォームアップ後cosine減衰。T4×2で16回、単GPU micro 1で64回蓄積。FP32重み・勾配・Adamの2モーメントは合計約1.50GiB/台で、活性、DDP、作業領域は別途必要。OOM時は本番開始前にmicro 1、必要ならseq 256で再計測する。
- 250更新ごとと終了時に `latest.pt` を一時ファイルから原子的に置換。重み、Optimizer、Scheduler、Scaler、rank別Python/NumPy/CPU/CUDA乱数、シャード位置、分岐、累積loss・トークン数・K度数・overflow回数を含む。末尾端数はマスクして有効数で正規化。FP16更新失敗は同じ入力で再試行。ステップ単位のK抽選はseedと更新数から再現する。
- `--minutes` は更新完了後のソフト停止で既定240分、0で無制限。`--max-updates N` でも中断できる。`complete=false` のときは同じsection・branchで再開。中途の強制終了では最後の正常保存まで戻る。厳密再開には同じmanifest、world size、精度、学習設定を使用。ビット再現を優先する場合は初回から `--deterministic` を指定しGPU、ドライバ、PyTorch版も固定する。異なるGPU環境でのビット一致は保証しない。
- 分岐選択には同一検証文書の一般・現代・古典別CE/PPLと実測速度を用いる。未見64問は最終評価まで温存する。

## Kaggle APIでの実行例

100M Dense / Looped の 2B 学習には [T4×2 用の Private Dataset 作成と区間リレー手順](kaggle/README_DENSE.md) を使う。以下は従来の 1B 用。

ローカル準備だけなら下記のpushは不要。非公開データセットとして利用条件を満たす data 一式を同一ディレクトリ構造で登録しておく。Kaggleの[メタデータ仕様](https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels_metadata.md)と[コマンド仕様](https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md)に合わせ、`kaggle/pack.py` がステージごとの kernel-metadata.json とソース埋め込み済み relay.py を生成する。インターネットは無効、GPUはNvidiaTeslaT4。評価問題や解答は含めない。

```bash
OWNER=your-account
python kaggle/pack.py --owner "$OWNER" --dataset "$OWNER/phase4-shards"
kaggle kernels push -p kernels/s0 --accelerator NvidiaTeslaT4
kaggle kernels status "$OWNER/phase4-s0"
kaggle kernels output "$OWNER/phase4-s0" -p run-s0
# ベンチログ確認後に1区間ずつ実行
kaggle kernels push -p kernels/s1 --accelerator NvidiaTeslaT4
kaggle kernels status "$OWNER/phase4-s1"
kaggle kernels output "$OWNER/phase4-s1" -p run-s1
tail -1 run-s1/metrics.jsonl
```

完了を確認して s2 → s3 → s4 → s5-fixed と s5-dynamic → 選択した s5b-* へ。各 kernel_sources は直前の1件だけを参照する。分岐比較が終わるまでs4の出力を更新しない。1回の設定は230分、終了時の出力確定に余裕を持たせる。Kaggle側の強制停止では作業中の保存物を取得できない可能性がある。週の枠はスクリプトが自動取得しない。

```bash
# s1が途中終了した場合。新しいslugで継続し、s2の参照元も明示する
python kaggle/pack.py --owner "$OWNER" --dataset "$OWNER/phase4-shards" --stage s1 --previous "$OWNER/phase4-s1" --suffix=-part2
kaggle kernels push -p kernels/s1-part2 --accelerator NvidiaTeslaT4
# 完了後、別の出力フォルダにs2を再作成
python kaggle/pack.py --owner "$OWNER" --dataset "$OWNER/phase4-shards" --stage s2 --previous "$OWNER/phase4-s1-part2" --out kernels-resumed
kaggle kernels push -p kernels-resumed/s2 --accelerator NvidiaTeslaT4
```

## 哲学SFTの準備

英語のPhilosophy Stack Exchangeの手元のPosts.xmlから、採択回答で質問スコア1以上・回答3以上、双方のライセンス欄がCC BY-SA 4.0で投稿者IDがあるペアを抽出できる。HTMLを除去し、投稿履歴・著者へのリンクを保持する。元のデータの利用条件、帰属、改変表示、再配布条件を個別に確認する。独自JSONLなら最初のコマンドを省略できる。

```bash
python -m phil_eval.import_stack Posts.xml --out pairs.jsonl
python -m phil_eval.prepare_sft pairs.jsonl --tokenizer data/tokenizer.json --out sft
```

各行に language=en、source、license、可能ならattributionを付ける。本文は prompt と response、または messages 配列で任意のsystemに続けてuserとassistantを交互に記述する。許可リスト、言語指定、文字比、語数、反復、削除表示、重複質問、評価汚染、長さを検査。正規化した先頭質問のハッシュで約95:5に分け、train.jsonl、validation.jsonl、stats.jsonを書き出す。トークナイザ指定時は assistant 本文とEOS以外を−100にした未シフトのlabelsも付く。学習時に `model(ids[:,:-1], labels[:,1:])` として1回だけシフトする。SFTの重み更新はこの整形処理には含めていない。

## Dialectical Reasoning 64

義務論、功利主義、徳倫理、認識論、形而上学、仏教哲学、儒家倫理、政治哲学。各分野で Claim / Counterargument / Rebuttal / Contradiction を2問ずつ、計64個の独立した英語場面。3択の正解率は偶然水準1/3。モデルで各選択肢の継続トークン平均対数尤度を計算し最大を採用する。選択肢同士をプロンプトに並べず、正解とルーブリックはモデルに渡さない。外部モデルには blind.jsonl のみを渡す。

```bash
python -m phil_eval.eval_philosophy --checkpoint run1b/latest.pt --tokenizer data/tokenizer.json --device cuda --k 2 --generate 80 --out predictions.jsonl
python -m phil_eval.eval_philosophy --predictions predictions.jsonl --ratings ratings.jsonl
```

外部予測は各行 `{"id":"DR001","choice":0,"rationale":"..."}` でchoiceは0始まり。自動採点のみならrationaleとratingsは省略可能。生成は選んだ回答に続けて理由をgreedy生成する。説明の評価者は各問のrubricの2観点と推論の一貫性を0（誤り・欠落）、1（関連はあるが不十分）、2（正確に場面に適用）で独立採点する。各行 `{"id":"DR001","criterion_1":2,"criterion_2":1,"coherence":2}`。全IDの過不足・重複を検出する。全体・課題別・分野別に正解率、6点満点の平均、正解かつ全観点1以上・合計5以上の割合を集計する。人手の評価がない場合は説明の質を推測しない。選択式の識別能力と自由生成能力は別に解釈する。少数の自作問題であり外部妥当性・言い換えの完全な未見性は未検証。
