# 100M Looped · 1.6B からの分岐実験

12 月 29 日 16:20 頃は到達見込み。開始条件は section 8 の保存完了。固定 K=2 のまま 2B まで進む本線を残し、同じ 1.6B から K=1/2 のみの短期学習を 2 本比較する。以降の数値は計画値。

## 1. 保存点を固定する

単一デバイスの既存学習環境で、このディレクトリから実行する。例では学習データを `data2b`、section 8 の完了ファイルを `run8/latest.pt` とした。手元のパスに合わせる。Python 3.11 以上、既存の PyTorch と NumPy を使う。配布 ZIP はコードと手順のみ。学習中のディレクトリに上書き展開しない。

次のコマンドは CPU で保存完了と署名を確認して、変更しないコピーを新規作成する。コピー先が存在すれば停止する。各コマンドは成功後に次へ進む。

```sh
python -c "from pathlib import Path; import shutil,torch; from train_section import sha; from branch_1600m import train_args; p=Path('run8/latest.pt'); q=Path('snapshots/1600M/latest.pt'); s=torch.load(p,map_location='cpu',weights_only=True,mmap=True); train_args('fixed',s,Path('data2b'),'cuda'); h=sha(p); q.parent.mkdir(parents=True,exist_ok=False); shutil.copyfile(p,q); assert sha(q)==h; print(h,s['signature'],s['metrics']['tokens'])"
```

- 前提は Looped、fixed、section 8、complete=true、cursor=200,000,000、累計 1,600,000,000、world=1、WSD 減衰 1.6B→2B。manifest の SHA-256 が一致し、200M × 10 枚以上、branch_after=8。出力された SHA-256 と署名を記録する。
- 以下の CUDA コマンドは対象機で後から実行する。学習時の micro、activation checkpoint、精度、seq、global batch、LR、seed と WSD 設定は保存点から復元する。例では本線と同様にコンパイルを有効にする。非コンパイル環境では全学習コマンドから `--compile` を外す。各出力は新規ディレクトリ。

## 2. 1.6B で固定出口・蒸留・速度を評価する

```sh
python branch_1600m.py score --checkpoint snapshots/1600M/latest.pt --data data2b --device cuda --out runs/1600M/base
```

`score` は entropy と delta_ce（CE₁−CE₂）を別々に蒸留する。section 1 の先頭 256 窓を学習、末尾 64 窓を較正に使い、一般・現代哲学・古典哲学の検証全量を同じ精度で採点する。各教師の `results.json` と `REPORT.md` に固定 K=1/2、ゲート、位置固定、シャッフルを保存し、`gate.pt` は元の保存点の SHA-256 に結び付ける。各 `speed.jsonl` は B=1、ctx=128/512、各 128 トークンの greedy 実生成。プロンプト処理とウォームアップを除き、判定・KV 更新・語彙射影・選択を含む。

採否には親の `summary.json` を使う。各蒸留単体の `all_pass` は自分の固定2との品質差だけを判定する。

## 3. 交換と記憶を診断する

まず一般、entropy、目標 K=1.40 の例。最初のコマンドは保存点の標準窓長で全窓、次は 512 窓 × 最大 4 内点の補助診断。既定の検証データは区分ごとに最大 65,536 トークン。長さ 512 では最大 128 窓なので、補助診断だけ窓長を 128 にする。長さによって文脈と quota が変わるため、両者の CE を直接比較しない。

```sh
python causal_diag_100m.py --checkpoint snapshots/1600M/latest.pt --gate runs/1600M/base/entropy/gate.pt --data data2b --device cuda --group general --budget 1.40 --samples 4 --bootstrap 2000 --seed 42 --out runs/1600M/diag/entropy-general-140-native
python causal_diag_100m.py --checkpoint snapshots/1600M/latest.pt --gate runs/1600M/base/entropy/gate.pt --data data2b --device cuda --group general --budget 1.40 --preset 512x4 --window-size 128 --bootstrap 2000 --seed 42 --out runs/1600M/diag/entropy-general-140-short
```

標準窓長 512 で 262,144 トークン以上ある検証区分なら、後者から `--window-size 128` を外す。`--preset 512x4` は完全な 512 窓を確保できない場合に停止する。窓の繰り返しや訓練データの流用はしない。データが短い場合は `--samples 4` で全実窓を使い、実数を報告する。3 区分 × 2 教師をまとめる場合は以下を使う。候補予算が別なら `1.40` と保存先を揃えて替える。

```sh
python -c "import itertools,subprocess,sys; from distill_gate_100m import GROUPS; [subprocess.run([sys.executable,'causal_diag_100m.py','--checkpoint','snapshots/1600M/latest.pt','--gate',f'runs/1600M/base/{t}/gate.pt','--data','data2b','--device','cuda','--group',g,'--budget','1.40','--preset','512x4','--window-size','128','--out',f'runs/1600M/all-140/{t}-{g}'],check=True) for t,g in itertools.product(('entropy','delta_ce'),GROUPS)]"
```

### 結果の読み方

- `causal.json` と `causal.md` に実窓数、実標本数、交換先の窓別ユニーク数・合計・最大・度数を出す。交換先は (窓, 位置) の組で数える。窓内の交換先は最大 2 位置に集中し得る。強制位置は内点平均から除く。標本数を独立な窓数として扱わない。
- 各窓の内点数 N、抽出数 k に対し行の重みは N/k。窓ごと復元抽出し、各反復で重み付き総和と分母、CE のトークン数、実測 p、L12 と対の差を再計算する。95% 区間は 2,000 回の 2.5・97.5 パーセンタイル。有効窓が 2 未満なら該当区間は null。文書間の依存や学習 seed 間の変動は含まない。
- `shared_only_ce` は全位置で予測と共有4層の第2周 KV を深くする。最終層は現在の Q と自分自身の K,V を深く、過去位置の K,V を浅くする。各位置の予測を確定した直後に、その位置の最終層 KV だけを K=1 に戻す逐次処理と等価。`shared_only_minus_k2` が負なら通常の固定2より改善。`routed_shared_only_ce` はゲートが選んだ深い位置だけに適用し、通常ゲートと L12 との差も出す。
- 単一位置の後続 CE 総和 Fsc は共有 KV の深さ s、最終層 KV の深さ c を 0=浅、1=深で表す。後続の割当を固定した `shared_memory_gain` = F00−F10、`shallow_final_gain` = F11−F10 は正が改善。現在の予測利得 D、対称分解 φS・φC、機会費用 Ω、等予算利得 Y は別に出す。全位置の変更効果は単一介入の和で代用しない。新経路は教師強制の診断のみで、通常ゲートの速度を新経路の速度に転用しない。

## 4. 同じ section 9 の先頭を比較する

```sh
python branch_1600m.py fixed --checkpoint snapshots/1600M/latest.pt --data data2b --device cuda --compile --out runs/fixed50
python branch_1600m.py mix20 --checkpoint snapshots/1600M/latest.pt --data data2b --device cuda --compile --out runs/mix20
python branch_1600m.py mix40 --checkpoint snapshots/1600M/latest.pt --data data2b --device cuda --compile --out runs/mix40
```

|経路|K=1/2/3/4 の計画比率|トレーナー指定|先頭 1,526 更新の K1 / K2 件数（seed 42）|
|---|---|---|---:|
|本線の中間保存|0/100/0/0|--branch fixed|0 / 1,526|
|mix20|20/80/0/0|--branch dynamic --k-probs 0.2,0.8,0,0|312 / 1,214|
|mix40|40/60/0/0|--branch dynamic --k-probs 0.4,0.6,0,0|615 / 911|

更新境界で止めるため、global batch 32,768 では 50M に最も近い **50,003,968** ラベル、累計 1,650,003,968。配分は section 全体で決まり、先頭部分の実測比率は計画と少し異なる。全経路で入力順、ラベル数、WSD の進行を揃える。FLOPs は異なるので `metrics.k_tokens` と `train_flops` の親からの差分も記録する。途中停止後に同じ `--max-updates` を再指定すると超過するため、本スクリプトは出力先の再利用を拒否する。

```sh
python branch_1600m.py score --checkpoint runs/fixed50/latest.pt --data data2b --device cuda --out runs/eval-fixed50
python branch_1600m.py score --checkpoint runs/mix20/latest.pt --data data2b --device cuda --reference runs/eval-fixed50 --out runs/eval-mix20
python branch_1600m.py score --checkpoint runs/mix40/latest.pt --data data2b --device cuda --reference runs/eval-fixed50 --out runs/eval-mix40
```

## 5. 採否と本線の続行

同一教師・同一目標 K（1.30 / 1.40 / 1.50 のいずれか）で以下をすべて満たした候補を採用対象とする。実測平均 K は窓の整数丸め込みで併記する。

1. 3 区分すべてで CE − 固定2 ≤ +0.020 nats。1.6B では同じ本体、短期比較では同じ累計トークンの固定本線を基準にする。
2. 3 区分すべてで同じ本体の L12、位置固定、シャッフルより CE が厳密に小さい。p = 実測平均 K − 1、L12 = (1−p) CE₁ + p CE₂。母数は全有効トークン。
3. 同じ本体の固定 K=2 比で実生成速度が ctx=128 と 512 の両方で 1.10 倍以上。欠測は不合格。僅差なら再測定し、窓単位の区間も添える。

固定本線は短期比較の保存点から section 9 の残りを学習し、完了後に section 10 へ進む。短期分岐の重みやゲートは混ぜない。

```sh
python branch_1600m.py finish9 --checkpoint runs/fixed50/latest.pt --data data2b --device cuda --compile --out runs/fixed1800
python branch_1600m.py finish10 --checkpoint runs/fixed1800/latest.pt --data data2b --device cuda --compile --out runs/fixed2000
python branch_1600m.py score --checkpoint runs/fixed2000/latest.pt --data data2b --device cuda --out runs/eval-fixed2000
```

完了条件は section 10、complete=true、累計 2,000,000,000。2B の結果は 1.65B の等トークン比較と分けて記録する。
