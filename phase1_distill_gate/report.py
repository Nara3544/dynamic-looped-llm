from phase1_distill_gate import experiment as e

r = e.ev.read(e.ROOT / "results.json")
e.validate(r)
d = e.sha(e.ROOT / "results.json")


def pf(b):
    return "PASS" if b else "FAIL"


names = {
    "A2": "A 固定2",
    "C2": "C 固定2",
    "margin": "教師 M",
    "entropy": "教師 H",
    "mlp_margin": "MLP M",
    "linear_margin": "Linear M",
    "mlp_entropy": "MLP H",
    "linear_entropy": "Linear H",
    "position": "位置固定",
    "shuffle": "シャッフル",
}
lines = [
    "# 分岐 C の確信度蒸留",
    "",
    "Version 8 の追加 100M 最終地点（3,052 更新）を使用。同一 FLOPs 地点は対象外。M は上位2ロジットの差、H は予測エントロピー。教師ごとに独立した Linear と MLP を学習した。",
    "",
    "## 判定",
    "",
    "① 全9条件で対応する教師との CE 差が +0.005 以内。② K≈1.98 の全3区分で A 固定2との差が +0.020 以内。③ 全9条件で位置固定とシャッフルの両方より CE が低い。丸め前の値を使用。M 基準の列は、H 蒸留も含めて従来のマージン教師と比較した補足判定。",
    "",
    "|蒸留|① 対応教師比（最大差）|② A 比（最大差）|③ 両対照（勝数）|総合|M 基準①（最大差）|",
    "|---|---:|---:|---:|---:|---:|",
]
for k, v in r["verdict"].items():
    a, b, c = v["tests"]
    allrows = [j for z in v["delta"].values() for j in z.values()]
    wins = sum(max(j["position"], j["shuffle"]) < 0 for j in allrows)
    lines.append(
        f"|{names[k]}|{pf(a)} {max(j['teacher'] for j in allrows):+.6f}|{pf(b)} {max(j['A'] for j in v['delta']['1.98'].values()):+.6f}|{pf(c)} {wins}/9|{pf(v['passed'])}|{pf(v['vs_v8_margin'])} {max(j['margin'] for j in allrows):+.6f}|"
    )
lines += [
    "",
    "## 全量評価",
    "",
    "各欄は CE（nats） / PPL。一般 131,071、現代哲学 30,977、古典哲学 20,044 の計182,092トークン。512ごとに文脈をリセットし、末尾を含むトークン加重平均で算出。PPL は exp(CE)。",
    "",
    "|目標 K|手法|一般|現代哲学|古典哲学|",
    "|---:|---|---:|---:|---:|",
]
for budget in ["2", *e.BUDGETS]:
    for k, label in names.items():
        if (budget == "2") != (k in ("A2", "C2")):
            continue
        z = r["rows"][k if budget == "2" else k + "_" + budget]
        lines.append(
            f"|{budget}|{label}|"
            + "".join(f"{z[s]['ce']:.6f} / {z[s]['ppl']:.3f}|" for s in e.DOMAINS)
        )
lines += [
    "",
    "実測平均 K は各予算で全手法共通。第1〜4周それぞれで停止した件数も各区分内で完全一致。",
    "",
    "|目標 K|一般|現代哲学|古典哲学|",
    "|---:|---:|---:|---:|",
]
for budget in e.BUDGETS:
    z = r["rows"]["margin_" + budget]
    lines.append(f"|{budget}|" + "".join(f"{z[s]['mean_k']:.6f}|" for s in e.DOMAINS))
lines += [
    "",
    "## 蒸留ゲートの CE 差",
    "",
    "各欄は対応教師 / A 固定2 / 位置固定 / シャッフルの順。負値で蒸留ゲートが優位。",
    "",
    "|K|蒸留|一般|現代哲学|古典哲学|",
    "|---:|---|---:|---:|---:|",
]
for budget in e.BUDGETS:
    for k, v in r["verdict"].items():
        z = v["delta"][budget]
        lines.append(
            f"|{budget}|{names[k]}|"
            + "".join(
                " / ".join(
                    f"{z[s][t]:+.6f}" for t in ("teacher", "A", "position", "shuffle")
                )
                + "|"
                for s in e.DOMAINS
            )
        )
lines += [
    "",
    "## 方法と検証",
    "",
    "- seed 42、Kaggle T4×2。両分岐の latest.pt とデータの SHA-256 を V8 と照合した。分岐 C は eval モード、全パラメータの勾配を無効化。GPU 0 で蒸留、GPU 1 で固定・教師・対照を再評価した。",
    "- data_finishing100 の train.bin 先頭 2,097,152 トークンから共有4層の1周目直後の h₁ を取得。教師だけが最終ブロックと LM head を通して確信度を計算する。M は −log(1 + margin)、H は −Σ p log p をそれぞれ訓練区間で標準化し、MSE で回帰。教師のルーティングには負の生マージンとエントロピーを使用。学習には正解トークンを使わない。",
    "- Linear は RMSNorm → 512→1、MLP は RMSNorm → 512→64 → SiLU → 64→1。FP16 で保存した h₁ を FP32 に戻し、AdamW、初期学習率 0.003、最終 0.0003、バッチ 4,096、6 epoch。蒸留ゲートは h₁ から1回だけスコアを計算し全判断に再利用。最終 CE 用の語彙射影は各方式で共通。",
    "- train 末尾 32,768 トークンで各継続段階の条件付き分位点を校正。訓練・校正と3評価区分のトークン化後の整列窓の完全一致は区分間で0。部分一致は未検査。各512位置で次周への枠を (282,20,5)、(385,20,5)、(477,20,5) とし、短い窓は既知の長さで比例配分した。過去の継続・停止の累計だけで残枠を制御。評価系列全体での順位付けは行わない。",
    "- V8 と同じ位置別の校正 CE 改善量による固定マスク、校正停止列のシャッフル（seed 42）を使用。停止済み状態は共有各層で保持し、第3・4周は ReZero 係数を適用。教師2種・蒸留4種の全予算で後半を変更しても先頭256位置のスコア・停止深度・logit の変化は0。固定2および M 教師と両対照の CE は V8 と絶対差 0.0001 未満。",
    "- 単一 seed、シャッフル1系列の点推定。平均 K は論理的周回数。マスク計算で品質を評価しており、KV 更新込みの実時間短縮は未検証。",
    "",
    "## 保存と再現",
    "",
    f"- results.json SHA-256 `{d}`。Kaggle の出力とローカルに復元したバイト列が一致。各ゲートは保存後に strict 読み込みと全重み一致を確認。",
]
for k in e.STUDENTS:
    lines.append(
        f"- {k}.pt（{r['workers'][0]['fit']['params'][k]:,} パラメータ） SHA-256 `{r['sha256'][str(e.ROOT / (k + '.pt'))]}`"
    )
lines += [
    "",
    "公開済みの [集計](results.json) を再検証するには、リポジトリ直下で `python -m phase1_distill_gate.report` を実行する。蒸留をやり直す場合は、[分岐 C の集計](../phase1_rezero/results.json) に記録したハッシュに一致する A・C の重みとデータが必要。これらは公開版に含めていない。T4 を2台用意し、別の作業コピーのリポジトリ直下で以下を実行する。",
    "",
    """```sh
export OMP_NUM_THREADS=1
python -m pytest -q phase1_distill_gate
torchrun --standalone --nproc-per-node=2 -m phase1_distill_gate.experiment
python -c "from phase1_distill_gate.experiment import combine; combine()"
python -m pytest -q phase1_distill_gate
```""",
]
(e.ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
