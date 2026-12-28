"""Produce the Markdown tables and confidence interval plot from results.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results.json").read_text())
rows = r["comparison"]
assert [row["passed"] for row in rows] == [True, False, False, False]
assert all(run["selection"]["group"] == 15 for run in r["runs"])


def name(row):
    return "平均" if row["seed"] == "mean" else str(row["seed"])


def interval(values, digits=3):
    return (
        "["
        + ", ".join(f"{x:+.{digits}f}" if x else f"{x:.{digits}f}" for x in values)
        + "]"
    )


def table(k=False):
    unit = "平均 K" if k else "正答率 (%)"
    fields = (
        ("router_k", "rule_k", "delta_k", "ci95_k")
        if k
        else ("router_pct", "rule_pct", "delta_pt", "ci95_pt")
    )
    a, b, delta, limits = fields
    digits = 5 if k else 3
    lines = [
        f"| seed | 範囲 | 学習 {unit} | 規則 {unit} | 差 | 対応付き95% CI |",
        "|:--|:--|--:|--:|--:|--:|",
    ]
    for row in rows:
        for label, m in row["metrics"].items():
            depth = "全体" if label == "overall" else f"d={label[-1]}"
            lines.append(
                f"| {name(row)} | {depth} | {m[a]:.{digits}f} | {m[b]:.{digits}f} | {m[delta]:+.{digits}f} | {interval(m[limits], digits)} |"
            )
    return "\n".join(lines)


budget_rows = []
for run in r["runs"]:
    sel = run["selection"]
    budget_rows.append(
        f"| {run['seed']} | {sel['n_pairs']} | {sel['n_scored']} | {100 * sel['val_expected_correct'] / 8192:.3f} | {sel['low'][15]}→{sel['high'][15]} | {run['mix']['high_count']} | {run['router_updates']:,} | {run['rule_updates']:,} | {run['agreement_pct']:.2f}% | {run['mode_agreement_pct']:.2f}% |"
    )

text = f"""# Day 6–7　累積発火数規則と学習ルーターの同予算比較

**判定は不合格。** 3シード平均は学習ルーター 99.443%、規則 99.540%。差は −0.098 pt、対応付き95% CI は [−0.199, +0.004] pt。平均 K は双方 2.14760。全体正答率が規則を上回り、かつ信頼区間の下限が正だったのは seed 42 のみ。seed 43 は区間がゼロを含み、seed 44 は規則が上回った。判定は各シードの丸め前の値を使った。

**この合成課題では、学習ルーターは入力内容に応じた計算配分を獲得し、その挙動の大部分を累積発火数で説明できる。** 全シードで難度に沿って学習ルーターの平均 K が増え、同予算の発火数規則はトークン単位の K を 88.69〜94.10% 再現した。3シード平均では学習ルーターが d=4 に約 0.109 回多く更新を割いた一方、d=2、3 では正答率が下がった。一般的な難度推定能力や、両手法の統計的同等性までは示していない。

## 正答率と差（pt）

差は学習ルーターから規則を引いた値。各シードで同じ test 8,192問、各難度2,048問。全体は4難度を等しく重み付けした。平均は固定した3シードの算術平均。

{table()}

## 予算と停止表の監査

全体の総更新数は各シードで差が厳密に0。難度別の更新数には制約を設けていない。表の「高側」は d=4 の問合せ2,048件のうち K を1増やす件数。「一致」は全49,152トークン中、学習ルーターと K が同じ割合。最頻表は元実験での参考値で、予算を合わせる前のもの。

| seed | 実行可能な表の組 | 採点した表 | val期待正答率 (%) | 問合せ K | 高側 | 学習の更新数 | 規則の更新数 | 同予算で一致 | 最頻表で一致 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
{chr(10).join(budget_rows)}

1. {r["hardware"]}、PyTorch {r["torch"]}、MPS、NumPy {r["numpy"]}。保存済みの分割を再生成し、入力ハッシュと分割間の重複ゼロを照合した。選択済みの凍結本体とゲートのハッシュ、しきい値、val 正答率と平均 K を確認した。再学習なし。test のルーター予測と全 K は保存値に完全一致。
2. 元の `count_groups` と同じ13種類の観測状態を使った。SET、命令（ここまでの発火数と当該命令の発火有無）、問合せ（総発火数）を区別した。状態値や置換 ID、未来の命令、正解は停止時に使わない。
3. 探索範囲は val のルーター最頻 K 表から最大2項目を変更する742表。各 K は1〜4。1問に高々1回現れる1項目だけが1異なり、val での学習ルーター総更新数を挟む全組を対象とした。候補の両端を val 全問で再実行し、総更新数に合わせた線形補間で期待正答数を最大化した。同点時は期待 K 一致数、次に列挙順で決めた。この範囲内での最適化であり、全停止表での大域最適性は未検証。
4. 全シードの表を [tables.json](tables.json) に固定してから test を評価した。選ばれた可変項目はいずれも総発火数4の問合せ。低側の表を適用し、学習ルーターの総更新数との差だけ該当トークンを固定乱数（seed + 3000）で非復元抽出して K を1増やした。test で必要なのは入力由来のグループと予算のスカラーだけ。正解や各問のルーター K で割当先を選んでいない。両手法とも凍結本体を再実行した。K はトークン当たりの論理更新数で、読出しとゲートの費用を除く。処理時間を測る指標ではない。

## 平均 K と差（回 / トークン）

{table(True)}

## 信頼区間

対応付き層別 bootstrap 10,000回（乱数 seed {r["bootstrap"]["seed"]}）。同じ問題での両手法の正誤差と更新数差を組にし、d=1 と d=3 はモード反転の2,048組を単位に復元抽出した。d=2 と d=4 は各2,048問を独立に層内で復元抽出した。同じ抽出を全シードで共有し、再標本ごとにシード平均を計算してから 2.5、97.5 パーセンタイルを取った。実装では同一の差ベクトルをまとめて多項分布から頻度を抽出した。

区間は固定した3シード、停止表と割当での問題標本の変動を表す。再学習や再割当の変動は含まない。再標本ごとに予算を再調整しないため、元の test 全体で K 差がゼロでもその区間は幅を持つ。全問で正誤差ゼロの層では区間もゼロに縮む。難度別の区間は多重比較補正なしの記述値。

## 再現

[元実験](../REPORT.md)の重みと予測配列を再生成してから、同じ作業コピーのリポジトリ直下で実行する。最後のコマンドだけで公開済みの集計から報告書と信頼区間の図を生成できる。

~~~sh
python -m phase23_content_depth.firing_control.experiment
python -m pytest -q phase23_content_depth/firing_control/test_firing_control.py
python -m phase23_content_depth.firing_control.report
~~~

[全結果](results.json)　[評価コード](experiment.py)　[自動テスト](test_firing_control.py)

各シードの `val-*.npz` に候補表・組・採点対象 ID と検証スコア、`paired-*.npz` に test の両予測・K・正解・難度を保存した。これらの配列は公開版に含めていない。
"""
(ROOT / "REPORT.md").write_text(text)

parts = [
    """<!doctype html><html lang="ja"><meta charset="utf-8"><title>学習ルーターと累積発火数規則の差</title>
<style>
body{margin:0;font:14px var(--font-sans,sans-serif);color:var(--foreground,#222)}
p{font-size:12px;color:var(--muted-foreground,#666);margin:4px 0 10px}
.row{display:grid;grid-template-columns:54px 1fr 174px;gap:10px;align-items:center;height:40px;font-variant-numeric:tabular-nums}
.plot{position:relative;height:100%;background:linear-gradient(90deg,transparent calc(60% - .6px),currentColor calc(60% - .6px),currentColor calc(60% + .6px),transparent calc(60% + .6px))}
.bar,.dot{position:absolute;top:50%;background:currentColor}
.bar{height:3px;transform:translateY(-50%)}.dot{height:10px;width:10px;border-radius:50%;transform:translate(-50%,-50%)}
.num{text-align:right;font:12px var(--font-mono,monospace)}
.tick{position:absolute;transform:translateX(-50%);font-size:11px}
@media(max-width:490px){.row{grid-template-columns:40px 1fr 96px;gap:5px}.num{font-size:11px}.num span{display:block}}
</style><body><b>全体正答率差（pt）と対応付き95%信頼区間</b>
<p>学習ルーター − 累積発火数規則　・　同一総更新数</p>"""
]
for row in rows:
    m = row["metrics"]["overall"]
    a, b = m["ci95_pt"]
    point = m["delta_pt"]
    color = (
        "var(--chart-2,#138a83)"
        if a > 0
        else "var(--chart-1,#b15132)"
        if b < 0
        else "var(--muted-foreground,#666)"
    )
    parts.append(f"""<div class="row"><b>{name(row)}</b><div class="plot">
    <div class="bar" style="left:{60 + 80 * a}%;width:{80 * (b - a)}%;color:{color}"></div>
    <div class="dot" style="left:{60 + 80 * point}%;color:{color}"></div></div>
    <div class="num">{point:+.3f} <span>{interval([a, b]).replace(", ", ",")}</span></div></div>""")
parts.append(
    '<div class="row" style="height:20px"><div></div><div style="position:relative;height:100%">'
)
for i in range(-3, 3):
    parts.append(f'<span class="tick" style="left:{60 + i * 20}%">{i / 4:g}</span>')
parts.append("</div></div></body></html>")
(ROOT / "comparison.html").write_text("".join(parts))
