"""Render the local V8 report from verified measurements."""

import hashlib
import json
from pathlib import Path

from phase1_rezero.verdict import BUDGETS, DOMAINS, validate

root = Path(__file__).parent
data = (root / "results.json").read_bytes()
r = json.loads(data)
validate(r)
tr = r["training"]
out = []
line = out.append
domains = ("一般", "現代哲学", "古典哲学")


def table(columns):
    line("")
    line("|" + "|".join(columns) + "|")
    line("|:--|" + "--:|" * (len(columns) - 1))


def row(*items):
    line("|" + "|".join(map(str, items)) + "|")


def status(t):
    return "PASS" if t["passed"] else "FAIL"


def delta(d):
    return [f"{d[s]:+.6f}" for s in DOMAINS]


line("# Day 6–7　ReZero 単独の追加学習")
line("")
line(
    "分岐 A は固定 K=2 で学習。B と C は同じ順番で K=1〜4 を抽選し、C だけ第3、4周の更新にゼロ初期化した係数を掛けた。A の第3、4周は評価用に深度埋め込みをゼロで拡張した。"
)
line("")
line(
    "検証対象は一般 131,071、現代哲学 30,977、古典哲学 20,044 の合計 182,092 トークン。CE は nats で小さいほどよい。確信度ゲートは第1周の上位2ロジットの差を使い、学習データ末尾の 32,768 トークンで閾値を校正した。"
)
line("")
line(
    "③④の主判定には、末尾の短い窓にも比例配分し、各区分で C の停止深度別件数を対照と完全にそろえた値を使った。④は全3予算・全3区分で両対照より CE が低い場合に合格。旧版と同じ末尾処理の判定も併記する。判定には丸め前の値を使った。"
)
table(["地点", "① 固定2", "② 固定4", "③ 確信度", "④ 両対照", "総合"])
points = [("final", "追加 100M"), ("iso", "同一 FLOPs")]
for point, title in points:
    for mode, label in [("strict_verdict", "同予算"), ("verdict", "V7 方式")]:
        v = r[point][mode]
        row(
            title + " " + label,
            *(status(v["tests"][str(i)]) for i in range(1, 5)),
            status(v),
        )
line("")
line("## 学習の確認")
line("")
line(
    "B と C の全 3,052 更新で K、学習率、トークン数、推定 FLOPs が一致。初期状態では K=1〜4 の logit 最大誤差はすべて 0。学習後の集計で K 別件数の整数キーと JSON の文字列キーが一致せず停止したため、保存済みの両チェックポイントと全更新ログを照合し、集計を再実行した。重みの再学習は行っていない。"
)
table(
    [
        "C の地点",
        "更新",
        "追加トークン",
        "推定 FLOPs",
        "α₃",
        "α₄",
        "スキップ",
        "学習秒数",
    ]
)
for p, title in points:
    t = tr[p]
    row(
        title,
        t["step"],
        f"{t['tokens']:,}",
        t["flops"],
        *(f"{v:.9f}" for v in t["alpha"]),
        len(t["skips"]),
        f"{t['train_seconds']:.1f}",
    )
line("")
line(
    "同一 FLOPs 地点の A は 2,932 更新、96,075,776 トークン。B と C は 2,532 更新、82,968,576 トークン。追加 100M 地点の A と B・C は学習計算量が異なる。平均 K は周回数を表し、実測の推論速度は含まない。"
)
for point, title in points:
    o = r[point]
    line("")
    line("## " + title)
    line("")
    line("### 合否と CE 差")
    v = o["strict_verdict"]["tests"]
    table(["比較", *domains, "上限", "判定"])
    for k, label in zip("123", ["① C2 − A2", "② C4 − C3", "③ C 約1.98 − A2"]):
        t = v[k]
        row(label, *delta(t["delta"]), f"{t['limit']:+.3f}", status(t))
    for q in BUDGETS:
        for key, label in [("position", "位置固定"), ("shuffle", "シャッフル")]:
            d = v["4"]["budgets"][q]["delta"][key]
            row(
                "④ 確信度 " + q + " − " + label,
                *delta(d),
                "< 0",
                "PASS" if max(d.values()) < 0 else "FAIL",
            )
    line("")
    line("### 固定 K と確信度ゲートの比較")
    line("")
    line(
        "各欄は CE / PPL / 実測平均 K。A、B、C の比較では全分岐で V7 と同じ末尾処理を用いた。"
    )

    def scores(label, values):
        row(
            label,
            *(
                f"{a['ce']:.6f} / {a['ppl']:.3f} / {a['mean_k']:.5f}"
                for a in (values[s] for s in DOMAINS)
            ),
        )

    table(["分岐・設定", *domains])
    for k in [*"1234", *("margin_" + q for q in BUDGETS)]:
        for b in "ABC":
            scores(
                b
                + " "
                + ("K=" + k if k.isdigit() else k.replace("margin_", "確信度 ")),
                o[b]["rows"][k],
            )
    for mode, label in [
        ("strict", "全区分で停止深度別件数を一致"),
        ("rows", "V7 方式"),
    ]:
        line("")
        line("### C の対照実験（" + label + "）")
        table(["予算・手法", *domains])
        for q in BUDGETS:
            for k, name in [
                ("margin", "確信度"),
                ("position", "位置固定"),
                ("shuffle", "シャッフル"),
            ]:
                scores(q + " " + name, o["C"][mode][k + "_" + q])
    line("")
    line("### C の周回別更新量")
    line("")
    line(
        "各欄は周回前後の隠れ状態の差の L2 ノルム / 前後のコサイン類似度。トークン単位で計算し、区分ごとに平均した。"
    )
    table(["周回", *domains])
    for i in range(4):
        row(
            i + 1,
            *(
                f"{x['l2']:.7f} / {x['cosine']:.9f}"
                for x in (o["C"]["audit"]["movement"][s][i] for s in DOMAINS)
            ),
        )
line("")
line("## 検証記録")
line("")
line(
    "全分岐・全予算・両地点で、後半の入力変更による先頭 256 位置の停止判定・確信度スコア・logit の変化は 0。各測定の CE、PPL、深度別件数、校正閾値、モデルと入力の SHA-256 は results.json に収録。"
)
line("")
line("results.json SHA-256 `" + hashlib.sha256(data).hexdigest() + "`")
line("""
## 実行条件

[分岐 A・B](../phase1_finishing/REPORT.md) の元のチェックポイント、学習ログ、データと [凍結ゲート比較の集計](../phase1_lm_gate/results.json) を参照する。実行には T4 が2台必要で、重み、学習ログ、データは公開版に含めていない。元の実験に対応するハッシュを検査するため、別の学習結果はそのまま代用できない。以下は別の作業コピーのリポジトリ直下で実行する。

~~~sh
torchrun --standalone --nproc-per-node=2 -m phase1_rezero.train
torchrun --standalone --nproc-per-node=2 -m phase1_rezero.evaluate
python -c "from phase1_rezero.evaluate import combine; combine()"
~~~

公開済みの [集計](results.json) だけから判定を再計算し、この報告書を生成するには `python -m phase1_rezero.report` を実行する。""")
(root / "REPORT.md").write_text("\n".join(out) + "\n")
