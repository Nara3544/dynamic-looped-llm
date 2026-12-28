"""Generate the Japanese audit report from saved test counts."""

import json

from experiment import DEPTHS, EXTRAS, METHODS, OUT

labels = {
    "router": "学習ルーター",
    "fixed4": "固定 K=4",
    "position": "位置固定（端数調整）",
    "shuffle": "シャッフル",
    "set": "SET 位置規則",
    "position_low": "全問同一・切り下げ",
    "position_high": "全問同一・切り上げ",
    "set_uniform": "SET・全位置一律",
    "set_matched": "SET・同予算",
    "within_depth": "同じ d 内でシャッフル",
    "position_mix": "位置固定・難問優先抽選",
    "position_13": "全問同一・K=1.3",
}
r = json.loads((OUT / "results.json").read_text())
s = r["summary"]
runs = r["runs"]
delta = r["delta_pt"]
lines = []
add = lines.append


def flag(x):
    return "PASS" if x else "FAIL"


def pair(p, sign=False):
    return (
        f"{p['mean']:+.3f} ± {p['sd']:.3f}"
        if sign
        else f"{p['mean']:.3f} ± {p['sd']:.3f}"
    )


def table(head, rows):
    add("| " + " | ".join(head) + " |")
    add("|" + "|".join(["---"] + [":---:"] * (len(head) - 1)) + "|")
    for row in rows:
        add("| " + " | ".join(map(str, row)) + " |")
    add("")


def metrics_table(stats, avg):
    for key, title in [
        ("mean_k", "平均 K（全10位置）"),
        ("answer_k", "平均 K（回答位置 ?）"),
        ("accuracy_pct", "正答率（%）"),
    ]:
        add("### " + title + "\n")
        table(
            ["手法", "全体", "d=1", "d=2", "d=3", "d=4"],
            [
                [labels[name]]
                + [
                    pair(stats[name][d][key]) if avg else f"{stats[name][d][key]:.4f}"
                    for d in DEPTHS
                ]
                for name in METHODS
            ],
        )


k = s["router"]["all"]["mean_k"]["mean"]
add(f"""# state-reset Step B　動的停止と固定規則の比較

**{flag(r["passed"])}**　学習ルーターは平均 K={k:.4f}、全体 {s["router"]["all"]["accuracy_pct"]["mean"]:.3f}%、d=4 で {s["router"]["4"]["accuracy_pct"]["mean"]:.3f}%。固定 K=4 に比べ、更新するトークンの延べ数は {100 * (1 - k / 4):.2f}% 減った。MPS では密な演算結果をマスクしており、実行時間や FLOPs の削減率は測定していない。

## 合格判定

3シードすべてで丸め前の条件を満たす場合に PASS。差は学習ルーターから各対照を引いた値。平均 ± 標本 SD（pt）は対応差から計算した。

- 1　**{flag(r["gate"]["1"])}**　平均 K ≤ 2.00
- 2　**{flag(r["gate"]["2"])}**　固定 K=4 比で全体 {pair(delta["fixed4"]["all"], True)}、d=4 で {pair(delta["fixed4"]["4"], True)}。ともに下限 −1.0 pt
- 3　**{flag(r["gate"]["3"])}**　d=4 で位置固定比 {pair(delta["position"]["4"], True)}、シャッフル比 {pair(delta["shuffle"]["4"], True)}。ともに下限 +2.0 pt
- 参考　d=4 の SET 規則比 {pair(delta["set"]["4"], True)}、同予算 SET 比 {pair(delta["set_matched"]["4"], True)}

""")
table(
    [
        "seed",
        "平均 K",
        "固定4差・全体",
        "固定4差・d4",
        "位置差・d4",
        "シャッフル差・d4",
        "SET差・d4",
        "条件 1 / 2 / 3",
    ],
    [
        [
            a["seed"],
            f"{a['metrics']['router']['all']['mean_k']:.5f}",
            f"{a['delta_pt']['fixed4']['all']:+.3f}",
        ]
        + [f"{a['delta_pt'][n]['4']:+.3f}" for n in METHODS[1:]]
        + [" / ".join(map(flag, a["gate"].values()))]
        for a in runs
    ],
)
add(
    "## テスト結果　3シード平均 ± 標本 SD\n\n各シード同じ8,192問、各深度2,048問。K は共有ブロックの状態更新回数。独立した読み出しは常に1回。\n"
)
metrics_table(s, True)
add("## 追加対照と解釈\n")
table(
    ["対照", "全体 K", "全体 %", "d=4 %", "ルーターとの差・d4 (pt)"],
    [
        [
            labels[name],
            pair(s[name]["all"]["mean_k"]),
            pair(s[name]["all"]["accuracy_pct"]),
            pair(s[name]["4"]["accuracy_pct"]),
            pair(delta[name]["4"], True),
        ]
        for name in EXTRAS
    ],
)
add(f"""ルーターには明示的な SET 位置・深度・トークン ID を与えていない。学習対象には位置の事前知識があり、左端のパディングと隠れ状態から位置や SET を復元できる。最終 SET の位置と d は一対一のため、SET に頼らない深さ推定をこの実験からは主張できない。d を保ったシャッフルとの差は難問で {pair(delta["within_depth"]["4"], True)} pt。これは同じ最終 SET 位置の中で個別に計算を配る効果を見る補助対照である。全問同一の K=1.3 の成績も踏まえると、比較の意味は予算に依存する。

### 対照の定義と予算

- A　全位置4回。Step A の保存済みテスト予測と全問一致を要求した。
- B　全問に同じ整数10個を使うと平均 K は0.1刻みに限られる。端数が出るため、主比較では入力・正解・深度に無関係な行番号抽選（seed+1000）で隣り合う2つの固定表を配分し、総更新数を厳密に合わせた。各表は val 全体正答率、同点なら d=4 で選択。11更新は全位置、12〜14更新は操作6〜8への追加配分を探索。両側の全問同一表を別々にも評価した。追加の難問優先抽選は、検証 d=4 期待値を最大化する2予算を混ぜ、余りは1行で精算した。総予算の参照は比較のためだけに使用。
- C　10位置の停止パターンを行単位で無作為に置換（seed+2000、各シード1回）。凍結本体を初期状態から再実行。追加の同一深度内置換は d 別予算も保持する。
- D　最終 SET から d を求め、操作7は max(1,d−1)、操作6は d=4 のとき2、他は1。操作6・7での必要分を狙う簡潔な規則で、最小性の証明はない。追加の一律版は全位置を max(1,d−1) とし、同予算版は主規則の余りを先頭から順に配る。これらは全入力を見られるオラクル専用の対照。
""")
table(
    [
        "seed",
        "総更新（学習 / B / C / 同予算SET）",
        "下側表",
        "上側表",
        "上側の問数",
        "SETと全位置一致 %",
    ],
    [
        [
            a["seed"],
            " / ".join(
                str(a["metrics"][m]["all"]["total_k"])
                for m in ("router", "position", "shuffle", "set_matched")
            ),
            "".join(map(str, a["position_mix"]["low"])),
            "".join(map(str, a["position_mix"]["high"])),
            a["position_mix"]["n_high"],
            f"{a['agreement_with_set_pct']:.2f}",
        ]
        for a in runs
    ],
)
add("""## 学習・検証・再現

Apple M5、MPS。Step A の分割を再生成して全ハッシュ・重複監査を照合。各本体85,320パラメータを凍結し、各反復に独立したゲート3個（計5,115パラメータ）を学習。各ゲートは現在の反復の h を LayerNorm・線形・GELU で8次元に圧縮し、現在位置まで直近8位置を左ゼロ埋めして幅16の MLP に入力。停止状態はそのまま保持し、再開させない。未実行の反復や未来位置は判断に使わない。

検証で操作6・7への追加更新が有効と分かったため、訓練65,536問のその2位置で中間正解に対する凍結ヘッドの確率が0.999未満なら継続を教師ラベルとし、他は停止を教師とした。各段を順に二値交差エントロピーで450更新、バッチ256、AdamW、学習率0.008、最後20%は0.002。後段の訓練には前段の継続確率0.05以上の位置を使用。推論時の位置制限なし。

検証8,192問で33通りの継続しきい値を比較。全体・d=4 の固定4比低下がともに0.6 pt以内なら平均 K 最小を選択。各段で継続確率がしきい値以上なら次へ進む。全シードの設定を保存してからテストした。
""")
table(
    ["seed", "継続しきい値", "val K", "val 全体 %", "val d4 %"],
    [
        [a["seed"], " / ".join(map(str, a["val"]["tau"]))]
        + [f"{a['val']['selection'][v]:.4f}" for v in ("k", "overall", "hard")]
        for a in runs
    ],
)
for row in runs:
    add(f"## seed {row['seed']}　テスト\n")
    metrics_table(row["metrics"], False)
add(
    "## 再現コマンド\n\nstep_b ディレクトリで実行。保存済みゲートとしきい値を使う場合は先頭2行を省略する。再学習・再評価で同名成果物を更新する。\n"
)
add(
    "```sh\n"
    + "\n".join(
        "../../.venv/bin/python -B " + cmd
        for cmd in [
            "router.py > fit.log",
            "experiment.py val > val.log",
            "experiment.py test > test.log",
            "-m pytest -q -p no:cacheprovider test_step_b.py > pytest.log",
            "report.py",
        ]
    )
    + "\n```\n"
)
add(
    "自動テスト　"
    + (OUT / "pytest.log").read_text().strip().splitlines()[-1]
    + "。分割照合、本体凍結、未来入力・将来の反復からの独立性、予算、検証限定の設定選択、MPS の再推論を含む。\n"
)
add(
    "[全数値と選択履歴](results.json)　各 seed の test-*.npz に問題別の予測・正解・停止回数を収録。"
)
(OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


def chart():
    html = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{margin:0;font-family:var(--font-sans,sans-serif);font-size:13px;font-variant-numeric:tabular-nums}
    .row{display:grid;align-items:center;grid-template-columns:minmax(82px,1.2fr) 3fr 57px 53px;gap:8px;height:35px}
    .track{height:12px;background:var(--secondary,#e1e7ec);border-radius:3px;overflow:hidden}
    .bar{height:100%;background:var(--chart-2,#307b9b)}
    .strong .bar{background:var(--chart-1,#29835e)}
    .strong{font-weight:700}
    span{text-align:right}
    header{font-size:12px;border-bottom:1px solid var(--border,#ccc)}
    footer{margin-top:8px;font-size:12px;line-height:1.6}
    </style><body><header class="row"><div>3シード平均</div><div>d=4 正答率</div><span>正答率</span><span>全体 K</span></header>"""
    for key in METHODS:
        pct = s[key]["4"]["accuracy_pct"]["mean"]
        mean = s[key]["all"]["mean_k"]["mean"]
        name = labels[key].split("（")[0]
        html += f'<div class="row {"strong" if key == "router" else ""}"><div>{name}</div><div class="track"><div class="bar" style="width:{pct}%"></div></div><span>{pct:.2f}%</span><span>{mean:.3f}</span></div>'
    html += "<footer>位置固定は入力と独立に2つの表を配分。学習・位置固定・シャッフルの総更新数は各シードで一致。</footer></body></html>"
    (OUT / "comparison.html").write_text(html)


chart()
