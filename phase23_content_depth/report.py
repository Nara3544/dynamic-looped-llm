"""Create the report and chart from the exact scored rows."""

import json
from pathlib import Path
from statistics import mean, stdev

P = Path(__file__).resolve().parent
info = json.loads((P / "results.json").read_text())
rows = info["runs"]
labels = {
    "router": "学習ルーター",
    "fixed4": "固定 K=4",
    "position": "SET 距離＝位置固定（全体優先）",
    "position_hard": "SET 距離＝位置固定（難度4優先）",
    "shuffle": "行シャッフル",
    "count": "参考・発火数規則",
}
lines = []
add = lines.append


def verdict(b):
    return "PASS" if b else "FAIL"


def table(headers, body):
    add("| " + " | ".join(headers) + " |")
    add("|:--|" + "--:|" * (len(headers) - 1))
    for row in body:
        add("| " + " | ".join(map(str, row)) + " |")
    add("")


def stats(a, n=3):
    return f"{mean(a):.{n}f} ± {stdev(a):.{n}f}"


add("# Content-depth　入力長と SET 距離を固定した動的停止\n")
add(
    f"**総合 {verdict(info['passed'])}**　{info['hardware']}、PyTorch {info['torch']}、MPS。全3シードで各基準を満たす場合のみ合格。各シードで共通の test 8,192問、各難度2,048問。\n"
)
add("## 判定\n")
add("差はすべて学習ルーターから対照を引いた正答率差（pt）。合否は丸め前に判定した。\n")
table(
    [
        "seed",
        "Step A",
        "K 単調増加",
        "平均 K",
        "固定4比・全体",
        "難度4 全体優先比",
        "難度4 難問優先比",
        "難度4 シャッフル比",
        "総合",
    ],
    [
        [
            r["seed"],
            verdict(r["criteria"]["step_a"]),
            verdict(r["criteria"]["monotone"]),
            f"{r['methods']['router']['overall']['k']:.4f}",
            f"{r['vs_fixed4']:+.3f}",
            *[f"{gain:+.3f}" for gain in r["hard_gain"].values()],
            verdict(r["passed"]),
        ]
        for r in rows
    ],
)
add(
    "Step A は難度1の K=1 が95%以上、難度4の K=4 が K=1 より20 pt 以上改善。Step B は平均 K が難度とともに厳密に増え、全体 K ≤ 2.2、全体で固定4比 −1 pt 以上、難度4で同予算の各対照比 +5 pt 以上。\n"
)
for key, label in [
    ("monotone", "単調増加"),
    ("budget", "全体予算"),
    ("accuracy", "固定4との精度差"),
    ("hard_margin", "難度4で全対照に5 pt 以上の差"),
]:
    add(f"- {label}　{sum(r['criteria'][key] for r in rows)}/3")
add("")
if not all(r["criteria"]["hard_margin"] for r in rows):
    add(
        "**位置だけで決める規則への一貫した優位性は確認できなかった。** 難度に応じて K を変えることと、同じ総更新数で位置固定を上回ることは別の検証項目である。\n"
    )
gain = [
    r["methods"]["router"]["overall"]["acc"]
    - r["methods"]["position"]["overall"]["acc"]
    for r in rows
]
add(
    "全体精度を優先した位置固定に対する全問での差は、seed 42、43、44 の順に "
    + "、".join(f"{g:+.3f} pt" for g in gain)
    + f"。シード平均は {mean(gain):+.3f} pt。難度4に限定すると全体優先比で +5 pt に達したのは {sum(r['hard_gain']['position'] >= 5 for r in rows)}/3、難度4優先比では {sum(r['hard_gain']['position_hard'] >= 5 for r in rows)}/3。\n"
)
add(
    "いずれのシードでも2,048組すべてでモード反転に伴い更新数が増えた。一方、累積発火数を使う簡単な規則が停止回数を94%以上再現した。命令の内容に反応する証拠は得たが、一般的な計算難度を推定したとまでは言えない。\n"
)
add("## Step A　強制 K ごとの正答率（%）\n")
a = []
for r in rows:
    for k, v in r["forced"].items():
        a.append([r["seed"], k, *[f"{p:.3f}" for p in v]])
for k in ("1", "2", "3", "4"):
    a.append(
        ["平均 ± SD", k, *[stats([r["forced"][k][j] for r in rows]) for j in range(4)]]
    )
table(["seed", "K", "d=1", "d=2", "d=3", "d=4"], a)
add("## Step B　正答率（%） / 平均 K\n")
add(
    "SD はシード間の標本標準偏差。固定4は精度の参照、発火数規則は挙動を解釈する参考値。どちらも同予算の判定外。\n"
)


def cells(m):
    return [m["overall"], *m["depth"]]


b = []
for name, label in labels.items():
    for r in rows:
        m = r["methods"][name]
        b.append(
            [label, r["seed"], *[f"{v['acc']:.3f} / {v['k']:.4f}" for v in cells(m)]]
        )
    b.append(
        [
            label,
            "平均",
            *[
                f"{mean(z['acc'] for z in v):.3f} / {mean(z['k'] for z in v):.4f}"
                for v in zip(*(cells(r["methods"][name]) for r in rows), strict=True)
            ],
        ]
    )
table(["手法", "seed", "全体", "d=1", "d=2", "d=3", "d=4"], b)
add("## モード反転と簡単な内容規則\n")
add(
    "各組で初期値と4命令は同一。SET のモードだけを反転し、難度1から3になったとき、1問の総更新数が増えたか比較した。発火数規則は val で学習ルーターの最頻 K を記録し、test で再実行した。SET、命令、問合せを区別し、命令ではその時点の累積発火数と当該命令の発火有無、問合せでは総発火数のみを使う。一致率は全トークンの K の一致率。\n"
)
table(
    [
        "seed",
        "組数",
        "増加",
        "同じ",
        "減少",
        "平均 K 差",
        "発火数規則との一致率",
        "分岐無視が誤る問題での精度",
    ],
    [
        [
            r["seed"],
            p["n"],
            p["increase"],
            p["same"],
            p["decrease"],
            f"{p['delta_k']:+.4f}",
            f"{r['count_agreement']:.3f}%",
            f"{r['methods']['router']['sensitive']['acc']:.3f}%",
        ]
        for r in rows
        for p in [r["mode_pairs"]]
    ],
)
add(
    f"条件を無視して全命令を実行する規則の全体正答率は {rows[0]['guard_ignored_acc']:.3f}%。この規則が誤るのは {rows[0]['methods']['router']['sensitive']['n']:,} 問。難度4では全命令が発火するため、この部分集合には難度4が含まれない。\n"
)
add("## データと解釈の範囲\n")
add(
    "入力は SET(mode, state)、4個の条件付き命令、問合せの6トークン。SET は先頭に1個、直後の操作数は必ず4。状態は8値、モードは2値。命令のモードが一致すると状態に応じて8値の置換表を引き、不一致ならそのまま。16種類すべての置換に固定点がないため、発火回数と実際に状態が変わった回数が一致する。この回数を d_eff とした。最小の理論計算量を測ったものではなく、発火数を数えれば深度が分かる。位置情報だけから深度を識別することはできない。\n"
)
add(
    "データ seed は 20261230。深度ごとに等数、train 65,536問、val と test 各8,192問。全81,920入力はトークン化後に一意。3組の分割間で完全一致は各0件（0.0%）。不発命令を取り除いた意味上の同一性までは排除していない。\n"
)
add("## 学習と選択\n")
add(
    "既存の state-reset の VariableLooped を読み込み、埋め込み語彙を33に変更した。幅64、4ヘッド、FFN 192、本体85,960パラメータ。各更新で K を1〜4から一様抽選し、回答 CE と各命令後の状態 CE の和で2,400更新。AdamW、バッチ128、初期 LR 0.003、最後の20%で0.0005。固定した最終本体を全手法で共有。\n"
)
add(
    "Step C と同じ共有ゲート（LayerNorm、64→32、GELU、32→1、2,241パラメータ）。現在の位置の現在の h だけに適用し、1回目必須、最大4回、停止後は状態を保持。明示的な位置、深度、正解、長さ、操作 ID は入力しない。本体は因果注意と RoPE を使うため、h に位置の手掛かりが残る可能性はある。\n"
)
add(
    "初回の STE が val で不安定だったため、全シードで次の候補を追加した。探索的な比較で、test による選択はしていない。訓練の信号は最終回答の CE と全位置一様の更新コスト。指定位置の停止や継続を正解にする規則は使っていない。\n"
)
add(
    "- gate は二値の前向き計算と sigmoid の代理勾配で900更新。3設定、5時点、9しきい値。"
)
add(
    "- policy は同じ問題で8通りの停止経路を標本化し、他の経路からの損失差で方策勾配を推定。1,800更新、2設定、6時点、7しきい値。"
)
add(
    "- marginal は各位置の K を単独で差し替えたときの回答 CE とコストの差から継続の価値を学習。1,200更新、2設定、4時点、7しきい値。"
)
add(
    "- search は24経路のうち回答 CE とコストの和が最小の経路の選択確率を高めた。1,500更新、5時点、9しきい値。\n"
)
add(
    "各 seed で val 320候補。K ≤ 2.18 を優先し、固定4からの全体低下が0.35 pt、難度4の低下が0.5 pt を超えた分の和を最小化。同点は K の小さい順、難度4と全体の精度の高い順。選択と重みのハッシュを selection.json に記録。\n"
)
table(
    ["seed", "重み", "しきい値", "val 全体 %", "val 難度4 %", "val K"],
    [
        [
            r["seed"],
            v["file"],
            v["tau"],
            f"{v['acc']:.3f}",
            f"{v['hard']:.3f}",
            f"{v['k']:.4f}",
        ]
        for r in info["selection"]
        for v in [r["best"]]
    ],
)
add("## 同予算対照\n")
add(
    "SET 相対距離と絶対位置は一対一なので、両者は同じ停止表で表せる。6位置の各 K=1〜4 の4,096配分を val の各難度32問で予選。総更新数6〜24ごとに全体優先と難度4優先の各上位8配分を各難度256問で再評価し、それぞれの上位3配分の和集合を val 全問で採点。予選があるため全問での大域最適性は保証しない。テストの予算に合わせ、候補2配分の混合と端数補正1行を許した中で val 正答数が最大の組合せを選び、入力に依存しない順列（seed+1000）で各問に割り当てた。シャッフルは学習ルーターの停止表を行単位で並べ替えた（seed+2000）。各停止表で凍結本体を再実行した。\n"
)
table(
    ["seed", "ルーター", "全体優先", "難度4優先", "シャッフル"],
    [
        [
            r["seed"],
            *[
                r["methods"][key]["overall"]["updates"]
                for key in ("router", "position", "position_hard", "shuffle")
            ],
        ]
        for r in rows
    ],
)
add(
    "一致させるのは test 全体の総更新数。難度別には一致させない。K は共有ブロックのトークン当たり論理更新数で、常時1回の読出しを除く。全位置を密に計算してマスクしているため実行時間の短縮を示さない。\n"
)
add("""## 再現

Apple MPS を使える環境で、別の作業コピーのリポジトリ直下から実行する。学習から評価までをやり直すと既存の集計を置き換える。重みと予測配列は公開版に含めていない。最後のコマンドだけで公開済みの集計から報告書と比較図を生成できる。

~~~sh
for stage in train fit policy marginal search controls select_gate evaluate; do
    python -m "phase23_content_depth.$stage" || exit 1
done
python -m pytest -q phase23_content_depth/test_content_depth.py
python -m phase23_content_depth.report
~~~

[全結果](results.json)　[入力監査](data.json)　[選択結果](selection.json)　[自動テスト](test_content_depth.py)　[総更新数を一致させた発火数規則との比較](firing_control/REPORT.md)""")
(P / "REPORT.md").write_text("\n".join(lines) + "\n")

html = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;color:var(--foreground,inherit);font:14px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
main{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(100%,295px),1fr))}
h3{font-size:14px;margin:0 0 5px}small{display:block;color:var(--muted-foreground,inherit);font-size:12px;margin-bottom:12px}
.row{display:grid;grid-template-columns:48px 1fr 52px;align-items:center;gap:8px;height:30px;font-size:12px}
.track{position:relative;height:11px;border-radius:3px;background:var(--secondary,#ddd)}
.bar{position:absolute;height:100%;border-radius:3px;background:var(--chart-2,#159488)}
.num{text-align:right;font-family:var(--font-mono,monospace)}
.line{height:23px;top:-6px;border-left:2px dashed var(--warning,#aa6622);position:absolute}
.axis{display:flex;justify-content:space-between;margin:3px 60px 0 56px;font-size:11px;color:var(--muted-foreground,inherit)}
footer{font-size:12px;color:var(--muted-foreground,inherit);margin-top:16px;border-top:1px solid var(--border,#888);padding-top:10px}
</style><main><section><h3>難度別の平均 K</h3><small>学習ルーター・3シード平均</small>"""
for j in range(4):
    v = mean(r["methods"]["router"]["depth"][j]["k"] for r in rows)
    html += f'<div class="row"><span>d = {j + 1}</span><div class="track"><i class="bar" style="width:{v / 4 * 100}%"></i></div><span class="num">{v:.3f}</span></div>'
html += '<div class="axis"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span></div></section><section><h3>難度4での正答率差（pt）</h3><small>学習ルーター − 難度4優先の位置固定</small>'
for name, v in [(str(r["seed"]), r["hard_gain"]["position_hard"]) for r in rows] + [
    ("平均", mean(r["hard_gain"]["position_hard"] for r in rows))
]:
    html += f'<div class="row"><span>{name}</span><div class="track"><i class="bar" style="background:var(--chart-1,#4781bc);left:{(min(0, v) + 2) * 12.5}%;width:{abs(v) * 12.5}%"></i><i class="line" style="left:25%;border-left:1px solid var(--foreground,#444)"></i><i class="line" style="left:87.5%"></i></div><span class="num">{v:+.2f}</span></div>'
html += '<div class="axis"><span>−2</span><span>0</span><span>+2</span><span>+4</span><span>+6</span></div></section></main><footer>破線は合格ラインの +5 pt。位置固定と SET 相対距離は同じ配分。予算はシードごとに全問の総更新数で一致。</footer></html>'
(P / "comparison.html").write_text(html)
