"""Build the human-readable report from the locked scores."""

import json
from pathlib import Path
from statistics import mean, stdev

out = Path(__file__).resolve().parent
r = json.loads((out / "results.json").read_text())
modes = {"fixed": "条件1 固定長", "variable": "条件2 可変長"}
sets = {"test": "通常", "short1": "1操作短縮", "short2": "2操作短縮", "ood5": "OOD d=5"}
methods = {"fixed4": "固定 K=4", "step_b": "Step B"}
for key, name in modes.items():
    methods[key] = name
    for suffix, title in [
        ("_position", "絶対位置固定"),
        ("_aligned", "末尾揃え固定"),
        ("_shuffle", "シャッフル"),
    ]:
        methods[key + suffix] = name + "予算・" + title

lines = []


def para(s):
    lines.extend([s, ""])


def table(header, rows):
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|:--|" + "--:|" * (len(header) - 1))
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def fmt(v, digits=3, delta=False):
    sign = "+" if delta else ""
    if isinstance(v, dict):
        return f"{v['mean']:{sign}.{digits}f} ± {v['sd']:.{digits}f}"
    return f"{v:{sign}.{digits}f}"


def score(row):
    return f"{fmt(row['accuracy_pct'])} ({fmt(row['delta_pt'], delta=True)})"


def verdict(ok):
    return "PASS" if ok else "FAIL"


def metrics():
    for run in r["runs"]:
        yield run["seed"], run["metrics"]
    yield "平均 ± SD", r["summary"]


para("# State-reset Step C　位置ヒントを使わない動的停止")
para(
    "Apple M5、MPS、PyTorch "
    + r["torch"]
    + "。3シードの凍結本体を使い、両条件で同じ設定候補を比較し、採用する更新時点としきい値は各条件・シード別に選んだ。判定は丸め前のシード別の値で行った。"
)
para(
    "[指標とシードを切り替える比較図](comparison.html)　[推論一式](step-c-inference.zip)"
)
para("## 主な結果")
summary = r["summary"]
for mode, label in modes.items():
    gates = r["gates"][mode]
    worst = min(
        run["metrics"][s][mode][key]["delta_pt"]
        for run in r["runs"]
        for s in ("test", "short1", "short2")
        for key in ("all", "4")
    )
    worst_ood = min(
        run["metrics"]["ood5"][mode]["all"]["delta_pt"] for run in r["runs"]
    )
    normal = summary["test"][mode]["all"]
    ood = summary["ood5"][mode]["all"]
    para(
        f"**{label}**　通常の平均 K は {fmt(normal['mean_k'], 4)}。通常・短縮の全体および d=4 で固定4比の下限は {worst:+.3f} pt、OOD の最低差は {worst_ood:+.3f} pt。OOD の平均 K は {fmt(ood['mean_k'], 4)}。通常 K 基準で {verdict(gates['passed'])}、各セット K 基準で {verdict(gates['strict_passed'])}。"
    )
short = summary["short2"]


def acc(method):
    return fmt(short[method]["4"]["accuracy_pct"])


para(
    f"2操作短縮の d=4 で Step B は {acc('step_b')}%、固定長ルーターは {acc('fixed')}%、同じ予算で末尾を揃えた位置固定は {acc('fixed_aligned')}%、行シャッフルは {acc('fixed_shuffle')}%。末尾揃えでも精度を維持できるため、この位置移動テストだけから動的停止の優位性までは結論できない。"
)
para("## 判定")
para(
    "平均 K の対象を通常 test 全体とした判定と、4セットそれぞれで上限を課す厳格判定を併記する。通常・短縮は全体と d=4 の両方で固定 K=4 比 −1.0 pt 以上、OOD は −2.0 pt 以上。K 上限は 1.80。3シードのうち1つでも未達なら条件全体を FAIL とする。"
)
rows = []
for mode, label in modes.items():
    for key, g in [(run["seed"], run["gates"][mode]) for run in r["runs"]] + [
        ("全3", r["gates"][mode])
    ]:
        rows.append(
            [
                label,
                key,
                *[
                    verdict(g[k])
                    for k in (
                        "test_budget",
                        "normal_and_shifts",
                        "ood",
                        "passed",
                        "all_sets_budget",
                        "strict_passed",
                    )
                ],
            ]
        )
table(
    [
        "訓練",
        "seed",
        "通常 K",
        "通常・短縮精度",
        "OOD 精度",
        "通常 K で総合",
        "各セット K",
        "厳格総合",
    ],
    rows,
)
para("### 計算量の内訳")
para(
    "全セット通算は、4セットの総更新数を総トークン数で割った補足値。1問当たりの長さが異なるため、各セット平均の単純平均とは異なる。"
)
rows = []
for mode, label in modes.items():
    pooled = []
    for run in r["runs"]:
        a = [run["metrics"][key][mode]["all"] for key in sets]
        pooled.append(
            sum(v["total_k"] for v in a)
            / sum(
                v["n"] * r["data"][key]["length"]
                for key, v in zip(sets, a, strict=True)
            )
        )
        rows.append(
            [label, run["seed"], *[fmt(v["mean_k"], 4) for v in a], fmt(pooled[-1], 4)]
        )
    rows.append(
        [
            label,
            "平均 ± SD",
            *[fmt(r["summary"][key][mode]["all"]["mean_k"], 4) for key in sets],
            fmt({"mean": mean(pooled), "sd": stdev(pooled)}, 4),
        ]
    )
table(["訓練", "seed", "通常", "1短縮", "2短縮", "OOD", "全セット通算"], rows)
para("## ルーターの成績")
para(
    "正答率 % と括弧内の固定 K=4 比 pt。平均 ± 標本 SD（ddof=1）はシード間で算出し、差は対応のある差を先に計算した。通常・短縮は各8,192問、各深度2,048問。OOD は全8,192問が d=5。"
)
for mode, label in modes.items():
    para("### " + label)
    rows = []
    for seed, s in metrics():
        for key, name in sets.items():
            a = s[key][mode]
            rows.append(
                [
                    seed,
                    name,
                    fmt(a["all"]["mean_k"], 4),
                    score(a["all"]),
                    score(a["4"]) if "4" in a else "—",
                ]
            )
    table(["seed", "評価", "平均 K", "全体 %（差 pt）", "d=4 %（差 pt）"], rows)
para("## 評価の範囲")
para(
    "K は共有ブロックで各トークンの状態を更新した回数。独立の読出しブロックは常に1回で、平均 K には含めない。今回の推論は全位置を密に計算してマスクする。RTX 4060 Ti の実測速度や実 FLOPs は未測定。"
)
para("## 学習と検証による選択")
para(
    "Step A の本体85,320パラメータをハッシュで照合して凍結した。入力は各位置、各反復の現在の h（64次元）だけ。LayerNorm → Linear(64,32) → GELU → Linear(32,1) の2,241パラメータを全反復・全位置で共有する。ゲートはトークン ID、位置番号、位置窓、長さ、深度、他位置の状態、正解を受け取らない。本体の因果的注意と RoPE が h に過去の情報を含め得るため、潜在的な位置情報の消失までは主張しない。"
)
para(
    "最初の更新は必須。その後、継続ロジットがしきい値以上の位置だけ最大4回まで更新する。一度止まった状態を保持し、後続位置からの参照は許す。訓練は前向きが二値、逆向きが sigmoid の STE。損失は末尾回答の CE + λ × バッチ全位置の平均 K のみ。停止教師、中間正解、位置別の重み付けはない。"
)
pools = json.loads((out / "val-variable-42.json").read_text())["recipe"]["pools"]
para(
    f"固定長は Step A の10トークン訓練集合のみ。可変長は長さ10・9・8のバッチを訓練予定全体で等回数用意し、順序をシャッフルした。選択された途中時点では回数に差があり得る。各訓練プールは {pools[0]:,} / {pools[1]:,} / {pools[2]:,} 問。短縮後に val または test と完全一致する訓練行だけを入力列の照合で除外した。短縮版のスコアやラベルを設定選択に使っていない。"
)
para(
    "全条件で AdamW、バッチ128、勾配ノルム上限1。学習率は初期値の10%へコサイン減衰。λ は最初の35%で指定値の20%から100%に線形増加、温度は1.5から0.5へ線形減衰した。全シード・両条件で次の3設定を試した。"
)
table(
    ["設定", "更新数", "初期 LR", "最終 λ"],
    [
        ["main", 900, 0.006, 0.025],
        ["slow", 600, 0.002, 0.008],
        ["budget", 600, 0.0035, 0.06],
    ],
)
para(
    "元の10トークン val 8,192問だけで選択した。各設定で300更新から150更新ごとに候補を保存。しきい値は0から負方向に 0.0625、0.125、0.25、0.375、0.5、0.75、1、1.5、2、3、5 の順に試し、K が1.77を超えたら終了。0で超えた場合は正方向で予算内まで探索した。K ≤ 1.77 を優先し、全体正答率（%）+ d=4 正答率（%）− 1.5 × K を最大化、同点は最終 CE、K の昇順。全6件を [locked.json](locked.json) に固定し、ハッシュを照合してから評価した。"
)
rows = []
for key, entry in r["selection"]["runs"].items():
    v = entry["choice"]
    rows.append(
        [
            f"[{key}](checkpoints/{key}.pt)",
            v["candidate"],
            v["threshold"],
            fmt(v["k"], 4),
            fmt(v["all"]),
            fmt(v["hard"]),
            f"[履歴](val-{key}.json)",
        ]
    )
table(["重み", "候補", "しきい値", "val K", "全体 %", "d=4 %", "探索"], rows)
para("## データと対照")
para(
    "通常 test は Step A と同一。短縮は初期値を保持し、先頭から1操作または2操作を削除した。最後の SET と以降の操作列は保たれ、全行で正解と深度を再計算して検査した。短縮後に同じ列となった評価行は元の行対応を保つため残した。OOD は元と同じ10トークンで、最後の SET を操作3に置き、その後に5操作を生成した。先行操作の SET 確率は0.25、生成 seed は20261229。"
)
table(
    ["評価", "長さ", "問数", "異なる入力"],
    [[sets[s], a["length"], a["n"], a["unique"]] for s, a in r["data"].items()],
)
para(
    "固定 K=4 と Step B は元の通常 test の保存済み予測と全件照合した。Step B は既存の重み・しきい値をそのまま使用。位置固定は Step B の val で得られた追加更新の順（7,6,7,8,8,8,6,7,6、その後は5,4,3,2,1,0,9に各3回）を固定し、存在しない列を除いた。追加の末尾揃え対照では番号を短縮分だけ左へずらした。端数は seed+1000 で入力と無関係に行抽選する。シャッフルは seed+2000 で停止表を行ごと置換した。いずれも各ルーター・各セットの総更新数を厳密に一致させ、本体を最初から再実行した。深度別の予算は一致を要求していない。"
)
for key, title in sets.items():
    para("### " + title + "　全対照")
    rows = []
    for method, desc in methods.items():
        for seed, s in metrics():
            a = s[key][method]
            rows.append(
                [
                    desc,
                    seed,
                    fmt(a["all"]["mean_k"], 4),
                    score(a["all"]),
                    score(a["4"]) if "4" in a else "—",
                ]
            )
    table(["手法", "seed", "平均 K", "全体 %（差 pt）", "d=4 %（差 pt）"], rows)
para("## 再現と RTX 4060 Ti 用の読込み")
para(
    "自動テストは "
    + (out / "pytest.log").read_text().strip().splitlines()[-1]
    + "。本体凍結、損失の一様性、他位置・未来入力・未来反復からの独立、停止の不可逆性、短縮の不変性、対照予算、選択履歴、保存結果、MPS での再推論を検査した。"
)
para(
    "このディレクトリで実行する。保存済みの重みで再評価する場合は evaluate_c.py 以降のみを使う。再学習は同名の候補と選択結果を更新する。"
)
para("""```sh
export PYTHONDONTWRITEBYTECODE=1
source ../../.venv/bin/activate
python fit.py
python fit.py --tag slow --lr .002 --cost .008 --steps 600
python fit.py --tag budget --lr .0035 --cost .06 --steps 600
python calibrate.py
python calibrate.py --seal
python evaluate_c.py
python -m pytest -q -p no:cacheprovider test_step_c.py > pytest.log
python report_c.py
python chart_c.py
python bundle.py
```""")
para(
    "推論一式の ZIP に凍結本体、ルーター、照合用データを収録した。CUDA 対応 PyTorch と NumPy のある環境で展開し、step_c から `python replay.py --device cuda` を実行すると、各セット先頭256問で MPS との差異件数を表示する。以下は密な参照実装。各 .npz の予測と停止表は最適化版の照合に使える。"
)
para("""```python
import numpy as np
import torch
from local_gate import CKPT, load, rollout
model, gate, tau = load(CKPT / "fixed-42.pt", "cuda")
with np.load("test-42.npz") as data, torch.inference_mode():
    x = torch.from_numpy(data["x"][:256]).to("cuda")
    logits, k = rollout(model, x, gate, tau)
```""")
para(
    "[全結果と深度別集計](results.json)　[テスト](test_step_c.py)　[ゲート](local_gate.py)　[学習](fit.py)　[選択](calibrate.py)　[評価](evaluate_c.py)"
)
(out / "REPORT.md").write_text("\n".join(lines) + "\n")
