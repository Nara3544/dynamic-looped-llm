"""Assemble the audit, checkpoint references, gate results and Step B handoff."""

import json

import numpy as np

from evaluate import novel_suffix
from state_reset import HERE, SEEDS, audit, splits


def verdict(flag):
    return "PASS" if flag else "FAIL"


def matrix(s):
    rows = [
        "| d | K=1 | K=2 | K=3 | K=4 | K=4 − K=1 (pt) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    diff = s["k4_minus_k1_pt"]
    for i, (means, sds) in enumerate(zip(s["mean_pct"], s["sample_sd_pct"])):
        cells = [f"{m:.2f} ± {sd:.2f}" for m, sd in zip(means, sds)]
        cells.append(f"{diff['mean'][i]:+.2f} ± {diff['sample_sd'][i]:.2f}")
        rows.append(f"| {i + 1} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def details(run, name):
    test = run["test"]
    g = test["gate"]
    models = run["VariableLooped"]
    dense = run["Dense"]
    lines = [
        f"## {name}　{models[0]['steps']:,} 更新　{verdict(g['passed'])}",
        (
            f"- 条件1　**{verdict(g['condition1'])}**　d=1 の K=1 は {g['easy_k1_pct']:.3f}%（基準 ≥ 90%）、K=4 との差の絶対値は {abs(g['easy_delta_pt']):.3f} pt（基準 ≤ 2 pt）。\n"
            f"- 条件2　**{verdict(g['condition2'])}**　d=4 の K=4 − K=1 は {g['hard_delta_pt']:+.3f} pt（基準 ≥ +15 pt）。"
        ),
        "### テスト正答率（%）",
        matrix(test),
        (
            f"d=4 は K=3 で {test['mean_pct'][3][2]:.2f}% に達し、K=3 から 4 の改善は "
            f"{test['mean_pct'][3][3] - test['mean_pct'][3][2]:+.2f} pt。K=2 の d=4 にはシード差がある。"
            "Step B では同じ予算の対照との比較をシードごとに行い、最終 SET から深度が分かる規則の強さも確認する。"
        ),
        "### 検証正答率（%）",
        matrix(run["val"]),
        "### シード別テスト正答率（%）",
        "各セルの順序は K=1 / 2 / 3 / 4。Dense は単一パス、seed 42 の参考値。",
    ]
    rows = ["| seed | d=1 | d=2 | d=3 | d=4 | 条件1 / 2 |", "|---|---|---|---|---|---|"]
    for m in models + [dense]:
        t = m["test"]
        cells = [" / ".join(f"{v:.2f}" for v in row) for row in t["accuracy_pct"]]
        gate = t.get("gate")
        status = (
            " / ".join(verdict(gate[k]) for k in ["condition1", "condition2"])
            if gate
            else "—"
        )
        rows.append(
            f"| {m['seed'] if gate else 'Dense'} | "
            + " | ".join(cells)
            + f" | {status} |"
        )
    lines.append("\n".join(rows))
    n = models[0]["test"]["d4_unseen_suffix_n"]
    novel = np.array([m["test"]["d4_unseen_suffix_correct"] for m in models]) * 100 / n
    lines.append(
        f"訓練に同じ最終 SET 値とその後の操作列がない d=4 の {n} 問に限定した正答率は、K 順に "
        + " / ".join(
            f"{m:.2f} ± {sd:.2f}" for m, sd in zip(novel.mean(0), novel.std(0, ddof=1))
        )
        + "%（補足集計）。"
    )
    lines.append("### 保存した最終重み")
    lines.append(
        "\n".join(
            f"- [{m['checkpoint']}]({m['checkpoint']})　{m['params']:,} パラメータ、学習時の K=1〜4 の更新回数は {' / '.join(map(str, m['training_k_counts']))}。"
            for m in models + [dense]
        )
    )
    return "\n\n".join(lines)


def main():
    data = splits()
    info = audit(data)
    info["test_unseen_suffix_by_depth"] = np.bincount(
        data["test"][2][novel_suffix(data, "test")], minlength=5
    )[1:].tolist()
    runs = {
        name: json.loads((HERE / name / "metrics.json").read_text())
        for name in ["A", "A2"]
        if (HERE / name / "metrics.json").exists()
    }
    active = list(runs)[-1]
    ready = runs[active]["test"]["gate"]["passed"]
    tests = (HERE / "pytest.log").read_text().strip().splitlines()[-1]
    result = {
        "task": "state-reset",
        "seeds": SEEDS,
        "data": info,
        "pytest": tests,
        "platform": "Apple M5 / MPS",
        "units": "accuracy in %, changes in percentage points, sample SD (ddof=1)",
        "matrix_axes": {"rows_d": [1, 2, 3, 4], "columns_K": [1, 2, 3, 4]},
        "decision": "test mean across seeds, unrounded. d1 K1 >= 90 and abs(d1 K4-K1) <= 2, d4 K4-K1 >= 15",
        "training": {
            "optimizer": "AdamW",
            "lr": 0.003,
            "lr_after_80pct": 0.0005,
            "clip": 1.0,
            "loss": "answer CE + mean CE after each of 8 operations",
            "sampling": "uniform K per update, uniform training examples with replacement",
        },
        "runs": runs,
        "active_run": active,
        "step_b_ready": ready,
        "checkpoints": [m["checkpoint"] for m in runs[active]["VariableLooped"]],
    }
    (HERE / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    report = [
        "# state-reset　強制 K による Step A 判定",
        ("**Step B に進める。**" if ready else "**ゲート未達。Step B は保留。**")
        + (
            " 初回で両条件を満たしたため、再調整は行っていない。"
            if active == "A" and ready
            else ""
        ),
        "[強制 K の曲線](curves.html)",
        "各シードの最終重みを固定し、同じテスト問題に K=1〜4 を強制した。各深度 2,048 問。表は seed 42・43・44 の平均 ± 標本 SD。差の SD はシードごとの対応差から算出した。判定は丸め前の3シード平均に基づき、各シードの判定も併記する。",
    ]
    report.extend(details(run, name) for name, run in runs.items())
    report.append(f"""## 課題と分割

- 入力は初期値、8操作、末尾の `?` の計10トークン。初期値と状態は 0〜7。`SET_v` は値を含む1トークン。最後の SET を操作番号 8−d（1始まり）に置き、それ以前は各位置で確率 0.25 で追加 SET を入れる。d は最後の SET 後の更新数で、モデルには渡さない。
- A〜F は現在値を添字とする6通りの置換表。どの2操作も可換ではなく、各状態で6操作の出力はすべて異なる。後続の置換は単射なので、末尾の d 操作のどれを別の操作に変えても必ず答えが変わる。この d はプログラムの依存段数であり、推論に必要な層数の数学的下限を意味しない。
- データシード {info["data_seed"]}。訓練65,536問、検証8,192問、テスト8,192問。各集合は深度ごとに同数。トークン列全体の重複は集合内も全3組の集合間も0件（0.0%）。最終 SET からの部分列は共有を許す。テストでこの部分列が訓練にない件数は d 順に {" / ".join(map(str, info["test_unseen_suffix_by_depth"]))}。
- `pytest` は {tests}。全問のラベルを末尾から独立に照合し、前半のランダム置換に対する不変性、後半の操作変更への感度、未来トークンの遮断、境界値でのゲート判定も検査した。

## 学習条件

Apple M5、PyTorch {runs[active]["Dense"]["torch"]}、MPS。幅64、4ヘッド、RoPE、因果的自己注意、GELU、FFN幅192。共有ブロックを K 回通し、独立の読み出しブロックを1回通した後の `?` で8クラス分類する。各反復の入力は前状態と初期埋め込みの等重み平均に学習可能な深度埋め込みを加えたもの。K はバッチごとに1〜4から一様抽出。各操作後の状態を共有ブロックの最終反復から予測する補助損失を使用した。中間正解は入力に含めない。

バッチ128、訓練集合から一様復元抽出。最終回答の交差エントロピーと8操作の平均交差エントロピーを加算。AdamW、学習率0.003、最後の20%は0.0005、勾配ノルム上限1。検証による重み選択なし。Dense は深度埋め込みの256パラメータを最初の FFN の幅2増加に振り替え、seed 42 と同じ訓練行を同じ順で使った。パラメータ数を一致させた比較で、計算量は異なる。

## Step B への受け渡し

下記のコードで本体を凍結し、各反復後の全位置の状態を取得できる。検証・テストの各予測は同じ行順の `.npz` に保存した。入力列のハッシュ、重みのハッシュ、正解件数、学習履歴とファイル名は [results.json](results.json) に収録した。

```python
from state_reset import HERE, restore, splits
import torch
model = restore(HERE / "{active}/VariableLooped-42.pt", "mps").requires_grad_(False)
x, y, d = splits()["val"]
h = base = model.embed(torch.from_numpy(x[:128]).to("mps"))
for i in range(4):
    h = model.step(base, h, i)
    logits = model.head(model.readout(h))[:, -1]
```

最後の SET 位置から d が正確に分かるため、位置固定・SET 位置規則・シャッフルを同一反復予算で比較する必要がある。ここで確認したのは強制 K の効果のみ。ルーターの優位性や実測速度は未検証。

## 再現

`phase23_state_reset/` で実行。学習済み重みから再評価する場合は学習行を省く。学習を再実行すると同名の重みを上書きする。

```sh
../.venv/bin/python -B train.py > train.log
../.venv/bin/python -B evaluate.py > evaluate.log
../.venv/bin/python -B -m pytest -q -p no:cacheprovider test_state_reset.py > pytest.log
../.venv/bin/python -B report.py
../.venv/bin/python -B chart.py
```""")
    (HERE / "REPORT.md").write_text("\n\n".join(report) + "\n")


if __name__ == "__main__":
    main()
