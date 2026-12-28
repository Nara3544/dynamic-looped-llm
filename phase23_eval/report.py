import json
from pathlib import Path

folder = Path(__file__).resolve().parent


def load(key):
    return json.loads((folder / (key + ".json")).read_text())


def table(header, rows):
    return "\n".join(
        ["|" + "|".join(header) + "|", "|" + "|".join(["---"] * len(header)) + "|"]
        + ["|" + "|".join(map(str, row)) + "|" for row in rows]
    )


levels = list("23456")


def matrix(data, control=False):
    rows = []
    for name, model in (data if control else data["models"]).items():

        def scores(k, model=model):
            r = model["rows"][k]
            return r if control else r["accuracy"]

        for K in scores("2"):
            rows.append([name, K] + [f"{100 * scores(k)[K]:.2f}" for k in levels])
    return table(["モデル", "K", "k=2", "3", "4", "5 OOD", "6 OOD"], rows)


def generate():
    data = {
        key: load(key)
        for key in [
            "state",
            "chain",
            "prefix",
            "router",
            "control_chain",
            "control_state",
            "atomic",
            "router_chain",
        ]
    }
    parts = [
        """# Phase 2・3 統合実験
Apple M5 / MPS、PyTorch """
        + data["state"]["torch"]
        + """、seed 42。表は全77語彙の最終位置 Exact Match（%）。小文字 k は問題の手数、大文字 K は推論の反復数。k=2〜4 は検証、5・6 は学習に含めない。最終更新を評価し、各条件内で評価例を共有した。独立した複数 seed の再現性は未検証。

## Phase 2
同一初期値の2層 Transformer。Dense は1回、Fixed は学習時2回、Variable はバッチごとに1〜最大4回。最大値を最初の半分で1から4に増やした。各比較内で例の順序と更新数は共通。計算量は異なる。AdamW、勾配ノルム上限1。学習式絶対位置のため OOD は未学習位置への外挿を含む。"""
    ]
    for key, title, descr in [
        ("state", "state", "k=2,3,4 を一様抽出。学習件数 550 / 6,500 / 50,000。"),
        (
            "chain",
            "chain",
            "k=1 を500更新、次の900更新は k=1,2 を1対3、次の800更新は k=2,3 を均等、残りは k=2〜4 を均等に抽出。k=1 は生成した2万例、他は各6万例。",
        ),
        (
            "prefix",
            "state 追試・途中状態の補助損失",
            "元の入力を維持。各オペランド位置から途中状態を予測する損失を最終位置を含めて平均し、最終位置の損失を加算。検証側の接頭辞は補助教師から除外。k=1 は600例、他は state と同じ。400 / 900 / 1,500 / 3,200 更新の順に k=1、1:2 を1対3、2:3 を均等、2:3:4 を1対1対3で抽出。最後の1,200更新は学習率0.0004。",
        ),
    ]:
        d = data[key]
        a = d["config"]
        m = d["models"]["Dense"]
        assert (
            len(d["models"]) == 3
            and len({v["params"] for v in d["models"].values()}) == 1
        )
        parts += [
            "### " + title,
            descr
            + f" 幅{a['d']}、各{m['params']:,}パラメータ、{a['steps']:,}更新、バッチ{a['batch']}、初期学習率{a['lr']}。評価 n="
            + " / ".join(str(m["rows"][k]["n"]) for k in levels)
            + "。",
            matrix(d),
        ]
    r = data["router"]
    rows = r["history"]["4000"]
    parts += [
        "## Phase 3 × state",
        f"""DynamicLM B4、{r["params"]:,}パラメータ、幅64、4ヘッド、KV 2、FF 128。Budget 目標2、係数0.05。元の state 入力。400 / 600 / 800 / 2,200更新で k=1、1:2 を1対2、2:3 を均等、2:3:4 を1対1対2。バッチ96、AdamW 0.002、最後800更新は0.0005。最終位置の交差エントロピーと全位置の予算損失を合算。評価は閾値0.5、hard=True、sparse=False。回答直前の ? 位置で打ち切りまでの回数を測定。停止済みの表現は固定するが密に計算するので速度測定ではない。""",
        table(
            ["k", "n", "平均K", "EM %", "K=1", "2", "3", "4"],
            [
                [
                    k,
                    v["n"],
                    f"{v['loops']:.3f}",
                    f"{100 * v['accuracy']:.2f}",
                    *v["histogram"],
                ]
                for k, v in rows.items()
            ],
        ),
    ]
    for key, title in [
        (
            "atomic",
            "state 追試。加減算を mod 5 で同値な操作に統合し、条件加算を含む8種類の操作を1トークンずつ入力した。? は維持し、途中状態の補助損失も追加。その他の条件は元の動的 state と同じ。",
        ),
        (
            "router_chain",
            "chain。学習件数は Phase 2 の chain と同じ。k の抽出比率と更新数は動的 state と同じ。末尾の問い合わせ先ノード位置を集計した。",
        ),
    ]:
        rows = data[key]["history"]["4000"]
        parts += [
            "### " + key,
            title,
            table(
                ["k", "n", "平均K", "EM %", "K=1", "2", "3", "4"],
                [
                    [
                        k,
                        v["n"],
                        f"{v['loops']:.3f}",
                        f"{100 * v['accuracy']:.2f}",
                        *v["histogram"],
                    ]
                    for k, v in rows.items()
                ],
            ),
        ]
    parts += [
        "## 補足・依存関係を明示した別モデル",
        "Phase 2 の成績とは分けて扱う。直前ノードからのみ情報を受け取る2層の共有 MLP（幅48、各32,717パラメータ）。chain は辺から前駆ノードを指定し始点をマークして指定終点を読む。state は演算子と引数を1ノードにまとめる。各層で元の入力と前駆表現を結合。1反復で最大2辺しか伝わらない構造なので、反復の利点を組み込んだ対照実験。中間教師なし。AdamW 0.003、バッチ96、chain 400更新、state 1,800更新。k=1から4まで段階的に拡大。Variable は初めから K=1〜4。評価各1,024件（state k=2 のみ120件）。",
    ]
    for key in ["control_chain", "control_state"]:
        parts += ["### " + key, matrix(data[key], True)]
    parts += [
        (folder / "discussion.md").read_text(),
        """## 再現手順
プロジェクト直下で実行。MPS の非決定性により数値は変動し得る。JSON の精度は 0〜1。

```sh
.venv/bin/python -B phase2_reasoning/train_eval.py --task state --d 64 --steps 4000 --batch 128 --samples 50000 --lr .003 --curriculum --out phase23_eval/state
for experiment in chain router control prefix; do
  .venv/bin/python -B phase23_eval/$experiment.py
done
.venv/bin/python -B phase23_eval/router.py --atomic
.venv/bin/python -B phase23_eval/router.py --chain
.venv/bin/python -B phase23_eval/report.py
```""",
    ]
    (folder / "REPORT.md").write_text("\n\n".join(parts) + "\n")
    (folder / "results.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    generate()
