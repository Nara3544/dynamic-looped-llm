"""Produce the comparison tables from the verified Kaggle JSON."""

import json
from pathlib import Path

P = Path(__file__).parent
r = json.loads((P / "results.json").read_text())
rows = r["rows"]
dom = ("general", "modern_phil", "classic_phil")
labels = {
    "ouro": "Ouro 型",
    "margin": "確信度",
    "position": "位置固定",
    "shuffle": "シャッフル",
}


def title(k):
    return (
        labels[k.split("_")[0]] + " " + k.split("_")[1].replace("1.96","1.98")
        if "_" in k
        else k[0] + " 固定 K=" + k[1]
    )


lines = [
    "## 3区分の全量評価",
    "",
    "各欄は CE（nats） / PPL / 実測平均 K。動的手法名の数字は512トークン窓の平均 K を小数第2位に丸めた値。",
    "",
    "|手法|一般|現代哲学|古典哲学|",
    "|:--|--:|--:|--:|",
]
keys = ["A2", "B1", "B2", "B3", "B4"] + [
    f"{p}_{q}" for q in r["budgets"] for p in labels
]
for k in keys:
    vals = [rows[k][s] for s in dom]
    lines.append(
        "|"
        + title(k)
        + "|"
        + "|".join(f"{a['ce']:.5f} / {a['ppl']:.3f} / {a['mean_k']:.4f}" for a in vals)
        + "|"
    )
lines += [
    "",
    "## 判定内訳",
    "",
    "各欄は分岐 A K=2、位置固定、シャッフルの順に、それぞれの CE をゲートの CE から引いた差。負の値でゲート優位。判定には丸め前の値を使用。",
    "",
    "|手法|一般|現代哲学|古典哲学|全条件|",
    "|:--|--:|--:|--:|:--|",
]
for k in keys:
    if k not in r["verdict"]:
        continue
    v = r["verdict"][k]
    diffs = []
    for s in dom:
        a = v["domains"][s]
        diffs.append(
            " / ".join(
                f"{t:+.5f}" for t in (a["delta_A"], *a["delta_controls"].values())
            )
        )
    lines.append(
        "|"
        + title(k)
        + "|"
        + "|".join(diffs)
        + "|"
        + ("合格" if v["passed"] else "未達")
        + "|"
    )
(P / "tables.md").write_text("\n".join(lines) + "\n")
