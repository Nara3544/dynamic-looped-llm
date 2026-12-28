"""Render the complete measured results, without inferring significance from one seed."""

from pathlib import Path
import json

root = Path(__file__).resolve().parent
d = json.loads((root / "results.json").read_text())
domains = ("general", "modern_phil", "classic_phil")
labels = ("一般", "現代哲学", "古典哲学")
depths = ("1", "2", "3", "4")
lines = []
p = lines.append


def table(title, rows, legacy=False):
    p("## " + title + "\n")
    p("| 分岐 | 推論 K | 一般 | 現代哲学 | 古典哲学 |")
    p("|:--|--:|--:|--:|--:|")
    key = "legacy_" if legacy else ""
    for name, v in rows:
        for k in depths:
            stats = [v[k][s] for s in domains]
            p(
                "| "
                + name
                + " | "
                + k
                + " | "
                + " | ".join(
                    f"{r[key + 'ce']:.5f} / {r[key + 'ppl']:.3f}" for r in stats
                )
                + " |"
            )
    p("")


def delta(pt):
    a, b = [d[x][pt]["val"] for x in "AB"]
    p("B の CE から A の K=2 の CE を引いた差。負なら B が優位。\n")
    p("| 区分 | K=1 | K=2 | K=3 | K=4 | B の CE が毎回低下 |")
    p("|:--|--:|--:|--:|--:|:--|")
    for label, s in zip(labels, domains):
        diffs = [b[k][s]["ce"] - a["2"][s]["ce"] for k in depths]
        mono = all(x > y for x, y in zip(diffs, diffs[1:]))
        p(
            "| "
            + label
            + " | "
            + " | ".join(f"{x:+.5f}" for x in diffs)
            + " | "
            + ("はい" if mono else "いいえ")
            + " |"
        )
    p("")


p("# Phase 1 追加学習実験　固定深度と更新ごとの深度抽選\n")
p("**固定 K=2 の A が、同一トークン数でも同一推定 FLOPs でも 3 区分すべてで最良。** B は全区分で K=1→2→3 と改善した後、K=4 で悪化した。従来の先頭 8,192 トークンでも同じ順位だった。\n")
p("追加 1 億トークン後、B の K=1 は A の K=1 より CE が 0.223〜0.246 低く、浅い出口が改善した。A の K=2 と比べると PPL は 9.4〜12.4% 高い。B の K=3 も A の K=2 に CE で 0.0144〜0.0177 届かなかった。追加学習の推定 FLOPs は B が 15.7% 多く、学習時間も 15.3% 長かった。\n")
p("一般文のみの継続後、現代哲学の CE は分岐元の K=2 から A の K=2 で +0.1086、B の K=3 で +0.1262 悪化した。データ配合の因果効果を判定するには別の対照が必要。生成例は 3 条件とも同じ問いを反復した。\n")
p(
    "分岐元は Kaggle で学習した B2_plus-200M、6,104 更新。seed 42 の 1 試行。\n"
)
p(
    "主評価は検証ファイル全体の次トークン CE（nats） / PPL。低いほど良い。各 512 トークンで文脈をリセットし、末尾も評価して正解トークン数で加重平均した。\n"
)
p(
    "評価対象数は "
    + "、".join(
        f"{l} {d['A']['parent']['2'][s]['n']:,}" for l, s in zip(labels, domains)
    )
    + "。\n"
)
for pt, title in [
    ("final", "追加 100,000,000 トークン"),
    ("iso", "同一推定学習 FLOPs"),
]:
    table(title, [(b, d[b][pt]["val"]) for b in "AB"])
    delta(pt)
p("## 追加学習後の CE と分岐元の差\n")
p("| 比較 | 一般 | 現代哲学 | 古典哲学 |")
p("|:--|--:|--:|--:|")
for b,k,ref in (("A","2","2"),("B","1","1"),("B","3","2"),("B","4","4")):
    diffs=[d[b]["final"]["val"][k][s]["ce"]-d["A"]["parent"][ref][s]["ce"] for s in domains]
    p(f"| {b} K={k} − 200M K={ref} | "+" | ".join(f"{x:+.5f}" for x in diffs)+" |")
p("")
table("分岐元の全量評価", [("200M", d["A"]["parent"])])
p("## 効率と安定性\n")
p(
    "| 分岐 | 地点 | 更新 | 追加トークン | PFLOP | 学習秒 | tok/s | GPU時間 | ピーク GiB | NaN / skip |"
)
p("|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
for pt in ("iso", "final"):
    for b in "AB":
        x = d[b][pt]
        p(
            f"| {b} | {pt} | {x['step']} | {x['tokens']:,} | {x['flops'] / 1e15:.6f} | {x['train_seconds']:.2f} | {x['tps']:,.0f} | {x['gpu_hours']:.4f} | {x['peak_allocated_gib']:.3f} | {len(x['nan_steps'])} / {x['skip_rate']:.3%} |"
        )
p("")
a, b = d["A"]["final"], d["B"]["final"]
p(
    f"追加学習 FLOPs の B/A 比は {b['flops'] / a['flops']:.4f} 倍。B の更新回数は "
    + "、".join(f"K={k} が {b['k_counts'][k]} 回" for k in depths)
    + "。\n"
)
p(
    f"保存・評価込みの経過時間は A が {a['wall_seconds']:.2f} 秒、B が {b['wall_seconds']:.2f} 秒。表の学習時間は CUDA 同期込み、評価・保存・データ準備を除外。GPU 時間は学習秒×2÷3600。ピークは 2 GPU のうち大きい方の PyTorch allocated。\n"
)
p("## 生成例\n")
p("プロンプトは “What is truth?”。貪欲復号で最大 48 トークン、EOS で停止。\n")
for name, x, k in [("A", a, "2"), ("B", b, "1"), ("B", b, "4")]:
    p(f"**{name} K={k}**\n\n> " + x["val"][k]["sample"].replace("\n", "\n> ") + "\n")
p("## 保存と検証\n")
p("Kaggle T4×2 で実行。チェックポイントとコーパスはこのリポジトリに含めていない。\n")
p("新規 2 ランのディレクトリは `runs/B2_plus-300M-fixedK2` と `runs/B2_plus-300M-finishingK1to4`。各ディレクトリの `iso.pt` と `latest.pt` を [load_model.py](load_model.py) で読み込める。Kaggle 上の pytest は 4 件合格。全 3,052 更新の記録と集計の一致、ローカル回収時の JSON の SHA-256 一致を確認した。\n")
p("## 実験条件と制約\n")
p(
    "- 同一のモデル、AdamW のモーメント、GradScaler から分岐。元の学習率が減衰し終わっているため、両分岐で 62 更新ウォームアップ、ピーク 1e-4、コサイン減衰を採用した。"
)
p(
    "- A は固定 K=2。A と分岐元の K=3,4 は評価時だけ 0 行を追加した外挿。B は深度埋め込みと AdamW モーメントに 0 行を 2 行追加し、各更新 i（1 起算）で Random(42+i).randint(1,4) を抽選。全更新の列を Rank 0 と照合し、蓄積中も同じ K を使用した。"
)
p(
    "- T4×2 DDP、系列長 512、通常 32,768 トークン、最終更新のみ 24,832。分岐元は実際には 200,015,872 トークン、終了時は 300,015,872。"
)
p(
    "- FLOPs は Phase 1 と同じ行列積と因果 attention の推定値。系列長 t、実効層数 L=2+4K について、1 トークンあたり 6 × [L × (3,014,656 + 512t) + 8,388,608]。共通の事前学習分は除外。同一 FLOPs 地点ではトークン数・学習率の進行度が異なる。"
)
p(
    "- 新規 FineWeb-Edu sample-10BT の URL グループを旧 manifest から除外し、正規化文書と整列済み 512 トークン窓の重複を検査。任意の位置の部分一致や意味的な近似重複は未検査。"
)
p(
    "- 1 seed の探索的比較。推論時は文脈全体で固定の K を選択。入力依存の停止ゲートや全期間抽選との比較は含まない。\n"
)
p(
    "親チェックポイント SHA-256 は `"
    + d["data"]["parent_sha"]
    + "`。各データファイルのハッシュと全生成例は [results.json](results.json) に収録。\n"
)
for pt, title in [("final", "同一トークン"), ("iso", "同一 FLOPs")]:
    table(
        "従来評価範囲（各 8,192 トークン）　" + title,
        [("200M", d["A"]["parent"])] + [(b, d[b][pt]["val"]) for b in "AB"],
        True,
    )
(root / "REPORT.md").write_text("\n".join(lines))
