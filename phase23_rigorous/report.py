"""Render the paired training and router experiments from results.json."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pct(row, signed=False):
    return (
        f"{row['mean'] * 100:+.2f} ± {row['sd'] * 100:.2f}"
        if signed
        else f"{row['mean'] * 100:.2f} ± {row['sd'] * 100:.2f}"
    )


def kval(row):
    return f"{row['mean']:.3f} ± {row['sd']:.3f}"


def table(lines, header, rows):
    lines.extend(
        ["", "|" + "|".join(header) + "|", "|:--|" + "--:|" * (len(header) - 1)]
    )
    lines.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
    lines.append("")


def render(result, verdict):
    scores = result["experiment1"]
    shuffle = result["experiment2"]
    main = shuffle["within_bag"]
    config = result["config"]
    lines = [
        "# Phase 2・3　条件付き状態追跡の公平比較と停止パターンの検証",
        "",
        verdict.strip(),
        "",
        "## 評価条件と重複検査",
        "",
        "初期値 0〜4 に対し、加算、減算、状態が 0 のときだけ加算する if0 を順に適用し、各操作後に 5 で剰余を取った。入力は初期値、k 個の操作、末尾の ? から成る。数字 5 種、操作 12 種、? の全 18 語から最終位置の最大ロジットで回答した。途中状態は損失のみに使った。",
        "",
        "操作と引数の組に固有の ID を割り当てた。例えば +1 は 5、−4 は 12。分割キーでは剰余が等しい加減算を同一視し、先頭 2 操作の意味上の 64 組から 16 組を評価専用にした。条件付きかどうかの 4 通りごとに 4 組を選び、各操作の周辺分布を保った。初期値によらず同じ組を保留した。ID は学習済みの長さで未見の組み合わせを問う。OOD はこれに長さの外挿が加わる。単純な無作為分割とは難度が異なる。",
        "",
        "学習候補 57,080 件（k=1〜4 の順に 60 / 540 / 6,480 / 50,000）。ID 28,260 件、OOD 32,768 件、シャッフル専用 7,930 件。4 集合の全 6 ペアで入力完全一致は 0 件。+1 と −4 のような同じ剰余の加減算をまとめても 0 件。train と ID の一致率は **0 / 28,260 = 0.0%**。",
        "",
        "接頭辞を「初期値と先頭 d 操作（? を除く）」とし、評価側の長さが d 以上の入力のうち、学習候補のどれかに同じ接頭辞がある比率を数えた。初期値単独も 100%。k=1 は全 60 例を基礎演算の学習に使う。d≧2 の補助教師から評価接頭辞が漏れることはない。",
    ]
    rows = []
    for name, counts in result["split"]["prefix_vs_train"].items():
        rows.append(
            [name]
            + [
                f"{100 * counts[str(i)]['hits'] / counts[str(i)]['n']:.1f}%"
                if str(i) in counts
                else "—"
                for i in range(1, 7)
            ]
        )
    table(lines, ["対 train"] + [f"d={i}" for i in range(1, 7)], rows)
    lines.extend(
        [
            "## 実験①　学習条件を揃えたモデル比較",
            "",
            f"Apple M5、PyTorch {config['torch']}、MPS。シード 42、43、44 でデータ分割は共通。各シードで共通部分の初期重みをコピーし、ミニバッチ列のハッシュ一致も確認した。全モデル 149,569 パラメータ、4 固有ブロック、幅 64、4 ヘッド、KV 2 ヘッド、RoPE、RMSNorm、GQA、SwiGLU、入出力の重み共有、入力再注入ゲートを使った。",
            "",
            "Dense は 4 ブロックを各 1 回、FixedLooped は中央 2 ブロックを 2 回通す。DynamicB4 は中央 2 ブロックを最大 4 回通す。学習時は継続確率で状態を混合し、全位置の平均期待 K に 0.05 × (平均期待 K − 2)² の罰則を加えた。評価時は p≧0.5 で継続する。強制 K は同じ学習済み重みの全位置を指定回数まで進めた。",
            "",
            "DynamicB4 の深さ埋め込み 256 とルーター 128 に相当する 384 パラメータを、固定側では中央 2 層の FFN 幅を各 128 から 129 に広げて配分した。パラメータ数と更新数を合わせた比較で、学習 FLOPs は異なる。3 モデルの差には深さ埋め込みなども含まれる。停止パターンだけの効果は実験②で調べた。",
            "",
            "AdamW、バッチ 96、4,000 更新、LR 0.002（3,201 更新目から 0.0005）、勾配ノルム上限 1。操作後と ? の位置の平均 CE に ? 単独の CE を加算。更新 1〜400、401〜1,000、1,001〜1,800、1,801〜4,000 の各区間で k を順に [1]、[1,2,2]、[2,3]、[2,3,4,4] から等確率で引いた。全て最終重みを使用した。",
            "",
            "数値は 3 シードの平均 ± 標本標準偏差（正答率は %）。手書き規則は加減算だけを実行する。branch-sensitive はその規則と真の答えが異なる入力で、複数回の発火が相殺された場合は除く。この集合で規則が 0% なのは定義による。",
        ]
    )
    for field, title in [("all", "全問題"), ("sensitive", "branch-sensitive")]:
        lines.extend(["", f"### {title}"])
        tab = []
        for k, row in scores.items():
            n = row["n" if field == "all" else "n_sensitive"]
            tab.append(
                [k + (" OOD" if int(k) > 4 else " ID"), f"{n:,}"]
                + [
                    pct(row["models"][name][field])
                    for name in ("Dense", "FixedLooped", "DynamicB4", "ignore_if0")
                ]
            )
        table(
            lines, ["k", "件数", "Dense", "FixedLooped", "DynamicB4", "if0 無視"], tab
        )
        table(
            lines,
            ["同一重み k", "強制 K=1", "K=2", "K=3", "K=4"],
            [
                [k] + [pct(row["models"][f"K{i}"][field]) for i in range(1, 5)]
                for k, row in scores.items()
            ],
        )
    lines.extend(["### DynamicB4 の停止深度"])
    table(
        lines,
        ["k", "平均 K（全位置）", "平均 K（?）"],
        [[k, kval(row["K"]), kval(row["Kq"])] for k, row in scores.items()],
    )
    lines.extend(
        [
            "## 実験②　同じ長さ・同じ計算予算のシャッフル",
            "",
            "全問 k=6、8 トークン、加算 1・減算 2・if0 3。引数まで同一の操作の組を 793 組使い、各組で 2 通りの操作順と全 5 初期値を交差させた。候補 800 組から、評価専用接頭辞を満たし実験①の k=6 と剰余同値の列が重ならない 2 順序を取れる組を採用した。発火回数で選別していない。全 1,586 順序で初期値により発火回数が変わる。",
            "",
            "主対照は各 10 問の中で全 8 位置の停止パターンを丸ごと無作為に置換した。追加対照は同じ操作順の 5 初期値内に限定した。停止した位置の状態は凍結し、後続の位置から参照できるようにした。正解や他の入力の隠れ状態は移していない。自分の停止パターンの再生と通常のハード停止のロジット一致も検査した。",
            "",
            "全ての受け手と割り当て元の組を評価した。各問で割り当て元の平均を取れば、固定点を許した一様ランダム置換の期待正答率を厳密に求められる。差は学習済み − シャッフルのポイント差。発火回数ごとの予算は変わり得る。全体で予算が一致する。",
        ]
    )
    tab = []
    for f, row in main["by_fire"].items():
        tab.append(
            [
                "全体" if f == "all" else f,
                f"{row['n']:,}",
                kval(row["K"]),
                kval(row["Kq"]),
                pct(row["learned"]),
                pct(row["shuffled"]),
                pct(row["delta"], True),
            ]
        )
    table(
        lines,
        ["発火", "件数", "全位置 K", "? の K", "学習済み %", "置換 %", "差 pt"],
        tab,
    )
    lines.extend(
        [
            f"この別集合で if0 無視は {100 * result['matched_simple']:.2f}%。発火 3 回は 26 問しかなく、発火別の差は記述統計として扱う。発火回数は計算難度の代理指標であり、発火そのものを独立に操作した実験ではない。",
            "",
            "シードごとの予算。全位置には初期値と ? も含む。置換は各位置・各周の生存数も保存する。密なマスク計算で検証したため、予算の単位は有効な位置の更新回数で、実際の高速化は測っていない。",
        ]
    )
    table(
        lines,
        [
            "シード",
            "全位置 合計",
            "置換後",
            "? 合計",
            "置換後",
            "学習済み %",
            "置換 %",
            "差 pt",
            "片側 p",
        ],
        [
            [
                seed,
                b["total"],
                b["shuffled_total"],
                b["question"],
                b["shuffled_question"],
            ]
            + [
                f"{100 * main['by_fire']['all'][m]['values'][i]:.2f}"
                for m in ("learned", "shuffled", "delta")
            ]
            + [f"{main['permutation']['by_seed'][i]['p_greater_equal']:.4f}"]
            for i, (seed, b) in enumerate(zip(config["seeds"], main["budget"]))
        ],
    )
    lines.extend(
        [
            "### 置換検定と追加対照",
            "",
            "9,999 回の無作為置換を全シードで共有し、全問・全シードの正解数を統計量とした。片側 p は（学習済み以上の回数 + 1）/ 10,000。区間はシードを固定し 793 組を単位として 10,000 回再抽出した対応付きブートストラップの 2.5・97.5 百分位。いずれも新たな学習シードに対する不確実性は含まない。",
        ]
    )
    tab = []
    for name, label in [("within_bag", "同一操作構成"), ("within_order", "同一操作順")]:
        analysis = shuffle[name]
        allrow = analysis["by_fire"]["all"]
        lo, hi = analysis["bag_bootstrap_delta_95"]
        tab.append(
            [
                label,
                pct(allrow["learned"]),
                pct(allrow["shuffled"]),
                pct(allrow["delta"], True),
                f"[{100 * lo:+.2f}, {100 * hi:+.2f}]",
                f"{analysis['permutation']['pooled']['p_greater_equal']:.4f}",
            ]
        )
    table(
        lines,
        ["範囲", "学習済み %", "置換 %", "差 pt", "差の 95% 区間 pt", "片側 p"],
        tab,
    )
    lines.extend(
        [
            "## 再現と監査",
            "",
            "プロジェクト直下から次を実行する。学習と評価は MPS、集計は CPU。保存済みの予測から再集計する場合は学習と評価の行を省く。今回の Dense 3 本は同じ train 関数を run_dense.py から別プロセスで実行した。MPS の再学習は数値が変動し得る。",
            "",
            "~~~sh",
            "cd phase23_rigorous",
            "../.venv/bin/python -B train.py && ../.venv/bin/python -B evaluate.py",
            "../.venv/bin/python -B aggregate.py",
            "../.venv/bin/python -B report.py",
            "../.venv/bin/python -B chart.py",
            "../.venv/bin/python -B -m pytest -q -p no:cacheprovider test_rigorous.py",
            "~~~",
            "",
            "results.json は正答率を 0〜1 で記録し、各 values の順は 42、43、44。各 .pt は最終重み、.npz は個別予測。k 別配列は先頭列が通常予測、動的モデルでは続いて強制 K=1〜4 の予測と各位置の K。schedules は組×問題×位置、grid は組×受け手×割り当て元の予測 ID。入力順は problems.py の split と matched から復元できる。判定文は今回の測定に対するものであり、再学習時は再確認を要する。",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "REPORT.md").write_text(
        render(
            json.loads((HERE / "results.json").read_text()),
            (HERE / "verdict.md").read_text(),
        )
    )
