"""Small multiples of the forced K curves, on a common 0–100% scale."""

import html
import json

from state_reset import HERE

STYLE = """
body{margin:0;font:13px var(--font-sans,system-ui);color:var(--foreground,#263542);font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:1fr 1fr;gap:20px 24px}
section{min-width:0}
header{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:7px}
strong{font-size:14px}
span{font-size:12px;color:color-mix(in srgb, currentColor 78%, transparent)}
.plot{position:relative;height:125px;margin:30px 0 6px;background:linear-gradient(to bottom,var(--border,#e4e4e4) 1px,transparent 1px) 0 0/100% 50%;border-bottom:1px solid var(--border,#e4e4e4)}
svg{position:absolute;width:100%;height:125px;overflow:visible}
.point{position:absolute;transform:translate(-50%,50%);border-radius:50%;width:7px;height:7px;background:var(--c)}
label{font-size:12px;font-weight:550;position:absolute;transform:translate(-50%,-7px)}
footer{display:flex;justify-content:space-around}
p{font-size:12px;margin:16px 0 0;color:color-mix(in srgb, currentColor 78%, transparent);line-height:1.6}
@media(max-width:490px){main{grid-template-columns:1fr;gap:16px}}
"""


def plot(i, means, sds):
    color = ["#287365", "#0d769e", "#976233", "#795ab5"][i]
    coords = " ".join(f"{j * 25 + 12.5},{100 - m}" for j, m in enumerate(means))
    pieces = [
        f'<section style="--c:var(--chart-{i + 1},{color})">',
        f"<header><strong>d = {i + 1}</strong><span>K=4 − K=1　{means[3] - means[0]:+.2f} pt</span></header>",
        '<div class="plot"><svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">',
        f'<polyline fill="none" stroke="var(--c)" stroke-width="2.3" vector-effect="non-scaling-stroke" points="{coords}"/></svg>',
    ]
    for j, (m, s) in enumerate(zip(means, sds)):
        pos = f"left:{j * 25 + 12.5}%;bottom:{m}%"
        tooltip = html.escape(f"K={j + 1}　{m:.2f} ± {s:.2f}%")
        pieces.extend(
            [
                f'<div class="point" style="{pos}" title="{tooltip}"></div>',
                f'<label style="{pos}" title="{tooltip}">{m:.1f}</label>',
            ]
        )
    pieces.append(
        "</div><footer>"
        + "".join(f"<span>K={k}</span>" for k in range(1, 5))
        + "</footer></section>"
    )
    return "".join(pieces)


if __name__ == "__main__":
    data = json.loads((HERE / "results.json").read_text())
    s = data["runs"][data["active_run"]]["test"]
    charts = "".join(
        plot(i, m, sd)
        for i, (m, sd) in enumerate(zip(s["mean_pct"], s["sample_sd_pct"]))
    )
    (
        HERE / "curves.html"
    ).write_text(f"""<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>state-reset</title><style>{STYLE}</style><body><main>{charts}</main>
<p>テスト正答率（%）・各深度 2,048 問、3シード平均。横線は上から 100%、50%、0%。点にカーソルを合わせると平均と標本 SD を表示します。</p></body></html>""")
