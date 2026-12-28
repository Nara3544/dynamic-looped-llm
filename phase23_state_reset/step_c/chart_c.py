"""Self-contained interactive comparison drawn exclusively from results.json."""

import json
from pathlib import Path

out = Path(__file__).resolve().parent
r = json.loads((out / "results.json").read_text())
methods = ["fixed4", "step_b", "fixed", "variable"]


def select(metrics):
    return [
        [
            [
                values[m][d][k]
                for d, k in [
                    ("5" if name == "ood5" else "4", "accuracy_pct"),
                    ("all", "accuracy_pct"),
                    ("all", "mean_k"),
                ]
            ]
            for m in methods
        ]
        for name, values in metrics.items()
    ]


data = [select(r["summary"])] + [select(run["metrics"]) for run in r["runs"]]
html = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Step C　動的停止の比較</title>
<style>
:root{--ink:var(--foreground,#1d2a37);--faint:var(--muted-foreground,#6c7481);--rule:var(--border,#dae0e7);--a:var(--chart-1,#64748b);--b:var(--chart-4,#c07932);--c:var(--chart-2,#008574);--d:var(--chart-3,#586bd3)}
body{margin:0;color:var(--ink);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
header,section,.legend{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
header{justify-content:space-between}
select{font:inherit;color:inherit;border:1px solid var(--rule);background:var(--background,white);border-radius:6px;padding:4px}
.legend{margin:12px 0 6px;gap:15px}i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.group{display:grid;grid-template-columns:80px 1fr;align-items:center;border-top:1px solid var(--rule);padding:7px 0}
.row{display:grid;align-items:center;grid-template-columns:1fr 62px;text-align:right;height:18px;font-size:12px}
.track{height:9px;background:color-mix(in srgb,var(--ink) 5%,transparent);position:relative}
.bar{height:9px;border-radius:0 2px 2px 0}
.limit{position:absolute;top:-4px;height:17px;width:0;border-right:1px dashed var(--ink)}
footer{color:var(--faint);font-size:12px;line-height:1.55}strong{font-size:14px}
@media(max-width:450px){.group{grid-template-columns:66px 1fr}.legend{gap:10px}.row{grid-template-columns:1fr 52px}}
</style><body>
<header><strong>評価セット別の比較</strong><section>
<select id="metric" aria-label="指標"><option>難問正答率 (%)</option><option>全体正答率 (%)</option><option>全体の平均 K</option></select>
<select id="seed" aria-label="シード"><option>3シード平均</option><option>seed 42</option><option>seed 43</option><option>seed 44</option></select>
</section></header>
<div class="legend"></div><main></main><footer></footer>
<script>
const data=DATA_HERE;
const names=['固定 K=4','Step B','固定長','可変長'],sets=['通常','1短縮','2短縮','OOD d=5'];
const colors=['var(--a)','var(--b)','var(--c)','var(--d)'];
document.querySelector('.legend').innerHTML=names.map((n,i)=>'<span><i style="background:'+colors[i]+'"></i>'+n+'</span>').join('');
const metric=document.querySelector('#metric'),seed=document.querySelector('#seed');
function draw(){
  let m=metric.selectedIndex,s=seed.selectedIndex,cap=m==2?4:100,dec=m==2?3:2;
  document.querySelector('main').innerHTML=data[s].map((series,j)=>{
    let bars=series.map((values,i)=>{
      let point=values[m],val=s?point:point.mean;
      let title=names[i]+'　'+val.toFixed(dec)+(s?'':' ± '+point.sd.toFixed(dec));
      return '<div class="row" title="'+title+'" aria-label="'+title+'"><div class="track"><div class="bar" style="width:'+100*val/cap+'%;background:'+colors[i]+'"></div>'+(m==2?'<div class="limit" style="left:45%"></div>':'')+'</div>'+val.toFixed(dec)+'</div>'
    }).join('');
    return '<div class="group"><b>'+sets[j]+'</b><div>'+bars+'</div></div>'
  }).join('');
  document.querySelector('footer').textContent=['難問は通常・短縮で d=4、OOD で d=5。各棒の範囲は 0〜100%。','各セット8,192問。各棒の範囲は 0〜100%。','棒の範囲は 0〜4。破線は平均 K の上限 1.80。'][m]+(s?'':' 棒にカーソルを置くと標本 SD を表示。')
}
seed.onchange=metric.onchange=draw;draw()
</script></body></html>"""
(out / "comparison.html").write_text(html.replace("DATA_HERE", json.dumps(data)))
