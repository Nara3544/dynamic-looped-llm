"""Self-contained figure, using the same metrics as REPORT.md."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
html = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>操作数と正答率</title>
<style>
body{font-family:var(--font-sans,system-ui);font-size:13px;color:var(--foreground,#24272d);margin:0 auto;max-width:900px;font-variant-numeric:tabular-nums}
#legend{display:flex;flex-wrap:wrap;gap:5px 16px;font-size:12px;margin-bottom:12px}
#legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
#panels{display:grid;grid-template-columns:1fr 1fr;gap:18px}
h3{font-size:14px;font-weight:650;margin:0}
svg{display:block;width:100%;height:205px;overflow:visible;touch-action:pan-y}
svg text{font:11px var(--font-sans,system-ui);fill:currentColor}
small{color:var(--muted-foreground,#797d86);font-size:11px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:5px 0;text-align:right;border-bottom:1px solid var(--border,#dadde1)}
th:first-child,td:first-child{text-align:left}
button{font:inherit;color:inherit;cursor:pointer;border:1px solid var(--border,#ddd);background:transparent;border-radius:5px;min-width:30px;padding:3px 6px}
button[aria-pressed=true]{background:var(--secondary,#e6e8ed);font-weight:bold;border-color:currentColor}
#keys{display:flex;align-items:center;gap:4px;margin:6px 0}
@media(max-width:560px){#panels{grid-template-columns:1fr;gap:10px}#legend{gap:5px 10px}}
</style>
<div id="legend"></div>
<div id="panels"><section><h3>全問題　<small>正答率 %</small></h3><svg aria-label="全問題の正答率"></svg></section>
<section><h3>分岐が答えを変える問題　<small>正答率 %</small></h3><svg aria-label="分岐が答えを変える問題の正答率"></svg></section></div>
<div id="keys">操作数 k　</div>
<table><thead><tr><th id="level"></th><th>全問題 %</th><th>分岐で変化 %</th></tr></thead><tbody></tbody></table>
<small>3シード平均 ± 標本標準偏差。k=5,6 は学習より長い入力。強制 K は同じ DynamicB4 の重みを使用。</small>
<script>
const scores=__DATA__,names=["Dense","FixedLooped","DynamicB4","ignore_if0","K1","K2","K3","K4"],
labels=["Dense","FixedLooped","DynamicB4","if0 無視","強制 K=1","強制 K=2","強制 K=3","強制 K=4"],
colors=["var(--chart-2,#188979)","var(--chart-3,#d67c19)","var(--chart-1,#535ddd)","var(--muted-foreground,#888)"],
ks=[2,3,4,5,6],$=s=>document.querySelector(s);
let chosen=5;
$("#legend").innerHTML=colors.map((c,i)=>`<span><i style="background:${c}"></i>${labels[i]}</span>`).join("");
for(const k of ks){let b=document.createElement("button");b.textContent=k;b.onclick=()=>show(k);$("#keys").append(b)}
function chart(svg,metric){
 const w=svg.clientWidth,x=k=>33+(w-54)*(k-2)/4,y=p=>171-p*146;
 let s=`<rect x="${x(4.5)}" y="5" width="${w-x(4.5)-1}" height="172" fill="currentColor" opacity=".045"/><text x="${x(5.4)}" y="16" text-anchor="middle">OOD</text>`;
 for(let p of [0,.25,.5,.75,1])s+=`<path d="M30,${y(p)} H${w-4}" stroke="currentColor" opacity=".13"/><text x="23" y="${y(p)+4}" opacity=".7" text-anchor="end">${100*p}</text>`;
 s+=`<path d="M${x(chosen)},22 V175" stroke="currentColor" opacity=".3" stroke-dasharray="2 3"/>`;
 for(let k of ks)s+=`<text x="${x(k)}" y="193" text-anchor="middle" opacity="${k===chosen?1:.65}">k=${k}</text>`;
 for(let i of [3,0,1,2]){
 const yy=k=>y(scores[k].models[names[i]][metric].mean);
 s+=`<polyline fill="none" stroke="${colors[i]}" stroke-width="2.2" stroke-dasharray="${i===3?'4 3':'none'}" points="${ks.map(k=>x(k)+','+yy(k)).join(' ')}"/>`;
 for(let k of ks)s+=`<circle cx="${x(k)}" cy="${yy(k)}" r="${k===chosen?4.2:2.7}" fill="${colors[i]}"/>`;
 }
 svg.innerHTML=s;
 svg.onclick=e=>show(Math.max(2,Math.min(6,2+Math.round((e.clientX-svg.getBoundingClientRect().left-33)*4/(w-54)))));
}
function show(k){
 chosen=k;
 document.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",Number(b.textContent)===k));
 document.querySelectorAll("svg").forEach((s,i)=>chart(s,i?"sensitive":"all"));
 $("#level").textContent="k="+k+" · "+scores[k].split.toUpperCase();
 $("tbody").innerHTML=names.map((n,i)=>`<tr><td>${labels[i]}</td>`+["all","sensitive"].map(m=>{const a=scores[k].models[n][m];return `<td>${(100*a.mean).toFixed(2)} ± ${(100*a.sd).toFixed(2)}</td>`}).join("")+"</tr>").join("");
}
show(chosen);window.onresize=()=>show(chosen);
</script></html>"""
if __name__ == "__main__":
    scores = json.loads((HERE / "results.json").read_text())["experiment1"]
    (HERE / "comparison.html").write_text(html.replace("__DATA__", json.dumps(scores)))
