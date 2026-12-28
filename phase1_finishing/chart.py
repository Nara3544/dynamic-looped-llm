import json
from pathlib import Path

p = Path(__file__).resolve().parent
data = json.loads((p/"results.json").read_text())
series = {}
for point in ['final','iso']:
    series[point] = []
    for s, label in zip(['general','modern_phil','classic_phil'],['一般','現代哲学','古典哲学']):
        ref=data['A'][point]['val']['2'][s]['ce']
        series[point].append([label,ref,*[data['B'][point]['val'][str(k)][s]['ce']-ref for k in range(1,5)]])
(p/'comparison.html').write_text("""<!doctype html><html lang="ja"><meta charset="utf-8">
<style>
body {font-size:13px;line-height:1.5;color:var(--foreground);font-family:var(--font-sans)}
header {display:flex;flex-wrap:wrap;align-items:center;gap:8px;justify-content:space-between}
button{font:inherit;color:inherit;background:transparent;border:1px solid var(--border);border-radius:var(--radius);padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:var(--secondary);font-weight:600}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:10px;margin-top:14px}
section{border-top:1px solid var(--border);padding-top:9px}svg{display:block;width:100%;height:180px;overflow:visible}
text{font:11px var(--font-mono);fill:currentColor}
small{font-size:12px;color:var(--muted-foreground)}
</style>
<header><b>固定 K=2 を基準にした分岐 B の CE 差</b><div>
<button onclick="draw('final')">追加 1 億トークン</button>
<button onclick="draw('iso')">同一 FLOPs</button></div></header>
<main></main><small>縦軸は CE の差（nats）。破線より下では分岐 B が優位。各点は検証ファイル全体の値。</small>
<script>
const series=DATA;
function draw(pt){
 document.querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',pt===['final','iso'][i]));
 let ds=series[pt],v=ds.flatMap(d=>d.slice(2)),hi=Math.max(...v,0),lo=Math.min(...v,0),y=x=>25+97*(hi-x)/(hi-lo);
 document.querySelector('main').innerHTML=ds.map(([name,ref,...vs])=>{
 const xy=vs.map((v,i)=>[24+i*50,y(v)]);
 return '<section><b>'+name+'</b>　<small>A の CE '+ref.toFixed(4)+'</small><svg viewBox="0 0 198 170" role="img" aria-label="'+name+' '+vs.join(', ')+'"><path d="M4 '+y(0)+'h190" stroke="currentColor" stroke-dasharray="3 3" opacity=".5"/><polyline fill="none" stroke="var(--chart-1)" stroke-width="2" points="'+xy.map(a=>a.join(',')).join(' ')+'"/>'+xy.map(([x,h],i)=>'<circle cx="'+x+'" cy="'+h+'" r="3.8" fill="var(--chart-1)"/><text text-anchor="middle" x="'+x+'" y="'+(h+(vs[i]<0?17:-10))+'">'+(vs[i]>0?'+':'')+vs[i].toFixed(4)+'</text><text text-anchor="middle" x="'+x+'" y="162">K='+ (i+1)+'</text>').join('')+'</svg></section>';
 }).join('');
}
draw('final');
</script></html>""".replace('DATA',json.dumps(series,ensure_ascii=False)))
