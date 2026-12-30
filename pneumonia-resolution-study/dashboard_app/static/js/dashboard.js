/* Small canvas charts and table filters; all values come from saved research CSV/JSON. */
(() => {
  const toggle = document.getElementById('menuToggle');
  if (toggle) toggle.addEventListener('click', () => document.getElementById('sidebar').classList.toggle('open'));
})();

const COLORS = ['#173b66', '#12a88b', '#8371d5', '#dc9c43'];
const pct = (n) => `${(Number(n) * 100).toFixed(1)}%`;
const modelLabel = (m) => m === 'custom_cnn' ? 'Custom CNN' : 'MobileNetV3-Small';
const titleCase = (s) => String(s || '').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());

function canvasSetup(id, minHeight = 300) {
  const canvas = document.getElementById(id); if (!canvas) return null;
  const rect = canvas.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(rect.width, 320) * dpr; canvas.height = minHeight * dpr;
  canvas.style.height = `${minHeight}px`;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  return {ctx, w: canvas.width / dpr, h: minHeight};
}
function chartBase(id, min = 0.4, max = 1, height = 300, yLabel = 'Balanced accuracy') {
  const c = canvasSetup(id, height); if (!c) return null;
  const {ctx, w, h} = c, p = {l: 52, r: 20, t: 22, b: 46};
  ctx.font = '11px Inter, Segoe UI, sans-serif'; ctx.fillStyle = '#7b8797'; ctx.strokeStyle = '#e9edf2';
  for (let i=0;i<=4;i++) { const val = min + (max-min)*i/4, y = h-p.b-(h-p.t-p.b)*i/4;
    ctx.beginPath(); ctx.moveTo(p.l,y); ctx.lineTo(w-p.r,y); ctx.stroke();
    ctx.fillText(`${Math.round(val*100)}%`, 7, y+4);
  }
  ctx.save(); ctx.translate(14,h/2); ctx.rotate(-Math.PI/2); ctx.textAlign='center'; ctx.fillText(yLabel,0,0); ctx.restore();
  return {...c,p,min,max,plotW:w-p.l-p.r,plotH:h-p.t-p.b};
}
function pointY(g, val) { return g.h-g.p.b-(val-g.min)/(g.max-g.min)*g.plotH; }
function drawCompareChart(id, models, summaries) {
  const g = chartBase(id, .5, .95, 295); if (!g) return;
  const groups = [...models].sort((a,b)=>a.model.localeCompare(b.model)||a.resolution-b.resolution);
  const band = g.plotW/groups.length;
  groups.forEach((m,i)=>{
    const s = summaries.find(x=>x.model===m.model&&x.resolution===m.resolution); if(!s)return;
    const cx=g.p.l+band*i+band/2, bw=Math.min(23,band*.26);
    [[m.balanced_accuracy,COLORS[0],-bw*.65],[s.mean_balanced_accuracy,COLORS[1],bw*.65]].forEach(([v,col,offset])=>{
      const y=pointY(g,v);g.ctx.fillStyle=col;g.ctx.beginPath();g.ctx.roundRect(cx+offset-bw/2,y,bw,g.h-g.p.b-y,5);g.ctx.fill();
    });
    g.ctx.fillStyle='#687487';g.ctx.textAlign='center';g.ctx.fillText(`${m.resolution}²`,cx,g.h-22);
    g.ctx.fillStyle='#9aa4b2';g.ctx.font='9px Inter, sans-serif';g.ctx.fillText(m.model==='custom_cnn'?'CNN':'MobileNet',cx,g.h-8);g.ctx.font='11px Inter, sans-serif';
  });
}
function drawModelChart(id, models) {
  const g=chartBase(id,.65,.95,330);if(!g)return;
  const arr=[...models].sort((a,b)=>a.model.localeCompare(b.model)||a.resolution-b.resolution), band=g.plotW/arr.length, bw=Math.min(54,band*.52);
  arr.forEach((m,i)=>{const x=g.p.l+band*i+band/2-bw/2,y=pointY(g,m.balanced_accuracy);g.ctx.fillStyle=m.model==='custom_cnn'?COLORS[0]:COLORS[1];g.ctx.beginPath();g.ctx.roundRect(x,y,bw,g.h-g.p.b-y,7);g.ctx.fill();g.ctx.fillStyle='#29384a';g.ctx.textAlign='center';g.ctx.font='600 12px Inter, sans-serif';g.ctx.fillText(pct(m.balanced_accuracy),x+bw/2,y-9);g.ctx.fillStyle='#6d7888';g.ctx.font='11px Inter, sans-serif';g.ctx.fillText(`${m.resolution} × ${m.resolution}`,x+bw/2,g.h-24);g.ctx.fillText(modelLabel(m.model),x+bw/2,g.h-8);});
}
function setupResolutionChart(){
  const model=document.getElementById('resolutionModel'), cond=document.getElementById('resolutionCondition');
  const draw=()=>{const models=window.RESEARCH_DATA.models,sums=window.RESEARCH_DATA.model_summaries;const g=chartBase('resolutionChart',.5,.95,330);if(!g)return;
    const selected=model.value==='all'?['custom_cnn','mobilenet']:[model.value], resolutions=[28,64,128], points=[];
    selected.forEach((m,mi)=>{const vals=resolutions.map(r=>{const clean=models.find(x=>x.model===m&&x.resolution===r);const sum=sums.find(x=>x.model===m&&x.resolution===r);return cond.value==='clean'?clean.balanced_accuracy:sum.mean_balanced_accuracy;});points.push({m,vals,color:m==='custom_cnn'?COLORS[0]:COLORS[1]});});
    points.forEach(series=>{g.ctx.strokeStyle=series.color;g.ctx.lineWidth=3;g.ctx.beginPath();series.vals.forEach((v,i)=>{const x=g.p.l+g.plotW*(i/(resolutions.length-1)),y=pointY(g,v);if(i===0)g.ctx.moveTo(x,y);else g.ctx.lineTo(x,y);g.ctx.fillStyle=series.color;g.ctx.beginPath();g.ctx.arc(x,y,5,0,Math.PI*2);g.ctx.fill();g.ctx.fillStyle='#344154';g.ctx.textAlign='center';g.ctx.fillText(pct(v),x,y-12);});g.ctx.stroke();});
    resolutions.forEach((r,i)=>{const x=g.p.l+g.plotW*(i/2);g.ctx.textAlign='center';g.ctx.fillStyle='#687487';g.ctx.fillText(`${r} × ${r}`,x,g.h-18);});};
  model.addEventListener('change',draw);cond.addEventListener('change',draw);draw();
}
function setupCorruptionPage(){
  const d=window.RESEARCH_DATA, m=document.getElementById('corruptionModel'), r=document.getElementById('corruptionResolution');
  const type=document.getElementById('typeFilter'), sev=document.getElementById('severityFilter'), tm=document.getElementById('tableModel');
  const draw=()=>{const g=chartBase('corruptionChart',.35,.95,330);if(!g)return;const filtered=d.corruptions.filter(x=>(m.value==='all'||x.model===m.value)&&(r.value==='all'||String(x.resolution)===r.value));const names=d.corruption_names;const legend=document.getElementById('corruptionLegend');legend.innerHTML='';
    names.forEach((name,idx)=>{const color=COLORS[idx%COLORS.length];const values=[1,2,3,4,5].map(s=>{const rows=filtered.filter(x=>x.corruption===name&&x.severity===s);return rows.length?rows.reduce((a,b)=>a+b.balanced_accuracy,0)/rows.length:null;});g.ctx.strokeStyle=color;g.ctx.lineWidth=2.5;g.ctx.beginPath();let started=false;values.forEach((v,i)=>{if(v===null)return;const x=g.p.l+g.plotW*i/4,y=pointY(g,v);if(!started){g.ctx.moveTo(x,y);started=true}else g.ctx.lineTo(x,y);g.ctx.fillStyle=color;g.ctx.beginPath();g.ctx.arc(x,y,4,0,Math.PI*2);g.ctx.fill();});g.ctx.stroke();legend.insertAdjacentHTML('beforeend',`<span><i class="legend-dot" style="background:${color}"></i>${titleCase(name)}</span>`);});
    [1,2,3,4,5].forEach((s,i)=>{g.ctx.fillStyle='#687487';g.ctx.textAlign='center';g.ctx.fillText(`Severity ${s}`,g.p.l+g.plotW*i/4,g.h-18);});};
  const renderTable=()=>{const rows=d.corruptions.filter(x=>(type.value==='all'||x.corruption===type.value)&&(sev.value==='all'||String(x.severity)===sev.value)&&(tm.value==='all'||x.model===tm.value));document.getElementById('corruptionRows').innerHTML=rows.slice(0,180).map(x=>`<tr><td>${modelLabel(x.model)}</td><td>${x.resolution} × ${x.resolution}</td><td>${titleCase(x.corruption)}</td><td>${x.severity}</td><td>${pct(x.accuracy)}</td><td><strong>${pct(x.balanced_accuracy)}</strong></td><td>${pct(x.recall_sensitivity_pneumonia)}</td><td>${pct(x.specificity_normal)}</td><td>${Number(x.roc_auc_pneumonia_probability).toFixed(4)}</td></tr>`).join('');document.getElementById('corruptionCount').textContent=`Showing ${Math.min(rows.length,180)} of ${rows.length} matching conditions`;};
  [m,r].forEach(x=>x.addEventListener('change',draw));[type,sev,tm].forEach(x=>x.addEventListener('change',renderTable));draw();renderTable();
}
function contrastLabel(name){return ({architecture_contrasts:'Architecture',resolution_contrasts:'Resolution',clean_vs_corrupted:'Clean vs corrupted',corruption_type_contrasts:'Corruption type',severity_contrasts:'Severity'})[name]||name;}
function setupContrastPage(){
  const d=window.RESEARCH_DATA, typ=document.getElementById('contrastType'), model=document.getElementById('contrastModel');
  const getMetricRows=()=>d.contrasts[typ.value].filter(x=>x.metric==='balanced_accuracy'&&(model.value==='all'||x.model===model.value));
  const condition=x=>{if(x.corruption==='clean')return `Clean · ${x.resolution||''}`;if(x.corruption)return `${titleCase(x.corruption)} S${x.severity} · ${x.resolution||''}`;if(x.corruption_a)return `${titleCase(x.corruption_a)} vs ${titleCase(x.corruption_b)} S${x.severity}`;if(x.resolution_a)return `${x.resolution_a} vs ${x.resolution_b} · ${titleCase(x.model)}`;return `Resolution ${x.resolution} · ${x.corruption} S${x.severity}`;};
  const draw=()=>{const rows=getMetricRows().slice(0,32), g=chartBase('contrastChart',-.25,.25,Math.max(330,rows.length*22+65),'Difference (percentage points)');if(!g)return;const mid=pointY(g,0);g.ctx.strokeStyle='#99a4b4';g.ctx.beginPath();g.ctx.moveTo(g.p.l,mid);g.ctx.lineTo(g.w-g.p.r,mid);g.ctx.stroke();const step=g.plotH/Math.max(rows.length,1);rows.forEach((x,i)=>{const y=g.p.t+step*(i+.5),lo=x.ci95_lower,hi=x.ci95_upper,v=x.difference_a_minus_b;g.ctx.strokeStyle='#75839a';g.ctx.lineWidth=1.5;g.ctx.beginPath();g.ctx.moveTo(g.p.l+(lo+.25)/.5*g.plotW,y);g.ctx.lineTo(g.p.l+(hi+.25)/.5*g.plotW,y);g.ctx.stroke();g.ctx.fillStyle=v>=0?COLORS[1]:COLORS[0];g.ctx.beginPath();g.ctx.arc(g.p.l+(v+.25)/.5*g.plotW,y,3.5,0,Math.PI*2);g.ctx.fill();});g.ctx.fillStyle='#738092';g.ctx.textAlign='center';g.ctx.fillText('← favors B',g.p.l+g.plotW*.18,g.h-10);g.ctx.fillText('favors A →',g.p.l+g.plotW*.82,g.h-10);};
  const render=()=>{const rows=getMetricRows();document.getElementById('contrastRows').innerHTML=rows.slice(0,24).map(x=>`<tr><td>${contrastLabel(typ.value)}</td><td>${condition(x)}</td><td>${pct(x.estimate_a)}</td><td>${pct(x.estimate_b)}</td><td class="${x.difference_a_minus_b>=0?'positive':'negative'}">${x.difference_a_minus_b>=0?'+':''}${(x.difference_a_minus_b*100).toFixed(2)} pp</td><td>[${(x.ci95_lower*100).toFixed(2)}, ${(x.ci95_upper*100).toFixed(2)}] pp</td></tr>`).join('');draw();};
  typ.addEventListener('change',render);model.addEventListener('change',render);render();
}
