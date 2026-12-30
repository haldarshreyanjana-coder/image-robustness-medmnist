/* Small canvas charts and table filters; all values come from saved research CSV/JSON. */
(() => {
  const toggle = document.getElementById('menuToggle');
  if (toggle) toggle.addEventListener('click', () => {
    const open = document.getElementById('sidebar').classList.toggle('open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  document.querySelectorAll('.figure-image').forEach(frame => {
    const image = frame.querySelector('img');
    if (!image) return;
    const ready = () => frame.removeAttribute('aria-busy');
    const failed = () => {
      frame.removeAttribute('aria-busy');
      image.remove();
      const message = document.createElement('p');
      message.className = 'figure-load-error'; message.setAttribute('role', 'status');
      message.textContent = 'This saved figure preview could not be loaded.';
      frame.append(message);
    };
    image.addEventListener('load', ready, {once: true});
    image.addEventListener('error', failed, {once: true});
    frame.setAttribute('aria-busy', 'true');
    if (image.complete) image.naturalWidth ? ready() : failed();
  });
})();

const COLORS = ['#dce1e1', '#00d2b4', '#a7b0b0', '#8f9b9a'];
const pct = (n) => `${(Number(n) * 100).toFixed(1)}%`;
const modelLabel = (m) => m === 'custom_cnn' ? 'Custom CNN' : 'MobileNetV3-Small';
const titleCase = (s) => String(s || '').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());

function attachChartControls(canvas) {
  if (canvas.dataset.interactive === 'true') return;
  const wrapper = canvas.closest('.chart-box');
  const tooltip = document.createElement('div');
  const button = document.createElement('button');
  const emptyState = document.createElement('p');
  tooltip.className = 'chart-tooltip'; tooltip.id = `${canvas.id}Tooltip`; tooltip.setAttribute('role', 'status'); tooltip.setAttribute('aria-live', 'polite'); tooltip.hidden = true;
  emptyState.className = 'chart-empty'; emptyState.setAttribute('role', 'status'); emptyState.textContent = 'No chart observations match this selection.'; emptyState.hidden = true;
  button.className = 'chart-fullscreen'; button.type = 'button'; button.textContent = '⛶ Full screen'; button.setAttribute('aria-label', `View ${canvas.getAttribute('aria-label') || 'chart'} full screen`);
  wrapper.append(button, tooltip, emptyState);
  canvas.tabIndex = 0; canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-describedby', tooltip.id);
  canvas.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight');
  canvas.dataset.interactive = 'true'; canvas._hitRegions = []; canvas._activeRegion = -1;

  const hide = () => { tooltip.hidden = true; };
  const show = (region, x, y) => {
    if (!region) { hide(); return; }
    tooltip.textContent = `${region.label}: ${region.value}${region.detail ? ` · ${region.detail}` : ''}`;
    tooltip.hidden = false;
    const maxX = Math.max(8, wrapper.clientWidth - Math.min(280, tooltip.offsetWidth) - 12);
    tooltip.style.left = `${Math.max(8, Math.min(x + 12, maxX))}px`;
    tooltip.style.top = `${Math.max(8, Math.min(y + 12, wrapper.clientHeight - tooltip.offsetHeight - 8))}px`;
  };
  canvas.addEventListener('pointermove', event => {
    const rect = canvas.getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top;
    const region = canvas._hitRegions.find(hit => x >= hit.left && x <= hit.right && y >= hit.top && y <= hit.bottom);
    show(region, x, y);
  });
  canvas.addEventListener('pointerleave', hide);
  canvas.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key) || !canvas._hitRegions.length) return;
    event.preventDefault();
    const next = (canvas._activeRegion + (event.key === 'ArrowRight' ? 1 : -1) + canvas._hitRegions.length) % canvas._hitRegions.length;
    canvas._activeRegion = next; show(canvas._hitRegions[next], 12, 12);
  });
  button.addEventListener('click', async () => {
    if (document.fullscreenElement === wrapper) await document.exitFullscreen();
    else if (wrapper.classList.contains('is-expanded')) wrapper.classList.remove('is-expanded');
    else if (wrapper.requestFullscreen) {
      try { await wrapper.requestFullscreen({navigationUI: 'hide'}); }
      catch (_) { wrapper.classList.add('is-expanded'); }
    } else wrapper.classList.add('is-expanded');
    button.setAttribute('aria-pressed', String(document.fullscreenElement === wrapper || wrapper.classList.contains('is-expanded')));
    requestAnimationFrame(() => canvas._redraw?.());
  });
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement !== wrapper) button.setAttribute('aria-pressed', 'false');
    requestAnimationFrame(() => canvas._redraw?.());
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && wrapper.classList.contains('is-expanded')) {
      wrapper.classList.remove('is-expanded'); button.setAttribute('aria-pressed', 'false');
      requestAnimationFrame(() => canvas._redraw?.());
    }
  });
  let resizeTimer;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => canvas._redraw?.(), 120);
  });
}

function setChartInteraction(canvas, regions, redraw) {
  canvas._hitRegions = regions;
  canvas._redraw = redraw;
  const emptyState = canvas.closest('.chart-box').querySelector('.chart-empty');
  emptyState.hidden = regions.length > 0;
}

function canvasSetup(id, minHeight = 300) {
  const canvas = document.getElementById(id); if (!canvas) return null;
  attachChartControls(canvas);
  const rect = canvas.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
  const wrapper = canvas.closest('.chart-box');
  const expanded = document.fullscreenElement === wrapper || wrapper.classList.contains('is-expanded');
  const chartHeight = expanded ? Math.max(minHeight, window.innerHeight - 120) : minHeight > 500 ? minHeight : window.innerWidth <= 430 ? Math.min(minHeight, 380) : window.innerWidth <= 850 ? Math.min(minHeight, 420) : minHeight;
  canvas.width = Math.max(rect.width, 320) * dpr; canvas.height = chartHeight * dpr;
  canvas.style.height = `${chartHeight}px`;
  const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
  return {ctx, w: canvas.width / dpr, h: chartHeight};
}
function chartBase(id, min = 0.4, max = 1, height = 300, yLabel = 'Balanced accuracy') {
  const c = canvasSetup(id, height); if (!c) return null;
  const {ctx, w, h} = c, p = {l: 66, r: 24, t: 36, b: 62};
  ctx.font = '13px Inter, Segoe UI, sans-serif'; ctx.fillStyle = '#b6bebe'; ctx.strokeStyle = '#303839';
  for (let i=0;i<=4;i++) { const val = min + (max-min)*i/4, y = h-p.b-(h-p.t-p.b)*i/4;
    ctx.beginPath(); ctx.moveTo(p.l,y); ctx.lineTo(w-p.r,y); ctx.stroke();
    ctx.fillText(`${Math.round(val*100)}%`, 7, y+4);
  }
  ctx.save(); ctx.translate(17,h/2); ctx.rotate(-Math.PI/2); ctx.textAlign='center'; ctx.fillText(yLabel,0,0); ctx.restore();
  return {...c,p,min,max,plotW:w-p.l-p.r,plotH:h-p.t-p.b};
}
function pointY(g, val) { return g.h-g.p.b-(val-g.min)/(g.max-g.min)*g.plotH; }
function drawCompareChart(id, models, summaries) {
  const g = chartBase(id, .5, .95, 420); if (!g) return;
  const groups = [...models].sort((a,b)=>a.model.localeCompare(b.model)||a.resolution-b.resolution);
  const band = g.plotW/groups.length;
  const hits = [];
  groups.forEach((m,i)=>{
    const s = summaries.find(x=>x.model===m.model&&x.resolution===m.resolution); if(!s)return;
    const cx=g.p.l+band*i+band/2, bw=Math.min(30,band*.3);
    [[m.balanced_accuracy,COLORS[0],-bw*.65,'Clean'],[s.mean_balanced_accuracy,COLORS[1],bw*.65,'Mean corrupted']].forEach(([v,col,offset,condition])=>{
      const x=cx+offset-bw/2,y=pointY(g,v);g.ctx.fillStyle=col;g.ctx.beginPath();g.ctx.roundRect(x,y,bw,g.h-g.p.b-y,5);g.ctx.fill();
      hits.push({left:x-6,right:x+bw+6,top:y-8,bottom:g.h-g.p.b,label:`${modelLabel(m.model)} · ${m.resolution} × ${m.resolution}`,value:pct(v),detail:condition});
    });
    g.ctx.fillStyle='#e0e5e5';g.ctx.textAlign='center';g.ctx.fillText(`${m.resolution}²`,cx,g.h-30);
    g.ctx.fillStyle='#aeb8b8';g.ctx.font='11px Inter, sans-serif';g.ctx.fillText(m.model==='custom_cnn'?'CNN':'MobileNet',cx,g.h-11);g.ctx.font='13px Inter, sans-serif';
  });
  const canvas=document.getElementById(id);setChartInteraction(canvas,hits,()=>drawCompareChart(id,models,summaries));
}
function drawModelChart(id, models) {
  const g=chartBase(id,.65,.95,460);if(!g)return;
  const arr=[...models].sort((a,b)=>a.model.localeCompare(b.model)||a.resolution-b.resolution), band=g.plotW/arr.length, bw=Math.min(66,band*.58);
  const hits=[];
  arr.forEach((m,i)=>{const x=g.p.l+band*i+band/2-bw/2,y=pointY(g,m.balanced_accuracy);g.ctx.fillStyle=m.model==='custom_cnn'?COLORS[0]:COLORS[1];g.ctx.beginPath();g.ctx.roundRect(x,y,bw,g.h-g.p.b-y,7);g.ctx.fill();g.ctx.fillStyle='#f1f4f4';g.ctx.textAlign='center';g.ctx.font='600 14px Inter, sans-serif';g.ctx.fillText(pct(m.balanced_accuracy),x+bw/2,y-11);g.ctx.fillStyle='#c0c8c8';g.ctx.font='13px Inter, sans-serif';g.ctx.fillText(`${m.resolution} × ${m.resolution}`,x+bw/2,g.h-34);g.ctx.fillText(modelLabel(m.model),x+bw/2,g.h-13);hits.push({left:x-8,right:x+bw+8,top:y-8,bottom:g.h-g.p.b,label:`${modelLabel(m.model)} · ${m.resolution} × ${m.resolution}`,value:pct(m.balanced_accuracy),detail:'Clean test balanced accuracy'});});
  const canvas=document.getElementById(id);setChartInteraction(canvas,hits,()=>drawModelChart(id,models));
}
function setupResolutionChart(){
  const model=document.getElementById('resolutionModel'), cond=document.getElementById('resolutionCondition');
  const draw=()=>{const models=window.RESEARCH_DATA.models,sums=window.RESEARCH_DATA.model_summaries;const g=chartBase('resolutionChart',.5,.95,460);if(!g)return;
    const selected=model.value==='all'?['custom_cnn','mobilenet']:[model.value], resolutions=[28,64,128], points=[];
    selected.forEach((m,mi)=>{const vals=resolutions.map(r=>{const clean=models.find(x=>x.model===m&&x.resolution===r);const sum=sums.find(x=>x.model===m&&x.resolution===r);return cond.value==='clean'?clean.balanced_accuracy:sum.mean_balanced_accuracy;});points.push({m,vals,color:m==='custom_cnn'?COLORS[0]:COLORS[1]});});
    const hits=[];
    points.forEach(series=>{g.ctx.strokeStyle=series.color;g.ctx.lineWidth=4;g.ctx.beginPath();series.vals.forEach((v,i)=>{const x=g.p.l+g.plotW*(i/(resolutions.length-1)),y=pointY(g,v);if(i===0)g.ctx.moveTo(x,y);else g.ctx.lineTo(x,y);});g.ctx.stroke();series.vals.forEach((v,i)=>{const x=g.p.l+g.plotW*(i/(resolutions.length-1)),y=pointY(g,v);g.ctx.fillStyle=series.color;g.ctx.beginPath();g.ctx.arc(x,y,7,0,Math.PI*2);g.ctx.fill();g.ctx.fillStyle='#e0e5e5';g.ctx.textAlign='center';g.ctx.font='600 13px Inter, sans-serif';g.ctx.fillText(pct(v),x,y-15);hits.push({left:x-13,right:x+13,top:y-13,bottom:y+13,label:`${modelLabel(series.m)} · ${resolutions[i]} × ${resolutions[i]}`,value:pct(v),detail:cond.value==='clean'?'Clean test balanced accuracy':'Mean corrupted balanced accuracy'});});});
    resolutions.forEach((r,i)=>{const x=g.p.l+g.plotW*(i/2);g.ctx.textAlign='center';g.ctx.fillStyle='#c4cccc';g.ctx.fillText(`${r} × ${r}`,x,g.h-24);});
    const canvas=document.getElementById('resolutionChart');setChartInteraction(canvas,hits,draw);};
  model.addEventListener('change',draw);cond.addEventListener('change',draw);draw();
}
function setupCorruptionPage(){
  const d=window.RESEARCH_DATA, m=document.getElementById('corruptionModel'), r=document.getElementById('corruptionResolution');
  const type=document.getElementById('typeFilter'), sev=document.getElementById('severityFilter'), tm=document.getElementById('tableModel');
  const draw=()=>{const g=chartBase('corruptionChart',.35,.95,460);if(!g)return;const filtered=d.corruptions.filter(x=>(m.value==='all'||x.model===m.value)&&(r.value==='all'||String(x.resolution)===r.value));const names=d.corruption_names;const legend=document.getElementById('corruptionLegend');legend.innerHTML='';const hits=[];
    names.forEach((name,idx)=>{const color=COLORS[idx%COLORS.length];const values=[1,2,3,4,5].map(s=>{const rows=filtered.filter(x=>x.corruption===name&&x.severity===s);return rows.length?rows.reduce((a,b)=>a+b.balanced_accuracy,0)/rows.length:null;});g.ctx.strokeStyle=color;g.ctx.lineWidth=4;g.ctx.beginPath();let started=false;values.forEach((v,i)=>{if(v===null)return;const x=g.p.l+g.plotW*i/4,y=pointY(g,v);if(!started){g.ctx.moveTo(x,y);started=true}else g.ctx.lineTo(x,y);});g.ctx.stroke();values.forEach((v,i)=>{if(v===null)return;const x=g.p.l+g.plotW*i/4,y=pointY(g,v);g.ctx.fillStyle=color;g.ctx.beginPath();g.ctx.arc(x,y,6,0,Math.PI*2);g.ctx.fill();hits.push({left:x-14,right:x+14,top:y-14,bottom:y+14,label:`${titleCase(name)} · severity ${i+1}`,value:pct(v),detail:m.value==='all'?'Mean across model families':`${modelLabel(m.value)} · ${r.value==='all'?'all resolutions':`${r.value} × ${r.value}`}`});});legend.insertAdjacentHTML('beforeend',`<span><i class="legend-dot" style="background:${color}"></i>${titleCase(name)}</span>`);});
    [1,2,3,4,5].forEach((s,i)=>{g.ctx.fillStyle='#b7c0c0';g.ctx.textAlign='center';g.ctx.fillText(`Severity ${s}`,g.p.l+g.plotW*i/4,g.h-18);});const canvas=document.getElementById('corruptionChart');setChartInteraction(canvas,hits,draw);};
  const renderTable=()=>{const rows=d.corruptions.filter(x=>(type.value==='all'||x.corruption===type.value)&&(sev.value==='all'||String(x.severity)===sev.value)&&(tm.value==='all'||x.model===tm.value));const visible=rows.slice(0,180).map(x=>`<tr><td>${modelLabel(x.model)}</td><td>${x.resolution} × ${x.resolution}</td><td>${titleCase(x.corruption)}</td><td>${x.severity}</td><td>${pct(x.accuracy)}</td><td><strong>${pct(x.balanced_accuracy)}</strong></td><td>${pct(x.recall_sensitivity_pneumonia)}</td><td>${pct(x.specificity_normal)}</td><td>${Number(x.roc_auc_pneumonia_probability).toFixed(4)}</td></tr>`);document.getElementById('corruptionRows').innerHTML=visible.join('')||'<tr><td colspan="9">No conditions match these filters.</td></tr>';document.getElementById('corruptionCount').textContent=`Showing ${Math.min(rows.length,180)} of ${rows.length} matching conditions`;};
  [m,r].forEach(x=>x.addEventListener('change',draw));[type,sev,tm].forEach(x=>x.addEventListener('change',renderTable));draw();renderTable();
}
function contrastLabel(name){return ({architecture_contrasts:'Architecture',resolution_contrasts:'Resolution',clean_vs_corrupted:'Clean vs corrupted',corruption_type_contrasts:'Corruption type',severity_contrasts:'Severity'})[name]||name;}
function setupContrastPage(){
  const d=window.RESEARCH_DATA, typ=document.getElementById('contrastType'), model=document.getElementById('contrastModel');
  const getMetricRows=()=>d.contrasts[typ.value].filter(x=>x.metric==='balanced_accuracy'&&(model.value==='all'||x.model===model.value));
  const condition=x=>{if(x.corruption==='clean')return `Clean · ${x.resolution||''}`;if(x.corruption)return `${titleCase(x.corruption)} S${x.severity} · ${x.resolution||''}`;if(x.corruption_a)return `${titleCase(x.corruption_a)} vs ${titleCase(x.corruption_b)} S${x.severity}`;if(x.resolution_a)return `${x.resolution_a} vs ${x.resolution_b} · ${titleCase(x.model)}`;return `Resolution ${x.resolution} · ${x.corruption} S${x.severity}`;};
  const draw=()=>{const rows=getMetricRows().slice(0,32), g=chartBase('contrastChart',-.25,.25,Math.max(420,rows.length*25+90),'Difference (percentage points)');if(!g)return;const mid=pointY(g,0);g.ctx.strokeStyle='#758080';g.ctx.beginPath();g.ctx.moveTo(g.p.l,mid);g.ctx.lineTo(g.w-g.p.r,mid);g.ctx.stroke();const step=g.plotH/Math.max(rows.length,1),hits=[];rows.forEach((x,i)=>{const y=g.p.t+step*(i+.5),lo=x.ci95_lower,hi=x.ci95_upper,v=x.difference_a_minus_b,left=g.p.l+(lo+.25)/.5*g.plotW,right=g.p.l+(hi+.25)/.5*g.plotW,point=g.p.l+(v+.25)/.5*g.plotW;g.ctx.strokeStyle='#9ca7a7';g.ctx.lineWidth=2.5;g.ctx.beginPath();g.ctx.moveTo(left,y);g.ctx.lineTo(right,y);g.ctx.stroke();g.ctx.fillStyle=v>=0?COLORS[1]:COLORS[0];g.ctx.beginPath();g.ctx.arc(point,y,5,0,Math.PI*2);g.ctx.fill();hits.push({left:Math.min(left,point)-10,right:Math.max(right,point)+10,top:y-step*.45,bottom:y+step*.45,label:condition(x),value:`${v>=0?'+':''}${(v*100).toFixed(2)} pp`,detail:`95% CI ${(lo*100).toFixed(2)} to ${(hi*100).toFixed(2)} pp`});});g.ctx.fillStyle='#c0c8c8';g.ctx.textAlign='center';g.ctx.fillText('← favors B',g.p.l+g.plotW*.18,g.h-18);g.ctx.fillText('favors A →',g.p.l+g.plotW*.82,g.h-18);const canvas=document.getElementById('contrastChart');setChartInteraction(canvas,hits,draw);};
  const render=()=>{const rows=getMetricRows(),visible=rows.slice(0,24).map(x=>`<tr><td>${contrastLabel(typ.value)}</td><td>${condition(x)}</td><td>${pct(x.estimate_a)}</td><td>${pct(x.estimate_b)}</td><td class="${x.difference_a_minus_b>=0?'positive':'negative'}">${x.difference_a_minus_b>=0?'+':''}${(x.difference_a_minus_b*100).toFixed(2)} pp</td><td>[${(x.ci95_lower*100).toFixed(2)}, ${(x.ci95_upper*100).toFixed(2)}] pp</td></tr>`);document.getElementById('contrastRows').innerHTML=visible.join('')||'<tr><td colspan="6">No balanced-accuracy contrasts match this selection.</td></tr>';draw();};
  typ.addEventListener('change',render);model.addEventListener('change',render);render();
}
