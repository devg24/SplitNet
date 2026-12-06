'use strict';
(() => {
 const el = id => document.getElementById(id);
 let evidence;
 const cellRow = values => {
  const tr = document.createElement('tr');
  for (const v of values) { const td=document.createElement('td'); td.textContent=v; tr.append(td); }
  return tr;
 };
 function updateVit() {
  const tokens=Number(el('vit-budget').value), epochs=Number(el('vit-epochs').value);
  const r=evidence.accuracy.find(x=>x.tokens===tokens);
  const p=evidence.privacy.find(x=>x.tokens===tokens && x.epochs===epochs);
  el('vit-accuracy').textContent=r.accuracy.toFixed(2)+'%';
  el('vit-accuracy-note').textContent=`${r.correct.toLocaleString()} / ${r.samples.toLocaleString()} correct · ${r.drop_pp.toFixed(2)} pp drop`;
  el('vit-bytes').textContent=r.tensor_bytes.toLocaleString()+' B';
  el('vit-bytes-note').textContent=`${(100*(1-r.tensor_bytes/75648)).toFixed(2)}% below 196 tokens · ${(r.tensor_bytes/3072).toFixed(3)}× raw RGB`;
  const reid=evidence.vit_reid.find(x=>x.tokens===tokens);
  el('vit-ssim').textContent=p.ssim.toFixed(4);
  el('vit-ssim-note').textContent=`512 TEST images · ${epochs}-epoch training budget`+(epochs===120?` · ${reid.rank1_pct.toFixed(1)}% re-identified`:'');
  el('vit-psnr').textContent=p.psnr_db.toFixed(2)+' dB';
  el('vit-psnr-note').textContent=`TRAIN mean: ${evidence.mean_control_psnr_db.toFixed(2)} dB`;
  const budget=tokens===49?'49 tokens misses the two-point accuracy target.':'This budget stays within the two-point accuracy target.';
  const checkpoint=p.selected_epoch?` The 120-epoch run keeps the checkpoint from epoch ${p.selected_epoch}.`:'';
  const hardware=tokens===49?' The 49-token decoder was trained later with the same recipe on an Apple M2 Pro.':'';
  el('vit-scope').textContent=`Accuracy uses all 10,000 TEST images; reconstruction and re-identification use 512 of them. ${budget}${checkpoint}${hardware} Bytes include the CLS token but not HTTP headers or lower-layer framing. Every token payload is larger than the raw CIFAR image.`;
  const table=el('vit-accuracy-table'); table.replaceChildren();
  for(const a of evidence.accuracy){const tr=cellRow([a.tokens,a.accuracy.toFixed(2)+'%',a.drop_pp.toFixed(2),a.tensor_bytes.toLocaleString(),(a.tensor_bytes/3072).toFixed(3)]);if(a.tokens===tokens)tr.className='selected';table.append(tr);}
 }
 function svgNode(tag,attrs,text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
 function updatePolicy(){
  const trace=el('policy-trace').value, metric=el('policy-metric').value;
  const rows=evidence.policy.filter(x=>x.trace===trace), time=metric==='time_miss_pct';
  el('policy-caption').textContent=`${trace==='lte_test'?'LTE':'STEP'} · T4 replay · pooled across three repeats · 100 ms deadline`;
  el('policy-table').replaceChildren();
  for(const r of rows){const tr=cellRow([r.label,r.images.toLocaleString(),r.accuracy.toFixed(2)+'%',r.miss_pct.toFixed(2)+'%',r.time_miss_pct.toFixed(2)+'%',r.mean_kb.toFixed(2),r.p50_ms.toFixed(1),r.escalation_pct.toFixed(1)+'%']); if(!r.policy.startsWith('fixed'))tr.className='selected';el('policy-table').append(tr);}
  const b=rows.find(x=>x.policy==='bandwidth-100ms'), e=rows.find(x=>x.policy.startsWith('escalate'));
  el('policy-interpretation').textContent=`On ${trace==='lte_test'?'LTE':'STEP'}, bandwidth selection scores ${b.accuracy.toFixed(2)}% accuracy with ${b[metric].toFixed(2)}% ${time?'time-weighted':'per-request'} deadline misses and ${b.mean_kb.toFixed(2)} mean kB. Escalation scores ${e.accuracy.toFixed(2)}%, with ${e[metric].toFixed(2)}% misses and ${e.mean_kb.toFixed(2)} mean kB. ${time?'This secondary metric was not preregistered.':''}`;
  el('policy-chart-title').textContent=`${trace==='lte_test'?'LTE':'STEP'} · ${time?'secondary time-weighted':'primary per-request'} misses`;
  const svg=el('policy-scatter');svg.replaceChildren();
  const x=v=>65+v/100*655, y=v=>320-(v-80)/9*265;
  for(const v of [0,20,40,60,80,100]){svg.append(svgNode('line',{x1:x(v),x2:x(v),y1:55,y2:320,stroke:'#e8edf0'}));svg.append(svgNode('text',{x:x(v),y:342,'text-anchor':'middle',fill:'#526572','font-size':13},v));}
  for(const v of [80,82,84,86,88]){svg.append(svgNode('line',{x1:65,x2:720,y1:y(v),y2:y(v),stroke:'#e8edf0'}));svg.append(svgNode('text',{x:54,y:y(v)+4,'text-anchor':'end',fill:'#526572','font-size':13},v));}
  svg.append(svgNode('text',{x:65,y:25,fill:'#142b3c','font-size':14},'Accuracy on processed images (%)'));
  svg.append(svgNode('text',{x:395,y:380,'text-anchor':'middle',fill:'#142b3c','font-size':14},`${time?'Time-weighted':'Per-request'} deadline misses (%)`));
  for(const r of rows){const color=r.policy.startsWith('fixed')?'#718096':r.policy.startsWith('escalate')?'#b06737':'#005e77';const circle=svgNode('circle',{cx:x(r[metric]),cy:y(r.accuracy),r:6,fill:color,tabindex:0});circle.append(svgNode('title',{},`${r.label}: ${r.accuracy}% accuracy, ${r[metric]}% misses, ${r.images} images, ${r.mean_kb} mean kB`));svg.append(circle);
   const dx=r[metric]>90?-8:8,dy=r.policy==='fixed-196'?20:r.policy==='fixed-147'?-12:r.policy.startsWith('escalate')?-14:r.policy==='fixed-98'?18:-10;
   svg.append(svgNode('text',{x:x(r[metric])+dx,y:y(r.accuracy)+dy,'text-anchor':dx<0?'end':'start',fill:'#142b3c','font-size':12},r.label));
  }
 }
 function renderRobustness(){
  const pool=p=>`Pool ${p.slice(-1)}`;
  for(const r of evidence.vgg_attack)el('vgg-attack-table').append(cellRow([pool(r.pool),r.clean_ssim_8.toFixed(3),r.clean_ssim_120.toFixed(3),r.noisy_ssim_120.toFixed(3),r.clean_psnr_120.toFixed(2),r.rank1_pct.toFixed(1)+'%']));
  const c=evidence.vgg_controls;
  el('vgg-attack-table').append(cellRow(['Global TRAIN mean','—',c.global_train_mean.ssim.toFixed(3),'—',c.global_train_mean.psnr_db.toFixed(2),'—']));
  el('vgg-attack-table').append(cellRow(['Class TRAIN mean','—',c.class_mean_vgg_predicted.ssim.toFixed(3),'—',c.class_mean_vgg_predicted.psnr_db.toFixed(2),'—']));
  el('vgg-attack-table').append(cellRow(['Uniform guess','—','—','—','—',evidence.reid_chance_pct.toFixed(1)+'%']));
  for(const r of evidence.noise_frontier)el('noise-frontier-table').append(cellRow([pool(r.pool),(r.at_largest_tested?'≥ ':'')+r.max_alpha.toFixed(1),r.worst_accuracy_pct.toFixed(2)+'%',r.clean_ssim_120.toFixed(3),r.noisy_ssim_120===null?'—':r.noisy_ssim_120.toFixed(3)]));
  for(const r of evidence.vit_reid){const p=evidence.privacy.find(x=>x.tokens===r.tokens&&x.epochs===120);el('vit-reid-table').append(cellRow([r.tokens,p.ssim.toFixed(3),p.psnr_db.toFixed(2),r.rank1_pct.toFixed(1)+'%']));}
 }
 function init(){updateVit();updatePolicy();renderRobustness();for(const r of evidence.static){el('static-table').append(cellRow([r.model.toUpperCase(),r.case==='local'?'Local':r.case,r.cpu_cloud_p50_ms,r.t4_cloud_p50_ms]));}}
 for(const id of ['vit-budget','vit-epochs'])el(id).addEventListener('change',()=>{if(evidence)updateVit();});
 for(const id of ['policy-trace','policy-metric'])el(id).addEventListener('change',()=>{if(evidence)updatePolicy();});
 fetch('extensions.json').then(r=>{if(!r.ok)throw Error('Extension evidence unavailable');return r.json();}).then(d=>{evidence=d;init();}).catch(()=>{el('extension-error').hidden=false;});
})();
