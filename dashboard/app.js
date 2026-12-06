'use strict';
const $ = id => document.getElementById(id);
const colors = {pool1:'#1f77b4',pool2:'#ff7f0e',pool3:'#2ca02c',pool4:'#d62728',pool5:'#9467bd'};
let data;
const labelPool = p => `Pool ${p.slice(-1)}`;
function current(){return data.cases.find(r=>r.pool===$('pool').value&&r.precision===$('precision').value&&r.alpha===Number($('alpha').value));}
function update(){
 const r=current(), timing=data.network.cases[$('profile').value][`${r.pool}_${r.precision}`], raw=data.network.cases[$('profile').value].raw_uint8;
 $('accuracy').textContent=r.accuracy.toFixed(2)+'%';
 $('accuracy-note').textContent=`${r.correct.toLocaleString()} / ${r.samples.toLocaleString()} correct · ${r.drop_pp.toFixed(2)} pp drop`;
 $('ssim').textContent=r.ssim.toFixed(4);$('ssim-note').textContent=`PSNR ${r.psnr_db.toFixed(2)} dB · 8-epoch ${r.decoder==='clean'?'clean':'noise-aware'} decoder`;
 $('bytes').textContent=r.tensor_bytes.toLocaleString()+' B';
 const reduction=100*(1-r.tensor_bytes/3072);
 $('bytes-note').textContent=reduction>=0?`${reduction.toFixed(1)}% smaller than raw RGB tensor`:`${(r.tensor_bytes/3072).toFixed(2)}× the raw RGB tensor`;
 $('latency').textContent=timing.end_to_end_ms.p50.toFixed(2)+' ms';
 $('latency-note').textContent=`p95 ${timing.end_to_end_ms.p95.toFixed(2)} ms · raw p50 ${raw.end_to_end_ms.p50.toFixed(2)} ms`;
 $('timing-scope').textContent=r.alpha>0?'This timing is for the clean (α = 0) request on a laptop CPU. Noisy requests were never timed.':'This timing comes from the laptop CPU HTTP benchmark; accuracy and reconstruction come from the separate final TEST run.';
 $('interpretation-title').textContent=`${labelPool(r.pool)} / ${r.precision.toUpperCase()} / α ${r.alpha.toFixed(2)}`;
 $('interpretation').textContent=`Accuracy is ${r.accuracy.toFixed(2)}%, above the 90.39% threshold. The attacker scores ${(r.ssim-data.control.ssim).toFixed(4)} SSIM above the average-TRAIN-image baseline. A clean request body is ${r.clean_request_body_bytes.toLocaleString()} bytes, including metadata. ${r.pool==='pool5'?'This split runs nearly all feature extraction on the edge.':'This activation is larger than the raw uint8 image.'}`;
 drawScatter(r);renderTable();
}
function svgElement(tag,attrs,text){const el=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);if(text!==undefined)el.textContent=text;return el;}
function drawScatter(selected){
 const svg=$('scatter');svg.replaceChildren();const x=v=>65+(v+.05)/1.55*690,y=v=>315-(v-.1)/.85*270;
 for(const v of [0,.5,1,1.5]){svg.append(svgElement('line',{x1:x(v),x2:x(v),y1:35,y2:315,stroke:'#d8e1e6'}));svg.append(svgElement('text',{x:x(v),y:339,'text-anchor':'middle',fill:'#526572','font-size':13},v.toFixed(1)));}
 for(const v of [.2,.4,.6,.8]){svg.append(svgElement('line',{x1:65,x2:755,y1:y(v),y2:y(v),stroke:'#e8edf0'}));svg.append(svgElement('text',{x:52,y:y(v)+4,'text-anchor':'end',fill:'#526572','font-size':13},v.toFixed(1)));}
 svg.append(svgElement('line',{x1:65,x2:755,y1:y(data.control.ssim),y2:y(data.control.ssim),stroke:'#777','stroke-dasharray':'4 4'}));
 svg.append(svgElement('text',{x:750,y:y(data.control.ssim)-8,'text-anchor':'end',fill:'#526572','font-size':12},'TRAIN mean'));
 svg.append(svgElement('text',{x:410,y:367,'text-anchor':'middle',fill:'#142b3c','font-size':14},'Accuracy drop (percentage points)'));
 svg.append(svgElement('text',{x:65,y:20,fill:'#142b3c','font-size':14},'Reconstruction SSIM'));
 for(const r of data.cases){const active=r===selected;const c=svgElement('circle',{cx:x(r.drop_pp),cy:y(r.ssim),r:active?Math.max(7,Math.sqrt(r.tensor_bytes)/16)+3:Math.max(4,Math.sqrt(r.tensor_bytes)/16),fill:colors[r.pool],'fill-opacity':active?1:.5,stroke:active?'#142b3c':'white','stroke-width':active?2:1});c.append(svgElement('title',{},`${labelPool(r.pool)} ${r.precision.toUpperCase()} α ${r.alpha}: accuracy ${r.accuracy.toFixed(2)}%, SSIM ${r.ssim.toFixed(4)}, ${r.tensor_bytes} B`));svg.append(c);}
}
function renderTable(){
 const selected=current();let rows=data.cases.filter(r=>$('table-pool').value==='all'||r.pool===$('table-pool').value);
 const sort=$('table-sort').value;if(sort==='accuracy')rows.sort((a,b)=>b.accuracy-a.accuracy);else if(sort==='ssim'||sort==='tensor_bytes')rows.sort((a,b)=>a[sort]-b[sort]);
 $('row-count').textContent=`${rows.length} conditions`;$('results-table').replaceChildren();
 for(const r of rows){const tr=document.createElement('tr');if(r===selected)tr.className='selected';for(const value of [labelPool(r.pool),r.precision.toUpperCase(),r.alpha.toFixed(2),r.accuracy.toFixed(2)+'%',r.ssim.toFixed(4),r.psnr_db.toFixed(2),r.tensor_bytes.toLocaleString(),r.clean_request_body_bytes.toLocaleString()]){const td=document.createElement('td');td.textContent=value;tr.append(td);}$('results-table').append(tr);}
}
for(const id of ['pool','precision','alpha','profile'])$(id).addEventListener('change',()=>{if(data)update();});
for(const id of ['table-pool','table-sort'])$(id).addEventListener('change',()=>{if(data)renderTable();});
$('example-pool').addEventListener('change',()=>{const p=$('example-pool').value;$('example-image').src=`assets/pilot_pool${p}_examples.png`;$('example-image').alt=`Pool ${p} reconstruction pilot TRAIN-holdout examples: original RGB, TRAIN mean, clean FP16, and noisy FP16 at alpha 0.50`;});
fetch('data.json').then(r=>{if(!r.ok)throw Error('Results unavailable');return r.json();}).then(value=>{data=value;update();}).catch(()=>{$('load-error').hidden=false;});
